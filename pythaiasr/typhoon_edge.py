# -*- coding: utf-8 -*-
"""Typhoon ASR Edge (FastConformer TDT + CTC) ONNX Speech Recognition for PyThaiASR.

Supports:
- Offline audio file & numpy array transcription
- TDT (Token-and-Duration Transducer) greedy decoding (default)
- Auxiliary CTC greedy decoding (`decoder="ctc"`)
- INT8 (default, ~44 MB) and FP32 (~137 MB) ONNX models
- Word/character/chunk timestamps
- Automatic download from https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx
"""

from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import (
    get_typhoon_edge_asr_model_files,
    get_typhoon_edge_streaming_asr_model_files,
)
from pythaiasr.typhoon import extract_features, load_audio


# ==============================================================================
# Lightweight SentencePiece .model reader (zero extra deps if sentencepiece absent)
# ==============================================================================


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _load_spm_pieces_fallback(model_path: str) -> List[str]:
    """Parse SentencePiece `ModelProto.pieces[].piece` directly from protobuf wire format."""
    with open(model_path, "rb") as f:
        data = f.read()

    pieces: List[str] = []
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            _, pos = _read_varint(data, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(data, pos)
            chunk = data[pos : pos + length]
            pos += length
            if field_num == 1:  # ModelProto.pieces (repeated SentencePiece)
                piece_str = ""
                p = 0
                cn = len(chunk)
                while p < cn:
                    ptag, p = _read_varint(chunk, p)
                    pfield = ptag >> 3
                    pwire = ptag & 0x7
                    if pwire == 0:
                        _, p = _read_varint(chunk, p)
                    elif pwire == 1:
                        p += 8
                    elif pwire == 2:
                        plen, p = _read_varint(chunk, p)
                        if pfield == 1:  # SentencePiece.piece
                            piece_str = chunk[p : p + plen].decode("utf-8", errors="replace")
                        p += plen
                    elif pwire == 5:
                        p += 4
                    else:
                        break
                pieces.append(piece_str)
        elif wire_type == 5:
            pos += 4
        else:
            break
    return pieces


class SentencePieceDecoder:
    """Decode SentencePiece token IDs to text using `sentencepiece` or pure-Python fallback."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._sp = None
        self._pieces: List[str] = []
        try:
            import sentencepiece as spm

            self._sp = spm.SentencePieceProcessor()
            self._sp.load(model_path)
            self._pieces = [self._sp.id_to_piece(i) for i in range(self._sp.get_piece_size())]
        except ImportError:
            self._pieces = _load_spm_pieces_fallback(model_path)

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    def id_to_piece(self, idx: int) -> str:
        if 0 <= idx < len(self._pieces):
            return self._pieces[idx]
        return ""

    def decode(self, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        if self._sp is not None:
            return self._sp.decode(token_ids).strip()
        text = "".join(self.id_to_piece(i) for i in token_ids)
        return text.replace("▁", " ").strip()


# ==============================================================================
# Typhoon ASR Edge ONNX Inference Engine
# ==============================================================================


class TyphoonASREdge:
    """Typhoon ASR Edge (FastConformer TDT + CTC) ONNX inference engine."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        precision: str = "int8",
        decoder: str = "tdt",
        device: str = "auto",
        num_threads: Optional[int] = None,
        streaming: bool = False,
    ) -> None:
        """
        :param model_dir: Custom directory containing ONNX files (downloads automatically if None).
        :param precision: "int8" (default), "int4" (streaming model), or "fp32".
        :param decoder: "tdt" (default, Token-and-Duration Transducer) or "ctc" (auxiliary CTC head).
        :param device: "auto", "cpu", or "cuda".
        :param num_threads: Optional number of CPU threads for ONNX Runtime.
        :param streaming: If True, load `pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx`.
        """
        if np is None:
            raise ImportError("numpy is required for TyphoonASREdge.")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for TyphoonASREdge. Install with: pip install onnxruntime"
            ) from exc

        self.precision = (precision or "int8").lower()
        self.decoder_type = (decoder or "tdt").lower()
        self.streaming = bool(streaming)
        if self.decoder_type not in ("tdt", "ctc"):
            raise ValueError(f"Unsupported decoder: {decoder}. Choose 'tdt' or 'ctc'.")

        getter = (
            get_typhoon_edge_streaming_asr_model_files
            if self.streaming
            else get_typhoon_edge_asr_model_files
        )
        enc_path, dec_path, ctc_path, tok_path, cfg_path = getter(
            model_dir=model_dir,
            precision=self.precision,
            include_ctc=(self.decoder_type == "ctc"),
        )

        # Load config metadata
        self.config = {
            "sample_rate": 16000,
            "n_mels": 80,
            "window_size": 0.025,
            "window_stride": 0.01,
            "d_model": 256,
            "subsampling_factor": 8,
            "vocab_size": 2048,
            "blank_id": 2048,
            "tdt_durations": [0, 1, 2, 3, 4],
        }
        if cfg_path and os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config.update(json.load(f))

        self.sample_rate = int(self.config["sample_rate"])
        self.n_mels = int(self.config["n_mels"])
        self.subsampling_factor = int(self.config["subsampling_factor"])
        self.frame_duration_s = float(self.config["window_stride"]) * self.subsampling_factor
        self.vocab_size = int(self.config["vocab_size"])
        self.blank_id = int(self.config["blank_id"])
        self.durations = [int(d) for d in self.config["tdt_durations"]]

        self.tokenizer = SentencePieceDecoder(tok_path)

        # Configure ONNX Runtime providers
        available = ort.get_available_providers()
        if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in available):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None:
            sess_opts.intra_op_num_threads = int(num_threads)

        self.encoder_sess = ort.InferenceSession(enc_path, sess_options=sess_opts, providers=providers)
        self.decoder_joint_sess = (
            ort.InferenceSession(dec_path, sess_options=sess_opts, providers=providers)
            if self.decoder_type == "tdt"
            else None
        )
        self.ctc_sess = (
            ort.InferenceSession(ctc_path, sess_options=sess_opts, providers=providers)
            if self.decoder_type == "ctc"
            else None
        )

        # Detect LSTM state shape from decoder_joint inputs
        self._state_shape = (1, 1, 640)
        if self.decoder_joint_sess is not None:
            for inp in self.decoder_joint_sess.get_inputs():
                if inp.name == "input_states_1" and len(inp.shape) == 3:
                    d0 = inp.shape[0] if isinstance(inp.shape[0], int) else 1
                    d2 = inp.shape[2] if isinstance(inp.shape[2], int) else 640
                    self._state_shape = (d0, 1, d2)
                    break

    def _encode(self, audio: np.ndarray) -> Tuple[np.ndarray, int]:
        """Extract mel features and run FastConformer encoder."""
        feat_out = extract_features(audio, sample_rate=self.sample_rate)
        if isinstance(feat_out, tuple):
            features, length = feat_out
            length = np.asarray(length, dtype=np.int64).reshape(-1)
        else:
            features = feat_out
            length = np.array([features.shape[2]], dtype=np.int64)
        enc_out, enc_len = self.encoder_sess.run(
            None,
            {"audio_signal": features.astype(np.float32), "length": length},
        )
        return enc_out, int(enc_len[0])

    def _decode_tdt(
        self,
        enc_out: np.ndarray,
        enc_len: int,
        max_symbols_per_step: int = 10,
    ) -> List[Tuple[int, int]]:
        """Greedy TDT (Token-and-Duration Transducer) decoding."""
        h = np.zeros(self._state_shape, dtype=np.float32)
        c = np.zeros(self._state_shape, dtype=np.float32)
        last_token = self.blank_id
        target_length = np.array([1], dtype=np.int32)

        tokens: List[Tuple[int, int]] = []
        t = 0
        emitted_at_t = 0
        vocab_plus_blank = self.vocab_size + 1

        while t < enc_len:
            enc_frame = enc_out[:, :, t : t + 1]
            targets = np.array([[last_token]], dtype=np.int32)
            outputs, _, out_h, out_c = self.decoder_joint_sess.run(
                None,
                {
                    "encoder_outputs": enc_frame,
                    "targets": targets,
                    "target_length": target_length,
                    "input_states_1": h,
                    "input_states_2": c,
                },
            )
            logits = outputs[0, 0, 0, :]
            token_id = int(np.argmax(logits[:vocab_plus_blank]))
            dur_idx = int(np.argmax(logits[vocab_plus_blank:]))
            step = self.durations[dur_idx] if dur_idx < len(self.durations) else 1

            if token_id == self.blank_id:
                t += max(step, 1)
                emitted_at_t = 0
            else:
                tokens.append((token_id, t))
                last_token = token_id
                h = out_h
                c = out_c
                if step > 0:
                    t += step
                    emitted_at_t = 0
                else:
                    emitted_at_t += 1
                    if emitted_at_t >= max_symbols_per_step:
                        t += 1
                        emitted_at_t = 0

        return tokens

    def _decode_ctc(self, enc_out: np.ndarray, enc_len: int) -> List[Tuple[int, int]]:
        """Greedy CTC decoding using the auxiliary CTC head."""
        (logprobs,) = self.ctc_sess.run(None, {"encoder_output": enc_out[:, :, :enc_len]})
        pred_ids = np.argmax(logprobs[0], axis=-1)

        tokens: List[Tuple[int, int]] = []
        prev_id = -1
        for t, tid in enumerate(pred_ids):
            tid_int = int(tid)
            if tid_int != self.blank_id and tid_int != prev_id:
                tokens.append((tid_int, t))
            prev_id = tid_int
        return tokens

    def _build_timestamps(
        self,
        tokens: List[Tuple[int, int]],
        enc_len: int,
        mode: Union[bool, str],
    ) -> dict:
        token_ids = [tid for tid, _ in tokens]
        text = self.tokenizer.decode(token_ids)
        total_dur = round(enc_len * self.frame_duration_s, 3)

        chunks = []
        for i, (tid, frame_idx) in enumerate(tokens):
            piece = self.tokenizer.id_to_piece(tid).replace("▁", " ")
            start_s = round(frame_idx * self.frame_duration_s, 3)
            if i + 1 < len(tokens):
                end_s = round(max(tokens[i + 1][1], frame_idx + 1) * self.frame_duration_s, 3)
            else:
                end_s = round(min(frame_idx + 1, enc_len) * self.frame_duration_s, 3)
            chunks.append(
                {
                    "text": piece.strip() or piece,
                    "timestamp": (start_s, end_s),
                    "start": start_s,
                    "end": end_s,
                }
            )

        return {
            "text": text,
            "chunks": chunks,
            "timestamps": chunks,
            "duration": total_dur,
        }

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        sampling_rate: Optional[int] = None,
        sample_rate: Optional[int] = None,
        return_timestamps: Optional[Union[bool, str]] = None,
        timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        """Transcribe an audio file path or 1-D numpy float32 waveform."""
        sr = sampling_rate if sampling_rate is not None else (sample_rate or self.sample_rate)
        if isinstance(audio, str):
            wav = load_audio(audio, target_sr=self.sample_rate)
        else:
            wav = np.asarray(audio, dtype=np.float32).flatten()
            if sr != self.sample_rate and len(wav) > 0:
                new_len = int(round(len(wav) * self.sample_rate / sr))
                wav = np.interp(
                    np.linspace(0, len(wav) - 1, new_len),
                    np.arange(len(wav)),
                    wav,
                ).astype(np.float32)

        if len(wav) == 0:
            use_ts = return_timestamps if return_timestamps is not None else timestamps
            return {"text": "", "chunks": [], "timestamps": [], "duration": 0.0} if use_ts else ""

        enc_out, enc_len = self._encode(wav)
        if self.decoder_type == "tdt":
            tokens = self._decode_tdt(enc_out, enc_len)
        else:
            tokens = self._decode_ctc(enc_out, enc_len)

        use_ts = return_timestamps if return_timestamps is not None else timestamps
        if use_ts:
            return self._build_timestamps(tokens, enc_len, use_ts)

        return self.tokenizer.decode([tid for tid, _ in tokens])

    def __call__(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
        timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        return self.transcribe(
            data,
            sampling_rate=sampling_rate,
            return_timestamps=return_timestamps,
            timestamps=timestamps,
        )


# Friendly aliases
TyphoonEdgeASR = TyphoonASREdge


class TyphoonASREdgeStreaming(TyphoonASREdge):
    """Typhoon ASR Edge Streaming (FastConformer TDT + CTC) ONNX inference engine."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        precision: str = "int8",
        decoder: str = "tdt",
        device: str = "auto",
        num_threads: Optional[int] = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            precision=precision,
            decoder=decoder,
            device=device,
            num_threads=num_threads,
            streaming=True,
        )


TyphoonEdgeStreamingASR = TyphoonASREdgeStreaming
