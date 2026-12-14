# -*- coding: utf-8 -*-
"""OpenThai2.1 ASR Edge (FastConformer TDT + CTC) ONNX Speech Recognition for PyThaiASR.

Open-weight Thai ASR model from iApp Technology:
https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205

The ONNX graphs, tokenizer and ``meta.json`` are downloaded from the ``onnx/`` folder of that repository. The model
files are released under the OpenThai Community License 1.1 (open weights, not an OSI open-source licence), separately
from this library's Apache-2.0 code: read the licence on the model page before use.

The ONNX graphs have the same inputs and outputs as the other NeMo FastConformer TDT exports PyThaiASR runs, so this
engine reuses :class:`~pythaiasr.typhoon_edge.TyphoonASREdge` (greedy TDT decoding, tokenizer, timestamps) and only
adds what differs: the model's ``meta.json``, a CTC graph that takes features instead of encoder outputs, and cutting
long audio at pauses.
"""

from __future__ import annotations

import json
import os
from typing import Optional, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import get_openthai_asr_edge_model_files
from pythaiasr.pruksa import split_audio_at_pauses
from pythaiasr.typhoon import extract_features, load_audio, resample_audio
from pythaiasr.typhoon_edge import SentencePieceDecoder, TyphoonASREdge

# split_audio_at_pauses() adds this much silence before every piece after the first
_PIECE_LEAD_PAD_SEC = 0.10


class OpenThaiASREdge(TyphoonASREdge):
    """OpenThai2.1 ASR Edge (33M FastConformer, TDT + CTC heads) ONNX inference engine. Runs on a CPU, no PyTorch."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        decoder: str = "tdt",
        device: str = "auto",
        num_threads: Optional[int] = None,
        max_piece_sec: Optional[float] = 300.0,
    ) -> None:
        """
        :param model_dir: Custom directory containing the ONNX files (downloads automatically if None).
        :param decoder: "tdt" (default, Token-and-Duration Transducer head) or "ctc" (CTC head: faster, a little less
            accurate).
        :param device: "auto", "cpu", or "cuda".
        :param num_threads: Optional number of CPU threads for ONNX Runtime.
        :param max_piece_sec: Audio longer than this is cut at pauses into pieces of at most this many seconds and the
            texts are joined (the model card's own scripts use 300 s). ``None`` decodes everything in one pass.
        """
        if np is None:
            raise ImportError("numpy is required for OpenThaiASREdge.")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OpenThaiASREdge. Install with: pip install onnxruntime"
            ) from exc

        self.decoder_type = (decoder or "tdt").lower()
        if self.decoder_type not in ("tdt", "ctc"):
            raise ValueError(f"Unsupported decoder: {decoder}. Choose 'tdt' or 'ctc'.")
        self.precision = "fp32"
        self.streaming = False
        self.max_piece_sec = max_piece_sec

        files = get_openthai_asr_edge_model_files(decoder=self.decoder_type, model_dir=model_dir)
        with open(files["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.config = meta

        self.sample_rate = int(meta.get("sample_rate", 16000))
        self.n_mels = int(meta.get("n_mels", 80))
        self.n_fft = int(meta.get("n_fft", 512))
        self.win_length = int(meta.get("win", 400))
        self.hop_length = int(meta.get("hop", 160))
        self.preemph = float(meta.get("preemph", 0.97))
        self.subsampling_factor = int(meta.get("subsampling", 8))
        self.frame_duration_s = self.hop_length / float(self.sample_rate) * self.subsampling_factor
        self.vocab_size = int(meta.get("vocab_size", 2048))
        self.blank_id = int(meta.get("blank_id", self.vocab_size))
        self.durations = [int(d) for d in meta.get("durations", [0, 1, 2, 3, 4])]
        self.max_symbols_per_step = int(meta.get("max_symbols", 10))
        self._state_shape = (int(meta.get("pred_layers", 1)), 1, int(meta.get("pred_hidden", 640)))

        self.tokenizer = SentencePieceDecoder(files["tokenizer"])

        available = ort.get_available_providers()
        if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in available):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None:
            sess_opts.intra_op_num_threads = int(num_threads)

        def session(key: str):
            return ort.InferenceSession(files[key], sess_options=sess_opts, providers=providers)

        self.encoder_sess = self.decoder_joint_sess = self.ctc_sess = None
        if self.decoder_type == "tdt":
            self.encoder_sess = session("encoder")
            self.decoder_joint_sess = session("decoder_joint")
        else:
            self.ctc_sess = session("ctc")  # the whole model: features in, CTC log-probabilities out

    def _encode(self, audio: np.ndarray):
        """Log-mel features (NeMo FastConformer settings from ``meta.json``, no padding), then the encoder.

        With the CTC head the CTC graph runs here and its log-probabilities stand in for the encoder output.
        """
        features, seq_len = extract_features(
            audio,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            preemph=self.preemph,
            pad_to=0,
        )
        inputs = {"audio_signal": features.astype(np.float32), "length": np.array([seq_len], dtype=np.int64)}
        if self.decoder_type == "ctc":
            (logprobs,) = self.ctc_sess.run(None, inputs)
            return logprobs, int(logprobs.shape[1])
        enc_out, enc_len = self.encoder_sess.run(None, inputs)
        return enc_out, int(enc_len[0])

    def _decode_tdt(self, enc_out, enc_len, max_symbols_per_step=None):
        return super()._decode_tdt(enc_out, enc_len, max_symbols_per_step or self.max_symbols_per_step)

    def _decode_ctc(self, enc_out: np.ndarray, enc_len: int):
        """Greedy CTC decoding of the log-probabilities from ``_encode``."""
        pred_ids = np.argmax(enc_out[0, :enc_len], axis=-1)
        tokens = []
        prev_id = -1
        for t, tid in enumerate(pred_ids):
            tid = int(tid)
            if tid != self.blank_id and tid != prev_id:
                tokens.append((tid, t))
            prev_id = tid
        return tokens

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        sampling_rate: Optional[int] = None,
        sample_rate: Optional[int] = None,
        return_timestamps: Optional[Union[bool, str]] = None,
        timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        """Transcribe an audio file path or a 1-D numpy waveform. Long audio is cut at pauses (see ``max_piece_sec``).

        With timestamps, the result has ``text``, ``chunks`` (one per emitted token: ``text``, ``start``, ``end``, in
        seconds at 80 ms resolution), ``timestamps`` (same list) and ``duration``.
        """
        use_ts = return_timestamps if return_timestamps is not None else timestamps
        sr = sampling_rate if sampling_rate is not None else (sample_rate or self.sample_rate)
        if isinstance(audio, (str, os.PathLike)):
            wav = load_audio(os.fspath(audio), target_sr=self.sample_rate)
        else:
            wav = np.asarray(audio, dtype=np.float32).reshape(-1)
            if sr != self.sample_rate and wav.size > 0:
                wav = resample_audio(wav, sr, self.sample_rate)

        duration = round(wav.size / float(self.sample_rate), 3)
        if not self.max_piece_sec or wav.size <= self.max_piece_sec * self.sample_rate:
            res = super().transcribe(wav, sampling_rate=self.sample_rate, return_timestamps=use_ts)
            if isinstance(res, dict):
                res["duration"] = duration
            return res

        pieces = split_audio_at_pauses(
            wav, sr=self.sample_rate, max_sec=self.max_piece_sec, min_sec=0.6 * self.max_piece_sec
        )
        texts, chunks = [], []
        for i, (start_s, _end_s, seg) in enumerate(pieces):
            res = super().transcribe(seg, sampling_rate=self.sample_rate, return_timestamps=True)
            if res["text"]:
                texts.append(res["text"])
            offset = start_s - (_PIECE_LEAD_PAD_SEC if i > 0 else 0.0)
            for c in res["chunks"]:
                s, e = round(c["start"] + offset, 3), round(c["end"] + offset, 3)
                chunks.append({**c, "timestamp": (s, e), "start": s, "end": e})
        text = " ".join(texts)
        if not use_ts:
            return text
        return {"text": text, "chunks": chunks, "timestamps": chunks, "duration": duration}


# Friendly alias
OpenThaiEdgeASR = OpenThaiASREdge
