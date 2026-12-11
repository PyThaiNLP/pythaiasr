# -*- coding: utf-8 -*-
"""ONNX Runtime inference for Genius-Tree Pruksa & Pruksa-Stream Thai ASR (INT8).

Pure NumPy + ONNX Runtime implementation (no PyTorch or NeMo dependency) supporting:
- ``PruksaASR`` (Offline 618M Bidirectional FastConformer-RNNT, 80-mel ``per_feature``)
- ``PruksaStreamingASR`` (560ms Multi-Chunk FastConformer-RNNT, 128-mel ``NA`` + 640ms EOS flush)
- Automatic Pause-VAD chunking for long audio (>27s)
- Word/segment and character/token timestamps
- Live microphone/chunk streaming via ``PruksaStream``

Upstream models (CC-BY-SA-4.0, Genius-Tree Co., Ltd.):
- Offline:   https://huggingface.co/geniustree/pruksa
- Streaming: https://huggingface.co/geniustree/pruksa-stream
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import get_pruksa_model_files
from pythaiasr.typhoon import create_mel_filterbank, load_audio, resample_audio

SR = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPH = 0.97
LOG_ZERO_GUARD = float(2.0 ** -24)


def _require_numpy() -> None:
    if np is None:
        raise ImportError(
            "numpy is required for PruksaASR. Install it with: pip install numpy"
        )


def _compute_stft_power_nemo(
    signal: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> np.ndarray:
    """Compute STFT power spectrum matching NeMo AudioToMelSpectrogramPreprocessor.

    Matches ``torch.stft(..., n_fft=512, hop_length=160, win_length=400,
    window=torch.hann_window(400, periodic=True), center=True, pad_mode="constant")``.
    """
    sig = np.asarray(signal, dtype=np.float32).reshape(-1)
    if sig.size < win_length:
        sig = np.pad(sig, (0, win_length - sig.size), mode="constant")

    # Periodic Hann window matching torch.hann_window(win_length, periodic=True)
    window = np.hanning(win_length + 1)[:-1].astype(np.float64)
    padded_window = np.zeros(n_fft, dtype=np.float64)
    start = (n_fft - win_length) // 2
    padded_window[start : start + win_length] = window

    pad_amount = n_fft // 2
    padded_signal = np.pad(sig, (pad_amount, pad_amount), mode="constant")

    num_frames = 1 + (len(padded_signal) - n_fft) // hop_length
    if num_frames <= 0:
        return np.zeros((n_fft // 2 + 1, 1), dtype=np.float32)

    stride = padded_signal.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded_signal,
        shape=(num_frames, n_fft),
        strides=(hop_length * stride, stride),
    )
    windowed = frames * padded_window
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).T
    return power.astype(np.float32)


def extract_pruksa_features(
    audio: np.ndarray,
    sample_rate: int = SR,
    n_mels: int = 80,
    normalize: str = "per_feature",
) -> Tuple[np.ndarray, int]:
    """Extract NeMo-compatible log-mel features for Pruksa Offline (80-mel) or Stream (128-mel).

    :param np.ndarray audio: 1D float32 mono waveform at ``sample_rate`` Hz.
    :param int sample_rate: Audio sample rate (default 16000).
    :param int n_mels: Number of mel bins (80 for Pruksa Offline, 128 for Pruksa-Stream).
    :param str normalize: ``"per_feature"`` (Offline) or ``"NA"`` (Streaming).
    :return: Tuple of ``(features [1, n_mels, T] float32, seq_len)``.
    """
    _require_numpy()
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != SR:
        x = resample_audio(x, sample_rate, SR)
    if x.size < WIN_LENGTH:
        x = np.pad(x, (0, WIN_LENGTH - x.size), mode="constant")

    # Pre-emphasis filter: y[0] = x[0], y[t] = x[t] - 0.97 * x[t-1]
    x_pre = np.empty_like(x)
    x_pre[0] = x[0]
    x_pre[1:] = x[1:] - PREEMPH * x[:-1]

    power = _compute_stft_power_nemo(x_pre, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    fb = create_mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=n_mels, fmin=0.0, fmax=SR / 2.0)
    mel = np.matmul(fb, power)
    log_mel = np.log(mel + LOG_ZERO_GUARD).astype(np.float32)

    if normalize == "per_feature" and log_mel.shape[1] > 1:
        mean = np.mean(log_mel, axis=1, keepdims=True)
        std = np.std(log_mel, axis=1, ddof=1, keepdims=True)
        log_mel = ((log_mel - mean) / (std + 1e-5)).astype(np.float32)

    seq_len = int(log_mel.shape[1])
    return log_mel[np.newaxis, :, :].astype(np.float32), seq_len


def pad_streaming_clip_for_flush(
    audio: np.ndarray,
    sr: int = SR,
    trailing_flush_sec: float = 0.64,
    short_clip_sec: float = 1.20,
    short_lead_pad_sec: float = 0.16,
) -> np.ndarray:
    """Append 640ms trailing silence (and 160ms lead pad on short clips) for 560ms [70, 6] streaming flush."""
    _require_numpy()
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    lead = int(round(short_lead_pad_sec * sr)) if (x.size / float(sr)) < short_clip_sec else 0
    tail = int(round(trailing_flush_sec * sr))
    if lead == 0 and tail == 0:
        return x
    return np.pad(x, (lead, tail), mode="constant")


def split_audio_at_pauses(
    audio: np.ndarray,
    sr: int = SR,
    max_sec: float = 27.0,
    min_sec: float = 14.0,
) -> List[Tuple[float, float, np.ndarray]]:
    """Split long audio (>27s) at sustained low-energy pauses so FastConformer attention stays sharp."""
    _require_numpy()
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    total = int(wav.size)
    if total == 0:
        return []
    max_samp = int(max_sec * sr)
    if total <= max_samp:
        return [(0.0, total / float(sr), wav)]

    chunks: List[Tuple[float, float, np.ndarray]] = []
    win_n = max(1, int(0.32 * sr))
    step = max(1, int(0.04 * sr))
    sq = wav.astype(np.float64) ** 2
    csum = np.empty(total + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    start = 0
    min_samp = int(min_sec * sr)
    while start < total:
        if total - start <= max_samp:
            seg = wav[start:total]
            if chunks:
                seg = np.pad(seg, (int(0.10 * sr), 0), mode="constant")
            chunks.append((start / float(sr), total / float(sr), seg))
            break
        lo = min(total - win_n, start + min_samp)
        hi = min(total - int(0.5 * sr), start + int((max_sec - 0.5) * sr))
        if hi <= lo + win_n:
            end = min(total, start + max_samp)
        else:
            starts = np.arange(lo, hi - win_n, step, dtype=np.int64)
            energies = (csum[starts + win_n] - csum[starts]) / float(win_n)
            chunk_e = float((csum[hi] - csum[start]) / max(1, hi - start)) + 1e-12
            silent_mask = energies < max(1e-7, 0.02 * chunk_e)
            if np.any(silent_mask):
                chosen = int(starts[np.flatnonzero(silent_mask)[-1]])
            else:
                chosen = int(starts[int(np.argmin(energies))])
            end = min(total, chosen + win_n // 2)
        seg = wav[start:end]
        pad_l = int(0.10 * sr) if chunks else 0
        seg = np.pad(seg, (pad_l, int(0.10 * sr)), mode="constant")
        chunks.append((start / float(sr), end / float(sr), seg))
        start = max(start + sr, end)
    return chunks


def _load_tokens_txt(path: Union[str, Path]) -> Tuple[List[str], int]:
    """Load NeMo ``tokens.txt`` (``<piece> <id>`` per line, ending with ``<blk>``)."""
    vocab: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            tok, _idx = line.rsplit(" ", 1)
            vocab.append(tok)
    if not vocab:
        raise ValueError(f"Empty vocabulary file: {path}")
    # Last token is <blk> (blank_id = len(vocab) - 1)
    blank_id = len(vocab) - 1
    return vocab, blank_id


class PruksaASR:
    """ONNX Runtime INT8 inference wrapper for Genius-Tree Pruksa & Pruksa-Stream Thai ASR."""

    def __init__(
        self,
        streaming: bool = False,
        device: str = "auto",
        model_dir: Optional[str] = None,
        encoder_path: Optional[Union[str, Path]] = None,
        decoder_path: Optional[Union[str, Path]] = None,
        tokens_path: Optional[Union[str, Path]] = None,
        max_symbols_per_step: int = 10,
        num_threads: Optional[int] = None,
    ) -> None:
        _require_numpy()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for PruksaASR. Install it with:\n"
                "  pip install onnxruntime        # For CPU / Apple Silicon\n"
                "  pip install onnxruntime-gpu    # For NVIDIA CUDA"
            ) from exc

        self.streaming = bool(streaming)
        self.device = device
        self.max_symbols_per_step = int(max_symbols_per_step)

        if encoder_path is None or decoder_path is None or tokens_path is None:
            files = get_pruksa_model_files(streaming=self.streaming, model_dir=model_dir)
            encoder_path = encoder_path or files["encoder"]
            decoder_path = decoder_path or files["decoder_joint"]
            tokens_path = tokens_path or files["tokens"]

        self.encoder_path = Path(encoder_path)
        self.decoder_path = Path(decoder_path)
        self.tokens_path = Path(tokens_path)

        for label, p in (
            ("Encoder", self.encoder_path),
            ("Decoder/Joint", self.decoder_path),
            ("Tokens", self.tokens_path),
        ):
            if not p.exists():
                raise FileNotFoundError(f"{label} file not found: {p}")

        self.vocab, self.blank_id = _load_tokens_txt(self.tokens_path)

        providers = self._resolve_providers(device, ort)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None and num_threads > 0:
            opts.intra_op_num_threads = int(num_threads)
            opts.inter_op_num_threads = 1

        self.encoder_session = ort.InferenceSession(str(self.encoder_path), opts, providers=providers)
        self.decoder_session = ort.InferenceSession(str(self.decoder_path), opts, providers=providers)

        # Auto-detect n_mels from encoder input shape (80 for Offline, 128 for Stream)
        detected_mels = 128 if self.streaming else 80
        try:
            in_shape = self.encoder_session.get_inputs()[0].shape
            if len(in_shape) >= 2 and isinstance(in_shape[1], int) and in_shape[1] > 0:
                detected_mels = int(in_shape[1])
        except Exception:
            pass
        self.n_mels = detected_mels
        self.normalize = "NA" if self.streaming else "per_feature"

        # Auto-detect LSTM state shape from decoder_joint inputs (default: 2 layers, 640 hidden)
        self.num_layers = 2
        self.hidden_dim = 640
        try:
            for inp in self.decoder_session.get_inputs():
                if inp.name == "input_states_1" and len(inp.shape) == 3:
                    if isinstance(inp.shape[0], int) and inp.shape[0] > 0:
                        self.num_layers = int(inp.shape[0])
                    if isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                        self.hidden_dim = int(inp.shape[2])
        except Exception:
            pass

    @staticmethod
    def _resolve_providers(device: str, ort) -> List[str]:
        available = ort.get_available_providers()
        dev = (device or "auto").lower()
        if dev == "cuda":
            if "CUDAExecutionProvider" in available:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            raise RuntimeError("CUDA requested, but 'CUDAExecutionProvider' is not available in onnxruntime.")
        if dev == "coreml":
            if "CoreMLExecutionProvider" in available:
                return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            raise RuntimeError("CoreML requested, but 'CoreMLExecutionProvider' is not available in onnxruntime.")
        if dev == "cpu":
            return ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def decode_token_ids(self, token_ids: List[int]) -> str:
        """Decode emitted SentencePiece token IDs into clean Thai/English text."""
        pieces: List[str] = []
        special = {"<unk>", "<s>", "</s>", "<pad>", "<bos>", "<eos>", "<blk>"}
        for tid in token_ids:
            if 0 <= tid < self.blank_id:
                tok = self.vocab[tid]
                if tok in special:
                    continue
                pieces.append(tok)
        return "".join(pieces).replace("\u2581", " ").strip()

    def _greedy_decode_chunk(
        self,
        wav: np.ndarray,
        blank_bias_delta: float = 0.0,
    ) -> Tuple[List[int], List[int], str]:
        feats, feat_len = extract_pruksa_features(
            wav,
            sample_rate=SR,
            n_mels=self.n_mels,
            normalize=self.normalize,
        )
        enc_out, enc_len = self.encoder_session.run(
            None,
            {
                "audio_signal": feats,
                "length": np.array([feat_len], dtype=np.int64),
            },
        )
        t_enc = int(enc_len[0])

        state1 = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        state2 = np.zeros((self.num_layers, 1, self.hidden_dim), dtype=np.float32)
        last_token = np.array([[self.blank_id]], dtype=np.int32)
        target_len = np.array([1], dtype=np.int32)

        emitted: List[int] = []
        frame_times: List[int] = []

        for t in range(t_enc):
            enc_frame = enc_out[:, :, t : t + 1]
            for _ in range(self.max_symbols_per_step):
                logits, _, next_s1, next_s2 = self.decoder_session.run(
                    None,
                    {
                        "encoder_outputs": enc_frame,
                        "targets": last_token,
                        "target_length": target_len,
                        "input_states_1": state1,
                        "input_states_2": state2,
                    },
                )
                scores = logits[0, 0, 0, :]
                if blank_bias_delta != 0.0:
                    scores = scores.copy()
                    scores[self.blank_id] += blank_bias_delta
                pred = int(np.argmax(scores))
                if pred == self.blank_id:
                    break
                emitted.append(pred)
                frame_times.append(t)
                last_token = np.array([[pred]], dtype=np.int32)
                state1, state2 = next_s1, next_s2

        return emitted, frame_times, self.decode_token_ids(emitted)

    def _tokens_to_timestamp_chunks(
        self,
        emitted_tokens: List[int],
        token_timestamps: List[float],
        mode: Union[bool, str] = True,
    ) -> List[Dict[str, object]]:
        if not emitted_tokens or not token_timestamps:
            return []

        frame_dur = 1280.0 / float(SR)  # 0.08s per FastConformer 8x subsampled frame
        special = {"<unk>", "<s>", "</s>", "<pad>", "<bos>", "<eos>", "<blk>"}
        items: List[Tuple[str, float]] = []
        for tid, t_sec in zip(emitted_tokens, token_timestamps):
            if 0 <= tid < self.blank_id:
                tok = self.vocab[tid]
                if tok in special:
                    continue
                items.append((tok, t_sec))
        if not items:
            return []

        if mode in ("char", "token"):
            out = []
            for tok, t_sec in items:
                piece = tok.replace("\u2581", " ").strip()
                if not piece:
                    continue
                s = round(t_sec, 2)
                e = round(t_sec + frame_dur, 2)
                out.append({"text": piece, "timestamp": (s, e), "start": s, "end": e})
            return out

        full_text = self.decode_token_ids(emitted_tokens)
        if mode == "word":
            try:
                from pythainlp.tokenize import word_tokenize

                words = [w for w in word_tokenize(full_text, engine="newmm") if w.strip()]
                if len(words) > 1:
                    char_times: List[Tuple[str, float]] = []
                    for tok, t_sec in items:
                        for ch in tok.replace("\u2581", " "):
                            char_times.append((ch, t_sec))
                    chunks = []
                    pos = 0
                    for w in words:
                        w_clean = w.strip()
                        if not w_clean:
                            continue
                        while pos < len(char_times) and char_times[pos][0].isspace():
                            pos += 1
                        if pos >= len(char_times):
                            break
                        s = round(char_times[pos][1], 2)
                        end_idx = min(len(char_times) - 1, pos + len(w_clean) - 1)
                        e = round(char_times[end_idx][1] + frame_dur, 2)
                        chunks.append({"text": w_clean, "timestamp": (s, e), "start": s, "end": e})
                        pos += len(w_clean)
                    if chunks:
                        return chunks
            except ImportError:
                pass

        # Default segment chunks split on SentencePiece word boundaries / pauses
        segments: List[Dict[str, object]] = []
        cur_pieces: List[str] = []
        cur_start: Optional[float] = None
        cur_end: float = 0.0
        for tok, t_sec in items:
            starts_word = tok.startswith("\u2581")
            if cur_pieces and (starts_word or (t_sec - cur_end) > 0.32):
                seg_txt = "".join(cur_pieces).replace("\u2581", " ").strip()
                if seg_txt and cur_start is not None:
                    s = round(cur_start, 2)
                    e = round(cur_end + frame_dur, 2)
                    segments.append({"text": seg_txt, "timestamp": (s, e), "start": s, "end": e})
                cur_pieces = []
                cur_start = None
            if cur_start is None:
                cur_start = t_sec
            cur_pieces.append(tok)
            cur_end = t_sec

        if cur_pieces and cur_start is not None:
            seg_txt = "".join(cur_pieces).replace("\u2581", " ").strip()
            if seg_txt:
                s = round(cur_start, 2)
                e = round(cur_end + frame_dur, 2)
                segments.append({"text": seg_txt, "timestamp": (s, e), "start": s, "end": e})
        return segments

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = SR,
        sampling_rate: Optional[int] = None,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, Dict[str, object]]:
        """Transcribe an audio file path or 1D numpy array to Thai/English text."""
        sr = int(sampling_rate if sampling_rate is not None else sample_rate)
        if isinstance(audio, (str, Path)):
            wav = load_audio(audio, target_sr=SR)
        else:
            wav = np.asarray(audio, dtype=np.float32)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            wav = wav.reshape(-1)
            if sr != SR:
                wav = resample_audio(wav, sr, SR)

        if wav.size == 0:
            if return_timestamps:
                return {"text": "", "chunks": [], "timestamps": []}
            return ""

        frame_dur = 1280.0 / float(SR)
        all_tokens: List[int] = []
        all_times: List[float] = []
        texts: List[str] = []

        for chunk_start, _chunk_end, seg in split_audio_at_pauses(wav, sr=SR):
            run_wav = pad_streaming_clip_for_flush(seg, sr=SR) if self.streaming else seg
            lead_offset = (
                0.16 if (self.streaming and (seg.size / float(SR)) < 1.20) else 0.0
            )
            toks, frames, txt = self._greedy_decode_chunk(run_wav, blank_bias_delta=0.0)
            if not txt and float(np.sqrt(np.mean(seg * seg) + 1e-12)) > 0.002:
                toks, frames, txt = self._greedy_decode_chunk(run_wav, blank_bias_delta=-1.5)
            if txt:
                texts.append(txt)
                all_tokens.extend(toks)
                for f_idx in frames:
                    all_times.append(max(0.0, chunk_start + f_idx * frame_dur - lead_offset))

        full_text = " ".join(texts).strip()
        if return_timestamps:
            chunks = self._tokens_to_timestamp_chunks(all_tokens, all_times, mode=return_timestamps)
            return {
                "text": full_text,
                "chunks": chunks,
                "timestamps": chunks,
            }
        return full_text

    def stream(
        self,
        sample_rate: int = SR,
        step_sec: float = 0.56,
        window_sec: float = 8.0,
    ) -> "PruksaStream":
        """Create a stateful streaming transcription session."""
        return PruksaStream(
            model=self,
            sample_rate=sample_rate,
            step_sec=step_sec,
            window_sec=window_sec,
        )


class PruksaStreamingASR(PruksaASR):
    """Convenience subclass for Genius-Tree Pruksa-Stream (560ms 128-mel FastConformer-RNNT)."""

    def __init__(
        self,
        device: str = "auto",
        model_dir: Optional[str] = None,
        encoder_path: Optional[Union[str, Path]] = None,
        decoder_path: Optional[Union[str, Path]] = None,
        tokens_path: Optional[Union[str, Path]] = None,
        max_symbols_per_step: int = 10,
        num_threads: Optional[int] = None,
    ) -> None:
        super().__init__(
            streaming=True,
            device=device,
            model_dir=model_dir,
            encoder_path=encoder_path,
            decoder_path=decoder_path,
            tokens_path=tokens_path,
            max_symbols_per_step=max_symbols_per_step,
            num_threads=num_threads,
        )


class PruksaStream:
    """Sliding-context streaming session for ``stream_asr(model="pruksa_stream")``."""

    def __init__(
        self,
        model: PruksaASR,
        sample_rate: int = SR,
        step_sec: float = 0.56,
        window_sec: float = 8.0,
    ) -> None:
        _require_numpy()
        self.model = model
        self.sample_rate = int(sample_rate)
        self.step_samples = max(1600, int(round(step_sec * SR)))
        self.window_samples = max(self.step_samples * 2, int(round(window_sec * SR)))
        self._buffer = np.zeros(0, dtype=np.float32)
        self._emitted_text = ""

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._emitted_text = ""

    @staticmethod
    def _diff_new_text(prev: str, cur: str) -> str:
        if not cur:
            return ""
        if not prev:
            return cur
        if cur.startswith(prev):
            return cur[len(prev) :].strip()
        # Longest overlap suffix of prev matching prefix of cur
        max_k = min(len(prev), len(cur))
        for k in range(max_k, 0, -1):
            if prev.endswith(cur[:k]):
                return cur[k:].strip()
        return cur

    def process_chunk(self, chunk: np.ndarray) -> str:
        """Feed a PCM float32 audio chunk and return newly transcribed text."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ""
        if self.sample_rate != SR:
            arr = resample_audio(arr, self.sample_rate, SR)

        self._buffer = np.concatenate([self._buffer, arr])
        if self._buffer.size > self.window_samples:
            self._buffer = self._buffer[-self.window_samples :]

        if self._buffer.size < self.step_samples:
            return ""

        # Skip decoding pure silence
        if float(np.sqrt(np.mean(arr * arr) + 1e-12)) < 0.002:
            return ""

        run_wav = pad_streaming_clip_for_flush(self._buffer, sr=SR) if self.model.streaming else self._buffer
        _, _, cur_text = self.model._greedy_decode_chunk(run_wav)
        delta = self._diff_new_text(self._emitted_text, cur_text)
        if cur_text:
            self._emitted_text = cur_text
        return delta

    def flush(self) -> str:
        """Flush any trailing audio at end-of-stream."""
        if self._buffer.size == 0:
            return ""
        run_wav = pad_streaming_clip_for_flush(self._buffer, sr=SR) if self.model.streaming else self._buffer
        _, _, cur_text = self.model._greedy_decode_chunk(run_wav)
        delta = self._diff_new_text(self._emitted_text, cur_text)
        self.reset()
        return delta


# Friendly aliases matching PyThaiASR conventions
PruksaOfflineASR = PruksaASR
PruksaStreamASR = PruksaStreamingASR
