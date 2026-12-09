# -*- coding: utf-8 -*-
"""ONNX Runtime inference for Paxa PoopeyASR 50M (FP32, INT8, INT4).

Pure NumPy + ONNX Runtime implementation (no PyTorch dependency) supporting both
whole-clip (offline) and live streaming transcription with syllable-level timestamps.

Upstream model: https://huggingface.co/paxalabs/paxa-poopeyasr-50m
Upstream code:  https://github.com/paxalabs/paxa-poopeyasr (Apache-2.0)
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import get_paxa_poopeyasr_model_files

SR = 16000
NFFT = 400
HOP = 160
NMEL = 128
BACK = 12
SLOTS = 8


def _mel_filters() -> np.ndarray:
    def h2m(f):
        f = np.asarray(f, np.float64)
        m = 3.0 * f / 200.0
        lo = f >= 1000.0
        return np.where(
            lo,
            15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0),
            m,
        )

    def m2h(m):
        m = np.asarray(m, np.float64)
        f = 200.0 * m / 3.0
        lo = m >= 15.0
        return np.where(
            lo,
            1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)),
            f,
        )

    fft = np.linspace(0, SR / 2, NFFT // 2 + 1)
    pts = m2h(np.linspace(h2m(0.0), h2m(8000.0), NMEL + 2))
    d = np.diff(pts)
    slopes = pts[None, :] - fft[:, None]
    down = -slopes[:, :-2] / d[:-1]
    up = slopes[:, 2:] / d[1:]
    fb = np.maximum(0.0, np.minimum(down, up)) * (2.0 / (pts[2 : NMEL + 2] - pts[:NMEL]))[None]
    return fb.astype(np.float32)


def _hann_window_periodic(n: int) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(n, periodic=True)."""
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)).astype(np.float32)


_MEL_FB = None
_HANN_WIN = None


def _require_numpy() -> None:
    if np is None:
        raise ImportError("numpy is required for PaxaPoopeyASR. Install it with: pip install numpy")


def _get_mel_fb() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is None:
        _require_numpy()
        _MEL_FB = _mel_filters()
    return _MEL_FB


def _get_hann_win() -> np.ndarray:
    global _HANN_WIN
    if _HANN_WIN is None:
        _require_numpy()
        _HANN_WIN = _hann_window_periodic(NFFT)
    return _HANN_WIN


def _frame_signal(seg: np.ndarray, num_frames: int) -> np.ndarray:
    """Extract strided frames [num_frames, NFFT] from 1D float32 array."""
    stride = seg.strides[0]
    return np.lib.stride_tricks.as_strided(
        seg,
        shape=(num_frames, NFFT),
        strides=(HOP * stride, stride),
    )


def extract_mel_rows(padded: np.ndarray, m0: int, m1: int) -> np.ndarray:
    """Compute log10 mel rows m0..m1-1 [m1 - m0, 128] from a reflect-padded signal."""
    _require_numpy()
    if m1 <= m0:
        return np.zeros((0, NMEL), dtype=np.float32)
    count = m1 - m0
    seg = np.ascontiguousarray(padded[m0 * HOP : (m1 - 1) * HOP + NFFT], dtype=np.float32)
    frames = _frame_signal(seg, count) * _get_hann_win()
    spec = np.fft.rfft(frames, n=NFFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.maximum(power @ _get_mel_fb(), 1e-10)
    return np.log10(mel).astype(np.float32)


def extract_mel(wav: np.ndarray) -> Tuple[np.ndarray, int]:
    """[N] float32 16 kHz mono samples -> ([1, T, 128] float32, n_frames)."""
    _require_numpy()
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = wav.shape[0] // HOP
    T = max(100, -(-n // 100) * 100)
    if wav.shape[0] < T * HOP:
        wav = np.pad(wav, (0, T * HOP - wav.shape[0]), mode="constant")
    # Match torch.stft(..., center=True, pad_mode="reflect")[..., :T]
    pad = NFFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    frames = _frame_signal(np.ascontiguousarray(padded, dtype=np.float32), T) * _get_hann_win()
    spec = np.fft.rfft(frames, n=NFFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    x = np.log10(np.maximum(power @ _get_mel_fb(), 1e-10)).astype(np.float32)
    valid = np.arange(T) < n
    if n:
        peak = float(x[valid].max())
        x = (np.maximum(x, peak - 8.0) + 4.0) / 4.0
    x[~valid] = 0.0
    return x[None, :, :].astype(np.float32), n


def _load_audio(data: Union[str, np.ndarray], sampling_rate: int = SR) -> np.ndarray:
    """Load audio from path or numpy array as 16 kHz mono float32."""
    if isinstance(data, np.ndarray):
        wav = data.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        sr = sampling_rate
    else:
        from pythaiasr.typhoon import load_audio

        wav = load_audio(data, target_sr=SR)
        return np.asarray(wav, dtype=np.float32)

    if sr != SR:
        # Linear/polyphase resample via scipy if available, else numpy interp
        try:
            from scipy.signal import resample_poly
            from math import gcd

            g = gcd(sr, SR)
            wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
        except ImportError:
            new_len = int(round(len(wav) * SR / sr))
            x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
    return wav


def _ort_providers(device: str) -> List[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    if device == "cpu":
        return ["CPUExecutionProvider"]
    # auto
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _ends_of(v: np.ndarray, last: bool) -> np.ndarray:
    e = np.nonzero(v)[0]
    return np.array([len(v) - 1], dtype=np.int64) if last and not len(e) else e


def _build_reader_inputs(seg: np.ndarray, k: int, up: int, upmax: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (oh [T, K], slot_idx [P], rep_idx [P]) for syllable_reader.onnx."""
    T = len(seg)
    oh = np.zeros((T, k), dtype=np.float32)
    oh[np.arange(T), seg] = 1.0
    nfr = oh.sum(axis=0).astype(np.int64)
    pl = np.minimum(up + 2 * (nfr // 12), upmax)
    slot_idx = np.repeat(np.arange(k, dtype=np.int64), pl)
    rep_idx = np.concatenate([np.arange(int(p), dtype=np.int64) for p in pl]) if k > 0 else np.zeros(0, dtype=np.int64)
    return oh, slot_idx, rep_idx


class PaxaPoopeyASR:
    """ONNX Runtime engine for Paxa PoopeyASR 50M (FP32, INT8, INT4)."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "auto",
        precision: str = "fp32",
        num_threads: Optional[int] = None,
    ) -> None:
        import onnxruntime as ort

        _require_numpy()
        self.device = device
        self.precision = precision.lower()
        if self.precision not in ("fp32", "int8", "int4"):
            raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'int8', or 'int4'")

        if model_dir is not None:
            files = {
                "front": os.path.join(model_dir, "front.fp32.onnx"),
                "pos": os.path.join(model_dir, "pos.fp32.onnx"),
                "cut": os.path.join(model_dir, "cut.fp32.onnx"),
                "frame_encoder": os.path.join(model_dir, f"frame_encoder.{self.precision}.onnx"),
                "syllable_reader": os.path.join(model_dir, f"syllable_reader.{self.precision}.onnx"),
                "config": os.path.join(model_dir, "config.json"),
            }
        else:
            files = get_paxa_poopeyasr_model_files(precision=self.precision)

        with open(files["config"], "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.chars: List[str] = self.cfg["chars"]
        self.df: int = int(self.cfg["df"])
        self.lf: int = int(self.cfg["lf"])
        self.up: int = int(self.cfg["up"])
        self.upmax: int = int(self.cfg["upmax"])
        self.chunk: int = int(self.cfg.get("chunk_ms", 640)) // 20

        sess_opts = ort.SessionOptions()
        if num_threads is not None:
            sess_opts.intra_op_num_threads = num_threads
        providers = _ort_providers(device)

        self.sess_front = ort.InferenceSession(files["front"], sess_options=sess_opts, providers=providers)
        self.sess_pos = ort.InferenceSession(files["pos"], sess_options=sess_opts, providers=providers)
        self.sess_cut = ort.InferenceSession(files["cut"], sess_options=sess_opts, providers=providers)
        self.sess_fe = ort.InferenceSession(files["frame_encoder"], sess_options=sess_opts, providers=providers)
        self.sess_sr = ort.InferenceSession(files["syllable_reader"], sess_options=sess_opts, providers=providers)

    def _run_front(self, x: np.ndarray, olen: int, base: int = 0) -> np.ndarray:
        return self.sess_front.run(
            None,
            {
                "mel": np.ascontiguousarray(x, dtype=np.float32),
                "olen": np.array(olen, dtype=np.int64),
                "base": np.array(base, dtype=np.int64),
            },
        )[0]

    def _run_pos(self, pr: np.ndarray) -> np.ndarray:
        return self.sess_pos.run(None, {"proj": np.ascontiguousarray(pr, dtype=np.float32)})[0]

    def _run_frame_encoder(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        past: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.sess_fe.run(
            None,
            {
                "x": np.ascontiguousarray(x, dtype=np.float32),
                "mask": np.ascontiguousarray(mask, dtype=np.float32),
                "past": np.ascontiguousarray(past, dtype=np.float32),
            },
        )

    def _run_verdicts(self, hh: np.ndarray, head_idx: int, last: bool) -> np.ndarray:
        if hh.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        if last:
            nxt = np.concatenate([hh[1:], np.zeros((1, hh.shape[1]), dtype=np.float32)], axis=0)
            p = np.concatenate([hh, nxt], axis=-1)
        else:
            if hh.shape[0] < 2:
                return np.zeros(hh.shape[0], dtype=bool)
            p = np.concatenate([hh[:-1], hh[1:]], axis=-1)
        logits = self.sess_cut.run(None, {"pair": np.ascontiguousarray(p, dtype=np.float32)})[0]
        v = logits[:, head_idx] > 0.0
        return v if last else np.r_[v, False]

    def _run_read(self, h: np.ndarray, seg: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        oh, slot_idx, rep_idx = _build_reader_inputs(seg, k, self.up, self.upmax)
        logits = self.sess_sr.run(
            None,
            {
                "h": np.ascontiguousarray(h, dtype=np.float32),
                "oh": oh,
                "slot_idx": slot_idx,
                "rep_idx": rep_idx,
            },
        )[0]
        return logits, slot_idx

    def _decode_text(
        self,
        toks: List[int],
        slots: List[int],
        spans: List[Tuple[int, int]],
    ) -> Dict:
        per: Dict[int, str] = {}
        prev = 0
        for t, k in zip(toks, slots):
            if t != prev and t > 1:
                per[k] = per.get(k, "") + self.chars[t]
            prev = t
        syllables = [
            {
                "start": round(spans[k][0] * 0.02, 2),
                "end": round(spans[k][1] * 0.02, 2),
                "text": per[k],
            }
            for k in sorted(per)
        ]
        return {
            "text": "".join(s["text"] for s in syllables),
            "syllables": syllables,
        }

    def transcribe(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = SR,
        return_timestamps: Optional[Union[bool, str]] = None,
        stream: bool = False,
    ) -> Union[str, Dict]:
        """Transcribe audio file or numpy array.

        If `return_timestamps` is truthy, returns a dict with `text`, `chunks`,
        `timestamps`, and `syllables` (syllable-level start/end times in seconds).
        Otherwise returns the transcription string.
        """
        wav = _load_audio(data, sampling_rate=sampling_rate)
        if stream:
            sess = self.stream()
            sess.feed(wav)
            result = sess.finish()
        else:
            result = self._transcribe_offline(wav)

        if return_timestamps:
            chunks = [
                {
                    "text": s["text"],
                    "timestamp": (s["start"], s["end"]),
                    "start": s["start"],
                    "end": s["end"],
                }
                for s in result["syllables"]
            ]
            return {
                "text": result["text"],
                "chunks": chunks,
                "timestamps": chunks,
                "syllables": result["syllables"],
            }
        return result["text"]

    def _transcribe_offline(self, wav: np.ndarray) -> Dict:
        x, n = extract_mel(wav)
        if n < 2:
            return {"text": "", "syllables": []}
        olen = (n - 1) // 2 + 1
        h = self._run_front(x, olen, base=0)
        T = h.shape[1]
        h = self._run_pos(h)

        # Additive attention mask: [1, 1, T, T], 0.0 for valid keys (< olen), -1e9 for padded keys
        valid_k = np.arange(T) < olen
        mask = np.where(valid_k[None, None, None, :], 0.0, -1e9).astype(np.float32)
        mask = np.broadcast_to(mask, (1, 1, T, T)).copy()
        empty_past = np.zeros((self.lf, 1, 0, self.df), dtype=np.float32)
        h, _ = self._run_frame_encoder(h, mask, empty_past)
        h = h[:, :olen, :]

        ends = _ends_of(self._run_verdicts(h[0], 0, True), True)
        k = len(ends)
        seg = np.minimum(np.searchsorted(ends, np.arange(olen), side="left"), k - 1).astype(np.int64)
        logits, slot = self._run_read(h, seg, k)
        spans = [
            (int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen)
            for j in range(k)
        ]
        return self._decode_text(logits.argmax(axis=-1).tolist(), slot.tolist(), spans)

    def stream(self, peak: Optional[float] = None) -> "PaxaPoopeyStream":
        """Create a live streaming session."""
        return PaxaPoopeyStream(self, peak=peak)


class PaxaPoopeyStream:
    """Live streaming session for PaxaPoopeyASR (640 ms chunks)."""

    def __init__(self, model: PaxaPoopeyASR, peak: Optional[float] = None) -> None:
        self.m = model
        self.ch = model.chunk
        self.fixed = peak
        self.buf = np.zeros(0, dtype=np.float32)
        self.rows = np.zeros((0, NMEL), dtype=np.float32)
        self.peak = -1e9
        self.s = 0
        self.cache = np.zeros((model.lf, 1, 0, model.df), dtype=np.float32)
        self.cc = np.zeros(0, dtype=np.int64)
        self.proj = np.zeros((1, 0, model.df), dtype=np.float32)
        self.states: List[np.ndarray] = []
        self.v = np.zeros(0, dtype=bool)
        self.done = False
        self.toks: List[int] = []
        self.slots: List[int] = []
        self.spans: List[Tuple[int, int]] = []
        self._emitted_len: int = 0

    def _padded(self, end: bool) -> np.ndarray:
        b = self.buf
        if len(b) > 200:
            head = b[1:201][::-1]
        else:
            padded = np.pad(b, (0, 201 - len(b)), mode="constant")
            head = padded[1:201][::-1]
        tail = self._tail(b) if end else b
        return np.concatenate([head, tail])

    def _tail(self, b: np.ndarray) -> np.ndarray:
        N = len(b)
        P = -(-N // SR) * SR
        z = np.pad(b, (0, P - N), mode="constant")
        return np.concatenate([z, z[-201:-1][::-1]])

    def _mel(self, upto: int) -> np.ndarray:
        have = self.rows.shape[0]
        if upto > have:
            r = extract_mel_rows(self._padded(self.done), have, upto)
            self.rows = np.concatenate([self.rows, r], axis=0)
            if self.fixed is None and r.size:
                self.peak = max(self.peak, float(r.max()))
        pk = self.fixed if self.fixed is not None else self.peak
        return ((np.maximum(self.rows[:upto], pk - 8.0) + 4.0) / 4.0)[None, :, :].astype(np.float32)

    def feed(self, piece: np.ndarray) -> Dict:
        self.buf = np.concatenate([self.buf, np.asarray(piece, dtype=np.float32).reshape(-1)])
        while True:
            u1 = (self.s + 1) * self.ch
            if (2 * u1 + 1) * HOP + 200 > len(self.buf) or (2 * u1 + 2) * HOP > len(self.buf):
                break
            self._read(self.s, u1, None)
        return self.m._decode_text(self.toks, self.slots, self.spans)

    def finish(self) -> Dict:
        self.done = True
        n = len(self.buf) // HOP
        olen = (n - 1) // 2 + 1 if n >= 2 else 0
        if olen:
            C = (olen - 1) // self.ch + 1
            while self.s < C:
                self._read(
                    self.s,
                    min((self.s + 1) * self.ch, olen),
                    olen if self.s == C - 1 else None,
                )
        return self.m._decode_text(self.toks, self.slots, self.spans)

    def process_chunk(self, audio_chunk: np.ndarray) -> str:
        """Feed a chunk of 16 kHz mono float32 audio and return newly finalized text."""
        text = self.feed(audio_chunk)["text"]
        delta = text[self._emitted_len :]
        self._emitted_len = len(text)
        return delta

    def flush(self) -> str:
        """Finish the stream and return any remaining finalized text."""
        text = self.finish()["text"]
        delta = text[self._emitted_len :]
        self._emitted_len = len(text)
        return delta

    def _read(self, s: int, u1: int, olen: Optional[int]) -> None:
        ch = self.ch
        last = olen is not None
        u0 = max(0, (s - 1) * ch)
        n = len(self.buf) // HOP
        m0 = max(0, 2 * u0 - 4)
        base = m0 // 2
        upto = min(n, 2 * u1 + 2) if last else 2 * u1 + 2
        x = self._mel(upto)[:, m0:, :]
        need = 2 * (u1 + 1) - m0
        if x.shape[1] < need:
            x = np.pad(x, ((0, 0), (0, need - x.shape[1]), (0, 0)), mode="constant")

        p = self.m._run_front(x, olen if last else 10 ** 9, base)[:, u0 - base : u1 - base, :]
        self.proj = np.concatenate([self.proj[:, :u0, :], p], axis=1)
        lo = max(0, u0 - 30)
        pr = self.proj[:, lo:u1, :]
        h = self.m._run_pos(pr)[:, u0 - lo :, :]

        qc = np.arange(u0, u1) // ch
        kc = np.concatenate([self.cc, qc])
        bool_mask = (qc[:, None] - kc[None, :] <= BACK)[None, None, :, :]
        if last:
            valid_k = np.r_[np.ones(len(self.cc), dtype=bool), np.arange(u0, u1) < olen]
            bool_mask = bool_mask & valid_k[None, None, None, :]
        mask = np.where(bool_mask, 0.0, -1e9).astype(np.float32)

        fin = int((qc < s).sum())
        h, layer_inputs = self.m._run_frame_encoder(h, mask, self.cache)

        if fin:
            self.cache = np.concatenate([self.cache, layer_inputs[:, :, :fin, :]], axis=2)
        self.cc = np.concatenate([self.cc, qc[:fin]])
        keep = self.cc >= s - BACK
        self.cache = self.cache[:, :, keep, :]
        self.cc = self.cc[keep]

        if fin:
            self.states.append(h[0, :fin, :])

        e = olen if last else u1
        w0 = max(0, (s - 1) * ch - 1)
        c0 = w0 // ch
        fs = np.concatenate(self.states[c0:], axis=0)[w0 - c0 * ch :] if s else h[0, :0, :]
        cur = h[0, fin : fin + e - s * ch, :]
        self.v = np.r_[self.v[:w0], self.m._run_verdicts(np.concatenate([fs, cur], axis=0), 1, last)]

        ends = _ends_of(self.v[:e], last)
        m = len(ends) if last else int((ends + 1 < e).sum())
        a = int((ends + 1 < (s - 1) * ch).sum()) if s >= 1 else 0
        z = m if last else (int((ends + 1 < s * ch).sum()) if s >= 1 else 0)
        if z > a:
            s0 = max(a - SLOTS, 0)
            f0 = int(ends[s0 - 1]) + 1 if s0 else 0
            f1 = e if last else int(ends[m - 1]) + 1
            c0 = f0 // ch
            st = np.concatenate(self.states[c0:] + [h[0, fin:, :]], axis=0)[f0 - c0 * ch : f1 - c0 * ch]
            seg = np.minimum(
                np.searchsorted(ends[s0:m] - f0, np.arange(f1 - f0), side="left"),
                m - s0 - 1,
            ).astype(np.int64)
            logits, slot = self.m._run_read(st[None, :, :], seg, m - s0)
            best = logits.argmax(axis=-1)
            for t, k in zip(best, slot):
                if a - s0 <= k < z - s0:
                    self.toks.append(int(t))
                    self.slots.append(int(k) + s0)
            for k in range(a, z):
                self.spans.append(
                    (
                        int(ends[k - 1]) + 1 if k else 0,
                        int(ends[k]) + 1 if k < m - 1 or not last else e,
                    )
                )
        self.s = s + 1


# Friendly aliases
PaxaPoopeyASR50M = PaxaPoopeyASR
PoopeyASR = PaxaPoopeyASR
