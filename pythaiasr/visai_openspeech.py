# -*- coding: utf-8 -*-
"""VISAI OpenSpeech (Offline & Streaming) ONNX Speech Recognition for PyThaiASR.

Supports:
- VISAI-AI/visai-openspeech-offline-flash-preview (FP32, INT8, INT4)
  - Attention Decoder greedy mode (`mode="decoder"`, default)
  - Fast CTC greedy mode (`mode="ctc"`)
- VISAI-AI/visai-openspeech-streaming-flash-preview (FP32, INT8, INT4)
  - Streaming CTC mode (`mode="ctc-stream"`, default)
  - Streaming Attention Decoder mode (`mode="dec-stream"`)
- Multi-lingual (Thai, English, Chinese, and more; automatic or manual `lang`)
- Optional ITN (`itn=True`), punctuation (`pnc=True`), and timestamps (`return_timestamps=True`)
- Long-form audio windowing (energy-based splitting up to 30s windows)
- Pure NumPy + ONNX Runtime inference (no PyTorch required)
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import (
    get_visai_openspeech_offline_model_files,
    get_visai_openspeech_streaming_model_files,
)
from pythaiasr.typhoon import load_audio
from pythaiasr.typhoon_edge import SentencePieceDecoder


# ==============================================================================
# Spec & Detokenizer
# ==============================================================================


class VisaiSpec:
    """Lightweight reader for VISAI OpenSpeech `spec.json`."""

    def __init__(self, data: dict) -> None:
        self.data = data
        self.frontend = data.get("frontend", {})
        self.encoder = data.get("encoder", {})
        self.decoder = data.get("decoder", {})
        self.vocab = data.get("vocab", {})
        self.stream_dec = data.get("stream_dec") or {}

        self.sample_rate = int(self.frontend.get("sample_rate", 16000))
        self.hop_length = int(self.frontend.get("hop_length", 160))
        self.n_fft = int(self.frontend.get("n_fft", 512))
        self.n_mels = int(self.frontend.get("n_mels", 80))
        self.subsampling = int(self.encoder.get("subsampling", 8))

        self.dec_n_layers = int(self.decoder.get("n_layers", 6))
        self.max_prompt_pos = int(self.decoder.get("max_prompt_pos", 64))
        self.max_text_pos = int(self.decoder.get("max_text_pos", 512))

        self.blank_id = int(self.vocab.get("blank", 0))
        self.pad_id = int(self.vocab.get("pad", 1))
        self.eot_id = int(self.vocab.get("eot", 3))
        self.text0 = int(self.vocab.get("text0", 888))
        self.ids: Dict[str, int] = self.vocab.get("ids", {})
        self.ts0 = int(self.ids.get("<|t0|>", 512))

    @classmethod
    def load(cls, path: str) -> "VisaiSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / float(self.hop_length) / float(self.subsampling)

    def prompt(
        self,
        lang: Optional[str] = None,
        itn: bool = False,
        pnc: bool = False,
        timestamps: bool = False,
    ) -> List[int]:
        tokens = ["<|sot|>"]
        if lang and f"<|{lang}|>" in self.ids:
            tokens.append(f"<|{lang}|>")
        tokens.extend(
            [
                "<|transcribe|>",
                "<|itn|>" if itn else "<|noitn|>",
                "<|pnc|>" if pnc else "<|nopnc|>",
                "<|timestamps|>" if timestamps else "<|notimestamps|>",
                "<|nospeakerchange|>",
            ]
        )
        return [int(self.ids[t]) for t in tokens if t in self.ids]


class VisaiDetokenizer:
    """VISAI OpenSpeech SentencePiece detokenizer (filters specials & timestamps)."""

    def __init__(self, tokenizer_path: str, text0: int = 888) -> None:
        self.sp = SentencePieceDecoder(tokenizer_path)
        self.text0 = int(text0)

    def keep(self, token_ids: List[int]) -> List[int]:
        return [int(i) for i in token_ids if int(i) >= 256 and not (512 <= int(i) < self.text0)]

    def decode(self, token_ids: List[int]) -> str:
        kept = self.keep(token_ids)
        if not kept:
            return ""
        return self.sp.decode(kept)


# ==============================================================================
# Audio Windowing & CTC Helpers
# ==============================================================================


def _split_long_audio(
    audio: np.ndarray,
    sr: int = 16000,
    max_seconds: float = 30.0,
    min_seconds: float = 20.0,
) -> List[Tuple[int, np.ndarray]]:
    """Split audio longer than `max_seconds` at low-energy points."""
    max_samples = int(max_seconds * sr)
    if len(audio) <= max_samples:
        return [(0, audio)]

    hop = sr // 100  # 10 ms frames
    lo_frames = max(1, int(min(min_seconds, max_seconds * 0.67) * 100))
    hi_frames = int(max_seconds * 100)

    windows: List[Tuple[int, np.ndarray]] = []
    start = 0
    n = len(audio)
    while start < n:
        remaining = n - start
        if remaining <= max_samples:
            windows.append((start, audio[start:]))
            break

        seg = audio[start : start + max_samples]
        n_frames = len(seg) // hop
        frames = seg[: n_frames * hop].reshape(n_frames, hop).astype(np.float64)
        db = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
        search = db[lo_frames: min(hi_frames, n_frames)]
        if len(search) > 0:
            thr = np.percentile(search, 20)
            low = search <= thr
            best_len, best_mid, run = 0, None, 0
            for idx, is_low in enumerate(low):
                run = run + 1 if is_low else 0
                if run > best_len:
                    best_len, best_mid = run, idx - run // 2
            if best_mid is None or best_len * 10 < 200:
                k = 10
                sm = np.convolve(search, np.ones(k) / k, mode="same") if len(search) >= k else search
                best_mid = int(np.argmin(sm))
            cut = (lo_frames + best_mid) * hop
        else:
            cut = max_samples

        cut = min(max(cut, sr), max_samples)
        windows.append((start, audio[start : start + cut]))
        start += cut

    return windows


def _ctc_collapse_runs(seq: np.ndarray, blank: int = 0) -> List[Tuple[int, int, int]]:
    """Collapse CTC frame IDs into (token_id, start_frame, end_frame) runs."""
    runs: List[Tuple[int, int, int]] = []
    prev = blank
    for t, raw_id in enumerate(seq.tolist()):
        tok = int(raw_id)
        if tok != blank and tok == prev and runs:
            tid, s, _ = runs[-1]
            runs[-1] = (tid, s, t + 1)
        elif tok != blank:
            runs.append((tok, t, t + 1))
        prev = tok
    return runs


def _make_ort_session(path: str, device: str = "auto", num_threads: Optional[int] = None):
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in available):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads is not None:
        sess_opts.intra_op_num_threads = int(num_threads)

    return ort.InferenceSession(path, sess_options=sess_opts, providers=providers)


def _prepare_audio(data: Union[str, np.ndarray], sampling_rate: int, target_sr: int) -> np.ndarray:
    if isinstance(data, str):
        audio = load_audio(data, target_sr=target_sr)
    else:
        audio = np.asarray(data, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sampling_rate != target_sr and len(audio) > 0:
            new_len = int(round(len(audio) * target_sr / float(sampling_rate)))
            x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


# ==============================================================================
# Offline Engine
# ==============================================================================


class VisaiOpenSpeechOffline:
    """VISAI OpenSpeech Offline ONNX inference engine (FP32 / INT8 / INT4)."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        precision: str = "fp32",
        mode: str = "decoder",
        device: str = "auto",
        lang: Optional[str] = None,
        itn: bool = False,
        pnc: bool = False,
        max_new_tokens: int = 448,
        num_threads: Optional[int] = None,
    ) -> None:
        if np is None:
            raise ImportError("numpy is required for VisaiOpenSpeechOffline.")

        self.precision = (precision or "fp32").lower()
        self.mode = (mode or "decoder").lower()
        self.device = device
        self.lang = lang
        self.itn = bool(itn)
        self.pnc = bool(pnc)

        paths = get_visai_openspeech_offline_model_files(
            model_dir=model_dir,
            precision=self.precision,
            mode=self.mode,
        )
        self.spec = VisaiSpec.load(paths["spec"])
        self.detok = VisaiDetokenizer(paths["tokenizer"], text0=self.spec.text0)
        self.max_new_tokens = min(int(max_new_tokens), self.spec.max_text_pos)
        self.sample_rate = self.spec.sample_rate
        self.frame_duration_s = 1.0 / self.spec.frames_per_second

        if self.mode == "ctc":
            self.enc_ctc_sess = _make_ort_session(paths["encoder_ctc"], device=device, num_threads=num_threads)
            self.enc_sess = None
            self.cross_sess = None
            self.prefill_sess = None
            self.step_sess = None
        else:
            self.enc_ctc_sess = None
            self.enc_sess = _make_ort_session(paths["encoder"], device=device, num_threads=num_threads)
            self.cross_sess = _make_ort_session(paths["cross_kv"], device=device, num_threads=num_threads)
            self.prefill_sess = _make_ort_session(paths["dec_prefill"], device=device, num_threads=num_threads)
            self.step_sess = _make_ort_session(paths["dec_step"], device=device, num_threads=num_threads)

    def _decode_window_ctc(
        self,
        audio: np.ndarray,
        offset_s: float = 0.0,
    ) -> Tuple[List[int], List[dict]]:
        audio_in = audio[None, :].astype(np.float32)
        lens_in = np.array([len(audio)], dtype=np.int64)
        out_names = [o.name for o in self.enc_ctc_sess.get_outputs()]
        outputs = dict(zip(out_names, self.enc_ctc_sess.run(out_names, {"audio": audio_in, "audio_lens": lens_in})))
        enc_len = int(outputs["enc_lens"][0])
        ctc_ids = outputs["ctc_ids"][0, :enc_len]
        runs = _ctc_collapse_runs(ctc_ids, blank=self.spec.blank_id)

        token_ids = [r[0] for r in runs]
        chunks = []
        for tid, s_f, e_f in runs:
            txt = self.detok.decode([tid])
            if not txt:
                continue
            s_t = round(offset_s + s_f * self.frame_duration_s, 2)
            e_t = round(offset_s + e_f * self.frame_duration_s, 2)
            chunks.append({"text": txt, "timestamp": (s_t, e_t), "start": s_t, "end": e_t})
        return token_ids, chunks

    def _decode_window_decoder(
        self,
        audio: np.ndarray,
        offset_s: float = 0.0,
        want_timestamps: bool = False,
    ) -> Tuple[List[int], List[dict]]:
        audio_in = audio[None, :].astype(np.float32)
        lens_in = np.array([len(audio)], dtype=np.int64)
        enc_out_names = [o.name for o in self.enc_sess.get_outputs()]
        enc_outputs = dict(
            zip(enc_out_names, self.enc_sess.run(enc_out_names, {"audio": audio_in, "audio_lens": lens_in}))
        )
        enc = enc_outputs["enc"]
        enc_lens = enc_outputs["enc_lens"].astype(np.int64)

        cross_out_names = [o.name for o in self.cross_sess.get_outputs()]
        cross_outputs = self.cross_sess.run(
            cross_out_names,
            {"enc": np.ascontiguousarray(enc, dtype=np.float32), "enc_lens": enc_lens},
        )
        cross_feeds = dict(zip(cross_out_names, cross_outputs))
        L = self.spec.dec_n_layers

        prompt = self.spec.prompt(
            lang=self.lang,
            itn=self.itn,
            pnc=self.pnc,
            timestamps=want_timestamps,
        )
        P = len(prompt)
        prefill_out = self.prefill_sess.run(
            None,
            {"tokens": np.array([prompt], dtype=np.int64), **cross_feeds},
        )
        nxt = int(prefill_out[0][0])
        pk = list(prefill_out[1 : 1 + L])
        pv = list(prefill_out[1 + L : 1 + 2 * L])

        generated: List[int] = []
        t_pos = P
        max_pos = self.spec.max_prompt_pos + self.spec.max_text_pos - 1

        for _ in range(self.max_new_tokens):
            if nxt == self.spec.eot_id:
                break
            generated.append(nxt)
            pos_id = min(self.spec.max_prompt_pos + t_pos - P, max_pos)
            step_feeds = {
                "tokens": np.array([[nxt]], dtype=np.int64),
                "pos": np.array([pos_id], dtype=np.int64),
                **{f"past_k{i}": pk[i] for i in range(L)},
                **{f"past_v{i}": pv[i] for i in range(L)},
                **cross_feeds,
            }
            step_out = self.step_sess.run(None, step_feeds)
            nxt = int(step_out[0][0])
            pk = list(step_out[1 : 1 + L])
            pv = list(step_out[1 + L : 1 + 2 * L])
            t_pos += 1

        chunks: List[dict] = []
        if want_timestamps:
            # Parse <|tK|> timestamp tokens if emitted by the decoder
            cur_start: Optional[float] = None
            cur_ids: List[int] = []
            for tid in generated:
                if self.spec.ts0 <= tid < self.spec.text0:
                    ts_val = round(offset_s + (tid - self.spec.ts0) * self.frame_duration_s, 2)
                    if cur_start is None:
                        cur_start = ts_val
                    else:
                        seg_text = self.detok.decode(cur_ids).strip()
                        if seg_text:
                            chunks.append(
                                {
                                    "text": seg_text,
                                    "timestamp": (cur_start, ts_val),
                                    "start": cur_start,
                                    "end": ts_val,
                                }
                            )
                        cur_ids = []
                        cur_start = None
                else:
                    cur_ids.append(tid)
            if cur_ids:
                seg_text = self.detok.decode(cur_ids).strip()
                if seg_text:
                    s_t = cur_start if cur_start is not None else round(offset_s, 2)
                    e_t = round(offset_s + len(audio) / float(self.sample_rate), 2)
                    chunks.append({"text": seg_text, "timestamp": (s_t, e_t), "start": s_t, "end": e_t})
        return generated, chunks

    def transcribe(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        audio = _prepare_audio(data, sampling_rate=sampling_rate, target_sr=self.sample_rate)
        if len(audio) == 0:
            if return_timestamps:
                return {"text": "", "chunks": [], "timestamps": []}
            return ""

        windows = _split_long_audio(audio, sr=self.sample_rate)
        all_ids: List[int] = []
        all_chunks: List[dict] = []
        want_ts = bool(return_timestamps)

        for start_sample, seg in windows:
            offset_s = start_sample / float(self.sample_rate)
            if self.mode == "ctc":
                ids, chunks = self._decode_window_ctc(seg, offset_s=offset_s)
            else:
                ids, chunks = self._decode_window_decoder(seg, offset_s=offset_s, want_timestamps=want_ts)
            all_ids.extend(ids)
            all_chunks.extend(chunks)

        text = self.detok.decode(all_ids).strip()
        if want_ts:
            if not all_chunks and text:
                dur = round(len(audio) / float(self.sample_rate), 2)
                all_chunks = [{"text": text, "timestamp": (0.0, dur), "start": 0.0, "end": dur}]
            return {"text": text, "chunks": all_chunks, "timestamps": all_chunks}
        return text

    def __call__(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        return self.transcribe(data, sampling_rate=sampling_rate, return_timestamps=return_timestamps)


# ==============================================================================
# Streaming Engine
# ==============================================================================


class _MelStream:
    """Incremental log-mel via exported `frontend.fp32.onnx`."""

    def __init__(self, frontend_sess, n_mels: int = 80, hop: int = 160, n_fft: int = 512) -> None:
        self.sess = frontend_sess
        self.hop = hop
        self.half = n_fft // 2
        self.n_mels = n_mels
        self.buf = np.zeros(0, np.float32)
        self.buf0 = 0
        self.k = 0
        self.n = 0

    def _run(self, a: int, b: int, last: bool) -> np.ndarray:
        seg = self.buf[a - self.buf0 :]
        if not last:
            seg = seg[: (b - 1) * self.hop + self.half - a]
        mel = self.sess.run(
            ["mel"],
            {"audio": seg[None, :].astype(np.float32), "audio_lens": np.array([len(seg)], np.int64)},
        )[0][0]
        drop = (self.k * self.hop - a) // self.hop
        return mel[drop : drop + (b - self.k)]

    def feed(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32).reshape(-1)
        if len(x) == 0:
            return np.zeros((0, self.n_mels), np.float32)
        self.buf = np.concatenate([self.buf, x])
        self.n += len(x)
        b = (self.n - self.half) // self.hop + 1 if self.n >= self.half else 0
        b = min(b, self.n // self.hop + 1)
        if b <= self.k:
            return np.zeros((0, self.n_mels), np.float32)
        a = 0 if self.k < 2 else (self.k - 2) * self.hop
        out = self._run(a, b, last=False)
        self.k = b
        keep = max(0, (self.k - 2) * self.hop)
        self.buf, self.buf0 = self.buf[keep - self.buf0 :], keep
        return out

    def finish(self) -> np.ndarray:
        if self.n == 0:
            return np.zeros((0, self.n_mels), np.float32)
        b = self.n // self.hop + 1
        if b <= self.k:
            return np.zeros((0, self.n_mels), np.float32)
        a = 0 if self.k < 2 else (self.k - 2) * self.hop
        out = self._run(a, b, last=True)
        self.k = b
        return out


class VisaiStreamingSession:
    """Stateful streaming session for `VisaiOpenSpeechStreaming` (compatible with `stream_asr`)."""

    def __init__(self, engine: "VisaiOpenSpeechStreaming") -> None:
        self.engine = engine
        self.mel = _MelStream(
            engine.frontend_sess,
            n_mels=engine.spec.n_mels,
            hop=engine.spec.hop_length,
            n_fft=engine.spec.n_fft,
        )
        self.state = engine._init_encoder_state()
        self.pending = np.zeros((0, engine.spec.n_mels), np.float32)
        self.pos = 0
        self.prev_ctc = engine.spec.blank_id
        self.tokens: List[Tuple[int, int, int]] = []  # (id, start_frame, end_frame)

        # Streaming decoder state (used when mode == "dec-stream")
        self._dec_k = None
        self._dec_v = None
        self._dec_pk = None
        self._dec_pv = None
        self._dec_pos = 0
        self._dec_frames = 0
        self._dec_done = False
        self._dec_prompt = engine.spec.prompt(lang=engine.lang, itn=engine.itn, pnc=engine.pnc, timestamps=False)
        self._dec_hist = list(self._dec_prompt)
        self._dec_out: List[int] = []

    def _run_chunk(self, mel_chunk: np.ndarray, final: bool = False) -> List[int]:
        enc, ctc_ids, n_out, self.state = self.engine._encode_chunk(mel_chunk, self.state, self.pos)
        new_ids: List[int] = []

        if self.engine.mode == "ctc-stream":
            for j, raw_id in enumerate(ctc_ids.tolist()):
                t = self.pos + j
                tok = int(raw_id)
                if tok != self.engine.spec.blank_id and tok == self.prev_ctc and self.tokens:
                    tid, s, _ = self.tokens[-1]
                    self.tokens[-1] = (tid, s, t + 1)
                elif tok != self.engine.spec.blank_id:
                    self.tokens.append((tok, t, t + 1))
                    new_ids.append(tok)
                self.prev_ctc = tok
            self.pos += n_out
            return new_ids

        # dec-stream mode
        self.pos += n_out
        if self._dec_done:
            return []
        if enc.shape[0] > 0:
            k, v = self.engine._dec_cross(enc)
            self._dec_k = k if self._dec_k is None else np.concatenate([self._dec_k, k], axis=3)
            self._dec_v = v if self._dec_v is None else np.concatenate([self._dec_v, v], axis=3)
            self._dec_frames += enc.shape[0]
        if self._dec_frames == 0:
            if final:
                self._dec_done = True
            return []

        P = len(self._dec_prompt)
        first = None
        if self._dec_pos == 0:
            first, self._dec_pk, self._dec_pv = self.engine._dec_prefill(self._dec_prompt, self._dec_k, self._dec_v)
            self._dec_pos = P - 1

        wait_id = int(self.engine.spec.stream_dec.get("wait_id", 37))
        fmt = str(self.engine.spec.stream_dec.get("format", "in"))
        pos_cap = self.engine.spec.max_prompt_pos + self.engine.spec.max_text_pos - 1

        while len(self._dec_out) < self.engine.max_new_tokens:
            if self._dec_pos >= pos_cap:
                self._dec_done = True
                break
            if first is not None:
                nxt, first = first, None
            else:
                pos_id = min(
                    self._dec_pos if self._dec_pos < P else self.engine.spec.max_prompt_pos + self._dec_pos - P,
                    pos_cap,
                )
                nxt, self._dec_pk, self._dec_pv = self.engine._dec_step(
                    self._dec_hist[self._dec_pos],
                    pos_id,
                    self._dec_pk,
                    self._dec_pv,
                    self._dec_k,
                    self._dec_v,
                )
            if nxt == wait_id:
                if final:
                    self._dec_done = True
                    break
                if fmt == "out":
                    self._dec_pk = [x[:, :, :-1] for x in self._dec_pk]
                    self._dec_pv = [x[:, :, :-1] for x in self._dec_pv]
                else:
                    self._dec_hist.append(wait_id)
                    self._dec_pos += 1
                break
            if nxt == self.engine.spec.eot_id:
                self._dec_done = True
                break
            self._dec_out.append(nxt)
            new_ids.append(nxt)
            self._dec_hist.append(nxt)
            self._dec_pos += 1

        return new_ids

    def process_chunk(self, audio_chunk: np.ndarray) -> str:
        """Feed an audio chunk (float32 mono at 16 kHz) and return newly committed text."""
        mel = self.mel.feed(audio_chunk)
        if len(mel):
            self.pending = np.concatenate([self.pending, mel]) if len(self.pending) else mel
        step = 8 * self.engine.chunk_size
        emitted: List[int] = []
        while len(self.pending) >= step:
            m, self.pending = self.pending[:step], self.pending[step:]
            emitted.extend(self._run_chunk(m, final=False))
        return self.engine.detok.decode(emitted) if emitted else ""

    def flush(self) -> str:
        """Flush remaining buffered audio and return trailing text."""
        mel = self.mel.finish()
        if len(mel):
            self.pending = np.concatenate([self.pending, mel]) if len(self.pending) else mel
        step = 8 * self.engine.chunk_size
        emitted: List[int] = []
        while len(self.pending) > step:
            m, self.pending = self.pending[:step], self.pending[step:]
            emitted.extend(self._run_chunk(m, final=False))
        if len(self.pending) > 0:
            emitted.extend(self._run_chunk(self.pending, final=True))
            self.pending = self.pending[:0]
        return self.engine.detok.decode(emitted) if emitted else ""


class VisaiOpenSpeechStreaming:
    """VISAI OpenSpeech Streaming ONNX inference engine (FP32 / INT8 / INT4)."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        precision: str = "fp32",
        mode: str = "ctc-stream",
        chunk_size: int = 5,
        device: str = "auto",
        lang: Optional[str] = None,
        itn: bool = False,
        pnc: bool = False,
        max_new_tokens: int = 448,
        num_threads: Optional[int] = None,
    ) -> None:
        if np is None:
            raise ImportError("numpy is required for VisaiOpenSpeechStreaming.")

        self.precision = (precision or "fp32").lower()
        self.mode = (mode or "ctc-stream").lower()
        self.chunk_size = int(chunk_size)
        self.device = device
        self.lang = lang
        self.itn = bool(itn)
        self.pnc = bool(pnc)

        paths = get_visai_openspeech_streaming_model_files(
            model_dir=model_dir,
            precision=self.precision,
            mode=self.mode,
            chunk_size=self.chunk_size,
        )
        self.spec = VisaiSpec.load(paths["spec"])
        self.detok = VisaiDetokenizer(paths["tokenizer"], text0=self.spec.text0)
        self.max_new_tokens = min(int(max_new_tokens), self.spec.max_text_pos)
        self.sample_rate = self.spec.sample_rate
        self.frame_duration_s = 1.0 / self.spec.frames_per_second

        self.frontend_sess = _make_ort_session(paths["frontend"], device=device, num_threads=num_threads)
        self.enc_chunk_sess = _make_ort_session(paths["encoder_chunk"], device=device, num_threads=num_threads)
        self._enc_inputs = {i.name: i for i in self.enc_chunk_sess.get_inputs()}
        self._enc_state_names = [n for n in self._enc_inputs if n not in ("mel", "n_valid", "pos")]
        self._enc_out_names = [o.name for o in self.enc_chunk_sess.get_outputs()]

        if self.mode == "dec-stream":
            self.dec_cross_sess = _make_ort_session(paths["dec_cross"], device=device, num_threads=num_threads)
            self.dec_prefill_sess = _make_ort_session(paths["dec_prefill"], device=device, num_threads=num_threads)
            self.dec_step_sess = _make_ort_session(paths["dec_step"], device=device, num_threads=num_threads)
        else:
            self.dec_cross_sess = None
            self.dec_prefill_sess = None
            self.dec_step_sess = None

    def _init_encoder_state(self) -> Dict[str, np.ndarray]:
        st: Dict[str, np.ndarray] = {}
        for name in self._enc_state_names:
            inp = self._enc_inputs[name]
            dtype = np.int64 if "int64" in inp.type else np.float32
            st[name] = np.zeros(inp.shape, dtype=dtype)
        return st

    def _encode_chunk(self, mel: np.ndarray, state: Dict[str, np.ndarray], pos: int):
        step = 8 * self.chunk_size
        nv = mel.shape[0]
        if nv < step:
            mel = np.concatenate([mel, np.zeros((step - nv, mel.shape[1]), np.float32)], axis=0)
        outputs = self.enc_chunk_sess.run(
            self._enc_out_names,
            {
                "mel": mel[None].astype(np.float32),
                "n_valid": np.array(nv, np.int64),
                "pos": np.array(pos, np.int64),
                **state,
            },
        )
        o = dict(zip(self._enc_out_names, outputs))
        n_out = int(o["n_out"])
        new_state = {k: o[f"new_{k}"] for k in self._enc_state_names}
        return o["enc"][0, :n_out], o["ctc_ids"][0, :n_out], n_out, new_state

    def _dec_cross(self, enc: np.ndarray):
        n = enc.shape[0]
        k, v, _ = self.dec_cross_sess.run(
            ["cross_k", "cross_v", "cross_add"],
            {"enc": np.ascontiguousarray(enc[None], np.float32), "enc_lens": np.array([n], np.int64)},
        )
        return k, v

    def _dec_cross_feeds(self, k: np.ndarray, v: np.ndarray) -> Dict[str, np.ndarray]:
        L = self.spec.dec_n_layers
        feeds = {f"cross_k{i}": k[i] for i in range(L)}
        feeds.update({f"cross_v{i}": v[i] for i in range(L)})
        feeds["cross_add"] = np.zeros((1, 1, 1, k.shape[3]), np.float32)
        return feeds

    def _dec_prefill(self, prompt: List[int], k: np.ndarray, v: np.ndarray):
        L = self.spec.dec_n_layers
        o = self.dec_prefill_sess.run(
            None,
            {"tokens": np.array([prompt], np.int64), **self._dec_cross_feeds(k, v)},
        )
        return int(o[0][0]), list(o[1 : 1 + L]), list(o[1 + L : 1 + 2 * L])

    def _dec_step(self, token: int, pos_id: int, pk, pv, k: np.ndarray, v: np.ndarray):
        L = self.spec.dec_n_layers
        o = self.dec_step_sess.run(
            None,
            {
                "tokens": np.array([[token]], np.int64),
                "pos": np.array([pos_id], np.int64),
                **{f"past_k{i}": pk[i] for i in range(L)},
                **{f"past_v{i}": pv[i] for i in range(L)},
                **self._dec_cross_feeds(k, v),
            },
        )
        return int(o[0][0]), list(o[1 : 1 + L]), list(o[1 + L : 1 + 2 * L])

    def create_stream(self) -> VisaiStreamingSession:
        """Create a new stateful streaming session."""
        return VisaiStreamingSession(self)

    def transcribe(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        audio = _prepare_audio(data, sampling_rate=sampling_rate, target_sr=self.sample_rate)
        if len(audio) == 0:
            if return_timestamps:
                return {"text": "", "chunks": [], "timestamps": []}
            return ""

        session = self.create_stream()
        session.process_chunk(audio)
        session.flush()

        if self.mode == "ctc-stream":
            all_ids = [t[0] for t in session.tokens]
            text = self.detok.decode(all_ids).strip()
            if return_timestamps:
                chunks = []
                for tid, s_f, e_f in session.tokens:
                    tok_txt = self.detok.decode([tid])
                    if not tok_txt:
                        continue
                    s_t = round(s_f * self.frame_duration_s, 2)
                    e_t = round(e_f * self.frame_duration_s, 2)
                    chunks.append({"text": tok_txt, "timestamp": (s_t, e_t), "start": s_t, "end": e_t})
                return {"text": text, "chunks": chunks, "timestamps": chunks}
            return text

        text = self.detok.decode(session._dec_out).strip()
        if return_timestamps:
            dur = round(len(audio) / float(self.sample_rate), 2)
            chunks = [{"text": text, "timestamp": (0.0, dur), "start": 0.0, "end": dur}] if text else []
            return {"text": text, "chunks": chunks, "timestamps": chunks}
        return text

    def __call__(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        return self.transcribe(data, sampling_rate=sampling_rate, return_timestamps=return_timestamps)


# Friendly aliases
VisaiOpenSpeechASR = VisaiOpenSpeechOffline
VisaiOpenSpeechStreamingASR = VisaiOpenSpeechStreaming
