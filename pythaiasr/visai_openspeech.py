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
- Forced alignment of a known transcript (`VisaiOpenSpeechOffline.align`, CTC head; see visai_align.py)
- Long-form audio windowing (energy-based splitting up to 30s windows)
- Pure NumPy + ONNX Runtime inference (no PyTorch required)
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import (
    VISAI_CTC_IDS_SHA256,
    VISAI_CTC_LP_SHA256,
    _sha256_file,
    get_visai_openspeech_align_model_files,
    get_visai_openspeech_offline_model_files,
    get_visai_openspeech_streaming_model_files,
)
from pythaiasr.typhoon import load_audio
from pythaiasr.typhoon_edge import SentencePieceDecoder

# Forced alignment limits (the same as the VISAI OpenSpeech inference server's defaults)
MAX_ALIGN_TOKENS = 100_000  # tokens one alignment may have (bounds its output and work)
ALIGN_MAX_MB = 1024.0  # working memory one alignment may use (MB); longer audio x transcript must be split
# Windows `align` encodes at once: the inference server's defaults and its long-form windower (visai_window), so
# alignment windows match the server's. `transcribe` is unchanged and keeps its own _split_long_audio.
_WINDOW_MAX_SECONDS = 30.0
_WINDOW_MIN_SECONDS = 20.0


def _verify_ctc_file(path: str) -> None:
    """Refuse a CTC head file that is not the pinned one (checked by SHA-256 before any session is created)."""
    if not os.path.isfile(path) or _sha256_file(path) != VISAI_CTC_LP_SHA256:
        raise RuntimeError(
            f"{path}: not the pinned CTC head (SHA-256 {VISAI_CTC_LP_SHA256}); delete it and align again to download "
            "a verified copy"
        )


def _require_align_deps() -> None:
    """Forced alignment tokenizes with the model's SentencePiece (and its protobuf output for unusual text)."""
    for mod, pkg in (("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")):
        try:
            __import__(mod)
        except ImportError:
            raise ImportError(
                f"forced alignment needs the {pkg} package: pip install pythaiasr[align]"
            ) from None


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
    """VISAI OpenSpeech Offline ONNX inference engine (FP32 / INT8 / INT4).

    `mode` is "decoder" (attention decoder, default), "ctc" (CTC greedy) or "align" (forced alignment only: loads the
    tokenizer now and the full encoder plus the CTC log-probability head on the first `align` call; no transcription).
    """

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
        self.model_dir = model_dir
        self.num_threads = num_threads
        # forced alignment (align): the CTC log-prob graph and the CTC head row of each token id, loaded on first use
        self.ctc_lp_sess = None
        self._ctc_row_map: Optional[Dict[int, int]] = None
        self.align_max_mb = ALIGN_MAX_MB
        self._align_lock = threading.Lock()

        if self.mode == "align":  # alignment only: the tokenizer and spec now, the graphs on the first align call
            paths = get_visai_openspeech_align_model_files(
                model_dir=model_dir, precision=self.precision, keys=("spec", "tokenizer")
            )
        else:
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
        self._files_dir = os.path.dirname(os.path.abspath(paths["spec"]))

        if self.mode == "align":
            self.enc_ctc_sess = None
            self.enc_sess = None
            self.cross_sess = None
            self.prefill_sess = None
            self.step_sess = None
        elif self.mode == "ctc":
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
        if self.mode == "align":
            raise ValueError("this engine was built for forced alignment only (mode='align'); use mode='decoder' or "
                             "'ctc' to transcribe")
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

    # --------------------------------------------------------------------------
    # Forced alignment
    # --------------------------------------------------------------------------

    @property
    def _ctc_row(self) -> Dict[int, int]:
        """Full-vocabulary token id -> row of the CTC head (row 0 is blank), from spec.json `vocab.ctc_ids`."""
        if self._ctc_row_map is None:
            self._ctc_row_map = {int(v): r for r, v in enumerate(self.spec.vocab.get("ctc_ids") or [])}
        return self._ctc_row_map

    def _init_align(self) -> None:
        """Load what alignment needs on first use: the full encoder (already loaded in decoder mode; ctc and align
        modes load it now, never the CTC-only encoder) and the CTC log-probability graph, downloaded next to the
        other model files when missing. Thread-safe: concurrent first calls load each graph once."""
        if self.enc_sess is not None and self.ctc_lp_sess is not None:
            return
        with self._align_lock:
            if self.enc_sess is not None and self.ctc_lp_sess is not None:
                return
            keys = tuple(k for k, have in (("encoder", self.enc_sess), ("ctc_lp", self.ctc_lp_sess)) if have is None)
            paths = get_visai_openspeech_align_model_files(model_dir=self._files_dir, precision=self.precision,
                                                           keys=keys)
            ctc_lp = None
            if "ctc_lp" in keys:
                _verify_ctc_file(paths["ctc_lp"])  # hashed before any session is created from it
                ctc_lp = _make_ort_session(paths["ctc_lp"], device=self.device, num_threads=self.num_threads)
                self._check_ctc_head(ctc_lp, paths["ctc_lp"])
            if "encoder" in keys:
                self.enc_sess = _make_ort_session(paths["encoder"], device=self.device, num_threads=self.num_threads)
            if ctc_lp is not None:
                self.ctc_lp_sess = ctc_lp

    def _check_ctc_head(self, sess, path: str) -> None:
        """The (verified, pinned) CTC head must have one output row per `vocab.ctc_ids` entry of spec.json, and the
        ids must be the pinned vocabulary rows. A mismatch means spec.json and ctc_lp.fp32.onnx come from different
        model versions, and every alignment would use the wrong rows."""
        ids = [int(v) for v in (self.spec.vocab.get("ctc_ids") or [])]
        rows = sess.get_outputs()[0].shape[-1]
        if isinstance(rows, int) and rows != len(ids):
            raise RuntimeError(
                f"{path} has {rows} CTC rows but spec.json lists {len(ids)} vocab.ctc_ids: the spec and the CTC head "
                "come from different model versions"
            )
        digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        if digest != VISAI_CTC_IDS_SHA256:
            raise RuntimeError(
                "spec.json vocab.ctc_ids do not match the vocabulary rows of the pinned CTC head "
                "(ctc_lp.fp32.onnx): use the spec.json of the same model version"
            )

    def _piece_text(self, v: int) -> str:
        """One token as text: a text piece with its word-start marker as a space; a byte piece or special token by
        its piece name (Thai characters are often several byte-fallback tokens)."""
        sp = self.detok.sp
        p = sp.id_to_piece(int(v)) if 0 <= int(v) < sp.vocab_size else f"<{int(v)}>"
        return p.replace("▁", " ") if int(v) >= self.spec.text0 else p

    # Ported from the VISAI OpenSpeech inference server's runtime.Engine.align
    # (https://github.com/visai-ai/visai-openspeech-inference-server, Apache License, Version 2.0). Differences: the
    # cheap checks (dependencies, empty text or audio, tokens, frames, memory) all run before any ONNX graph is loaded
    # or downloaded (spec.json and the tokenizer are already loaded), the CTC head file is verified by SHA-256 before
    # it is loaded, and errors are AlignError instead of the server's InputError.
    def align(
        self,
        data: Union[str, np.ndarray],
        text: str,
        sampling_rate: int = 16000,
        levels: Union[str, Tuple[str, ...], List[str]] = ("word", "char"),
        punct: bool = False,
    ) -> dict:
        """Force-align a known transcript to audio with the model's CTC head and return when each word, character
        and (optionally) token is spoken.

        The audio is cut into windows the way the VISAI OpenSpeech inference server cuts them (visai_window: at most
        30 s each, cut at pauses, a short last window merged or re-cut); each window is encoded and its CTC
        log-probabilities computed; only blank and the transcript's CTC rows are kept, the windows' frames are joined
        in time order, and one Viterbi path places every token of the transcript.

        :param data: path of an audio file or a mono float32 numpy array
        :param str text: the transcript of the audio
        :param int sampling_rate: sample rate of `data` when it is an array (resampled to 16 kHz)
        :param levels: any of "word", "char", "token" (a tuple / list, or a comma separated string)
        :param bool punct: align punctuation and symbols as written (default False: they are left out of the
            alignment and returned as zero-length, unaligned points)
        :return: dict with `ok`, `frame_seconds`, `windows`, `score`, `tokens_aligned`, `tokens_unaligned` and,
            per level, `words` / `chars` / `tokens` (see the README section "Forced alignment")
        :raises AlignError: the transcript or audio is empty, the transcript has more tokens than the audio has
            frames, has no alignment on this audio, or is too long to align in one pass (split the audio and its
            transcript)
        :raises ImportError: sentencepiece or protobuf is missing (pip install pythaiasr[align])
        """
        from pythaiasr import visai_align as al
        from pythaiasr import visai_window

        # Cheap checks first: nothing below loads or downloads a graph until the alignment is known to be possible.
        levels = _align_levels(levels)
        _require_align_deps()
        if not isinstance(text, str) or not text.strip():
            raise al.AlignError("the transcript is empty")
        orig, view_map = text, None
        if not punct:  # align what is spoken: punctuation / symbols left out of the target
            text, view_map = al.spoken_view(orig)
            if not text.strip():
                raise al.AlignError("nothing to align: the transcript has only punctuation and symbols")
        x = _prepare_audio(data, sampling_rate=sampling_rate, target_sr=self.sample_rate)
        if len(x) == 0:
            raise al.AlignError("the audio is empty")
        sp = getattr(self.detok.sp, "_sp", None)
        if sp is None:
            raise ImportError("forced alignment needs the sentencepiece package: pip install pythaiasr[align]")
        sr = self.sample_rate

        toks = al.tokenize(sp, text)
        if len(toks) > MAX_ALIGN_TOKENS:
            raise al.AlignError(
                f"the transcript has {len(toks)} tokens; at most {MAX_ALIGN_TOKENS} align in one call: split it"
            )
        keep = al.alignable(toks, text, self._ctc_row, punct)
        rows = [self._ctc_row[toks[k]["id"]] for k in keep]
        if not rows:
            raise al.AlignError("nothing to align: the transcript has no tokens the model's CTC head can write")
        fs = 1.0 / self.spec.frames_per_second
        need = al.min_frames(rows)
        if need * fs > len(x) / sr + _WINDOW_MAX_SECONDS:  # hopeless even before encoding: say so early
            raise al.AlignError(
                f"the transcript needs at least {need} frames ({need * fs:.1f} s of audio) and the "
                f"audio is {len(x) / sr:.1f} s"
            )
        cuts = visai_window.windows(x, _WINDOW_MAX_SECONDS, _WINDOW_MIN_SECONDS, sr=sr)
        # Only blank and the transcript's CTC rows are kept from each window's output (the CTC graph returns every
        # vocabulary row). Working memory, all allocated for `cap` frames (the most the windows can give) before any
        # encoding: the kept log-probs (4 bytes x kept rows, blank included), two float64 time arrays (16 bytes)
        # and the Viterbi back-pointers (2 x tokens + 1 bytes), per frame; align_max_mb bounds the sum.
        used = np.asarray([0, *dict.fromkeys(rows)], np.int64)
        row_map = {int(r): i for i, r in enumerate(used)}
        compact_rows = [row_map[r] for r in rows]
        hop = self.spec.hop_length * self.spec.subsampling
        cap = sum((b - a) // hop + 2 for a, b in cuts)  # at least the frames the windows can give
        per_frame = 4 * len(used) + 16 + (2 * len(rows) + 1)
        if max(cap, need) * per_frame > self.align_max_mb * 2 ** 20:  # over the limit before any encoding
            raise al.AlignError(
                "too long to align in one pass (audio length x transcript tokens over the align_max_mb limit): "
                "split the audio and its transcript into shorter parts"
            )
        if need > cap:  # more tokens than the windows can have frames: impossible before encoding anything
            raise al.AlignError(
                f"the transcript needs at least {need} frames ({need * fs:.1f} s of audio) and the "
                f"audio has at most {cap} ({cap * fs:.1f} s): is it the transcript of this audio?"
            )

        self._init_align()
        enc_sess, ctc_lp_sess = self.enc_sess, self.ctc_lp_sess
        lp = np.empty((cap, len(used)), np.float32)
        tstart, tend = np.empty(cap, np.float64), np.empty(cap, np.float64)
        T = 0
        for a, b in cuts:
            enc, elen = enc_sess.run(
                ["enc", "enc_lens"],
                {"audio": x[None, a:b].astype(np.float32), "audio_lens": np.array([b - a], dtype=np.int64)},
            )
            n = int(elen[0])
            if n <= 0:
                continue
            full = ctc_lp_sess.run(["ctc_logp"], {"enc": np.ascontiguousarray(enc[0:1, :n], np.float32)})[0][0]
            if T + n > cap:  # the encoder gave more frames than its window length allows
                raise RuntimeError("encoder returned more frames than its window length allows")
            lp[T:T + n] = full[:, used]
            del full
            ts = a / sr + np.arange(n, dtype=np.float64) * fs
            tstart[T:T + n] = np.minimum(ts, b / sr)  # a padded last frame stays inside its window
            tend[T:T + n] = np.minimum(ts + fs, b / sr)
            T += n
        if T == 0:
            raise al.AlignError("the audio is too short to align")
        lp, tstart, tend = lp[:T], tstart[:T], tend[:T]
        if need > T:
            raise al.AlignError(
                f"the transcript needs at least {need} frames ({need * fs:.1f} s of audio) and the "
                f"audio has {T} ({T * fs:.1f} s): is it the transcript of this audio?"
            )
        first, last, ok = al.viterbi(lp, compact_rows)
        if not ok:
            raise al.AlignError("no alignment fits this audio and transcript")
        al.token_times(toks, keep, first, last, lp, compact_rows, tstart, tend, text)
        chars = al.char_times(text, toks) if "word" in levels or "char" in levels else None
        if view_map is not None:  # back to the caller's text: offsets, and the dropped characters
            chars = al.from_view(orig, view_map, chars, toks)
            text = orig
        out = {
            "ok": True,
            "frame_seconds": round(fs, 4),
            "windows": len(cuts),
            "score": round(float(np.mean([toks[k]["score"] for k in keep])), 4),
            "tokens_aligned": len(keep),
            "tokens_unaligned": len(toks) - len(keep),
        }
        if "word" in levels:
            out["words"] = al.word_times(text, chars)
        if "char" in levels:
            out["chars"] = chars
        if "token" in levels:
            out["tokens"] = [
                {
                    "text": self._piece_text(t["id"]),
                    "char_start": t["char_start"],
                    "char_end": t["char_end"],
                    "start": None if t["start"] is None else round(t["start"], 3),
                    "end": None if t["end"] is None else round(t["end"], 3),
                    "aligned": t["aligned"],
                    "score": None if t["score"] is None else round(t["score"], 4),
                }
                for t in toks
            ]
        return out

    def __call__(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16000,
        return_timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        return self.transcribe(data, sampling_rate=sampling_rate, return_timestamps=return_timestamps)


def _align_levels(levels) -> Tuple[str, ...]:
    """Alignment levels as a tuple: a comma separated string ("word,char") or any iterable of "word" / "char" /
    "token"; None means the default ("word", "char")."""
    from pythaiasr import visai_align as al

    if levels is None or isinstance(levels, str):
        return al.parse_levels(levels)
    lv = tuple(dict.fromkeys(str(x).strip().lower() for x in levels if str(x).strip()))
    if not lv or any(x not in al.LEVELS for x in lv):
        raise ValueError(f"levels must be a non-empty list of {list(al.LEVELS)}")
    return lv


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
