# -*- coding: utf-8 -*-
"""Lomasub Open (Distilled Whisper) ONNX Speech Recognition for PyThaiASR.

Pure NumPy + ONNX Runtime implementation (no PyTorch or Transformers required).

Supports:
- Offline audio file & numpy array transcription (including >30s chunked audio)
- INT4 (default: pythainlp/pythaiasr-lomasub-open-onnx-int4) and FP32
  (pythainlp/pythaiasr-lomasub-open-onnx) ONNX models
- Optional segment timestamps (return_timestamps=True)
- Automatic download of ONNX models to ~/pythaiasr-data/
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

from pythaiasr.download import get_lomasub_asr_model_files
from pythaiasr.typhoon import (
    create_mel_filterbank,
    load_audio,
    resample_audio,
)


# ==============================================================================
# 1. Whisper Log-Mel Spectrogram Feature Extractor (Pure NumPy)
# ==============================================================================


def extract_whisper_features(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    chunk_length: int = 30,
) -> np.ndarray:
    """
    Extract 80-channel log-Mel spectrogram features matching OpenAI Whisper /
    Hugging Face ``WhisperFeatureExtractor``.

    :param audio: 1D numpy array of audio samples (float32, 16 kHz).
    :param sample_rate: Sample rate of ``audio`` (resampled to 16000 if different).
    :param n_mels: Number of Mel frequency bins (default: 80).
    :param n_fft: FFT size (default: 400).
    :param hop_length: Hop length in samples (default: 160).
    :param chunk_length: Window length in seconds (default: 30 -> 3000 frames).
    :return: 3D float32 numpy array of shape ``(1, n_mels, chunk_length * 100)``.
    """
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if sample_rate != 16000:
        audio = resample_audio(audio, sample_rate, 16000)
        sample_rate = 16000

    n_samples = chunk_length * sample_rate  # 480000 for 30s
    if len(audio) > n_samples:
        audio = audio[:n_samples]
    elif len(audio) < n_samples:
        audio = np.pad(audio, (0, n_samples - len(audio)), mode="constant")

    # Periodic Hann window (matches torch.hann_window(n_fft, periodic=True))
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft))

    # Reflect-pad signal on both sides by n_fft // 2
    pad = n_fft // 2
    padded = np.pad(audio.astype(np.float64), (pad, pad), mode="reflect")

    # Frame extraction
    try:
        frames = np.lib.stride_tricks.sliding_window_view(padded, window_shape=n_fft)[::hop_length]
    except AttributeError:
        num_frames = 1 + (len(padded) - n_fft) // hop_length
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(num_frames, n_fft),
            strides=(padded.strides[0] * hop_length, padded.strides[0]),
        )

    # Whisper drops the final frame to produce exactly 3000 frames for 480000 samples
    frames = frames[:-1]

    windowed = frames * window
    stft = np.fft.rfft(windowed, n=n_fft, axis=1)
    magnitudes = (np.abs(stft) ** 2).T.astype(np.float32)  # (1 + n_fft // 2, n_frames)

    mel_filters = create_mel_filterbank(
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=sample_rate / 2.0,
    )
    mel_spec = np.matmul(mel_filters, magnitudes)

    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    return log_spec[np.newaxis, :, :].astype(np.float32)


# ==============================================================================
# 2. Pure-Python Whisper Byte-Level BPE Tokenizer Decoder
# ==============================================================================


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 / Whisper byte-to-unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER: Dict[str, int] = {v: k for k, v in _bytes_to_unicode().items()}


class WhisperBPETokenizer:
    """Minimal pure-Python decoder for Whisper ``tokenizer.json`` files."""

    def __init__(self, tokenizer_path: Union[str, Path]) -> None:
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.id_to_token: Dict[int, str] = {}
        self.token_to_id: Dict[str, int] = {}
        self.special_ids: set = set()

        vocab = data.get("model", {}).get("vocab", {})
        for tok, idx in vocab.items():
            idx = int(idx)
            self.id_to_token[idx] = tok
            self.token_to_id[tok] = idx

        for item in data.get("added_tokens", []):
            idx = int(item["id"])
            content = item["content"]
            self.id_to_token[idx] = content
            self.token_to_id[content] = idx
            if item.get("special", False):
                self.special_ids.add(idx)

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs into a UTF-8 string."""
        parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            tid = int(tid)
            if tid in self.special_ids:
                if skip_special_tokens:
                    continue
                _flush_bytes()
                parts.append(self.id_to_token.get(tid, ""))
                continue

            tok = self.id_to_token.get(tid, "")
            if not tok:
                continue

            for ch in tok:
                if ch in _BYTE_DECODER:
                    byte_buf.append(_BYTE_DECODER[ch])
                else:
                    _flush_bytes()
                    parts.append(ch)

        _flush_bytes()
        return "".join(parts)

    def decode_with_timestamps(
        self,
        token_ids: List[int],
        time_offset: float = 0.0,
    ) -> Tuple[str, List[Dict[str, Union[str, float, Tuple[float, float]]]]]:
        """Decode token IDs and extract ``<|t|>`` timestamped chunks."""
        raw = self.decode(token_ids, skip_special_tokens=False)
        text = self.decode(token_ids, skip_special_tokens=True).strip()

        chunks: List[Dict[str, Union[str, float, Tuple[float, float]]]] = []
        matches = list(re.finditer(r"<\|([0-9]+(?:\.[0-9]+)?)\|>", raw))
        for i in range(len(matches) - 1):
            s_time = round(float(matches[i].group(1)) + time_offset, 2)
            e_time = round(float(matches[i + 1].group(1)) + time_offset, 2)
            seg_raw = raw[matches[i].end() : matches[i + 1].start()]
            # Remove any remaining special tokens like <|endoftext|>
            seg_text = re.sub(r"<\|[^|]+\|>", "", seg_raw).strip()
            if seg_text:
                chunks.append(
                    {
                        "text": seg_text,
                        "timestamp": (s_time, e_time),
                        "start": s_time,
                        "end": e_time,
                    }
                )
        return text, chunks


# ==============================================================================
# 3. Lomasub Open Whisper ONNX Inference Engine
# ==============================================================================


class LomasubWhisperASR:
    """ONNX Runtime inference engine for Lomasub Open (Distilled Whisper) ASR."""

    def __init__(
        self,
        encoder_path: Optional[Union[str, Path]] = None,
        decoder_path: Optional[Union[str, Path]] = None,
        decoder_with_past_path: Optional[Union[str, Path]] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None,
        generation_config_path: Optional[Union[str, Path]] = None,
        precision: str = "int4",
        device: str = "auto",
        language: str = "th",
        task: str = "transcribe",
        max_new_tokens: int = 440,
    ) -> None:
        if np is None:
            raise ImportError("numpy is required for LomasubWhisperASR.")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for LomasubWhisperASR. "
                "Install it with: pip install onnxruntime"
            ) from exc

        if (
            encoder_path is None
            or decoder_path is None
            or decoder_with_past_path is None
            or tokenizer_path is None
        ):
            (
                dl_enc,
                dl_dec,
                dl_dec_past,
                dl_tok,
                dl_cfg,
                dl_gen_cfg,
            ) = get_lomasub_asr_model_files(precision=precision)
            encoder_path = encoder_path or dl_enc
            decoder_path = decoder_path or dl_dec
            decoder_with_past_path = decoder_with_past_path or dl_dec_past
            tokenizer_path = tokenizer_path or dl_tok
            config_path = config_path or dl_cfg
            generation_config_path = generation_config_path or dl_gen_cfg

        self.precision = precision
        self.device = device
        self.language = language
        self.task = task
        self.max_new_tokens = max_new_tokens
        self.sample_rate = 16000
        self.chunk_length = 30

        # Load tokenizer
        self.tokenizer = WhisperBPETokenizer(tokenizer_path)

        # Load config & generation_config
        self.config: Dict = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)

        self.generation_config: Dict = {}
        if generation_config_path and os.path.exists(generation_config_path):
            with open(generation_config_path, "r", encoding="utf-8") as f:
                self.generation_config = json.load(f)

        self.num_mel_bins = int(self.config.get("num_mel_bins", 80))
        self.decoder_start_token_id = int(
            self.generation_config.get(
                "decoder_start_token_id",
                self.config.get("decoder_start_token_id", 50258),
            )
        )
        self.eos_token_id = int(
            self.generation_config.get(
                "eos_token_id",
                self.config.get("eos_token_id", 50257),
            )
        )
        self.no_timestamps_token_id = int(
            self.generation_config.get(
                "no_timestamps_token_id",
                self.tokenizer.token_to_id.get("<|notimestamps|>", 50363),
            )
        )
        self.lang_to_id: Dict[str, int] = self.generation_config.get("lang_to_id", {})
        self.task_to_id: Dict[str, int] = self.generation_config.get(
            "task_to_id",
            {"transcribe": 50359, "translate": 50358},
        )
        self.suppress_tokens: List[int] = list(
            self.generation_config.get(
                "suppress_tokens",
                self.config.get("suppress_tokens", []),
            )
            or []
        )
        self.begin_suppress_tokens: List[int] = list(
            self.generation_config.get(
                "begin_suppress_tokens",
                self.config.get("begin_suppress_tokens", [220, 50257]),
            )
            or []
        )
        self.max_target_positions = int(self.config.get("max_target_positions", 448))

        # Execution providers
        providers = self._select_providers(ort, device)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.encoder_session = ort.InferenceSession(
            str(encoder_path), sess_options=sess_opts, providers=providers
        )
        self.decoder_session = ort.InferenceSession(
            str(decoder_path), sess_options=sess_opts, providers=providers
        )
        self.decoder_with_past_session = ort.InferenceSession(
            str(decoder_with_past_path), sess_options=sess_opts, providers=providers
        )

        # Cache input/output names for fast KV-cache loop
        self._dec_past_names = [
            o.name.replace("present.", "past_key_values.")
            for o in self.decoder_session.get_outputs()[1:]
        ]
        self._dec_with_past_input_names = {
            i.name for i in self.decoder_with_past_session.get_inputs()
        }
        self._dec_with_past_out_names = [
            o.name.replace("present.", "past_key_values.")
            for o in self.decoder_with_past_session.get_outputs()[1:]
        ]

    @staticmethod
    def _select_providers(ort, device: str) -> List[str]:
        avail = ort.get_available_providers()
        dev = (device or "auto").lower()
        if dev == "cpu":
            return ["CPUExecutionProvider"]
        if dev.startswith("cuda") or dev == "gpu":
            if "CUDAExecutionProvider" in avail:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]
        # auto
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _build_prompt_ids(
        self,
        language: Optional[str] = None,
        task: Optional[str] = None,
        return_timestamps: bool = False,
    ) -> List[int]:
        lang = language or self.language
        tsk = task or self.task

        prompt = [self.decoder_start_token_id]

        if lang:
            lang_key = lang if lang.startswith("<|") else f"<|{lang}|>"
            lang_id = self.lang_to_id.get(lang_key) or self.tokenizer.token_to_id.get(lang_key)
            if lang_id is not None:
                prompt.append(int(lang_id))

        if tsk:
            task_id = self.task_to_id.get(tsk) or self.tokenizer.token_to_id.get(f"<|{tsk}|>")
            if task_id is not None:
                prompt.append(int(task_id))

        if not return_timestamps:
            prompt.append(self.no_timestamps_token_id)

        return prompt

    def _decode_chunk(
        self,
        input_features: np.ndarray,
        prompt_ids: List[int],
        max_new_tokens: int,
    ) -> List[int]:
        """Run encoder + greedy KV-cache decoder on a single 30s feature chunk."""
        encoder_hidden_states = self.encoder_session.run(
            None, {"input_features": input_features}
        )[0]

        decoder_input_ids = np.array([prompt_ids], dtype=np.int64)
        dec_outs = self.decoder_session.run(
            None,
            {
                "input_ids": decoder_input_ids,
                "encoder_hidden_states": encoder_hidden_states,
            },
        )
        logits = dec_outs[0][0, -1].copy()
        past_kv = list(dec_outs[1:])

        # Apply suppress_tokens and begin_suppress_tokens on first generated token
        if self.suppress_tokens:
            logits[self.suppress_tokens] = -np.inf
        if self.begin_suppress_tokens:
            logits[self.begin_suppress_tokens] = -np.inf

        generated = list(prompt_ids)
        next_token = int(np.argmax(logits))
        generated.append(next_token)

        max_steps = min(max_new_tokens, self.max_target_positions - len(prompt_ids)) - 1
        for _ in range(max(0, max_steps)):
            if next_token == self.eos_token_id:
                break

            feed = {"input_ids": np.array([[next_token]], dtype=np.int64)}
            for name, val in zip(self._dec_past_names, past_kv):
                if name in self._dec_with_past_input_names:
                    feed[name] = val

            out = self.decoder_with_past_session.run(None, feed)
            logits = out[0][0, -1].copy()

            if self.suppress_tokens:
                logits[self.suppress_tokens] = -np.inf

            # Update decoder self-attention KV cache; keep encoder cross-attention KV fixed
            new_dec_kv = dict(zip(self._dec_with_past_out_names, out[1:]))
            past_kv = [
                new_dec_kv.get(name, old_val)
                for name, old_val in zip(self._dec_past_names, past_kv)
            ]

            next_token = int(np.argmax(logits))
            generated.append(next_token)

        return generated

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        sampling_rate: int = 16000,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        task: Optional[str] = None,
        return_timestamps: Optional[Union[bool, str]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Union[str, Dict[str, Union[str, List[Dict]]]]:
        """
        Transcribe an audio file path or 1D numpy waveform array.

        :param audio: Path to audio file or 1D numpy array.
        :param sampling_rate: Sample rate of numpy array input (default: 16000).
        :param sample_rate: Alias for ``sampling_rate``.
        :param language: Language code (default: ``"th"``).
        :param task: ``"transcribe"`` (default) or ``"translate"``.
        :param return_timestamps: If truthy, returns dict with ``text``, ``chunks``, ``timestamps``.
        :param max_new_tokens: Maximum tokens to generate per 30s chunk.
        :return: Transcribed text string or timestamp dictionary.
        """
        sr = sample_rate if sample_rate is not None else sampling_rate
        if isinstance(audio, (str, Path)):
            waveform = load_audio(str(audio), target_sr=self.sample_rate)
            sr = self.sample_rate
        else:
            waveform = np.asarray(audio, dtype=np.float32).flatten()
            if sr != self.sample_rate:
                waveform = resample_audio(waveform, sr, self.sample_rate)
                sr = self.sample_rate

        use_timestamps = bool(return_timestamps)
        max_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        prompt_ids = self._build_prompt_ids(
            language=language,
            task=task,
            return_timestamps=use_timestamps,
        )

        chunk_samples = self.chunk_length * self.sample_rate
        total_samples = len(waveform)
        if total_samples == 0:
            if use_timestamps:
                return {"text": "", "chunks": [], "timestamps": []}
            return ""

        texts: List[str] = []
        all_chunks: List[Dict[str, Union[str, float, Tuple[float, float]]]] = []

        for start_sample in range(0, total_samples, chunk_samples):
            chunk_wav = waveform[start_sample : start_sample + chunk_samples]
            if len(chunk_wav) == 0:
                continue

            time_offset = start_sample / float(self.sample_rate)
            chunk_dur = len(chunk_wav) / float(self.sample_rate)

            feats = extract_whisper_features(
                chunk_wav,
                sample_rate=self.sample_rate,
                n_mels=self.num_mel_bins,
                chunk_length=self.chunk_length,
            )
            token_ids = self._decode_chunk(feats, prompt_ids, max_new_tokens=max_tokens)

            if use_timestamps:
                txt, segs = self.tokenizer.decode_with_timestamps(token_ids, time_offset=time_offset)
                if txt:
                    texts.append(txt)
                if segs:
                    all_chunks.extend(segs)
                elif txt:
                    s_t = round(time_offset, 2)
                    e_t = round(time_offset + chunk_dur, 2)
                    all_chunks.append(
                        {
                            "text": txt,
                            "timestamp": (s_t, e_t),
                            "start": s_t,
                            "end": e_t,
                        }
                    )
            else:
                txt = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                if txt:
                    texts.append(txt)

        full_text = " ".join(texts).strip()
        if use_timestamps:
            return {
                "text": full_text,
                "chunks": all_chunks,
                "timestamps": all_chunks,
            }
        return full_text


# Friendly alias
LomasubASR = LomasubWhisperASR
