# -*- coding: utf-8 -*-
import os
import sys
import shutil
import tempfile
import hashlib
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_MODEL_URLS = {
    "encoder": "https://huggingface.co/wannaphong/typhoon-asr-realtime-onnx/resolve/main/encoder-fastconformer-quran-ar.onnx",
    "decoder": "https://huggingface.co/wannaphong/typhoon-asr-realtime-onnx/resolve/main/decoder_joint-fastconformer-quran-ar.onnx",
    "vocab": "https://huggingface.co/wannaphong/typhoon-asr-realtime-onnx/resolve/main/tokenizer/vocab.json",
    "metadata": "https://huggingface.co/wannaphong/typhoon-asr-realtime-onnx/resolve/main/export_metadata.json",
}

DEFAULT_FILENAMES = {
    "encoder": "encoder-fastconformer-quran-ar.onnx",
    "decoder": "decoder_joint-fastconformer-quran-ar.onnx",
    "vocab": "vocab.json",
    "metadata": "export_metadata.json",
}

DEFAULT_DIARIZATION_URLS = {
    "segmentation": "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/main/onnx/model.onnx",
}

DEFAULT_DIARIZATION_FILENAMES = {
    "segmentation": "segmentation-3.0.onnx",
}

DEFAULT_NEMOTRON_DIARIZATION_URLS = {
    "preprocessor": "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/preprocessor_core.onnx",
    "model_int8": "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/model.int8.onnx",
    "model_fp32": "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/model.onnx",
    "constants": "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/constants.npz",
}

DEFAULT_NEMOTRON_DIARIZATION_FILENAMES = {
    "preprocessor": "preprocessor_core.onnx",
    "model_int8": "model.int8.onnx",
    "model_fp32": "model.onnx",
    "constants": "constants.npz",
}

DEFAULT_TYPHOON_NEMOTRON_ASR_URLS_INT4 = {
    "encoder": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx/resolve/main/encoder.onnx",
    "decoder": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx/resolve/main/decoder.onnx",
    "joint": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx/resolve/main/joint.onnx",
    "vocab": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx/resolve/main/tokens.txt",
    "config": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx/resolve/main/nemotron_onnx_config.json",
}

DEFAULT_TYPHOON_NEMOTRON_ASR_URLS_FP32 = {
    "encoder": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/encoder.onnx",
    "encoder_data": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/encoder.onnx.data",
    "decoder": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/decoder.onnx",
    "joint": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/joint.onnx",
    "vocab": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/tokens.txt",
    "config": "https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx/resolve/main/nemotron_onnx_config.json",
}

DEFAULT_TYPHOON_NEMOTRON_ASR_URLS = DEFAULT_TYPHOON_NEMOTRON_ASR_URLS_INT4

DEFAULT_TYPHOON_NEMOTRON_ASR_FILENAMES = {
    "encoder": "encoder.onnx",
    "encoder_data": "encoder.onnx.data",
    "decoder": "decoder.onnx",
    "joint": "joint.onnx",
    "vocab": "tokens.txt",
    "config": "nemotron_onnx_config.json",
}

# Backward compatibility aliases
DEFAULT_NEMOTRON_ASR_URLS_INT4 = DEFAULT_TYPHOON_NEMOTRON_ASR_URLS_INT4
DEFAULT_NEMOTRON_ASR_URLS_FP32 = DEFAULT_TYPHOON_NEMOTRON_ASR_URLS_FP32
DEFAULT_NEMOTRON_ASR_URLS = DEFAULT_TYPHOON_NEMOTRON_ASR_URLS
DEFAULT_NEMOTRON_ASR_FILENAMES = DEFAULT_TYPHOON_NEMOTRON_ASR_FILENAMES

DEFAULT_LOMASUB_ASR_URLS_INT4 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/encoder_model.onnx",
    "decoder": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/decoder_model.onnx",
    "decoder_with_past": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/decoder_with_past_model.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/tokenizer.json",
    "config": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/config.json",
    "generation_config": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4/resolve/main/generation_config.json",
}

DEFAULT_LOMASUB_ASR_URLS_FP32 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/encoder_model.onnx",
    "decoder": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/decoder_model.onnx",
    "decoder_with_past": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/decoder_with_past_model.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/tokenizer.json",
    "config": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/config.json",
    "generation_config": "https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx/resolve/main/generation_config.json",
}

DEFAULT_LOMASUB_ASR_URLS = DEFAULT_LOMASUB_ASR_URLS_INT4

DEFAULT_LOMASUB_ASR_FILENAMES = {
    "encoder": "encoder_model.onnx",
    "decoder": "decoder_model.onnx",
    "decoder_with_past": "decoder_with_past_model.onnx",
    "tokenizer": "tokenizer.json",
    "config": "config.json",
    "generation_config": "generation_config.json",
}

DEFAULT_TYPHOON_EDGE_ASR_URLS_INT8 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/encoder.int8.onnx",
    "decoder_joint": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/decoder_joint.int8.onnx",
    "ctc_head": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/ctc_head.int8.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/tokenizer.model",
    "config": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/config.json",
}

DEFAULT_TYPHOON_EDGE_ASR_URLS_FP32 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/encoder.onnx",
    "decoder_joint": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/decoder_joint.onnx",
    "ctc_head": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/ctc_head.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/tokenizer.model",
    "config": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-onnx/resolve/main/config.json",
}

DEFAULT_TYPHOON_EDGE_ASR_URLS = DEFAULT_TYPHOON_EDGE_ASR_URLS_INT8

DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_INT8 = {
    "encoder": "encoder.int8.onnx",
    "decoder_joint": "decoder_joint.int8.onnx",
    "ctc_head": "ctc_head.int8.onnx",
    "tokenizer": "tokenizer.model",
    "config": "config.json",
}

DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_FP32 = {
    "encoder": "encoder.onnx",
    "decoder_joint": "decoder_joint.onnx",
    "ctc_head": "ctc_head.onnx",
    "tokenizer": "tokenizer.model",
    "config": "config.json",
}

DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_INT4 = {
    "encoder": "encoder.int4.onnx",
    "decoder_joint": "decoder_joint.int4.onnx",
    "ctc_head": "ctc_head.int4.onnx",
    "tokenizer": "tokenizer.model",
    "config": "config.json",
}

DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_INT8 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/encoder.int8.onnx",
    "decoder_joint": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/decoder_joint.int8.onnx",
    "ctc_head": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/ctc_head.int8.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/tokenizer.model",
    "config": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/config.json",
}

DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_INT4 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/encoder.int4.onnx",
    "decoder_joint": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/decoder_joint.int4.onnx",
    "ctc_head": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/ctc_head.int4.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/tokenizer.model",
    "config": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/config.json",
}

DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_FP32 = {
    "encoder": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/encoder.onnx",
    "decoder_joint": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/decoder_joint.onnx",
    "ctc_head": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/ctc_head.onnx",
    "tokenizer": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/tokenizer.model",
    "config": "https://huggingface.co/pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx/resolve/main/config.json",
}

DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS = DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_INT8

# ==============================================================================
# VISAI OpenSpeech Offline & Streaming ONNX Models
# ==============================================================================

_VISAI_OFFLINE_FP32_BASE = "https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx/resolve/main"
_VISAI_OFFLINE_QUANT_BASE = "https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx/resolve/main"

_VISAI_STREAMING_FP32_BASE = "https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx/resolve/main"
_VISAI_STREAMING_QUANT_BASE = "https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx/resolve/main"


def _build_visai_offline_urls(base_url: str, precision: str) -> Dict[str, str]:
    return {
        "encoder": f"{base_url}/encoder5.{precision}.onnx",
        "encoder_ctc": f"{base_url}/encoder5_ctc.{precision}.onnx",
        "cross_kv": f"{base_url}/cross_kv3.{precision}.onnx",
        "dec_prefill": f"{base_url}/dec_prefill_argmax.{precision}.onnx",
        "dec_step": f"{base_url}/dec_lean_argmax.{precision}.onnx",
        "spec": f"{base_url}/spec.json",
        "tokenizer": f"{base_url}/tokenizer.model",
    }


def _build_visai_offline_filenames(precision: str) -> Dict[str, str]:
    return {
        "encoder": f"encoder5.{precision}.onnx",
        "encoder_ctc": f"encoder5_ctc.{precision}.onnx",
        "cross_kv": f"cross_kv3.{precision}.onnx",
        "dec_prefill": f"dec_prefill_argmax.{precision}.onnx",
        "dec_step": f"dec_lean_argmax.{precision}.onnx",
        "spec": "spec.json",
        "tokenizer": "tokenizer.model",
    }


DEFAULT_VISAI_OFFLINE_URLS_FP32 = _build_visai_offline_urls(_VISAI_OFFLINE_FP32_BASE, "fp32")
DEFAULT_VISAI_OFFLINE_URLS_INT8 = _build_visai_offline_urls(_VISAI_OFFLINE_QUANT_BASE, "int8")
DEFAULT_VISAI_OFFLINE_URLS_INT4 = _build_visai_offline_urls(_VISAI_OFFLINE_QUANT_BASE, "int4")
DEFAULT_VISAI_OFFLINE_URLS = DEFAULT_VISAI_OFFLINE_URLS_FP32

DEFAULT_VISAI_OFFLINE_FILENAMES_FP32 = _build_visai_offline_filenames("fp32")
DEFAULT_VISAI_OFFLINE_FILENAMES_INT8 = _build_visai_offline_filenames("int8")
DEFAULT_VISAI_OFFLINE_FILENAMES_INT4 = _build_visai_offline_filenames("int4")


def _build_visai_streaming_urls(base_url: str, precision: str, chunk_size: int = 5) -> Dict[str, str]:
    return {
        "frontend": f"{base_url}/frontend.fp32.onnx",
        "encoder_chunk": f"{base_url}/encoder_chunk_c{chunk_size}.{precision}.onnx",
        "dec_cross": f"{base_url}/dec_stream_cross.{precision}.onnx",
        "dec_prefill": f"{base_url}/dec_stream_prefill.{precision}.onnx",
        "dec_step": f"{base_url}/dec_stream_step.{precision}.onnx",
        "spec": f"{base_url}/spec.json",
        "tokenizer": f"{base_url}/tokenizer.model",
    }


def _build_visai_streaming_filenames(precision: str, chunk_size: int = 5) -> Dict[str, str]:
    return {
        "frontend": "frontend.fp32.onnx",
        "encoder_chunk": f"encoder_chunk_c{chunk_size}.{precision}.onnx",
        "dec_cross": f"dec_stream_cross.{precision}.onnx",
        "dec_prefill": f"dec_stream_prefill.{precision}.onnx",
        "dec_step": f"dec_stream_step.{precision}.onnx",
        "spec": "spec.json",
        "tokenizer": "tokenizer.model",
    }


DEFAULT_VISAI_STREAMING_URLS_FP32 = _build_visai_streaming_urls(_VISAI_STREAMING_FP32_BASE, "fp32")
DEFAULT_VISAI_STREAMING_URLS_INT8 = _build_visai_streaming_urls(_VISAI_STREAMING_QUANT_BASE, "int8")
DEFAULT_VISAI_STREAMING_URLS_INT4 = _build_visai_streaming_urls(_VISAI_STREAMING_QUANT_BASE, "int4")
DEFAULT_VISAI_STREAMING_URLS = DEFAULT_VISAI_STREAMING_URLS_FP32

# ==============================================================================
# Paxa PoopeyASR 50M ONNX Models (FP32, INT8, INT4)
# ==============================================================================

_PAXA_POOPEYASR_BASE = "https://huggingface.co/pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx/resolve/main"


def _build_paxa_poopeyasr_urls(base_url: str, precision: str) -> Dict[str, str]:
    return {
        "front": f"{base_url}/front.fp32.onnx",
        "pos": f"{base_url}/pos.fp32.onnx",
        "cut": f"{base_url}/cut.fp32.onnx",
        "frame_encoder": f"{base_url}/frame_encoder.{precision}.onnx",
        "syllable_reader": f"{base_url}/syllable_reader.{precision}.onnx",
        "config": f"{base_url}/config.json",
    }


def _build_paxa_poopeyasr_filenames(precision: str) -> Dict[str, str]:
    return {
        "front": "front.fp32.onnx",
        "pos": "pos.fp32.onnx",
        "cut": "cut.fp32.onnx",
        "frame_encoder": f"frame_encoder.{precision}.onnx",
        "syllable_reader": f"syllable_reader.{precision}.onnx",
        "config": "config.json",
    }


DEFAULT_PAXA_POOPEYASR_URLS_FP32 = _build_paxa_poopeyasr_urls(_PAXA_POOPEYASR_BASE, "fp32")
DEFAULT_PAXA_POOPEYASR_URLS_INT8 = _build_paxa_poopeyasr_urls(_PAXA_POOPEYASR_BASE, "int8")
DEFAULT_PAXA_POOPEYASR_URLS_INT4 = _build_paxa_poopeyasr_urls(_PAXA_POOPEYASR_BASE, "int4")
DEFAULT_PAXA_POOPEYASR_URLS = DEFAULT_PAXA_POOPEYASR_URLS_FP32




def get_pythaiasr_path() -> str:
    """
    Get root user data path for pythaiasr (~/pythaiasr-data).

    Can be customized via environment variable `PYTHAIASR_DATA_DIR` or `PYTHAIASR_CACHE_DIR`.
    """
    env_path = os.environ.get("PYTHAIASR_DATA_DIR") or os.environ.get("PYTHAIASR_CACHE_DIR")
    if env_path:
        path = os.path.abspath(os.path.expanduser(env_path))
    else:
        path = os.path.join(os.path.expanduser("~"), "pythaiasr-data")
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass
    return path


def download_file(url: str, dest_path: str, chunk_size: int = 1024 * 1024) -> str:
    """
    Download a file from `url` to `dest_path` with progress indication.
    Downloads to a temporary file first and renames upon completion.
    """
    dest_path = os.path.abspath(dest_path)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    filename = os.path.basename(dest_path)
    # a temp file unique to this call, so concurrent downloads of the same file (threads or processes) never share one
    fd, temp_path = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=os.path.dirname(dest_path))
    os.close(fd)

    print(f"Downloading {filename} from {url} ...")

    try:
        # Try using requests if available
        try:
            import requests
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total_size = int(resp.headers.get("content-length", 0))
                downloaded = 0
                with open(temp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                percent = (downloaded / total_size) * 100
                                mb_down = downloaded / (1024 * 1024)
                                mb_total = total_size / (1024 * 1024)
                                sys.stdout.write(f"\r  [{percent:5.1f}%] {mb_down:6.1f} / {mb_total:6.1f} MB")
                                sys.stdout.flush()
            if total_size > 0:
                sys.stdout.write("\n")
        except ImportError:
            # Fallback to urllib.request
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "PyThaiASR/1.3"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(temp_path, "wb") as f:
                total_size = int(resp.headers.get("content-length", 0))
                downloaded = 0
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        mb_down = downloaded / (1024 * 1024)
                        mb_total = total_size / (1024 * 1024)
                        sys.stdout.write(f"\r  [{percent:5.1f}%] {mb_down:6.1f} / {mb_total:6.1f} MB")
                        sys.stdout.flush()
            if total_size > 0:
                sys.stdout.write("\n")

        os.replace(temp_path, dest_path)
        print(f"Saved: {dest_path}")
        return dest_path
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise RuntimeError(f"Failed to download {url} to {dest_path}: {e}") from e


def get_typhoon_model_files(
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str]:
    """
    Ensure Typhoon FastConformer RNN-T ONNX model files and vocab are present.
    Downloads them to `~/pythaiasr-data/typhoon-asr-realtime/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param urls: Custom dictionary with URLs for 'encoder', 'decoder', 'vocab'.
    :return: Tuple of (encoder_path, decoder_path, vocab_path)
    """
    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "typhoon-asr-realtime")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    urls = urls or DEFAULT_MODEL_URLS

    encoder_path = os.path.join(model_dir, DEFAULT_FILENAMES["encoder"])
    decoder_path = os.path.join(model_dir, DEFAULT_FILENAMES["decoder"])
    vocab_path = os.path.join(model_dir, DEFAULT_FILENAMES["vocab"])

    # If not in target model_dir, check if already present in a local typhoon_asr directory
    if not (os.path.exists(encoder_path) and os.path.exists(decoder_path) and os.path.exists(vocab_path)):
        local_candidates = [
            os.path.abspath("typhoon_asr"),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "typhoon_asr")),
        ]
        for candidate in local_candidates:
            cand_enc = os.path.join(candidate, DEFAULT_FILENAMES["encoder"])
            cand_dec = os.path.join(candidate, DEFAULT_FILENAMES["decoder"])
            cand_voc = os.path.join(candidate, "tokenizer", DEFAULT_FILENAMES["vocab"])
            if not os.path.exists(cand_voc):
                cand_voc = os.path.join(candidate, DEFAULT_FILENAMES["vocab"])
            if os.path.exists(cand_enc) and os.path.exists(cand_dec) and os.path.exists(cand_voc):
                try:
                    os.makedirs(model_dir, exist_ok=True)
                    if not os.path.exists(encoder_path):
                        shutil.copy2(cand_enc, encoder_path)
                    if not os.path.exists(decoder_path):
                        shutil.copy2(cand_dec, decoder_path)
                    if not os.path.exists(vocab_path):
                        shutil.copy2(cand_voc, vocab_path)
                except OSError:
                    # If target directory is not writable (e.g. sandbox), return local candidate paths directly
                    return cand_enc, cand_dec, cand_voc
                break

    # Download missing files
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    if not os.path.exists(encoder_path):
        download_file(urls["encoder"], encoder_path)
    if not os.path.exists(decoder_path):
        download_file(urls["decoder"], decoder_path)
    if not os.path.exists(vocab_path):
        download_file(urls["vocab"], vocab_path)

    return encoder_path, decoder_path, vocab_path


def get_diarization_model_files(
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
) -> str:
    """
    Ensure ONNX diarization segmentation model is present.
    Downloads to `~/pythaiasr-data/diarization/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param urls: Custom dictionary with URLs for 'segmentation'.
    :return: Path to segmentation model file.
    """
    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "diarization")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    urls = urls or DEFAULT_DIARIZATION_URLS
    seg_filename = DEFAULT_DIARIZATION_FILENAMES["segmentation"]
    seg_path = os.path.join(model_dir, seg_filename)

    # Check local candidate paths if not present
    if not os.path.exists(seg_path):
        local_candidates = [
            os.path.abspath("diarization"),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "diarization")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models")),
        ]
        for candidate in local_candidates:
            cand_seg = os.path.join(candidate, seg_filename)
            if os.path.exists(cand_seg):
                try:
                    os.makedirs(model_dir, exist_ok=True)
                    if not os.path.exists(seg_path):
                        shutil.copy2(cand_seg, seg_path)
                except OSError:
                    return cand_seg
                break

    # Download missing files
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    if not os.path.exists(seg_path):
        download_file(urls["segmentation"], seg_path)

    return seg_path


def get_nemotron_diarization_model_files(
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
    precision: str = "int8",
) -> Tuple[str, str, str]:
    """
    Ensure Nemotron-3 Diarization ONNX model files are present.
    Downloads to `~/pythaiasr-data/nemotron-3-diarization-onnx/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param urls: Custom dictionary with URLs for 'preprocessor', 'model_int8', 'model_fp32', 'constants'.
    :param precision: Model precision: 'int8' (default, ~104 MB) or 'fp32' (~397 MB).
    :return: Tuple of (preprocessor_path, model_path, constants_path).
    """
    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "nemotron-3-diarization-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    urls = urls or DEFAULT_NEMOTRON_DIARIZATION_URLS
    model_key = "model_fp32" if precision == "fp32" else "model_int8"
    model_filename = DEFAULT_NEMOTRON_DIARIZATION_FILENAMES[model_key]
    prep_filename = DEFAULT_NEMOTRON_DIARIZATION_FILENAMES["preprocessor"]
    const_filename = DEFAULT_NEMOTRON_DIARIZATION_FILENAMES["constants"]

    prep_path = os.path.join(model_dir, prep_filename)
    model_path = os.path.join(model_dir, model_filename)
    const_path = os.path.join(model_dir, const_filename)

    # Check if files exist in target model_dir
    if os.path.exists(prep_path) and os.path.exists(model_path) and os.path.exists(const_path):
        return prep_path, model_path, const_path

    # Check local candidate paths
    local_candidates = [
        os.path.abspath("nemotron_diarization"),
        os.path.abspath("nemotron-3-diarization-onnx"),
        os.path.abspath("Nemotron-3-Diarization-ONNX"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nemotron_diarization")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nemotron-3-diarization-onnx")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Nemotron-3-Diarization-ONNX")),
    ]

    for candidate in local_candidates:
        if os.path.isdir(candidate):
            cand_prep = os.path.join(candidate, prep_filename)
            cand_model = os.path.join(candidate, model_filename)
            cand_const = os.path.join(candidate, const_filename)
            if os.path.exists(cand_prep) and os.path.exists(cand_model) and os.path.exists(cand_const):
                try:
                    os.makedirs(model_dir, exist_ok=True)
                    if not os.path.exists(prep_path):
                        shutil.copy2(cand_prep, prep_path)
                    if not os.path.exists(model_path):
                        shutil.copy2(cand_model, model_path)
                    if not os.path.exists(const_path):
                        shutil.copy2(cand_const, const_path)
                except OSError:
                    return cand_prep, cand_model, cand_const
                return prep_path, model_path, const_path

    # Download missing files
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    if not os.path.exists(prep_path):
        download_file(urls["preprocessor"], prep_path)
    if not os.path.exists(model_path):
        download_file(urls[model_key], model_path)
    if not os.path.exists(const_path):
        download_file(urls["constants"], const_path)

    return prep_path, model_path, const_path


def get_nemotron_asr_model_files(
    model_dir: Optional[str] = None,
    precision: str = "int4",
    urls: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str, str, str]:
    """
    Ensure Nemotron 3.5 Streaming ASR ONNX model files are present.
    Downloads to `~/pythaiasr-data/typhoon-asr-streaming-nemotron-0.6b-{precision}-onnx/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param precision: Model precision ('int4' or 'fp32', default: 'int4').
    :param urls: Custom dictionary with URLs for 'encoder', 'encoder_data' (for fp32), 'decoder', 'joint', 'vocab', 'config'.
    :return: Tuple of (encoder_path, decoder_path, joint_path, vocab_path, config_path).
    """
    precision = precision.lower()
    if urls is None:
        urls = DEFAULT_NEMOTRON_ASR_URLS_FP32 if precision == "fp32" else DEFAULT_NEMOTRON_ASR_URLS_INT4

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, f"typhoon-asr-streaming-nemotron-0.6b-{precision}-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    enc_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["encoder"])
    enc_data_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["encoder_data"])
    dec_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["decoder"])
    joint_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["joint"])
    vocab_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["vocab"])
    config_path = os.path.join(model_dir, DEFAULT_NEMOTRON_ASR_FILENAMES["config"])

    all_needed = [enc_path, dec_path, joint_path, vocab_path]
    if "encoder_data" in urls:
        all_needed.append(enc_data_path)

    # Check local candidate paths if any file is missing
    if not all(os.path.exists(p) for p in all_needed):
        local_candidates = [
            os.path.abspath(f"typhoon-asr-streaming-nemotron-0.6b-{precision}-onnx"),
            os.path.abspath(f"typhoon-asr-streaming-nemotron-0.6b-onnx/{precision}"),
            os.path.abspath("typhoon-asr-streaming-nemotron-0.6b-onnx"),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", f"typhoon-asr-streaming-nemotron-0.6b-{precision}-onnx")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "typhoon-asr-streaming-nemotron-0.6b-onnx", precision)),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "typhoon-asr-streaming-nemotron-0.6b-onnx")),
        ]
        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {
                    key: os.path.join(candidate, DEFAULT_NEMOTRON_ASR_FILENAMES[key])
                    for key in DEFAULT_NEMOTRON_ASR_FILENAMES
                }
                # Also accept joiner.onnx if joint.onnx is missing
                if not os.path.exists(cand_files["joint"]):
                    cand_joiner = os.path.join(candidate, "joiner.onnx")
                    if os.path.exists(cand_joiner):
                        cand_files["joint"] = cand_joiner
                # Also accept tokens.txt / vocab.txt
                if not os.path.exists(cand_files["vocab"]):
                    cand_voc = os.path.join(candidate, "vocab.txt")
                    if os.path.exists(cand_voc):
                        cand_files["vocab"] = cand_voc

                # Check if core files exist
                needed_cand = [cand_files["encoder"], cand_files["decoder"], cand_files["joint"], cand_files["vocab"]]
                if "encoder_data" in urls:
                    needed_cand.append(cand_files["encoder_data"])

                if all(os.path.exists(p) for p in needed_cand):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for key, dest in [
                            ("encoder", enc_path),
                            ("encoder_data", enc_data_path),
                            ("decoder", dec_path),
                            ("joint", joint_path),
                            ("vocab", vocab_path),
                            ("config", config_path),
                        ]:
                            src = cand_files.get(key)
                            if src and os.path.exists(src) and not os.path.exists(dest):
                                shutil.copy2(src, dest)
                    except OSError:
                        return cand_files["encoder"], cand_files["decoder"], cand_files["joint"], cand_files["vocab"], cand_files.get("config", config_path)
                    break

    # Download missing files
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    for key, path in [
        ("encoder", enc_path),
        ("encoder_data", enc_data_path),
        ("decoder", dec_path),
        ("joint", joint_path),
        ("vocab", vocab_path),
        ("config", config_path),
    ]:
        if not os.path.exists(path) and key in urls:
            download_file(urls[key], path)

    return enc_path, dec_path, joint_path, vocab_path, config_path


get_typhoon_nemotron_asr_model_files = get_nemotron_asr_model_files


def get_lomasub_asr_model_files(
    model_dir: Optional[str] = None,
    precision: str = "int4",
    urls: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str, str, str, str]:
    """
    Ensure Lomasub Open Whisper ONNX model files are present.
    Downloads them to `~/pythaiasr-data/pythaiasr-lomasub-open-onnx-{precision}/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param precision: Model precision ("int4" default, or "fp32").
    :param urls: Custom dictionary with URLs for model files.
    :return: Tuple of (encoder_path, decoder_path, decoder_with_past_path, tokenizer_path, config_path, generation_config_path)
    """
    precision = (precision or "int4").lower()
    if precision not in ("int4", "fp32"):
        raise ValueError(f"Unsupported precision for Lomasub ASR: {precision}. Choose 'int4' or 'fp32'.")

    if urls is None:
        urls = DEFAULT_LOMASUB_ASR_URLS_INT4 if precision == "int4" else DEFAULT_LOMASUB_ASR_URLS_FP32

    if model_dir is None:
        root_data = get_pythaiasr_path()
        subdir = "pythaiasr-lomasub-open-onnx-int4" if precision == "int4" else "pythaiasr-lomasub-open-onnx"
        model_dir = os.path.join(root_data, subdir)
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    enc_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["encoder"])
    dec_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["decoder"])
    dec_past_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["decoder_with_past"])
    tok_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["tokenizer"])
    cfg_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["config"])
    gen_cfg_path = os.path.join(model_dir, DEFAULT_LOMASUB_ASR_FILENAMES["generation_config"])

    all_needed = [enc_path, dec_path, dec_past_path, tok_path]

    if not all(os.path.exists(p) for p in all_needed):
        if precision == "int4":
            cand_names = ["lomasub-open-onnx-int4", "pythaiasr-lomasub-open-onnx-int4"]
        else:
            cand_names = ["lomasub-open-onnx", "pythaiasr-lomasub-open-onnx"]

        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {
                    key: os.path.join(candidate, DEFAULT_LOMASUB_ASR_FILENAMES[key])
                    for key in DEFAULT_LOMASUB_ASR_FILENAMES
                }
                needed_cand = [
                    cand_files["encoder"],
                    cand_files["decoder"],
                    cand_files["decoder_with_past"],
                    cand_files["tokenizer"],
                ]
                if all(os.path.exists(p) for p in needed_cand):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for key, dest in [
                            ("encoder", enc_path),
                            ("decoder", dec_path),
                            ("decoder_with_past", dec_past_path),
                            ("tokenizer", tok_path),
                            ("config", cfg_path),
                            ("generation_config", gen_cfg_path),
                        ]:
                            src = cand_files.get(key)
                            if src and os.path.exists(src) and not os.path.exists(dest):
                                shutil.copy2(src, dest)
                    except OSError:
                        return (
                            cand_files["encoder"],
                            cand_files["decoder"],
                            cand_files["decoder_with_past"],
                            cand_files["tokenizer"],
                            cand_files["config"],
                            cand_files["generation_config"],
                        )
                    break

    for key, path in [
        ("encoder", enc_path),
        ("decoder", dec_path),
        ("decoder_with_past", dec_past_path),
        ("tokenizer", tok_path),
        ("config", cfg_path),
        ("generation_config", gen_cfg_path),
    ]:
        if not os.path.exists(path) and key in urls:
            download_file(urls[key], path)

    return enc_path, dec_path, dec_past_path, tok_path, cfg_path, gen_cfg_path


def get_typhoon_edge_asr_model_files(
    model_dir: Optional[str] = None,
    precision: str = "int8",
    include_ctc: bool = False,
    urls: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str, str, str]:
    """
    Ensure Typhoon ASR Edge ONNX model files are present.
    Downloads them to `~/pythaiasr-data/pythaiasr-typhoon-asr-edge-onnx/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param precision: Model precision ("int8" default, or "fp32").
    :param include_ctc: Whether to also download the auxiliary CTC head ONNX model.
    :param urls: Custom dictionary with URLs for model files.
    :return: Tuple of (encoder_path, decoder_joint_path, ctc_head_path, tokenizer_path, config_path)
    """
    precision = (precision or "int8").lower()
    if precision not in ("int8", "fp32"):
        raise ValueError(f"Unsupported precision for Typhoon ASR Edge: {precision}. Choose 'int8' or 'fp32'.")

    if urls is None:
        urls = DEFAULT_TYPHOON_EDGE_ASR_URLS_INT8 if precision == "int8" else DEFAULT_TYPHOON_EDGE_ASR_URLS_FP32

    filenames = DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_INT8 if precision == "int8" else DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_FP32

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "pythaiasr-typhoon-asr-edge-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    enc_path = os.path.join(model_dir, filenames["encoder"])
    dec_path = os.path.join(model_dir, filenames["decoder_joint"])
    ctc_path = os.path.join(model_dir, filenames["ctc_head"])
    tok_path = os.path.join(model_dir, filenames["tokenizer"])
    cfg_path = os.path.join(model_dir, filenames["config"])

    all_needed = [enc_path, dec_path, tok_path]
    if include_ctc:
        all_needed.append(ctc_path)

    if not all(os.path.exists(p) for p in all_needed):
        cand_names = ["typhoon-asr-edge-onnx", "pythaiasr-typhoon-asr-edge-onnx"]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {key: os.path.join(candidate, filenames[key]) for key in filenames}
                needed_cand = [cand_files["encoder"], cand_files["decoder_joint"], cand_files["tokenizer"]]
                if include_ctc:
                    needed_cand.append(cand_files["ctc_head"])
                if all(os.path.exists(p) for p in needed_cand):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for key, dest in [
                            ("encoder", enc_path),
                            ("decoder_joint", dec_path),
                            ("ctc_head", ctc_path),
                            ("tokenizer", tok_path),
                            ("config", cfg_path),
                        ]:
                            src = cand_files.get(key)
                            if src and os.path.exists(src) and not os.path.exists(dest):
                                shutil.copy2(src, dest)
                    except OSError:
                        return (
                            cand_files["encoder"],
                            cand_files["decoder_joint"],
                            cand_files["ctc_head"],
                            cand_files["tokenizer"],
                            cand_files["config"],
                        )
                    break

    keys_to_download = [
        ("encoder", enc_path),
        ("decoder_joint", dec_path),
        ("tokenizer", tok_path),
        ("config", cfg_path),
    ]
    if include_ctc:
        keys_to_download.append(("ctc_head", ctc_path))

    for key, path in keys_to_download:
        if not os.path.exists(path) and key in urls:
            download_file(urls[key], path)

    return enc_path, dec_path, ctc_path, tok_path, cfg_path


def get_visai_openspeech_offline_model_files(
    model_dir: Optional[str] = None,
    precision: str = "fp32",
    mode: str = "decoder",
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure VISAI OpenSpeech Offline ONNX model files exist locally, downloading if missing.

    :param model_dir: Directory to store/load model files.
    :param precision: "fp32" (default, official VISAI repo), "int8", or "int4".
    :param mode: "decoder" (attention decoder greedy) or "ctc" (fast CTC greedy).
    :param urls: Optional custom URL mapping.
    :return: Dictionary of local file paths for the requested mode.
    """
    precision = (precision or "fp32").lower()
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(
            f"Unsupported precision for VISAI OpenSpeech Offline: {precision}. Choose 'fp32', 'int8', or 'int4'."
        )
    mode = (mode or "decoder").lower()
    if mode not in ("decoder", "ctc"):
        raise ValueError(f"Unsupported mode for VISAI OpenSpeech Offline: {mode}. Choose 'decoder' or 'ctc'.")

    if urls is None:
        if precision == "fp32":
            urls = DEFAULT_VISAI_OFFLINE_URLS_FP32
        elif precision == "int8":
            urls = DEFAULT_VISAI_OFFLINE_URLS_INT8
        else:
            urls = DEFAULT_VISAI_OFFLINE_URLS_INT4

    filenames = _build_visai_offline_filenames(precision)

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "visai-openspeech-offline-flash-preview-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    needed_keys = ["spec", "tokenizer"]
    if mode == "ctc":
        needed_keys.append("encoder_ctc")
    else:
        needed_keys.extend(["encoder", "cross_kv", "dec_prefill", "dec_step"])

    paths = {key: os.path.join(model_dir, filenames[key]) for key in needed_keys}

    if not all(os.path.exists(paths[k]) for k in needed_keys):
        cand_names = [
            "visai-openspeech-offline-flash-preview-onnx",
            "visai-openspeech-offline-flash-preview",
            "pythaiasr-visai-openspeech-offline-flash-preview-onnx",
        ]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {k: os.path.join(candidate, filenames[k]) for k in needed_keys}
                if all(os.path.exists(cand_files[k]) for k in needed_keys):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for k in needed_keys:
                            if not os.path.exists(paths[k]):
                                shutil.copy2(cand_files[k], paths[k])
                    except OSError:
                        return cand_files
                    break

    for key in needed_keys:
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])

    return paths


def get_visai_openspeech_streaming_model_files(
    model_dir: Optional[str] = None,
    precision: str = "fp32",
    mode: str = "ctc-stream",
    chunk_size: int = 5,
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure VISAI OpenSpeech Streaming ONNX model files exist locally, downloading if missing.

    :param model_dir: Directory to store/load model files.
    :param precision: "fp32" (default, official VISAI repo), "int8", or "int4".
    :param mode: "ctc-stream" (default) or "dec-stream" (streaming attention decoder).
    :param chunk_size: Encoder chunk size in frames (1, 5, or 14; default 5).
    :param urls: Optional custom URL mapping.
    :return: Dictionary of local file paths for the requested mode.
    """
    precision = (precision or "fp32").lower()
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(
            f"Unsupported precision for VISAI OpenSpeech Streaming: {precision}. Choose 'fp32', 'int8', or 'int4'."
        )
    mode = (mode or "ctc-stream").lower()
    if mode not in ("ctc-stream", "dec-stream"):
        raise ValueError(
            f"Unsupported mode for VISAI OpenSpeech Streaming: {mode}. Choose 'ctc-stream' or 'dec-stream'."
        )
    if chunk_size not in (1, 5, 14):
        raise ValueError(f"Unsupported chunk_size for VISAI OpenSpeech Streaming: {chunk_size}. Choose 1, 5, or 14.")

    if urls is None:
        base = _VISAI_STREAMING_FP32_BASE if precision == "fp32" else _VISAI_STREAMING_QUANT_BASE
        urls = _build_visai_streaming_urls(base, precision, chunk_size=chunk_size)

    filenames = _build_visai_streaming_filenames(precision, chunk_size=chunk_size)

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "visai-openspeech-streaming-flash-preview-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    needed_keys = ["frontend", "encoder_chunk", "spec", "tokenizer"]
    if mode == "dec-stream":
        needed_keys.extend(["dec_cross", "dec_prefill", "dec_step"])

    paths = {key: os.path.join(model_dir, filenames[key]) for key in needed_keys}

    if not all(os.path.exists(paths[k]) for k in needed_keys):
        cand_names = [
            "visai-openspeech-streaming-flash-preview-onnx",
            "visai-openspeech-streaming-flash-preview",
            "pythaiasr-visai-openspeech-streaming-flash-preview-onnx",
        ]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {k: os.path.join(candidate, filenames[k]) for k in needed_keys}
                if all(os.path.exists(cand_files[k]) for k in needed_keys):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for k in needed_keys:
                            if not os.path.exists(paths[k]):
                                shutil.copy2(cand_files[k], paths[k])
                    except OSError:
                        return cand_files
                    break

    for key in needed_keys:
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])

    return paths



def get_typhoon_edge_streaming_asr_model_files(
    model_dir: Optional[str] = None,
    precision: str = "int8",
    include_ctc: bool = False,
    urls: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str, str, str]:
    """
    Ensure Typhoon ASR Edge Streaming ONNX model files are present.
    Downloads them to `~/pythaiasr-data/pythaiasr-typhoon-asr-edge-streaming-onnx/` if missing.

    :param model_dir: Custom directory to store or load model files.
    :param precision: Model precision ("int8" default, "int4", or "fp32").
    :param include_ctc: Whether to also download the auxiliary CTC head ONNX model.
    :param urls: Custom dictionary with URLs for model files.
    :return: Tuple of (encoder_path, decoder_joint_path, ctc_head_path, tokenizer_path, config_path)
    """
    precision = (precision or "int8").lower()
    if precision not in ("int8", "int4", "fp32"):
        raise ValueError(
            f"Unsupported precision for Typhoon ASR Edge Streaming: {precision}. Choose 'int8', 'int4', or 'fp32'."
        )

    if urls is None:
        if precision == "int8":
            urls = DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_INT8
        elif precision == "int4":
            urls = DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_INT4
        else:
            urls = DEFAULT_TYPHOON_EDGE_STREAMING_ASR_URLS_FP32

    if precision == "int8":
        filenames = DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_INT8
    elif precision == "int4":
        filenames = DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_INT4
    else:
        filenames = DEFAULT_TYPHOON_EDGE_ASR_FILENAMES_FP32

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "pythaiasr-typhoon-asr-edge-streaming-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    enc_path = os.path.join(model_dir, filenames["encoder"])
    dec_path = os.path.join(model_dir, filenames["decoder_joint"])
    ctc_path = os.path.join(model_dir, filenames["ctc_head"])
    tok_path = os.path.join(model_dir, filenames["tokenizer"])
    cfg_path = os.path.join(model_dir, filenames["config"])

    all_needed = [enc_path, dec_path, tok_path]
    if include_ctc:
        all_needed.append(ctc_path)

    if not all(os.path.exists(p) for p in all_needed):
        cand_names = ["typhoon-asr-edge-streaming-onnx", "pythaiasr-typhoon-asr-edge-streaming-onnx"]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {key: os.path.join(candidate, filenames[key]) for key in filenames}
                needed_cand = [cand_files["encoder"], cand_files["decoder_joint"], cand_files["tokenizer"]]
                if include_ctc:
                    needed_cand.append(cand_files["ctc_head"])
                if all(os.path.exists(p) for p in needed_cand):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for key, dest in [
                            ("encoder", enc_path),
                            ("decoder_joint", dec_path),
                            ("ctc_head", ctc_path),
                            ("tokenizer", tok_path),
                            ("config", cfg_path),
                        ]:
                            src = cand_files.get(key)
                            if src and os.path.exists(src) and not os.path.exists(dest):
                                shutil.copy2(src, dest)
                    except OSError:
                        return (
                            cand_files["encoder"],
                            cand_files["decoder_joint"],
                            cand_files["ctc_head"],
                            cand_files["tokenizer"],
                            cand_files["config"],
                        )
                    break

    keys_to_download = [
        ("encoder", enc_path),
        ("decoder_joint", dec_path),
        ("tokenizer", tok_path),
        ("config", cfg_path),
    ]
    if include_ctc:
        keys_to_download.append(("ctc_head", ctc_path))

    for key, path in keys_to_download:
        if not os.path.exists(path) and key in urls:
            download_file(urls[key], path)

    return enc_path, dec_path, ctc_path, tok_path, cfg_path


def get_visai_openspeech_offline_model_files(
    model_dir: Optional[str] = None,
    precision: str = "fp32",
    mode: str = "decoder",
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure VISAI OpenSpeech Offline ONNX model files exist locally, downloading if missing.

    :param model_dir: Directory to store/load model files.
    :param precision: "fp32" (default, official VISAI repo), "int8", or "int4".
    :param mode: "decoder" (attention decoder greedy) or "ctc" (fast CTC greedy).
    :param urls: Optional custom URL mapping.
    :return: Dictionary of local file paths for the requested mode.
    """
    precision = (precision or "fp32").lower()
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(
            f"Unsupported precision for VISAI OpenSpeech Offline: {precision}. Choose 'fp32', 'int8', or 'int4'."
        )
    mode = (mode or "decoder").lower()
    if mode not in ("decoder", "ctc"):
        raise ValueError(f"Unsupported mode for VISAI OpenSpeech Offline: {mode}. Choose 'decoder' or 'ctc'.")

    if urls is None:
        if precision == "fp32":
            urls = DEFAULT_VISAI_OFFLINE_URLS_FP32
        elif precision == "int8":
            urls = DEFAULT_VISAI_OFFLINE_URLS_INT8
        else:
            urls = DEFAULT_VISAI_OFFLINE_URLS_INT4

    filenames = _build_visai_offline_filenames(precision)

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "visai-openspeech-offline-flash-preview-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    needed_keys = ["spec", "tokenizer"]
    if mode == "ctc":
        needed_keys.append("encoder_ctc")
    else:
        needed_keys.extend(["encoder", "cross_kv", "dec_prefill", "dec_step"])

    paths = {key: os.path.join(model_dir, filenames[key]) for key in needed_keys}

    if not all(os.path.exists(paths[k]) for k in needed_keys):
        cand_names = [
            "visai-openspeech-offline-flash-preview-onnx",
            "visai-openspeech-offline-flash-preview",
            "pythaiasr-visai-openspeech-offline-flash-preview-onnx",
        ]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {k: os.path.join(candidate, filenames[k]) for k in needed_keys}
                if all(os.path.exists(cand_files[k]) for k in needed_keys):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for k in needed_keys:
                            if not os.path.exists(paths[k]):
                                shutil.copy2(cand_files[k], paths[k])
                    except OSError:
                        return cand_files
                    break

    for key in needed_keys:
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])

    return paths


def get_visai_openspeech_streaming_model_files(
    model_dir: Optional[str] = None,
    precision: str = "fp32",
    mode: str = "ctc-stream",
    chunk_size: int = 5,
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure VISAI OpenSpeech Streaming ONNX model files exist locally, downloading if missing.

    :param model_dir: Directory to store/load model files.
    :param precision: "fp32" (default, official VISAI repo), "int8", or "int4".
    :param mode: "ctc-stream" (default) or "dec-stream" (streaming attention decoder).
    :param chunk_size: Encoder chunk size in frames (1, 5, or 14; default 5).
    :param urls: Optional custom URL mapping.
    :return: Dictionary of local file paths for the requested mode.
    """
    precision = (precision or "fp32").lower()
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(
            f"Unsupported precision for VISAI OpenSpeech Streaming: {precision}. Choose 'fp32', 'int8', or 'int4'."
        )
    mode = (mode or "ctc-stream").lower()
    if mode not in ("ctc-stream", "dec-stream"):
        raise ValueError(
            f"Unsupported mode for VISAI OpenSpeech Streaming: {mode}. Choose 'ctc-stream' or 'dec-stream'."
        )
    if chunk_size not in (1, 5, 14):
        raise ValueError(f"Unsupported chunk_size for VISAI OpenSpeech Streaming: {chunk_size}. Choose 1, 5, or 14.")

    if urls is None:
        base = _VISAI_STREAMING_FP32_BASE if precision == "fp32" else _VISAI_STREAMING_QUANT_BASE
        urls = _build_visai_streaming_urls(base, precision, chunk_size=chunk_size)

    filenames = _build_visai_streaming_filenames(precision, chunk_size=chunk_size)

    if model_dir is None:
        root_data = get_pythaiasr_path()
        model_dir = os.path.join(root_data, "visai-openspeech-streaming-flash-preview-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))

    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    needed_keys = ["frontend", "encoder_chunk", "spec", "tokenizer"]
    if mode == "dec-stream":
        needed_keys.extend(["dec_cross", "dec_prefill", "dec_step"])

    paths = {key: os.path.join(model_dir, filenames[key]) for key in needed_keys}

    if not all(os.path.exists(paths[k]) for k in needed_keys):
        cand_names = [
            "visai-openspeech-streaming-flash-preview-onnx",
            "visai-openspeech-streaming-flash-preview",
            "pythaiasr-visai-openspeech-streaming-flash-preview-onnx",
        ]
        local_candidates = []
        for name in cand_names:
            local_candidates.append(os.path.abspath(name))
            local_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name)))

        for candidate in local_candidates:
            if os.path.isdir(candidate):
                cand_files = {k: os.path.join(candidate, filenames[k]) for k in needed_keys}
                if all(os.path.exists(cand_files[k]) for k in needed_keys):
                    try:
                        os.makedirs(model_dir, exist_ok=True)
                        for k in needed_keys:
                            if not os.path.exists(paths[k]):
                                shutil.copy2(cand_files[k], paths[k])
                    except OSError:
                        return cand_files
                    break

    for key in needed_keys:
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])

    return paths


# ==============================================================================
# VISAI OpenSpeech forced alignment (CTC log-probability head)
# ==============================================================================

# The CTC log-probability graph (encoder output -> CTC log-probs) is published in the official VISAI repo (model files
# under CC BY-SA 4.0), pinned here to one commit and checked by SHA-256. It is FP32 for every precision: the INT8 /
# INT4 encoders take and give FP32 tensors. A mirror (for example the PyThaiNLP repo) could host the same file: pass
# its URL in `urls`; the SHA-256 check still applies.
VISAI_CTC_LP_REVISION = "60b38667eb8ba881d532c18037aa3228a5f82e85"
VISAI_CTC_LP_SHA256 = "659f5012a90d358b978ca92590017660b9860298be66fc412005ab0732cee90a"
DEFAULT_VISAI_CTC_LP_URL = (
    "https://huggingface.co/VISAI-AI/visai-openspeech-offline-flash-preview/resolve/"
    f"{VISAI_CTC_LP_REVISION}/ctc_lp.fp32.onnx"
)
# SHA-256 of the comma-joined `vocab.ctc_ids` of spec.json at that revision: the vocabulary rows of the pinned head
VISAI_CTC_IDS_SHA256 = "1a31a79f976e6a453c9775effa044bfcfd1b5b743d8b1c3a5c2b2d59a0363d95"
VISAI_ALIGN_FILES = ("encoder", "ctc_lp", "spec", "tokenizer")


def _sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def get_visai_openspeech_align_model_files(
    model_dir: Optional[str] = None,
    precision: str = "fp32",
    urls: Optional[Dict[str, str]] = None,
    keys: Tuple[str, ...] = VISAI_ALIGN_FILES,
) -> Dict[str, str]:
    """Ensure the files VISAI OpenSpeech forced alignment needs exist locally, downloading if missing.

    Alignment runs the full offline encoder (the graph the attention decoder mode uses, which also returns the encoder
    output) and the CTC log-probability graph `ctc_lp.fp32.onnx` on that output. Like
    `get_visai_openspeech_offline_model_files`, files are first looked for in local candidate folders. The CTC graph
    comes from a pinned revision of VISAI-AI/visai-openspeech-offline-flash-preview and its SHA-256 is checked after
    download (a mismatching file is removed).

    :param model_dir: Directory to store/load model files (default: the offline model directory).
    :param precision: Encoder precision: "fp32" (default), "int8", or "int4". The CTC graph is always FP32.
    :param urls: Optional custom URL mapping with keys "encoder", "ctc_lp", "spec" and "tokenizer".
    :param keys: Which of the files to ensure (default: all four).
    :return: Dictionary of local file paths for `keys`.
    """
    precision = (precision or "fp32").lower()
    if precision not in ("fp32", "int8", "int4"):
        raise ValueError(
            f"Unsupported precision for VISAI OpenSpeech Offline: {precision}. Choose 'fp32', 'int8', or 'int4'."
        )
    bad = [k for k in keys if k not in VISAI_ALIGN_FILES]
    if bad:
        raise ValueError(f"Unknown alignment file keys {bad}; choose from {list(VISAI_ALIGN_FILES)}")
    if urls is None:
        base = _VISAI_OFFLINE_FP32_BASE if precision == "fp32" else _VISAI_OFFLINE_QUANT_BASE
        urls = dict(_build_visai_offline_urls(base, precision))
        urls["ctc_lp"] = DEFAULT_VISAI_CTC_LP_URL
    filenames = dict(_build_visai_offline_filenames(precision))
    filenames["ctc_lp"] = "ctc_lp.fp32.onnx"

    if model_dir is None:
        model_dir = os.path.join(get_pythaiasr_path(), "visai-openspeech-offline-flash-preview-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))
    try:
        os.makedirs(model_dir, exist_ok=True)
    except OSError:
        pass

    cand_names = [
        "visai-openspeech-offline-flash-preview-onnx",
        "visai-openspeech-offline-flash-preview",
        "pythaiasr-visai-openspeech-offline-flash-preview-onnx",
    ]
    cand_dirs = []
    for name in cand_names:
        for candidate in (os.path.abspath(name), os.path.abspath(os.path.join(os.path.dirname(__file__), "..", name))):
            if os.path.isdir(candidate) and candidate != model_dir and candidate not in cand_dirs:
                cand_dirs.append(candidate)

    paths = {key: os.path.join(model_dir, filenames[key]) for key in keys}
    for key in keys:
        if key == "ctc_lp":
            paths[key] = _ensure_ctc_lp(
                paths[key], urls.get(key), [os.path.join(c, filenames[key]) for c in cand_dirs]
            )
            continue
        if os.path.exists(paths[key]):
            continue
        for c in cand_dirs:  # local candidates first, as for the offline model files
            src = os.path.join(c, filenames[key])
            if os.path.exists(src):
                try:
                    shutil.copy2(src, paths[key])
                except OSError:
                    paths[key] = src
                break
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])
    return paths


def _ensure_ctc_lp(dest: str, url: Optional[str], candidates) -> str:
    """The pinned CTC head at `dest`, verified by SHA-256. An existing file is hashed every time; when it is missing
    or does not match, it is replaced atomically from a verified local candidate or a verified download (both staged
    in a unique temp file next to `dest` and checked before the rename). Raises if no verified source exists."""
    if os.path.exists(dest):
        if _sha256_file(dest) == VISAI_CTC_LP_SHA256:
            return dest
        print(f"{dest}: SHA-256 does not match the pinned CTC head; replacing it")
    folder = os.path.dirname(dest)
    os.makedirs(folder, exist_ok=True)

    def staged(fill) -> bool:
        fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(dest)}.", suffix=".part", dir=folder)
        os.close(fd)
        try:
            fill(tmp)
            if _sha256_file(tmp) != VISAI_CTC_LP_SHA256:
                return False
            os.replace(tmp, dest)
            return True
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    for src in candidates:
        if os.path.exists(src) and _sha256_file(src) == VISAI_CTC_LP_SHA256:
            try:
                if staged(lambda tmp: shutil.copyfile(src, tmp)):
                    return dest
            except OSError:
                return src  # read-only destination: use the verified candidate in place
    if url:
        if staged(lambda tmp: download_file(url, tmp)):
            return dest
        raise RuntimeError(
            f"{url}: the downloaded file's SHA-256 does not match the pinned CTC head {VISAI_CTC_LP_SHA256}; "
            "it was not installed"
        )
    raise RuntimeError(f"{dest}: no copy of the pinned CTC head (SHA-256 {VISAI_CTC_LP_SHA256}) is available")


def get_paxa_poopeyasr_model_files(
    precision: str = "fp32",
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure Paxa PoopeyASR 50M ONNX model files exist locally and return their paths.

    :param str precision: "fp32", "int8", or "int4"
    :param Optional[str] model_dir: Directory to store/load model files
    :param Optional[Dict[str, str]] urls: Optional override for download URLs
    :return: Dictionary mapping component keys to local file paths
    """
    prec = precision.lower()
    if prec not in ("fp32", "int8", "int4"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'int8', or 'int4'")

    if model_dir is None:
        model_dir = os.path.join(get_pythaiasr_path(), "paxa-poopeyasr-50m-onnx")
    os.makedirs(model_dir, exist_ok=True)

    if urls is None:
        if prec == "int4":
            urls = DEFAULT_PAXA_POOPEYASR_URLS_INT4
        elif prec == "int8":
            urls = DEFAULT_PAXA_POOPEYASR_URLS_INT8
        else:
            urls = DEFAULT_PAXA_POOPEYASR_URLS_FP32

    filenames = _build_paxa_poopeyasr_filenames(prec)
    paths = {key: os.path.join(model_dir, fname) for key, fname in filenames.items()}
    for key, dest in paths.items():
        if not os.path.exists(dest) and key in urls:
            download_file(urls[key], dest)
    return paths


# ==============================================================================
# Genius-Tree Pruksa & Pruksa-Stream ONNX INT8 Models (CC-BY-SA-4.0)
# ==============================================================================

_PRUKSA_OFFLINE_BASE = "https://huggingface.co/geniustree/pruksa/resolve/main/onnx_int8"
_PRUKSA_STREAM_BASE = "https://huggingface.co/geniustree/pruksa-stream/resolve/main/onnx_int8"

DEFAULT_PRUKSA_OFFLINE_URLS_INT8 = {
    "encoder": f"{_PRUKSA_OFFLINE_BASE}/encoder_int8.onnx",
    "decoder_joint": f"{_PRUKSA_OFFLINE_BASE}/decoder_joint_int8.onnx",
    "tokens": f"{_PRUKSA_OFFLINE_BASE}/tokens.txt",
}

DEFAULT_PRUKSA_STREAM_URLS_INT8 = {
    "encoder": f"{_PRUKSA_STREAM_BASE}/encoder_int8.onnx",
    "decoder_joint": f"{_PRUKSA_STREAM_BASE}/decoder_joint_int8.onnx",
    "tokens": f"{_PRUKSA_STREAM_BASE}/tokens.txt",
}

DEFAULT_PRUKSA_FILENAMES_INT8 = {
    "encoder": "encoder_int8.onnx",
    "decoder_joint": "decoder_joint_int8.onnx",
    "tokens": "tokens.txt",
}


def get_pruksa_model_files(
    streaming: bool = False,
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure Genius-Tree Pruksa or Pruksa-Stream INT8 ONNX model files exist locally.

    :param bool streaming: If True, download ``geniustree/pruksa-stream`` (560ms 128-mel);
        otherwise download ``geniustree/pruksa`` (offline 80-mel).
    :param Optional[str] model_dir: Directory to store/load model files.
    :param Optional[Dict[str, str]] urls: Optional override for download URLs.
    :return: Dictionary mapping ``encoder``, ``decoder_joint``, and ``tokens`` to local paths.
    """
    if model_dir is None:
        sub = "pruksa-stream-onnx-int8" if streaming else "pruksa-onnx-int8"
        model_dir = os.path.join(get_pythaiasr_path(), sub)
    os.makedirs(model_dir, exist_ok=True)

    if urls is None:
        urls = DEFAULT_PRUKSA_STREAM_URLS_INT8 if streaming else DEFAULT_PRUKSA_OFFLINE_URLS_INT8

    paths = {key: os.path.join(model_dir, fname) for key, fname in DEFAULT_PRUKSA_FILENAMES_INT8.items()}
    for key, dest in paths.items():
        if not os.path.exists(dest) and key in urls:
            download_file(urls[key], dest)
    return paths


# ==============================================================================
# OpenThai2.1 ASR Edge ONNX Models (iApp Technology, OpenThai Community License 1.1)
# ==============================================================================

OPENTHAI_ASR_EDGE_REPO = "iapp/OpenThai2.1-ASR-Edge-20261205"
_OPENTHAI_ASR_EDGE_BASE = f"https://huggingface.co/{OPENTHAI_ASR_EDGE_REPO}/resolve/main/onnx"

DEFAULT_OPENTHAI_ASR_EDGE_FILENAMES = {
    "encoder": "encoder.onnx",
    "decoder_joint": "decoder_joint.onnx",
    "ctc": "ctc.onnx",
    "tokenizer": "tokenizer.model",
    "meta": "meta.json",
}

DEFAULT_OPENTHAI_ASR_EDGE_URLS = {
    key: f"{_OPENTHAI_ASR_EDGE_BASE}/{fname}" for key, fname in DEFAULT_OPENTHAI_ASR_EDGE_FILENAMES.items()
}


def get_openthai_asr_edge_model_files(
    decoder: str = "tdt",
    model_dir: Optional[str] = None,
    urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Ensure the OpenThai2.1 ASR Edge ONNX files exist locally.

    The files are the ``onnx/`` folder of https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205 and are
    downloaded to ``~/pythaiasr-data/openthai2.1-asr-edge-onnx/`` if missing. The TDT head needs the encoder
    (115 MB) and the decoder/joint graph (26 MB); the CTC head is one graph with its own encoder (117 MB).

    :param str decoder: ``"tdt"`` (default) or ``"ctc"``: download only the graphs that head needs.
    :param Optional[str] model_dir: Directory to store/load model files.
    :param Optional[Dict[str, str]] urls: Optional override for download URLs.
    :return: Dictionary mapping ``encoder``, ``decoder_joint``, ``ctc``, ``tokenizer`` and ``meta`` to local paths.
    """
    decoder = (decoder or "tdt").lower()
    if decoder not in ("tdt", "ctc"):
        raise ValueError(f"Unsupported decoder for OpenThai2.1 ASR Edge: {decoder}. Choose 'tdt' or 'ctc'.")

    if model_dir is None:
        model_dir = os.path.join(get_pythaiasr_path(), "openthai2.1-asr-edge-onnx")
    else:
        model_dir = os.path.abspath(os.path.expanduser(model_dir))
    os.makedirs(model_dir, exist_ok=True)

    if urls is None:
        urls = DEFAULT_OPENTHAI_ASR_EDGE_URLS

    paths = {key: os.path.join(model_dir, fname) for key, fname in DEFAULT_OPENTHAI_ASR_EDGE_FILENAMES.items()}
    needed = ["tokenizer", "meta"] + (["ctc"] if decoder == "ctc" else ["encoder", "decoder_joint"])
    for key in needed:
        if not os.path.exists(paths[key]) and key in urls:
            download_file(urls[key], paths[key])
    return paths
