#!/usr/bin/env python3
"""Download and quantize VISAI OpenSpeech ONNX models (FP32 -> INT8 / INT4).

Supports both:
- VISAI-AI/visai-openspeech-offline-flash-preview
- VISAI-AI/visai-openspeech-streaming-flash-preview

Requirements:
    pip install huggingface_hub onnx onnxruntime

Examples:
    # Quantize offline model (INT8 + INT4)
    python scripts/quantize_visai_openspeech_onnx.py \
        --repo-id VISAI-AI/visai-openspeech-offline-flash-preview \
        --output-dir visai-openspeech-offline-flash-preview-onnx \
        --quantize all \
        --verify

    # Quantize streaming model (INT8 + INT4)
    python scripts/quantize_visai_openspeech_onnx.py \
        --repo-id VISAI-AI/visai-openspeech-streaming-flash-preview \
        --output-dir visai-openspeech-streaming-flash-preview-onnx \
        --quantize all \
        --verify
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


OFFLINE_REPO_ID = "VISAI-AI/visai-openspeech-offline-flash-preview"
STREAMING_REPO_ID = "VISAI-AI/visai-openspeech-streaming-flash-preview"

# Core ONNX graphs used by pythaiasr for offline and streaming inference
OFFLINE_ONNX_FILES = [
    "encoder5.fp32.onnx",
    "encoder5_ctc.fp32.onnx",
    "cross_kv3.fp32.onnx",
    "dec_prefill_argmax.fp32.onnx",
    "dec_lean_argmax.fp32.onnx",
]

STREAMING_ONNX_FILES = [
    "frontend.fp32.onnx",
    "encoder_chunk_c1.fp32.onnx",
    "encoder_chunk_c5.fp32.onnx",
    "encoder_chunk_c14.fp32.onnx",
    "dec_stream_cross.fp32.onnx",
    "dec_stream_prefill.fp32.onnx",
    "dec_stream_step.fp32.onnx",
]

# Small/non-MatMul graphs that should stay FP32 (copied as-is)
KEEP_FP32_FILES = {
    "frontend.fp32.onnx",
    "gather.fp32.onnx",
    "gather_layers.fp32.onnx",
}

METADATA_FILES = [
    "spec.json",
    "mel_stats.json",
    "tokenizer.model",
]


def _target_name(fp32_name: str, precision: str) -> str:
    if fp32_name.endswith(".fp32.onnx"):
        return fp32_name[:-10] + f".{precision}.onnx"
    if fp32_name.endswith(".onnx"):
        return fp32_name[:-5] + f".{precision}.onnx"
    return f"{fp32_name}.{precision}.onnx"


def download_source_files(
    repo_id: str,
    onnx_files: list[str],
    output_dir: Path,
    copy_fp32: bool = False,
) -> list[Path]:
    """Download FP32 ONNX models and metadata from Hugging Face."""
    from huggingface_hub import hf_hub_download

    for meta in METADATA_FILES:
        try:
            src = hf_hub_download(repo_id=repo_id, filename=meta)
            shutil.copy2(src, output_dir / meta)
            print(f"  Copied metadata: {meta}")
        except Exception as exc:
            print(f"  [WARN] Could not download {meta}: {exc}")

    downloaded: list[Path] = []
    for fname in onnx_files:
        print(f"Downloading {repo_id}/{fname} ...")
        src = Path(hf_hub_download(repo_id=repo_id, filename=fname))
        if copy_fp32 or fname in KEEP_FP32_FILES:
            dst = output_dir / fname
            shutil.copy2(src, dst)
            downloaded.append(dst)
        else:
            downloaded.append(src)
    return downloaded


def quantize_models(
    onnx_paths: list[Path],
    output_dir: Path,
    quant_modes: list[str],
) -> list[Path]:
    """Apply INT8 (dynamic) and/or INT4 (MatMulNBits) quantization."""
    quantized: list[Path] = []

    if "int8" in quant_modes:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for path in onnx_paths:
            if path.name in KEEP_FP32_FILES:
                continue
            out_path = output_dir / _target_name(path.name, "int8")
            print(f"Quantizing (INT8) {path.name} -> {out_path.name} ...")
            quantize_dynamic(
                model_input=str(path),
                model_output=str(out_path),
                weight_type=QuantType.QUInt8,
            )
            quantized.append(out_path)

    if "int4" in quant_modes:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        for path in onnx_paths:
            if path.name in KEEP_FP32_FILES:
                continue
            out_path = output_dir / _target_name(path.name, "int4")
            print(f"Quantizing (INT4) {path.name} -> {out_path.name} ...")
            quant = MatMulNBitsQuantizer(
                model=str(path),
                block_size=32,
                is_symmetric=True,
                accuracy_level=4,
            )
            quant.process()
            quant.model.save_model_to_file(str(out_path), use_external_data_format=False)
            quantized.append(out_path)

    return quantized


def verify_models(onnx_paths: list[Path]) -> None:
    """Verify ONNX models load cleanly in ONNX Runtime."""
    import onnxruntime as ort

    print("Verifying ONNX models ...")
    for path in onnx_paths:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
        outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {path.name} ({size_mb:.1f} MB)")
        print(f"       inputs : {len(inputs)} | outputs: {len(outputs)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and quantize VISAI OpenSpeech ONNX models (FP32 -> INT8 / INT4)."
    )
    parser.add_argument(
        "--repo-id",
        default=OFFLINE_REPO_ID,
        help=f"Hugging Face repo ID (default: {OFFLINE_REPO_ID})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (defaults to repo basename + '-onnx').",
    )
    parser.add_argument(
        "--quantize",
        default="all",
        help="Quantization modes: 'none', 'int8', 'int4', 'int8,int4', or 'all' (default: all).",
    )
    parser.add_argument(
        "--copy-fp32",
        action="store_true",
        help="Also copy the FP32 ONNX files into output-dir.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify generated ONNX models with ONNX Runtime.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    is_streaming = "streaming" in args.repo_id.lower()
    onnx_files = STREAMING_ONNX_FILES if is_streaming else OFFLINE_ONNX_FILES

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.repo_id.split("/")[-1] + "-onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_paths = download_source_files(
        repo_id=args.repo_id,
        onnx_files=onnx_files,
        output_dir=output_dir,
        copy_fp32=args.copy_fp32,
    )

    quant_raw = (args.quantize or "none").lower().strip()
    if quant_raw == "all":
        quant_modes = ["int8", "int4"]
    elif quant_raw == "none":
        quant_modes = []
    else:
        quant_modes = [q.strip() for q in quant_raw.split(",") if q.strip()]

    generated: list[Path] = []
    if args.copy_fp32:
        generated.extend(source_paths)
    if quant_modes:
        generated.extend(quantize_models(source_paths, output_dir, quant_modes))

    if args.verify and generated:
        verify_models(generated)

    print(f"\nDone! Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
