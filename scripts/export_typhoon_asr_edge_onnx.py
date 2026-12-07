#!/usr/bin/env python3
"""Export typhoon-ai/typhoon-asr-edge or typhoon-asr-edge-streaming (NeMo FastConformer TDT+CTC) to ONNX.

Requirements:
    pip install nemo_toolkit[asr] huggingface_hub onnx onnxruntime onnx-ir

Examples:
    # Export streaming model (FP32 + INT8 + INT4) with TDT + auxiliary CTC head
    python scripts/export_typhoon_asr_edge_onnx.py \
        --repo-id typhoon-ai/typhoon-asr-edge-streaming \
        --output-dir typhoon-asr-edge-streaming-onnx \
        --mode both \
        --quantize all \
        --verify
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
from pathlib import Path

import torch


DEFAULT_REPO_ID = "typhoon-ai/typhoon-asr-edge"
DEFAULT_NEMO_FILENAME = "typhoon_asr_edge.nemo"


class CTCHeadWrapper(torch.nn.Module):
    """Thin wrapper around NeMo's auxiliary CTC decoder for standalone ONNX export."""

    def __init__(self, ctc_decoder: torch.nn.Module) -> None:
        super().__init__()
        self.ctc_decoder = ctc_decoder

    def forward(self, encoder_output: torch.Tensor) -> torch.Tensor:
        return self.ctc_decoder(encoder_output=encoder_output)


def download_model_files(
    repo_id: str,
    nemo_filename: str,
    output_dir: Path,
    local_nemo: str | None = None,
) -> Path:
    """Download the .nemo checkpoint and tokenizer files from Hugging Face."""
    from huggingface_hub import hf_hub_download

    if local_nemo:
        nemo_path = Path(local_nemo)
        if not nemo_path.exists():
            raise FileNotFoundError(f"Local .nemo file not found: {nemo_path}")
    else:
        print(f"Downloading {repo_id}/{nemo_filename} ...")
        nemo_path = Path(hf_hub_download(repo_id=repo_id, filename=nemo_filename))

    for tok_file in ("tokenizer/tokenizer.model", "tokenizer/tokenizer.vocab", "tokenizer/vocab.txt"):
        try:
            downloaded = hf_hub_download(repo_id=repo_id, filename=tok_file)
            shutil.copy2(downloaded, output_dir / Path(tok_file).name)
        except Exception:
            pass

    return nemo_path


def export_tdt(model, output_dir: Path, opset: int) -> list[Path]:
    """Export FastConformer encoder and TDT decoder_joint to ONNX."""
    model.set_export_config({"decoder_type": "rnnt"})
    base_path = output_dir / "model.onnx"
    print(f"Exporting TDT encoder + decoder_joint (opset={opset}) ...")
    model.export(str(base_path), onnx_opset_version=opset)

    exported: list[Path] = []
    rename_map = {
        output_dir / "encoder-model.onnx": output_dir / "encoder.onnx",
        output_dir / "decoder_joint-model.onnx": output_dir / "decoder_joint.onnx",
    }
    for src, dst in rename_map.items():
        if src.exists():
            src.replace(dst)
            exported.append(dst)
            print(f"  Saved: {dst}")

    return exported


def export_ctc_full(model, output_dir: Path, opset: int) -> list[Path]:
    """Export fused encoder + CTC head as a single ONNX model."""
    model.set_export_config({"decoder_type": "ctc"})
    ctc_path = output_dir / "ctc_model.onnx"
    print(f"Exporting full CTC model (opset={opset}) ...")
    model.export(str(ctc_path), onnx_opset_version=opset)
    print(f"  Saved: {ctc_path}")
    return [ctc_path]


def export_ctc_head(model, output_dir: Path, opset: int) -> Path:
    """Export only the auxiliary CTC head (takes encoder_output [B, D, T])."""
    d_model = int(model.cfg.encoder.d_model)
    wrapper = CTCHeadWrapper(model.ctc_decoder).eval()
    dummy_enc = torch.randn(1, d_model, 10, dtype=torch.float32)

    ctc_head_path = output_dir / "ctc_head.onnx"
    print(f"Exporting auxiliary CTC head (opset={opset}) ...")
    export_kwargs = dict(
        input_names=["encoder_output"],
        output_names=["logprobs"],
        dynamic_axes={
            "encoder_output": {0: "batch_size", 2: "time"},
            "logprobs": {0: "batch_size", 1: "time"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_enc,), str(ctc_head_path), **export_kwargs)
    print(f"  Saved: {ctc_head_path}")
    return ctc_head_path


def save_metadata(model, repo_id: str, output_dir: Path, mode: str) -> Path:
    """Write model & preprocessor metadata to config.json for ONNX inference."""
    cfg = model.cfg
    durations = list(cfg.model_defaults.get("tdt_durations", [0, 1, 2, 3, 4]))
    vocab_size = int(model.tokenizer.vocab_size)

    metadata = {
        "repo_id": repo_id,
        "export_mode": mode,
        "sample_rate": int(cfg.preprocessor.sample_rate),
        "n_mels": int(cfg.preprocessor.features),
        "window_size": float(cfg.preprocessor.window_size),
        "window_stride": float(cfg.preprocessor.window_stride),
        "d_model": int(cfg.encoder.d_model),
        "subsampling_factor": int(cfg.encoder.subsampling_factor),
        "vocab_size": vocab_size,
        "blank_id": vocab_size,
        "tdt_durations": durations,
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Saved metadata: {config_path}")
    return config_path


def quantize_models(onnx_paths: list[Path], quant_modes: list[str]) -> list[Path]:
    """Apply post-export quantization (int8 and/or int4) to exported ONNX models."""
    quantized: list[Path] = []

    if "int8" in quant_modes:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for path in onnx_paths:
            out_path = path.with_name(f"{path.stem}.int8.onnx")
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
            out_path = path.with_name(f"{path.stem}.int4.onnx")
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
    """Verify exported ONNX models load cleanly in ONNX Runtime."""
    import onnxruntime as ort

    print("Verifying exported ONNX models ...")
    for path in onnx_paths:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
        outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
        print(f"  [OK] {path.name}")
        print(f"       inputs : {inputs}")
        print(f"       outputs: {outputs}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export typhoon-ai/typhoon-asr-edge(-streaming) NeMo model to ONNX."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face model repo ID (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--nemo-filename",
        default=None,
        help="Filename of the .nemo checkpoint in the HF repo (auto-detected if omitted).",
    )
    parser.add_argument(
        "--nemo-file",
        default=None,
        help="Optional path to a local .nemo checkpoint instead of downloading from HF.",
    )
    parser.add_argument(
        "--output-dir",
        default="typhoon-asr-edge-onnx",
        help="Directory to save ONNX models and metadata (default: typhoon-asr-edge-onnx).",
    )
    parser.add_argument(
        "--mode",
        choices=["tdt", "ctc", "both"],
        default="tdt",
        help=(
            "Export mode: 'tdt' exports encoder.onnx + decoder_joint.onnx; "
            "'ctc' exports fused ctc_model.onnx; "
            "'both' exports TDT models plus standalone ctc_head.onnx."
        ),
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17).",
    )
    parser.add_argument(
        "--quantize",
        default="none",
        help="Optional post-export quantization: 'none', 'int8', 'int4', 'int8,int4', or 'all' (default: none).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify exported ONNX models with ONNX Runtime.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nemo_filename = args.nemo_filename
    if nemo_filename is None:
        nemo_filename = (
            "typhoon_asr_edge_streaming.nemo"
            if "streaming" in args.repo_id.lower()
            else DEFAULT_NEMO_FILENAME
        )

    nemo_path = download_model_files(
        repo_id=args.repo_id,
        nemo_filename=nemo_filename,
        output_dir=output_dir,
        local_nemo=args.nemo_file,
    )

    from nemo.collections.asr.models import ASRModel

    print(f"Loading NeMo model from {nemo_path} ...")
    model = ASRModel.restore_from(str(nemo_path), map_location="cpu").eval()

    exported: list[Path] = []
    if args.mode in ("tdt", "both"):
        exported.extend(export_tdt(model, output_dir, args.opset))
    if args.mode == "ctc":
        exported.extend(export_ctc_full(model, output_dir, args.opset))
    if args.mode == "both":
        exported.append(export_ctc_head(model, output_dir, args.opset))

    save_metadata(model, args.repo_id, output_dir, args.mode)

    quant_raw = (args.quantize or "none").lower().strip()
    if quant_raw == "all":
        quant_modes = ["int8", "int4"]
    elif quant_raw == "none":
        quant_modes = []
    else:
        quant_modes = [q.strip() for q in quant_raw.split(",") if q.strip()]

    if quant_modes:
        exported.extend(quantize_models(exported, quant_modes))

    if args.verify:
        verify_models(exported)

    print(f"\nDone! Exported files are in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
