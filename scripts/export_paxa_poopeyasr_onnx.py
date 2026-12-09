#!/usr/bin/env python3
"""Export and quantize paxalabs/paxa-poopeyasr-50m to ONNX (FP32, INT8, INT4).

Exports 5 clean ONNX graphs that support BOTH offline and streaming inference:
  - front.fp32.onnx              : Conv2d stem + linear projection (always FP32)
  - pos.fp32.onnx                : Depthwise Conv1d positional encoding (always FP32)
  - cut.fp32.onnx                : Syllable boundary classifier MLP (always FP32)
  - frame_encoder.{prec}.onnx    : 8-layer Transformer frame encoder with KV/input cache
  - syllable_reader.{prec}.onnx  : Syllable attention pooling + 10-layer syllable encoder
                                   + 2-layer character CTC decoder

Requirements:
    pip install torch safetensors huggingface_hub onnx onnxruntime numpy

Example:
    python scripts/export_paxa_poopeyasr_onnx.py \
        --repo-id paxalabs/paxa-poopeyasr-50m \
        --output-dir /tmp/paxa-poopeyasr-50m-onnx \
        --quantize all \
        --verify
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SR, NFFT, HOP, NMEL = 16000, 400, 160, 128


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 4 * d)
        self.f2 = nn.Linear(4 * d, d)
        self.h = heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, past: torch.Tensor | None = None) -> torch.Tensor:
        """x: [1, Q, D]; past: [1, P, D] or None; mask: [1, 1, Q, P+Q] float additive mask (0 or -1e9) or None."""
        y = self.n1(x if past is None else torch.cat([past, x], dim=1))
        B, T, D = y.shape
        Q = x.shape[1]
        hd = D // self.h
        qkv = self.qkv(y).view(B, T, 3, self.h, hd)
        q = qkv[:, T - Q :, 0].transpose(1, 2)  # [B, h, Q, hd]
        k = qkv[:, :, 1].transpose(1, 2)        # [B, h, T, hd]
        v = qkv[:, :, 2].transpose(1, 2)        # [B, h, T, hd]

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
        if mask is not None:
            scores = scores + mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        x = x + self.o(out)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Cut(nn.Module):
    def __init__(self, df: int, hidden):
        super().__init__()
        hs = [hidden] if isinstance(hidden, int) else [int(h) for h in hidden]
        self.n = len(hs) + 1
        for i, (m, o) in enumerate(zip([2 * df] + hs, hs + [2])):
            setattr(self, f"l{i + 1}", nn.Linear(m, o))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        for i in range(1, self.n):
            p = F.gelu(getattr(self, f"l{i}")(p))
        return getattr(self, f"l{self.n}")(p)


class Net(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        df, db, dc = c["df"], c["db"], c["dc"]
        self.c1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(32, 32, 3, stride=(1, 2), padding=1)
        self.proj = nn.Linear(32 * (((NMEL + 1) // 2 + 1) // 2), df)
        self.pos = nn.Conv1d(df, df, 31, padding=30, groups=16)
        self.fblocks = nn.ModuleList(Block(df, c["hf"]) for _ in range(c["lf"]))
        self.fnorm = nn.LayerNorm(df)
        self.cut = Cut(df, c["cut"]["hidden"])
        self.q = nn.Linear(df, c["nq"])
        self.to_b = nn.Linear(c["nq"] * df, db)
        self.dur = nn.Embedding(64, db)
        self.bpos = nn.Conv1d(db, db, 15, padding=7, groups=16)
        self.bblocks = nn.ModuleList(Block(db, c["hb"]) for _ in range(c["lb"]))
        self.bnorm = nn.LayerNorm(db)
        self.cproj = nn.Linear(db, dc)
        self.rep = nn.Parameter(torch.zeros(c["upmax"], dc))
        self.cblocks = nn.ModuleList(Block(dc, c["hc"]) for _ in range(c["lc"]))
        self.cnorm = nn.LayerNorm(dc)
        self.ch = nn.Linear(dc, c["nch"] + 1)


class FrontWrapper(nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.c1 = net.c1
        self.c2 = net.c2
        self.proj = net.proj

    def forward(self, x: torch.Tensor, olen: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        # x: [1, M, 128], olen: scalar int64, base: scalar int64 -> [1, T, df]
        h = F.relu(self.c1(x.unsqueeze(1)))
        T = h.shape[2]
        valid = (base + torch.arange(T, device=x.device, dtype=torch.int64) < olen).view(1, 1, T, 1)
        h = F.relu(self.c2(h * valid.to(h.dtype)))
        return self.proj(h.permute(0, 2, 1, 3).reshape(1, T, -1))


class PosWrapper(nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.pos = net.pos

    def forward(self, pr: torch.Tensor) -> torch.Tensor:
        # pr: [1, T, df] -> [1, T, df]
        T = pr.shape[1]
        return pr + F.gelu(self.pos(pr.transpose(1, 2))[..., :T]).transpose(1, 2)


class FrameEncoderWrapper(nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.fblocks = net.fblocks
        self.fnorm = net.fnorm

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        past: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x:    [1, Q, df]
        mask: [1, 1, Q, P+Q] float32 additive mask (0.0 for attend, -1e9 for mask)
        past: [lf, 1, P, df] float32 (P can be 0 for offline)
        Returns:
            h:            [1, Q, df]
            layer_inputs: [lf, 1, Q, df] (inputs to each block for streaming cache update)
        """
        h = x
        layer_inputs = []
        for i, b in enumerate(self.fblocks):
            layer_inputs.append(h)
            h = b(h, mask, past[i])
        h = self.fnorm(h)
        return h, torch.stack(layer_inputs, dim=0)


class SyllableReaderWrapper(nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.q = net.q
        self.to_b = net.to_b
        self.dur = net.dur
        self.bpos = net.bpos
        self.bblocks = net.bblocks
        self.bnorm = net.bnorm
        self.cproj = net.cproj
        self.rep = net.rep
        self.cblocks = net.cblocks
        self.cnorm = net.cnorm
        self.ch = net.ch
        self.nq = net.c["nq"]
        self.df = net.c["df"]

    def forward(
        self,
        h: torch.Tensor,
        oh: torch.Tensor,
        slot_idx: torch.Tensor,
        rep_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        h:        [1, T, df]
        oh:       [T, K] float32 one-hot syllable assignment
        slot_idx: [P] int64
        rep_idx:  [P] int64
        Returns:
            logits: [P, nch + 1]
        """
        h0 = h[0]  # [T, df]
        w = self.q(h0)  # [T, nq]
        # Masked softmax over T for each (K, nq)
        oh_exp = oh.unsqueeze(-1)  # [T, K, 1]
        e = torch.where(oh_exp > 0.0, w.unsqueeze(1), torch.tensor(-1e30, dtype=w.dtype, device=w.device))
        a = torch.softmax(e, dim=0) * oh_exp  # [T, K, nq]
        # Weighted sum: [K, nq, T] @ [T, df] -> [K, nq, df] -> [K, nq * df]
        K = oh.shape[1]
        c = torch.matmul(a.permute(1, 2, 0).reshape(K * self.nq, -1), h0).reshape(K, self.nq * self.df)
        nfr = oh.sum(dim=0).to(torch.int64).clamp(max=63)
        z = self.to_b(c.unsqueeze(0)) + self.dur(nfr).unsqueeze(0)
        z = z + F.gelu(self.bpos(z.transpose(1, 2))).transpose(1, 2)
        for b in self.bblocks:
            z = b(z, None, None)
        z = self.bnorm(z)[0]  # [K, db]
        zc = self.cproj(z)    # [K, dc]
        p = (zc[slot_idx] + self.rep[rep_idx]).unsqueeze(0)  # [1, P, dc]
        for b in self.cblocks:
            p = b(p, None, None)
        return self.ch(self.cnorm(p))[0]  # [P, nch + 1]


def load_pytorch_net(repo_id: str, local_dir: Path | None = None) -> tuple[Net, dict, Path]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    if local_dir is not None:
        cfg_path = local_dir / "config.json"
        weights_path = local_dir / "model.safetensors"
    else:
        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
        weights_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    net = Net(cfg)
    sd = load_file(str(weights_path))
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    net.eval()
    return net, cfg, cfg_path


def export_fp32(net: Net, cfg: dict, output_dir: Path, opset: int = 17) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df, lf = cfg["df"], cfg["lf"]
    paths: dict[str, Path] = {}

    # 1. front.fp32.onnx
    front_path = output_dir / "front.fp32.onnx"
    print(f"Exporting {front_path.name} ...")
    front = FrontWrapper(net).eval()
    torch.onnx.export(
        front,
        (torch.randn(1, 100, NMEL), torch.tensor(50, dtype=torch.int64), torch.tensor(0, dtype=torch.int64)),
        str(front_path),
        input_names=["mel", "olen", "base"],
        output_names=["proj"],
        dynamic_axes={"mel": {1: "M"}, "proj": {1: "T"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    paths["front"] = front_path

    # 2. pos.fp32.onnx
    pos_path = output_dir / "pos.fp32.onnx"
    print(f"Exporting {pos_path.name} ...")
    pos = PosWrapper(net).eval()
    torch.onnx.export(
        pos,
        (torch.randn(1, 50, df),),
        str(pos_path),
        input_names=["proj"],
        output_names=["h"],
        dynamic_axes={"proj": {1: "T"}, "h": {1: "T"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    paths["pos"] = pos_path

    # 3. cut.fp32.onnx
    cut_path = output_dir / "cut.fp32.onnx"
    print(f"Exporting {cut_path.name} ...")
    torch.onnx.export(
        net.cut.eval(),
        (torch.randn(20, 2 * df),),
        str(cut_path),
        input_names=["pair"],
        output_names=["logits"],
        dynamic_axes={"pair": {0: "N"}, "logits": {0: "N"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    paths["cut"] = cut_path

    # 4. frame_encoder.fp32.onnx
    fe_path = output_dir / "frame_encoder.fp32.onnx"
    print(f"Exporting {fe_path.name} ...")
    fe = FrameEncoderWrapper(net).eval()
    Q, P = 32, 16
    torch.onnx.export(
        fe,
        (
            torch.randn(1, Q, df),
            torch.zeros(1, 1, Q, P + Q, dtype=torch.float32),
            torch.randn(lf, 1, P, df),
        ),
        str(fe_path),
        input_names=["x", "mask", "past"],
        output_names=["h", "layer_inputs"],
        dynamic_axes={
            "x": {1: "Q"},
            "mask": {2: "Q", 3: "K"},
            "past": {2: "P"},
            "h": {1: "Q"},
            "layer_inputs": {2: "Q"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    paths["frame_encoder"] = fe_path

    # 5. syllable_reader.fp32.onnx
    sr_path = output_dir / "syllable_reader.fp32.onnx"
    print(f"Exporting {sr_path.name} ...")
    sr = SyllableReaderWrapper(net).eval()
    T, K, P_out = 50, 5, 30
    oh = torch.zeros(T, K, dtype=torch.float32)
    for t in range(T):
        oh[t, min(t // 10, K - 1)] = 1.0
    slot_idx = torch.arange(K, dtype=torch.int64).repeat_interleave(6)
    rep_idx = torch.arange(6, dtype=torch.int64).repeat(K)
    torch.onnx.export(
        sr,
        (torch.randn(1, T, df), oh, slot_idx, rep_idx),
        str(sr_path),
        input_names=["h", "oh", "slot_idx", "rep_idx"],
        output_names=["logits"],
        dynamic_axes={
            "h": {1: "T"},
            "oh": {0: "T", 1: "K"},
            "slot_idx": {0: "P"},
            "rep_idx": {0: "P"},
            "logits": {0: "P"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    paths["syllable_reader"] = sr_path

    return paths


def quantize_models(fp32_paths: dict[str, Path], output_dir: Path, quant_modes: list[str]) -> list[Path]:
    quantized: list[Path] = []
    targets = [fp32_paths["frame_encoder"], fp32_paths["syllable_reader"]]

    if "int8" in quant_modes:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for path in targets:
            out_path = output_dir / path.name.replace(".fp32.onnx", ".int8.onnx")
            print(f"Quantizing (INT8) {path.name} -> {out_path.name} ...")
            quantize_dynamic(
                model_input=str(path),
                model_output=str(out_path),
                weight_type=QuantType.QUInt8,
            )
            quantized.append(out_path)

    if "int4" in quant_modes:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        for path in targets:
            out_path = output_dir / path.name.replace(".fp32.onnx", ".int4.onnx")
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


def verify_models(output_dir: Path) -> None:
    import onnxruntime as ort

    print("\nVerifying ONNX models in ONNX Runtime ...")
    for path in sorted(output_dir.glob("*.onnx")):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {path.name:32s} ({size_mb:6.2f} MB) | in={len(sess.get_inputs())} out={len(sess.get_outputs())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paxalabs/paxa-poopeyasr-50m to ONNX (FP32, INT8, INT4).")
    parser.add_argument("--repo-id", default="paxalabs/paxa-poopeyasr-50m", help="Source Hugging Face repo ID")
    parser.add_argument("--local-dir", type=Path, default=None, help="Optional local model dir with config.json and model.safetensors")
    parser.add_argument("--output-dir", type=Path, default=Path("paxa-poopeyasr-50m-onnx"), help="Output directory")
    parser.add_argument("--quantize", default="all", help="'none', 'int8', 'int4', 'int8,int4', or 'all'")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--verify", action="store_true", help="Verify exported models with ONNX Runtime")
    args = parser.parse_args()

    net, cfg, cfg_path = load_pytorch_net(args.repo_id, args.local_dir)
    fp32_paths = export_fp32(net, cfg, args.output_dir, opset=args.opset)
    shutil.copy2(cfg_path, args.output_dir / "config.json")

    quant_raw = (args.quantize or "none").lower().strip()
    if quant_raw == "all":
        quant_modes = ["int8", "int4"]
    elif quant_raw == "none":
        quant_modes = []
    else:
        quant_modes = [q.strip() for q in quant_raw.split(",") if q.strip()]

    if quant_modes:
        quantize_models(fp32_paths, args.output_dir, quant_modes)

    if args.verify:
        verify_models(args.output_dir)

    print(f"\nDone! Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
