#!/usr/bin/env python3
"""Spike 0 verification: folded SPAN FP32 weights match spandrel's reference output < 1e-4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_pth_to_bsr import SPAN_IMG_RANGE, SPAN_RGB_MEAN, _fold_conv3xc_from_sd, load_state_dict


def _conv3x3(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Zero-padded 3x3 conv on NHWC float64 arrays; w is [O,I,3,3], bias [O]."""
    h, wd, _ = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
    out = np.zeros((h, wd, w.shape[0]), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            out += xp[ky : ky + h, kx : kx + wd, :] @ w[:, :, ky, kx].T
    return out + bias.reshape(1, 1, -1)


def _conv1x1(x: np.ndarray, w: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    out = x @ w.T
    if bias is not None:
        out = out + bias.reshape(1, 1, -1)
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def run_folded_span_fp32(sd: dict, rgb_f32: np.ndarray) -> np.ndarray:
    """Runs SPAN with folded FP32 Conv3XC weights (accumulation in FP64 to isolate weight/routing parity)."""
    rgb = np.asarray(rgb_f32, dtype=np.float64)
    x = (rgb - np.asarray(SPAN_RGB_MEAN, dtype=np.float64)) * SPAN_IMG_RANGE
    # pad RGB to 4 channels with zero alpha (matches .bsr preprocess / 4-channel conv layout)
    x = np.concatenate([x, np.zeros((*x.shape[:2], 1))], axis=-1)

    def folded_conv(prefix: str, inp: np.ndarray) -> np.ndarray:
        w, b = _fold_conv3xc_from_sd(sd, prefix)
        w64 = np.pad(w, ((0, 0), (0, 0), (0, 0), (0, 0)), mode="constant").astype(np.float64)
        if w64.shape[1] < inp.shape[-1]:
            w64 = np.pad(w64, ((0, 0), (0, inp.shape[-1] - w64.shape[1]), (0, 0), (0, 0)))
        return _conv3x3(inp, w64, b.astype(np.float64))

    feat = folded_conv("conv_1", x)
    out_b1 = None
    out_b5_2 = None
    cur = feat
    for blk in range(1, 7):
        c1 = _silu(folded_conv(f"block_{blk}.c1_r", cur))
        if blk == 6:
            # in-place SiLU mutates out1 in spandrel, so block_6's second return is activated
            out_b5_2 = c1
        c2 = _silu(folded_conv(f"block_{blk}.c2_r", c1))
        c3 = folded_conv(f"block_{blk}.c3_r", c2)
        sim_att = 1.0 / (1.0 + np.exp(-c3)) - 0.5
        cur = (c3 + cur) * sim_att
        if blk == 1:
            out_b1 = cur
    out_b6_c2 = folded_conv("conv_2", cur)

    cat = np.concatenate([feat, out_b6_c2, out_b1, out_b5_2], axis=-1)
    cat_w = sd["conv_cat.weight"][:, :, 0, 0].astype(np.float64)
    cat_b = sd["conv_cat.bias"].astype(np.float64)
    out = _conv1x1(cat, cat_w, cat_b)
    up_w = sd["upsampler.0.weight"].astype(np.float64)
    up_b = sd["upsampler.0.bias"].astype(np.float64)
    pre = _conv3x3(out, up_w, up_b)  # [H,W,12]
    h, w, _ = pre.shape
    # PyTorch PixelShuffle(2) on 12 channels ordered [rgb*4 + subpx]
    ps = pre.reshape(h, w, 3, 2, 2).transpose(0, 3, 1, 4, 2).reshape(h * 2, w * 2, 3)
    return np.clip(ps, 0.0, 1.0).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify folded SPAN FP32 parity against spandrel")
    ap.add_argument("--checkpoint", type=Path, default=Path("path/to/model.pth"))
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--max-abs", type=float, default=1e-4)
    args = ap.parse_args()

    import torch
    import spandrel

    sd = load_state_dict(args.checkpoint)
    model = spandrel.ModelLoader().load_from_file(str(args.checkpoint))
    rng = np.random.default_rng(1234)
    worst = 0.0
    for i in range(5):
        # smooth low-frequency content in [0,1], similar to natural anime imagery
        base = rng.uniform(0, 1, (args.size, args.size, 3))
        for _ in range(3):
            base = (base + np.roll(base, 1, axis=0) + np.roll(base, 1, axis=1)) / 3.0
        rgb_f32 = base.astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(rgb_f32).permute(2, 0, 1)[None]
            ref = model(x)[0].permute(1, 2, 0).cpu().numpy()
        got = run_folded_span_fp32(sd, rgb_f32)
        diff = float(np.max(np.abs(ref - got)))
        worst = max(worst, diff)
        print(f"case {i}: max_abs_diff={diff:.8f} input_range=[{rgb_f32.min():.3f},{rgb_f32.max():.3f}]")
    if worst >= args.max_abs:
        print(f"FAIL: worst={worst:.8f} >= {args.max_abs}")
        return 1
    print(f"PASS: worst folded-FP32 vs spandrel max_abs_diff={worst:.8f} < {args.max_abs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
