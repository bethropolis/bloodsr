#!/usr/bin/env python3
"""Numerical & visual parity verifier for anime cover upscaling outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def load_image_rgb_f32(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
        return arr / 255.0 if arr.max() > 1.5 else arr
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref - test) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare BloodSR output against PyTorch golden reference")
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--min-psnr", type=float, default=45.0)
    args = ap.parse_args()

    ref = load_image_rgb_f32(args.ref)
    test = load_image_rgb_f32(args.test)
    if ref.shape != test.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape} vs test={test.shape}")

    diff = np.abs(ref - test)
    p = psnr_db(ref, test)
    mae = float(np.mean(diff))
    max_err = float(np.max(diff))
    p99 = float(np.percentile(diff, 99.0))

    print(f"PSNR={p:.2f} dB | MAE={mae:.6f} | P99={p99:.6f} | MAX={max_err:.6f} ({max_err * 255:.2f}/255)")
    return 0 if p >= args.min_psnr else 1


if __name__ == "__main__":
    raise SystemExit(main())
