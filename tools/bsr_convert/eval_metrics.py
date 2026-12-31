"""Reference image metrics for BloodSR Lab (PSNR + Gaussian-window SSIM).

Pure NumPy + Pillow; no SciPy dependency. Golden `.npy` files are float32 RGB in [0,1].
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def read_ppm(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    i = 0
    tokens = []
    while len(tokens) < 4:
        while i < len(data) and data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while i < len(data) and data[i : i + 1] != b"\n":
                i += 1
            continue
        j = i
        while j < len(data) and not data[j : j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    if tokens[0] != b"P6":
        raise ValueError(f"{path}: not binary P6 PPM")
    w, h = int(tokens[1]), int(tokens[2])
    if i < len(data) and data[i : i + 1].isspace():
        i += 1
    arr = np.frombuffer(data[i : i + w * h * 3], dtype=np.uint8).reshape(h, w, 3)
    return arr.astype(np.float32) / 255.0


def load_golden(path: str | Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    assert arr.shape[2] == 3
    return np.clip(arr, 0.0, 1.0)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))


def _gaussian_blur_luma(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()

    def conv_axis(a: np.ndarray, axis: int) -> np.ndarray:
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a, dtype=np.float32)
        n = a.shape[axis]
        for idx, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(idx, idx + n)
            out += w * p[tuple(sl)]
        return out

    return conv_axis(conv_axis(img, 0), 1)


def ssim_luma(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    """Mean SSIM over luminance with Gaussian window sigma=1.5, data range [0,1]."""
    wa = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    la = a @ wa
    lb = b @ wa
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = _gaussian_blur_luma(la, sigma)
    mu_b = _gaussian_blur_luma(lb, sigma)
    mu_aa = mu_a * mu_a
    mu_bb = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_aa = _gaussian_blur_luma(la * la, sigma) - mu_aa
    sig_bb = _gaussian_blur_luma(lb * lb, sigma) - mu_bb
    sig_ab = _gaussian_blur_luma(la * lb, sigma) - mu_ab
    s = ((2 * mu_ab + c1) * (2 * sig_ab + c2)) / ((mu_aa + mu_bb + c1) * (sig_aa + sig_bb + c2))
    return float(s.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppm", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--golden-npy")
    g.add_argument("--ref-ppm")
    args = ap.parse_args()
    out = read_ppm(args.ppm)
    ref = load_golden(args.golden_npy) if args.golden_npy else read_ppm(args.ref_ppm)
    if out.shape != ref.shape:
        raise SystemExit(f"shape mismatch: {out.shape} vs {ref.shape}")
    p = psnr(out, ref)
    s = ssim_luma(out, ref)
    max_abs = float(np.max(np.abs(out - ref)))
    print(f"shape={out.shape[1]}x{out.shape[0]} psnr_db={p:.3f} ssim={s:.5f} max_abs={max_abs:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
