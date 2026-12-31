"""Compute PSNR/SSIM across the 10-cover visual evaluation set and emit inspection crops."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from eval_metrics import load_golden, psnr, read_ppm, ssim_luma

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "target" / "bench_inputs"
RES_DIR = ROOT / "target" / "bench_results"
CROP_DIR = ROOT / "docs" / "inspection"

CATEGORIES = {
    "01_cover1_225x318": "line art / odd 225x318",
    "02_cover2_424x600": "JPEG source / lines+soft shading",
    "03_cover3_223x317": "line art / odd 223x317",
    "04_cover4_256x256": "colored illustration",
    "05_cover5_320x480": "soft background / character",
    "06_cover6_350x350_heavy_jpeg": "heavy JPEG artifacts",
    "07_cover6_text_overlay_360x480": "text / typography overlay",
    "08_cover1_gradient_crop_200x300": "smooth gradients",
    "09_cover2_372x240": "wide crop / JPEG",
    "10_cover3_300x375": "dense line art",
}


def detail_crop_index(gray: np.ndarray, size: int) -> tuple[int, int]:
    """Pick the top-left of the size x size window with maximum gradient energy."""
    gy, gx = np.gradient(gray)
    energy = np.abs(gx) + np.abs(gy)
    h, w = gray.shape
    best = (0, 0)
    best_e = -1.0
    step = max(4, size // 4)
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            e = float(energy[y : y + size, x : x + size].sum())
            if e > best_e:
                best_e, best = e, (x, y)
    return best


def save_crop_panel(name: str, gold: np.ndarray, direct: np.ndarray, wino: np.ndarray, crop: int = 160) -> None:
    ga = gold.mean(axis=2)
    x, y = detail_crop_index(ga, crop)
    g = (gold[y : y + crop, x : x + crop] * 255).round().clip(0, 255).astype(np.uint8)
    d = (direct[y : y + crop, x : x + crop] * 255).round().clip(0, 255).astype(np.uint8)
    w = (wino[y : y + crop, x : x + crop] * 255).round().clip(0, 255).astype(np.uint8)
    diff_w = np.abs(wino[y : y + crop, x : x + crop] - gold[y : y + crop, x : x + crop])
    diff_d = np.abs(direct[y : y + crop, x : x + crop] - gold[y : y + crop, x : x + crop])
    # 16x amplified error maps (black = zero error)
    dw = (np.clip(diff_w * 16.0, 0, 1) * 255).astype(np.uint8)
    dd = (np.clip(diff_d * 16.0, 0, 1) * 255).astype(np.uint8)
    panels = [g, d, w, dd, dw]
    gap = 6
    canvas = np.full((crop * 2, (crop * 2 * len(panels)) + gap * (len(panels) - 1), 3), 32, dtype=np.uint8)
    for i, p in enumerate(panels):
        im = Image.fromarray(p).resize((crop * 2, crop * 2), Image.Resampling.NEAREST)
        canvas[:, i * (crop * 2 + gap) : i * (crop * 2 + gap) + crop * 2] = np.asarray(im)
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(CROP_DIR / f"{name}.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-crops", action="store_true")
    args = ap.parse_args()
    stems = sorted(p.stem for p in INPUT_DIR.glob("*.ppm") if not p.stem.startswith("11_"))
    rows = []
    for model in ("compact", "span"):
        for stem in stems:
            gold = load_golden(ROOT / "assets" / "golden" / model / f"{stem}.npy")
            out = {}
            for variant in ("direct", "wino"):
                tag = f"visual_{model}_{variant}_{stem}"
                p = RES_DIR / tag / "output.ppm"
                if not p.exists():
                    continue
                out[variant] = read_ppm(p)
            if "direct" not in out or "wino" not in out:
                continue
            rows.append((model, stem, psnr(out["direct"], gold), ssim_luma(out["direct"], gold),
                         psnr(out["wino"], gold), ssim_luma(out["wino"], gold),
                         psnr(out["wino"], out["direct"]), ssim_luma(out["wino"], out["direct"])))
            if args.make_crops and stem in {
                "01_cover1_225x318", "07_cover6_text_overlay_360x480", "08_cover1_gradient_crop_200x300", "06_cover6_350x350_heavy_jpeg"
            }:
                save_crop_panel(f"{model}_{stem}", gold, out["direct"], out["wino"])
    print("| Model | Input | Category | Direct PSNR | Direct SSIM | Winograd PSNR | Winograd SSIM | Wino-vs-Direct PSNR |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {CATEGORIES.get(r[1], '')} | {r[2]:.3f} | {r[3]:.5f} | {r[4]:.3f} | {r[5]:.5f} | {r[6]:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
