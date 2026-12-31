#!/usr/bin/env python3
"""Spike 0: build a diverse anime cover test set and dump PyTorch FP32 golden outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
COVERS = ROOT / "assets" / "covers"
GOLDEN = ROOT / "assets" / "golden"


def _center_crop_resize(im: Image.Image, w: int, h: int) -> Image.Image:
    src_w, src_h = im.size
    target_ar = w / h
    src_ar = src_w / src_h
    if src_ar > target_ar:
        new_w = int(round(src_h * target_ar))
        left = (src_w - new_w) // 2
        im = im.crop((left, 0, left + new_w, src_h))
    else:
        new_h = int(round(src_w / target_ar))
        top = (src_h - new_h) // 2
        im = im.crop((0, top, src_w, top + new_h))
    return im.resize((w, h), Image.LANCZOS)


def ensure_test_covers() -> list[Path]:
    COVERS.mkdir(parents=True, exist_ok=True)
    src = [Image.open(COVERS / f"cover_{i}.img").convert("RGB") for i in range(1, 7)]
    specs: list[tuple[str, Image.Image, str | None, int]] = []
    specs.append(("01_cover1_225x318.png", _center_crop_resize(src[0], 225, 318), None, 0))
    specs.append(("02_cover2_424x600.jpg", _center_crop_resize(src[1], 424, 600), "JPEG", 90))
    specs.append(("03_cover3_223x317.png", _center_crop_resize(src[2], 223, 317), None, 0))
    specs.append(("04_cover4_256x256.png", _center_crop_resize(src[3], 256, 256), None, 0))
    specs.append(("05_cover5_320x480.png", _center_crop_resize(src[4], 320, 480), None, 0))
    specs.append(("06_cover6_350x350_heavy_jpeg.jpg", _center_crop_resize(src[5], 350, 350), "JPEG", 18))
    # text/typography overlay
    txt_im = _center_crop_resize(src[5], 360, 480)
    draw = ImageDraw.Draw(txt_im)
    for y, text in [(12, "BLOODSR 2x TEST"), (452, "small typography 1234567890")]:
        draw.rectangle([0, y - 2, 360, y + 14], fill=(0, 0, 0))
        draw.text((6, y), text, fill=(255, 255, 255))
    specs.append(("07_cover6_text_overlay_360x480.png", txt_im, None, 0))
    # soft gradient crop (top sky area)
    grad = src[0].crop((0, 0, 200, 300)).resize((200, 300), Image.LANCZOS)
    specs.append(("08_cover1_gradient_crop_200x300.png", grad, None, 0))
    specs.append(("09_cover2_372x240.jpg", _center_crop_resize(src[1], 372, 240), "JPEG", 55))
    specs.append(("10_cover3_300x375.png", _center_crop_resize(src[2], 300, 375), None, 0))

    paths: list[Path] = []
    for name, im, fmt, q in specs:
        p = COVERS / name
        if not p.exists():
            if fmt == "JPEG":
                im.save(p, format="JPEG", quality=q)
            else:
                im.save(p, format="PNG")
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", type=Path, required=True)
    ap.add_argument("--span", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import spandrel

    torch.set_grad_enabled(False)
    covers = ensure_test_covers()
    models = [("compact", args.compact), ("span", args.span)]
    for model_name, ckpt in models:
        out_dir = GOLDEN / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        model = spandrel.ModelLoader().load_from_file(str(ckpt))
        for cp in covers:
            stem = cp.stem
            rgb_u8 = np.asarray(Image.open(cp).convert("RGB"), dtype=np.uint8)
            x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            y = model(x)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            np.save(out_dir / f"{stem}.npy", y)
            Image.fromarray(np.round(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
                out_dir / f"{stem}.png"
            )
            print(f"{model_name:8s} {stem:36s} -> {y.shape[1]}x{y.shape[0]} golden saved")
    print(f"Wrote golden outputs under {GOLDEN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
