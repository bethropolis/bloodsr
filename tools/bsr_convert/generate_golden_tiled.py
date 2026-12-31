"""Generate exact FP32 PyTorch/spandrel golden output for a large input via overlapped tiles.

Offline-only tool (no runtime dependency). Each tile includes `--halo` input pixels of context;
use a halo at least as large as the model's receptive-field radius (for example 24–32 input
pixels) so tiled output matches full-frame inference up to FP32 summation order.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--halo", type=int, default=32)
    ap.add_argument("--scale", type=int, default=2)
    args = ap.parse_args()

    import torch
    import spandrel

    torch.set_grad_enabled(False)
    model = spandrel.ModelLoader().load_from_file(str(args.checkpoint))
    rgb = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.uint8)
    H, W, _ = rgb.shape
    out = np.zeros((H * args.scale, W * args.scale, 3), dtype=np.float32)
    cover = np.zeros((H * args.scale, W * args.scale), dtype=np.bool_)
    step = args.tile - 2 * args.halo
    assert step > 0
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            vy0, vy1 = y0, min(H, y0 + step)
            vx0, vx1 = x0, min(W, x0 + step)
            # Context halo on every side of the valid step tile (clamped to image bounds).
            iy0, iy1 = max(0, vy0 - args.halo), min(H, vy1 + args.halo)
            ix0, ix1 = max(0, vx0 - args.halo), min(W, vx1 + args.halo)
            tile = rgb[iy0:iy1, ix0:ix1]
            x = torch.from_numpy(tile.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            y = model(x)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            oy0, oy1 = vy0 * args.scale, vy1 * args.scale
            ox0, ox1 = vx0 * args.scale, vx1 * args.scale
            sy0 = (vy0 - iy0) * args.scale
            sy1 = sy0 + (oy1 - oy0)
            sx0 = (vx0 - ix0) * args.scale
            sx1 = sx0 + (ox1 - ox0)
            out[oy0:oy1, ox0:ox1] = y[sy0:sy1, sx0:sx1]
            cover[oy0:oy1, ox0:ox1] = True
            print(f"tile in=({ix0},{iy0})..({ix1},{iy1}) valid=({vx0},{vy0})..({vx1},{vy1})")
    assert cover.all(), "internal error: uncovered output pixels"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, out)
    print(f"wrote {args.output} shape={out.shape[1]}x{out.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
