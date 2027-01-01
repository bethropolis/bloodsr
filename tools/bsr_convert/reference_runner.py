#!/usr/bin/env python3
"""Pure-NumPy (FP64-accumulated, FP32-stored) reference interpreter for `.bsr` v1 Direct/Winograd-free models.

This is a development-time oracle for Spike 0 and Milestone 1 parity checks. It executes every
OpDesc in a parsed `.bsr` with the exact GPU memory layouts (FP16 weights unpacked here, FP32
accumulation and activation) and returns an RGBA8 uint8 output image plus the full-precision
float32 RGB output before clamp.

Supported opcodes: OP_INPUT_PREPROCESS (5), OP_CONV3X3_DIRECT (1), OP_CONV1X1 (3),
OP_CONV3X3_PIXSHUFFLE2X_OUT (4), plus `.bsr` v2 OP_DWCONV_PARTIAL (16) and
OP_SIMPLE_GATE (17). Winograd (2) is intentionally refused until Milestone 3.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

try:
    from .bsr_spec import (
        ACT_CLAMP_01,
        ACT_NONE,
        ACT_PRELU,
        ACT_SILU,
        EPI_ACCUM_INTO_DST,
        EPI_ADD_NEAREST2X_INPUT,
        EPI_ADD_SRC1,
        EPI_SPAN_SYM_ATTN,
        LAYOUT_CONV1X1_O4_I4_4I4O,
        LAYOUT_CONV3X3_O4_HW_I4_4I4O,
        LAYOUT_TAIL_PIXSHUFFLE2X_RGBA,
        LAYOUT_VEC4_FP32,
        LAYOUT_WINOGRAD_F2X2_16_O4_I4_4I4O,
        NONE_ID,
        OP_CONV1X1,
        OP_CONV3X3_DIRECT,
        OP_CONV3X3_PIXSHUFFLE2X_OUT,
        OP_CONV3X3_WINOGRAD_F2X2,
        OP_DWCONV_PARTIAL,
        OP_INPUT_PREPROCESS,
        OP_SIMPLE_GATE,
        parse_and_verify_bsr,
    )
except ImportError:
    from bsr_spec import (
        ACT_CLAMP_01,
        ACT_NONE,
        ACT_PRELU,
        ACT_SILU,
        EPI_ACCUM_INTO_DST,
        EPI_ADD_NEAREST2X_INPUT,
        EPI_ADD_SRC1,
        EPI_SPAN_SYM_ATTN,
        LAYOUT_CONV1X1_O4_I4_4I4O,
        LAYOUT_CONV3X3_O4_HW_I4_4I4O,
        LAYOUT_TAIL_PIXSHUFFLE2X_RGBA,
        LAYOUT_VEC4_FP32,
        LAYOUT_WINOGRAD_F2X2_16_O4_I4_4I4O,
        NONE_ID,
        OP_CONV1X1,
        OP_CONV3X3_DIRECT,
        OP_CONV3X3_PIXSHUFFLE2X_OUT,
        OP_CONV3X3_WINOGRAD_F2X2,
        OP_DWCONV_PARTIAL,
        OP_INPUT_PREPROCESS,
        OP_SIMPLE_GATE,
        parse_and_verify_bsr,
    )


def _tensor_bytes(parsed: Dict, tid: int) -> bytes:
    if tid == NONE_ID:
        return b""
    t = parsed["tensors"][tid]
    slab = parsed["weight_slab"]
    return slab[t.offset : t.offset + t.byte_size]


def _tensor_f32(parsed: Dict, tid: int) -> np.ndarray:
    raw = _tensor_bytes(parsed, tid)
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def _unpack_conv3x3(parsed: Dict, tid: int, o_pad: int, i_pad: int) -> np.ndarray:
    raw = _tensor_bytes(parsed, tid)
    w = np.frombuffer(raw, dtype="<f2").reshape(o_pad // 4, 3, 3, i_pad // 4, 4, 4).astype(np.float64)
    # [O/4, ky, kx, I/4, in_lane, out_lane] -> [O, I, ky, kx]
    w = np.transpose(w, (0, 5, 3, 4, 1, 2)).reshape(o_pad, i_pad, 3, 3)
    return w


def _unpack_conv1x1(parsed: Dict, tid: int, o_pad: int, i_pad: int) -> np.ndarray:
    raw = _tensor_bytes(parsed, tid)
    w = np.frombuffer(raw, dtype="<f2").reshape(o_pad // 4, i_pad // 4, 4, 4).astype(np.float64)
    # [O/4, I/4, in_lane, out_lane] -> [O, I]
    w = np.transpose(w, (0, 3, 1, 2)).reshape(o_pad, i_pad)
    return w


def _unpack_tail(parsed: Dict, tid: int, i_pad: int) -> np.ndarray:
    raw = _tensor_bytes(parsed, tid)
    w = np.frombuffer(raw, dtype="<f2").reshape(4, 3, 3, i_pad // 4, 4, 4).astype(np.float64)
    # [subpx, ky, kx, I/4, in_lane, rgba] -> [subpx, rgba, I, ky, kx]
    w = np.transpose(w, (0, 5, 3, 4, 1, 2)).reshape(4, 4, i_pad, 3, 3)
    return w


def _apply_activation(x: np.ndarray, act: int, aux_tid: int, parsed: Dict) -> np.ndarray:
    if act == ACT_NONE:
        return x
    if act == ACT_PRELU:
        slopes = _tensor_f32(parsed, aux_tid)[: x.shape[-1]]
        return np.where(x >= 0.0, x, x * slopes.reshape((1, 1) + (x.shape[-1],)))
    if act == ACT_SILU:
        return x / (1.0 + np.exp(-x))
    if act == ACT_CLAMP_01:
        return np.clip(x, 0.0, 1.0)
    raise ValueError(f"Unsupported activation kind: {act}")


def _conv3x3(x: np.ndarray, w: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    h, wd, cin = x.shape
    cout = w.shape[0]
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
    out = np.zeros((h, wd, cout), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            patch = xp[ky : ky + h, kx : kx + wd, :]  # [H,W,Cin]
            out += patch @ w[:, :, ky, kx].T  # [H,W,Cout]
    if bias is not None:
        out += bias.reshape(-1)[:cout]
    return out


def run_bsr_fp32(
    blob: bytes,
    rgb_u8: np.ndarray,
    trace: Dict[int, np.ndarray] | None = None,
    f16_storage: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs a parsed `.bsr` blob on an HxWx3 uint8 RGB image.

    Returns `(rgba8_out, rgb_f32_preclamp)` where `rgba8_out` is H2xW2x4 uint8 and
    `rgb_f32_preclamp` is the float64 RGB tensor before final clamp/quantization (H2xW2x3).
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8, got {rgb_u8.shape}")
    parsed = parse_and_verify_bsr(blob)
    header = parsed
    in_h, in_w = rgb_u8.shape[0], rgb_u8.shape[1]
    out_h, out_w = in_h * header["scale"], in_w * header["scale"]

    slot_desc = {s.slot_id: s for s in parsed["slots"]}
    bufs: Dict[int, np.ndarray] = {}

    def _store(arr: np.ndarray) -> np.ndarray:
        if f16_storage:
            return arr.astype(np.float16).astype(np.float64)
        return arr
    raw_rgba = np.zeros((in_h, in_w, 4), dtype=np.uint8)
    raw_rgba[..., :3] = rgb_u8
    raw_rgba[..., 3] = 255

    preclamp: np.ndarray | None = None
    for op in parsed["ops"]:
        out_desc = slot_desc[op.out_slot]
        oy = out_h if out_desc.scale_num == 2 else in_h
        ox = out_w if out_desc.scale_num == 2 else in_w

        if op.opcode == OP_INPUT_PREPROCESS:
            raw = raw_rgba.astype(np.float64) / 255.0
            px = raw.copy()
            if op.bias_tid != NONE_ID:
                norm = _tensor_f32(parsed, op.bias_tid)
                in_mean = norm[0:3]
                in_scale = norm[4]
                px[..., :3] = (px[..., :3] - in_mean) * in_scale
            px[..., 3] = 0.0
            bufs[op.out_slot] = _store(px)

        elif op.opcode == OP_CONV3X3_DIRECT:
            x = bufs[op.in_slot0]
            w = _unpack_conv3x3(parsed, op.weight_tid, op.out_c_pad, op.in_c_pad)
            bias = _tensor_f32(parsed, op.bias_tid) if op.bias_tid != NONE_ID else None
            out = _conv3x3(x, w, bias)
            out = _apply_activation(out, op.act_kind, op.aux_param_tid, parsed)
            if op.epilogue_flags & EPI_SPAN_SYM_ATTN:
                skip = bufs[op.in_slot1]
                sim_att = 1.0 / (1.0 + np.exp(-out)) + op.alpha
                out = (out + skip[: out.shape[0], : out.shape[1], : out.shape[2]]) * sim_att
            elif op.epilogue_flags & EPI_ADD_SRC1:
                skip = bufs[op.in_slot1]
                out = out + skip[: out.shape[0], : out.shape[1], : out.shape[2]]
            bufs[op.out_slot] = _store(out)

        elif op.opcode == OP_CONV1X1:
            x = bufs[op.in_slot0]
            w = _unpack_conv1x1(parsed, op.weight_tid, op.out_c_pad, op.in_c_pad)
            if (op.epilogue_flags & EPI_ACCUM_INTO_DST) and op.out_slot in bufs:
                acc = bufs[op.out_slot].astype(np.float64)
            else:
                acc = np.zeros((x.shape[0], x.shape[1], op.out_c_pad), dtype=np.float64)
            if op.bias_tid != NONE_ID:
                acc += _tensor_f32(parsed, op.bias_tid).reshape(-1)[: op.out_c_pad]
            acc += x @ w.T
            acc = _apply_activation(acc, op.act_kind, op.aux_param_tid, parsed)
            bufs[op.out_slot] = _store(acc)

        elif op.opcode == OP_CONV3X3_PIXSHUFFLE2X_OUT:
            x = bufs[op.in_slot0]
            w = _unpack_tail(parsed, op.weight_tid, op.in_c_pad)  # [4,4,I,3,3]
            bias = _tensor_f32(parsed, op.bias_tid).reshape(4, 4)
            acc = np.zeros((in_h, in_w, 4, 4), dtype=np.float64)
            xp = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
            for ky in range(3):
                for kx in range(3):
                    patch = xp[ky : ky + in_h, kx : kx + in_w, :]
                    # w: [sub=4, rgba=4, I, ky, kx]
                    wblk = w[:, :, :, ky, kx]  # [4,4,I]
                    # out[H,W,sub,rgba] += patch @ wblk.transpose(0,2,1) -> [H,W,4,4]
                    acc += np.einsum("hwi,sri->hwsr", patch, wblk, optimize=True)
            for sub in range(4):
                acc[..., sub, :] += bias[sub]

            out_mean = np.zeros(4)
            out_scale = 1.0
            if op.aux_param_tid != NONE_ID:
                aux = _tensor_f32(parsed, op.aux_param_tid)
                out_mean = aux[0:4]
                out_scale = aux[4]
            if out_mean[3] == 0.0 and op.aux_param_tid != NONE_ID:
                out_mean[3] = 1.0

            skip_rgb = np.zeros((in_h, in_w, 4), dtype=np.float64)
            if (op.epilogue_flags & EPI_ADD_NEAREST2X_INPUT) and op.in_slot1 != NONE_ID:
                raw = raw_rgba.astype(np.float64) / 255.0
                skip_rgb = raw.copy()
                skip_rgb[..., 3] = 0.0

            out_rgba_u8 = np.zeros((out_h, out_w, 4), dtype=np.uint8)
            out_rgb_f = np.zeros((out_h, out_w, 3), dtype=np.float32)
            for sub in range(4):
                px = acc[..., sub, :] * out_scale + out_mean + skip_rgb
                py = sub >> 1
                pxx = sub & 1
                out_rgb_f[py::2, pxx::2, :] = px[..., :3].astype(np.float32)
                clamped = np.clip(px, 0.0, 1.0)
                out_rgba_u8[py::2, pxx::2, :] = np.round(clamped * 255.0).astype(np.uint8)
                out_rgba_u8[py::2, pxx::2, 3] = 255
            preclamp = out_rgb_f
            bufs[op.out_slot] = out_rgba_u8

        elif op.opcode == OP_DWCONV_PARTIAL:
            x = bufs[op.in_slot0]
            total = op.total_c if op.total_c else op.in_c_pad
            active = op.active_c
            k = op.kernel_size
            w_raw = _tensor_bytes(parsed, op.weight_tid)
            w = np.frombuffer(w_raw, dtype="<f2").astype(np.float64).reshape(active, k, k)
            b_raw = _tensor_bytes(parsed, op.bias_tid)
            bias = np.frombuffer(b_raw, dtype="<f2").astype(np.float64).reshape(active)
            out = x[..., :total].astype(np.float64).copy()
            pad = k // 2
            xp = np.pad(x[..., :active], ((pad, pad), (pad, pad), (0, 0)), mode="constant")
            acc = np.zeros((x.shape[0], x.shape[1], active), dtype=np.float64)
            for ky in range(k):
                for kx in range(k):
                    acc += xp[ky : ky + x.shape[0], kx : kx + x.shape[1], :] * w[:, ky, kx].reshape(1, 1, active)
            acc += bias.reshape(1, 1, active)
            acc = np.clip(acc, -op.alpha, op.alpha)
            out[..., :active] = acc
            bufs[op.out_slot] = _store(out)

        elif op.opcode == OP_SIMPLE_GATE:
            x = bufs[op.in_slot0]
            total = op.total_c if op.total_c else op.in_c_pad
            half = total // 2
            bufs[op.out_slot] = _store(x[..., :half] * x[..., half:total])

        elif op.opcode == OP_CONV3X3_WINOGRAD_F2X2:
            if _tensor_bytes(parsed, op.weight_tid):
                raise NotImplementedError("Winograd interpreter not implemented yet (Milestone 3)")
            raise NotImplementedError("Winograd workspace path not implemented")

        else:
            raise ValueError(f"Unknown opcode {op.opcode}")
        if trace is not None:
            trace[op.out_slot] = bufs[op.out_slot].copy()

    # Find final output slot
    out_slot = next(s.slot_id for s in parsed["slots"] if s.flags & 2)
    assert isinstance(bufs[out_slot], np.ndarray) and bufs[out_slot].dtype == np.uint8
    assert preclamp is not None
    return bufs[out_slot], preclamp


def _main() -> int:
    ap = argparse.ArgumentParser(description="Run a .bsr model with the pure NumPy FP32 reference")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path, help="RGB PNG/JPEG image")
    ap.add_argument("--output-npy", type=Path)
    ap.add_argument("--output-png", type=Path)
    args = ap.parse_args()

    from PIL import Image

    rgb = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.uint8)
    rgba_u8, rgb_pre = run_bsr_fp32(args.model.read_bytes(), rgb)
    if args.output_npy:
        args.output_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output_npy, rgba_u8[..., :3])
    if args.output_png:
        args.output_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba_u8[..., :3]).save(args.output_png)
    print(f"Ran {args.model.name} on {tuple(rgb.shape[:2])} -> {tuple(rgba_u8.shape[:2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
