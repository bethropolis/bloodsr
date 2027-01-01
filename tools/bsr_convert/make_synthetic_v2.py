#!/usr/bin/env python3
"""Generates a deterministic synthetic `.bsr` v2 model for roundtrip/parity tests.

Pipeline (scale 2x):
  input_preprocess (3->4) -> conv3x3_direct (4->32) -> OP_DWCONV_PARTIAL (32ch, active 16, k) ->
  OP_SIMPLE_GATE (32->16) -> conv3x3_pixshuffle2x_out (16->RGBA8 2x).

The model contains no third-party weights and is MIT/CC0 synthetic test data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np

from bsr_spec import (
    ACT_CLAMP_01,
    ACT_NONE,
    ARCH_GENERIC_PLAN,
    BsrBuilder,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_RGBA8_UNORM,
    LAYOUT_CONV3X3_O4_HW_I4_4I4O,
    LAYOUT_DWCONV_PARTIAL_F16,
    LAYOUT_TAIL_PIXSHUFFLE2X_RGBA,
    LAYOUT_VEC4_FP32,
    LAYOUT_VEC_F16,
    NONE_ID,
    OP_CONV3X3_DIRECT,
    OP_CONV3X3_PIXSHUFFLE2X_OUT,
    OP_DWCONV_PARTIAL,
    OP_INPUT_PREPROCESS,
    OP_SIMPLE_GATE,
    SLOT_IS_INPUT,
    SLOT_IS_OUTPUT,
    SLOT_RAW_INPUT_RGBA8,
    OpDesc,
    SlotDesc,
    build_driver_canary_metadata,
    make_driver_canary_input_rgba8,
    parse_and_verify_bsr,
)
from reference_runner import run_bsr_fp32
from scheduler import assign_aliases_and_barriers
from swizzle import (
    pack_conv3x3_o4_hw_i4,
    pack_dwconv_partial_f16,
    pack_tail_pixshuffle2x_rgba,
    pack_vec4_fp32,
    pack_vec_f16,
)


def _build(kernel_size: int, metadata: Dict[str, Any]) -> bytes:
    if kernel_size not in (5, 7, 9):
        raise ValueError("kernel_size must be 5, 7 or 9")
    rng = np.random.default_rng(20261234 + kernel_size)

    # Deterministic small weights so FP16 activations stay well inside [-24, 24].
    conv1_w = (rng.standard_normal((32, 4, 3, 3)) * 0.06).astype(np.float32)
    conv1_b = (rng.standard_normal(32) * 0.02).astype(np.float32)
    dw_w = (rng.standard_normal((16, kernel_size, kernel_size)) * 0.16).astype(np.float32)
    dw_b = (rng.standard_normal(16) * 0.03).astype(np.float32)
    # A few rows intentionally exceed clamp_max before clamping to exercise clamping.
    if kernel_size == 7:
        dw_b[0] = 26.0
        dw_b[1] = -25.0
    tail_w = (rng.standard_normal((12, 16, 3, 3)) * 0.05).astype(np.float32)
    tail_b = (rng.standard_normal(12) * 0.01).astype(np.float32)

    b = BsrBuilder(
        arch_id=ARCH_GENERIC_PLAN,
        scale=2,
        recommended_halo_px=8,
        tile_align_px=4,
        flags=0,
        format_version=2,
        metadata=metadata,
    )
    # Slots (alias groups assigned by liveness below).
    slot_raw = 0
    slot_feat4 = 1
    slot_feat32 = 2
    slot_dw = 3
    slot_gate = 4
    slot_out = 5
    b.slots = [
        SlotDesc(slot_raw, 4, 1, DTYPE_RGBA8_UNORM, SLOT_IS_INPUT | SLOT_RAW_INPUT_RGBA8),
        SlotDesc(slot_feat4, 4, 1, DTYPE_F16, 0),
        SlotDesc(slot_feat32, 32, 1, DTYPE_F16, 0),
        SlotDesc(slot_dw, 32, 1, DTYPE_F16, 0),
        SlotDesc(slot_gate, 16, 1, DTYPE_F16, 0),
        SlotDesc(slot_out, 4, 2, DTYPE_RGBA8_UNORM, SLOT_IS_OUTPUT),
    ]

    ops = []
    ops.append(
        OpDesc(
            opcode=OP_INPUT_PREPROCESS,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_raw,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_feat4,
            weight_tid=NONE_ID,
            bias_tid=NONE_ID,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=3,
            out_c=3,
            in_c_pad=4,
            out_c_pad=4,
        )
    )

    w_bytes, w_dims = pack_conv3x3_o4_hw_i4(conv1_w)
    w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O4_HW_I4_4I4O, w_dims)
    b_bytes, b_pad = pack_vec4_fp32(conv1_b)
    b_tid = b.add_tensor(b_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (b_pad, 1, 1, 1), rank=1)
    ops.append(
        OpDesc(
            opcode=OP_CONV3X3_DIRECT,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_feat4,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_feat32,
            weight_tid=w_tid,
            bias_tid=b_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=4,
            out_c=32,
            in_c_pad=4,
            out_c_pad=32,
        )
    )

    dw_bytes, dw_dims = pack_dwconv_partial_f16(dw_w)
    dw_tid = b.add_tensor(dw_bytes, DTYPE_F16, LAYOUT_DWCONV_PARTIAL_F16, dw_dims, rank=3)
    dwb_bytes, dwb_len = pack_vec_f16(dw_b)
    dwb_tid = b.add_tensor(dwb_bytes, DTYPE_F16, LAYOUT_VEC_F16, (dwb_len, 1, 1, 1), rank=1)
    ops.append(
        OpDesc(
            opcode=OP_DWCONV_PARTIAL,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_feat32,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_dw,
            weight_tid=dw_tid,
            bias_tid=dwb_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=32,
            out_c=32,
            in_c_pad=32,
            out_c_pad=32,
            alpha=24.0,
            active_c=16,
            total_c=32,
            kernel_size=kernel_size,
        )
    )

    ops.append(
        OpDesc(
            opcode=OP_SIMPLE_GATE,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_dw,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_gate,
            weight_tid=NONE_ID,
            bias_tid=NONE_ID,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=32,
            out_c=16,
            in_c_pad=32,
            out_c_pad=16,
            total_c=32,
        )
    )

    tw_bytes, tb_bytes, tw_dims = pack_tail_pixshuffle2x_rgba(tail_w, tail_b)
    tw_tid = b.add_tensor(tw_bytes, DTYPE_F16, LAYOUT_TAIL_PIXSHUFFLE2X_RGBA, tw_dims)
    tb_tid = b.add_tensor(tb_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (16, 1, 1, 1), rank=1)
    ops.append(
        OpDesc(
            opcode=OP_CONV3X3_PIXSHUFFLE2X_OUT,
            act_kind=ACT_CLAMP_01,
            epilogue_flags=0,
            in_slot0=slot_gate,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_out,
            weight_tid=tw_tid,
            bias_tid=tb_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=16,
            out_c=12,
            in_c_pad=16,
            out_c_pad=16,
        )
    )

    b.ops = ops
    assign_aliases_and_barriers(b.slots, b.ops)
    return b.build()


def _canary_expected(blob: bytes) -> bytes:
    canary_in = make_driver_canary_input_rgba8()
    rgba = np.frombuffer(canary_in, dtype=np.uint8).reshape(8, 8, 4)
    out_rgba, _ = run_bsr_fp32(blob, rgba[..., :3])
    return out_rgba.tobytes()


def build_synthetic_v2_blob(kernel_size: int = 7) -> bytes:
    base_meta: Dict[str, Any] = {
        "arch": "synthetic_v2",
        "converter_version": "bsr_v2_synthetic",
        "creator_attribution": "BloodSR Lab (synthetic .bsr v2 fixture)",
        "license": "MIT",
        "mode": "v2",
        "model_name": f"SyntheticV2-k{kernel_size}",
        "source_pth_sha256": "00" * 32,
        "source_url": "https://example.invalid/synthetic-v2",
    }
    base = _build(kernel_size, base_meta)
    expected = _canary_expected(base)
    meta = dict(base_meta)
    meta["driver_canary"] = build_driver_canary_metadata(
        make_driver_canary_input_rgba8(), expected, max_mae_lsb=2.0, max_abs_lsb=16.0
    )
    blob = _build(kernel_size, meta)
    parsed = parse_and_verify_bsr(blob)
    if parsed["version"] != 2 or len(parsed["ops"]) != 5:
        raise ValueError("synthetic v2 build failed validation")
    return blob


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic .bsr v2 fixture")
    ap.add_argument("--kernel-size", type=int, default=7, choices=[5, 7, 9])
    ap.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures" / "bsr_v2_synthetic.bsr",
    )
    args = ap.parse_args()
    blob = build_synthetic_v2_blob(args.kernel_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)
    print(f"Wrote {args.output} ({len(blob)} bytes, version=2, kernel={args.kernel_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
