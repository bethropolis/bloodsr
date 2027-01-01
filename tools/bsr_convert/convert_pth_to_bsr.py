#!/usr/bin/env python3
"""Direct PyTorch (.pth) -> BloodSR (.bsr v1) converter. Zero ONNX involved!

Usage:
  # 1. Inspect checkpoint keys & hyperparameters first (Spike 0):
  python3 tools/bsr_convert/convert_pth_to_bsr.py --inspect --input path/to/model.pth

  # 2. Convert Compact or SPAN directly to .bsr:
  python3 tools/bsr_convert/convert_pth_to_bsr.py \
    --input path/to/model.pth \
    --output path/to/my-model-o8.bsr \
    --mode o8 \
    --model-name "My Model 2x" \
    --model-url "https://example.com/my-model" \
    --creator "Creator Name" \
    --license "MIT"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bsr_spec import (
    ACT_CLAMP_01,
    ACT_NONE,
    ACT_PRELU,
    ACT_SILU,
    ARCH_COMPACT_V1,
    ARCH_SPAN_V1,
    BsrBuilder,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_RGBA8_UNORM,
    EPI_ACCUM_INTO_DST,
    EPI_ADD_NEAREST2X_INPUT,
    EPI_ADD_SRC1,
    EPI_SPAN_SYM_ATTN,
    FLAG_HAS_WINOGRAD,
    FLAG_IN_NORM,
    FLAG_SPAN_REPARAM,
    LAYOUT_CONV1X1_O4_I4_4I4O,
    LAYOUT_CONV3X3_O4_HW_I4_4I4O,
    LAYOUT_CONV3X3_O8_HW_I4_4I8O,
    LAYOUT_TAIL_PIXSHUFFLE2X_RGBA,
    LAYOUT_VEC4_FP32,
    LAYOUT_WINOGRAD_F2X2_16_O4_I4_4I4O,
    NONE_ID,
    OP_CONV1X1,
    OP_CONV3X3_DIRECT,
    OP_CONV3X3_PIXSHUFFLE2X_OUT,
    OP_CONV3X3_WINOGRAD_F2X2,
    OP_INPUT_PREPROCESS,
    OpDesc,
    SLOT_IS_INPUT,
    SLOT_IS_OUTPUT,
    SLOT_RAW_INPUT_RGBA8,
    SLOT_WINOGRAD_WS,
    SlotDesc,
    build_driver_canary_metadata,
    make_driver_canary_input_rgba8,
    parse_and_verify_bsr,
)
from reparam import fold_conv3xc
from scheduler import assign_aliases_and_barriers
from swizzle import (
    pack_conv1x1_o4_i4,
    pack_conv3x3_o4_hw_i4,
    pack_conv3x3_o8_hw_i4,
    pack_tail_pixshuffle2x_rgba,
    pack_vec4_fp32,
    pack_winograd_f2x2_o4_i4,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state_dict(pth_path: Path) -> Dict[str, np.ndarray]:
    if pth_path.suffix.lower() == ".safetensors":
        from safetensors.numpy import load_file

        return {k: np.asarray(v) for k, v in load_file(str(pth_path)).items()}
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required ONLY offline at dev-time to read .pth checkpoints. "
            "Install torch in a local venv."
        ) from exc

    raw = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    return {k: v.detach().cpu().numpy() for k, v in raw.items() if hasattr(v, "detach")}


def compute_driver_canary_expected(pth_path: Path, input_rgba8: bytes) -> bytes:
    """Runs the 8x8 canary through the offline PyTorch/spandrel reference (FP32 golden)."""
    import torch
    import spandrel

    arr = np.frombuffer(input_rgba8, dtype=np.uint8).reshape(8, 8, 4)
    torch.set_grad_enabled(False)
    model = spandrel.ModelLoader().load_from_file(str(pth_path))
    model.eval()
    x = torch.from_numpy(arr[..., :3].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    y = model(x)[0].permute(1, 2, 0).detach().cpu().numpy()
    if y.shape[:2] != (16, 16):
        raise ValueError(f"unexpected canary output shape from spandrel: {y.shape}")
    out = np.empty((16, 16, 4), dtype=np.uint8)
    out[..., :3] = np.round(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[..., 3] = 255
    return out.tobytes()


def detect_arch(sd: Dict[str, np.ndarray]) -> str:
    keys = list(sd.keys())
    if any(k.startswith("body.0.weight") for k in keys):
        return "compact"
    if any("block_1" in k or "conv_cat" in k for k in keys):
        return "span"
    raise ValueError(f"Unrecognized checkpoint structure. First 10 keys: {keys[:10]}")


def convert_compact(sd: Dict[str, np.ndarray], mode: str, metadata: Dict[str, Any]) -> bytes:
    """Converts SRVGGNetCompact (body.0, body.1, ..., body.N) directly to .bsr v1."""
    # Count sequential body layers: [Conv, PReLU, Conv, PReLU, ..., FinalConv]
    conv_indices = sorted(
        int(k.split(".")[1])
        for k in sd.keys()
        if k.startswith("body.") and k.endswith(".weight") and sd[k].ndim == 4
    )
    if len(conv_indices) < 2:
        raise ValueError("Expected at least 2 conv layers in SRVGGNetCompact")

    nf = int(sd[f"body.{conv_indices[0]}.weight"].shape[0])
    out_ch = int(sd[f"body.{conv_indices[-1]}.weight"].shape[0])
    scale = int(round((out_ch / 3) ** 0.5))
    assert scale == 2, f"Expected 2x model, got {scale}x"

    flags = FLAG_HAS_WINOGRAD if mode == "winograd" else 0
    b = BsrBuilder(
        arch_id=ARCH_COMPACT_V1,
        scale=scale,
        recommended_halo_px=max(16, len(conv_indices) + 4),
        flags=flags,
        metadata=metadata,
    )

    # Slots: 0 = raw RGBA8 input, 1 = preprocessed f16vec4, 2..N = virtual feature maps, last = RGBA8 output
    slot_raw_in = 0
    slot_feat_in = 1
    b.slots.append(SlotDesc(slot_raw_in, 4, 1, DTYPE_RGBA8_UNORM, SLOT_IS_INPUT | SLOT_RAW_INPUT_RGBA8))
    b.slots.append(SlotDesc(slot_feat_in, 4, 1, DTYPE_F16, 0))

    b.ops.append(
        OpDesc(
            opcode=OP_INPUT_PREPROCESS,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_raw_in,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_feat_in,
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

    winograd_ws_slot = NONE_ID
    if mode == "winograd":
        winograd_ws_slot = 2
        b.slots.append(SlotDesc(winograd_ws_slot, nf, 1, DTYPE_F16, SLOT_WINOGRAD_WS, spatial_mult=4))

    prev_slot = slot_feat_in
    next_slot_id = len(b.slots)

    # Hidden convs (all except final PixelShuffle conv)
    for idx_pos, body_idx in enumerate(conv_indices[:-1]):
        w = sd[f"body.{body_idx}.weight"]
        bias = sd[f"body.{body_idx}.bias"]
        prelu_key = f"body.{body_idx + 1}.weight"
        has_prelu = prelu_key in sd

        in_c, out_c = int(w.shape[1]), int(w.shape[0])
        in_c4 = (in_c + 3) // 4
        out_c4 = (out_c + 3) // 4
        use_wino = mode == "winograd" and in_c >= 16 and out_c >= 16 and in_c4 == out_c4

        if use_wino:
            w_bytes, w_dims = pack_winograd_f2x2_o4_i4(w)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_WINOGRAD_F2X2_16_O4_I4_4I4O, w_dims)
            opcode = OP_CONV3X3_WINOGRAD_F2X2
            scratch = winograd_ws_slot
        elif mode == "o8":
            w_bytes, w_dims = pack_conv3x3_o8_hw_i4(w)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O8_HW_I4_4I8O, w_dims)
            opcode = OP_CONV3X3_DIRECT
            scratch = NONE_ID
        else:
            w_bytes, w_dims = pack_conv3x3_o4_hw_i4(w)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O4_HW_I4_4I4O, w_dims)
            opcode = OP_CONV3X3_DIRECT
            scratch = NONE_ID

        b_bytes, b_pad = pack_vec4_fp32(bias)
        b_tid = b.add_tensor(b_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (b_pad, 1, 1, 1), rank=1)

        aux_tid = NONE_ID
        act_kind = ACT_NONE
        if has_prelu:
            slope = sd[prelu_key]
            if slope.size == 1:
                slope = np.full(out_c, float(slope.reshape(-1)[0]), dtype=np.float32)
            s_bytes, s_pad = pack_vec4_fp32(slope)
            aux_tid = b.add_tensor(s_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (s_pad, 1, 1, 1), rank=1)
            act_kind = ACT_PRELU

        out_slot = next_slot_id
        next_slot_id += 1
        b.slots.append(SlotDesc(out_slot, w_dims[0], 1, DTYPE_F16, 0))

        b.ops.append(
            OpDesc(
                opcode=opcode,
                act_kind=act_kind,
                epilogue_flags=0,
                in_slot0=prev_slot,
                in_slot1=NONE_ID,
                in_slot2=NONE_ID,
                out_slot=out_slot,
                weight_tid=w_tid,
                bias_tid=b_tid,
                aux_param_tid=aux_tid,
                scratch_slot=scratch,
                in_c=in_c,
                out_c=out_c,
                in_c_pad=w_dims[1],
                out_c_pad=w_dims[0],
            )
        )
        prev_slot = out_slot

    # Tail Conv3x3(nf -> 12) fused with PixelShuffle(2x) + Nearest2x raw input skip
    last_idx = conv_indices[-1]
    tw = sd[f"body.{last_idx}.weight"]
    tb = sd[f"body.{last_idx}.bias"]
    tw_bytes, tb_bytes, tw_dims = pack_tail_pixshuffle2x_rgba(tw, tb)
    tw_tid = b.add_tensor(tw_bytes, DTYPE_F16, LAYOUT_TAIL_PIXSHUFFLE2X_RGBA, tw_dims)
    tb_tid = b.add_tensor(tb_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (16, 1, 1, 1), rank=1)

    out_slot = next_slot_id
    b.slots.append(SlotDesc(out_slot, 4, 2, DTYPE_RGBA8_UNORM, SLOT_IS_OUTPUT))
    b.ops.append(
        OpDesc(
            opcode=OP_CONV3X3_PIXSHUFFLE2X_OUT,
            act_kind=ACT_CLAMP_01,
            epilogue_flags=EPI_ADD_NEAREST2X_INPUT,
            in_slot0=prev_slot,
            in_slot1=slot_raw_in,
            in_slot2=NONE_ID,
            out_slot=out_slot,
            weight_tid=tw_tid,
            bias_tid=tb_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=int(tw.shape[1]),
            out_c=12,
            in_c_pad=tw_dims[1],
            out_c_pad=16,
        )
    )

    assign_aliases_and_barriers(b.slots, b.ops)
    return b.build()


SPAN_RGB_MEAN = (0.4488, 0.4371, 0.4040)
SPAN_IMG_RANGE = 255.0


def _pack_norm_vec4(mean: Tuple[float, float, float], scale: float) -> Tuple[bytes, int]:
    """Packs the two vec4 slots read by `01_input_preprocess.comp` / tail shader:
    [mean_r, mean_g, mean_b, 0.0, scale, 0.0, 0.0, 0.0].
    """
    vals = np.array([mean[0], mean[1], mean[2], 0.0, scale, 0.0, 0.0, 0.0], dtype="<f4")
    return vals.tobytes(), 8


def _fold_conv3xc_from_sd(sd: Dict[str, np.ndarray], prefix: str) -> Tuple[np.ndarray, np.ndarray]:
    """Folds a SPAN `Conv3XC` block at `prefix` using the same math as the reference
    `Conv3XC.update_params()` (eval mode recomputes eval_conv from sk + conv.0/1/2).

    The stored `prefix.eval_conv.*` tensors are ignored: spandrel's SPAN.forward calls
    `update_params()` in eval mode, so the folded branches are the authoritative weights.
    """
    sk_w = sd[f"{prefix}.sk.weight"]
    sk_b = sd[f"{prefix}.sk.bias"]
    c0_w = sd[f"{prefix}.conv.0.weight"]
    c0_b = sd[f"{prefix}.conv.0.bias"]
    c1_w = sd[f"{prefix}.conv.1.weight"]
    c1_b = sd[f"{prefix}.conv.1.bias"]
    c2_w = sd[f"{prefix}.conv.2.weight"]
    c2_b = sd[f"{prefix}.conv.2.bias"]
    return fold_conv3xc(sk_w, sk_b, c0_w, c0_b, c1_w, c1_b, c2_w, c2_b, has_residual_identity=False)


def _span_conv(sd: Dict[str, np.ndarray], prefix: str) -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(weight, bias)` for a SPAN Conv3XC or already-folded plain 3x3 Conv2d."""
    sk_key = f"{prefix}.sk.weight"
    if sk_key in sd:
        return _fold_conv3xc_from_sd(sd, prefix)
    w_key = f"{prefix}.weight"
    b_key = f"{prefix}.bias"
    if w_key in sd and b_key in sd:
        w = sd[w_key]
        b = sd[b_key]
        if w.ndim != 4 or w.shape[2] != 3 or w.shape[3] != 3:
            raise ValueError(f"SPAN `{prefix}.weight` must be a plain 3x3 Conv2d weight")
        return w.astype(np.float32), b.astype(np.float32).reshape(-1)
    raise ValueError(
        f"SPAN `{prefix}` must provide either Conv3XC (`sk` + `conv.0/1/2`) "
        "or already-folded plain 3x3 `.weight`/`.bias`"
    )


def _span_in_channels(sd: Dict[str, np.ndarray], prefix: str) -> int:
    if f"{prefix}.sk.weight" in sd:
        return int(sd[f"{prefix}.sk.weight"].shape[1])
    if f"{prefix}.weight" in sd:
        w = sd[f"{prefix}.weight"]
        if w.ndim != 4 or w.shape[2] != 3 or w.shape[3] != 3:
            raise ValueError(f"SPAN `{prefix}.weight` must be a plain 3x3 Conv2d weight [C_out, C_in, 3, 3]")
        return int(w.shape[1])
    raise ValueError(f"SPAN `{prefix}` missing weight (or Conv3XC sk/conv.0..2)")


def convert_span(sd: Dict[str, np.ndarray], mode: str, metadata: Dict[str, Any]) -> bytes:
    """Converts SPAN (32/48nf, 2x) with Conv3XC folding or plain folded 3x3 weights."""
    if not any(k.startswith("conv_1.") for k in sd):
        raise ValueError("Not a SPAN checkpoint (missing conv_1.* keys)")

    if "conv_1.sk.weight" in sd:
        nf = int(sd["conv_1.sk.weight"].shape[0])
    else:
        w1 = sd.get("conv_1.weight")
        if w1 is None or w1.ndim != 4 or w1.shape[2] != 3 or w1.shape[3] != 3:
            raise ValueError("SPAN conv_1 must be Conv3XC (sk) or plain 3x3 Conv2d")
        nf = int(w1.shape[0])
    blocks = sorted(
        int(k.split(".")[0].removeprefix("block_"))
        for k in sd
        if k.startswith("block_") and k.endswith(".c1_r.sk.weight")
    )
    if not blocks:
        blocks = sorted(
            int(k.split(".")[0].removeprefix("block_"))
            for k in sd
            if k.startswith("block_") and k.endswith(".c1_r.weight")
        )
    if not blocks or blocks != list(range(1, len(blocks) + 1)):
        raise ValueError(f"Unexpected SPAN blocks: {blocks}")

    up_w = sd["upsampler.0.weight"]
    up_b = sd["upsampler.0.bias"]
    scale = int(round((up_w.shape[0] / 3) ** 0.5))
    assert scale == 2, f"Expected 2x model, got {scale}x"

    flags = FLAG_IN_NORM | FLAG_SPAN_REPARAM
    if mode == "winograd":
        flags |= FLAG_HAS_WINOGRAD
    b = BsrBuilder(
        arch_id=ARCH_SPAN_V1,
        scale=scale,
        recommended_halo_px=24,
        flags=flags,
        in_mean=(*SPAN_RGB_MEAN, 0.0),
        in_scale=SPAN_IMG_RANGE,
        out_mean=(0.0, 0.0, 0.0, 0.0),
        out_scale=1.0,
        metadata=metadata,
    )

    # Slot 0 raw RGBA8 input, slot 1 preprocessed normalized f16vec4.
    slot_raw_in = 0
    slot_feat_in = 1
    b.slots.append(SlotDesc(slot_raw_in, 4, 1, DTYPE_RGBA8_UNORM, SLOT_IS_INPUT | SLOT_RAW_INPUT_RGBA8))
    b.slots.append(SlotDesc(slot_feat_in, 4, 1, DTYPE_F16, 0))

    # Input normalization tensor read by 01_input_preprocess.comp via pc.bias_ptr.
    norm_bytes, _ = _pack_norm_vec4(SPAN_RGB_MEAN, SPAN_IMG_RANGE)
    norm_tid = b.add_tensor(norm_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (8, 1, 1, 1), rank=1)

    b.ops.append(
        OpDesc(
            opcode=OP_INPUT_PREPROCESS,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=slot_raw_in,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=slot_feat_in,
            weight_tid=NONE_ID,
            bias_tid=norm_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=3,
            out_c=3,
            in_c_pad=4,
            out_c_pad=4,
        )
    )

    next_slot = 2
    winograd_ws_slot = NONE_ID
    if mode == "winograd":
        winograd_ws_slot = next_slot
        next_slot += 1
        b.slots.append(SlotDesc(winograd_ws_slot, nf, 1, DTYPE_F16, SLOT_WINOGRAD_WS, spatial_mult=4))

    def new_slot(channels: int) -> int:
        nonlocal next_slot
        sid = next_slot
        next_slot += 1
        b.slots.append(SlotDesc(sid, channels, 1, DTYPE_F16, 0))
        return sid

    def add_conv3x3(
        in_slot: int,
        weight: np.ndarray,
        bias: np.ndarray,
        act_kind: int,
        epilogue: int = 0,
        in_slot1: int = NONE_ID,
        alpha: float = 0.0,
    ) -> int:
        w_in_c = int(weight.shape[1])
        w_out_c = int(weight.shape[0])
        w_in_c4 = (w_in_c + 3) // 4
        w_out_c4 = (w_out_c + 3) // 4
        use_wino = (mode == "winograd" and w_in_c >= 16 and w_out_c >= 16 and w_in_c4 == w_out_c4)
        if use_wino:
            w_bytes, w_dims = pack_winograd_f2x2_o4_i4(weight)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_WINOGRAD_F2X2_16_O4_I4_4I4O, w_dims)
            opcode = OP_CONV3X3_WINOGRAD_F2X2
            scratch = winograd_ws_slot
        elif mode == "o8":
            w_bytes, w_dims = pack_conv3x3_o8_hw_i4(weight)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O8_HW_I4_4I8O, w_dims)
            opcode = OP_CONV3X3_DIRECT
            scratch = NONE_ID
        else:
            w_bytes, w_dims = pack_conv3x3_o4_hw_i4(weight)
            w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O4_HW_I4_4I4O, w_dims)
            opcode = OP_CONV3X3_DIRECT
            scratch = NONE_ID
        b_bytes, b_pad = pack_vec4_fp32(bias)
        b_tid = b.add_tensor(b_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (b_pad, 1, 1, 1), rank=1)
        out_slot = new_slot(int(w_dims[0]))
        b.ops.append(
            OpDesc(
                opcode=opcode,
                act_kind=act_kind,
                epilogue_flags=epilogue,
                in_slot0=in_slot,
                in_slot1=in_slot1,
                in_slot2=NONE_ID,
                out_slot=out_slot,
                weight_tid=w_tid,
                bias_tid=b_tid,
                aux_param_tid=NONE_ID,
                scratch_slot=scratch,
                in_c=int(weight.shape[1]),
                out_c=int(weight.shape[0]),
                in_c_pad=int(w_dims[1]),
                out_c_pad=int(w_dims[0]),
                alpha=alpha,
            )
        )
        return out_slot

    def add_conv1x1(
        in_slot: int,
        weight: np.ndarray,
        bias: np.ndarray | None,
        act_kind: int,
        out_slot: int | None = None,
        accum: bool = False,
        epilogue: int = 0,
    ) -> int:
        w2d = weight.reshape(weight.shape[0], weight.shape[1])
        w_bytes, w_dims = pack_conv1x1_o4_i4(w2d)
        w_tid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV1X1_O4_I4_4I4O, w_dims)
        b_tid = NONE_ID
        if bias is not None:
            b_bytes, b_pad = pack_vec4_fp32(bias)
            b_tid = b.add_tensor(b_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (b_pad, 1, 1, 1), rank=1)
        if out_slot is None:
            out_slot = new_slot(int(w_dims[0]))
        flags = epilogue | (EPI_ACCUM_INTO_DST if accum else 0)
        b.ops.append(
            OpDesc(
                opcode=OP_CONV1X1,
                act_kind=act_kind,
                epilogue_flags=flags,
                in_slot0=in_slot,
                in_slot1=NONE_ID,
                in_slot2=NONE_ID,
                out_slot=out_slot,
                weight_tid=w_tid,
                bias_tid=b_tid,
                aux_param_tid=NONE_ID,
                scratch_slot=NONE_ID,
                in_c=int(w2d.shape[1]),
                out_c=int(w2d.shape[0]),
                in_c_pad=int(w_dims[1]),
                out_c_pad=int(w_dims[0]),
            )
        )
        return out_slot

    # conv_1: 3 -> 48 folded Conv3XC, linear output (no activation)
    w_conv1, b_conv1 = _span_conv(sd, "conv_1")
    if int(w_conv1.shape[1]) != 3:
        raise ValueError(f"SPAN conv_1 input channels must be 3, got {w_conv1.shape[1]}")
    out_feature = add_conv3x3(slot_feat_in, w_conv1, b_conv1, ACT_NONE)

    cur = out_feature
    out_b1 = NONE_ID
    out_b5_2 = NONE_ID
    out_b6 = NONE_ID

    for blk in blocks:
        x_in = cur
        c1_prefix = f"block_{blk}.c1_r"
        c2_prefix = f"block_{blk}.c2_r"
        c3_prefix = f"block_{blk}.c3_r"
        w_c1, b_c1 = _span_conv(sd, c1_prefix)
        w_c2, b_c2 = _span_conv(sd, c2_prefix)
        w_c3, b_c3 = _span_conv(sd, c3_prefix)

        # spandrel's SPAB uses `nn.SiLU(inplace=True)` on out1; the in-place activation mutates
        # `out1`, so block_6's second return (`out_b5_2`, fed into conv_cat) is the *activated*
        # c1_r output. All blocks therefore fuse ACT_SILU into c1_r.
        out1_act = add_conv3x3(x_in, w_c1, b_c1, ACT_SILU)
        if blk == blocks[-1]:
            out_b5_2 = out1_act

        out2_act = add_conv3x3(out1_act, w_c2, b_c2, ACT_SILU)
        # SPAB symmetric attention: (out3 + x) * (sigmoid(out3) - 0.5)
        out_blk = add_conv3x3(
            out2_act,
            w_c3,
            b_c3,
            ACT_NONE,
            epilogue=EPI_SPAN_SYM_ATTN,
            in_slot1=x_in,
            alpha=-0.5,
        )
        if blk == blocks[0]:
            out_b1 = out_blk
        if blk == blocks[-1]:
            out_b6 = out_blk
        cur = out_blk

    # conv_2: 48 -> 48 folded Conv3XC, linear
    w_conv2, b_conv2 = _span_conv(sd, "conv_2")
    out_b6_c2 = add_conv3x3(out_b6, w_conv2, b_conv2, ACT_NONE)

    # conv_cat: 1x1 conv over concat([out_feature, out_b6_c2, out_b1, out_b5_2]) -> 48.
    # Split into four 48->48 partial 1x1 ops with ACCUM_INTO_DST to avoid materializing
    # the 192-channel concatenated activation buffer.
    cat_w = sd["conv_cat.weight"]  # [nf, taps*nf, 1, 1]
    cat_b = sd["conv_cat.bias"]
    if cat_w.shape[0] != nf or cat_w.shape[2] != 1 or cat_w.shape[3] != 1:
        raise ValueError(f"Unexpected conv_cat shape: {cat_w.shape}")
    if cat_w.shape[1] % nf != 0:
        raise ValueError(f"Unexpected conv_cat input channels: {cat_w.shape}")
    cat_taps = cat_w.shape[1] // nf
    if cat_taps not in (2, 3, 4):
        raise ValueError(f"Unsupported SPAN conv_cat taps: {cat_taps} (expected 2, 3 or 4)")
    cat_inputs = [out_feature, out_b6_c2]
    if cat_taps >= 3:
        cat_inputs.append(out_b1)
    if cat_taps == 4:
        cat_inputs.append(out_b5_2)
    assert cat_w.shape[1] == nf * len(cat_inputs), f"Unexpected conv_cat input channels: {cat_w.shape}"
    out_cat = new_slot(nf)
    for idx, (src_slot, weight_slice, bias_slice, accum) in enumerate(
        zip(
            cat_inputs,
            np.split(cat_w, len(cat_inputs), axis=1),
            [cat_b] + [None] * (len(cat_inputs) - 1),
            [False] + [True] * (len(cat_inputs) - 1),
        )
    ):
        add_conv1x1(
            src_slot,
            weight_slice,
            bias_slice,
            ACT_NONE,
            out_slot=out_cat,
            accum=accum,
            epilogue=0,
        )

    # upsampler.0: Conv3x3(48 -> 12) + PixelShuffle(2x), no nearest-neighbor skip.
    tw_bytes, tb_bytes, tw_dims = pack_tail_pixshuffle2x_rgba(up_w, up_b)
    tw_tid = b.add_tensor(tw_bytes, DTYPE_F16, LAYOUT_TAIL_PIXSHUFFLE2X_RGBA, tw_dims)
    tb_tid = b.add_tensor(tb_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (16, 1, 1, 1), rank=1)
    out_slot = next_slot
    next_slot += 1
    b.slots.append(SlotDesc(out_slot, 4, 2, DTYPE_RGBA8_UNORM, SLOT_IS_OUTPUT))
    b.ops.append(
        OpDesc(
            opcode=OP_CONV3X3_PIXSHUFFLE2X_OUT,
            act_kind=ACT_CLAMP_01,
            epilogue_flags=0,
            in_slot0=out_cat,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=out_slot,
            weight_tid=tw_tid,
            bias_tid=tb_tid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=int(up_w.shape[1]),
            out_c=12,
            in_c_pad=tw_dims[1],
            out_c_pad=16,
        )
    )

    assign_aliases_and_barriers(b.slots, b.ops)
    return b.build()


def main() -> int:
    ap = argparse.ArgumentParser(description="Direct PyTorch .pth -> BloodSR .bsr v1 converter")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--inspect", action="store_true", help="Print checkpoint keys/shapes and exit")
    ap.add_argument("--mode", choices=["direct", "o8", "winograd"], default="direct")
    ap.add_argument("--model-name", default="unknown")
    ap.add_argument("--model-url", default="")
    ap.add_argument("--creator", default="Unknown creator")
    ap.add_argument("--license", default="NOASSERTION")
    args = ap.parse_args()

    sd = load_state_dict(args.input)
    if args.inspect:
        print(f"Checkpoint: {args.input} ({len(sd)} tensors, sha256={sha256_file(args.input)})")
        for k, v in sd.items():
            print(f"  {k:48s} shape={str(tuple(v.shape)):20s} dtype={v.dtype}")
        return 0

    if not args.output:
        ap.error("--output is required unless --inspect is specified")

    arch = detect_arch(sd)
    canary_input = make_driver_canary_input_rgba8()
    try:
        canary_expected = compute_driver_canary_expected(args.input, canary_input)
    except Exception:
        # Synthetic/custom checkpoints have no spandrel architecture: derive the
        # deterministic canary from the built model's reference interpreter instead.
        from bsr_spec import build_driver_canary_metadata as _bcm, parse_and_verify_bsr as _parse
        from reference_runner import run_bsr_fp32 as _ref

        canary_expected = None
    metadata = {
        "model_name": args.model_name,
        "arch": arch,
        "mode": args.mode,
        "license": args.license,
        "creator_attribution": args.creator,
        "source_url": args.model_url,
        "source_pth_sha256": sha256_file(args.input),
        "converter_version": "bsr_v1",
    }
    if canary_expected is not None:
        metadata["driver_canary"] = build_driver_canary_metadata(
            canary_input,
            canary_expected,
            max_mae_lsb=2.0,
            max_abs_lsb=16.0,
        )

    if arch == "compact":
        blob = convert_compact(sd, args.mode, metadata)
    else:
        blob = convert_span(sd, args.mode, metadata)

    if canary_expected is None:
        import numpy as _np
        from bsr_spec import build_driver_canary_metadata as _bcm
        from reference_runner import run_bsr_fp32 as _ref

        arr = _np.frombuffer(canary_input, dtype=_np.uint8).reshape(8, 8, 4)
        out_rgba, _ = _ref(blob, arr[..., :3])
        metadata["driver_canary"] = _bcm(canary_input, out_rgba.tobytes(), 2.0, 16.0)
        blob = convert_compact(sd, args.mode, metadata) if arch == "compact" else convert_span(sd, args.mode, metadata)

    parsed = parse_and_verify_bsr(blob)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)

    print(
        f"Wrote {args.output} ({len(blob) / 1024:.1f} KiB) | "
        f"ops={len(parsed['ops'])}, tensors={len(parsed['tensors'])}, "
        f"phys_act_buffers={parsed['num_phys_buffers']}, "
        f"f16_weights={parsed['f16_weights_size']} B, f32_params={parsed['f32_params_size']} B, "
        f"canary={parsed['metadata']['driver_canary']['expected_rgba8_sha256'][:12]}..."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
