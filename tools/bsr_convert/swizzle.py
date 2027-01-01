"""Pre-swizzled GPU weight packers for .bsr v1 layouts and v2 scalar FP16 tensors."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def pad_channels(arr: np.ndarray, axis: int, multiple: int) -> np.ndarray:
    c = arr.shape[axis]
    rem = c % multiple
    if rem == 0:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (0, multiple - rem)
    return np.pad(arr, pad_w, mode="constant", constant_values=0)


def pack_vec4_fp32(vec: np.ndarray) -> Tuple[bytes, int]:
    """LAYOUT 0: VEC4_FP32 -> [C/4][4] float32."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    v = pad_channels(v, 0, 4)
    return np.ascontiguousarray(v, dtype="<f4").tobytes(), v.shape[0]


def pack_conv3x3_o4_hw_i4(weight_oihw: np.ndarray) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """LAYOUT 1: CONV3X3_O4_HW_I4_4i4o -> [O/4][3][3][I/4][4_in][4_out] FP16."""
    w = np.asarray(weight_oihw, dtype=np.float32)
    assert w.ndim == 4 and w.shape[2] == 3 and w.shape[3] == 3
    w = pad_channels(pad_channels(w, 0, 4), 1, 4)
    o_pad, i_pad, kh, kw = w.shape
    w = w.reshape(o_pad // 4, 4, i_pad // 4, 4, kh, kw)
    # Transpose to [O/4, KH, KW, I/4, 4_in, 4_out]
    w_swiz = np.transpose(w, (0, 4, 5, 2, 3, 1))
    return np.ascontiguousarray(w_swiz, dtype="<f2").tobytes(), (o_pad, i_pad, kh, kw)


def pack_conv3x3_o8_hw_i4(weight_oihw: np.ndarray) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """LAYOUT 2: CONV3X3_O8_HW_I4_4i8o -> [O/8][3][3][I/4][4_in][8_out] FP16."""
    w = np.asarray(weight_oihw, dtype=np.float32)
    assert w.ndim == 4 and w.shape[2] == 3 and w.shape[3] == 3
    w = pad_channels(pad_channels(w, 0, 8), 1, 4)
    o_pad, i_pad, kh, kw = w.shape
    w = w.reshape(o_pad // 8, 8, i_pad // 4, 4, kh, kw)
    w_swiz = np.transpose(w, (0, 4, 5, 2, 3, 1))
    return np.ascontiguousarray(w_swiz, dtype="<f2").tobytes(), (o_pad, i_pad, kh, kw)


def pack_conv1x1_o4_i4(weight_oi: np.ndarray) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """LAYOUT 3: CONV1X1_O4_I4_4i4o -> [O/4][I/4][4_in][4_out] FP16."""
    w = np.asarray(weight_oi, dtype=np.float32)
    if w.ndim == 4:
        assert w.shape[2] == 1 and w.shape[3] == 1
        w = w[:, :, 0, 0]
    w = pad_channels(pad_channels(w, 0, 4), 1, 4)
    o_pad, i_pad = w.shape
    w = w.reshape(o_pad // 4, 4, i_pad // 4, 4)
    w_swiz = np.transpose(w, (0, 2, 3, 1))
    return np.ascontiguousarray(w_swiz, dtype="<f2").tobytes(), (o_pad, i_pad, 1, 1)


# Exact power-of-2 Winograd F(2x2, 3x3) filter transform matrix G (4x3)
_WINOGRAD_G = np.array(
    [
        [1.0,  0.0,  0.0],
        [0.5,  0.5,  0.5],
        [0.5, -0.5,  0.5],
        [0.0,  0.0,  1.0],
    ],
    dtype=np.float64,
)


def pack_winograd_f2x2_o4_i4(weight_oihw: np.ndarray) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """LAYOUT 4: WINOGRAD_F2X2_16_O4_I4_4i4o -> [16_uv][O/4][I/4][4_in][4_out] FP16.

    Pre-transforms each 3x3 filter g into U = G g G^T (4x4 = 16 spatial frequency bins).
    """
    w = np.asarray(weight_oihw, dtype=np.float64)
    assert w.ndim == 4 and w.shape[2] == 3 and w.shape[3] == 3
    w = pad_channels(pad_channels(w, 0, 4), 1, 4)
    o_pad, i_pad, _, _ = w.shape
    # U[o, i, u, v] = sum_{a,b} G[u, a] * w[o, i, a, b] * G[v, b]
    u = np.einsum("ua,oiab,vb->oiuv", _WINOGRAD_G, w, _WINOGRAD_G)
    u = u.reshape(o_pad // 4, 4, i_pad // 4, 4, 16)
    # Transpose to [16_uv, O/4, I/4, 4_in, 4_out]
    u_swiz = np.transpose(u, (4, 0, 2, 3, 1))
    return np.ascontiguousarray(u_swiz, dtype="<f2").tobytes(), (o_pad, i_pad, 4, 4)


def pack_tail_pixshuffle2x_rgba(
    weight_12_i_3_3: np.ndarray,
    bias_12: np.ndarray,
) -> Tuple[bytes, bytes, Tuple[int, int, int, int]]:
    """LAYOUT 5: TAIL_PIXSHUFFLE2X_RGBA -> [4_subpx][3][3][I/4][4_in][4_rgba] FP16 + [4_subpx][4_rgba] FP32 bias.

    PyTorch PixelShuffle(2) expects 12 planar channels:
      [R00, R01, R10, R11, G00, G01, G10, G11, B00, B01, B10, B11]
    We permute into 4 RGBA sub-pixels:
      subpx 0 (0,0): [R00, G00, B00, 0] (alpha bias = 1.0)
      subpx 1 (0,1): [R01, G01, B01, 0]
      subpx 2 (1,0): [R10, G10, B10, 0]
      subpx 3 (1,1): [R11, G11, B11, 0]
    """
    w = np.asarray(weight_12_i_3_3, dtype=np.float32)
    b = np.asarray(bias_12, dtype=np.float32).reshape(12)
    assert w.shape[0] == 12 and w.shape[2] == 3 and w.shape[3] == 3

    w = pad_channels(w, 1, 4)
    i_pad = w.shape[1]

    w_perm = np.zeros((4, 4, i_pad, 3, 3), dtype=np.float32)
    b_perm = np.zeros((4, 4), dtype=np.float32)
    for subpx in range(4):
        for rgb in range(3):
            src_c = rgb * 4 + subpx
            w_perm[subpx, rgb] = w[src_c]
            b_perm[subpx, rgb] = b[src_c]
        b_perm[subpx, 3] = 1.0  # opaque alpha

    # Reshape to [4_subpx, 4_rgba, I/4, 4_in, 3, 3] -> transpose to [4_subpx, 3, 3, I/4, 4_in, 4_rgba]
    w_perm = w_perm.reshape(4, 4, i_pad // 4, 4, 3, 3)
    w_swiz = np.transpose(w_perm, (0, 4, 5, 2, 3, 1))
    return (
        np.ascontiguousarray(w_swiz, dtype="<f2").tobytes(),
        np.ascontiguousarray(b_perm.reshape(-1), dtype="<f4").tobytes(),
        (16, i_pad, 3, 3),
    )


def pack_dwconv_partial_f16(weight_active_k_k: np.ndarray) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """LAYOUT 6: DWCONV_PARTIAL_F16 -> contiguous [active_c][k][k] FP16."""
    w = np.asarray(weight_active_k_k, dtype=np.float32)
    assert w.ndim == 3 and w.shape[1] == w.shape[2] and w.shape[1] in (5, 7, 9)
    active, k, _ = w.shape
    return np.ascontiguousarray(w, dtype="<f2").tobytes(), (active, k, k, 1)


def pack_vec_f16(vec: np.ndarray) -> Tuple[bytes, int]:
    """LAYOUT 7: VEC_F16 -> contiguous [C] FP16 (bias for DWCONV_PARTIAL)."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(v, dtype="<f2").tobytes(), v.shape[0]
