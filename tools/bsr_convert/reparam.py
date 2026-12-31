"""Exact offline Conv3XC reparameterization for SPAN.

Folds SPAN's multi-branch training-time Conv3XC block:
    Branch A: eval_conv / sk (1x1 conv: C_in -> C_out)
    Branch B: conv0 (1x1: C_in -> C_mid) -> conv1 (3x3: C_mid -> C_mid) -> conv2 (1x1: C_mid -> C_out)
    Branch C (optional): residual identity (when C_in == C_out and has_skip)
into a SINGLE mathematically equivalent 3x3 convolution (weight [C_out, C_in, 3, 3], bias [C_out]).

This reduces SPAN's checkpoint size by ~8x-10x and eliminates all runtime branch traffic.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


def fold_conv3xc(
    sk_w: np.ndarray,
    sk_b: Optional[np.ndarray],
    conv0_w: np.ndarray,
    conv0_b: Optional[np.ndarray],
    conv1_w: np.ndarray,
    conv1_b: Optional[np.ndarray],
    conv2_w: np.ndarray,
    conv2_b: Optional[np.ndarray],
    has_residual_identity: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold a SPAN Conv3XC block into a single (W_3x3, b) pair in FP64 -> FP32.

    Shapes:
      sk_w:    [C_out, C_in, 1, 1]
      conv0_w: [C_mid, C_in, 1, 1]
      conv1_w: [C_mid, C_mid, 3, 3]
      conv2_w: [C_out, C_mid, 1, 1]
    """
    sk_w = np.asarray(sk_w, dtype=np.float64)
    c0_w = np.asarray(conv0_w, dtype=np.float64)
    c1_w = np.asarray(conv1_w, dtype=np.float64)
    c2_w = np.asarray(conv2_w, dtype=np.float64)

    c_out, c_in = sk_w.shape[0], sk_w.shape[1]
    c_mid = c0_w.shape[0]

    sk_b_v = np.zeros(c_out, dtype=np.float64) if sk_b is None else np.asarray(sk_b, dtype=np.float64)
    c0_b_v = np.zeros(c_mid, dtype=np.float64) if conv0_b is None else np.asarray(conv0_b, dtype=np.float64)
    c1_b_v = np.zeros(c_mid, dtype=np.float64) if conv1_b is None else np.asarray(conv1_b, dtype=np.float64)
    c2_b_v = np.zeros(c_out, dtype=np.float64) if conv2_b is None else np.asarray(conv2_b, dtype=np.float64)

    # Step 1: Fold conv0 (1x1) into conv1 (3x3):
    #   W01[m_out, i, kh, kw] = sum_m c1_w[m_out, m, kh, kw] * c0_w[m, i, 0, 0]
    # Note: zero-padding on conv1 means c0_b is constant across valid interior pixels,
    # while on exact border pixels PyTorch's Conv3XC in spandrel/SPAN folds c0_b via
    # sum_{kh, kw} c1_w[m_out, m, kh, kw] * c0_b[m] (matching official SPAN's `eval_conv`!).
    # Verify in Spike 0 whether official SPAN uses padding=1 on conv1 before conv2.
    w01 = np.einsum("omhw,mi->oihw", c1_w, c0_w[:, :, 0, 0])
    b01 = np.einsum("omhw,m->o", c1_w, c0_b_v) + c1_b_v

    # Step 2: Fold conv2 (1x1) on top of (w01, b01):
    #   W_branchB[o, i, kh, kw] = sum_m c2_w[o, m, 0, 0] * w01[m, i, kh, kw]
    w_branch_b = np.einsum("om,mihw->oihw", c2_w[:, :, 0, 0], w01)
    b_branch_b = np.einsum("om,m->o", c2_w[:, :, 0, 0], b01) + c2_b_v

    # Step 3: Add 1x1 skip branch (sk) at center tap (1, 1)
    w_fused = w_branch_b.copy()
    w_fused[:, :, 1, 1] += sk_w[:, :, 0, 0]
    b_fused = b_branch_b + sk_b_v

    # Step 4: Optional parameter-free identity skip
    if has_residual_identity:
        if c_out != c_in:
            raise ValueError("Residual identity requires C_out == C_in")
        idx = np.arange(c_out)
        w_fused[idx, idx, 1, 1] += 1.0

    return w_fused.astype(np.float32), b_fused.astype(np.float32)
