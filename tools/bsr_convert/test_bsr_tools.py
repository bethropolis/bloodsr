"""Self-contained unit tests for bsr_spec, reparam (Conv3XC folding), swizzle, and scheduler."""

from __future__ import annotations

import json
import struct
import unittest
from pathlib import Path
import numpy as np

from bsr_spec import (
    ACT_NONE,
    ACT_PRELU,
    ARCH_COMPACT_V1,
    ARCH_GENERIC_PLAN,
    BsrBuilder,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_RGBA8_UNORM,
    HEADER_FMT,
    HEADER_OFFSETS,
    HEADER_SIZE,
    LAYOUT_CONV3X3_O4_HW_I4_4I4O,
    LAYOUT_DWCONV_PARTIAL_F16,
    LAYOUT_VEC_F16,
    LAYOUT_VEC4_FP32,
    NONE_ID,
    OP_CONV3X3_DIRECT,
    OP_DWCONV_PARTIAL,
    OP_INPUT_PREPROCESS,
    OP_SIMPLE_GATE,
    OpDesc,
    PAGE_ALIGN,
    REQUIRED_FEATURES_V1,
    SLOT_IS_INPUT,
    SLOT_IS_OUTPUT,
    SLOT_DESC_SIZE,
    TENSOR_ALIGN,
    SlotDesc,
    build_driver_canary_metadata,
    crc32c,
    make_driver_canary_input_rgba8,
    parse_and_verify_bsr,
)
from reparam import fold_conv3xc
from scheduler import assign_aliases_and_barriers
from swizzle import (
    pack_conv1x1_o4_i4,
    pack_conv3x3_o4_hw_i4,
    pack_dwconv_partial_f16,
    pack_tail_pixshuffle2x_rgba,
    pack_vec4_fp32,
    pack_vec_f16,
    pack_winograd_f2x2_o4_i4,
)


def _conv2d_valid_interior(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Simple NCHW reference conv (padding=1, stride=1) in FP64 for testing Conv3XC folding."""
    c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    out = np.zeros((c_out, h, w_in), dtype=np.float64)
    for dy in range(kh):
        for dx in range(kw):
            patch = xp[:, dy : dy + h, dx : dx + w_in]  # [C_in, H, W]
            out += np.tensordot(w[:, :, dy, dx], patch, axes=([1], [0]))
    return out + b[:, None, None]


class TestBsrToolchain(unittest.TestCase):
    def test_conv3xc_folding_matches_multibranch_interior(self):
        rng = np.random.default_rng(42)
        c_in, c_mid, c_out = 12, 24, 12

        sk_w = rng.normal(0, 0.2, (c_out, c_in, 1, 1))
        sk_b = rng.normal(0, 0.1, (c_out,))
        c0_w = rng.normal(0, 0.2, (c_mid, c_in, 1, 1))
        c0_b = rng.normal(0, 0.1, (c_mid,))
        c1_w = rng.normal(0, 0.2, (c_mid, c_mid, 3, 3))
        c1_b = rng.normal(0, 0.1, (c_mid,))
        c2_w = rng.normal(0, 0.2, (c_out, c_mid, 1, 1))
        c2_b = rng.normal(0, 0.1, (c_out,))

        w_folded, b_folded = fold_conv3xc(
            sk_w, sk_b, c0_w, c0_b, c1_w, c1_b, c2_w, c2_b, has_residual_identity=True
        )

        x = rng.normal(0, 1.0, (c_in, 10, 10))
        y_sk = _conv2d_valid_interior(x, sk_w, sk_b)
        y_b0 = _conv2d_valid_interior(x, c0_w, c0_b)
        y_b1 = _conv2d_valid_interior(y_b0, c1_w, c1_b)
        y_b2 = _conv2d_valid_interior(y_b1, c2_w, c2_b)
        y_ref = y_sk + y_b2 + x

        y_fold = _conv2d_valid_interior(x, w_folded.astype(np.float64), b_folded.astype(np.float64))

        # Interior pixels (away from 1px zero-pad boundary of conv1) must match to FP32 precision
        max_err = float(np.max(np.abs(y_ref[:, 1:-1, 1:-1] - y_fold[:, 1:-1, 1:-1])))
        self.assertLess(max_err, 1e-5)

    def test_winograd_f2x2_exact_equivalence(self):
        rng = np.random.default_rng(7)
        w = rng.normal(0, 0.25, (8, 8, 3, 3)).astype(np.float32)
        u_bytes, dims = pack_winograd_f2x2_o4_i4(w)
        self.assertEqual(dims, (8, 8, 4, 4))
        u_packed = np.frombuffer(u_bytes, dtype="<f2").reshape(16, 2, 2, 4, 4).astype(np.float64)
        # Reconstruct U[o, i, 4, 4]
        u = np.transpose(u_packed, (1, 4, 2, 3, 0)).reshape(8, 8, 4, 4)

        # Winograd F(2x2, 3x3) data & output transform matrices (exact integers!)
        bt = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.float64)
        at = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=np.float64)

        d = rng.normal(0, 1.0, (8, 4, 4)).astype(np.float64)
        v = np.einsum("ua,iab,vb->iuv", bt, d, bt)
        m = np.einsum("oiuv,iuv->ouv", u, v)
        y_wino = np.einsum("ua,oab,vb->ouv", at, m, at)

        # Direct 2x2 valid conv on 4x4 input
        y_direct = np.zeros((8, 2, 2), dtype=np.float64)
        for oy in range(2):
            for ox in range(2):
                patch = d[:, oy : oy + 3, ox : ox + 3]
                y_direct[:, oy, ox] = np.einsum("oihw,ihw->o", w.astype(np.float64), patch)

        max_err = float(np.max(np.abs(y_wino - y_direct)))
        self.assertLess(max_err, 5e-3)  # FP16 U quantization noise only

    def test_tail_pixshuffle2x_permutation(self):
        # Set each of the 12 filters to a unique constant so we verify exact channel->subpx mapping
        w = np.zeros((12, 4, 3, 3), dtype=np.float32)
        b = np.arange(12, dtype=np.float32)
        for c in range(12):
            w[c, 0, 1, 1] = float(c + 1)

        w_bytes, b_bytes, dims = pack_tail_pixshuffle2x_rgba(w, b)
        self.assertEqual(dims, (16, 4, 3, 3))
        b_out = np.frombuffer(b_bytes, dtype="<f4").reshape(4, 4)
        # subpx 0 -> [R00=0, G00=4, B00=8, A=1]
        np.testing.assert_allclose(b_out[0], [0.0, 4.0, 8.0, 1.0])
        # subpx 3 -> [R11=3, G11=7, B11=11, A=1]
        np.testing.assert_allclose(b_out[3], [3.0, 7.0, 11.0, 1.0])

    def test_bsr_roundtrip_alignment_and_aliasing(self):
        b = BsrBuilder(
            arch_id=ARCH_COMPACT_V1,
            metadata={"license": "CC-BY-4.0", "model_name": "unit-test-compact"},
        )
        # 5 virtual slots in a linear chain -> interval coloring reuses two physical buffers
        b.slots = [
            SlotDesc(0, 4, 1, DTYPE_RGBA8_UNORM, SLOT_IS_INPUT),
            SlotDesc(1, 4, 1, DTYPE_F16, 0),
            SlotDesc(2, 64, 1, DTYPE_F16, 0),
            SlotDesc(3, 64, 1, DTYPE_F16, 0),
            SlotDesc(4, 64, 1, DTYPE_F16, 0),
            SlotDesc(5, 4, 2, DTYPE_RGBA8_UNORM, SLOT_IS_OUTPUT),
        ]
        w_bytes, w_dims = pack_conv3x3_o4_hw_i4(np.ones((64, 64, 3, 3), dtype=np.float32))
        b_bytes, b_pad = pack_vec4_fp32(np.zeros(64, dtype=np.float32))
        wtid = b.add_tensor(w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O4_HW_I4_4I4O, w_dims)
        btid = b.add_tensor(b_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (b_pad, 1, 1, 1), rank=1)

        b.ops = [
            OpDesc(OP_INPUT_PREPROCESS, 0, 0, 0, NONE_ID, NONE_ID, 1, NONE_ID, NONE_ID, NONE_ID, NONE_ID, 3, 3, 4, 4),
            OpDesc(OP_CONV3X3_DIRECT, ACT_PRELU, 0, 1, NONE_ID, NONE_ID, 2, wtid, btid, NONE_ID, NONE_ID, 4, 64, 4, 64),
            OpDesc(OP_CONV3X3_DIRECT, ACT_PRELU, 0, 2, NONE_ID, NONE_ID, 3, wtid, btid, NONE_ID, NONE_ID, 64, 64, 64, 64),
            OpDesc(OP_CONV3X3_DIRECT, ACT_PRELU, 0, 3, NONE_ID, NONE_ID, 4, wtid, btid, NONE_ID, NONE_ID, 64, 64, 64, 64),
            OpDesc(OP_CONV3X3_DIRECT, 0, 0, 4, NONE_ID, NONE_ID, 5, wtid, btid, NONE_ID, NONE_ID, 64, 4, 64, 4),
        ]

        num_phys = assign_aliases_and_barriers(b.slots, b.ops)
        self.assertEqual(num_phys, 2)  # alternating live intervals, no extra pinned slots needed
        blob = b.build()
        parsed = parse_and_verify_bsr(blob)
        self.assertEqual(parsed["num_phys_buffers"], 2)
        self.assertEqual(parsed["metadata"]["license"], "CC-BY-4.0")
        self.assertEqual(len(parsed["ops"]), 5)
        # Op 1 reads slot 1 written by Op 0 -> barrier must wait on slot 1's alias_group
        slot1_bit = 1 << parsed["slots"][1].alias_group
        self.assertTrue((parsed["ops"][1].barrier_wait_mask & slot1_bit) != 0)
        # v1 in-place update: 16 KiB zone alignment, contiguous F16 + F32 sub-slabs.
        self.assertEqual(PAGE_ALIGN, 16384)
        self.assertEqual(parsed["weight_slab_offset"] % PAGE_ALIGN, 0)
        self.assertEqual(parsed["weight_slab_size"] % PAGE_ALIGN, 0)
        self.assertEqual(parsed["metadata_offset"] % PAGE_ALIGN, 0)
        self.assertEqual(parsed["required_features"], REQUIRED_FEATURES_V1)
        self.assertEqual(parsed["f16_weights_size"] % TENSOR_ALIGN, 0)
        f16_tensors = [t for t in parsed["tensors"] if t.dtype == DTYPE_F16]
        f32_tensors = [t for t in parsed["tensors"] if t.dtype == DTYPE_F32]
        self.assertTrue(f16_tensors and f32_tensors)
        for t in f16_tensors:
            self.assertLessEqual(t.offset + t.byte_size, parsed["f16_weights_size"])
        for t in f32_tensors:
            self.assertGreaterEqual(t.offset, parsed["f16_weights_size"])
            self.assertLessEqual(
                t.offset + t.byte_size,
                parsed["f16_weights_size"] + parsed["f32_params_size"],
            )

    def test_shared_schema_roundtrip_fixture(self):
        fixture = Path(__file__).resolve().parent / "fixtures" / "bsr_v1_roundtrip.bsr"
        blob = fixture.read_bytes()
        parsed = parse_and_verify_bsr(blob)
        self.assertEqual(parsed["magic"], b"BSR1")
        self.assertEqual(parsed["version"], 1)
        self.assertEqual(parsed["weight_slab_offset"] % 16384, 0)
        self.assertEqual(parsed["metadata_offset"] % 16384, 0)
        self.assertEqual(parsed["required_features"], REQUIRED_FEATURES_V1)
        # Header format/offset constants round-trip byte-for-byte.
        self.assertEqual(len(blob[:HEADER_SIZE]), 128)
        vals = struct.unpack(HEADER_FMT, blob[:HEADER_SIZE])
        self.assertEqual(struct.pack(HEADER_FMT, *vals), blob[:HEADER_SIZE])
        self.assertEqual(HEADER_OFFSETS["required_features"], 60)
        self.assertEqual(HEADER_OFFSETS["f16_weights_size"], 120)
        self.assertEqual(HEADER_OFFSETS["f32_params_size"], 124)
        # Table descriptor pack/unpack round-trips every record and exercises new OpDesc fields.
        slot_off = parsed["slot_table_offset"]
        for i, s in enumerate(parsed["slots"]):
            raw = blob[slot_off + i * SLOT_DESC_SIZE : slot_off + (i + 1) * SLOT_DESC_SIZE]
            self.assertEqual(s.pack(), raw)
        tensor_off = parsed["tensor_table_offset"]
        for i, t in enumerate(parsed["tensors"]):
            raw = blob[tensor_off + i * 32 : tensor_off + (i + 1) * 32]
            self.assertEqual(t.pack(), raw)
        op_off = parsed["op_table_offset"]
        for i, op in enumerate(parsed["ops"]):
            raw = blob[op_off + i * 64 : op_off + (i + 1) * 64]
            self.assertEqual(op.pack(), raw)
        self.assertEqual(parsed["ops"][0].stride, 1)
        self.assertEqual(parsed["ops"][0].dilation, 1)
        self.assertEqual(parsed["ops"][0].groups, 1)
        self.assertEqual(parsed["ops"][1].pad_mode, 1)
        self.assertAlmostEqual(parsed["ops"][1].residual_scale, 0.5, places=6)
        # Zone 2 embeds a complete 8x8 -> 16x16 canary with matching SHA-256.
        canary = parsed["metadata"]["driver_canary"]
        self.assertEqual(canary["input_width"], 8)
        self.assertEqual(canary["input_height"], 8)
        self.assertEqual(canary["output_width"], 16)
        self.assertEqual(canary["output_height"], 16)
        self.assertEqual(canary["input_rgba8_hex"], make_driver_canary_input_rgba8().hex())
        expected = bytes.fromhex(canary["expected_rgba8_hex"])
        self.assertEqual(len(expected), 1024)
        rebuilt = build_driver_canary_metadata(
            make_driver_canary_input_rgba8(), expected,
            canary["max_mae_lsb"], canary["max_abs_lsb"],
        )
        self.assertEqual(rebuilt["expected_rgba8_sha256"], canary["expected_rgba8_sha256"])
        # Wrong sub-slab split / unknown feature bits are rejected.
        bad = bytearray(blob)
        bad[HEADER_OFFSETS["f16_weights_size"] : HEADER_OFFSETS["f16_weights_size"] + 4] = (1).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            parse_and_verify_bsr(bytes(bad))


    def test_v2_synthetic_roundtrip_all_kernels(self):
        from make_synthetic_v2 import build_synthetic_v2_blob
        from reference_runner import run_bsr_fp32

        for k in (5, 7, 9):
            blob = build_synthetic_v2_blob(k)
            parsed = parse_and_verify_bsr(blob)
            self.assertEqual(parsed["version"], 2)
            self.assertEqual(len(parsed["ops"]), 5)
            op_dw = parsed["ops"][2]
            self.assertEqual(op_dw.opcode, OP_DWCONV_PARTIAL)
            self.assertEqual(op_dw.kernel_size, k)
            self.assertEqual(op_dw.active_c, 16)
            self.assertEqual(op_dw.total_c, 32)
            self.assertEqual(parsed["tensors"][op_dw.weight_tid].layout, LAYOUT_DWCONV_PARTIAL_F16)
            self.assertEqual(parsed["tensors"][op_dw.bias_tid].layout, LAYOUT_VEC_F16)
            op_gate = parsed["ops"][3]
            self.assertEqual(op_gate.opcode, OP_SIMPLE_GATE)
            self.assertEqual(op_gate.in_c_pad, 32)
            self.assertEqual(op_gate.out_c_pad, 16)
            # Reference interpreter canary matches embedded expected output byte-for-byte.
            canary = parsed["metadata"]["driver_canary"]
            rgba = np.frombuffer(bytes.fromhex(canary["input_rgba8_hex"]), dtype=np.uint8).reshape(8, 8, 4)
            out_rgba, pre32 = run_bsr_fp32(blob, rgba[..., :3])
            self.assertEqual(out_rgba.tobytes(), bytes.fromhex(canary["expected_rgba8_hex"]))
            # FP16 storage simulation vs FP32 reference: activation preclamp max_abs_diff < 2e-3.
            _, pre16 = run_bsr_fp32(blob, rgba[..., :3], f16_storage=True)
            self.assertLess(float(np.max(np.abs(pre16 - pre32))), 2e-3)
            # Committed fixture matches the deterministic generator.
            if k == 7:
                fixture = Path(__file__).resolve().parent / "fixtures" / "bsr_v2_synthetic.bsr"
                self.assertEqual(fixture.read_bytes(), blob)

    def test_v2_rejects_invalid_op_fields_and_v1_placement(self):
        from make_synthetic_v2 import build_synthetic_v2_blob

        blob = bytearray(build_synthetic_v2_blob(7))
        parsed = parse_and_verify_bsr(bytes(blob))
        op_off = parsed["op_table_offset"] + 2 * 64

        def reseal():
            ctrl_off = HEADER_OFFSETS["control_crc32c"]
            blob[ctrl_off : ctrl_off + 4] = b"\x00\x00\x00\x00"
            crc = crc32c(bytes(blob[: parsed["weight_slab_offset"]]))
            blob[ctrl_off : ctrl_off + 4] = crc.to_bytes(4, "little")
            return bytes(blob)

        # kernel_size must be 5/7/9.
        bad_k = bytearray(blob)
        bad_k[op_off + 60 : op_off + 62] = (6).to_bytes(2, "little")
        blob[:] = bad_k
        with self.assertRaises(ValueError):
            parse_and_verify_bsr(reseal())

        # v2 opcodes require header version 2.
        bad_v = bytearray(build_synthetic_v2_blob(7))
        bad_v[HEADER_OFFSETS["version"] : HEADER_OFFSETS["version"] + 2] = (1).to_bytes(2, "little")
        blob[:] = bad_v
        with self.assertRaises(ValueError):
            parse_and_verify_bsr(reseal())

    def test_python_converter_ingests_plain_folded_span_32ch_4b_4tap(self):
        from convert_pth_to_bsr import convert_span

        rng = np.random.default_rng(321)
        nf = 32
        sd = {
            "conv_1.weight": (rng.standard_normal((nf, 3, 3, 3)) * 0.05).astype(np.float32),
            "conv_1.bias": (rng.standard_normal(nf) * 0.02).astype(np.float32),
            "conv_2.weight": (rng.standard_normal((nf, nf, 3, 3)) * 0.02).astype(np.float32),
            "conv_2.bias": (rng.standard_normal(nf) * 0.02).astype(np.float32),
            "conv_cat.weight": (rng.standard_normal((nf, nf * 4, 1, 1)) * 0.03).astype(np.float32),
            "conv_cat.bias": (rng.standard_normal(nf) * 0.02).astype(np.float32),
            "upsampler.0.weight": (rng.standard_normal((12, nf, 3, 3)) * 0.04).astype(np.float32),
            "upsampler.0.bias": (rng.standard_normal(12) * 0.02).astype(np.float32),
        }
        for blk in range(1, 5):
            for name in ("c1_r", "c2_r", "c3_r"):
                sd[f"block_{blk}.{name}.weight"] = (
                    rng.standard_normal((nf, nf, 3, 3)) * 0.02
                ).astype(np.float32)
                sd[f"block_{blk}.{name}.bias"] = (rng.standard_normal(nf) * 0.02).astype(np.float32)
        metadata = {
            "arch": "span",
            "converter_version": "bsr_v1",
            "creator_attribution": "BloodSR Lab (synthetic)",
            "license": "MIT",
            "mode": "o8",
            "model_name": "CourSPAN synthetic 32ch 4b 4tap",
            "source_pth_sha256": "00" * 32,
            "source_url": "https://example.invalid/courspan",
        }
        blob = convert_span(sd, "o8", metadata)
        from reference_runner import run_bsr_fp32

        canary_in = np.frombuffer(make_driver_canary_input_rgba8(), dtype=np.uint8).reshape(8, 8, 4)
        out_rgba, _ = run_bsr_fp32(blob, canary_in[..., :3])
        metadata["driver_canary"] = build_driver_canary_metadata(
            canary_in.tobytes(), out_rgba.tobytes(), 2.0, 16.0
        )
        blob = convert_span(sd, "o8", metadata)
        parsed = parse_and_verify_bsr(blob)
        self.assertEqual(parsed["version"], 1)
        self.assertEqual(len(parsed["ops"]), 20)
        self.assertEqual(parsed["num_phys_buffers"], 6)
        self.assertEqual(parsed["f16_weights_size"], 259328)
        self.assertAlmostEqual(len(blob) / 1024.0, 291.2, delta=0.3)


if __name__ == "__main__":
    unittest.main()
