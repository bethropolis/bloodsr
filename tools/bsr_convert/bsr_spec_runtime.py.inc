
# ---------------------------------------------------------------------------
# Runtime codec helpers (appended to the generated bsr_spec.py)
# ---------------------------------------------------------------------------


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _make_crc32c_table() -> List[int]:
    poly = 0x82F63B78  # Castagnoli reversed
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        table.append(crc)
    return table


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _u16(blob: bytes, off: int) -> int:
    return int.from_bytes(blob[off : off + 2], "little")


def _u32(blob: bytes, off: int) -> int:
    return int.from_bytes(blob[off : off + 4], "little")


def _u64(blob: bytes, off: int) -> int:
    return int.from_bytes(blob[off : off + 8], "little")


def _f32(blob: bytes, off: int) -> float:
    return struct.unpack_from("<f", blob, off)[0]


def _f32_array(blob: bytes, off: int, count: int) -> Tuple[float, ...]:
    return struct.unpack_from(f"<{count}f", blob, off)


@dataclass
class BsrBuilder:
    arch_id: int
    scale: int = 2
    in_channels: int = 3
    out_channels: int = 3
    recommended_halo_px: int = 20
    tile_align_px: int = 4
    flags: int = 0
    format_version: int = 1
    required_features: int = REQUIRED_FEATURES_V1
    in_mean: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    in_scale: float = 1.0
    out_mean: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    out_scale: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    slots: List[SlotDesc] = field(default_factory=list)
    tensors: List[TensorDesc] = field(default_factory=list)
    ops: List[OpDesc] = field(default_factory=list)
    _tensor_raw: List[bytes] = field(default_factory=list)

    def add_tensor(
        self,
        raw_bytes: bytes,
        dtype: int,
        layout: int,
        dims: Tuple[int, int, int, int],
        rank: int = 4,
        aux_scale: float = 1.0,
    ) -> int:
        tid = len(self.tensors)
        self.tensors.append(
            TensorDesc(
                offset=0,
                byte_size=len(raw_bytes),
                dtype=dtype,
                layout=layout,
                rank=rank,
                dims=dims,
                aux_scale=aux_scale,
            )
        )
        self._tensor_raw.append(bytes(raw_bytes))
        return tid

    def build(self) -> bytes:
        num_phys = max((s.alias_group for s in self.slots), default=-1) + 1
        if len(self._tensor_raw) != len(self.tensors):
            raise ValueError("tensor payload table out of sync")

        # Zone 1 is two contiguous sub-slabs: F16_WEIGHTS first, then F32_PARAMS.
        f16_order = [i for i, t in enumerate(self.tensors) if t.dtype == DTYPE_F16]
        f32_order = [i for i, t in enumerate(self.tensors) if t.dtype == DTYPE_F32]
        if len(f16_order) + len(f32_order) != len(self.tensors):
            raise ValueError("tensors must be DTYPE_F16 weights or DTYPE_F32 params")

        chunks: List[bytes] = []
        cursor = 0
        if f16_order:
            for i in f16_order:
                t = self.tensors[i]
                raw = self._tensor_raw[i]
                aligned = align_up(cursor, TENSOR_ALIGN)
                if aligned > cursor:
                    chunks.append(b"\x00" * (aligned - cursor))
                t.offset = aligned
                cursor = aligned + len(raw)
                chunks.append(raw)
            f16_weights_size = align_up(cursor, TENSOR_ALIGN)
            if f16_weights_size > cursor:
                chunks.append(b"\x00" * (f16_weights_size - cursor))
                cursor = f16_weights_size
        else:
            f16_weights_size = 0

        f32_start = f16_weights_size
        for i in f32_order:
            t = self.tensors[i]
            raw = self._tensor_raw[i]
            aligned = align_up(cursor, TENSOR_ALIGN)
            if aligned > cursor:
                chunks.append(b"\x00" * (aligned - cursor))
            t.offset = aligned
            cursor = aligned + len(raw)
            chunks.append(raw)
        f32_params_size = cursor - f32_start
        if f16_weights_size > 0xFFFFFFFF or f32_params_size > 0xFFFFFFFF:
            raise ValueError("Zone 1 sub-slab size exceeds u32 header field")

        weight_raw = b"".join(chunks)
        slot_bytes = b"".join(s.pack() for s in self.slots)
        tensor_bytes = b"".join(t.pack() for t in self.tensors)
        op_bytes = b"".join(o.pack() for o in self.ops)

        slot_off = HEADER_SIZE
        tensor_off = slot_off + len(slot_bytes)
        op_off = tensor_off + len(tensor_bytes)
        zone0_raw_len = op_off + len(op_bytes)
        weight_slab_off = align_up(zone0_raw_len, PAGE_ALIGN)
        zone0_pad = b"\x00" * (weight_slab_off - zone0_raw_len)

        weight_slab_size = align_up(max(len(weight_raw), 1), PAGE_ALIGN)
        weight_slab = weight_raw + b"\x00" * (weight_slab_size - len(weight_raw))
        if len(weight_slab) % PAGE_ALIGN != 0:
            raise ValueError("Zone 1 size alignment failed")
        weight_crc = crc32c(weight_slab)

        meta_bytes = json.dumps(self.metadata, indent=2, sort_keys=True).encode("utf-8")
        if len(meta_bytes) > MAX_METADATA_BYTES:
            raise ValueError("Zone 2 metadata exceeds MAX_METADATA_BYTES")
        meta_off = weight_slab_off + weight_slab_size
        meta_crc = crc32c(meta_bytes)

        if self.format_version not in (BSR_VERSION, BSR_VERSION_2):
            raise ValueError(f"Unsupported format_version: {self.format_version}")

        def pack_header(ctrl_crc: int) -> bytes:
            return struct.pack(
                HEADER_FMT,
                BSR_MAGIC,
                self.format_version,
                self.flags,
                self.arch_id,
                self.scale,
                self.in_channels,
                self.out_channels,
                self.recommended_halo_px,
                self.tile_align_px,
                0,
                len(self.slots),
                len(self.tensors),
                len(self.ops),
                num_phys,
                slot_off,
                tensor_off,
                op_off,
                ctrl_crc,
                weight_slab_off,
                weight_slab_size,
                weight_crc,
                self.required_features,
                meta_off,
                len(meta_bytes),
                meta_crc,
                *self.in_mean,
                self.in_scale,
                *self.out_mean,
                self.out_scale,
                f16_weights_size,
                f32_params_size,
            )

        zone0_zero_crc = pack_header(0) + slot_bytes + tensor_bytes + op_bytes + zone0_pad
        ctrl_crc = crc32c(zone0_zero_crc)
        zone0 = pack_header(ctrl_crc) + slot_bytes + tensor_bytes + op_bytes + zone0_pad

        if len(zone0) != weight_slab_off:
            raise ValueError("Zone 0 size mismatch")
        if weight_slab_off % PAGE_ALIGN != 0 or weight_slab_size % PAGE_ALIGN != 0:
            raise ValueError("Zone alignment violation")
        if meta_off % PAGE_ALIGN != 0:
            raise ValueError("Zone 2 alignment violation")

        return zone0 + weight_slab + meta_bytes


def parse_and_verify_bsr(blob: bytes) -> Dict[str, Any]:
    """Parses a `.bsr` v1 binary blob and validates alignment and CRC32C checksums."""
    if len(blob) < HEADER_SIZE:
        raise ValueError("File smaller than 128-byte BsrHeader")

    magic = blob[HEADER_OFFSETS["magic"] : HEADER_OFFSETS["magic"] + 4]
    version = _u16(blob, HEADER_OFFSETS["version"])
    if magic != BSR_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != BSR_VERSION and version != BSR_VERSION_2:
        raise ValueError(f"Unsupported version: {version}")

    num_slots = _u16(blob, HEADER_OFFSETS["num_slots"])
    num_tensors = _u16(blob, HEADER_OFFSETS["num_tensors"])
    num_ops = _u16(blob, HEADER_OFFSETS["num_ops"])
    num_phys = _u16(blob, HEADER_OFFSETS["num_phys_buffers"])
    slot_off = _u32(blob, HEADER_OFFSETS["slot_table_offset"])
    tensor_off = _u32(blob, HEADER_OFFSETS["tensor_table_offset"])
    op_off = _u32(blob, HEADER_OFFSETS["op_table_offset"])
    ctrl_crc = _u32(blob, HEADER_OFFSETS["control_crc32c"])
    weight_off = _u64(blob, HEADER_OFFSETS["weight_slab_offset"])
    weight_size = _u64(blob, HEADER_OFFSETS["weight_slab_size"])
    weight_crc = _u32(blob, HEADER_OFFSETS["weight_crc32c"])
    required_features = _u32(blob, HEADER_OFFSETS["required_features"])
    meta_off = _u64(blob, HEADER_OFFSETS["metadata_offset"])
    meta_size = _u32(blob, HEADER_OFFSETS["metadata_size"])
    meta_crc = _u32(blob, HEADER_OFFSETS["metadata_crc32c"])
    in_mean = _f32_array(blob, HEADER_OFFSETS["in_mean"], 4)
    in_scale = _f32(blob, HEADER_OFFSETS["in_scale"])
    out_mean = _f32_array(blob, HEADER_OFFSETS["out_mean"], 4)
    out_scale = _f32(blob, HEADER_OFFSETS["out_scale"])
    f16_weights_size = _u32(blob, HEADER_OFFSETS["f16_weights_size"])
    f32_params_size = _u32(blob, HEADER_OFFSETS["f32_params_size"])

    if num_phys > MAX_PHYS_BUFFERS:
        raise ValueError("Too many physical buffers")
    if (required_features & ~FEATURE_ALL) != 0:
        raise ValueError("Unknown required_features bits")

    slots_end = slot_off + num_slots * SLOT_DESC_SIZE
    tensors_end = tensor_off + num_tensors * TENSOR_DESC_SIZE
    ops_end = op_off + num_ops * OP_DESC_SIZE
    if not (
        slot_off >= HEADER_SIZE
        and tensor_off >= slots_end
        and op_off >= tensors_end
        and ops_end <= weight_off
        and weight_off <= len(blob)
    ):
        raise ValueError("Zone 0 table layout violation")

    if (
        weight_off % PAGE_ALIGN != 0
        or weight_size % PAGE_ALIGN != 0
        or meta_off % PAGE_ALIGN != 0
        or weight_size == 0
    ):
        raise ValueError(f"Zone alignment violation (must be {PAGE_ALIGN}-byte aligned)")
    if weight_off > len(blob) or weight_size > len(blob) - weight_off:
        raise ValueError("Zone 1 exceeds file bounds")
    weight_end = weight_off + weight_size
    if meta_off < weight_end or meta_off > len(blob):
        raise ValueError("Zone 2 overlaps or precedes Zone 1")
    if meta_size > len(blob) - meta_off:
        raise ValueError("Zone 2 metadata exceeds file bounds")
    if meta_size > MAX_METADATA_BYTES:
        raise ValueError("Zone 2 metadata exceeds size cap")

    if f16_weights_size % TENSOR_ALIGN != 0:
        raise ValueError("f16_weights_size must be 256-byte aligned")
    if f16_weights_size > weight_size or f32_params_size > weight_size - f16_weights_size:
        raise ValueError("Zone 1 sub-slabs exceed weight slab")

    # Verify Zone 0 CRC (with control_crc32c field zeroed)
    zone0_copy = bytearray(blob[:weight_off])
    c = HEADER_OFFSETS["control_crc32c"]
    zone0_copy[c : c + 4] = b"\x00\x00\x00\x00"
    if crc32c(bytes(zone0_copy)) != ctrl_crc:
        raise ValueError("Zone 0 control CRC32C mismatch")

    weight_slab = blob[weight_off : weight_off + weight_size]
    if crc32c(weight_slab) != weight_crc:
        raise ValueError("Zone 1 weight slab CRC32C mismatch")

    meta_raw = blob[meta_off : meta_off + meta_size]
    if crc32c(meta_raw) != meta_crc:
        raise ValueError("Zone 2 metadata CRC32C mismatch")

    slots = [
        SlotDesc.unpack(blob[slot_off + i * SLOT_DESC_SIZE : slot_off + (i + 1) * SLOT_DESC_SIZE])
        for i in range(num_slots)
    ]
    tensors = [
        TensorDesc.unpack(
            blob[tensor_off + i * TENSOR_DESC_SIZE : tensor_off + (i + 1) * TENSOR_DESC_SIZE]
        )
        for i in range(num_tensors)
    ]
    ops = [
        OpDesc.unpack(blob[op_off + i * OP_DESC_SIZE : op_off + (i + 1) * OP_DESC_SIZE])
        for i in range(num_ops)
    ]

    for i, s in enumerate(slots):
        if s.slot_id != i:
            raise ValueError("Slot IDs must be sequential")
        if s.dtype > DTYPE_RGBA8_UNORM or s.scale_num == 0 or s.scale_num > 2:
            raise ValueError("Invalid slot dtype/scale")
        if s.channels_padded == 0 or s.channels_padded % 4 != 0:
            raise ValueError("Invalid slot channel count")
        if s.dtype == DTYPE_RGBA8_UNORM and s.channels_padded != 4:
            raise ValueError("RGBA8 slot must have 4 channels")
        if (s.flags & 0xF0) != 0:
            raise ValueError("Unknown slot flags")
        if s.spatial_mult not in (0, 1, 4):
            raise ValueError("Invalid slot spatial_mult")
        if s.alias_group >= num_phys:
            raise ValueError("Slot alias_group out of range")

    for t in tensors:
        if t.offset % TENSOR_ALIGN != 0:
            raise ValueError(f"Tensor offset {t.offset} is not 256-byte aligned")
        if t.offset > weight_size or t.byte_size > weight_size - t.offset:
            raise ValueError("Tensor exceeds weight slab bounds")
        if t.layout > LAYOUT_VEC_F16:
            raise ValueError("Unknown tensor layout")
        if t.dtype == DTYPE_F16:
            if t.offset + t.byte_size > f16_weights_size:
                raise ValueError("F16 tensor escapes F16_WEIGHTS sub-slab")
        elif t.dtype == DTYPE_F32:
            if t.offset < f16_weights_size or t.offset + t.byte_size > f16_weights_size + f32_params_size:
                raise ValueError("F32 tensor escapes F32_PARAMS sub-slab")
        else:
            raise ValueError("Invalid tensor dtype")

    for op in ops:
        is_v2_op = op.opcode == OP_DWCONV_PARTIAL or op.opcode == OP_SIMPLE_GATE
        if is_v2_op:
            if version != BSR_VERSION_2:
                raise ValueError("v2 opcode in v1 model")
        elif op.opcode < OP_CONV3X3_DIRECT or op.opcode > OP_INPUT_PREPROCESS:
            raise ValueError("Invalid opcode")
        if op.act_kind > ACT_CLAMP_01:
            raise ValueError("Invalid activation")
        if op.epilogue_flags > (EPI_ADD_SRC1 | EPI_ACCUM_INTO_DST | EPI_SPAN_SYM_ATTN | EPI_ADD_NEAREST2X_INPUT):
            raise ValueError("Invalid epilogue flags")
        if op.in_c_pad % 4 != 0 or op.out_c_pad % 4 != 0 or op.out_c_pad == 0:
            raise ValueError("Invalid channel padding")
        if op.opcode == OP_DWCONV_PARTIAL:
            if op.kernel_size not in (5, 7, 9):
                raise ValueError("Invalid DWCONV_PARTIAL kernel_size")
            if op.active_c == 0 or op.active_c % 8 != 0 or op.total_c == 0 or op.total_c % 8 != 0 or op.active_c > op.total_c:
                raise ValueError("Invalid DWCONV_PARTIAL channel split")
            if op.in_c_pad != op.total_c or op.out_c_pad != op.total_c:
                raise ValueError("DWCONV_PARTIAL total_c must match padded channels")
            if op.weight_tid == NONE_ID or op.bias_tid == NONE_ID:
                raise ValueError("DWCONV_PARTIAL missing weight/bias")
            wt = tensors[op.weight_tid]
            bt = tensors[op.bias_tid]
            if (wt.dtype != DTYPE_F16 or wt.layout != LAYOUT_DWCONV_PARTIAL_F16
                    or wt.byte_size < op.active_c * op.kernel_size * op.kernel_size * 2):
                raise ValueError("DWCONV_PARTIAL invalid weight tensor")
            if (bt.dtype != DTYPE_F16 or bt.layout != LAYOUT_VEC_F16
                    or bt.byte_size < op.active_c * 2):
                raise ValueError("DWCONV_PARTIAL invalid bias tensor")
            if not math.isfinite(op.alpha) or op.alpha < 0.0:
                raise ValueError("DWCONV_PARTIAL clamp_max must be finite and non-negative")
            if op.act_kind != ACT_NONE or op.epilogue_flags != 0:
                raise ValueError("DWCONV_PARTIAL requires no activation/epilogue")
        elif op.opcode == OP_SIMPLE_GATE:
            if op.in_c_pad % 16 != 0 or op.out_c_pad != op.in_c_pad // 2:
                raise ValueError("Invalid SIMPLE_GATE channel split")
            if op.total_c != 0 and op.total_c != op.in_c_pad:
                raise ValueError("SIMPLE_GATE total_c mismatch")
            if op.weight_tid != NONE_ID or op.bias_tid != NONE_ID or op.act_kind != ACT_NONE or op.epilogue_flags != 0:
                raise ValueError("SIMPLE_GATE requires no weights/activation/epilogue")
        if op.in_slot0 >= num_slots or op.out_slot >= num_slots:
            raise ValueError("Op slot out of range")
        for sid in (op.in_slot1, op.in_slot2, op.scratch_slot):
            if sid != NONE_ID and sid >= num_slots:
                raise ValueError("Op optional slot out of range")
        for tid in (op.weight_tid, op.bias_tid, op.aux_param_tid):
            if tid != NONE_ID and tid >= num_tensors:
                raise ValueError("Op tensor id out of range")
        if op.pad_mode > PAD_MODE_REPLICATE:
            raise ValueError("Invalid pad_mode")
        if op.stride == 0 or op.dilation == 0 or op.groups == 0:
            raise ValueError("stride/dilation/groups must be non-zero")
        if op.input_fmt > INPUT_FMT_RGBA8_UNORM:
            raise ValueError("Invalid input_fmt")
        if not math.isfinite(op.residual_scale):
            raise ValueError("residual_scale must be finite")

    header = {
        "magic": magic,
        "version": version,
        "flags": _u16(blob, HEADER_OFFSETS["flags"]),
        "arch_id": _u16(blob, HEADER_OFFSETS["arch_id"]),
        "scale": blob[HEADER_OFFSETS["scale"]],
        "in_channels": blob[HEADER_OFFSETS["in_channels"]],
        "out_channels": blob[HEADER_OFFSETS["out_channels"]],
        "recommended_halo_px": blob[HEADER_OFFSETS["recommended_halo_px"]],
        "tile_align_px": blob[HEADER_OFFSETS["tile_align_px"]],
        "num_slots": num_slots,
        "num_tensors": num_tensors,
        "num_ops": num_ops,
        "num_phys_buffers": num_phys,
        "slot_table_offset": slot_off,
        "tensor_table_offset": tensor_off,
        "op_table_offset": op_off,
        "control_crc32c": ctrl_crc,
        "weight_slab_offset": weight_off,
        "weight_slab_size": weight_size,
        "weight_crc32c": weight_crc,
        "required_features": required_features,
        "metadata_offset": meta_off,
        "metadata_size": meta_size,
        "metadata_crc32c": meta_crc,
        "in_mean": (in_mean[0], in_mean[1], in_mean[2], 0.0),
        "in_scale": in_scale,
        "out_mean": (out_mean[0], out_mean[1], out_mean[2], 0.0),
        "out_scale": out_scale,
        "f16_weights_size": f16_weights_size,
        "f32_params_size": f32_params_size,
    }
    return {
        **header,
        "slots": slots,
        "tensors": tensors,
        "ops": ops,
        "weight_slab": weight_slab,
        "metadata": json.loads(meta_raw.decode("utf-8")),
    }


# ---------------------------------------------------------------------------
# Zone 2 driver canary helpers (shared by converter + fixture builder)
# ---------------------------------------------------------------------------


def make_driver_canary_input_rgba8() -> bytes:
    """Deterministic 8x8 RGBA8 canary pattern (documented in BSR_FORMAT_SPEC.md)."""
    out = bytearray(CANARY_WIDTH * CANARY_HEIGHT * 4)
    i = 0
    for y in range(CANARY_HEIGHT):
        for x in range(CANARY_WIDTH):
            out[i + 0] = (x * 37 + y * 53 + 11) & 0xFF
            out[i + 1] = (x * 17 + y * 29 + 97) & 0xFF
            out[i + 2] = (x * 61 + y * 7 + 173) & 0xFF
            out[i + 3] = 255
            i += 4
    return bytes(out)


def build_driver_canary_metadata(
    input_rgba8: bytes,
    expected_rgba8: bytes,
    max_mae_lsb: float = 2.0,
    max_abs_lsb: float = 16.0,
) -> Dict[str, Any]:
    if len(input_rgba8) != CANARY_INPUT_BYTES:
        raise ValueError("canary input must be 8x8 RGBA8 (256 bytes)")
    if len(expected_rgba8) != CANARY_OUTPUT_BYTES:
        raise ValueError("canary expected output must be 16x16 RGBA8 (1024 bytes)")
    return {
        "version": CANARY_VERSION,
        "input_width": CANARY_WIDTH,
        "input_height": CANARY_HEIGHT,
        "input_rgba8_hex": input_rgba8.hex(),
        "output_width": CANARY_OUTPUT_WIDTH,
        "output_height": CANARY_OUTPUT_HEIGHT,
        "expected_rgba8_hex": expected_rgba8.hex(),
        "expected_rgba8_sha256": hashlib.sha256(expected_rgba8).hexdigest(),
        "max_mae_lsb": float(max_mae_lsb),
        "max_abs_lsb": float(max_abs_lsb),
    }


def build_schema_roundtrip_fixture() -> bytes:
    """Canonical minimal `.bsr` blob used by Python/Blood/C/TS schema tests."""
    canary_in = make_driver_canary_input_rgba8()
    # Deterministic synthetic expected output for the schema fixture (not a model).
    expected = bytearray(CANARY_OUTPUT_BYTES)
    for y in range(CANARY_OUTPUT_HEIGHT):
        for x in range(CANARY_OUTPUT_WIDTH):
            di = (y * CANARY_OUTPUT_WIDTH + x) * 4
            expected[di + 0] = (x * 9 + y * 5) & 0xFF
            expected[di + 1] = (x * 7 + y * 11) & 0xFF
            expected[di + 2] = (x * 3 + y * 13) & 0xFF
            expected[di + 3] = 255
    metadata = {
        "arch": "schema-fixture",
        "converter_version": "bsr_v1_schema",
        "creator_attribution": "schema-roundtrip",
        "license": "CC-BY-4.0",
        "mode": "direct",
        "model_name": "BsrSchemaRoundtrip",
        "source_pth_sha256": "0" * 64,
        "source_url": "https://example.invalid/bsr-schema-roundtrip",
        "driver_canary": build_driver_canary_metadata(canary_in, bytes(expected)),
    }
    b = BsrBuilder(
        arch_id=ARCH_COMPACT_V1,
        scale=2,
        recommended_halo_px=12,
        tile_align_px=4,
        flags=FLAG_IN_NORM | FLAG_OUT_NORM | FLAG_HAS_WINOGRAD | FLAG_SPAN_REPARAM,
        metadata=metadata,
    )
    b.slots = [
        SlotDesc(0, 4, 1, DTYPE_RGBA8_UNORM, SLOT_IS_INPUT | SLOT_RAW_INPUT_RGBA8,
                 spatial_mult=1, alias_group=0, first_op=0, last_op=0),
        SlotDesc(1, 4, 1, DTYPE_F16, 0, spatial_mult=1, alias_group=1, first_op=0, last_op=1),
        SlotDesc(2, 4, 1, DTYPE_F16, 0, spatial_mult=1, alias_group=2, first_op=1, last_op=1),
    ]
    w_bytes = bytes(((i * 37 + 11) & 0xFF) for i in range(4 * 4 * 3 * 3 * 2))
    wtid = b.add_tensor(
        w_bytes, DTYPE_F16, LAYOUT_CONV3X3_O4_HW_I4_4I4O, (4, 4, 3, 3), rank=4, aux_scale=0.5
    )
    bias_bytes = struct.pack("<4f", 0.25, -0.5, 0.75, 0.125)
    btid = b.add_tensor(
        bias_bytes, DTYPE_F32, LAYOUT_VEC4_FP32, (4, 1, 1, 1), rank=1, aux_scale=1.0
    )
    b.ops = [
        OpDesc(
            opcode=OP_INPUT_PREPROCESS,
            act_kind=ACT_NONE,
            epilogue_flags=0,
            in_slot0=0,
            in_slot1=NONE_ID,
            in_slot2=NONE_ID,
            out_slot=1,
            weight_tid=NONE_ID,
            bias_tid=NONE_ID,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=3,
            out_c=3,
            in_c_pad=4,
            out_c_pad=4,
            barrier_wait_mask=0,
            shader_variant_id=7,
            wg_hint_x=3,
            wg_hint_y=5,
            alpha=-0.25,
            pad_mode=PAD_MODE_ZERO,
            stride=1,
            dilation=1,
            groups=1,
            input_fmt=INPUT_FMT_F16_NHWC,
            residual_scale=1.0,
        ),
        OpDesc(
            opcode=OP_CONV3X3_DIRECT,
            act_kind=ACT_PRELU,
            epilogue_flags=EPI_ADD_SRC1,
            in_slot0=1,
            in_slot1=0,
            in_slot2=NONE_ID,
            out_slot=2,
            weight_tid=wtid,
            bias_tid=btid,
            aux_param_tid=NONE_ID,
            scratch_slot=NONE_ID,
            in_c=4,
            out_c=4,
            in_c_pad=4,
            out_c_pad=4,
            barrier_wait_mask=1 << 1,
            shader_variant_id=1,
            wg_hint_x=8,
            wg_hint_y=8,
            alpha=0.5,
            pad_mode=PAD_MODE_REPLICATE,
            stride=1,
            dilation=1,
            groups=1,
            input_fmt=INPUT_FMT_F16_NHWC,
            residual_scale=0.5,
        ),
    ]
    return b.build()
