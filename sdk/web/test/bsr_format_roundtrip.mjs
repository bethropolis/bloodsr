// Shared schema round-trip test for sdk/web/src/bsr_format.ts (run with `bun`).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  BSR_MAGIC_BYTES,
  PAGE_ALIGN,
  REQUIRED_FEATURES_V1,
  TENSOR_ALIGN,
  BSR_VERSION,
  decodeBsrHeader,
  decodeSlotDesc,
  decodeTensorDesc,
  decodeOpDesc,
  encodeBsrHeader,
  encodeSlotDesc,
  encodeTensorDesc,
  encodeOpDesc,
} from "../src/bsr_format.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");
const fixture = path.join(root, "tools/bsr_convert/fixtures/bsr_v1_roundtrip.bsr");
const blob = new Uint8Array(fs.readFileSync(fixture));

const h = decodeBsrHeader(blob.subarray(0, 128));
if (h.version !== BSR_VERSION || h.magic.some((b, i) => b !== BSR_MAGIC_BYTES[i])) {
  throw new Error("bad fixture magic/version");
}
if (h.weight_slab_offset % PAGE_ALIGN !== 0 || h.weight_slab_size % PAGE_ALIGN !== 0 ||
    h.metadata_offset % PAGE_ALIGN !== 0) {
  throw new Error("zone alignment is not 16 KiB");
}
if (h.required_features !== REQUIRED_FEATURES_V1) throw new Error("unexpected required_features");
if (h.f16_weights_size % TENSOR_ALIGN !== 0 ||
    h.f16_weights_size > h.weight_slab_size ||
    h.f32_params_size > h.weight_slab_size - h.f16_weights_size) {
  throw new Error("invalid F16/F32 sub-slab split");
}
if (h.metadata_offset < h.weight_slab_offset + h.weight_slab_size ||
    h.metadata_offset + h.metadata_size > blob.byteLength) {
  throw new Error("metadata out of bounds");
}
const hdr = encodeBsrHeader(h);
if (hdr.byteLength !== 128) throw new Error("header encode size mismatch");
for (let i = 0; i < 128; i++) {
  if (hdr[i] !== blob[i]) throw new Error(`header round-trip mismatch at byte ${i}`);
}

function checkTable(name, offset, count, size, decode, encode) {
  for (let i = 0; i < count; i++) {
    const off = offset + i * size;
    const raw = blob.subarray(off, off + size);
    const value = decode(raw);
    const re = encode(value);
    if (re.byteLength !== size) throw new Error(`${name} encode size mismatch`);
    for (let j = 0; j < size; j++) {
      if (re[j] !== raw[j]) throw new Error(`${name} ${i} round-trip mismatch at byte ${j}`);
    }
  }
}

checkTable("SlotDesc", h.slot_table_offset, h.num_slots, 16, decodeSlotDesc, encodeSlotDesc);
checkTable("TensorDesc", h.tensor_table_offset, h.num_tensors, 32, decodeTensorDesc, encodeTensorDesc);
checkTable("OpDesc", h.op_table_offset, h.num_ops, 64, decodeOpDesc, encodeOpDesc);

const td = decodeTensorDesc(blob.subarray(h.tensor_table_offset, h.tensor_table_offset + 32));
if (td.dtype !== 0 || td.offset !== 0) throw new Error("unexpected first tensor");
const op1 = decodeOpDesc(blob.subarray(h.op_table_offset + 64, h.op_table_offset + 128));
if (op1.stride !== 1 || op1.dilation !== 1 || op1.groups !== 1 || op1.pad_mode !== 1 ||
    Math.abs(op1.residual_scale - 0.5) > 1e-6) {
  throw new Error("new OpDesc fields did not round-trip: " + JSON.stringify(op1));
}

console.log(
  `TS schema round-trip OK: zone_align=${PAGE_ALIGN} slots=${h.num_slots} ` +
  `tensors=${h.num_tensors} ops=${h.num_ops} bytes=${blob.byteLength}`
);
