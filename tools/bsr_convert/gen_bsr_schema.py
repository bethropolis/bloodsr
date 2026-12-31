#!/usr/bin/env python3
"""Generate all `.bsr` v1 format bindings from `bsr_v1.schema.json`.

Outputs:
  - tools/bsr_convert/bsr_spec.py        (constants, formats, dataclasses + runtime codec)
  - pkg/bsr_format/src/bsr_schema.blood  (Blood constants and byte offsets)
  - sdk/c_abi/bsr_format.h               (C constants, structs, offset static asserts)
  - sdk/web/src/bsr_format.ts            (TS constants, offsets, decode/encode helpers)
  - tools/bsr_convert/fixtures/bsr_v1_roundtrip.bsr  (shared round-trip test binary)

Use `--check` in CI to verify generated files are up to date without writing.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools" / "bsr_convert"
SCHEMA_PATH = TOOLS_DIR / "bsr_v1.schema.json"

OUT_PY = TOOLS_DIR / "bsr_spec.py"
OUT_BLOOD = ROOT / "pkg" / "bsr_format" / "src" / "bsr_schema.blood"
OUT_C = ROOT / "sdk" / "c_abi" / "bsr_format.h"
OUT_TS = ROOT / "sdk" / "web" / "src" / "bsr_format.ts"
OUT_FIXTURE = TOOLS_DIR / "fixtures" / "bsr_v1_roundtrip.bsr"
RUNTIME_INC = TOOLS_DIR / "bsr_spec_runtime.py.inc"

TYPE_RE = re.compile(r"^(?P<base>bytes|u8|u16|u32|u64|f32)(?:\[(?P<count>\d+)\])?$")
SCALAR_SIZE = {"u8": 1, "u16": 2, "u32": 4, "u64": 8, "f32": 4, "bytes": 1}
PY_FMT = {"u8": "B", "u16": "H", "u32": "I", "u64": "Q", "f32": "f", "bytes": "s"}
C_TYPE = {
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "f32": "float",
    "bytes": "uint8_t",
}
PY_ANN = {
    "u8": "int",
    "u16": "int",
    "u32": "int",
    "u64": "int",
    "f32": "float",
    "bytes": "List[int]",
}


def parse_type(type_str: str) -> Tuple[str, int]:
    m = TYPE_RE.match(type_str)
    if not m:
        raise ValueError(f"unsupported schema field type: {type_str!r}")
    base = m.group("base")
    count = int(m.group("count")) if m.group("count") else 1
    return base, count


def load_schema() -> Dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def build_constants(schema: Dict[str, Any]) -> Dict[str, Tuple[int, str]]:
    """Flattens scalars + enum values + derived constants in deterministic order."""
    consts: Dict[str, Tuple[int, str]] = {}

    magic = schema["magic"].encode("ascii")
    if len(magic) != 4:
        raise ValueError("magic must be exactly 4 ASCII bytes")
    for i, b in enumerate(magic):
        consts[f"BSR_MAGIC_{i}"] = (b, "u8")

    for name, spec in schema["scalars"].items():
        consts[name] = (int(spec["value"]), spec["type"])

    enum_names: Dict[str, Dict[str, int]] = {}
    for group in schema["enums"].values():
        prefix = group["prefix"]
        ctype = group["type"]
        vals: Dict[str, int] = {}
        for key, value in group["values"].items():
            full = prefix + key
            if full in consts:
                raise ValueError(f"duplicate schema constant {full}")
            consts[full] = (int(value), ctype)
            vals[full] = int(value)
        enum_names[prefix] = vals

    # Derived feature masks from the schema enums/defaults.
    features = enum_names["FEATURE_"]
    all_mask = 0
    for v in features.values():
        all_mask |= v
    req_mask = 0
    for name in schema["required_features_default"]:
        if name not in features:
            raise ValueError(f"required_features_default names unknown feature {name}")
        req_mask |= features[name]
    consts["FEATURE_ALL"] = (all_mask, "u32")
    consts["REQUIRED_FEATURES_V1"] = (req_mask, "u32")

    canary = schema["canary"]
    canary_bytes = canary["input_width"] * canary["input_height"] * 4
    out_bytes = canary["output_width"] * canary["output_height"] * 4
    consts["CANARY_INPUT_BYTES"] = (canary_bytes, "u64")
    consts["CANARY_OUTPUT_BYTES"] = (out_bytes, "u64")

    # Struct sizes are part of the public constants.
    for st in schema["structs"].values():
        consts[st["size_constant"]] = (int(st["size"]), "u64")
    # Field offsets use the schema's per-struct offset prefix.
    for st in schema["structs"].values():
        for f in st["fields"]:
            consts[f"{st['offset_prefix']}_{f['name'].upper()}"] = (int(f["offset"]), "u64")
    return consts


def validate_schema(schema: Dict[str, Any]) -> None:
    if schema.get("format_version") != 1:
        raise ValueError("this generator targets .bsr format_version 1")
    if schema["magic"] != "BSR1":
        raise ValueError("magic must be BSR1")
    allowed_enum_prefixes = {
        "FLAG_", "ARCH_", "DTYPE_", "SLOT_", "OP_", "ACT_", "EPI_", "LAYOUT_",
        "FEATURE_", "PAD_MODE_", "INPUT_FMT_",
    }
    for group in schema["enums"].values():
        if group["prefix"] not in allowed_enum_prefixes:
            raise ValueError(f"unexpected enum prefix {group['prefix']}")
        if group["type"] not in SCALAR_SIZE:
            raise ValueError("bad enum type")
    for key, st in schema["structs"].items():
        fields = st["fields"]
        cursor = 0
        seen_names = set()
        seen_offsets = set()
        for f in fields:
            name = f["name"]
            if name in seen_names:
                raise ValueError(f"{key}: duplicate field {name}")
            seen_names.add(name)
            if f["offset"] in seen_offsets:
                raise ValueError(f"{key}: duplicate offset {f['offset']}")
            seen_offsets.add(f["offset"])
            base, count = parse_type(f["type"])
            size = SCALAR_SIZE[base] * count
            if f["offset"] != cursor:
                raise ValueError(
                    f"{key}.{name}: offset {f['offset']} is not contiguous (expected {cursor})"
                )
            natural = 4 if base == "f32" else min(SCALAR_SIZE[base], 8)
            if f["offset"] % natural != 0:
                raise ValueError(f"{key}.{name}: offset {f['offset']} violates alignment {natural}")
            cursor += size
        if cursor != st["size"]:
            raise ValueError(f"{key}: fields end at {cursor}, struct size is {st['size']}")


def python_format(struct_name: str, fields: List[Dict[str, Any]]) -> str:
    tokens: List[str] = []
    for f in fields:
        base, count = parse_type(f["type"])
        if base == "bytes":
            if count != 4:
                raise ValueError("bytes fields must be bytes[4]")
            tokens.append(f"{count}s")
        elif base == "u8" and count > 1:
            tokens.append(f"{count}s")
        elif count > 1:
            tokens.append(f"{count}{PY_FMT[base]}")
        else:
            tokens.append(PY_FMT[base])
    return "<" + "".join(tokens)


def c_const_name(name: str) -> str:
    return name if name.startswith("BSR_") else f"BSR_{name}"


def emit_python_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {emit_python_literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(emit_python_literal(v) for v in value) + "]"
    return repr(value)


def render_python(schema: Dict[str, Any], consts: Dict[str, Tuple[int, str]]) -> str:
    lines: List[str] = []
    lines.append("# AUTO-GENERATED by tools/bsr_convert/gen_bsr_schema.py from bsr_v1.schema.json.")
    lines.append("# Do not edit by hand; edit the JSON schema and run gen_bsr_schema.py.")
    lines.append('"""Exact binary constants, formats and codec entry points for `.bsr` v1."""')
    lines.append("")
    lines.append("from __future__ import annotations")
    lines.append("")
    lines.append("import hashlib")
    lines.append("import json")
    lines.append("import math")
    lines.append("import struct")
    lines.append("from dataclasses import dataclass, field")
    lines.append("from typing import Any, Dict, List, Tuple")
    lines.append("")
    lines.append(f"BSR_MAGIC = {schema['magic'].encode('ascii')!r}")
    lines.append(f"SCHEMA_VERSION = {schema['schema']!r}")
    lines.append("")

    # Constants
    for name, (value, _ctype) in consts.items():
        if name.startswith("BSR_MAGIC_"):
            continue
        lines.append(f"{name} = {value}")
    lines.append("")

    # Offsets + field metadata
    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        off_dict = {f["name"]: int(f["offset"]) for f in st["fields"]}
        lines.append(f"{key.upper()}_OFFSETS = {emit_python_literal(off_dict)}")
    lines.append("")

    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        fmt_name = f"{key.upper()}_FMT"
        fmt = python_format(st["name"], st["fields"])
        lines.append(f"{fmt_name} = {fmt!r}")
        lines.append(f"assert struct.calcsize({fmt_name}) == {st['size']}")
        fields_clean = [
            {k: v for k, v in f.items() if k in ("name", "type", "offset", "reserved", "default", "magic")}
            for f in st["fields"]
        ]
        lines.append(f"{key.upper()}_FIELDS = {emit_python_literal(fields_clean)}")
        lines.append("")

    # Dataclasses for table descriptors (header is represented as a dict in the codec).
    for key in ("slot", "tensor", "op"):
        st = schema["structs"][key]
        fmt_name = f"{key.upper()}_FMT"
        lines.append("@dataclass")
        lines.append(f"class {st['name']}:")
        any_field = False
        for f in st["fields"]:
            if f.get("reserved"):
                continue
            any_field = True
            base, count = parse_type(f["type"])
            name = f["name"]
            if base == "bytes":
                ann = "bytes"
            elif count > 1:
                ann = f"Tuple[{', '.join(['int'] * count)}]" if base != "f32" else f"Tuple[{', '.join(['float'] * count)}]"
            else:
                ann = PY_ANN[base]
            if f.get("magic"):
                default = f" = {schema['magic'].encode('ascii')!r}"
            elif "default" in f:
                default = f" = {f['default']!r}"
            else:
                default = ""
            lines.append(f"    {name}: {ann}{default}")
        if not any_field:
            lines.append("    pass")
        lines.append("")

        # pack()
        pack_args: List[str] = []
        for f in st["fields"]:
            base, count = parse_type(f["type"])
            name = f["name"]
            if f.get("reserved"):
                if base == "u8" and count > 1:
                    pack_args.append(f"b'\\x00' * {count}")
                elif base == "bytes":
                    pack_args.append(f"b'\\x00' * {count}")
                else:
                    pack_args.append("0")
            elif base in ("u8",) and count > 1:
                pack_args.append(f"bytes(self.{name})")
            elif count > 1:
                pack_args.append(f"*self.{name}")
            else:
                pack_args.append(f"self.{name}")
        lines.append("    def pack(self) -> bytes:")
        lines.append(f"        return struct.pack(")
        lines.append(f"            {fmt_name},")
        for a in pack_args:
            lines.append(f"            {a},")
        lines.append("        )")
        lines.append("")
        lines.append("    @classmethod")
        lines.append(f"    def unpack(cls, buf: bytes) -> \"{st['name']}\":")
        lines.append(f"        v = struct.unpack({fmt_name}, buf)")
        # flattened index tracking
        idx = 0
        unpack_args: List[str] = []
        for f in st["fields"]:
            base, count = parse_type(f["type"])
            if f.get("reserved"):
                if base in ("bytes", "u8") and count > 1:
                    idx += 1
                elif count > 1:
                    idx += count
                else:
                    idx += 1
                continue
            name = f["name"]
            if base in ("bytes", "u8") and count > 1:
                unpack_args.append(f"{name}=bytes(v[{idx}])")
                idx += 1
            elif count > 1:
                unpack_args.append(f"{name}=tuple(v[{idx}:{idx + count}])")
                idx += count
            else:
                unpack_args.append(f"{name}=v[{idx}]")
                idx += 1
        lines.append("        return cls(")
        for a in unpack_args:
            lines.append(f"            {a},")
        lines.append("        )")
        lines.append("")

    # Append the runtime codec (BsrBuilder, parse_and_verify_bsr, etc).
    if not RUNTIME_INC.exists():
        raise FileNotFoundError(f"missing runtime include {RUNTIME_INC}")
    lines.append(RUNTIME_INC.read_text(encoding="utf-8"))
    return "\n".join(lines) + "\n"


def render_blood(schema: Dict[str, Any], consts: Dict[str, Tuple[int, str]]) -> str:
    lines: List[str] = []
    lines.append("namespace bsr_format")
    lines.append("")
    lines.append("// AUTO-GENERATED by tools/bsr_convert/gen_bsr_schema.py from bsr_v1.schema.json.")
    lines.append("// Do not edit by hand; edit the JSON schema and run gen_bsr_schema.py.")
    lines.append("")
    for name, (value, ctype) in consts.items():
        suffix = ctype
        lines.append(f"pub const {name}: {ctype} = {value}{suffix}")
    lines.append("")
    return "\n".join(lines)


def render_c(schema: Dict[str, Any], consts: Dict[str, Tuple[int, str]]) -> str:
    lines: List[str] = []
    lines.append("/* AUTO-GENERATED by tools/bsr_convert/gen_bsr_schema.py from bsr_v1.schema.json. */")
    lines.append("/* Do not edit by hand; edit the JSON schema and run gen_bsr_schema.py. */")
    lines.append("#ifndef BLOODSR_BSR_FORMAT_H")
    lines.append("#define BLOODSR_BSR_FORMAT_H")
    lines.append("")
    lines.append("#include <stddef.h>")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"#define BSR_MAGIC \"{schema['magic']}\"")
    for name, (value, _ctype) in consts.items():
        lines.append(f"#define {c_const_name(name)} {value}u")
    lines.append("")

    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        lines.append(f"typedef struct {st['name']} {{")
        for f in st["fields"]:
            base, count = parse_type(f["type"])
            ctype = C_TYPE[base]
            if count > 1:
                lines.append(f"    {ctype} {f['name']}[{count}];")
            else:
                lines.append(f"    {ctype} {f['name']};")
        lines.append(f"}} {st['name']};")
        lines.append("")

    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        size_macro = c_const_name(st["size_constant"])
        lines.append(
            f"_Static_assert(sizeof({st['name']}) == {st['size']}u, \"{st['name']} size mismatch\");"
        )
        for f in st["fields"]:
            off_macro = c_const_name(f"{st['offset_prefix']}_{f['name'].upper()}")
            lines.append(
                f"_Static_assert(offsetof({st['name']}, {f['name']}) == {off_macro}, "
                f"\"{st['name']}.{f['name']} offset mismatch\");"
            )
        lines.append("")
    lines.append("#endif /* BLOODSR_BSR_FORMAT_H */")
    lines.append("")
    return "\n".join(lines)


def ts_field_type(f: Dict[str, Any]) -> str:
    base, count = parse_type(f["type"])
    if count > 1:
        return "number[]"
    if base == "f32":
        return "number"
    return "number"


def render_ts(schema: Dict[str, Any], consts: Dict[str, Tuple[int, str]]) -> str:
    lines: List[str] = []
    lines.append("// AUTO-GENERATED by tools/bsr_convert/gen_bsr_schema.py from bsr_v1.schema.json.")
    lines.append("// Do not edit by hand; edit the JSON schema and run gen_bsr_schema.py.")
    lines.append("")
    lines.append(f'export const BSR_MAGIC = "{schema["magic"]}";')
    magic_bytes = list(schema["magic"].encode("ascii"))
    lines.append(f"export const BSR_MAGIC_BYTES: readonly number[] = {magic_bytes!r};")
    lines.append("")
    for name, (value, _ctype) in consts.items():
        lines.append(f"export const {name} = {value};")
    lines.append("")

    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        lines.append(f"export const BSR_{key.upper()}_OFFSETS = {{")
        for f in st["fields"]:
            lines.append(f"  {f['name']}: {f['offset']},")
        lines.append("} as const;")
        lines.append("")

    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        lines.append(f"export interface {st['name']} {{")
        for f in st["fields"]:
            lines.append(f"  {f['name']}: {ts_field_type(f)};")
        lines.append("}")
        lines.append("")

    ctype_iface = {
        "header": "BsrHeader",
        "slot": "SlotDesc",
        "tensor": "TensorDesc",
        "op": "OpDesc",
    }
    lines.append("export interface BsrFieldSpec {")
    lines.append("  readonly name: string;")
    lines.append("  readonly type: string;")
    lines.append("  readonly offset: number;")
    lines.append("}")
    lines.append("")
    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        lines.append(f"export const BSR_{key.upper()}_FIELDS: readonly BsrFieldSpec[] = [")
        for f in st["fields"]:
            lines.append(
                f"  {{ name: {f['name']!r}, type: {f['type']!r}, offset: {f['offset']} }},"
            )
        lines.append("];")
        lines.append("")

    lines.append("""type FieldType = { base: string; count: number };

function parseFieldType(type: string): FieldType {
  const match = /^([a-z0-9]+)(?:\\[(\\d+)\\])?$/.exec(type);
  if (!match) throw new Error(`invalid schema field type: ${type}`);
  return { base: match[1], count: match[2] ? Number(match[2]) : 1 };
}

function readField(dv: DataView, offset: number, type: string): number | number[] {
  const { base, count } = parseFieldType(type);
  if (base === "bytes" || base === "u8") {
    if (count === 1 && base === "u8") return dv.getUint8(offset);
    const out: number[] = [];
    for (let i = 0; i < count; i++) out.push(dv.getUint8(offset + i));
    return out;
  }
  const size = base === "u16" ? 2 : base === "u32" || base === "f32" ? 4 : 8;
  const readOne = (at: number): number => {
    if (base === "u16") return dv.getUint16(at, true);
    if (base === "u32") return dv.getUint32(at, true);
    if (base === "f32") return dv.getFloat32(at, true);
    return Number(dv.getBigUint64(at, true));
  };
  if (count > 1) {
    const out: number[] = [];
    for (let i = 0; i < count; i++) out.push(readOne(offset + i * size));
    return out;
  }
  return readOne(offset);
}

function writeField(dv: DataView, offset: number, type: string, value: unknown): void {
  const { base, count } = parseFieldType(type);
  if (base === "bytes" || base === "u8") {
    const arr = Array.isArray(value) ? value as number[] : null;
    if (count === 1 && base === "u8" && !arr) {
      dv.setUint8(offset, Number(value ?? 0));
      return;
    }
    for (let i = 0; i < count; i++) dv.setUint8(offset + i, Number(arr?.[i] ?? 0));
    return;
  }
  const size = base === "u16" ? 2 : base === "u32" || base === "f32" ? 4 : 8;
  const writeOne = (at: number, v: unknown): void => {
    const n = Number(v ?? 0);
    if (base === "u16") dv.setUint16(at, n, true);
    else if (base === "u32") dv.setUint32(at, n, true);
    else if (base === "f32") dv.setFloat32(at, n, true);
    else dv.setBigUint64(at, BigInt(Math.trunc(n)), true);
  };
  if (count > 1) {
    const arr = Array.isArray(value) ? value as number[] : [];
    for (let i = 0; i < count; i++) writeOne(offset + i * size, arr[i]);
  } else {
    writeOne(offset, value);
  }
}

function decodeStruct(bytes: Uint8Array, fields: readonly BsrFieldSpec[], size: number): Record<string, unknown> {
  if (bytes.byteLength < size) throw new Error(`short BSR struct: ${bytes.byteLength} < ${size}`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out: Record<string, unknown> = {};
  for (const f of fields) out[f.name] = readField(dv, f.offset, f.type);
  return out;
}

function encodeStruct(value: Record<string, unknown>, fields: readonly BsrFieldSpec[], size: number): Uint8Array {
  const out = new Uint8Array(size);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (const f of fields) writeField(dv, f.offset, f.type, value[f.name]);
  return out;
}
""")
    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        iface = ctype_iface[key]
        fn_suffix = st["name"]
        lines.append(
            f"export function decode{fn_suffix}(bytes: Uint8Array): {iface} {{ "
            f"return decodeStruct(bytes, BSR_{key.upper()}_FIELDS, {st['size']}) as unknown as {iface}; }}"
        )
        lines.append(
            f"export function encode{fn_suffix}(value: {iface}): Uint8Array {{ "
            f"return encodeStruct(value as unknown as Record<string, unknown>, BSR_{key.upper()}_FIELDS, {st['size']}); }}"
        )
    lines.append("")
    lines.append("export const BSR_STRUCT_SIZES = {")
    for key in ("header", "slot", "tensor", "op"):
        st = schema["structs"][key]
        lines.append(f"  {key}: {st['size']},")
    lines.append("} as const;")
    lines.append("")
    return "\n".join(lines)


def write_or_check(path: Path, content: str, check: bool, mismatches: List[str]) -> None:
    if check:
        if not path.exists():
            mismatches.append(f"missing generated file: {path.relative_to(ROOT)}")
            return
        if path.read_text(encoding="utf-8") != content:
            mismatches.append(f"out of date: {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_or_check_bytes(path: Path, content: bytes, check: bool, mismatches: List[str]) -> None:
    if check:
        if not path.exists():
            mismatches.append(f"missing generated fixture: {path.relative_to(ROOT)}")
            return
        if path.read_bytes() != content:
            mismatches.append(f"out of date: {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def build_fixture(check: bool) -> bytes:
    """Builds the canonical round-trip fixture through the generated Python codec."""
    # Ensure imports resolve to the freshly generated/current module.
    sys.path.insert(0, str(TOOLS_DIR))
    for mod in ("bsr_spec",):
        if mod in sys.modules:
            del sys.modules[mod]
    spec = importlib.import_module("bsr_spec")
    return spec.build_schema_roundtrip_fixture()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify generated files are up to date")
    args = ap.parse_args()

    schema = load_schema()
    validate_schema(schema)
    consts = build_constants(schema)

    py_text = render_python(schema, consts)
    blood_text = render_blood(schema, consts)
    c_text = render_c(schema, consts)
    ts_text = render_ts(schema, consts)

    mismatches: List[str] = []
    if args.check:
        write_or_check(OUT_PY, py_text, True, mismatches)
        write_or_check(OUT_BLOOD, blood_text, True, mismatches)
        write_or_check(OUT_C, c_text, True, mismatches)
        write_or_check(OUT_TS, ts_text, True, mismatches)
        if mismatches:
            for m in mismatches:
                print(f"[schema] {m}", file=sys.stderr)
            print("Run: python3 tools/bsr_convert/gen_bsr_schema.py", file=sys.stderr)
            return 1
        fixture = build_fixture(check=True)
        write_or_check_bytes(OUT_FIXTURE, fixture, True, mismatches)
        if mismatches:
            for m in mismatches:
                print(f"[schema] {m}", file=sys.stderr)
            print("Run: python3 tools/bsr_convert/gen_bsr_schema.py", file=sys.stderr)
            return 1
        print("[schema] all generated files are up to date")
        return 0

    write_or_check(OUT_PY, py_text, False, mismatches)
    write_or_check(OUT_BLOOD, blood_text, False, mismatches)
    write_or_check(OUT_C, c_text, False, mismatches)
    write_or_check(OUT_TS, ts_text, False, mismatches)
    fixture = build_fixture(check=False)
    write_or_check_bytes(OUT_FIXTURE, fixture, False, mismatches)
    print(f"[schema] wrote {OUT_PY.relative_to(ROOT)}")
    print(f"[schema] wrote {OUT_BLOOD.relative_to(ROOT)}")
    print(f"[schema] wrote {OUT_C.relative_to(ROOT)}")
    print(f"[schema] wrote {OUT_TS.relative_to(ROOT)}")
    print(f"[schema] wrote {OUT_FIXTURE.relative_to(ROOT)} ({len(fixture)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
