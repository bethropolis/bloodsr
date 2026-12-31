// .bsr v1 struct viewer, interactive zone panels, editorial highlighter, and FP16 arena estimator.

type StructKey = "header" | "op" | "push";

const STRUCTS: Record<StructKey, { label: string; code: string }> = {
  header: {
    label: "BsrHeader — 128 bytes (little-endian)",
    code: `struct BsrHeader {
    uint8_t  magic[4];            // "BSR1"
    uint16_t version;             // 1
    uint16_t flags;               // IN_NORM | OUT_NORM | WINOGRAD | SPAN_REPARAM
    uint16_t arch_id;             // 1=COMPACT, 2=SPAN, 0=GENERIC_PLAN
    uint8_t  scale;               // 2
    uint8_t  recommended_halo_px; // 24
    uint8_t  tile_align_px;       // 4
    uint16_t num_slots, num_tensors, num_ops, num_phys_buffers;
    uint32_t slot_table_offset, tensor_table_offset, op_table_offset, control_crc32c;
    uint32_t required_features;   // FP16 storage/arith, BDA, sync2
    uint64_t weight_slab_offset;  // 16384-byte aligned
    uint64_t weight_slab_size;    // multiple of 16384
    uint32_t weight_crc32c;
    uint64_t metadata_offset;     // Zone 2 UTF-8 JSON + driver_canary
    uint32_t metadata_size, metadata_crc32c;
    float    in_mean[4], in_scale, out_mean[4], out_scale;
    uint32_t f16_weights_size;    // F16_WEIGHTS sub-slab (256-aligned)
    uint32_t f32_params_size;     // F32_PARAMS sub-slab follows immediately
};`,
  },
  op: {
    label: "OpDesc — 64 bytes (1 ARM64 cache line)",
    code: `struct OpDesc {
    uint16_t opcode;            // DIRECT | WINOGRAD | CONV1X1 | PIXSHUFFLE2X | PREPROC
    uint8_t  act_kind;          // NONE | PRELU | SILU | CLAMP_01
    uint8_t  epilogue_flags;    // ADD_SRC1 | ACCUM_INTO_DST | SPAN_SYM_ATTN | NEAREST2X
    uint16_t in_slot0, in_slot1, in_slot2, out_slot;
    uint16_t weight_tid, bias_tid, aux_param_tid, scratch_slot;
    uint16_t in_c, out_c, in_c_pad, out_c_pad;
    uint32_t barrier_wait_mask; // dirty alias_group bitmask
    uint16_t shader_variant_id;
    uint8_t  wg_hint_x, wg_hint_y;
    float    alpha;             // -0.5 for SPAN symmetric attention
    uint8_t  pad_mode;          // ZERO | REPLICATE
    uint16_t stride, dilation, groups;
    uint8_t  input_fmt;         // F16_NHWC | F32_NHWC | RGBA8_UNORM
    float    residual_scale;    // default 1.0
    uint8_t  _reserved[8];
};`,
  },
  push: {
    label: "PushConstants — 64 bytes (BDA, zero descriptor sets)",
    code: `struct PushConstants {
    uint64_t src0_ptr;   // act_bda + slot_off[op.in_slot0]
    uint64_t src1_ptr;   // act_bda + slot_off[op.in_slot1]
    uint64_t src2_ptr;   // act_bda + slot_off[op.in_slot2]
    uint64_t dst_ptr;    // act_bda + slot_off[op.out_slot]
    uint64_t weight_ptr; // weight_bda + tensor[op.weight_tid].offset
    uint64_t bias_ptr;   // weight_bda + tensor[op.bias_tid].offset
    uint64_t aux_ptr;    // weight_bda + tensor[op.aux_param_tid].offset
    uint32_t width;
    uint32_t height;
};`,
  },
};

const ZONE1_CODE = `// Zone 1 · GPU Weight Slab (PAGE_ALIGN = 16384, 256-byte tensor alignment)
// TensorDesc.offset is relative to header.weight_slab_offset.
// Example fixture: bloodsr-synthetic-2x.bsr (MIT, self-authored micro-net)
struct Zone1 {
    uint8_t f16_weights[3072]; // F16_WEIGHTS [0, f16_weights_size) -> weights buffer
    uint8_t f32_params[576];   // F32_PARAMS  [f16_weights_size, +f32_params_size) -> consts buffer
    uint8_t pad[12736];        // padding to weight_slab_size = 16384 (16 KiB multiple)
};

// bloodsr-synthetic-2x.bsr: f16_weights_size=3072 f32_params_size=576 weight_slab_size=16384
//
// layout 0 VEC4_FP32                    -> F32_PARAMS  (biases, PReLU slopes, input norm)
// layout 1 CONV3X3_O4_HW_I4_4I4O       -> F16_WEIGHTS (f16vec4 blocks, 8 B each)
// layout 2 CONV3X3_O8_HW_I4_4I8O       -> F16_WEIGHTS (f16vec4 blocks, 8 B each)
// layout 3 CONV1X1_O4_I4_4i4o          -> F16_WEIGHTS
// layout 4 WINOGRAD_F2X2_16_O4_I4_4I4O -> F16_WEIGHTS
// layout 5 TAIL_PIXSHUFFLE2X_RGBA      -> F16_WEIGHTS
//
// WebGPU f16: F16_WEIGHTS -> weights (f16vec4), F32_PARAMS -> consts (raw f32)
// WebGPU f32: widen only F16_WEIGHTS in one pass; F32_PARAMS stay native f32
// Vulkan:     single slab upload / mmap import; offsets relative to weight_slab_offset`;

const SDKS = {
  c: {
    label: "sdk/c_abi/bloodsr.h → libbloodsr.so",
    code: `// Native C ABI
BsrConfig cfg = BSR_CONFIG_INIT;
BsrEngine *engine = bsr_engine_create(&cfg, &status);
BsrModel *model = NULL;
bsr_model_load_file(engine, model_path, &model);
bsr_upscale_rgba8(engine, model, rgba_in, w, h, rgba_out, cap, &out_w, &out_h);`,
  },
  web: {
    label: "Web SDK (@bloodsr/web)",
    code: `// Web SDK (@bloodsr/web)
import { Bloodsr } from "@bloodsr/web";
const client = await Bloodsr.create({ workerUrl, wasmUrl });
await client.loadModel(bytes);
const res = await client.upscaleRGBA(rgba, w, h);`,
  },
} as const;

type SdkKey = keyof typeof SDKS;

const KEYWORDS = new Set(["struct", "const", "return", "await", "import", "typedef"]);
const PRIMITIVES = new Set([
  "uint8_t",
  "uint16_t",
  "uint32_t",
  "uint64_t",
  "float",
  "size_t",
  "void",
]);

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Lightweight zero-dependency editorial syntax highlighter for C-like struct snippets.
 * Monochrome system: comments muted, keywords accent, primitive types warm secondary,
 * strings/numbers subtle tint, identifiers/punctuation text colors (no rainbow IDE).
 */
export function highlightCode(code: string): string {
  const re =
    /("(?:\\.|[^"\\])*")|(\/\/[^\n]*)|(0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)|([{}();,\[\]*=:<>&|+\-])|(\s+)|(.)/g;
  let out = "";
  let m: RegExpExecArray | null;
  while ((m = re.exec(code)) !== null) {
    const text = m[0];
    if (m[1] !== undefined) {
      out += `<span class="tok-literal">${escapeHtml(text)}</span>`;
    } else if (m[2] !== undefined) {
      out += `<span class="tok-comment">${escapeHtml(text)}</span>`;
    } else if (m[3] !== undefined) {
      out += `<span class="tok-literal">${escapeHtml(text)}</span>`;
    } else if (m[4] !== undefined) {
      const cls = KEYWORDS.has(text)
        ? "tok-keyword"
        : PRIMITIVES.has(text)
          ? "tok-type"
          : "tok-ident";
      out += `<span class="${cls}">${escapeHtml(text)}</span>`;
    } else if (m[5] !== undefined) {
      out += `<span class="tok-punct">${escapeHtml(text)}</span>`;
    } else {
      out += escapeHtml(text);
    }
  }
  return out;
}

function highlightJson(text: string): string {
  if (!text.trim().startsWith("{")) {
    return `<span class="tok-comment">${escapeHtml(text)}</span>`;
  }
  const re =
    /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
  return text.replace(re, (match, str, colon, keyword) => {
    if (str !== undefined) {
      if (colon !== undefined) {
        return `<span class="tok-ident">${escapeHtml(str)}</span><span class="tok-punct">${escapeHtml(colon)}</span>`;
      }
      return `<span class="tok-literal">${escapeHtml(str)}</span>`;
    }
    if (keyword !== undefined) {
      return `<span class="tok-keyword">${escapeHtml(match)}</span>`;
    }
    return `<span class="tok-literal">${escapeHtml(match)}</span>`;
  });
}

const structCode = document.getElementById("structCode");
const structLabel = document.getElementById("structLabel");
const copyStruct = document.getElementById("copyStruct") as HTMLButtonElement | null;
const structButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>("[data-struct]"),
);

const zoneButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>("[data-zone]"),
);
const zonePanels = Array.from(
  document.querySelectorAll<HTMLElement>("[data-zone-panel]"),
);
const zone1Code = document.getElementById("zone1Code");
const zone2Code = document.getElementById("zone2Code");
const copyZone1 = document.getElementById("copyZone1") as HTMLButtonElement | null;
const copyZone2 = document.getElementById("copyZone2") as HTMLButtonElement | null;
const zone2Raw = zone2Code?.textContent ?? "";

const sdkButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>("[data-sdk]"),
);
const sdkCode = document.getElementById("sdkCode");
const sdkLabel = document.getElementById("sdkLabel");
const copySdk = document.getElementById("copySdk") as HTMLButtonElement | null;

let currentStruct: StructKey = "header";
let currentSdk: SdkKey = "c";

function setStruct(key: StructKey): void {
  currentStruct = key;
  if (structLabel) structLabel.textContent = STRUCTS[key].label;
  if (structCode) structCode.innerHTML = highlightCode(STRUCTS[key].code);
  for (const b of structButtons) {
    b.setAttribute("aria-selected", b.dataset.struct === key ? "true" : "false");
  }
}

function setZone(zone: string): void {
  for (const b of zoneButtons) {
    b.setAttribute("aria-selected", b.dataset.zone === zone ? "true" : "false");
  }
  for (const p of zonePanels) {
    p.hidden = p.dataset.zonePanel !== zone;
  }
}

function setSdk(key: SdkKey): void {
  currentSdk = key;
  if (sdkLabel) sdkLabel.textContent = SDKS[key].label;
  if (sdkCode) sdkCode.innerHTML = highlightCode(SDKS[key].code);
  for (const b of sdkButtons) {
    b.setAttribute("aria-selected", b.dataset.sdk === key ? "true" : "false");
  }
}

async function copyWithFeedback(text: string, button: HTMLButtonElement | null): Promise<void> {
  if (!button) return;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied ✓";
    setTimeout(() => {
      button.textContent = "Copy";
    }, 1200);
  } catch (_) {
    /* clipboard unavailable */
  }
}

for (const btn of structButtons) {
  btn.addEventListener("click", () => setStruct(btn.dataset.struct as StructKey));
}

for (const btn of zoneButtons) {
  btn.addEventListener("click", () => setZone(btn.dataset.zone ?? "0"));
}

for (const btn of sdkButtons) {
  btn.addEventListener("click", () => setSdk(btn.dataset.sdk as SdkKey));
}

copyStruct?.addEventListener("click", () => {
  void copyWithFeedback(STRUCTS[currentStruct].code, copyStruct);
});

if (zone1Code) zone1Code.innerHTML = highlightCode(ZONE1_CODE);
if (zone2Code) zone2Code.innerHTML = highlightJson(zone2Raw);

copyZone1?.addEventListener("click", () => {
  void copyWithFeedback(ZONE1_CODE, copyZone1);
});
copyZone2?.addEventListener("click", () => {
  void copyWithFeedback(zone2Raw, copyZone2);
});
copySdk?.addEventListener("click", () => {
  void copyWithFeedback(SDKS[currentSdk].code, copySdk);
});

setStruct("header");
setZone("0");
setSdk("c");

// Arena estimator (direct/O8 alias-group estimate matching bsr_plan.plan_dispatch)
function updateCalc(): void {
  const calcModel = document.getElementById("calcModel") as HTMLSelectElement | null;
  const calcW = document.getElementById("calcW") as HTMLInputElement | null;
  const calcH = document.getElementById("calcH") as HTMLInputElement | null;
  const calcTile = document.getElementById("calcTile") as HTMLSelectElement | null;
  const calcOut = document.getElementById("calcOut");
  const calcGrid = document.getElementById("calcGrid");
  if (!calcModel || !calcW || !calcH || !calcTile || !calcOut || !calcGrid) return;

  const model = calcModel.value;
  const w = Math.max(16, Number(calcW.value) || 424);
  const h = Math.max(16, Number(calcH.value) || 600);
  const tile = Number(calcTile.value);
  const isSpan = model === "span";
  const halo = isSpan ? 18 : 22;
  const effW = tile === 0 ? w : Math.min(w, tile + halo * 2);
  const effH = tile === 0 ? h : Math.min(h, tile + halo * 2);
  const ch = isSpan ? 32 : 64;
  // Direct/O8 physical buffers from the alias coloring:
  // - SPAN 32ch (CourSPAN 2-tap): 4 F16 alias groups -> 256 B/px.
  // - Compact 64ch: 3 groups = 1 RGBA8 input (4 B/px) + 2 F16 64-ch groups (2 * 128 B/px) -> 260 B/px.
  // Winograd adds one workspace alias group.
  const bytesPerPx = isSpan ? ch * 2 * 4 : 4 + ch * 2 * 2;
  const mib = (effW * effH * bytesPerPx) / (1024 * 1024);
  // Compare the full-frame (untiled) arena against WebGPU's default 128 MiB
  // maxStorageBufferBindingSize to show when tiling is required.
  const fullMib = (w * h * bytesPerPx) / (1024 * 1024);
  const overBindingLimit = fullMib > 128;
  calcOut.textContent = overBindingLimit
    ? `Arena: ~${mib.toFixed(1)} MiB (${effW}\u00d7${effH} work tile) \u00b7 full-frame ${fullMib.toFixed(1)} MiB > 128 MiB WebGPU limit: tiling required`
    : `Arena: ~${mib.toFixed(1)} MiB (${effW}\u00d7${effH} work tile)`;
  calcOut.style.color = overBindingLimit ? "var(--accent)" : "";
  const gx = tile === 0 ? 1 : Math.ceil(w / tile);
  const gy = tile === 0 ? 1 : Math.ceil(h / tile);
  calcGrid.textContent =
    tile === 0 ? "Grid: 1\u00d71" : `Grid: ${gx}\u00d7${gy} (${gx * gy} tiles)`;
}

const calcIds = ["calcModel", "calcW", "calcH", "calcTile"];
for (const id of calcIds) {
  const el = document.getElementById(id);
  if (el) el.addEventListener("input", updateCalc);
}
updateCalc();
