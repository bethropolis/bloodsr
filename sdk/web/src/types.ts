// Public configuration and result types for @bloodsr/web.

export type BloodsrBackend = "auto" | "cpu" | "webgpu" | "vulkan";
export type BloodsrKernelPref = "auto" | "o4" | "o4_shared" | "o8" | "winograd";
export type BloodsrPrecision = "f16" | "f32";
export type BloodsrAlphaPolicy = "opaque" | "preserve";

export interface BloodsrProgressEvent {
  stage: "plan" | "tile" | "done";
  done: number;
  total: number;
  tileIndex: number;
  opIndex: number;
  opTotal: number;
}

/** Unified configuration shared with Blood's `bsr_plan.BloodsrConfig`. */
export interface BloodsrConfig {
  backend?: BloodsrBackend;
  kernel_pref?: BloodsrKernelPref;
  precision?: BloodsrPrecision;
  tile_size?: number;
  vram_budget_bytes?: number;
  zero_copy_weights?: boolean;
  alpha_policy?: BloodsrAlphaPolicy;
  progress?: (event: BloodsrProgressEvent) => void;
}


export interface BloodsrModelInfo {
  model_name: string;
  arch: string;
  mode: string;
  license: string;
  creator_attribution: string;
  source_url: string;
  source_pth_sha256: string;
  converter_version: string;
  raw: Record<string, unknown>;
}

export interface PlanModelInfo {
  arch_id: number;
  scale: number;
  flags: number;
  in_channels: number;
  out_channels: number;
  recommended_halo_px: number;
  tile_align_px: number;
  num_phys_buffers: number;
  weight_slab_offset: number;
  weight_slab_size: number;
  metadata_offset: number;
  metadata_size: number;
  required_features: number;
  f16_weights_size: number;
  f32_params_size: number;
  in_mean: number[];
  in_scale: number;
  out_mean: number[];
  out_scale: number;
  metadata: Record<string, unknown>;
}

export interface PlanSlot {
  id: number;
  alias_group: number;
  flags: number;
  dtype: number;
  offset: number;
  byte_size: number;
}

export interface PlanTile {
  in_x: number;
  in_y: number;
  in_w: number;
  in_h: number;
  valid_x_off: number;
  valid_y_off: number;
  valid_w: number;
  valid_h: number;
  dst_x: number;
  dst_y: number;
}

export interface PlanOp {
  logical_op: number;
  stage: number;
  shader: string;
  src0: number;
  src1: number;
  src2: number;
  dst: number;
  weight: number;
  bias: number;
  aux: number;
  in_c4: number;
  out_c4: number;
  act_kind: number;
  epilogue_flags: number;
  alpha_bits: number;
  gx: number;
  gy: number;
  gz: number;
  barrier: boolean;
  width: number;
  height: number;
}

export interface DispatchPlan {
  abi_version: number;
  format: string;
  model: PlanModelInfo;
  config: {
    backend: string;
    kernel_pref: string;
    precision: string;
    alpha_policy: string;
    zero_copy_weights: boolean;
  };
  image: {
    width: number;
    height: number;
    out_width: number;
    out_height: number;
    effective_tile_px: number;
    tile_max_w: number;
    tile_max_h: number;
    budget_shrunk: boolean;
  };
  arena_total_bytes: number;
  weight_slab_bytes: number;
  total_vram_bytes: number;
  alias_offsets: number[];
  slots: PlanSlot[];
  tiles: PlanTile[];
  ops: PlanOp[];
}

export interface BloodsrBackendAttempt {
  backend: "webgpu" | "cpu";
  precision: BloodsrPrecision;
  /** Outcome of the Zone 2 driver_canary on this candidate ("skip" if the model has none). */
  canary: "pass" | "skip" | "fail";
  reason?: string;
}

export interface BloodsrUpscaleResult {
  data: Uint8Array;
  width: number;
  height: number;
  backend: "cpu" | "webgpu";
  precision: BloodsrPrecision;
  ms: number;
  /** Canary outcome on the backend that produced this output. */
  canary?: "pass" | "skip";
  /** Human-readable fallback notes (e.g. webgpu f16 canary mismatch -> f32 / CPU-WASM). */
  fallbacks?: string[];
  /** Resolved backend/precision label, e.g. "webgpu · f16" or "cpu-wasm · f32". */
  resolved?: string;
  /** Every backend/precision candidate tried for this upscale, in order. */
  attempts?: BloodsrBackendAttempt[];
  /** Initialization/setup time in ms (worker/model init + canary), when reported. */
  initMs?: number;
}

export interface BloodsrRgbaInput {
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
}
