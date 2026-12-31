// Loader/bridge for the pure Blood core compiled to wasm32-unknown-unknown
// (bsr_format + bsr_plan + bsr_cpu). All exports use flat pointers; refresh views
// after every call because memory.grow can replace the ArrayBuffer.

import type { BloodsrAlphaPolicy, BloodsrBackend, BloodsrKernelPref, BloodsrPrecision, DispatchPlan } from "./types";

const ERR_TEXT: Record<number, string> = {
  [-1]: "invalid .bsr model",
  [-2]: "invalid Zone 2 metadata",
  [-3]: "bad shape or dimensions",
  [-4]: "unsupported opcode or weight layout",
  [-5]: "VRAM budget cannot fit the model",
  [-6]: "plan arithmetic overflow",
  [-7]: "output buffer too small",
  [-8]: "CPU backend failed",
};

export class WasmCoreError extends Error {
  code: number;
  constructor(code: number, message?: string) {
    super(`${message ?? ERR_TEXT[code] ?? "WASM error"} (code ${code})`);
    this.name = "WasmCoreError";
    this.code = code;
  }
}

export interface WasmCoreOptions {
  wasmUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array;
}

export class WasmCore {
  private e: any;
  readonly module: WebAssembly.Module;

  private constructor(e: any, module: WebAssembly.Module) {
    this.e = e;
    this.module = module;
  }

  static async load(opts: WasmCoreOptions = {}): Promise<WasmCore> {
    let bytes: ArrayBuffer | Uint8Array;
    if (opts.wasmBytes) {
      bytes = opts.wasmBytes;
    } else {
      let url: string | URL;
      if (opts.wasmUrl) {
        url = opts.wasmUrl instanceof URL ? opts.wasmUrl : new URL(opts.wasmUrl, import.meta.url);
      } else {
        url = new URL("../wasm/bloodsr_core.wasm", import.meta.url);
      }
      const res = await fetch(url);
      if (!res.ok) throw new Error(`failed to fetch BloodSR core WASM: ${res.status} ${url}`);
      bytes = await res.arrayBuffer();
    }
    const mod = await WebAssembly.compile(bytes);
    const inst = await WebAssembly.instantiate(mod, {});
    const e: any = inst.exports;
    if (typeof e.__wasm_call_ctors === "function") e.__wasm_call_ctors();
    return new WasmCore(e, mod);
  }

  private alloc(size: number): number {
    const n = Math.max(1, size);
    const ptr = this.e.blood_alloc(n, 16) >>> 0;
    if (ptr === 0) throw new Error("WASM allocation failed");
    return ptr;
  }

  private free(ptr: number, size: number): void {
    if (ptr) this.e.blood_free(ptr, Math.max(1, size));
  }

  private writeBytes(data: Uint8Array): { ptr: number; size: number } {
    const ptr = this.alloc(data.byteLength);
    new Uint8Array(this.e.memory.buffer, ptr, data.byteLength).set(data);
    return { ptr, size: data.byteLength };
  }

  private callStringOut(fnName: string, prefix: any[]): string {
    const fn = this.e[fnName];
    let need = fn(...prefix, 0, 0) | 0;
    if (need < 0) throw new WasmCoreError(need);
    if (need === 0) return "";
    const outPtr = this.alloc(need);
    try {
      const got = fn(...prefix, outPtr, need) | 0;
      if (got < 0) throw new WasmCoreError(got);
      if (got > need) throw new Error(`${fnName}: result exceeded probe length`);
      const bytes = new Uint8Array(this.e.memory.buffer, outPtr, got).slice();
      return new TextDecoder().decode(bytes);
    } finally {
      this.free(outPtr, need);
    }
  }

  abiVersion(): number {
    return this.e.bsr_wasm_abi_version() >>> 0;
  }

  validate(model: Uint8Array): number {
    const { ptr, size } = this.writeBytes(model);
    try {
      return this.e.bsr_wasm_validate(ptr, size) | 0;
    } finally {
      this.free(ptr, size);
    }
  }

  modelMetadataRaw(model: Uint8Array): string {
    const { ptr, size } = this.writeBytes(model);
    try {
      return this.callStringOut("bsr_wasm_model_metadata", [ptr, size]);
    } finally {
      this.free(ptr, size);
    }
  }

  plan(
    model: Uint8Array,
    width: number,
    height: number,
    cfg: {
      backend: BloodsrBackend;
      kernel_pref: BloodsrKernelPref;
      precision: BloodsrPrecision;
      tile_size: number;
      vram_budget_bytes: number;
      zero_copy_weights: boolean;
      alpha_policy: BloodsrAlphaPolicy;
    }
  ): DispatchPlan {
    const { ptr, size } = this.writeBytes(model);
    try {
      const backend = { auto: 0, cpu: 1, vulkan: 2, webgpu: 3 }[cfg.backend] ?? 0;
      const kernel = { auto: 0, o4: 1, o4_shared: 2, o8: 3, winograd: 4 }[cfg.kernel_pref] ?? 0;
      const precision = cfg.precision === "f32" ? 1 : 0;
      const alpha = cfg.alpha_policy === "preserve" ? 1 : 0;
      const text = this.callStringOut("bsr_wasm_plan", [
        ptr,
        size,
        width >>> 0,
        height >>> 0,
        backend,
        kernel,
        precision,
        cfg.tile_size >>> 0,
        BigInt(Math.max(0, Math.floor(cfg.vram_budget_bytes))),
        cfg.zero_copy_weights ? 1 : 0,
        alpha,
      ]);
      return JSON.parse(text) as DispatchPlan;
    } finally {
      this.free(ptr, size);
    }
  }

  cpuUpscaleRgba8(
    model: Uint8Array,
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    alphaPolicy: BloodsrAlphaPolicy
  ): Uint8Array {
    const modelBuf = this.writeBytes(model);
    const inputBytes = rgba instanceof Uint8Array
      ? rgba
      : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
    const inBuf = this.writeBytes(inputBytes);
    let outPtr = 0;
    let need = 0;
    try {
      const alpha = alphaPolicy === "preserve" ? 1 : 0;
      const probe = this.e.bsr_wasm_cpu_upscale_rgba8(
        modelBuf.ptr, modelBuf.size, inBuf.ptr, inBuf.size,
        width >>> 0, height >>> 0, alpha, 0, 0
      ) | 0;
      if (probe < 0) throw new WasmCoreError(probe);
      need = probe;
      if (need === 0) return new Uint8Array(0);
      outPtr = this.alloc(need);
      const got = this.e.bsr_wasm_cpu_upscale_rgba8(
        modelBuf.ptr, modelBuf.size, inBuf.ptr, inBuf.size,
        width >>> 0, height >>> 0, alpha, outPtr, need
      ) | 0;
      if (got < 0) throw new WasmCoreError(got);
      if (got > need) throw new Error("CPU upscale exceeded output buffer");
      return new Uint8Array(this.e.memory.buffer, outPtr, got).slice();
    } finally {
      if (outPtr) this.free(outPtr, need);
      this.free(inBuf.ptr, inBuf.size);
      this.free(modelBuf.ptr, modelBuf.size);
    }
  }
}
