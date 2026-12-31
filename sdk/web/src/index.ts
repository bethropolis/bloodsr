// @bloodsr/web — tiny browser/WebWorker WebGPU runner for BloodSR .bsr models.

import { BloodsrCore } from "./engine";
import { WasmCore } from "./wasm";
import type {
  BloodsrConfig,
  BloodsrModelInfo,
  BloodsrProgressEvent,
  BloodsrRgbaInput,
  BloodsrUpscaleResult,
} from "./types";

export type {
  BloodsrAlphaPolicy,
  BloodsrBackend,
  BloodsrConfig,
  BloodsrKernelPref,
  BloodsrModelInfo,
  BloodsrPrecision,
  BloodsrProgressEvent,
  BloodsrRgbaInput,
  BloodsrUpscaleResult,
} from "./types";
export { BloodsrCore, WasmCoreError } from "./engine";
export { WasmCore };

export interface BloodsrOptions {
  /** Override module worker URL (defaults to ./worker.js beside this module). */
  workerUrl?: string | URL;
  /** Override core WASM URL (defaults to ../wasm/bloodsr_core.wasm). */
  wasmUrl?: string | URL;
  /** Default model URL used by loadModel() when called without an argument. */
  modelUrl?: string | URL;
  /** Optional preloaded core WASM bytes (transferred to worker). */
  wasmBytes?: ArrayBuffer | Uint8Array;
  /** Disable the Web Worker and run on the current thread (useful in tests/node). */
  useWorker?: boolean;
  /** Optional injected GPU object (Dawn/node tests); browser uses navigator.gpu. */
  gpu?: any;
  /** Force f32 fallback for testing when shader-f16 exists. */
  forceF32?: boolean;
}

interface Pending {
  resolve: (v: any) => void;
  reject: (e: any) => void;
  onProgress?: (ev: BloodsrProgressEvent) => void;
}

function copyBytes(input: ArrayBuffer | Uint8Array): Uint8Array {
  if (input instanceof Uint8Array) return input.slice();
  return new Uint8Array(input.slice(0));
}

function stripConfig(config?: BloodsrConfig): BloodsrConfig {
  const cfg: BloodsrConfig = { ...(config ?? {}) };
  delete cfg.progress;
  return cfg;
}

async function readModel(model: ArrayBuffer | Uint8Array | Blob | string | URL): Promise<Uint8Array> {
  if (model instanceof Uint8Array) return model.slice();
  if (model instanceof ArrayBuffer) return new Uint8Array(model.slice(0));
  if (model instanceof Blob) return new Uint8Array(await model.arrayBuffer());
  const url: URL = model instanceof URL ? model : new URL(model, import.meta.url);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`failed to fetch model: ${res.status} ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

function modelInfoFromRaw(rawText: string): BloodsrModelInfo {
  const raw = JSON.parse(rawText) as Record<string, unknown>;
  const str = (k: string) => typeof raw[k] === "string" ? raw[k] as string : "";
  return {
    model_name: str("model_name"),
    arch: str("arch"),
    mode: str("mode"),
    license: str("license"),
    creator_attribution: str("creator_attribution"),
    source_url: str("source_url"),
    source_pth_sha256: str("source_pth_sha256"),
    converter_version: str("converter_version"),
    raw,
  };
}

/**
 * Reads Zone 2 provenance metadata (license, creator_attribution, source_url) from a `.bsr`
 * model via the pure Blood `bsr_plan.get_model_metadata()` implementation (WASM export
 * `bsr_wasm_model_metadata`).
 */
export async function get_model_metadata(
  model?: ArrayBuffer | Uint8Array | Blob | string | URL,
  options: {
    wasmUrl?: string | URL;
    wasmBytes?: ArrayBuffer | Uint8Array;
    modelUrl?: string | URL;
  } = {},
): Promise<BloodsrModelInfo> {
  const target = model ?? options.modelUrl;
  if (target === undefined || target === null) {
    throw new Error("get_model_metadata() requires a model or options.modelUrl");
  }
  const bytes = await readModel(target);
  const wasm = await WasmCore.load(options);
  const rc = wasm.validate(bytes);
  if (rc < 0) throw new Error(`invalid .bsr model (code ${rc})`);
  return modelInfoFromRaw(wasm.modelMetadataRaw(bytes));
}

function hasOffscreenCanvas(): boolean {
  return typeof OffscreenCanvas !== "undefined";
}

export class Bloodsr {
  private options: BloodsrOptions;
  private worker: Worker | null = null;
  private core: BloodsrCore | null = null;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private modelBytes: Uint8Array | null = null;
  private info: BloodsrModelInfo | null = null;
  private lastInitMs = 0;

  constructor(options: BloodsrOptions = {}) {
    this.options = options;
  }

  static async create(options: BloodsrOptions = {}): Promise<Bloodsr> {
    return new Bloodsr(options);
  }

  get modelInfo(): BloodsrModelInfo | null {
    return this.info;
  }

  private useWorker(): boolean {
    if (this.options.useWorker === false) return false;
    if (this.options.useWorker === true) return true;
    return typeof Worker !== "undefined";
  }

  private send(type: string, payload: any, transfer: any[] = [], onProgress?: (ev: BloodsrProgressEvent) => void): Promise<any> {
    if (!this.worker) return Promise.reject(new Error("worker not started"));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      try {
        this.worker!.postMessage({ type, id, ...payload }, transfer);
      } catch (err) {
        this.pending.delete(id);
        reject(err);
      }
    });
  }

  private startWorker(): void {
    const workerUrl = this.options.workerUrl
      ? (this.options.workerUrl instanceof URL ? this.options.workerUrl : new URL(this.options.workerUrl, import.meta.url))
      : new URL("./worker.js", import.meta.url);
    this.worker = new Worker(workerUrl, { type: "module" });
    this.worker.onmessage = (ev: MessageEvent) => {
      const msg: any = ev.data;
      if (msg?.type === "progress") {
        const pend = this.pending.get(msg.id);
        pend?.onProgress?.(msg.event);
        return;
      }
      const pend = this.pending.get(msg.id);
      if (!pend) return;
      this.pending.delete(msg.id);
      if (msg.type === "error") pend.reject(new Error(msg.message ?? "worker error"));
      else if (msg.type === "initResult") pend.resolve(msg.value);
      else if (msg.type === "result" || msg.type === "bitmapResult") pend.resolve(msg.result);
      else if (msg.type === "disposed") pend.resolve(undefined);
      else pend.resolve(msg);
    };
    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || "worker crashed");
      for (const [, p] of this.pending) p.reject(err);
      this.pending.clear();
    };
  }

  private initWorker(
    modelBytes: Uint8Array,
  ): Promise<{ info: BloodsrModelInfo; initMs: number }> {
    if (!this.worker) this.startWorker();
    const payload: any = {
      model: modelBytes.buffer.slice(
        modelBytes.byteOffset,
        modelBytes.byteOffset + modelBytes.byteLength,
      ),
      wasmUrl: this.options.wasmUrl ? String(this.options.wasmUrl) : undefined,
      forceF32: this.options.forceF32 ?? false,
    };
    const transfer: any[] = [payload.model];
    if (this.options.wasmBytes) {
      const wasmCopy = copyBytes(this.options.wasmBytes);
      payload.wasmBytes = wasmCopy.buffer;
      transfer.push(wasmCopy.buffer);
    }
    return this.send("init", payload, transfer).then((value: any) => ({
      info: value.info as BloodsrModelInfo,
      initMs: Number(value.init_ms) || 0,
    }));
  }

  /**
   * Load and validate a `.bsr` model (bytes, Blob, URL, or path string).
   * When called without a model, uses the `modelUrl` option from Bloodsr.create().
   */
  async loadModel(
    model?: ArrayBuffer | Uint8Array | Blob | string | URL,
  ): Promise<BloodsrModelInfo> {
    const target = model ?? this.options.modelUrl;
    if (target === undefined || target === null) {
      throw new Error("loadModel() requires a model or a modelUrl option");
    }
    const bytes = await readModel(target);
    this.modelBytes = bytes;
    if (this.useWorker()) {
      const loaded = await this.initWorker(bytes);
      this.info = loaded.info;
      this.lastInitMs = loaded.initMs;
      return this.info;
    }
    const t0 = performance.now();
    const core = await BloodsrCore.create({
      wasmUrl: this.options.wasmUrl,
      wasmBytes: this.options.wasmBytes,
      gpu: this.options.gpu,
      forceF32: this.options.forceF32,
    });
    if (this.core) this.core.dispose();
    this.core = core;
    const rc = core.validateModel(bytes);
    if (rc < 0) throw new Error(`invalid .bsr model (code ${rc})`);
    this.info = core.modelInfo(bytes);
    this.lastInitMs = performance.now() - t0;
    return this.info;
  }

  private requireModel(): Uint8Array {
    if (!this.modelBytes) throw new Error("loadModel() must be called first");
    return this.modelBytes;
  }

  /**
   * Cancels any in-flight work. In worker mode this calls worker.terminate() and rejects
   * pending promises with a "cancelled" error. The loaded model bytes are kept in memory, so
   * the next upscaleRGBA() lazily re-creates the worker and re-initializes the model.
   */
  cancel(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    if (this.core) {
      this.core.dispose();
      this.core = null;
    }
    const err = new Error("cancelled");
    err.name = "BloodsrCancelledError";
    for (const [, pending] of this.pending) pending.reject(err);
    this.pending.clear();
    this.lastInitMs = 0;
  }

  private async ensureWorker(): Promise<void> {
    if (!this.worker) {
      const loaded = await this.initWorker(this.requireModel());
      this.lastInitMs = loaded.initMs;
    }
  }

  private async ensureCore(): Promise<BloodsrCore> {
    if (!this.core) {
      this.core = await BloodsrCore.create({
        wasmUrl: this.options.wasmUrl,
        wasmBytes: this.options.wasmBytes,
        gpu: this.options.gpu,
        forceF32: this.options.forceF32,
      });
    }
    return this.core;
  }

  async upscaleRGBA(
    data: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    config: BloodsrConfig = {},
  ): Promise<BloodsrUpscaleResult> {
    const model = this.requireModel();
    if (this.useWorker()) {
      await this.ensureWorker();
      const bytes = data instanceof Uint8Array ? data.slice() : new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
      const payload = {
        input: bytes.buffer,
        width,
        height,
        config: stripConfig(config),
      };
      const res = await this.send("upscale", payload, [payload.input], config.progress);
      const out: BloodsrUpscaleResult = {
        data: new Uint8Array(res.data),
        width: res.width,
        height: res.height,
        backend: res.backend,
        precision: res.precision,
        ms: res.ms,
      };
      if (res.canary !== undefined) out.canary = res.canary;
      if (res.fallbacks !== undefined) out.fallbacks = res.fallbacks;
      if (res.resolved !== undefined) out.resolved = res.resolved;
      if (res.attempts !== undefined) out.attempts = res.attempts;
      if (res.initMs !== undefined) out.initMs = res.initMs;
      return out;
    }
    const core = await this.ensureCore();
    const res = await core.upscale(model, data, width, height, config);
    const initMs = this.lastInitMs + (res.initMs ?? 0);
    this.lastInitMs = 0;
    return { ...res, initMs };
  }

  async upscaleImageBitmap(bitmap: ImageBitmap, config: BloodsrConfig = {}): Promise<{
    bitmap: ImageBitmap;
    width: number;
    height: number;
    backend: "cpu" | "webgpu";
    precision: "f16" | "f32";
    ms: number;
    canary?: "pass" | "skip";
    fallbacks?: string[];
    resolved?: string;
    attempts?: any[];
    initMs?: number;
  }> {
    this.requireModel();
    if (this.useWorker()) {
      await this.ensureWorker();
      const res = await this.send(
        "upscaleBitmap",
        { bitmap, config: stripConfig(config) },
        [bitmap],
        config.progress,
      );
      return res;
    }
    if (!hasOffscreenCanvas()) {
      throw new Error("OffscreenCanvas is unavailable; use upscaleRGBA() with raw RGBA bytes");
    }
    const inW = bitmap.width;
    const inH = bitmap.height;
    const inCanvas = new OffscreenCanvas(inW, inH);
    const inCtx: any = inCanvas.getContext("2d", { willReadFrequently: true });
    if (!inCtx) throw new Error("OffscreenCanvas 2D context unavailable");
    inCtx.drawImage(bitmap, 0, 0);
    if (typeof bitmap.close === "function") bitmap.close();
    const img = inCtx.getImageData(0, 0, inW, inH);
    const res = await this.upscaleRGBA(new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength), inW, inH, config);
    const outCanvas = new OffscreenCanvas(res.width, res.height);
    const outCtx: any = outCanvas.getContext("2d");
    if (!outCtx) throw new Error("OffscreenCanvas 2D context unavailable for output");
    outCtx.putImageData(
      new ImageData(new Uint8ClampedArray(res.data), res.width, res.height),
      0,
      0,
    );
    const outBitmap = outCanvas.transferToImageBitmap();
    return {
      bitmap: outBitmap,
      width: res.width,
      height: res.height,
      backend: res.backend,
      precision: res.precision,
      ms: res.ms,
      canary: res.canary,
      fallbacks: res.fallbacks,
      resolved: res.resolved,
      attempts: res.attempts,
      initMs: res.initMs,
    };
  }

  async upscale(
    input: ImageBitmap | ImageData | BloodsrRgbaInput,
    config: BloodsrConfig = {},
  ): Promise<
    | {
        bitmap: ImageBitmap;
        width: number;
        height: number;
        backend: "cpu" | "webgpu";
        precision: "f16" | "f32";
        ms: number;
        canary?: "pass" | "skip";
        fallbacks?: string[];
        resolved?: string;
        attempts?: any[];
        initMs?: number;
      }
    | BloodsrUpscaleResult
  > {
    if (typeof ImageBitmap !== "undefined" && input instanceof ImageBitmap) {
      return await this.upscaleImageBitmap(input, config);
    }
    const rgba = input as BloodsrRgbaInput;
    if (!rgba || !rgba.data) throw new Error("unsupported input: expected ImageBitmap, ImageData, or {data,width,height}");
    return await this.upscaleRGBA(rgba.data, rgba.width, rgba.height, config);
  }

  async dispose(): Promise<void> {
    if (this.worker) {
      try { await this.send("dispose", {}, []); } catch { /* ignore */ }
      this.worker.terminate();
      this.worker = null;
    }
    if (this.core) {
      this.core.dispose();
      this.core = null;
    }
    this.pending.clear();
    this.modelBytes = null;
    this.info = null;
  }
}

export default Bloodsr;

export * from "./bsr_format";
