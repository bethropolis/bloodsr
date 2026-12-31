// Backend-selecting BloodSR core shared by the worker and direct/node runner.
//
// The Zone 2 `driver_canary` gates every backend candidate on initialization:
//   webgpu f16 -> webgpu f32 -> cpu-wasm (each must pass the embedded 8x8 canary).
// The resolved backend/precision and any fallback notes are returned with the result.

import { WasmCore, WasmCoreError, type WasmCoreOptions } from "./wasm";
import { WebGpuSession } from "./gpu";
import { evaluateCanary, parseDriverCanary, type DriverCanary } from "./canary";
import type {
  BloodsrAlphaPolicy,
  BloodsrBackend,
  BloodsrBackendAttempt,
  BloodsrConfig,
  BloodsrKernelPref,
  BloodsrModelInfo,
  BloodsrPrecision,
  BloodsrProgressEvent,
  BloodsrUpscaleResult,
  DispatchPlan,
} from "./types";

export interface BloodsrCoreOptions extends WasmCoreOptions {
  /** Optional injected GPU object (mainly for Dawn/node tests). */
  gpu?: any;
  /** Force f32 fallback even when shader-f16 is available (tests). */
  forceF32?: boolean;
}

interface NormalizedConfig {
  backend: BloodsrBackend;
  kernel_pref: BloodsrKernelPref;
  precision: BloodsrPrecision;
  tile_size: number;
  vram_budget_bytes: number;
  zero_copy_weights: boolean;
  alpha_policy: BloodsrAlphaPolicy;
  progress?: (ev: BloodsrProgressEvent) => void;
}

interface CanaryOutcome {
  status: "pass" | "skip" | "fail";
  maeLsb?: number;
  maxAbsLsb?: number;
  reason?: string;
}

interface BackendCandidate {
  backend: "webgpu" | "cpu";
  precision: BloodsrPrecision;
}

export const NO_WEBGPU_ADAPTER_MESSAGE =
  "No WebGPU adapter \u2014 select CPU-WASM manually for slow scalar fallback";

function normalizeConfig(config: BloodsrConfig = {}): NormalizedConfig {
  return {
    backend: config.backend ?? "auto",
    kernel_pref: config.kernel_pref ?? "auto",
    precision: config.precision ?? "f16",
    tile_size: config.tile_size ?? 0,
    vram_budget_bytes: config.vram_budget_bytes ?? 0,
    zero_copy_weights: config.zero_copy_weights ?? false,
    alpha_policy: config.alpha_policy ?? "opaque",
    progress: config.progress,
  };
}

function fnv1a(bytes: Uint8Array): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return `${bytes.length}:${(h >>> 0).toString(16)}`;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function resolvedLabel(backend: "webgpu" | "cpu", precision: BloodsrPrecision): string {
  return `${backend === "webgpu" ? "webgpu" : "cpu-wasm"} \u00b7 ${precision}`;
}

function toAttempt(candidate: BackendCandidate, outcome: CanaryOutcome): BloodsrBackendAttempt {
  const attempt: BloodsrBackendAttempt = {
    backend: candidate.backend,
    precision: candidate.precision,
    canary: outcome.status,
  };
  if (outcome.reason) attempt.reason = outcome.reason;
  return attempt;
}

export class BloodsrCore {
  readonly wasm: WasmCore;
  private gpuOverride: any;
  private forceF32: boolean;
  private devicePromise: Promise<{ device: any; hasF16: boolean; adapterInfo: any }> | null = null;
  private session: WebGpuSession | null = null;
  private sessionPrecision: BloodsrPrecision | null = null;
  private sessionModelKey = "";
  private modelRef: Uint8Array | null = null;
  private modelKeyComputed = "";

  // Zone 2 driver canary state (cached per loaded model / candidate).
  private canaryModelKey = "";
  private canaryParsed: DriverCanary | null = null;
  private canaryOutcomes = new Map<string, CanaryOutcome>();

  private constructor(wasm: WasmCore, opts: BloodsrCoreOptions) {
    this.wasm = wasm;
    this.gpuOverride = opts.gpu;
    this.forceF32 = !!opts.forceF32;
  }

  static async create(opts: BloodsrCoreOptions = {}): Promise<BloodsrCore> {
    const wasm = await WasmCore.load(opts);
    return new BloodsrCore(wasm, opts);
  }

  private getGpuObject(): any {
    if (this.gpuOverride) return this.gpuOverride;
    const nav: any = (globalThis as any).navigator;
    return nav?.gpu;
  }

  private async getGpu(): Promise<{ device: any; hasF16: boolean; adapterInfo: any }> {
    if (this.devicePromise) return this.devicePromise;
    const gpu = this.getGpuObject();
    if (!gpu) throw new Error("WebGPU is unavailable (navigator.gpu missing)");
    this.devicePromise = (async () => {
      let adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) adapter = await gpu.requestAdapter();
      if (!adapter) throw new Error("No WebGPU adapter available");
      const adapterHasF16 = !!adapter.features?.has?.("shader-f16");
      const wantF16 = !this.forceF32 && adapterHasF16;
      const requiredFeatures = wantF16 ? ["shader-f16"] : [];
      const device = await adapter.requestDevice({ requiredFeatures });
      const hasF16 = wantF16 && !!device.features?.has?.("shader-f16");
      let adapterInfo: any = {};
      try {
        const info = adapter.info;
        adapterInfo = {
          vendor: info?.vendor ?? "",
          architecture: info?.architecture ?? "",
          device: info?.device ?? "",
          description: info?.description ?? "",
        };
      } catch { /* optional */ }
      return { device, hasF16, adapterInfo };
    })();
    try {
      return await this.devicePromise;
    } catch (err) {
      this.devicePromise = null;
      throw err;
    }
  }

  validateModel(model: Uint8Array): number {
    return this.wasm.validate(model);
  }

  modelInfo(model: Uint8Array): BloodsrModelInfo {
    const rawText = this.wasm.modelMetadataRaw(model);
    const raw = JSON.parse(rawText) as Record<string, any>;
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

  private modelKey(model: Uint8Array): string {
    if (this.modelRef === model) return this.modelKeyComputed;
    this.modelRef = model;
    this.modelKeyComputed = fnv1a(model);
    return this.modelKeyComputed;
  }

  private getDriverCanary(model: Uint8Array, modelKey: string): DriverCanary | null {
    if (this.canaryModelKey === modelKey) return this.canaryParsed;
    const raw = this.modelInfo(model).raw as Record<string, unknown>;
    const parsed = parseDriverCanary(raw["driver_canary"]);
    this.canaryModelKey = modelKey;
    this.canaryParsed = parsed;
    this.canaryOutcomes.clear();
    return parsed;
  }

  private async ensureCanary(
    model: Uint8Array,
    modelKey: string,
    canary: DriverCanary | null,
    candidate: BackendCandidate,
  ): Promise<CanaryOutcome> {
    if (!canary) return { status: "skip" };
    const key = `${modelKey}:${candidate.backend}:${candidate.precision}`;
    const cached = this.canaryOutcomes.get(key);
    if (cached) return cached;

    let outcome: CanaryOutcome;
    try {
      let actual: Uint8Array;
      if (candidate.backend === "cpu") {
        actual = this.wasm.cpuUpscaleRgba8(
          model,
          canary.inputRgba8,
          canary.inputWidth,
          canary.inputHeight,
          "opaque",
        );
      } else {
        const canaryCfg: NormalizedConfig = {
          backend: "webgpu",
          kernel_pref: "auto",
          precision: candidate.precision,
          tile_size: 0,
          vram_budget_bytes: 0,
          zero_copy_weights: false,
          alpha_policy: "opaque",
          progress: undefined,
        };
        const res = await this.runWebGpu(
          model,
          modelKey,
          canary.inputRgba8,
          canary.inputWidth,
          canary.inputHeight,
          canaryCfg,
          candidate.precision,
          undefined,
        );
        actual = res.data;
      }
      const ev = evaluateCanary(actual, canary);
      if (ev.ok) {
        outcome = { status: "pass", maeLsb: ev.maeLsb, maxAbsLsb: ev.maxAbsLsb };
      } else {
        outcome = {
          status: "fail",
          maeLsb: ev.maeLsb,
          maxAbsLsb: ev.maxAbsLsb,
          reason:
            `canary mismatch (mae ${ev.maeLsb.toFixed(3)} lsb, max ${ev.maxAbsLsb} lsb; ` +
            `limits ${canary.maxMaeLsb}/${canary.maxAbsLsb})`,
        };
      }
    } catch (err) {
      outcome = { status: "fail", reason: `canary error: ${errorMessage(err)}` };
    }
    this.canaryOutcomes.set(key, outcome);
    return outcome;
  }

  private disposeSession(): void {
    if (this.session) {
      this.session.dispose();
      this.session = null;
    }
    this.sessionPrecision = null;
    this.sessionModelKey = "";
  }

  private cpuUpscale(
    model: Uint8Array,
    input: Uint8Array,
    width: number,
    height: number,
    cfg: NormalizedConfig,
  ): BloodsrUpscaleResult {
    const t0 = performance.now();
    cfg.progress?.({ stage: "plan", done: 0, total: 1, tileIndex: 0, opIndex: 0, opTotal: 0 });
    cfg.progress?.({ stage: "plan", done: 1, total: 1, tileIndex: 0, opIndex: 0, opTotal: 0 });
    const data = this.wasm.cpuUpscaleRgba8(model, input, width, height, cfg.alpha_policy);
    // Decode output dimensions from length as a sanity check (scale is 2 in v1).
    const outW = width * 2;
    const outH = height * 2;
    if (data.byteLength !== outW * outH * 4) {
      throw new Error(`CPU backend returned ${data.byteLength} bytes, expected ${outW * outH * 4}`);
    }
    cfg.progress?.({ stage: "tile", done: 1, total: 1, tileIndex: 0, opIndex: 0, opTotal: 0 });
    cfg.progress?.({ stage: "done", done: 1, total: 1, tileIndex: 0, opIndex: 0, opTotal: 0 });
    return {
      data,
      width: outW,
      height: outH,
      backend: "cpu",
      precision: "f32",
      ms: performance.now() - t0,
    };
  }

  private async runWebGpu(
    model: Uint8Array,
    modelKey: string,
    input: Uint8Array,
    width: number,
    height: number,
    cfg: NormalizedConfig,
    precision: BloodsrPrecision,
    progress?: (ev: BloodsrProgressEvent) => void,
  ): Promise<BloodsrUpscaleResult> {
    const gpu = await this.getGpu();
    if (
      !this.session ||
      this.sessionPrecision !== precision ||
      this.sessionModelKey !== modelKey
    ) {
      this.disposeSession();
      this.session = new WebGpuSession(gpu.device, this.wasm, model, precision);
      this.sessionPrecision = precision;
      this.sessionModelKey = modelKey;
    }
    const planFactory = (tileHint: number): DispatchPlan => {
      return this.wasm.plan(model, width, height, {
        backend: "webgpu",
        kernel_pref: cfg.kernel_pref,
        precision,
        tile_size: tileHint >>> 0,
        vram_budget_bytes: cfg.vram_budget_bytes,
        zero_copy_weights: cfg.zero_copy_weights,
        alpha_policy: cfg.alpha_policy,
      });
    };
    return await this.session.upscale(
      input,
      width,
      height,
      { ...cfg, precision, backend: "webgpu" },
      planFactory,
      progress,
    );
  }

  async upscale(
    model: Uint8Array,
    input: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    config: BloodsrConfig = {},
  ): Promise<BloodsrUpscaleResult> {
    if (!(width > 0) || !(height > 0)) throw new Error("width and height must be positive");
    const inputBytes = input instanceof Uint8Array
      ? input
      : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    if (inputBytes.byteLength < width * height * 4) {
      throw new Error(`input RGBA too small: ${inputBytes.byteLength} < ${width * height * 4}`);
    }
    const cfg = normalizeConfig(config);
    if (cfg.backend === "vulkan") {
      throw new Error("Vulkan backend is native-only; use 'auto', 'webgpu', or 'cpu' on the web");
    }

    const modelKey = this.modelKey(model);
    const canary = this.getDriverCanary(model, modelKey);
    const attempts: BloodsrBackendAttempt[] = [];
    const fallbacks: string[] = [];
    const setupStart = performance.now();

    if (cfg.backend === "cpu") {
      const candidate: BackendCandidate = { backend: "cpu", precision: "f32" };
      const outcome = await this.ensureCanary(model, modelKey, canary, candidate);
      attempts.push(toAttempt(candidate, outcome));
      if (outcome.status === "fail") {
        throw new Error(`cpu-wasm \u00b7 f32 failed the Zone 2 driver canary: ${outcome.reason ?? "unknown"}`);
      }
      const initMs = performance.now() - setupStart;
      const res = this.cpuUpscale(model, inputBytes, width, height, cfg);
      return {
        ...res,
        canary: outcome.status,
        fallbacks,
        resolved: resolvedLabel("cpu", "f32"),
        attempts,
        initMs,
      };
    }

    // Build WebGPU candidates: f16 (when requested and available), then f32.
    let gpu: { device: any; hasF16: boolean; adapterInfo: any } | null = null;
    try {
      gpu = await this.getGpu();
    } catch {
      gpu = null;
    }

    if (!gpu) {
      // Fail fast instead of silently starting the multi-minute scalar CPU oracle.
      throw new Error(NO_WEBGPU_ADAPTER_MESSAGE);
    }

    const gpuCandidates: BloodsrPrecision[] = [];
    if (cfg.precision === "f16" && gpu.hasF16 && !this.forceF32) {
      gpuCandidates.push("f16", "f32");
    } else {
      if (cfg.precision === "f16") {
        fallbacks.push(
          `webgpu \u00b7 f16 skipped (${this.forceF32 ? "forced f32" : "shader-f16 unavailable"})`,
        );
      }
      gpuCandidates.push("f32");
    }

    for (const precision of gpuCandidates) {
      const candidate: BackendCandidate = { backend: "webgpu", precision };
      const outcome = await this.ensureCanary(model, modelKey, canary, candidate);
      attempts.push(toAttempt(candidate, outcome));
      if (outcome.status === "fail") {
        fallbacks.push(
          `${resolvedLabel("webgpu", precision)} failed: ${outcome.reason ?? "driver canary failed"}`,
        );
        this.disposeSession();
        continue;
      }
      const initMs = performance.now() - setupStart;
      const res = await this.runWebGpu(
        model,
        modelKey,
        inputBytes,
        width,
        height,
        cfg,
        precision,
        cfg.progress,
      );
      return {
        ...res,
        canary: outcome.status,
        fallbacks,
        resolved: resolvedLabel("webgpu", precision),
        attempts,
        initMs,
      };
    }

    // Final fallback: CPU-WASM oracle, also gated by the Zone 2 driver canary.
    const cpuCandidate: BackendCandidate = { backend: "cpu", precision: "f32" };
    const cpuOutcome = await this.ensureCanary(model, modelKey, canary, cpuCandidate);
    attempts.push(toAttempt(cpuCandidate, cpuOutcome));
    if (cpuOutcome.status === "fail") {
      const detail = attempts
        .map((a) => {
          const label = resolvedLabel(a.backend, a.precision);
          return `${label}: ${a.canary}${a.reason ? " (" + a.reason + ")" : ""}`;
        })
        .join("; ");
      throw new Error(`no backend passed the Zone 2 driver canary: ${detail}`);
    }
    const initMs = performance.now() - setupStart;
    const res = this.cpuUpscale(model, inputBytes, width, height, cfg);
    return {
      ...res,
      canary: cpuOutcome.status,
      fallbacks,
      resolved: resolvedLabel("cpu", "f32"),
      attempts,
      initMs,
    };
  }

  dispose(): void {
    this.disposeSession();
    this.devicePromise = null;
    this.canaryModelKey = "";
    this.canaryParsed = null;
    this.canaryOutcomes.clear();
  }
}

export { WasmCoreError };
