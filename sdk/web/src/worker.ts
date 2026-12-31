// Module Web Worker hosting BloodSR (WebGPU when available, CPU-WASM fallback otherwise).

import { BloodsrCore } from "./engine";
import type { BloodsrConfig, BloodsrProgressEvent } from "./types";

const scope: any = globalThis;
let core: BloodsrCore | null = null;
let model: Uint8Array | null = null;
let lastInitMs = 0;

function post(msg: any, transfer: any[] = []): void {
  scope.postMessage(msg, transfer);
}

function toU8(input: any): Uint8Array {
  if (input instanceof Uint8Array) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  throw new Error("expected ArrayBuffer or Uint8Array");
}

function configWithProgress(id: number, raw: BloodsrConfig | undefined): BloodsrConfig {
  return {
    ...(raw ?? {}),
    progress: (ev: BloodsrProgressEvent) => {
      post({ type: "progress", id, event: ev });
    },
  };
}

async function handleInit(data: any): Promise<any> {
  const t0 = performance.now();
  if (core) core.dispose();
  const opts: any = { wasmUrl: data.wasmUrl, forceF32: data.forceF32 };
  if (data.wasmBytes) opts.wasmBytes = toU8(data.wasmBytes);
  core = await BloodsrCore.create(opts);
  model = toU8(data.model);
  const rc = core.validateModel(model);
  if (rc < 0) throw new Error(`invalid .bsr model (code ${rc})`);
  const info = core.modelInfo(model);
  lastInitMs = performance.now() - t0;
  return { info, abi_version: core.wasm.abiVersion(), init_ms: lastInitMs };
}

async function handleUpscale(data: any): Promise<{ response: any; transfer: any[] }> {
  if (!core || !model) throw new Error("worker not initialized: load a model first");
  const input = toU8(data.input);
  const result = await core.upscale(
    model,
    input,
    data.width,
    data.height,
    configWithProgress(data.id, data.config),
  );
  const outBuffer = result.data.buffer.slice(result.data.byteOffset, result.data.byteOffset + result.data.byteLength);
  const initMs = lastInitMs + (result.initMs ?? 0);
  lastInitMs = 0;
  return {
    response: {
      type: "result",
      id: data.id,
      result: {
        data: outBuffer,
        width: result.width,
        height: result.height,
        backend: result.backend,
        precision: result.precision,
        ms: result.ms,
        initMs,
        canary: result.canary,
        fallbacks: result.fallbacks,
        resolved: result.resolved,
        attempts: result.attempts,
      },
    },
    transfer: [outBuffer],
  };
}

async function handleBitmap(data: any): Promise<{ response: any; transfer: any[] }> {
  if (!core || !model) throw new Error("worker not initialized: load a model first");
  const bitmap = data.bitmap;
  const inW = bitmap.width;
  const inH = bitmap.height;
  const inCanvas = new OffscreenCanvas(inW, inH);
  const inCtx: any = inCanvas.getContext("2d", { willReadFrequently: true });
  if (!inCtx) throw new Error("OffscreenCanvas 2D context unavailable");
  inCtx.drawImage(bitmap, 0, 0);
  if (typeof bitmap.close === "function") bitmap.close();
  const img = inCtx.getImageData(0, 0, inW, inH);
  const result = await core.upscale(
    model,
    new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength),
    inW,
    inH,
    configWithProgress(data.id, data.config),
  );
  const outCanvas = new OffscreenCanvas(result.width, result.height);
  const outCtx: any = outCanvas.getContext("2d");
  if (!outCtx) throw new Error("OffscreenCanvas 2D context unavailable for output");
  outCtx.putImageData(
    new ImageData(new Uint8ClampedArray(result.data), result.width, result.height),
    0,
    0,
  );
  const outBitmap = outCanvas.transferToImageBitmap();
  const initMs = lastInitMs + (result.initMs ?? 0);
  lastInitMs = 0;
  return {
    response: {
      type: "bitmapResult",
      id: data.id,
      result: {
        bitmap: outBitmap,
        width: result.width,
        height: result.height,
        backend: result.backend,
        precision: result.precision,
        ms: result.ms,
        initMs,
        canary: result.canary,
        fallbacks: result.fallbacks,
        resolved: result.resolved,
        attempts: result.attempts,
      },
    },
    transfer: [outBitmap],
  };
}

scope.onmessage = async (ev: any) => {
  const data = ev.data;
  const id = data?.id;
  try {
    if (data?.type === "init") {
      const value = await handleInit(data);
      post({ type: "initResult", id, value });
    } else if (data?.type === "upscale") {
      const { response, transfer } = await handleUpscale(data);
      post(response, transfer);
    } else if (data?.type === "upscaleBitmap") {
      const { response, transfer } = await handleBitmap(data);
      post(response, transfer);
    } else if (data?.type === "dispose") {
      if (core) core.dispose();
      core = null;
      model = null;
      lastInitMs = 0;
      post({ type: "disposed", id });
    } else {
      throw new Error(`unknown worker message type: ${data?.type}`);
    }
  } catch (err: any) {
    post({ type: "error", id, message: err?.message ? String(err.message) : String(err) });
  }
};
