// WebGPU compute backend: explicit @group(0) storage-buffer bindings (<= 8), 256-byte
// uniform offset stride, WGSL override constants per pipeline variant, FP16 storage with
// automatic FP32 fallback. Weight uploads use the contiguous .bsr v1 sub-slabs:
//   F16_WEIGHTS  [0, f16_weights_size)             -> weights buffer (widened 1:1 to f32)
//   F32_PARAMS   [f16_weights_size, +f32_params_size) -> consts buffer (raw f32)
// When shader-f16 is unavailable only F16_WEIGHTS is widened to vec4<f32> in one pass.

import { getShaderSource } from "./shaders_generated";
import { BufferPool, alignUp256, type PooledBuffer } from "./pool";
import type { BloodsrAlphaPolicy, BloodsrConfig, BloodsrPrecision, BloodsrProgressEvent, BloodsrUpscaleResult, DispatchPlan, PlanOp, PlanTile } from "./types";

const SUPPORTED_SHADERS = new Set([
  "input_preprocess",
  "conv3x3_o4",
  "conv3x3_o8",
  "conv1x1",
  "tail_pixshuffle2x",
  "dwconv_partial",
  "simple_gate",
]);

function u32(v: number): number {
  if (v < 0) return 0xFFFFFFFF;
  if (v > 0xFFFFFFFE) throw new Error(`offset does not fit u32: ${v}`);
  return v >>> 0;
}

function halfToFloat(h: number): number {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >> 10) & 0x1F;
  const frac = h & 0x03FF;
  if (exp === 0) {
    if (frac === 0) return sign * 0;
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

interface ParamsRecord {
  width: number;
  height: number;
}

// One-pass widening of the F16_WEIGHTS sub-slab: each 8-byte f16vec4 block becomes one
// 16-byte vec4<f32> at the same block index, so WGSL weight addressing is unchanged.
function widenF16SubSlab(src: Uint8Array): Float32Array {
  const count = Math.floor(src.byteLength / 2);
  const out = new Float32Array(count);
  const F16: any = (globalThis as any).Float16Array;
  if (typeof F16 === "function" && (src.byteOffset & 1) === 0) {
    const view = new F16(src.buffer, src.byteOffset, count);
    for (let i = 0; i < count; i++) out[i] = view[i];
    return out;
  }
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
  for (let i = 0; i < count; i++) out[i] = halfToFloat(dv.getUint16(i * 2, true));
  return out;
}

export class WebGpuSession {
  readonly device: any;
  private wasm: any;
  private modelBytes: Uint8Array;
  private precision: BloodsrPrecision;
  private hasF16: boolean;
  private pool = new BufferPool();

  private bgl: any;
  private pipelineLayout: any;
  private bindGroup: any = null;
  private bindGroupDirty = true;

  private weightsBuf: PooledBuffer | null = null;
  private constsBuf: PooledBuffer | null = null;
  private arenaBuf: PooledBuffer | null = null;
  private rawInBuf: PooledBuffer | null = null;
  private rawOutBuf: PooledBuffer | null = null;
  private paramsBuf: PooledBuffer | null = null;
  private modelKey = "";

  private modules = new Map<string, any>();
  private pipelines = new Map<string, Promise<any>>();

  constructor(device: any, wasm: any, modelBytes: Uint8Array, precision: BloodsrPrecision) {
    this.device = device;
    this.wasm = wasm;
    this.modelBytes = modelBytes;
    this.precision = precision;
    this.hasF16 = precision === "f16";
    this.bgl = device.createBindGroupLayout({
      label: "bloodsr-bgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 64 } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({
      label: "bloodsr-pipeline-layout",
      bindGroupLayouts: [this.bgl],
    });
  }

  private assertPlanSupported(plan: DispatchPlan): void {
    if (plan.config.precision !== this.precision) {
      throw new Error(`plan precision ${plan.config.precision} != session precision ${this.precision}`);
    }
    for (const op of plan.ops) {
      if (!SUPPORTED_SHADERS.has(op.shader)) {
        throw new Error(`WebGPU backend does not implement shader '${op.shader}' (supported: input_preprocess, conv3x3_o4, conv3x3_o8, conv1x1, tail_pixshuffle2x, dwconv_partial, simple_gate)`);
      }
      const maxDim = this.device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
      if (op.gx > maxDim || op.gy > maxDim || op.gz > maxDim) {
        throw new Error(`dispatch grid ${op.gx}x${op.gy}x${op.gz} exceeds device limit ${maxDim}`);
      }
    }
  }

  private ensureWeightBuffers(plan: DispatchPlan): void {
    const model = plan.model;
    const f16Size = model.f16_weights_size;
    const f32Size = model.f32_params_size;
    const key = `${this.precision}:${model.weight_slab_offset}:${model.weight_slab_size}:${f16Size}:${f32Size}`;
    if (this.weightsBuf && this.constsBuf && this.modelKey === key) return;

    this.disposeModelBuffers();
    const device = this.device;
    const slabOffset = model.weight_slab_offset;
    const slabSize = model.weight_slab_size;
    if (slabOffset + slabSize > this.modelBytes.byteLength) {
      throw new Error("model weight slab exceeds file bounds");
    }
    if (f16Size + f32Size > slabSize) {
      throw new Error("model F16_WEIGHTS / F32_PARAMS sub-slabs exceed the weight slab");
    }
    const f16Slab = this.modelBytes.subarray(slabOffset, slabOffset + f16Size);
    const f32Slab = this.modelBytes.subarray(
      slabOffset + f16Size,
      slabOffset + f16Size + f32Size,
    );

    // F32_PARAMS (biases, PReLU slopes, SPAN normalization) are read through `consts`.
    const consts = this.pool.acquire(
      device,
      Math.max(4, f32Size),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      "consts-f32",
    );
    if (f32Size > 0) device.queue.writeBuffer(consts.buffer, 0, f32Slab);

    // F16_WEIGHTS are read through `weights`; only this sub-slab is widened for f32.
    let weights: PooledBuffer;
    if (this.hasF16) {
      weights = this.pool.acquire(
        device,
        Math.max(8, f16Size),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        "weights-f16",
      );
      device.queue.writeBuffer(weights.buffer, 0, f16Slab);
    } else {
      const widened = widenF16SubSlab(f16Slab);
      weights = this.pool.acquire(
        device,
        Math.max(16, widened.byteLength),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        "weights-f32",
      );
      device.queue.writeBuffer(weights.buffer, 0, widened);
    }
    this.weightsBuf = weights;
    this.constsBuf = consts;
    this.modelKey = key;
    this.bindGroupDirty = true;
  }

  private ensureWorkingBuffers(plan: DispatchPlan): void {
    const device = this.device;
    const arenaNeed = Math.max(256, plan.arena_total_bytes);
    const rawInNeed = Math.max(4, plan.image.tile_max_w * plan.image.tile_max_h * 4);
    const rawOutW = plan.image.tile_max_w * 2;
    const rawOutH = plan.image.tile_max_h * 2;
    const rawOutNeed = Math.max(4, rawOutW * rawOutH * 4);
    const minAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256);
    const stride = Math.ceil(256 / minAlign) * minAlign;
    const paramsNeed = Math.max(256, plan.ops.length * stride);

    const ensure = (cur: PooledBuffer | null, need: number, usage: number, label: string): [PooledBuffer, boolean] => {
      if (cur && cur.size >= need) return [cur, false];
      if (cur) {
        this.pool.release(cur);
        this.bindGroupDirty = true;
      }
      const next = this.pool.acquire(device, need, usage, label);
      this.bindGroupDirty = true;
      return [next, true];
    };

    const [arena, a1] = ensure(this.arenaBuf, arenaNeed, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "arena");
    this.arenaBuf = arena;
    const [rawIn, r1] = ensure(this.rawInBuf, rawInNeed, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "raw-in");
    this.rawInBuf = rawIn;
    const [rawOut, r2] = ensure(this.rawOutBuf, rawOutNeed, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "raw-out");
    this.rawOutBuf = rawOut;
    const [params, p1] = ensure(this.paramsBuf, paramsNeed, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "params");
    this.paramsBuf = params;
    const _ = [a1, r1, r2, p1];
  }

  private ensureBindGroup(): void {
    if (!this.bindGroupDirty && this.bindGroup) return;
    if (!this.weightsBuf || !this.constsBuf || !this.arenaBuf || !this.rawInBuf || !this.rawOutBuf || !this.paramsBuf) {
      throw new Error("WebGPU buffers not initialized");
    }
    this.bindGroup = this.device.createBindGroup({
      label: "bloodsr-bind-group",
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf.buffer, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.arenaBuf.buffer } },
        { binding: 2, resource: { buffer: this.weightsBuf.buffer } },
        { binding: 3, resource: { buffer: this.constsBuf.buffer } },
        { binding: 4, resource: { buffer: this.rawInBuf.buffer } },
        { binding: 5, resource: { buffer: this.rawOutBuf.buffer } },
      ],
    });
    this.bindGroupDirty = false;
  }

  private getModule(shaderName: string): any {
    const existing = this.modules.get(shaderName);
    if (existing) return existing;
    const code = getShaderSource(shaderName, this.precision);
    const mod = this.device.createShaderModule({ label: `bloodsr:${shaderName}`, code });
    this.modules.set(shaderName, mod);
    return mod;
  }

  private getPipeline(op: PlanOp): Promise<any> {
    const elemBytes = this.hasF16 ? 8 : 16;
    const constants = {
      IN_C4: op.in_c4 >>> 0,
      OUT_C4: op.out_c4 >>> 0,
      ACT_KIND: op.act_kind >>> 0,
      EPILOGUE_FLAGS: op.epilogue_flags >>> 0,
      ALPHA_BITS: op.alpha_bits >>> 0,
      ELEM_BYTES: elemBytes,
    } as Record<string, number>;
    const key = `${op.shader}|${op.in_c4}|${op.out_c4}|${op.act_kind}|${op.epilogue_flags}|${op.alpha_bits}|${this.precision}`;
    const cached = this.pipelines.get(key);
    if (cached) return cached;
    const module = this.getModule(op.shader);
    const make = async () => {
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((m: any) => m.type === "error");
      if (errs.length) {
        throw new Error(`WGSL compile error (${op.shader}): ${errs.map((m: any) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      }
      const desc = {
        label: `bloodsr-pipeline:${key}`,
        layout: this.pipelineLayout,
        compute: { module, entryPoint: "main", constants },
      };
      if (typeof this.device.createComputePipelineAsync === "function") {
        return await this.device.createComputePipelineAsync(desc);
      }
      return this.device.createComputePipeline(desc);
    };
    const promise = make();
    this.pipelines.set(key, promise);
    return promise;
  }

  async upscale(
    inputRgba: Uint8Array,
    width: number,
    height: number,
    config: BloodsrConfig,
    planFactory: (tileHint: number) => DispatchPlan,
    onProgress?: (ev: BloodsrProgressEvent) => void,
  ): Promise<BloodsrUpscaleResult> {
    const t0 = performance.now();
    const alphaPolicy: BloodsrAlphaPolicy = config.alpha_policy ?? "opaque";
    let plan = planFactory(config.tile_size ?? 0);
    this.assertPlanSupported(plan);
    // Ensure buffers fit device limits (shrink tile if the adapter has a smaller
    // maxStorageBufferBindingSize/maxBufferSize than the planned arena).
    const maxStorage = this.device.limits?.maxStorageBufferBindingSize ?? 0xFFFFFFFF;
    const maxBuffer = this.device.limits?.maxBufferSize ?? 0xFFFFFFFF;
    const bindingOk = (p: DispatchPlan): boolean => {
      const wsize = p.config.precision === "f32"
        ? p.model.f16_weights_size * 2
        : p.model.f16_weights_size;
      const csize = Math.max(4, p.model.f32_params_size);
      const rawIn = p.image.tile_max_w * p.image.tile_max_h * 4;
      const rawOut = p.image.tile_max_w * 2 * p.image.tile_max_h * 2 * 4;
      const sizes = [p.arena_total_bytes, wsize, csize, rawIn, rawOut];
      return sizes.every((s) => s <= maxStorage && s <= maxBuffer);
    };
    let shrinkAttempts = 0;
    while (!bindingOk(plan)) {
      const maxdim = Math.max(width, height);
      let next = plan.image.effective_tile_px;
      const fullCover = next === 0 || (next >= width && next >= height);
      if (fullCover) next = Math.max(1, Math.floor(maxdim / 2));
      else next = Math.floor(next / 2);
      if (shrinkAttempts++ > 32 || next < 1) throw new Error("planned GPU buffers exceed device limits even at tile size 1");
      plan = planFactory(next);
      this.assertPlanSupported(plan);
    }

    this.ensureWeightBuffers(plan);
    this.ensureWorkingBuffers(plan);
    this.ensureBindGroup();

    const scale = plan.model.scale;
    const outW = width * scale;
    const outH = height * scale;
    const output = new Uint8Array(outW * outH * 4);
    const stride = Math.max(256, this.device.limits?.minUniformBufferOffsetAlignment ?? 256);

    onProgress?.({ stage: "plan", done: 0, total: 1, tileIndex: 0, opIndex: 0, opTotal: plan.ops.length });
    onProgress?.({ stage: "plan", done: 1, total: 1, tileIndex: 0, opIndex: 0, opTotal: plan.ops.length });

    const tiles = plan.tiles;
    for (let ti = 0; ti < tiles.length; ti++) {
      const tile = tiles[ti];
      await this.runTile(plan, tile, inputRgba, width, height, stride, output, outW);
      onProgress?.({
        stage: "tile",
        done: ti + 1,
        total: tiles.length,
        tileIndex: ti,
        opIndex: plan.ops.length,
        opTotal: plan.ops.length,
      });
    }

    this.applyAlphaPolicy(output, inputRgba, width, height, outW, outH, scale, alphaPolicy);
    onProgress?.({ stage: "done", done: tiles.length, total: tiles.length, tileIndex: 0, opIndex: plan.ops.length, opTotal: plan.ops.length });
    return {
      data: output,
      width: outW,
      height: outH,
      backend: "webgpu",
      precision: this.precision,
      ms: performance.now() - t0,
    };
  }

  private async runTile(
    plan: DispatchPlan,
    tile: PlanTile,
    inputRgba: Uint8Array,
    width: number,
    height: number,
    stride: number,
    output: Uint8Array,
    outW: number,
  ): Promise<void> {
    const device = this.device;
    const queue = device.queue;
    const tw = tile.in_w;
    const th = tile.in_h;
    if (tw === 0 || th === 0) throw new Error("empty tile");

    // Extract the tile RGBA input and upload at offset 0 of the raw input buffer.
    const tileRaw = new Uint8Array(tw * th * 4);
    for (let yy = 0; yy < th; yy++) {
      const srcStart = ((tile.in_y + yy) * width + tile.in_x) * 4;
      tileRaw.set(inputRgba.subarray(srcStart, srcStart + tw * 4), yy * tw * 4);
    }
    queue.writeBuffer(this.rawInBuf!.buffer, 0, tileRaw);

    // Fill per-dispatch uniform records (16 u32 = 64 bytes each, 256-byte stride).
    // `bias`/`aux` point into the F32_PARAMS sub-slab, which is uploaded shifted to 0
    // in `consts`; adjust those offsets by -f16_weights_size. `weight` stays at its
    // F16_WEIGHTS-relative index (the sub-slab starts at offset 0 in `weights`).
    const f16Size = plan.model.f16_weights_size;
    const paramOffset = (off: number): number => {
      if (off < 0) return 0xFFFFFFFF;
      if (off < f16Size) {
        throw new Error(`F32 parameter offset ${off} lies inside the F16_WEIGHTS sub-slab`);
      }
      return u32(off - f16Size);
    };
    const paramsBytes = new Uint8Array(plan.ops.length * stride);
    const pv = new Uint32Array(paramsBytes.buffer);
    const strideU32 = stride / 4;
    for (let i = 0; i < plan.ops.length; i++) {
      const op = plan.ops[i];
      const b = i * strideU32;
      pv[b + 0] = u32(op.src0);
      pv[b + 1] = u32(op.src1);
      pv[b + 2] = u32(op.src2);
      pv[b + 3] = u32(op.dst);
      pv[b + 4] = u32(op.weight);
      // DWCONV_PARTIAL biases live in the F16_WEIGHTS sub-slab next to its scalar weights.
      pv[b + 5] = op.shader === "dwconv_partial" ? u32(op.bias) : paramOffset(op.bias);
      pv[b + 6] = paramOffset(op.aux);
      pv[b + 7] = tw >>> 0;
      pv[b + 8] = th >>> 0;
    }
    queue.writeBuffer(this.paramsBuf!.buffer, 0, paramsBytes);

    const pipelines = await Promise.all(plan.ops.map((op) => this.getPipeline(op)));
    const outTileW = tw * 2;
    const outTileH = th * 2;
    const tileOutBytes = outTileW * outTileH * 4;
    const staging = this.pool.acquire(
      device,
      tileOutBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      "staging",
    );

    let encoder: any;
    try {
      device.pushErrorScope("validation");
      encoder = device.createCommandEncoder({ label: "bloodsr-tile" });
      for (let i = 0; i < plan.ops.length; i++) {
        const pass = encoder.beginComputePass({ label: `op-${i}:${plan.ops[i].shader}` });
        pass.setPipeline(pipelines[i]);
        pass.setBindGroup(0, this.bindGroup, [i * stride]);
        pass.dispatchWorkgroups(plan.ops[i].gx, plan.ops[i].gy, plan.ops[i].gz);
        pass.end();
      }
      encoder.copyBufferToBuffer(this.rawOutBuf!.buffer, 0, staging.buffer, 0, tileOutBytes);
      queue.submit([encoder.finish()]);
      const scopeErr = await device.popErrorScope();
      if (scopeErr) throw new Error(`WebGPU validation error: ${scopeErr.message}`);
    } catch (err) {
      this.pool.release(staging);
      throw err;
    }

    await staging.buffer.mapAsync(GPUMapMode.READ);
    try {
      const mapped = new Uint8Array(staging.buffer.getMappedRange(0, tileOutBytes));
      const x0 = tile.valid_x_off * 2;
      const y0 = tile.valid_y_off * 2;
      const cw = tile.valid_w * 2;
      const ch = tile.valid_h * 2;
      const dx0 = tile.dst_x * 2;
      const dy0 = tile.dst_y * 2;
      for (let row = 0; row < ch; row++) {
        const srcStart = ((y0 + row) * outTileW + x0) * 4;
        const dstStart = ((dy0 + row) * outW + dx0) * 4;
        output.set(mapped.subarray(srcStart, srcStart + cw * 4), dstStart);
      }
    } finally {
      staging.buffer.unmap();
      this.pool.release(staging);
    }
    const _ = height;
  }

  private applyAlphaPolicy(
    output: Uint8Array,
    input: Uint8Array,
    width: number,
    height: number,
    outW: number,
    outH: number,
    scale: number,
    policy: BloodsrAlphaPolicy,
  ): void {
    if (policy === "preserve") {
      for (let oy = 0; oy < outH; oy++) {
        const sy = Math.floor(oy / scale);
        for (let ox = 0; ox < outW; ox++) {
          const sx = Math.floor(ox / scale);
          output[(oy * outW + ox) * 4 + 3] = input[(sy * width + sx) * 4 + 3];
        }
      }
    } else {
      const n = outW * outH;
      for (let i = 0; i < n; i++) output[i * 4 + 3] = 255;
    }
    const _ = height;
  }

  private disposeModelBuffers(): void {
    for (const entry of [this.weightsBuf, this.constsBuf]) {
      if (entry) this.pool.release(entry);
    }
    this.weightsBuf = null;
    this.constsBuf = null;
    this.modelKey = "";
    this.bindGroupDirty = true;
  }

  dispose(): void {
    this.pool.destroyAll();
    this.pipelines.clear();
    this.modules.clear();
    this.bindGroup = null;
  }
}
