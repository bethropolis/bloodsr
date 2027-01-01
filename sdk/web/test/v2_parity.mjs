// CPU (WASM + native) vs WebGPU (f16/f32) vs native Vulkan parity test for .bsr v2
// and v1 CourSPAN 4-tap models. Requires a headless WebGPU implementation (`webgpu`
// npm package) and a built SDK (`./scripts/build_web.sh`).
//
// Optional env:
//   BSR_WEBGPU_MODULE  path to the `webgpu` module entry (default: "webgpu")
//   BSR_MODEL_V2       .bsr v2 model (default: tools/bsr_convert/fixtures/bsr_v2_synthetic.bsr)
//   BSR_MODEL_V1       optional 4-tap .bsr v1 model to test in the same run
//   BSR_INPUT_PPM      deterministic input PPM (default: built-in 16x16 pattern)
//   BSR_CPU_PPM        native CLI CPU output PPM
//   BSR_VULKAN_PPM     native CLI Vulkan output PPM
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = process.env.BLOODSR_ROOT || path.resolve(here, "../../..");
const webgpuSpec = process.env.BSR_WEBGPU_MODULE || "webgpu";
const webgpu = await import(
  webgpuSpec.startsWith("/") || webgpuSpec.startsWith(".") ? pathToFileURL(path.resolve(webgpuSpec)).href : webgpuSpec
);
Object.assign(globalThis, webgpu.globals);
const gpu = webgpu.create([]);

const { Bloodsr } = await import(pathToFileURL(path.join(root, "sdk/web/dist/index.js")).href);
const wasmBytes = new Uint8Array(fs.readFileSync(path.join(root, "sdk/web/wasm/bloodsr_core.wasm")));

function readPpm(p) {
  const buf = fs.readFileSync(p);
  const tokens = [];
  let i = 0;
  while (tokens.length < 4) {
    while (i < buf.length && /\s/.test(String.fromCharCode(buf[i]))) i++;
    if (buf[i] === 35) {
      while (i < buf.length && buf[i] !== 10) i++;
      continue;
    }
    let j = i;
    while (j < buf.length && !/\s/.test(String.fromCharCode(buf[j]))) j++;
    tokens.push(buf.subarray(i, j).toString("ascii"));
    i = j;
  }
  // The PPM header terminates with exactly one whitespace byte; binary RGB data may
  // itself begin with 0x09..0x0D/0x20, so do not run a regex `\s` skip over pixel data.
  if (i < buf.length) i += 1;
  const w = Number(tokens[1]);
  const h = Number(tokens[2]);
  const rgb = buf.subarray(i, i + w * h * 3);
  const rgba = new Uint8Array(w * h * 4);
  for (let p = 0; p < w * h; p++) {
    rgba[p * 4] = rgb[p * 3];
    rgba[p * 4 + 1] = rgb[p * 3 + 1];
    rgba[p * 4 + 2] = rgb[p * 3 + 2];
    rgba[p * 4 + 3] = 255;
  }
  return { w, h, rgba };
}

function makeInput() {
  if (process.env.BSR_INPUT_PPM) return readPpm(process.env.BSR_INPUT_PPM);
  const w = 16;
  const h = 16;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      rgba[i] = (x * 37 + y * 53 + 11) & 255;
      rgba[i + 1] = (x * 17 + y * 29 + 97) & 255;
      rgba[i + 2] = (x * 61 + y * 7 + 173) & 255;
      rgba[i + 3] = 255;
    }
  }
  return { w, h, rgba };
}

function diffRgb(a, b) {
  let maxLsb = 0;
  let sum = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    if ((i & 3) === 3) continue; // ignore alpha
    const d = Math.abs(a[i] - b[i]);
    if (d > maxLsb) maxLsb = d;
    sum += d;
  }
  return { maxLsb, maxAbsDiff: maxLsb / 255, maeLsb: sum / (n * 0.75) };
}

const input = makeInput();
const nativeCpu = process.env.BSR_CPU_PPM ? readPpm(process.env.BSR_CPU_PPM) : null;
const nativeVulkan = process.env.BSR_VULKAN_PPM ? readPpm(process.env.BSR_VULKAN_PPM) : null;
const outW = input.w * 2;
const outH = input.h * 2;
if (nativeCpu && (nativeCpu.w !== outW || nativeCpu.h !== outH)) throw new Error("native CPU PPM shape mismatch");
if (nativeVulkan && (nativeVulkan.w !== outW || nativeVulkan.h !== outH)) throw new Error("native Vulkan PPM shape mismatch");

const testKind = process.env.BSR_TEST_KIND || "v2";
const modelPath =
  testKind === "v1"
    ? process.env.BSR_MODEL_V1 || path.join(root, "target/courspan_v2_32ch_4b_4tap_o8.bsr")
    : process.env.BSR_MODEL_V2 || path.join(root, "tools/bsr_convert/fixtures/bsr_v2_synthetic.bsr");
const models = [{ kind: testKind === "v1" ? "v1-4tap" : "v2", path: path.isAbsolute(modelPath) ? modelPath : path.join(root, modelPath), maxLsb: testKind === "v1" ? 2 : 1 }];

let failed = false;
for (const m of models) {
  const modelBytes = new Uint8Array(fs.readFileSync(m.path));
  const client = await Bloodsr.create({ wasmBytes, useWorker: false, gpu });
  const info = await client.loadModel(modelBytes);
  const rCpu = await client.upscaleRGBA(input.rgba, input.w, input.h, { backend: "cpu", precision: "f32", alpha_policy: "opaque" });
  const r16 = await client.upscaleRGBA(input.rgba, input.w, input.h, { backend: "webgpu", precision: "f16", alpha_policy: "opaque" });
  const r32 = await client.upscaleRGBA(input.rgba, input.w, input.h, { backend: "webgpu", precision: "f32", alpha_policy: "opaque" });
  const d16 = diffRgb(rCpu.data, r16.data);
  const d32 = diffRgb(rCpu.data, r32.data);
  const dF = diffRgb(r16.data, r32.data);
  console.log(
    `[${m.kind}] ${info.model_name}: cpu=${rCpu.resolved}/${rCpu.canary} ` +
      `f16=${r16.resolved}/${r16.canary} f32=${r32.resolved}/${r32.canary} | ` +
      `f16-vs-cpu max=${d16.maxLsb}LSB (${d16.maxAbsDiff.toFixed(6)}) mae=${d16.maeLsb.toFixed(3)} | ` +
      `f32-vs-cpu max=${d32.maxLsb}LSB | f16-vs-f32 max=${dF.maxLsb}LSB`,
  );
  if (r16.canary !== "pass" || r32.canary !== "pass" || rCpu.canary !== "pass") {
    console.log(`  FAIL canary`);
    failed = true;
  }
  if (r16.resolved !== "webgpu · f16" || r32.resolved !== "webgpu · f32") {
    console.log(`  FAIL resolved backend`);
    failed = true;
  }
  if (d16.maxLsb > m.maxLsb || d32.maxLsb > m.maxLsb || dF.maxLsb > m.maxLsb) {
    console.log(`  FAIL WebGPU parity max ${m.maxLsb} LSB`);
    failed = true;
  }
  // f32 WebGPU differs from CPU only by storage typing (should be exact / <2e-3 normalized).
  if (m.kind === "v2" && d32.maxAbsDiff >= 2e-3) {
    console.log(`  FAIL v2 f32 max_abs_diff ${d32.maxAbsDiff} >= 2e-3`);
    failed = true;
  }
  if (nativeCpu) {
    const dNc = diffRgb(nativeCpu.rgba, rCpu.data);
    console.log(`  native-cpu-vs-wasm-cpu max=${dNc.maxLsb}LSB`);
    if (dNc.maxLsb !== 0) failed = true;
  }
  if (nativeVulkan) {
    const dVc = diffRgb(nativeVulkan.rgba, rCpu.data);
    const dVw = diffRgb(nativeVulkan.rgba, r16.data);
    console.log(`  vulkan-vs-cpu max=${dVc.maxLsb}LSB (${dVc.maxAbsDiff.toFixed(6)}) | vulkan-vs-webgpu-f16 max=${dVw.maxLsb}LSB`);
    if (dVc.maxLsb > m.maxLsb || dVw.maxLsb > m.maxLsb) failed = true;
  }
  await client.dispose();
  if (failed) break;
}
process.exit(failed ? 1 : 0);
