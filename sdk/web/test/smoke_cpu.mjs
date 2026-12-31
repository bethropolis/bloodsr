// CPU-WASM fallback smoke test for the built @bloodsr/web bundle (run with bun).
//
// Runs against the self-authored MIT synthetic fixture by default. Set
// BSR_TEST_MODEL=/path/to/real.bsr to exercise a different model.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Bloodsr } from "../dist/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");
const wasmBytes = new Uint8Array(fs.readFileSync(path.join(here, "../wasm/bloodsr_core.wasm")));
const modelPath = process.env.BSR_TEST_MODEL || path.join(root, "sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr");
const modelBytes = new Uint8Array(fs.readFileSync(modelPath));

const client = await Bloodsr.create({ wasmBytes, useWorker: false });
const info = await client.loadModel(modelBytes);
if (!info.license || !info.creator_attribution || !info.source_url || !info.raw?.driver_canary) {
  throw new Error("missing required Zone 2 metadata in model info: " + JSON.stringify(info));
}
const w = 16, h = 16;
const rgba = new Uint8Array(w * h * 4);
for (let i = 0; i < w * h; i++) {
  rgba[i * 4] = (i * 7) & 255;
  rgba[i * 4 + 1] = (i * 13) & 255;
  rgba[i * 4 + 2] = (i * 29) & 255;
  rgba[i * 4 + 3] = 32 + (i % 5) * 40;
}
const events = [];
const res = await client.upscaleRGBA(rgba, w, h, {
  backend: "cpu",
  alpha_policy: "preserve",
  progress: (ev) => events.push(ev),
});
if (res.backend !== "cpu" || res.precision !== "f32" || res.width !== 32 || res.height !== 32) {
  throw new Error("unexpected CPU result metadata: " + JSON.stringify({ ...res, data: undefined }));
}
if (events.length < 4 || !events.some((e) => e.stage === "done")) throw new Error("missing progress events");
for (let y = 0; y < res.height; y++) {
  for (let x = 0; x < res.width; x++) {
    const got = res.data[(y * res.width + x) * 4 + 3];
    const want = rgba[((y >> 1) * w + (x >> 1)) * 4 + 3];
    if (got !== want) throw new Error(`alpha mismatch at ${x},${y}: ${got} vs ${want}`);
  }
}
await client.dispose();
console.log(`CPU fallback OK: ${res.width}x${res.height}, ${events.length} progress events, model=${info.model_name}, license=${info.license}`);
