// Offline Web Worker fallback smoke test for the built @bloodsr/web bundle (run with bun).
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

const client = await Bloodsr.create({
  wasmBytes,
  useWorker: true,
  workerUrl: new URL("../dist/worker.js", import.meta.url),
});
const info = await client.loadModel(modelBytes);
if (!info.license || !info.creator_attribution || !info.source_url || !info.raw?.driver_canary) {
  throw new Error("missing required Zone 2 metadata in worker model info: " + JSON.stringify(info));
}
const w = 8, h = 8;
const rgba = new Uint8Array(w * h * 4);
for (let i = 0; i < w * h; i++) {
  rgba[i * 4] = i * 5;
  rgba[i * 4 + 1] = i * 9;
  rgba[i * 4 + 2] = i * 13;
  rgba[i * 4 + 3] = 200;
}
const events = [];
const res = await client.upscaleRGBA(rgba, w, h, {
  backend: "cpu",
  alpha_policy: "preserve",
  progress: (ev) => events.push(ev),
});
if (res.width !== 16 || res.height !== 16 || res.backend !== "cpu" || res.data.length !== 16 * 16 * 4) {
  throw new Error("bad worker result: " + JSON.stringify({ ...res, data: undefined }));
}
if (events.length < 4 || res.data[3] !== 200) throw new Error("worker progress/alpha check failed");
await client.dispose();
console.log(`Worker fallback OK: ${res.width}x${res.height}, ${events.length} progress events, model=${info.model_name}, license=${info.license}`);
