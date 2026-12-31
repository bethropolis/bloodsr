// End-to-end worker + modelUrl/wasmUrl + Zone 2 driver_canary smoke test (run with bun).
//
// Uses the self-authored MIT synthetic fixture by default (override with BSR_TEST_MODEL).
// Serves the WASM core and the model over HTTP, starts the built module worker,
// loads the model through the explicit `modelUrl` option and confirms the Zone 2
// `driver_canary` passes on the resolved backend/precision.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../..");
const { Bloodsr } = await import("../dist/index.js");

const wasmBytes = fs.readFileSync(path.join(root, "sdk/web/wasm/bloodsr_core.wasm"));
const modelPath = process.env.BSR_TEST_MODEL || path.join(root, "sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr");
const modelBytes = fs.readFileSync(modelPath);

const server = Bun.serve({
  port: 0,
  fetch(req) {
    const { pathname } = new URL(req.url);
    if (pathname === "/wasm/bloodsr_core.wasm") {
      return new Response(wasmBytes, { headers: { "Content-Type": "application/wasm" } });
    }
    if (pathname === "/models/test-model.bsr") {
      return new Response(modelBytes, {
        headers: { "Content-Type": "application/octet-stream" },
      });
    }
    return new Response("not found", { status: 404 });
  },
});
const origin = `http://127.0.0.1:${server.port}`;

const client = await Bloodsr.create({
  useWorker: true,
  workerUrl: new URL("../dist/worker.js", import.meta.url),
  wasmUrl: `${origin}/wasm/bloodsr_core.wasm`,
  modelUrl: `${origin}/models/test-model.bsr`,
});

// No argument: must fetch options.modelUrl.
const info = await client.loadModel();
if (!info.license || !info.creator_attribution || !info.source_url) {
  throw new Error("missing required Zone 2 metadata: " + JSON.stringify(info));
}
if (!info.raw || !info.raw.driver_canary) {
  throw new Error("model metadata has no driver_canary");
}

const w = 8;
const h = 8;
const rgba = new Uint8Array(w * h * 4);
for (let i = 0; i < w * h; i++) {
  rgba[i * 4] = (i * 7 + 11) & 255;
  rgba[i * 4 + 1] = (i * 13 + 23) & 255;
  rgba[i * 4 + 2] = (i * 29 + 41) & 255;
  rgba[i * 4 + 3] = 255;
}

// Auto without a WebGPU adapter must fail fast instead of silently running the
// multi-minute scalar CPU oracle: the caller has to select CPU-WASM explicitly.
let autoError = "";
try {
  await client.upscaleRGBA(rgba, w, h, {
    backend: "auto",
    precision: "f16",
    alpha_policy: "opaque",
  });
} catch (err) {
  autoError = err instanceof Error ? err.message : String(err);
}
if (!autoError.includes("No WebGPU adapter — select CPU-WASM manually for slow scalar fallback")) {
  throw new Error("expected Auto no-adapter fail-fast, got: " + JSON.stringify(autoError));
}

// Explicit CPU-WASM path: still gated by the Zone 2 driver_canary.
const res = await client.upscaleRGBA(rgba, w, h, {
  backend: "cpu",
  precision: "f32",
  alpha_policy: "opaque",
});
if (res.width !== 16 || res.height !== 16) {
  throw new Error(`bad output dims ${res.width}x${res.height}`);
}
if (res.canary !== "pass") {
  throw new Error(`driver_canary did not pass: ${JSON.stringify({
    canary: res.canary,
    fallbacks: res.fallbacks,
    attempts: res.attempts,
  })}`);
}
if (res.resolved !== "cpu-wasm · f32") {
  throw new Error(`expected cpu-wasm in Bun, got ${res.resolved}`);
}
if (typeof res.initMs !== "number" || res.initMs < 0) {
  throw new Error(`worker did not report initMs: ${res.initMs}`);
}
if (!Array.isArray(res.attempts) || res.attempts.length === 0 ||
    res.attempts[res.attempts.length - 1].backend !== "cpu" ||
    res.attempts[res.attempts.length - 1].canary !== "pass") {
  throw new Error("worker did not report canary attempts: " + JSON.stringify(res.attempts));
}

await client.dispose();
server.stop(true);
console.log(
  `Worker canary OK: ${res.resolved}, canary=${res.canary}, ` +
    `${res.width}x${res.height}, initMs=${Math.round(res.initMs)}, model=${info.model_name}, license=${info.license}`,
);
