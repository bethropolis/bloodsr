// Real, lazy-loaded BloodSR inference for the BloodSR Lab landing page.
//
// - Initial page load fetches ZERO `.wasm` / `.bsr` bytes. The stage starts with a
//   non-copyrighted synthetic 224x296 test sheet (fine diagonal lines, small text, flat
//   gradient, circle edge, subtle noise + JPEG-like 8x8 blockiness).
// - "Run 2x upscale" (or dropping / pasting / uploading an image) dynamically imports
//   `${BASE_URL}sdk/index.js`, creates the worker with explicit workerUrl/wasmUrl options,
//   lazily fetches the selected `.bsr` (cached in memory, optionally Cache API), runs the
//   real model, and shows the genuine 2x output against the true 1x source.
// - The default model is the MIT CourSPAN 2x S2 `.bsr` (275.22 KiB). A self-authored
//   MIT synthetic fixture is available as a pipeline smoke test. Visitors can drop /
//   pick any local `.bsr` (kept in memory, zero upload) or load a CORS-enabled `.bsr`
//   URL; its Zone 2 license / creator_attribution / source_url are read automatically
//   via `get_model_metadata()` and displayed live.
// - The 4x inspection loupe tracks pointer x/y in 1x image pixels, draws a 1px accent
//   viewfinder on the main canvas, can be pinned (P key / Pin button), and stays sticky
//   beside the stage on desktop.

const TEST_W = 224;
const TEST_H = 296;
const MAX_FAST_EDGE = 512;
const HALO_PX = 24;
const CACHE_NAME = "bloodsr-site-models-v3";
const COURSPAN_MODEL = "courspan_32ch_4b_2tap_s2.bsr";
const SYNTHETIC_MODEL = "bloodsr-synthetic-2x.bsr";
const CUSTOM_MODEL_KEY = "__custom__";
const LOUPE_MAX_PATCH = 30;
const NO_WEBGPU_MESSAGE =
  "WebGPU unavailable \u2014 use the CPU-WASM fallback below for slow local inference";

interface DemoModelSpec {
  file: string;
  label: string;
  slabBytes: number;
  actBytesPerPx: number;
  cpuMsPerPx: number;
  license: string;
  creator: string;
  sourceUrl: string;
}

const COURSPAN_SPEC: DemoModelSpec = {
  file: COURSPAN_MODEL,
  label: "CourSPAN 2x S2 (32ch, 4b, 2-tap)",
  slabBytes: 262144,
  actBytesPerPx: 256,
  cpuMsPerPx: 0.041,
  license: "MIT",
  creator: "Cour Custom Trained",
  sourceUrl: "https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b",
};

const SYNTHETIC_SPEC: DemoModelSpec = {
  file: SYNTHETIC_MODEL,
  label: "bloodsr-synthetic-2x",
  slabBytes: 16384,
  actBytesPerPx: 40,
  cpuMsPerPx: 0.001,
  license: "MIT",
  creator: "BloodSR Lab (synthetic test fixture)",
  sourceUrl: "https://example.invalid/synthetic",
};

const MODELS: Record<string, DemoModelSpec> = {
  [COURSPAN_MODEL]: COURSPAN_SPEC,
  [SYNTHETIC_MODEL]: SYNTHETIC_SPEC,
};

function requireEl<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing #${id}`);
  return node as unknown as T;
}

const stage = requireEl<HTMLDivElement>("stage");
const cmp = requireEl<HTMLCanvasElement>("cmpCanvas");
const loupeCanvas = requireEl<HTMLCanvasElement>("loupeCanvas");
const splitLine = requireEl<HTMLDivElement>("splitLine");
const haloToggle = requireEl<HTMLInputElement>("haloToggle");
const sourceMagnifySelect = requireEl<HTMLSelectElement>("sourceMagnify");
const demoModel = requireEl<HTMLSelectElement>("demoModel");
const customModelOption = requireEl<HTMLOptionElement>("customModelOption");
const modelFileInput = requireEl<HTMLInputElement>("modelFileInput");
const modelUrlInput = requireEl<HTMLInputElement>("modelUrlInput");
const modelUrlBtn = requireEl<HTMLButtonElement>("modelUrlBtn");
const demoBackend = requireEl<HTMLSelectElement>("demoBackend");
const demoTile = requireEl<HTMLSelectElement>("demoTile");
const runBtn = requireEl<HTMLButtonElement>("runBtn");
const cancelBtn = requireEl<HTMLButtonElement>("cancelBtn");
const peekBtn = requireEl<HTMLButtonElement>("peekBtn");
const pasteBtn = requireEl<HTMLButtonElement>("pasteBtn");
const fileInput = requireEl<HTMLInputElement>("fileInput");
const downloadBtn = requireEl<HTMLButtonElement>("downloadBtn");
const demoStatus = requireEl<HTMLDivElement>("demoStatus");
const demoNotice = requireEl<HTMLDivElement>("demoNotice");
const useCpuBtn = requireEl<HTMLButtonElement>("useCpuBtn");
const stageProgress = requireEl<HTMLDivElement>("stageProgress");
const stageProgressBar = requireEl<HTMLDivElement>("stageProgressBar");
const stageDrop = requireEl<HTMLDivElement>("stageDrop");
const stageToast = requireEl<HTMLDivElement>("stageToast");
const sizeInfo = requireEl<HTMLSpanElement>("sizeInfo");
const modelInfo = requireEl<HTMLSpanElement>("modelInfo");
const licenseInfo = requireEl<HTMLSpanElement>("licenseInfo");
const precisionInfo = requireEl<HTMLSpanElement>("precisionInfo");
const optionsToggle = requireEl<HTMLButtonElement>("optionsToggle");
const optionsDrawer = requireEl<HTMLDivElement>("demoOptionsDrawer");
const optionsLabel = requireEl<HTMLSpanElement>("optionsLabel");
const loupeTitle = requireEl<HTMLSpanElement>("loupeTitle");
const loupePinBadge = requireEl<HTMLSpanElement>("loupePinBadge");
const pinLoupeBtn = requireEl<HTMLButtonElement>("pinLoupeBtn");
const sizeGuard = requireEl<HTMLDivElement>("sizeGuard");
const sizeGuardText = requireEl<HTMLParagraphElement>("sizeGuardText");
const resizeBtn = requireEl<HTMLButtonElement>("resizeBtn");
const fullSizeBtn = requireEl<HTMLButtonElement>("fullSizeBtn");

const ctx = cmp.getContext("2d");
const loupe = loupeCanvas.getContext("2d");

if (ctx && loupe) {
  // -------------------------------------------------------------------------
  // Source image + output state
  // -------------------------------------------------------------------------
  const sourceCanvas = document.createElement("canvas");
  sourceCanvas.width = TEST_W;
  sourceCanvas.height = TEST_H;

  let outputCanvas: HTMLCanvasElement | null = null;
  let sourceIsSynthetic = true;
  let fallbackObjectUrl: string | null = null;

  let split = 0.5;
  let dragging = false;
  let peekSource = false;
  let pinned = false;
  let loupeX = 0;
  let loupeY = 0;
  let pendingLarge: { width: number; height: number; name: string } | null = null;
  let toastTimer: ReturnType<typeof setTimeout> | undefined;

  // Lazy SDK / model state.
  let sdk: any = null;
  let sdkPromise: Promise<any> | null = null;
  let client: any = null;
  let clientModelKey = "";
  let customModelSeq = 0;
  let customModelKey = "";
  let customModelSpec: DemoModelSpec | null = null;
  const modelBufferCache = new Map<string, ArrayBuffer>();
  const metadataByModel = new Map<string, any>();
  let running = false;
  let runSeq = 0;
  let activeAbort: AbortController | null = null;
  let lastTileDone = 0;
  let lastTileTotal = 0;
  let webGpuAvailable: boolean | null = null;
  let webGpuProbe: Promise<boolean> | null = null;

  function errorText(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }

  function setStatus(text: string): void {
    demoStatus.textContent = text;
    demoStatus.title = text;
  }

  function assetUrl(rel: string): string {
    const base = new URL(import.meta.env.BASE_URL || "/", document.baseURI);
    return new URL(rel, base).href;
  }

  function selectedModelKey(): string {
    const value = demoModel.value;
    if (value === CUSTOM_MODEL_KEY) {
      return customModelKey || COURSPAN_MODEL;
    }
    return value in MODELS ? value : COURSPAN_MODEL;
  }

  function selectedModelSpec(): DemoModelSpec {
    const key = selectedModelKey();
    if (customModelSpec && key === customModelSpec.file) return customModelSpec;
    return MODELS[key] ?? COURSPAN_SPEC;
  }

  function attributionLabel(info: any): string {
    const license = info?.license || "unknown license";
    const creator = info?.creator_attribution || info?.creator || "unknown creator";
    return `${license} \u00b7 ${creator}`;
  }

  function renderLicenseInfo(info: any, spec: DemoModelSpec): void {
    const license = info?.license || spec.license || "unknown license";
    const creator =
      info?.creator_attribution || info?.creator || spec.creator || "unknown creator";
    const sourceUrl = (info?.source_url || spec.sourceUrl || "").trim();
    let linkUrl = "";
    if (sourceUrl) {
      try {
        const parsed = new URL(sourceUrl);
        const isHttp = parsed.protocol === "https:" || parsed.protocol === "http:";
        if (isHttp && parsed.hostname !== "example.invalid") linkUrl = parsed.href;
      } catch {
        /* not a valid URL */
      }
    }
    licenseInfo.textContent = "";
    licenseInfo.append(document.createTextNode(`${license} \u00b7 `));
    if (linkUrl) {
      const link = document.createElement("a");
      link.href = linkUrl;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = creator;
      link.title = sourceUrl;
      licenseInfo.append(link);
      licenseInfo.title = `${license} \u00b7 ${creator} \u2014 ${sourceUrl}`;
    } else {
      licenseInfo.append(document.createTextNode(creator));
      licenseInfo.title = sourceUrl
        ? `${license} \u00b7 ${creator} \u2014 ${sourceUrl}`
        : `${license} \u00b7 ${creator}`;
    }
  }

  function refreshModelLabels(): void {
    const key = selectedModelKey();
    const spec = selectedModelSpec();
    const meta = metadataByModel.get(key);
    const arch = meta?.arch ? ` \u00b7 ${meta.arch}` : "";
    modelInfo.textContent = `${meta?.model_name || spec.label}${arch}`;
    renderLicenseInfo(meta || spec, spec);
  }

  function precisionLabel(res: any): string {
    if (res.backend === "webgpu") {
      return res.precision === "f16"
        ? "WebGPU \u00b7 FP16 store \u00b7 FP32 acc"
        : "WebGPU \u00b7 FP32 fallback";
    }
    return "CPU-WASM \u00b7 FP32";
  }

  function isLightTheme(): boolean {
    return document.documentElement.getAttribute("data-theme") === "light";
  }

  function cssVar(name: string, fallback: string): string {
    try {
      const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return value || fallback;
    } catch {
      return fallback;
    }
  }

  function isEditableTarget(target: EventTarget | null): boolean {
    const el = target as HTMLElement | null;
    if (!el || !el.tagName) return false;
    const tag = el.tagName.toLowerCase();
    return (
      tag === "input" ||
      tag === "textarea" ||
      tag === "select" ||
      !!el.isContentEditable
    );
  }

  function revokeFallbackUrl(): void {
    if (fallbackObjectUrl) {
      URL.revokeObjectURL(fallbackObjectUrl);
      fallbackObjectUrl = null;
    }
  }

  // -------------------------------------------------------------------------
  // Synthetic non-copyrighted test sheet (224x296 native low resolution)
  // -------------------------------------------------------------------------
  function buildSyntheticSheet(): void {
    sourceCanvas.width = TEST_W;
    sourceCanvas.height = TEST_H;
    const c = sourceCanvas.getContext("2d");
    if (!c) return;
    const W = TEST_W;
    const H = TEST_H;

    // Flat gradient wash (content, not UI chrome).
    const grad = c.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, "#282121");
    grad.addColorStop(0.5, "#3c2b29");
    grad.addColorStop(1, "#191616");
    c.fillStyle = grad;
    c.fillRect(0, 0, W, H);

    // Circle edge + inner disc.
    c.strokeStyle = "#e03131";
    c.lineWidth = 2;
    c.beginPath();
    c.arc(W * 0.6, H * 0.3, 48, 0, Math.PI * 2);
    c.stroke();
    c.fillStyle = "#e03131";
    c.beginPath();
    c.arc(W * 0.6, H * 0.3, 24, 0, Math.PI * 2);
    c.fill();

    // Fine diagonal linework (1 px, crisp).
    c.strokeStyle = "rgba(241, 237, 237, 0.85)";
    c.lineWidth = 1;
    for (let off = -H; off < W + H; off += 9) {
      c.beginPath();
      c.moveTo(off + 0.5, 0.5);
      c.lineTo(off + H + 0.5, H + 0.5);
      c.stroke();
    }

    // Dark footer band with small typography.
    c.fillStyle = "#131111";
    c.fillRect(0, H - 92, W, 92);
    c.fillStyle = "#f1eded";
    c.font = '600 19px "Space Grotesk", system-ui, sans-serif';
    c.fillText("VOL. 02", 14, 31);
    c.font = '500 8px "IBM Plex Mono", monospace';
    c.fillStyle = "#9e9595";
    c.fillText("BLOODSR / 2X TEST SHEET", 14, 45);
    c.fillStyle = "#f1eded";
    c.font = '600 11px "IBM Plex Mono", monospace';
    c.fillText("224 x 296 -> 448 x 592", 14, H - 41);
    c.font = '500 7px "IBM Plex Mono", monospace';
    c.fillStyle = "#9e9595";
    c.fillText("fine lines / circle edge / small text", 14, H - 27);
    c.fillText("local inference \u00b7 no upload", 14, H - 15);

    // Subtle deterministic noise + 8x8 JPEG-like block offsets.
    const img = c.getImageData(0, 0, W, H);
    const d = img.data;
    let seed = 0xb100d ^ 0x1234567;
    const rand = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    const clamp = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : v);
    for (let by = 0; by < H; by += 8) {
      for (let bx = 0; bx < W; bx += 8) {
        const blockDelta = (((bx / 8) * 131 + (by / 8) * 71) % 7) - 3;
        const yEnd = Math.min(by + 8, H);
        const xEnd = Math.min(bx + 8, W);
        for (let y = by; y < yEnd; y++) {
          for (let x = bx; x < xEnd; x++) {
            const i = (y * W + x) * 4;
            const noise = Math.round((rand() - 0.5) * 4);
            const delta = blockDelta + noise;
            d[i] = clamp(d[i] + delta);
            d[i + 1] = clamp(d[i + 1] + delta);
            d[i + 2] = clamp(d[i + 2] + delta);
            d[i + 3] = 255;
          }
        }
      }
    }
    c.putImageData(img, 0, 0);
  }

  // -------------------------------------------------------------------------
  // Loupe coordinates / rendering
  // -------------------------------------------------------------------------
  function loupePatchW(): number {
    return Math.min(LOUPE_MAX_PATCH, sourceCanvas.width);
  }

  function loupePatchH(): number {
    return Math.min(LOUPE_MAX_PATCH, sourceCanvas.height);
  }

  function clampLoupe(): void {
    const pw = loupePatchW();
    const ph = loupePatchH();
    loupeX = Math.max(0, Math.min(Math.max(0, sourceCanvas.width - pw), Math.round(loupeX)));
    loupeY = Math.max(0, Math.min(Math.max(0, sourceCanvas.height - ph), Math.round(loupeY)));
  }

  function centerLoupe(): void {
    loupeX = Math.floor((sourceCanvas.width - loupePatchW()) / 2);
    loupeY = Math.floor((sourceCanvas.height - loupePatchH()) / 2);
    clampLoupe();
  }

  function updateLoupeHeader(): void {
    loupeTitle.textContent = `4\u00d7 LOUPE \u00b7 ${loupeX}, ${loupeY}`;
    loupePinBadge.hidden = !pinned;
    pinLoupeBtn.setAttribute("aria-pressed", pinned ? "true" : "false");
    pinLoupeBtn.textContent = pinned ? "Unpin" : "Pin";
  }

  function aimLoupeAt(x: number, y: number): void {
    if (pinned) return;
    loupeX = Math.floor(x - loupePatchW() / 2);
    loupeY = Math.floor(y - loupePatchH() / 2);
    clampLoupe();
    updateLoupeHeader();
  }

  function sourcePointFromEvent(e: PointerEvent): { x: number; y: number } {
    const rect = stage.getBoundingClientRect();
    const fx = rect.width > 0 ? (e.clientX - rect.left) / rect.width : 0;
    const fy = rect.height > 0 ? (e.clientY - rect.top) / rect.height : 0;
    return {
      x: Math.max(0, Math.min(1, fx)) * sourceCanvas.width,
      y: Math.max(0, Math.min(1, fy)) * sourceCanvas.height,
    };
  }

  function updateAspectAndInfo(): void {
    const w = sourceCanvas.width;
    const h = sourceCanvas.height;
    const outW = w * 2;
    const outH = h * 2;
    stage.style.aspectRatio = `${w} / ${h}`;
    cmp.width = outW;
    cmp.height = outH;
    sizeInfo.textContent = `${w}\u00d7${h} \u2192 ${outW}\u00d7${outH}`;
  }

  function overlayTile(): number {
    if (demoTile.value === "256") return 256;
    if (demoTile.value === "512") return 512;
    const longEdge = Math.max(sourceCanvas.width, sourceCanvas.height);
    return longEdge > MAX_FAST_EDGE ? 512 : 0;
  }

  function drawViewfinder(W: number, H: number): void {
    const sx = W / sourceCanvas.width;
    const sy = H / sourceCanvas.height;
    const bx = Math.round(loupeX * sx);
    const by = Math.round(loupeY * sy);
    const bw = Math.max(1, Math.round(loupePatchW() * sx));
    const bh = Math.max(1, Math.round(loupePatchH() * sy));
    ctx.save();
    ctx.strokeStyle = cssVar("--accent", isLightTheme() ? "#dc2626" : "#e03131");
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, Math.max(1, bw - 1), Math.max(1, bh - 1));
    ctx.restore();
  }

  function renderStage(): void {
    const W = cmp.width;
    const H = cmp.height;
    if (W <= 0 || H <= 0) return;
    const sx = Math.round(W * split);
    ctx.clearRect(0, 0, W, H);

    if (peekSource) {
      // Full-frame 1x peek: no divider/viewfinder crossing faces.
      ctx.imageSmoothingEnabled = sourceMagnifySelect.value === "bilinear";
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(sourceCanvas, 0, 0, W, H);
      splitLine.style.left = `${(split * 100).toFixed(2)}%`;
      return;
    }

    // Right side: genuine 2x model output when available.
    if (outputCanvas) {
      ctx.drawImage(outputCanvas, 0, 0, W, H);
    }

    // Left side: true 1x input magnified to the 2x frame (Bilinear / Nearest toggle).
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, sx, H);
    ctx.clip();
    ctx.imageSmoothingEnabled = sourceMagnifySelect.value === "bilinear";
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sourceCanvas, 0, 0, W, H);
    ctx.restore();

    const tile = overlayTile();
    if (tile > 0) {
      const scale = W / sourceCanvas.width;
      const step = tile * scale;
      const halo = HALO_PX * scale;
      const light = isLightTheme();
      ctx.save();
      ctx.strokeStyle = light ? "rgba(19, 17, 17, 0.5)" : "rgba(241, 237, 237, 0.5)";
      ctx.lineWidth = 1;
      for (let x = step; x < W; x += step) {
        ctx.beginPath();
        ctx.moveTo(Math.round(x) + 0.5, 0);
        ctx.lineTo(Math.round(x) + 0.5, H);
        ctx.stroke();
      }
      for (let y = step; y < H; y += step) {
        ctx.beginPath();
        ctx.moveTo(0, Math.round(y) + 0.5);
        ctx.lineTo(W, Math.round(y) + 0.5);
        ctx.stroke();
      }
      if (haloToggle.checked) {
        ctx.fillStyle = light ? "rgba(19, 17, 17, 0.12)" : "rgba(241, 237, 237, 0.16)";
        for (let x = step; x < W; x += step) ctx.fillRect(x - halo, 0, halo * 2, H);
        for (let y = step; y < H; y += step) ctx.fillRect(0, y - halo, W, halo * 2);
      }
      ctx.restore();
    }

    drawViewfinder(W, H);
    splitLine.style.left = `${(split * 100).toFixed(2)}%`;
  }

  function renderLoupe(): void {
    const pw = loupePatchW();
    const ph = loupePatchH();
    loupe.clearRect(0, 0, loupeCanvas.width, loupeCanvas.height);
    // Pixel-faithful inspection: nearest-neighbor for both 1x and 2x patches.
    loupe.imageSmoothingEnabled = false;
    loupe.drawImage(sourceCanvas, loupeX, loupeY, pw, ph, 0, 0, 120, 120);
    if (outputCanvas) {
      const sx = outputCanvas.width / sourceCanvas.width;
      const sy = outputCanvas.height / sourceCanvas.height;
      loupe.drawImage(
        outputCanvas,
        Math.round(loupeX * sx),
        Math.round(loupeY * sy),
        Math.max(1, Math.round(pw * sx)),
        Math.max(1, Math.round(ph * sy)),
        120,
        0,
        120,
        120,
      );
    }
    loupe.fillStyle = cssVar("--border", isLightTheme() ? "#e4dfdf" : "#2a2525");
    loupe.fillRect(119, 0, 2, 120);
  }

  function renderAll(): void {
    renderStage();
    renderLoupe();
  }

  // -------------------------------------------------------------------------
  // Progress / toast feedback
  // -------------------------------------------------------------------------
  let progressHideTimer: ReturnType<typeof setTimeout> | undefined;

  function showProgress(pct: number): void {
    if (progressHideTimer !== undefined) {
      clearTimeout(progressHideTimer);
      progressHideTimer = undefined;
    }
    stageProgress.hidden = false;
    stageProgressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  }

  function resetProgress(): void {
    if (progressHideTimer !== undefined) {
      clearTimeout(progressHideTimer);
      progressHideTimer = undefined;
    }
    stageProgressBar.style.width = "0%";
    stageProgress.hidden = true;
  }

  function showToast(text: string): void {
    stageToast.textContent = text;
    stageToast.hidden = false;
    if (toastTimer !== undefined) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      stageToast.hidden = true;
      toastTimer = undefined;
    }, 1600);
  }

  // -------------------------------------------------------------------------
  // Source image handling (synthetic, upload, drag/drop, clipboard paste)
  // -------------------------------------------------------------------------
  function applySource(
    image: CanvasImageSource,
    width: number,
    height: number,
    synthetic: boolean,
  ): void {
    sourceCanvas.width = width;
    sourceCanvas.height = height;
    const sctx = sourceCanvas.getContext("2d");
    if (sctx) {
      sctx.imageSmoothingEnabled = true;
      sctx.imageSmoothingQuality = "high";
      sctx.clearRect(0, 0, width, height);
      sctx.drawImage(image, 0, 0, width, height);
    }
    sourceIsSynthetic = synthetic;
    outputCanvas = null;
    downloadBtn.disabled = true;
    precisionInfo.textContent = "not run";
    resetProgress();
    updateAspectAndInfo();
    if (!pinned) {
      centerLoupe();
      updateLoupeHeader();
    }
    renderAll();
  }

  function fitLongEdge(w: number, h: number, maxEdge: number): { w: number; h: number } {
    const longEdge = Math.max(w, h);
    if (longEdge <= maxEdge) return { w, h };
    const scale = maxEdge / longEdge;
    return {
      w: Math.max(1, Math.round(w * scale)),
      h: Math.max(1, Math.round(h * scale)),
    };
  }

  function formatDuration(seconds: number): string {
    if (!Number.isFinite(seconds) || seconds < 0) return "?";
    if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ms`;
    if (seconds < 60) return `${seconds.toFixed(1)} s`;
    return `${(seconds / 60).toFixed(1)} min`;
  }

  function estimateLine(w: number, h: number, tilePx: number): string {
    const spec = selectedModelSpec();
    const outW = w * 2;
    const outH = h * 2;
    const pixels = w * h;
    const workW = tilePx > 0 ? Math.min(w, tilePx + 2 * HALO_PX) : w;
    const workH = tilePx > 0 ? Math.min(h, tilePx + 2 * HALO_PX) : h;
    const vramBytes = spec.slabBytes + workW * workH * spec.actBytesPerPx;
    const cpuSeconds = (pixels * spec.cpuMsPerPx) / 1000;
    const tiles = tilePx > 0 ? Math.ceil(w / tilePx) * Math.ceil(h / tilePx) : 1;
    return (
      `${w}\u00d7${h} \u2192 ${outW}\u00d7${outH} \u00b7 ` +
      `${tiles} tile${tiles === 1 ? "" : "s"} \u00b7 VRAM \u2248 ${(vramBytes / 1048576).toFixed(1)} MB \u00b7 ` +
      `CPU-WASM est \u2248 ${formatDuration(cpuSeconds)}`
    );
  }

  function showSizeGuard(width: number, height: number, name: string): void {
    const resized = fitLongEdge(width, height, MAX_FAST_EDGE);
    const tiled = demoTile.value === "256" ? 256 : 512;
    const hasGpu = webGpuAvailable ?? (typeof navigator !== "undefined" && !!(navigator as any).gpu);
    const gpuNote = hasGpu
      ? "WebGPU is available; CPU-WASM is the slow scalar fallback."
      : "No WebGPU adapter \u2014 CPU-WASM is the slow local fallback.";
    sizeGuardText.textContent =
      `${name} is ${width}\u00d7${height} (long edge ${Math.max(width, height)} px > 512). ` +
      `Resize: ${estimateLine(resized.w, resized.h, 0)}. ` +
      `Full size (tiled): ${estimateLine(width, height, tiled)}. ${gpuNote}`;
    sizeGuard.hidden = false;
  }

  function refreshSizeGuard(): void {
    if (pendingLarge) {
      showSizeGuard(pendingLarge.width, pendingLarge.height, pendingLarge.name);
    }
  }

  function handleDecodedImage(
    image: CanvasImageSource,
    width: number,
    height: number,
    name: string,
  ): void {
    if (width <= 0 || height <= 0) {
      setStatus("Image decode failed: empty dimensions.");
      return;
    }
    if (running) cancelActiveRun(false);
    const longEdge = Math.max(width, height);
    if (longEdge > MAX_FAST_EDGE) {
      pendingLarge = { width, height, name };
      applySource(image, width, height, false);
      showSizeGuard(width, height, name);
      setStatus(
        `Paused \u00b7 ${name} is ${width}\u00d7${height} (> 512 px edge) \u2014 choose resize or full size.`,
      );
      return;
    }
    pendingLarge = null;
    sizeGuard.hidden = true;
    applySource(image, width, height, false);
    void runInference();
  }

  async function decodeFile(
    file: File,
  ): Promise<{ image: CanvasImageSource; width: number; height: number }> {
    revokeFallbackUrl();
    if (typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(file);
        return { image: bitmap, width: bitmap.width, height: bitmap.height };
      } catch {
        /* fall through to <img> */
      }
    }
    const url = URL.createObjectURL(file);
    fallbackObjectUrl = url;
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("image decode failed"));
      img.src = url;
    });
    return { image: img, width: img.naturalWidth, height: img.naturalHeight };
  }

  function isImageFile(file: File | null | undefined): boolean {
    if (!file) return false;
    if (file.type && file.type.startsWith("image/")) return true;
    return /\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(file.name || "");
  }

  type FileOrigin = "paste" | "drop" | "upload" | "paste-button";

  async function handleFile(file: File, origin: FileOrigin = "upload"): Promise<void> {
    if (isBsrFile(file)) {
      await handleModelFile(file);
      return;
    }
    if (!isImageFile(file)) {
      setStatus(`Ignored non-image file: ${file.name || "dropped item"}`);
      return;
    }
    try {
      setStatus(`Decoding ${file.name || "image"} locally\u2026`);
      const decoded = await decodeFile(file);
      const verb =
        origin === "drop"
          ? "Dropped"
          : origin === "paste" || origin === "paste-button"
            ? "Pasted"
            : "Loaded";
      showToast(`${verb} locally \u00b7 ${decoded.width}\u00d7${decoded.height}`);
      handleDecodedImage(
        decoded.image,
        decoded.width,
        decoded.height,
        file.name || `${verb.toLowerCase()} image`,
      );
    } catch (err) {
      setStatus(`Image decode failed: ${errorText(err)}`);
    } finally {
      // Drawing into sourceCanvas is synchronous; the HTMLImageElement fallback URL can go.
      revokeFallbackUrl();
    }
  }

  // -------------------------------------------------------------------------
  // Lazy @bloodsr/web + model loading / inference
  // -------------------------------------------------------------------------
  async function loadSdk(): Promise<any> {
    if (sdk) return sdk;
    if (!sdkPromise) {
      const url = assetUrl("sdk/index.js");
      setStatus("Loading @bloodsr/web + WASM core (lazy)\u2026");
      sdkPromise = import(/* @vite-ignore */ url)
        .then((mod: any) => {
          sdk = mod;
          return mod;
        })
        .catch((err: unknown) => {
          sdkPromise = null;
          throw err;
        });
    }
    return await sdkPromise;
  }

  async function getModelBuffer(key: string, signal?: AbortSignal): Promise<ArrayBuffer> {
    const cached = modelBufferCache.get(key);
    if (cached) return cached;
    const url = assetUrl(`models/${key}`);
    let buffer: ArrayBuffer | null = null;
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit) buffer = await hit.arrayBuffer();
      } catch {
        /* Cache API is optional */
      }
    }
    if (!buffer) {
      setStatus(`Fetching models/${key} (lazy)\u2026`);
      const res = await fetch(url, signal ? { signal } : undefined);
      if (!res.ok) throw new Error(`failed to fetch models/${key}: HTTP ${res.status}`);
      buffer = await res.arrayBuffer();
      if (typeof caches !== "undefined") {
        try {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(url, new Response(buffer.slice(0)));
        } catch {
          /* optional */
        }
      }
    }
    modelBufferCache.set(key, buffer);
    return buffer;
  }

  async function getMetadata(mod: any, key: string, bytes: Uint8Array): Promise<any> {
    const cached = metadataByModel.get(key);
    if (cached) return cached;
    const info = await mod.get_model_metadata(bytes, {
      wasmUrl: assetUrl("sdk/bloodsr_core.wasm"),
    });
    metadataByModel.set(key, info);
    return info;
  }

  async function ensureClient(mod: any, modelKey: string): Promise<any> {
    if (client) return client;
    const opts: any = {
      workerUrl: assetUrl("sdk/worker.js"),
      wasmUrl: assetUrl("sdk/bloodsr_core.wasm"),
    };
    if (modelKey in MODELS) {
      opts.modelUrl = assetUrl(`models/${modelKey}`);
    }
    client = await mod.Bloodsr.create(opts);
    return client;
  }

  function readSlabBytes(bytes: Uint8Array): number {
    if (bytes.length < 56) return 16384;
    try {
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const slab = Number(dv.getBigUint64(48, true));
      return Number.isFinite(slab) && slab > 0 ? slab : 16384;
    } catch {
      return 16384;
    }
  }

  function isBsrFile(file: File | null | undefined): boolean {
    if (!file) return false;
    return /\.bsr$/i.test(file.name || "") || file.type === "application/octet-stream";
  }

  async function adoptCustomModel(bytes: Uint8Array, name: string): Promise<void> {
    if (
      bytes.length < 128 ||
      bytes[0] !== 0x42 ||
      bytes[1] !== 0x53 ||
      bytes[2] !== 0x52 ||
      bytes[3] !== 0x31
    ) {
      setStatus(`Not a .bsr v1 model: ${name}`);
      return;
    }
    if (running) cancelActiveRun(false);
    customModelSeq++;
    customModelKey = `custom-${customModelSeq}`;
    customModelSpec = {
      file: customModelKey,
      label: name,
      slabBytes: readSlabBytes(bytes),
      actBytesPerPx: 128,
      cpuMsPerPx: 0.5,
      license: "",
      creator: "",
      sourceUrl: "",
    };
    const buf = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength,
    ) as ArrayBuffer;
    modelBufferCache.set(customModelKey, buf);
    customModelOption.disabled = false;
    customModelOption.textContent = `${name} (local .bsr)`;
    demoModel.value = CUSTOM_MODEL_KEY;
    clientModelKey = "";
    outputCanvas = null;
    downloadBtn.disabled = true;
    precisionInfo.textContent = "not run";
    refreshModelLabels();
    refreshSizeGuard();
    renderAll();
    setStatus(`Loaded local .bsr ${name} \u00b7 reading Zone 2 metadata\u2026`);
    try {
      const mod = await loadSdk();
      const meta = await mod.get_model_metadata(bytes, {
        wasmUrl: assetUrl("sdk/bloodsr_core.wasm"),
      });
      metadataByModel.set(customModelKey, meta);
      customModelOption.textContent = `${meta.model_name || name} (local .bsr)`;
      refreshModelLabels();
      setStatus(
        `Loaded local .bsr ${name} \u00b7 Zone 2: ${meta.license || "no license"} \u00b7 ` +
          `${meta.creator_attribution || "no creator_attribution"} \u00b7 ${meta.source_url || "no source_url"}`,
      );
    } catch (err) {
      setStatus(`Loaded ${name} but could not read Zone 2 metadata: ${errorText(err)}`);
    }
  }

  async function handleModelFile(file: File): Promise<void> {
    try {
      setStatus(`Reading ${file.name || "model.bsr"} locally\u2026`);
      const bytes = new Uint8Array(await file.arrayBuffer());
      showToast(`Loaded .bsr locally \u00b7 ${file.name || "model.bsr"}`);
      await adoptCustomModel(bytes, file.name || "model.bsr");
    } catch (err) {
      setStatus(`Could not read .bsr: ${errorText(err)}`);
    }
  }

  function backendConfig(): { backend: "auto" | "webgpu" | "cpu"; precision: "f16" | "f32"; label: string } {
    switch (demoBackend.value) {
      case "webgpu-f16":
        return { backend: "webgpu", precision: "f16", label: "webgpu \u00b7 f16" };
      case "webgpu-f32":
        return { backend: "webgpu", precision: "f32", label: "webgpu \u00b7 f32" };
      case "cpu":
        return { backend: "cpu", precision: "f32", label: "cpu-wasm \u00b7 f32" };
      default:
        return { backend: "auto", precision: "f16", label: "auto" };
    }
  }

  function hasWebGpuAdapter(): Promise<boolean> {
    if (!webGpuProbe) {
      webGpuProbe = (async () => {
        if (typeof navigator === "undefined" || !(navigator as any).gpu) {
          webGpuAvailable = false;
          return false;
        }
        try {
          const adapter = await (navigator as any).gpu.requestAdapter();
          webGpuAvailable = !!adapter;
          return webGpuAvailable;
        } catch {
          webGpuAvailable = false;
          return false;
        }
      })();
    }
    return webGpuProbe;
  }

  function setNoWebGpuNotice(visible: boolean): void {
    demoNotice.hidden = !visible;
  }

  async function refreshGpuNotice(): Promise<void> {
    if (demoBackend.value === "cpu") {
      setNoWebGpuNotice(false);
      return;
    }
    const ok = await hasWebGpuAdapter();
    setNoWebGpuNotice(!ok);
  }

  function resolveTilePx(w: number, h: number, forceTiled: boolean): number {
    if (demoTile.value === "256") return 256;
    if (demoTile.value === "512") return 512;
    if (forceTiled) return 512;
    return Math.max(w, h) > MAX_FAST_EDGE ? 512 : 0;
  }

  function setOptionsOpen(open: boolean): void {
    optionsDrawer.hidden = !open;
    optionsToggle.setAttribute("aria-expanded", open ? "true" : "false");
    optionsToggle.classList.toggle("active", open);
    optionsLabel.textContent = open ? "Options \u25b4" : "Options \u25be";
  }

  function syncOptionsIndicator(): void {
    const overridden =
      demoBackend.value !== "auto" ||
      demoTile.value !== "auto" ||
      sourceMagnifySelect.value !== "bilinear" ||
      haloToggle.checked;
    optionsToggle.classList.toggle("has-override", overridden);
  }

  function setRunningUi(): void {
    runBtn.disabled = running;
    runBtn.textContent = running ? "Running\u2026" : "Run 2\u00d7";
    cancelBtn.hidden = !running;
    cancelBtn.disabled = !running;
  }

  function cancelActiveRun(updateStatus: boolean): void {
    if (!running) return;
    runSeq++;
    if (activeAbort) {
      try {
        activeAbort.abort();
      } catch {
        /* ignore */
      }
    }
    if (client && typeof client.cancel === "function") client.cancel();
    running = false;
    activeAbort = null;
    setRunningUi();
    resetProgress();
    if (updateStatus) setStatus("Cancelled \u00b7 worker terminated.");
  }

  async function runInference(options: { forceTiled?: boolean } = {}): Promise<void> {
    if (running) return;
    const cfg = backendConfig();

    // Fail fast when Auto/WebGPU has no adapter: never silently start the multi-minute
    // scalar CPU oracle. CPU-WASM remains explicitly selectable via the notice/button
    // and the Backend dropdown.
    if (cfg.backend !== "cpu" && !(await hasWebGpuAdapter())) {
      setStatus(NO_WEBGPU_MESSAGE);
      precisionInfo.textContent = "not run";
      setNoWebGpuNotice(true);
      useCpuBtn.focus();
      return;
    }

    const modelKey = selectedModelKey();
    const spec = selectedModelSpec();
    const inW = sourceCanvas.width;
    const inH = sourceCanvas.height;
    const outW = inW * 2;
    const outH = inH * 2;
    const tilePx = resolveTilePx(inW, inH, !!options.forceTiled);

    running = true;
    const token = ++runSeq;
    activeAbort = typeof AbortController !== "undefined" ? new AbortController() : null;
    lastTileDone = 0;
    lastTileTotal = 0;
    setRunningUi();
    showProgress(0);
    const runStart = performance.now();
    let attribution = attributionLabel(metadataByModel.get(modelKey) || spec);
    let succeeded = false;
    try {
      const mod = await loadSdk();
      if (token !== runSeq) return;
      const buffer = await getModelBuffer(modelKey, activeAbort?.signal);
      if (token !== runSeq) return;
      const modelBytes = new Uint8Array(buffer);
      const meta = await getMetadata(mod, modelKey, modelBytes);
      if (token !== runSeq) return;
      attribution = attributionLabel(meta);
      refreshModelLabels();

      const c = await ensureClient(mod, modelKey);
      if (clientModelKey !== modelKey) {
        setStatus(`Loading ${meta.model_name || spec.label} into worker (lazy)\u2026`);
        await c.loadModel(modelBytes);
        if (token !== runSeq) return;
        clientModelKey = modelKey;
      }

      const sctx = sourceCanvas.getContext("2d");
      if (!sctx) throw new Error("2D source canvas unavailable");
      const img = sctx.getImageData(0, 0, inW, inH);
      const rgba = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);

      const siteInitMs = performance.now() - runStart;
      setStatus(
        `Running ${cfg.label} \u00b7 tile 0/? \u00b7 ${inW}\u00d7${inH} \u2192 ${outW}\u00d7${outH} \u00b7 ${attribution}`,
      );
      const res = await c.upscaleRGBA(rgba, inW, inH, {
        backend: cfg.backend,
        precision: cfg.precision,
        tile_size: tilePx,
        alpha_policy: "opaque",
        progress: (ev: any) => {
          if (token !== runSeq) return;
          if (ev.stage === "tile") {
            lastTileDone = ev.done;
            lastTileTotal = ev.total;
            showProgress(ev.total > 0 ? Math.round((ev.done / ev.total) * 100) : 100);
            setStatus(
              `running ${cfg.label} \u00b7 tile ${ev.done}/${ev.total} \u00b7 ${inW}\u00d7${inH} \u2192 ${outW}\u00d7${outH} \u00b7 ${attribution}`,
            );
          } else if (ev.stage === "plan") {
            showProgress(Math.max(2, Math.round((ev.done / Math.max(1, ev.total)) * 4)));
          }
        },
      });
      if (token !== runSeq) return;

      const out = document.createElement("canvas");
      out.width = res.width;
      out.height = res.height;
      const octx = out.getContext("2d");
      if (!octx) throw new Error("2D output canvas unavailable");
      octx.putImageData(
        new ImageData(new Uint8ClampedArray(res.data), res.width, res.height),
        0,
        0,
      );
      outputCanvas = out;
      downloadBtn.disabled = false;
      renderAll();
      succeeded = true;

      const resolved = res.resolved || `${res.backend} \u00b7 ${res.precision}`;
      const canaryNote = res.canary === "pass" ? "canary pass" : res.canary === "skip" ? "canary skipped" : "";
      const fallbackNote = res.fallbacks && res.fallbacks.length
        ? ` \u00b7 fallback: ${res.fallbacks.join("; ")}`
        : "";
      const tileText = lastTileTotal > 0 ? `tile ${lastTileDone}/${lastTileTotal}` : "tile 1/1";
      const initMs = Math.max(siteInitMs, Number(res.initMs) || 0);
      const runMs = Number(res.ms) || 0;
      precisionInfo.textContent = precisionLabel(res);
      setStatus(
        `${resolved}${canaryNote ? " \u00b7 " + canaryNote : ""}${fallbackNote} \u00b7 ${tileText} \u00b7 ` +
          `init ${Math.round(initMs)} ms \u00b7 run ${Math.round(runMs)} ms \u00b7 ` +
          `${inW}\u00d7${inH} \u2192 ${res.width}\u00d7${res.height} \u00b7 ${attribution}`,
      );
      showProgress(100);
      progressHideTimer = setTimeout(() => {
        if (token === runSeq) resetProgress();
      }, 220);
    } catch (err) {
      if (token !== runSeq) return;
      resetProgress();
      precisionInfo.textContent = "failed";
      setStatus(`Error: ${errorText(err)}`);
    } finally {
      if (token === runSeq) {
        running = false;
        activeAbort = null;
        setRunningUi();
        if (!succeeded) resetProgress();
      }
    }
  }

  function togglePin(): void {
    pinned = !pinned;
    updateLoupeHeader();
    renderAll();
  }

  function setPeek(active: boolean): void {
    if (peekSource === active) return;
    peekSource = active;
    stage.classList.toggle("peeking", active);
    renderAll();
  }

  async function pasteFromClipboard(): Promise<void> {
    const clip: any = typeof navigator !== "undefined" ? (navigator as any).clipboard : null;
    if (!clip || typeof clip.read !== "function") {
      setStatus("Press Ctrl+V / Cmd+V to paste");
      return;
    }
    try {
      const items: any[] = await clip.read();
      for (const item of items) {
        const types: string[] = Array.from(item.types || []);
        const imageType = types.find((t) => t.startsWith("image/"));
        if (!imageType) continue;
        const blob: Blob = await item.getType(imageType);
        const ext = imageType.split("/")[1]?.replace("jpeg", "jpg") || "png";
        const file = new File([blob], `clipboard.${ext}`, { type: imageType });
        await handleFile(file, "paste-button");
        return;
      }
      setStatus("Press Ctrl+V / Cmd+V to paste");
    } catch {
      setStatus("Press Ctrl+V / Cmd+V to paste");
    }
  }

  // -------------------------------------------------------------------------
  // Event wiring
  // -------------------------------------------------------------------------
  stage.addEventListener("pointerdown", (e) => {
    dragging = true;
    if (typeof stage.setPointerCapture === "function") {
      try {
        stage.setPointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    }
    const rect = stage.getBoundingClientRect();
    split = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    const pt = sourcePointFromEvent(e);
    aimLoupeAt(pt.x, pt.y);
    renderAll();
  });

  stage.addEventListener("pointermove", (e) => {
    const pt = sourcePointFromEvent(e);
    if (!pinned) aimLoupeAt(pt.x, pt.y);
    if (dragging) {
      const rect = stage.getBoundingClientRect();
      split = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    }
    renderAll();
  });

  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const rect = stage.getBoundingClientRect();
    split = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    const pt = sourcePointFromEvent(e);
    if (!pinned) aimLoupeAt(pt.x, pt.y);
    renderAll();
  });

  window.addEventListener("pointerup", () => {
    dragging = false;
  });
  window.addEventListener("pointercancel", () => {
    dragging = false;
  });

  stage.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    const step = ev.shiftKey ? 0.1 : 0.02;
    split = Math.max(0.05, Math.min(0.95, split + (ev.key === "ArrowRight" ? step : -step)));
    if (!pinned) {
      loupeX = Math.round(split * sourceCanvas.width - loupePatchW() / 2);
      clampLoupe();
      updateLoupeHeader();
    }
    renderAll();
  });

  window.addEventListener("keydown", (ev) => {
    if (isEditableTarget(ev.target)) return;
    if (ev.key === "p" || ev.key === "P") {
      ev.preventDefault();
      togglePin();
      return;
    }
    if (ev.code === "Space" || ev.key === " ") {
      const el = ev.target as HTMLElement | null;
      const tag = el?.tagName ? el.tagName.toLowerCase() : "";
      // Keep native Space activation for buttons/links/summary controls.
      if (tag === "button" || tag === "a" || tag === "summary") return;
      ev.preventDefault();
      setPeek(true);
    }
  });

  window.addEventListener("keyup", (ev) => {
    if (ev.code === "Space" || ev.key === " ") setPeek(false);
  });

  pinLoupeBtn.addEventListener("click", () => togglePin());

  peekBtn.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    setPeek(true);
  });
  peekBtn.addEventListener("pointerup", () => setPeek(false));
  peekBtn.addEventListener("pointerleave", () => setPeek(false));
  peekBtn.addEventListener("pointercancel", () => setPeek(false));

  haloToggle.addEventListener("change", () => {
    syncOptionsIndicator();
    renderAll();
  });
  sourceMagnifySelect.addEventListener("change", () => {
    syncOptionsIndicator();
    renderAll();
  });
  demoTile.addEventListener("change", () => {
    syncOptionsIndicator();
    renderAll();
    refreshSizeGuard();
  });

  optionsToggle.addEventListener("click", () => setOptionsOpen(optionsDrawer.hidden));

  demoModel.addEventListener("change", () => {
    if (running) cancelActiveRun(false);
    outputCanvas = null;
    downloadBtn.disabled = true;
    precisionInfo.textContent = "not run";
    refreshModelLabels();
    refreshSizeGuard();
    renderAll();
    setStatus(`Model: ${selectedModelSpec().label} \u00b7 press Run 2\u00d7 (lazy-loaded).`);
  });

  demoBackend.addEventListener("change", () => {
    syncOptionsIndicator();
    refreshSizeGuard();
    setStatus(`Backend preference: ${backendConfig().label} (applied on Run).`);
    void refreshGpuNotice();
  });

  useCpuBtn.addEventListener("click", () => {
    demoBackend.value = "cpu";
    syncOptionsIndicator();
    refreshSizeGuard();
    setNoWebGpuNotice(false);
    setStatus("CPU-WASM selected \u00b7 press Run 2\u00d7 for slow local fallback.");
    runBtn.focus();
  });

  runBtn.addEventListener("click", () => {
    if (pendingLarge) {
      showSizeGuard(pendingLarge.width, pendingLarge.height, pendingLarge.name);
      setStatus("Paused \u00b7 choose resize or full size before running.");
      return;
    }
    void runInference();
  });

  cancelBtn.addEventListener("click", () => cancelActiveRun(true));

  pasteBtn.addEventListener("click", () => {
    void pasteFromClipboard();
  });

  downloadBtn.addEventListener("click", () => {
    if (!outputCanvas) return;
    const canvas = outputCanvas;
    const outW = canvas.width;
    const outH = canvas.height;
    canvas.toBlob((blob) => {
      if (!blob) {
        setStatus("Download failed: PNG encode returned no data.");
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `bloodsr-2x-${outW}x${outH}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    }, "image/png");
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) void handleFile(file, "upload");
    fileInput.value = "";
  });

  modelFileInput.addEventListener("change", () => {
    const file = modelFileInput.files?.[0];
    if (file) void handleModelFile(file);
    modelFileInput.value = "";
  });

  modelUrlBtn.addEventListener("click", () => {
    const url = modelUrlInput.value.trim();
    if (!url) {
      setStatus("Enter a .bsr URL first.");
      return;
    }
    void (async () => {
      try {
        setStatus(`Fetching ${url} (CORS-enabled servers only)\u2026`);
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const bytes = new Uint8Array(await res.arrayBuffer());
        const rawName = url.split("/").pop()?.split("?")[0] || "remote.bsr";
        const name = rawName.toLowerCase().endsWith(".bsr") ? rawName : `${rawName}.bsr`;
        showToast(`Fetched ${name}`);
        await adoptCustomModel(bytes, name);
      } catch (err) {
        setStatus(`Could not fetch .bsr URL (check URL and CORS): ${errorText(err)}`);
      }
    })();
  });

  // Drag & drop: show the flat dashed overlay while files are dragged over the window/stage.
  let dragDepth = 0;
  function dragHasFiles(e: DragEvent): boolean {
    const types = e.dataTransfer?.types;
    return !!types && Array.from(types).includes("Files");
  }
  window.addEventListener("dragenter", (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    stageDrop.hidden = false;
  });
  window.addEventListener("dragover", (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    stageDrop.hidden = false;
  });
  window.addEventListener("dragleave", (e) => {
    if (!dragHasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) stageDrop.hidden = true;
  });
  window.addEventListener("dragend", () => {
    dragDepth = 0;
    stageDrop.hidden = true;
  });
  window.addEventListener("drop", (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    stageDrop.hidden = true;
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) void handleFile(files[0], "drop");
  });

  // Clipboard paste (Ctrl+V / Cmd+V); ignored while typing in form controls.
  window.addEventListener("paste", (ev) => {
    if (isEditableTarget(ev.target)) return;
    const items = ev.clipboardData?.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          ev.preventDefault();
          void handleFile(file, "paste");
          return;
        }
      }
    }
  });

  resizeBtn.addEventListener("click", () => {
    if (!pendingLarge) return;
    const { width, height } = pendingLarge;
    const dims = fitLongEdge(width, height, MAX_FAST_EDGE);
    const tmp = document.createElement("canvas");
    tmp.width = dims.w;
    tmp.height = dims.h;
    const tctx = tmp.getContext("2d");
    if (!tctx) return;
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = "high";
    tctx.drawImage(sourceCanvas, 0, 0, dims.w, dims.h);
    pendingLarge = null;
    sizeGuard.hidden = true;
    applySource(tmp, dims.w, dims.h, false);
    void runInference();
  });

  fullSizeBtn.addEventListener("click", () => {
    if (!pendingLarge) return;
    pendingLarge = null;
    sizeGuard.hidden = true;
    void runInference({ forceTiled: true });
  });

  window.addEventListener("bloodsr:themechange", () => renderAll());

  // -------------------------------------------------------------------------
  // Initial state: synthetic sheet only — no network / WASM / model fetch.
  // -------------------------------------------------------------------------
  buildSyntheticSheet();
  sourceIsSynthetic = true;
  updateAspectAndInfo();
  centerLoupe();
  updateLoupeHeader();
  refreshModelLabels();
  precisionInfo.textContent = "not run";
  setOptionsOpen(false);
  syncOptionsIndicator();
  setStatus("Ready \u00b7 drop or paste an image, or press Run 2\u00d7.");
  renderAll();
  void refreshGpuNotice();

  if (document.fonts && typeof document.fonts.ready?.then === "function") {
    document.fonts.ready.then(() => {
      if (sourceIsSynthetic && !outputCanvas && !running) {
        buildSyntheticSheet();
        updateAspectAndInfo();
        centerLoupe();
        updateLoupeHeader();
        renderAll();
      }
    });
  }
}
