// Verified numbers mirrored from docs/BENCHMARK_REPORT.md and sdk/web/BUILD_SIZES.txt.
// Keep this file as the single source of truth for the landing page.

export function formatKib(bytes: number): string {
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

export const sizes = {
  androidLib: { bytes: 437712, label: "427.5 KiB", path: "target/android-arm64/libbloodsr.so" },
  androidRun: { bytes: 320456, label: "312.9 KiB", path: "target/android-arm64/libbloodsr_run.so" },
  androidCli: { bytes: 395936, label: "386.7 KiB", path: "target/android-arm64/bloodsr_cli" },
  wasm: {
    bytes: 172777,
    gzipBytes: 60697,
    label: "168.7 KiB",
    gzipLabel: "59.3 KiB",
    path: "sdk/web/wasm/bloodsr_core.wasm",
  },
  webIndex: { bytes: 65106, gzipBytes: 18309, path: "sdk/web/dist/index.js" },
  webWorker: { bytes: 50261, gzipBytes: 13574, path: "sdk/web/dist/worker.js" },
  syntheticBsr: { bytes: 36114, label: "35.3 KiB", path: "sdk/c_abi/fixtures/bloodsr-synthetic-2x.bsr" },
  courspanS2Bsr: {
    bytes: 281824,
    label: "275.22 KiB",
    path: "site/public/models/courspan_32ch_4b_2tap_s2.bsr",
  },
  courspanS1Bsr: { bytes: 281824, label: "275.22 KiB" },
} as const;

export const webSdk = {
  rawBytes: sizes.webIndex.bytes + sizes.webWorker.bytes,
  gzipBytes: sizes.webIndex.gzipBytes + sizes.webWorker.gzipBytes,
  totalGzipBytes:
    sizes.wasm.gzipBytes + sizes.webIndex.gzipBytes + sizes.webWorker.gzipBytes,
} as const;

export const syntheticModel = {
  name: "bloodsr-synthetic-2x",
  label: "Engine smoke test (synthetic 2×, MIT)",
  license: "MIT",
  creator: "BloodSR Lab (synthetic test fixture)",
  sourceUrl: "https://example.invalid/synthetic",
  bytes: sizes.syntheticBsr.bytes,
  sizeLabel: sizes.syntheticBsr.label,
  sha256: "9d647ebdb05763bfa8ed9495bff1f7526829792bbc16e51d4a403de5f9fffd20",
} as const;

export const courspanModel = {
  name: "CourSPAN 2× S2",
  label: "CourSPAN 2× S2 (32ch × 4b, 2-tap, MIT)",
  architecture: "SPAN (32 channels, 4 blocks, 2-tap conv_cat, O8)",
  scale: "2× RGB",
  license: "MIT",
  creator: "Cour Custom Trained",
  sourceUrl: "https://huggingface.co/Bethro/CourSPAN-2x-32ch-4b",
  bytes: sizes.courspanS2Bsr.bytes,
  sizeLabel: sizes.courspanS2Bsr.label,
  sha256: "68e59c40ef4905725c6d9d19796d62e99fd1be3565e51cffdaf6febc21492748",
  variant: "S2",
} as const;

export const heroStats = [
  { label: "Android .so", value: formatKib(sizes.androidLib.bytes) },
  { label: "Web SDK (gzip)", value: formatKib(webSdk.totalGzipBytes) },
  { label: "CourSPAN 2× .bsr", value: formatKib(courspanModel.bytes) },
  { label: "Synthetic fixture", value: formatKib(syntheticModel.bytes) },
] as const;

export interface CourspanRow {
  variant: string;
  steps: string;
  bsrSize: string;
  warmMedian: string;
  arena: string;
  vram: string;
  physBuffers: string;
  highlight?: boolean;
}

export const courspanRows: CourspanRow[] = [
  {
    variant: "CourSPAN S2 · sharp (default)",
    steps: "4,000",
    bsrSize: sizes.courspanS2Bsr.label,
    warmMedian: "237.27 ms",
    arena: "17.17 MB",
    vram: "17.43 MB",
    physBuffers: "4",
    highlight: true,
  },
  {
    variant: "CourSPAN S1 · clean PSNR",
    steps: "20,000",
    bsrSize: sizes.courspanS1Bsr.label,
    warmMedian: "224.73 ms",
    arena: "17.17 MB",
    vram: "17.43 MB",
    physBuffers: "4",
  },
];

export interface VerificationRow {
  label: string;
  result: string;
}

export const verificationRows: VerificationRow[] = [
  { label: "CPU vs Vulkan", result: "≤ 1 LSB" },
  { label: "Driver canary", result: "pass" },
  { label: "Tiled vs full", result: "0 diff px" },
  { label: "WebGPU f16/f32/WASM", result: "pass" },
];

export interface SizeRow {
  artifact: string;
  raw: string;
  status: string;
  highlight?: boolean;
}

export const sizeRows: SizeRow[] = [
  {
    artifact: "libbloodsr.so (Android ARM64 C ABI)",
    raw: sizes.androidLib.label,
    status: "seal pass (< 1 MiB)",
    highlight: true,
  },
  {
    artifact: "libbloodsr_run.so (Android JNI)",
    raw: sizes.androidRun.label,
    status: "seal pass",
  },
  {
    artifact: "bloodsr_cli (Android ARM64)",
    raw: sizes.androidCli.label,
    status: "seal pass",
  },
  {
    artifact: "bloodsr_core.wasm (wasm32)",
    raw: sizes.wasm.label,
    status: `${sizes.wasm.gzipLabel} gzip`,
    highlight: true,
  },
  {
    artifact: "@bloodsr/web (index + worker JS)",
    raw: `${formatKib(webSdk.rawBytes)}`,
    status: `${formatKib(webSdk.gzipBytes)} gzip`,
  },
  {
    artifact: "courspan_32ch_4b_2tap_s2.bsr (MIT)",
    raw: courspanModel.sizeLabel,
    status: "MIT · web demo default",
    highlight: true,
  },
  {
    artifact: "bloodsr-synthetic-2x.bsr (MIT fixture)",
    raw: syntheticModel.sizeLabel,
    status: "MIT · pipeline smoke test",
  },
];
