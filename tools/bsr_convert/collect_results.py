"""Summarize target/bench_results/*/report.txt into JSON + CSV and optional golden metrics."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from eval_metrics import load_golden, psnr, read_ppm, ssim_luma

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "target" / "bench_results"

KV_RE = re.compile(r"^([a-z0-9_]+)=(.+)$")
OP_RE = re.compile(r"^op (\d+) opcode=(\d+) gpu_ns=(\d+)$")


def parse_report(path: Path) -> dict:
    d: dict = {"ops": []}
    for line in path.read_text().splitlines():
        m = OP_RE.match(line)
        if m:
            d["ops"].append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
            continue
        m = KV_RE.match(line)
        if m:
            key, val = m.group(1), m.group(2)
            try:
                d[key] = int(val)
            except ValueError:
                d[key] = val
        elif line.startswith("config: "):
            d["config"] = line[len("config: ") :]
        elif line.startswith("model "):
            d["model_line"] = line
    if d.get("ops"):
        agg: dict[str, int] = {}
        for _idx, opcode, ns in d["ops"]:
            name = {
                1: "conv3x3_direct",
                2: "conv3x3_winograd",
                3: "conv1x1",
                4: "tail_pixshuffle",
                5: "input_preprocess",
            }.get(opcode, f"opcode{opcode}")
            agg[name] = agg.get(name, 0) + ns
        d["op_breakdown_ns"] = agg
    return d


def candidate_golden(tag: str) -> Path | None:
    model = "compact" if tag.startswith("compact") else "span" if tag.startswith("span") else None
    if not model:
        return None
    if "_c01" in tag:
        return ROOT / "assets" / "golden" / model / "01_cover1_225x318.npy"
    if "_c02" in tag:
        return ROOT / "assets" / "golden" / model / "02_cover2_424x600.npy"
    if "_800" in tag:
        for sub in ("golden_bench", "golden"):
            p = ROOT / "assets" / sub / model / "11_cover2_800x1130.npy"
            if p.exists():
                return p
    return None


def main() -> int:
    rows = []
    for rep in sorted(RES.glob("*/report.txt")):
        d = parse_report(rep)
        tag = rep.parent.name
        out = rep.parent / "output.ppm"
        tp = rep.parent / "timings.txt"
        if tp.exists():
            d["timings"] = tp.read_text().strip()
        if out.exists():
            gold = candidate_golden(tag)
            if gold and gold.exists():
                try:
                    a = read_ppm(out)
                    b = load_golden(gold)
                    if a.shape == b.shape:
                        d["psnr_db"] = round(psnr(a, b), 3)
                        d["ssim"] = round(ssim_luma(a, b), 5)
                except Exception as e:  # pragma: no cover
                    d["metric_error"] = str(e)
        d["tag"] = tag
        rows.append(d)
    (RES / "summary.json").write_text(json.dumps(rows, indent=2))
    fields = [
        "tag",
        "warm_runs",
        "entry_to_engine_ns",
        "entry_to_first_frame_ns",
        "first_run_ns",
        "warm_median_ns",
        "warm_p95_ns",
        "peak_rss_kb",
        "total_vram_bytes",
        "activation_arena_bytes",
        "winograd_workspace_bytes",
        "binary_bytes",
        "extmem_mmap",
        "psnr_db",
        "ssim",
    ]
    with (RES / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {len(rows)} rows -> {RES / 'summary.json'} and summary.csv")
    for r in rows:
        print(
            f"{r['tag']:24s} runs={r.get('warm_runs','?')} "
            f"med_ms={r.get('warm_median_ns',0)/1e6:8.1f} p95_ms={r.get('warm_p95_ns',0)/1e6:8.1f} "
            f"rss={r.get('peak_rss_kb',0)/1024:7.1f}MB vram={r.get('total_vram_bytes',0)/1048576:6.1f}MB "
            f"psnr={r.get('psnr_db','-')} ssim={r.get('ssim','-')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
