#!/usr/bin/env python3
"""Repeatable offline SVG chart generator for cwen performance benchmarks.

Usage:
    python3 tools/gen_perf_charts.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "docs" / "assets" / "perf_summary_v0160.json"
OUT_SVG = ROOT / "docs" / "assets" / "v0160_system_scaling.svg"


def generate_svg(data: dict) -> str:
    sys_d = data["system_v0150_vs_v0160"]
    v15 = sys_d["v0150"]
    v16 = sys_d["v0160"]
    rows = data["scaling_1_to_100B_q4_0r4_b8"]["rows"]

    # Panel A bars: normalized ratio v0.16.0 / v0.15.0 (lower is better)
    metrics = [
        ("Syscall Time (strace)", v15["syscall_time_s_2tok"], v16["syscall_time_s_2tok"], "s"),
        ("madvise Calls (2 tok)", v15["madvise_calls_2tok"], v16["madvise_calls_2tok"], ""),
        ("Minor Page Faults", v15["minflt"], v16["minflt_median"], ""),
        ("Static BSS Size", v15["bss_bytes"] / 1024.0, v16["bss_bytes"] / 1024.0, " KiB"),
        ("Kernel sys CPU (3 tok)", v15["sys_s"], v16["sys_s_median"], "s"),
        ("End-to-End Wall (3 tok)", v15["wall_s"], v16["wall_s_median"], "s"),
    ]

    bars_svg = []
    y0 = 136
    for idx, (label, old_v, new_v, unit) in enumerate(metrics):
        y = y0 + idx * 42
        pct = 100.0 * (new_v - old_v) / old_v
        w_old = 220.0
        w_new = max(14.0, w_old * (new_v / old_v))
        fmt_old = f"{old_v:,.0f}{unit}" if old_v >= 100 else f"{old_v:.3f}{unit}"
        fmt_new = f"{new_v:,.0f}{unit}" if new_v >= 100 else f"{new_v:.3f}{unit}"
        bars_svg.append(
            f'  <text x="40" y="{y}" fill="#cbd5e1" font-size="11.5" font-weight="600">{label}</text>\n'
            f'  <rect x="40" y="{y + 5}" width="{w_old:.1f}" height="8" rx="3" fill="#475569"/>\n'
            f'  <rect x="40" y="{y + 15}" width="{w_new:.1f}" height="10" rx="3" fill="url(#gGreen16)"/>\n'
            f'  <text x="268" y="{y + 13}" fill="#94a3b8" font-size="10.5">{fmt_old} -> </text>\n'
            f'  <text x="268" y="{y + 25}" fill="#34d399" font-size="11" font-weight="700">{fmt_new} ({pct:+.1f}%)</text>'
        )

    # Panel B: 1 -> 100B log-log scaling curve (ops vs elapsed ms)
    px0, py0, pw, ph = 510.0, 128.0, 368.0, 210.0
    log_x_min, log_x_max = 0.0, 11.0
    log_y_min, log_y_max = -4.2, 5.0  # 0.0001 ms .. 100,000 ms

    def to_xy(ops: float, ms: float) -> tuple[float, float]:
        lx = math.log10(max(ops, 1.0))
        ly = math.log10(max(ms, 1e-4))
        x = px0 + pw * (lx - log_x_min) / (log_x_max - log_x_min)
        y = py0 + ph - ph * (ly - log_y_min) / (log_y_max - log_y_min)
        return x, y

    pts_v010 = [to_xy(r["ops"], r["v010_ms"]) for r in rows]
    pts_m = [to_xy(r["ops"], r["v0160_ms"]) for r in rows if r["label"] == "M"]
    pts_p = [pts_m[-1]] + [to_xy(r["ops"], r["v0160_ms"]) for r in rows if r["label"] == "P"]

    def poly(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    grid_svg = []
    for p in (0, 3, 6, 9, 11):
        gx = px0 + pw * (p - log_x_min) / (log_x_max - log_x_min)
        lbl = {0: "1", 3: "1K", 6: "1M", 9: "1B", 11: "100B"}[p]
        grid_svg.append(
            f'  <line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py0 + ph:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>\n'
            f'  <text x="{gx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">{lbl}</text>'
        )
    for ly in (-4, -2, 0, 2, 4):
        gy = py0 + ph - ph * (ly - log_y_min) / (log_y_max - log_y_min)
        lbl = { -4: "0.1us", -2: "10us", 0: "1ms", 2: "100ms", 4: "10s" }[ly]
        grid_svg.append(
            f'  <line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>\n'
            f'  <text x="{px0 - 6:.1f}" y="{gy + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{lbl}</text>'
        )

    dots_svg = []
    for r in rows:
        x, y = to_xy(r["ops"], r["v0160_ms"])
        col = "#34d399" if r["label"] == "M" else "#fbbf24"
        dots_svg.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}"/>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 430" width="920" height="430" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif">
  <defs>
    <linearGradient id="bg16" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0d1117"/><stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <linearGradient id="gGreen16" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
  </defs>
  <rect width="920" height="430" rx="14" fill="url(#bg16)" stroke="#30363d" stroke-width="1.2"/>
  <text x="28" y="34" fill="#f8fafc" font-size="17.5" font-weight="700">CWEN v0.16.0: System I/O, Kernel Overhead (-48.7% syscalls), BSS (-20.5%), &amp; 1 -> 100B Scaling</text>
  <text x="28" y="54" fill="#94a3b8" font-size="11.5">Generated by tools/gen_perf_charts.py from perf_summary_v0160.json | 2-vCPU Xeon AVX2 | 3-run median (stdev 0.096s)</text>

  <!-- Panel A -->
  <rect x="24" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="40" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">A. System, I/O, Concurrency &amp; BSS (v0.15.0 -> v0.16.0)</text>
  <text x="40" y="110" fill="#94a3b8" font-size="10.5">Lower is better | 256 KiB madvise floor + fused streaming mlp + Q8_blk union</text>
{chr(10).join(bars_svg)}

  <!-- Panel B -->
  <rect x="466" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>
  <text x="482" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">B. Logarithmic 1 -> 100B Scaling (Q4_0R4 B=8, log-log)</text>
  <text x="482" y="110" fill="#94a3b8" font-size="10.5">Solid = Directly Measured (M: 1..1B) | Dashed = Validated Projection (P: 10B..100B)</text>
{chr(10).join(grid_svg)}
  <polyline fill="none" stroke="#f87171" stroke-width="2.2" points="{poly(pts_v010)}"/>
  <polyline fill="none" stroke="#34d399" stroke-width="2.6" points="{poly(pts_m)}"/>
  <polyline fill="none" stroke="#fbbf24" stroke-width="2.4" stroke-dasharray="6,4" points="{poly(pts_p)}"/>
{chr(10).join(dots_svg)}

  <rect x="482" y="362" width="398" height="34" rx="6" fill="#0f172a" stroke="#1e293b"/>
  <text x="494" y="383" fill="#f87171" font-size="10.5" font-weight="700">--- v0.1.0 (2.45 GF/s)</text>
  <text x="630" y="383" fill="#34d399" font-size="10.5" font-weight="700">--- v0.16.0 M (95.7 GF/s)</text>
  <text x="782" y="383" fill="#fbbf24" font-size="10.5" font-weight="700">- - P (39x)</text>
</svg>
"""


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    OUT_SVG.write_text(generate_svg(data), encoding="utf-8")
    print(f"wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
