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
DATA_V16 = ROOT / "docs" / "assets" / "perf_summary_v0160.json"
OUT_V16 = ROOT / "docs" / "assets" / "v0160_system_scaling.svg"
DATA_V17 = ROOT / "docs" / "assets" / "perf_summary_v0170.json"
OUT_V17 = ROOT / "docs" / "assets" / "v0170_real27b_perf.svg"

FONT_STACK = "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def generate_v16_svg(data: dict) -> str:
    sys_d = data["system_v0150_vs_v0160"]
    v15 = sys_d["v0150"]
    v16 = sys_d["v0160"]
    rows = data["scaling_1_to_100B_q4_0r4_b8"]["rows"]

    metrics = [
        ("Syscall Time (strace)", v15["syscall_time_s_2tok"], v16["syscall_time_s_2tok"], "s"),
        ("madvise Calls (2 tok)", v15["madvise_calls_2tok"], v16["madvise_calls_2tok"], ""),
        ("Minor Page Faults", v15["minflt"], v16["minflt_median"], ""),
        ("Static BSS Size", v15["bss_bytes"] / 1024.0, v16["bss_bytes"] / 1024.0, " KiB"),
        ("Kernel sys CPU (3 tok)", v15["sys_s"], v16["sys_s_median"], "s"),
        ("End-to-End Wall (3 tok)", v15["wall_s"], v16["wall_s_median"], "s"),
    ]

    bars_svg: list[str] = []
    y0 = 136
    for idx, (label, old_v, new_v, unit) in enumerate(metrics):
        y = y0 + idx * 42
        pct = 100.0 * (new_v - old_v) / old_v
        w_old = 220.0
        w_new = max(14.0, w_old * (new_v / old_v))
        fmt_old = f"{old_v:,.0f}{unit}" if old_v >= 100 else f"{old_v:.3f}{unit}"
        fmt_new = f"{new_v:,.0f}{unit}" if new_v >= 100 else f"{new_v:.3f}{unit}"
        bars_svg.append(
            f'  <text x="40" y="{y}" fill="#cbd5e1" font-size="11.5"'
            f' font-weight="600">{label}</text>\n'
            f'  <rect x="40" y="{y + 5}" width="{w_old:.1f}" height="8"'
            f' rx="3" fill="#475569"/>\n'
            f'  <rect x="40" y="{y + 15}" width="{w_new:.1f}" height="10"'
            f' rx="3" fill="url(#gGreen16)"/>\n'
            f'  <text x="268" y="{y + 13}" fill="#94a3b8"'
            f' font-size="10.5">{fmt_old} -&gt; </text>\n'
            f'  <text x="268" y="{y + 25}" fill="#34d399" font-size="11"'
            f' font-weight="700">{fmt_new} ({pct:+.1f}%)</text>'
        )

    px0, py0, pw, ph = 510.0, 128.0, 368.0, 210.0
    log_x_min, log_x_max = 0.0, 11.0
    log_y_min, log_y_max = -4.2, 5.0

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

    grid_svg: list[str] = []
    for p in (0, 3, 6, 9, 11):
        gx = px0 + pw * (p - log_x_min) / (log_x_max - log_x_min)
        lbl = {0: "1", 3: "1K", 6: "1M", 9: "1B", 11: "100B"}[p]
        grid_svg.append(
            f'  <line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}"'
            f' y2="{py0 + ph:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>\n'
            f'  <text x="{gx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle"'
            f' fill="#94a3b8" font-size="10">{lbl}</text>'
        )
    for ly in (-4, -2, 0, 2, 4):
        gy = py0 + ph - ph * (ly - log_y_min) / (log_y_max - log_y_min)
        lbl = {-4: "0.1us", -2: "10us", 0: "1ms", 2: "100ms", 4: "10s"}[ly]
        grid_svg.append(
            f'  <line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}"'
            f' y2="{gy:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>\n'
            f'  <text x="{px0 - 6:.1f}" y="{gy + 3:.1f}" text-anchor="end"'
            f' fill="#94a3b8" font-size="10">{lbl}</text>'
        )

    dots_svg = [
        f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.2"'
        f' fill="{"#34d399" if r["label"] == "M" else "#fbbf24"}"/>'
        for r in rows
        for x, y in [to_xy(r["ops"], r["v0160_ms"])]
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 430"'
        f' width="920" height="430" font-family="{FONT_STACK}">',
        "  <defs>",
        '    <linearGradient id="bg16" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0d1117"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        '    <linearGradient id="gGreen16" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#10b981"/>',
        '      <stop offset="100%" stop-color="#34d399"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="920" height="430" rx="14" fill="url(#bg16)"'
        ' stroke="#30363d" stroke-width="1.2"/>',
        '  <text x="28" y="34" fill="#f8fafc" font-size="17" font-weight="700">'
        "CWEN v0.16.0: System I/O (-48.7% syscalls), BSS (-20.5%), &amp; 1-&gt;100B Scaling</text>",
        '  <text x="28" y="54" fill="#94a3b8" font-size="11.5">'
        "Generated by tools/gen_perf_charts.py from perf_summary_v0160.json | 2-vCPU Xeon AVX2"
        "</text>",
        '  <rect x="24" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>',
        '  <text x="40" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">'
        "A. System, I/O, Concurrency &amp; BSS (v0.15.0 -&gt; v0.16.0)</text>",
        '  <text x="40" y="110" fill="#94a3b8" font-size="10.5">'
        "Lower is better | 256 KiB madvise floor + fused streaming mlp + Q8_blk union</text>",
        *bars_svg,
        '  <rect x="466" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>',
        '  <text x="482" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">'
        "B. Logarithmic 1 -&gt; 100B Scaling (Q4_0R4 B=8, log-log)</text>",
        '  <text x="482" y="110" fill="#94a3b8" font-size="10.5">'
        "Solid = Measured (M: 1..1B) | Dashed = Projection (P: 10B..100B)</text>",
        *grid_svg,
        f'  <polyline fill="none" stroke="#f87171" stroke-width="2.2" points="{poly(pts_v010)}"/>',
        f'  <polyline fill="none" stroke="#34d399" stroke-width="2.6" points="{poly(pts_m)}"/>',
        f'  <polyline fill="none" stroke="#fbbf24" stroke-width="2.4"'
        f' stroke-dasharray="6,4" points="{poly(pts_p)}"/>',
        *dots_svg,
        '  <rect x="482" y="362" width="398" height="34" rx="6" fill="#0f172a" stroke="#1e293b"/>',
        '  <text x="494" y="383" fill="#f87171" font-size="10.5" font-weight="700">'
        "--- v0.1.0 (2.45 GF/s)</text>",
        '  <text x="630" y="383" fill="#34d399" font-size="10.5" font-weight="700">'
        "--- v0.16.0 M (95.7 GF/s)</text>",
        '  <text x="782" y="383" fill="#fbbf24" font-size="10.5" font-weight="700">'
        "- - P (39x)</text>",
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def generate_v17_svg(data: dict) -> str:
    d = data["real_27b_decode_4tok"]
    v16i = d["v0160_int8_damp"]
    v17i = d["v0170_int8_damp"]
    v16f = d["v0160_fp32"]
    v17f = d["v0170_fp32"]
    s0 = d["v0170_stream0_1tok"]
    s1 = d["v0170_stream1_1tok"]
    b8 = d["v0170_batch8_16tok"]

    left_rows = [
        ("INT8+DAMP sys time (4 tok)", v16i["sys_s"], v17i["sys_s"], "s"),
        ("FP32 sys time (4 tok)", v16f["sys_s"], v17f["sys_s"], "s"),
        ("INT8+DAMP majflt (4 tok)", float(v16i["majflt"]), float(v17i["majflt"]), ""),
        ("INT8+DAMP wall (4 tok)", v16i["wall_s"], v17i["wall_s"], "s"),
        ("FP32 wall (4 tok)", v16f["wall_s"], v17f["wall_s"], "s"),
    ]
    left_svg: list[str] = []
    for idx, (label, old_v, new_v, unit) in enumerate(left_rows):
        y = 138 + idx * 48
        pct = 100.0 * (new_v - old_v) / old_v
        w_old = 215.0
        w_new = max(14.0, w_old * (new_v / old_v))
        fo = f"{old_v:,.0f}{unit}" if old_v >= 100 else f"{old_v:.2f}{unit}"
        fn = f"{new_v:,.0f}{unit}" if new_v >= 100 else f"{new_v:.2f}{unit}"
        left_svg.append(
            f'  <text x="40" y="{y}" fill="#cbd5e1" font-size="11.5"'
            f' font-weight="600">{label}</text>\n'
            f'  <rect x="40" y="{y + 6}" width="{w_old:.1f}" height="8"'
            f' rx="3" fill="#475569"/>\n'
            f'  <rect x="40" y="{y + 16}" width="{w_new:.1f}" height="10"'
            f' rx="3" fill="url(#gCyan17)"/>\n'
            f'  <text x="264" y="{y + 14}" fill="#94a3b8"'
            f' font-size="10.5">{fo} -&gt;</text>\n'
            f'  <text x="264" y="{y + 26}" fill="#38bdf8" font-size="11"'
            f' font-weight="700">{fn} ({pct:+.1f}%)</text>'
        )

    right_rows = [
        ("STREAM=0 (1 tok, 7.0 GiB RSS)", 1.0 / s0["wall_s"], "#f87171", "1.0x"),
        ("STREAM=1 B=1 FP32 (276 MiB)", v17f["tok_s"], "#fbbf24", "3.3x"),
        ("STREAM=1 B=1 INT8+DAMP (176 MiB)", v17i["tok_s"], "#34d399", "3.4x"),
        ("STREAM=1 B=8 INT8+DAMP (519 MiB)", b8["agg_tok_s"], "#38bdf8", "15.1x"),
    ]
    max_t = b8["agg_tok_s"]
    right_svg: list[str] = []
    for idx, (label, val, col, mult) in enumerate(right_rows):
        y = 148 + idx * 58
        w = max(16.0, 290.0 * (val / max_t))
        right_svg.append(
            f'  <text x="484" y="{y}" fill="#cbd5e1" font-size="11.5"'
            f' font-weight="600">{label}</text>\n'
            f'  <rect x="484" y="{y + 8}" width="{w:.1f}" height="18"'
            f' rx="4" fill="{col}"/>\n'
            f'  <text x="{492 + w:.1f}" y="{y + 21}" fill="#f8fafc"'
            f' font-size="11" font-weight="700">{val:.3f} tok/s ({mult})</text>'
        )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 430"'
        f' width="920" height="430" font-family="{FONT_STACK}">',
        "  <defs>",
        '    <linearGradient id="bg17" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0d1117"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        '    <linearGradient id="gCyan17" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#0284c7"/>',
        '      <stop offset="100%" stop-color="#38bdf8"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="920" height="430" rx="14" fill="url(#bg17)"'
        ' stroke="#30363d" stroke-width="1.2"/>',
        '  <text x="28" y="34" fill="#f8fafc" font-size="17" font-weight="700">'
        "CWEN v0.17.0: Real 15.17 GiB Qwen3.8-27B-Q4_0 + CWENR v5 Streaming &amp; Batching</text>",
        '  <text x="28" y="54" fill="#94a3b8" font-size="11.5">'
        "Pinned SHA256 ede16c7b | 2-vCPU Xeon AVX2 | 7.8 GiB RAM | Bit-exact chain: 17 15 17 15"
        "</text>",
        '  <rect x="24" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>',
        '  <text x="40" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">'
        "A. Real 27B Async Per-Layer fadvise (v0.16 -&gt; v0.17)</text>",
        '  <text x="40" y="110" fill="#94a3b8" font-size="10.5">'
        "POSIX_FADV_WILLNEED lookahead + DONTNEED + Estrin exp256 + Q4_1R4 sy_buf</text>",
        *left_svg,
        '  <rect x="466" y="70" width="430" height="336" rx="10" fill="#161b22" stroke="#30363d"/>',
        '  <text x="482" y="94" fill="#e2e8f0" font-size="13.5" font-weight="700">'
        "B. Real 27B Throughput on 7.8 GiB RAM (Higher is better)</text>",
        '  <text x="482" y="110" fill="#94a3b8" font-size="10.5">'
        f"STREAM=1 cuts Peak RSS 43x ({s0['peak_rss_mib']:.0f} -&gt; {s1['peak_rss_mib']:.0f} MiB)"
        " | B=8 hits 0.367 tok/s</text>",
        *right_svg,
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    d16 = json.loads(DATA_V16.read_text(encoding="utf-8"))
    OUT_V16.write_text(generate_v16_svg(d16), encoding="utf-8")
    print(f"wrote {OUT_V16} ({OUT_V16.stat().st_size} bytes)")
    if DATA_V17.is_file():
        d17 = json.loads(DATA_V17.read_text(encoding="utf-8"))
        OUT_V17.write_text(generate_v17_svg(d17), encoding="utf-8")
        print(f"wrote {OUT_V17} ({OUT_V17.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
