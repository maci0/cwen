#!/usr/bin/env python3
"""Offline GGUF Q4_0 / Q4_1 / Q6_K -> CWENR sidecar.

v5 (default): forward-pass execution-order layout, 4 KiB page alignment, plus:
  - Q4_0 pairs (ffn_gate+ffn_up, attn_k+attn_v): interleaved (qsA|qsB), (scA|scB)
  - Q4_0 solo (ne1 % 4 == 0): 4-row cache-line-packed Q4_0R4 (64B qs + 8B f16 sc)
  - Q4_1 (ffn_down, ne1 % 4 == 0): 4-row cache-line-packed Q4_1R4 (64B qs + 16B f16 dm)
  - Q6_K (output.weight): pre-unpacked uint8 qs[256] (0..63) + 20B {i8 scales[16], f16 d, pad}

v4: v3 solo + interleaved dual-mat Q4_0 pairs
v3: split qs[16*nb*ne1] + f16 scales[nb*ne1] per Q4_0 tensor
v2: packed 20B {qs[16], f32 d}

  magic[8]     = b"CWENR001"
  version u32  = 2 | 3 | 4 | 5
  n_tensors u32
  data_base u64
  stamp u64    = tag u32 (b"CWEN") | src_pages u32; src_pages = ceil(gguf_bytes/4096).
  directory: n x 128 B
    name[96], ne0 i32, ne1 i32, qs_off u64, sc_off u64, flags u32, dtype u32
    flags: 0=solo Q4_0RS, 1=IL_A Q4_0RSI, 2=IL_B Q4_0RSI,
           3=Q4_0R4 (4-row packed), 4=Q4_1R4 (4-row packed), 5=Q6_KRS (pre-unpacked)

Usage:
  .venv/bin/python tools/repack_q4.py model/Qwen3.8-27B-Q4_0.gguf
  .venv/bin/python tools/repack_q4.py model/Qwen3.8-27B-Q4_0.gguf --sidecar-version 4
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

from gguf_util import GGUF, QK4, QK_K, T_Q4_0, T_Q4_1, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0

MAGIC = b"CWENR001"
ENT_SIZE = 128
F_SOLO = 0
F_IL_A = 1
F_IL_B = 2
F_PACK4 = 3
F_Q41_PACK4 = 4
F_Q6K_SPLIT = 5
F_Q4K_PACK2 = 6
F_Q5K_PACK2 = 7
F_Q8_PACK4 = 8
STAMP_TAG = 0x4E455743  # b"CWEN"; pairs with CWENR_STAMP_TAG in cwen.c

# (primary_suffix, partner_suffix): primary written first as IL_A
PAIR_SUFFIXES = (
    ("ffn_gate.weight", "ffn_up.weight"),
    ("attn_k.weight", "attn_v.weight"),
)

# Execution-order priority inside each transformer layer for sequential streaming.
_LAYER_ORDER = (
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_out.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
)
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def exec_sort_key(item: tuple[str, object]) -> tuple[int, int, int, str]:
    name = item[0]
    if name == "token_embd.weight":
        return (0, 0, 0, name)
    m = _BLK_RE.match(name)
    if m:
        layer = int(m.group(1))
        suf = m.group(2)
        sub = _LAYER_ORDER.index(suf) if suf in _LAYER_ORDER else len(_LAYER_ORDER)
        return (1, layer, sub, name)
    if name == "output.weight":
        return (3, 0, 0, name)
    return (2, 0, 0, name)


def align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


def default_out(gguf: Path) -> Path:
    if gguf.suffix.lower() == ".gguf":
        return gguf.with_suffix(".cwenr")
    return Path(str(gguf) + ".cwenr")


def pack_v2_tensor(raw: memoryview, ne0: int, ne1: int) -> bytes:
    nb = ne0 // QK4
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, nb, 18)
    out = np.zeros((ne1, nb, 20), dtype=np.uint8)
    out[:, :, 0:16] = src[:, :, 2:18]
    d_f32 = src[:, :, 0:2].copy().view(np.dtype("<f2")).astype(np.float32).reshape(ne1, nb)
    out[:, :, 16:20] = np.ascontiguousarray(d_f32).view(np.uint8).reshape(ne1, nb, 4)
    return out.reshape(-1).tobytes()


def pack_v3_tensor(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """Return (qs_blob, sc_f16_blob)."""
    nb = ne0 // QK4
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, nb, 18)
    qs = np.ascontiguousarray(src[:, :, 2:18]).reshape(-1).tobytes()
    sc = np.ascontiguousarray(src[:, :, 0:2]).reshape(-1).tobytes()
    return qs, sc


def pack_v4_pair(raw_a: memoryview, raw_b: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """Interleave two same-shape Q4_0 tensors: (qsA|qsB)*nblk, (scA|scB)*nblk."""
    nb = ne0 // QK4
    sa = np.frombuffer(raw_a, dtype=np.uint8).reshape(ne1, nb, 18)
    sb = np.frombuffer(raw_b, dtype=np.uint8).reshape(ne1, nb, 18)
    qs = np.empty((ne1, nb, 2, 16), dtype=np.uint8)
    qs[:, :, 0, :] = sa[:, :, 2:18]
    qs[:, :, 1, :] = sb[:, :, 2:18]
    sc = np.empty((ne1, nb, 2, 2), dtype=np.uint8)
    sc[:, :, 0, :] = sa[:, :, 0:2]
    sc[:, :, 1, :] = sb[:, :, 0:2]
    return qs.reshape(-1).tobytes(), sc.reshape(-1).tobytes()


def pack_v5_q40_pack4(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """4-row single-stream inline Q4_0: [ne1/4][nb] of 72B {f16 d[4], u8 qs[64]}."""
    nb = ne0 // QK4
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 // 4, 4, nb, 18)
    out = np.empty((ne1 // 4, nb, 72), dtype=np.uint8)
    out[:, :, 0:8] = src[:, :, :, 0:2].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 8)
    out[:, :, 8:72] = src[:, :, :, 2:18].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 64)
    return out.reshape(-1).tobytes(), b""


def pack_v5_q41_pack4(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """4-row single-stream inline Q4_1: [ne1/4][nb] of 80B {f16 dm[8], u8 qs[64]}."""
    nb = ne0 // QK4
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 // 4, 4, nb, 20)
    out = np.empty((ne1 // 4, nb, 80), dtype=np.uint8)
    out[:, :, 0:16] = src[:, :, :, 0:4].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 16)
    out[:, :, 16:80] = src[:, :, :, 4:20].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 64)
    return out.reshape(-1).tobytes(), b""


def pack_v5_q80_pack4(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """4-row single-stream inline Q8_0: [ne1/4][nb] of 136B {f16 d[4], i8 qs[128]}."""
    nb = ne0 // QK4
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 // 4, 4, nb, 34)
    out = np.empty((ne1 // 4, nb, 136), dtype=np.uint8)
    out[:, :, 0:8] = src[:, :, :, 0:2].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 8)
    out[:, :, 8:136] = src[:, :, :, 2:34].transpose(0, 2, 1, 3).reshape(ne1 // 4, nb, 128)
    return out.reshape(-1).tobytes(), b""


def pack_v5_q4k_pack2(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """2-row inline Q4_K (296B): pre-unpacks 6-bit scales[12] into sc[2][8], mn[2][8]."""
    nbk = ne0 // QK_K
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 // 2, 2, nbk, 144)
    out = np.empty((ne1 // 2, nbk, 296), dtype=np.uint8)
    out[:, :, 0:4] = src[:, :, :, 0:2].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 4)
    out[:, :, 4:8] = src[:, :, :, 2:4].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 4)
    s12 = src[:, :, :, 4:16].transpose(0, 2, 1, 3)  # [ne1/2, nbk, 2, 12]
    sc = np.empty((ne1 // 2, nbk, 2, 8), dtype=np.uint8)
    mn = np.empty((ne1 // 2, nbk, 2, 8), dtype=np.uint8)
    sc[:, :, :, 0:4] = s12[:, :, :, 0:4] & 0x3F
    mn[:, :, :, 0:4] = s12[:, :, :, 4:8] & 0x3F
    sc[:, :, :, 4:8] = (s12[:, :, :, 8:12] & 0x0F) | ((s12[:, :, :, 0:4] >> 6) << 4)
    mn[:, :, :, 4:8] = (s12[:, :, :, 8:12] >> 4) | ((s12[:, :, :, 4:8] >> 6) << 4)
    out[:, :, 8:24] = sc.reshape(ne1 // 2, nbk, 16)
    out[:, :, 24:40] = mn.reshape(ne1 // 2, nbk, 16)
    out[:, :, 40:296] = src[:, :, :, 16:144].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 256)
    return out.reshape(-1).tobytes(), b""


def pack_v5_q5k_pack2(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """2-row inline Q5_K (360B): pre-unpacks 6-bit scales[12] into sc[2][8], mn[2][8]."""
    nbk = ne0 // QK_K
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 // 2, 2, nbk, 176)
    out = np.empty((ne1 // 2, nbk, 360), dtype=np.uint8)
    out[:, :, 0:4] = src[:, :, :, 0:2].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 4)
    out[:, :, 4:8] = src[:, :, :, 2:4].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 4)
    s12 = src[:, :, :, 4:16].transpose(0, 2, 1, 3)  # [ne1/2, nbk, 2, 12]
    sc = np.empty((ne1 // 2, nbk, 2, 8), dtype=np.uint8)
    mn = np.empty((ne1 // 2, nbk, 2, 8), dtype=np.uint8)
    sc[:, :, :, 0:4] = s12[:, :, :, 0:4] & 0x3F
    mn[:, :, :, 0:4] = s12[:, :, :, 4:8] & 0x3F
    sc[:, :, :, 4:8] = (s12[:, :, :, 8:12] & 0x0F) | ((s12[:, :, :, 0:4] >> 6) << 4)
    mn[:, :, :, 4:8] = (s12[:, :, :, 8:12] >> 4) | ((s12[:, :, :, 4:8] >> 6) << 4)
    out[:, :, 8:24] = sc.reshape(ne1 // 2, nbk, 16)
    out[:, :, 24:40] = mn.reshape(ne1 // 2, nbk, 16)
    out[:, :, 40:104] = src[:, :, :, 16:48].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 64)
    out[:, :, 104:360] = src[:, :, :, 48:176].transpose(0, 2, 1, 3).reshape(ne1 // 2, nbk, 256)
    return out.reshape(-1).tobytes(), b""


def pack_v5_q6k_split(raw: memoryview, ne0: int, ne1: int) -> tuple[bytes, bytes]:
    """Pre-unpack Q6_K ql+qh into linear uint8 qs[ne1][nbk][256] (0..63) + 20B sc sidecar."""
    nbk = ne0 // QK_K
    src = np.frombuffer(raw, dtype=np.uint8).reshape(ne1 * nbk, 210)
    ql = src[:, 0:128]
    qh = src[:, 128:192]
    scales = src[:, 192:208]
    d = src[:, 208:210]

    qs = np.empty((ne1 * nbk, 256), dtype=np.uint8)
    for half in (0, 1):
        qlh = ql[:, half * 64 : (half + 1) * 64]
        qhh = qh[:, half * 32 : (half + 1) * 32]
        base = half * 128
        qs[:, base + 0 : base + 32] = (qlh[:, 0:32] & 0x0F) | (((qhh >> 0) & 3) << 4)
        qs[:, base + 32 : base + 64] = (qlh[:, 32:64] & 0x0F) | (((qhh >> 2) & 3) << 4)
        qs[:, base + 64 : base + 96] = (qlh[:, 0:32] >> 4) | (((qhh >> 4) & 3) << 4)
        qs[:, base + 96 : base + 128] = (qlh[:, 32:64] >> 4) | (((qhh >> 6) & 3) << 4)

    sc = np.zeros((ne1 * nbk, 20), dtype=np.uint8)
    sc[:, 0:16] = scales
    sc[:, 16:18] = d
    return qs.reshape(-1).tobytes(), sc.reshape(-1).tobytes()


def partner_name(name: str, a_suf: str, b_suf: str) -> str | None:
    if not name.endswith(a_suf):
        return None
    return name[: -len(a_suf)] + b_suf


def build_plan(tensors: list, ver: int) -> list[dict]:
    """Return ordered list of write plans."""
    by_name = dict(tensors)
    used: set[str] = set()
    plans: list[dict] = []

    if ver >= 4:
        for name, t in tensors:
            if name in used:
                continue
            if t.typ == T_Q4_0:
                paired = False
                for a_suf, b_suf in PAIR_SUFFIXES:
                    pn = partner_name(name, a_suf, b_suf)
                    if pn is None or pn not in by_name or by_name[pn].typ != T_Q4_0:
                        continue
                    ta, tb = t, by_name[pn]
                    if ta.ne0 != tb.ne0 or ta.ne1 != tb.ne1 or (ta.ne0 % QK4):
                        break
                    plans.append(
                        {
                            "kind": "pair",
                            "a": name,
                            "b": pn,
                            "ta": ta,
                            "tb": tb,
                            "ne0": ta.ne0,
                            "ne1": ta.ne1,
                        }
                    )
                    used.add(name)
                    used.add(pn)
                    paired = True
                    break
                if paired:
                    continue
                if t.ne0 % QK4:
                    continue
                kind = "q40_pack4" if (ver >= 5 and (t.ne1 % 4) == 0) else "solo"
                plans.append({"kind": kind, "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1})
                used.add(name)
            elif ver >= 5 and t.typ == T_Q4_1:
                if (t.ne0 % QK4) == 0 and (t.ne1 % 4) == 0:
                    plans.append(
                        {"kind": "q41_pack4", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1}
                    )
                    used.add(name)
            elif ver >= 5 and t.typ == T_Q4_K:
                if (t.ne0 % QK_K) == 0 and (t.ne1 % 2) == 0:
                    plans.append(
                        {"kind": "q4k_pack2", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1}
                    )
                    used.add(name)
            elif ver >= 5 and t.typ == T_Q5_K:
                if (t.ne0 % QK_K) == 0 and (t.ne1 % 2) == 0:
                    plans.append(
                        {"kind": "q5k_pack2", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1}
                    )
                    used.add(name)
            elif ver >= 5 and t.typ == T_Q6_K:
                if (t.ne0 % QK_K) == 0:
                    plans.append(
                        {"kind": "q6k_split", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1}
                    )
                    used.add(name)
            elif ver >= 5 and t.typ == T_Q8_0:
                if (t.ne0 % QK4) == 0 and (t.ne1 % 4) == 0:
                    plans.append(
                        {"kind": "q80_pack4", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1}
                    )
                    used.add(name)
    else:
        for name, t in tensors:
            if t.typ != T_Q4_0 or (t.ne0 % QK4):
                continue
            plans.append({"kind": "solo", "name": name, "t": t, "ne0": t.ne0, "ne1": t.ne1})
    return plans


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline GGUF -> CWENR sidecar")
    ap.add_argument("gguf", type=Path, help="source GGUF")
    ap.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="sidecar path (default: GGUF path with .cwenr suffix)",
    )
    ap.add_argument(
        "--sidecar-version",
        type=int,
        choices=(2, 3, 4, 5),
        default=5,
        help="CWENR sidecar format version to write (default: 5)",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the layout plan, write nothing")
    args = ap.parse_args()
    if not args.gguf.is_file():
        print(
            f"repack_q4: missing {args.gguf} (fetch the pinned weights: tools/download.sh)",
            file=sys.stderr,
        )
        return 1
    out = args.out or default_out(args.gguf)
    ver = args.sidecar_version
    align = 4096 if ver >= 5 else 64

    print(f"open {args.gguf}  -> CWENR v{ver}", flush=True)
    g = GGUF.open(args.gguf)
    want_types = (T_Q4_0, T_Q4_1, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0) if ver >= 5 else (T_Q4_0,)
    cand = [(n, t) for n, t in g.tensors.items() if t.typ in want_types]
    cand.sort(key=exec_sort_key if ver >= 5 else (lambda x: x[0]))
    print(f"repackable tensors: {len(cand)}", flush=True)
    plans = build_plan(cand, ver)
    counts: dict[str, int] = {}
    for p in plans:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"plans: {len(plans)}  {counts}", flush=True)

    entries: list[tuple] = []
    off = 0
    total = 0
    for pl in plans:
        kind = pl["kind"]
        ne0, ne1 = pl["ne0"], pl["ne1"]
        if ver == 2:
            nblk = (ne0 // QK4) * ne1
            nbytes = nblk * 20
            off = align_up(off, 64)
            entries.append(
                (pl["name"], ne0, ne1, off, nbytes, F_SOLO, T_Q4_0, pl, False, nbytes, 0)
            )
            off += nbytes
            total += nbytes
            continue
        if kind == "pair":
            nblk = (ne0 // QK4) * ne1
            qs_nb, sc_nb = nblk * 32, nblk * 4
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            off = align_up(off, 64)
            sc_off = off
            off += sc_nb
            entries.append(
                (pl["a"], ne0, ne1, qs_off, sc_off, F_IL_A, T_Q4_0, pl, False, qs_nb, sc_nb)
            )
            entries.append(
                (pl["b"], ne0, ne1, qs_off, sc_off, F_IL_B, T_Q4_0, pl, True, qs_nb, sc_nb)
            )
            total += qs_nb + sc_nb
        elif kind == "q40_pack4":
            nblk = (ne0 // QK4) * ne1
            qs_nb, sc_nb = nblk * 18, 0
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, 0, F_PACK4, T_Q4_0, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb
        elif kind == "q41_pack4":
            nblk = (ne0 // QK4) * ne1
            qs_nb, sc_nb = nblk * 20, 0
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, 0, F_Q41_PACK4, T_Q4_1, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb
        elif kind == "q4k_pack2":
            nbk = (ne0 // QK_K) * (ne1 // 2)
            qs_nb, sc_nb = nbk * 296, 0
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, 0, F_Q4K_PACK2, T_Q4_K, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb
        elif kind == "q5k_pack2":
            nbk = (ne0 // QK_K) * (ne1 // 2)
            qs_nb, sc_nb = nbk * 360, 0
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, 0, F_Q5K_PACK2, T_Q5_K, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb
        elif kind == "q6k_split":
            nbk = (ne0 // QK_K) * ne1
            qs_nb, sc_nb = nbk * 256, nbk * 20
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            off = align_up(off, 64)
            sc_off = off
            off += sc_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, sc_off, F_Q6K_SPLIT, T_Q6_K, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb + sc_nb
        elif kind == "q80_pack4":
            nblk = (ne0 // QK4) * ne1
            qs_nb, sc_nb = nblk * 34, 0
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            entries.append(
                (pl["name"], ne0, ne1, qs_off, 0, F_Q8_PACK4, T_Q8_0, pl, False, qs_nb, sc_nb)
            )
            total += qs_nb
        else:
            nblk = (ne0 // QK4) * ne1
            qs_nb, sc_nb = nblk * 16, nblk * 2
            off = align_up(off, align)
            qs_off = off
            off += qs_nb
            off = align_up(off, 64)
            sc_off = off
            off += sc_nb
            nm = pl["name"] if kind == "solo" else pl["a"]
            entries.append((nm, ne0, ne1, qs_off, sc_off, F_SOLO, T_Q4_0, pl, False, qs_nb, sc_nb))
            total += qs_nb + sc_nb

    print(f"payload ~= {total / (1024**3):.2f} GiB  -> {out}", flush=True)
    if args.dry_run:
        return 0

    header_size = 32
    dir_bytes = len(entries) * ENT_SIZE
    data_base = align_up(header_size + dir_bytes, align)
    src_pages = (args.gguf.stat().st_size + 4095) // 4096
    tmp = out.with_suffix(out.suffix + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<IIQ", ver, len(entries), data_base))
            f.write(struct.pack("<II", STAMP_TAG, src_pages))
            for ent in entries:
                name, ne0, ne1, a, b, flags, dtype = ent[:7]
                nb = name.encode("utf-8")
                if len(nb) >= 96:
                    raise ValueError(name)
                rec = bytearray(ENT_SIZE)
                rec[0 : len(nb)] = nb
                if ver == 2:
                    struct.pack_into("<iiQQII", rec, 96, ne0, ne1, a, b, 0, 0)
                else:
                    struct.pack_into(
                        "<iiQQII", rec, 96, ne0, ne1, a, b, flags, dtype if ver >= 5 else 0
                    )
                f.write(rec)
            pad = data_base - f.tell()
            if pad:
                f.write(b"\0" * pad)

            for i, ent in enumerate(entries):
                name, ne0, ne1, a, b, flags, _dtype, pl, _is_b, qs_nb, sc_nb = ent
                if ver == 2:
                    target = data_base + a
                    if f.tell() < target:
                        f.write(b"\0" * (target - f.tell()))
                    blob = pack_v2_tensor(pl["t"].data, ne0, ne1)
                    assert len(blob) == b
                    f.write(blob)
                elif flags == F_IL_B:
                    pass
                else:
                    if flags == F_IL_A:
                        qs, sc = pack_v4_pair(pl["ta"].data, pl["tb"].data, ne0, ne1)
                    elif flags == F_PACK4:
                        qs, sc = pack_v5_q40_pack4(pl["t"].data, ne0, ne1)
                    elif flags == F_Q41_PACK4:
                        qs, sc = pack_v5_q41_pack4(pl["t"].data, ne0, ne1)
                    elif flags == F_Q4K_PACK2:
                        qs, sc = pack_v5_q4k_pack2(pl["t"].data, ne0, ne1)
                    elif flags == F_Q5K_PACK2:
                        qs, sc = pack_v5_q5k_pack2(pl["t"].data, ne0, ne1)
                    elif flags == F_Q6K_SPLIT:
                        qs, sc = pack_v5_q6k_split(pl["t"].data, ne0, ne1)
                    elif flags == F_Q8_PACK4:
                        qs, sc = pack_v5_q80_pack4(pl["t"].data, ne0, ne1)
                    else:
                        t = pl["t"] if pl["kind"] == "solo" else pl["ta"]
                        qs, sc = pack_v3_tensor(t.data, ne0, ne1)
                    assert len(qs) == qs_nb and len(sc) == sc_nb
                    for blob, doff in ((qs, a), (sc, b)):
                        if not blob:
                            continue
                        target = data_base + doff
                        if f.tell() < target:
                            f.write(b"\0" * (target - f.tell()))
                        f.write(blob)
                if (i + 1) % 25 == 0 or i + 1 == len(entries):
                    print(f"  {i + 1}/{len(entries)}  {name}", flush=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(
        f"done {out}  {out.stat().st_size / (1024**3):.2f} GiB  n={len(entries)} v{ver} {counts}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
