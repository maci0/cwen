# Q6_K lm_head on AVX-512: results

*2026-12-03. Option 1 from IDEAS.md, per docs/Q6K_EXERCISE.md. Machine:
Ryzen 9 8940HX (Zen 4, 16c/32t, 2 CCD), 30 GB DDR5, shared desktop with
background load (bkey-remap spins one core; browsers). All A/B numbers are
interleaved, same-window, arm order flipped per round. Bench phases under
systemd-run --user --scope -p MemoryMax=20G. Raw logs: .scratch/q6/logs/.*

## 2026-12-24 upstream integration and every-width coverage

The branch integrated current upstream at `cfdb7a8d`. Its tiled dispatch already
covers B=9..16 as full strips plus a remainder. This follow-up changes the test
harness rather than adding another decoder:

- `bench_spec` checks every B=9..16 against independent `gemv` calls for native
  Q6_K and CWENR v5 Q6_KRS, in addition to the existing B=1..8 sweep.
- The block sweep includes B=9. An optional third `BLOCK_B` argument selects one
  width, and `-1` skips the block sweep for GEMV-only runs.
- Q5_KR2 has a separate 2e-4 absolute tolerance for scalar versus vector FP32
  reduction order. Both ISAs showed the same maximum discrepancy, 0.000183105.
  Every other layout retains the 1e-4 bound.

Correctness results:

- Native Q6_K: 48/48 independent-GEMV checks passed on AVX-512 and AVX2.
- CWENR v5 Q6_KRS: 48/48 passed on AVX-512 and AVX2.
- CWENR v5 with `CWEN_FAST_INT8=1`: 48/48 passed on AVX-512.
- `make gate`: 5/5 goldens passed and the pinned decode chain was deterministic.
- Sequential CWENR v5 checks using the `spec_e2e.py` server and corpus: all
  five cases produced identical plain, d8, and d3 token streams.
- Focused B=9 block: serial 8989.8 ms, block 3969.6 ms, 2.26x.

The original December 3 implementation and measurements below are preserved as
the historical record.

## What was built

1. `dot_q6_K` AVX-512 branch (cwen.c). 16 lanes span exactly one 16-weight
   scale group. Per 128-weight half, 3 chunk loads serve all 8 groups;
   nibble/high-bit assembly in vector registers replaces the AVX2 branch's
   scalar `_mm256_setr_epi32` per 8 weights. 8 accumulators, one reduction
   per row. Activation prefetch dropped (20 KB, resident after row 0).
2. `dot_q6_bcol` for B=2..8 (cwen.c). Each 16-weight group decodes to one
   vector, then FMAs against every activation column. One accumulator per
   column. B is compile-time via the gemvb dispatch switch, so the
   accumulator array allocates to registers; B=1 and B=9..16 kept the
   per-column path in this revision (B>8 proven correct by bench_spec).
3. bench_spec: every tensor checked at B=1..8 (odd sizes included),
   output.weight also at B=9,16, against B independent gemv calls.
   Tolerance stated explicitly in code, comments, and output: 1e-4 abs,
   reduction order differs per path, not bitwise.

## Assembly (objdump of the shipping -O3 -flto binary)

- Nibble OR + high-bit join compiles to one `vpternlogq` per group; byte
  shifts `vpsrlw/vpsllw`, centering `vpaddb` with 0xe0. No scalar inserts.
- Single-column: 8 accumulators in zmm, activation loads folded into FMA
  memory operands, next-superblock `prefetchnta` present, no stack traffic
  in the loop. GCC rotates accumulators into dead weight registers.
- bcol B=8: one decode sequence per group, then 8 `vfmadd231ps` against 8
  activation pointers; 8 accumulators in zmm14-zmm21; scale broadcast
  (movsx + cvtsi2ss + mulss + broadcast) hoisted per group, outside the
  column section; one reduction tree per column at the tail. No spills.
- Per-B specialization confirmed in the binary (B=6 instance shows 6 FMAs
  per decoded vector).
- Surprise: GCC interleaves the two 128-weight halves' group streams in
  the unrolled body rather than scheduling them linearly, and fuses the
  and/or logic into ternlog on its own.

## Correctness gates (all on the final history)

- `make verify AVX512=1`: 5/5 goldens PASS. output.weight max_abs
  1.43e-06 (tol 1e-4 abs primary).
- `make verify` (AVX2 build): 5/5 PASS, AVX2 path untouched.
- `make bench-spec AVX512=1`: builds; bench_spec run: 42 GEMVB checks
  PASS (5 tensors x B=1..8 + output.weight B=9,16), SNAP PASS, BLOCK
  PASS (block beats serial at B=2,4,8 on both binaries).
- `make gate`: 5/5 goldens, pinned chain `17 15 17 15 95859 17 15 17`
  intact (reduction-order change flips no pinned argmax), deterministic.
- `tools/spec_e2e.py --quick`: PASS; spec streams identical to plain on
  every case; acceptance healthy (avg kept 1.43-8.00 at d8).
- Token streams: MTP and DFlash2 64-token runs, baseline vs candidate
  byte-identical (6/6 rounds).
- Decode-mapping proof pre-model: 200 random rows vs f64 scalar
  reference, max abs deviation 0.09 against an f32 reduction bound of
  7.2e3 on that data (.scratch/q6/test_q6k.c).

## Measurements

lm_head single sweep (bench_q4_gemv, golden/output_weight, 10 iters,
median of 5 interleaved rounds). Absolute ms moves with machine load;
the ratio is the signal:

- Default env (production re-exec config): baseline 94.6-98.8 ms,
  candidate 55.2-56.0 ms. **1.72x.** Effective weight bandwidth
  10.9 -> 18.8 GB/s of 1.043 GB streamed.
- Repo bench env (OMP_NUM_THREADS=16 PROC_BIND=close PLACES=cores, the
  median_bench.py environment): baseline 540.2-545.3, candidate
  194.7-195.3 ms. **2.77x.** Same binaries; see the OMP note below.

gemvb output.weight (bench_spec, per-round min over 3 rounds):
- B=1: 66.3 -> 25.8 ms (2.6x)
- B=2: 123.3 -> 24.9 ms (4.9x)
- B=4: 246.2 -> 28.8 ms (8.5x)
- B=8: 493.8 -> 50.8 ms (9.7x)
- Per-column fallback (candidate, B=9): 133 ms; bcol B=8 is 50.8 ms, so
  the unpack-once win and the fallback cost are both visible.

Verify block vs serial forwards (bench_spec BLOCK, whole-model):
- B=2: 722.7 -> 625.7 ms block (1.15x)
- B=4: 1036.5 -> 807.1 (1.28x)
- B=8: 1724.2 -> 1365.5 (1.26x)

MTP draft head (CWEN_SPEC_DEBUG timers, 64-token -d 8 runs, per-60-draft
totals, interleaved):
- r1: 3.75s -> 1.70s (2.21x)
- r2: 4.07s -> 1.91s (2.13x)
- r3: 4.70s -> 4.47s (1.05x; machine slowed mid-round, both arms)

End-to-end wall, 64-token -d 8 spec decode incl. load+prefill, 3 rounds
interleaved (means):
- DFlash2: base 184.3s, cand 165.6s. **+11.3%** (rounds: +16.1, +7.9,
  +10.0; 3/3 positive)
- MTP: base 176.5s, cand 170.5s. **+3.5%** (rounds: +3.3, +13.2, -5.9;
  r3 inverted by drift)
- Serial (adjacent-pair n=40-n=8 estimator): wash, medians base 1.55
  cand 1.56 tok/s across 6 rounds. Expected: lm_head is 2-6% of a serial
  token here. Not slower anywhere.

## Original kill criterion (2026-12-03): does not fire

Microbenchmark confirms the work reduction (1.7-2.8x single column,
2-10x batched). End-to-end, the candidate is faster wherever the head's
share is material (DFlash2 +11.3%, MTP head 2.2x, verify blocks
1.15-1.28x) and never reliably slower. Kept.

## The OMP_PROC_BIND finding (matters for this box)

On this machine, exporting OMP_PROC_BIND=close (as median_bench.py and
idea_bench.py do) makes the engine ~7x slower than default. Root cause:
libgomp binds the main thread to its place at startup; cwen_omp_init's
re-exec then inherits a one-CPU affinity mask, and the child reports
"Number of places reduced from 16 to 1" and runs the whole team on one
place. The re-exec only avoids this when the parent never initialized
GOMP with a bind policy, i.e. when the env was NOT pre-set. Production
./cwen (no preset env) takes the fast path. Pre-existing repo/box
interaction, not this change; both A/B arms always shared one config.
Worth fixing the bench tools to stop pre-setting bind vars on shared
boxes, or making the re-exec scrub its inherited affinity.

2026-12-10 resolution: `cwen_omp_init` now skips re-exec when the caller
already supplied both a bind policy and a place list. The initial libgomp
placement remains intact, and the production no-preset path still re-execs.
`cwen --check-omp` exposes actual worker placement; `make flagship-affinity`
regresses both configurations. The integrated `tools/flagship_ab.py` runner
sets the complete environment before startup and requires placement proof for
both A/B binaries.

Verification on the tooling working tree: AVX-512 and AVX2 goldens each passed
5/5, `make gate` preserved the pinned token chain and determinism, and
`tools/spec_e2e.py --quick` passed all stream-equality gates. The integrated
runner was exercised end to end with a temporary K16 fake engine, including
AB/BA order, JSON checkpoints, MEAS-B rejection, and divergent-stream failure.
At this 2026-12-10 tooling gate no admitted old/new performance run had started.

## 2026-12-19 clean MEAS-B flagship: the 10% claim fails

The integrated runner completed 42 clean DFlash2 frames: seven workloads,
three interleaved old/new repetitions, and 64 generated tokens. All 21 paired
token streams were identical. Acceptance counts were identical across all six
arms. The formal paired whole-corpus reductions were +4.8640%, +2.5969%, and
+2.4171%. The median was **+2.5969%**, below the predeclared 10% threshold.
The claim fails and the threshold stays fixed.

| workload | old median s | new median s | reduction |
|---|---:|---:|---:|
| repeat | 115.251800 | 108.864692 | +5.5419% |
| strawberry | 56.312353 | 46.896474 | +16.7208% |
| code | 69.778709 | 58.382773 | +16.3315% |
| count | 81.955236 | 75.947729 | +7.3302% |
| prose | 75.603076 | 65.808075 | +12.9558% |
| long-repeat | 276.196599 | 280.588499 | -1.5901% |
| long-code | 560.958350 | 554.847176 | +1.0894% |

Six workload medians improved. `long-repeat` regressed, and `long-code` gained
only 1.0894%. The long workloads dominate the corpus total and did not carry
the isolated Q6_K gain through to 10%.

Admission measured 87.90 W minimum sustained power and 350.8 GB/s standalone
triad. The browser monitor and postflight were clear. The earlier
browser-contended run is excluded from the public claim.

Public raw frame arrays, acceptance counts, load/RSS, provenance, and the fixed
claim threshold are in `data/meas_b_2026-12-19_dflash2.json`. The complete
mode-by-mode record is `docs/MEAS_B_20261219.md`. Full flagship completion
still requires independent Zen 4 or Zen 5 reproduction and the owner defense.

## 2026-12-19 clean secondary MEAS-B results

Verify, MTP, and serial decode were measured separately under fresh admission.
Verify median paired block-time reductions are +0.9003% at B=2 (mixed rounds),
+4.0000% at B=4, and +13.7417% at B=8. MTP's median paired whole-corpus
reduction is 6.612812%, with all seven workload medians positive and 21/21
token comparisons identical. Serial's median paired reduction is 1.572655%,
with paired rounds +1.572655%, -0.420689%, and +4.847467%; every per-workload
median improved and all 21 token comparisons matched.

Raw arrays and acceptance evidence are in
`data/meas_b_2026-12-19_secondary.json`.

## Upstream PR #21: B=9..16 verification merged (2026-12-28)

Ian selected the tiled dispatch on 2026-12-19. The tile subsequently landed
upstream before [PR #21](https://github.com/maci0/cwen/pull/21), `q6k: cover
every B=9..16 in bench_spec`. PR #21 merged at 2026-12-28T02:18:36Z. Its merge
commit and current upstream `main` are
`1b53d3d2d7879d81ce726b8603edc465c101aa55`. It is a correctness/test
follow-up with no production kernel changes and no new model-wide performance
claim.

PR #21 adds every-B=9..16 independent-GEMV coverage for native Q6_K and CWENR
v5 Q6_KRS, B=9 whole-block coverage, an optional third `BLOCK_B` argument, and
`-1` to skip the block sweep for GEMV-only runs. Q5_KR2 has a separate 2e-4
absolute tolerance for scalar/vector FP32 reduction order; every other layout
keeps 1e-4.

Reported gates: native Q6_K 48/48 and Q6_KRS 48/48 on each of AVX-512 and
AVX2; fast-int8 Q6_KRS 48/48 on AVX-512; `make gate`; and five sequential
CWENR v5 `spec_e2e` cases with identical plain/d8/d3 streams. The focused B=9
block result of 8989.8 -> 3969.6 ms (2.26x) is only the recorded break-even
check, not a model-wide result.

The fallback measurements above and all 2026-12-19 model measurements describe
the revisions tested before the upstream tile. They remain historical evidence,
not current-upstream timings. New publishable performance measurements require
separately approved admission.
