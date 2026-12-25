# Changelog

Lab notebook for the Qwen3.8-27B decode-throughput loop.

## 2026-12-12: v0.2.0 to v0.5.0 CPU-cycle, memory, and tok/s optimization series

Four-milestone optimization pass across `run.c` verified on full 27B geometry (2-vCPU Xeon @ 2.30 GHz, AVX2+FMA+F16C, warm page cache, `ctx=4096`) with 0 compiler/cppcheck warnings, reproducible builds, and bit-exact token output:

- **v0.2.0**: Pure SIMD vector unpack + 2-row blocking for `Q5_K`/`Q6_K`, full AVX2 SIMD for `Q4_0RS`/`Q4_0RSI`/`Q8_0`, strip-chunked 2-row x B-col unpack-once `gemvb` (eliminating the `B=9` cliff), fixed `exp512` underflow (`-INFINITY` for `x <= -88.03f`), added Cephes `exp256`/`silu256`, 2-pass row-major fused `gdn_step`, SoA SIMD `conv1d_update`, 6x-less-Vcache `attention_heads_kv`, zero-GEMV `gdn_replay_prefix` spec rollback, compacted `L_FULL=16` lazy FP16 KV and `L_LIN=48` GDN state, aliased `B_arena` block scratch, -95.8% static BSS (`35.34 -> 1.48 MiB`), and `CWEN_STREAM` weight streaming.
- **v0.3.0**: Single-region fused OpenMP layer dispatch (`qkv+z+a+b`, `wq+wk+wv`, `gate+up+silu`) + inline residual add (`ssm_out`, `wo`, `ffn_down`), CWENR v4 AVX2 vectorized `f16` scale loads, opt-in `CWEN_FAST_INT8=1` (`vpmaddubsw`/`vpmaddwd` AVX2, `vpdpbusd` AVX-512 VNNI), L1d-resident `Bc=64` online tiled Flash-style attention softmax (0 B `Attn_ag`), and `CWEN_KV_Q8=1` lazy quantized KV (-93.4% vs FP32).
- **v0.4.0**: `CWEN_SREC_F16=1` (72 vs 144 MiB `Srec`/`SnapS`, `SNAP pair` 27.17 ms = 4.95x vs v0.1.0), sub-block `CWEN_STREAM=1` + 4k-row `lm_head` strips (**141.3-144.6 MiB** full 27B Peak RSS, -92.8% vs v0.1.0), and full-model `CWEN_FAST_INT8=1` covering `Q4_1` (`ffn_down`), `Q5_K` (`ssm_out`), and batched `gemvb`.
- **v0.5.0**: `Q8_K` 256-weight integer superblock dot products for `Q6_K` (`output.weight`: 701.9 -> 98.2 ms at B=1, **16.98x** at B=16) and `Q5_K` (`ssm_out`: 22.0 -> 3.76 ms at B=1) plus 4-row `Q4_0`/`Q4_1` INT8 blocking. Warm-cache 2T 27B decode throughput jumped from **0.213 tok/s** (`v0.1.0`) to **0.348 tok/s** (1.63x, exact FP32), **0.593 tok/s** (2.78x, `FAST_INT8+SREC_F16+KV_Q8`, `cos = 0.999983`), and **0.434 tok/s** (2.03x faster than v0.1.0 resident) at **144.3 MiB Peak RSS** (`CWEN_STREAM=1`).
- **v0.6.0**: Multi-sequence batched decode (`-b B` / `CWEN_BATCH=B`, `B=1..8`) sharing one weight sweep via `gemvb` with shared-prefix prefill and `KV_SINK_TOKS=4` FP16 attention-sink protection for `CWEN_KV_Q8=1`, plus deep research synthesis in `docs/RESEARCH_NOTES.md`. Aggregate 2T 27B decode reached **0.897 tok/s** (exact FP32 `B=4`, 4.21x vs `v0.1.0`), **1.138 tok/s** (`INT8+F16+Q8` `B=8`, **5.34x** vs `v0.1.0`), and **1.061 tok/s** streaming `B=8` (**4.98x** vs `v0.1.0` resident) in **698.9 MiB Peak RSS** (-64.5%), with 100% bit-exact tokens across every sequence vs `B=1`.
- **v0.7.0**: CPU L1/L2/L3 cache residency from `maci0/cachelm` (strict NTA weight prefetch under `CWEN_RESIDENCY=1`, 8-line NTA layer-boundary kick, pre-`memset` `MADV_HUGEPAGE`, hot-state-first `mlock`, T0 prefetch on hot KV/GDN rows, `.text.hot` I-cache packing), hoisted `BlockMask` activation sparsity (`CWEN_ACT_SPARSITY`, +48.3% on 50%-sparse `Q4_1`), `Sparse-V` `1e-6` online attention skipping, sysfs physical-core topology discovery (`CWEN_PIN_CORES=1`), and DSpark confidence-scheduled spec draft trimming (`CWEN_DSPARK_MIN_SURV`). Verified via `1 -> 100B` per-function microbenchmarks (`23.57 GF/s`, `0.098 cyc/op` on `Q6_K B=8`, **12.54x** vs `v0.1.0`) and Valgrind Callgrind (`--cache-sim=yes`): **-84.3% instructions (`Ir`: 389.6M -> 61.0M, 6.39x)**, **-66.7% data reads (`Dr`)**, **-45.3% L1d read misses (`D1mr`)**, with SVG FlameGraphs (`docs/assets/flamegraph_v010.svg` vs `flamegraph_v070.svg`).
- **v0.8.0**: Vectorized IEEE-754 `double` accumulation in `rmsnorm` (`4.20 -> 10.06 GF/s`, 2.40x) and `l2norm_rows` (`4.19 -> 8.47 GF/s`, 2.02x), fast `rope_apply` (`4.96 -> 24.53 GF/s`, 4.95x, `0.094 cyc/op`), FlashDecoding split-K parallel long-context attention (`ntok >= 1024`), asymmetric `CWEN_KV_PQ4=1` (`Q8_0` K + 4.5 bpe Givens-rotated Lloyd-Max `PlanarQuant` V with FP16 sinks and boundary layers, plain==SPEC and B=4==B=1 bit-exact), Callgrind down to **59.5M Ir (-84.7%, 6.54x fewer)** and **40.00 GF/s (`0.058 cyc/op`)** on `Q6_K B=8`, plus a 12-chapter interactive Three.js 3D visual walkthrough (`docs/visual-walkthrough/index.html`) and GitHub Pages site (`docs/index.html` at `https://maci0.github.io/cwen/`).
- **v0.9.0**: DAMP mixed-precision GDN recurrent state (`CWEN_SREC_DAMP=1`, arXiv:2608.27513: top-16 key-energy rows in FP16 + 112 rows in `Q8_0`, cutting `Srec` RAM by **-70.2%** from `144 -> 42.9 MiB` and driving full 27B streaming Peak RSS down to **117.2 MiB (-94.0% vs v0.1.0)**; plain==SPEC and B=4==B=1 bit-exact), DeltaS GDN-drift guided KV cache eviction (`CWEN_KV_BUDGET=N`, Kwon et al. 2026: O(1) bounded memory & latency at 256K/1M context), zero-shift circular ring buffer `Cpos[L_LIN]` in `conv1d_update_state` (3x fewer `Cstate` writes), Agent-Loop Prefix Resume (`CWEN_PREFIX_CACHE=1`) in `server_loop` (bit-exact prefix hit & suffix extension), Newton-Raphson reciprocal `sigmoid256`/`512` + 2x-unrolled `silu_vec`/`silu_mul`, and raised `MAX_SEQ` to **1,048,576 (1M tokens)** with heap-allocated token buffers, benchmarked across **262,144 (256K native)** and **1,048,576 (1M via YaRN 262144,4)** (`docs/assets/v090_long_ctx_256k_1m.svg`, `docs/assets/flamegraph_v090.svg`).
- **v0.10.0**: **CWENR v5 sidecar format** (`tools/repack_q4.py --sidecar-version 5`) with forward-pass execution-order tensor sorting + 4 KiB page alignment (`MADV_SEQUENTIAL` streaming), single-stream inline 4-row tiles `Q4_0R4` (`72 B`, 0% size overhead: **1.38x faster** than GGUF / **1.58x faster** than CWENR v4 on `INT8`, **1.17x** on FP32) and `Q4_1R4` (`80 B`, 0% size overhead, covers all 64 `ffn_down` layers: **1.35x faster** on `INT8`, **1.21x** on FP32), pre-unpacked `Q6_KRS` (`output.weight`: **1.57x faster** on exact FP32, **1.49x faster** on `INT8` with `0.00e+00` bit-exact error), hardware-prefetcher-friendly inner loops (removing inner-loop `prefetchnta` yielded 2.38x on `Q4_0R4`), reverted AVX2 `sigmoid256` from `rcp256_nr` to `_mm256_div_ps` (+6-7% on Haswell/Broadwell), and Unsloth Dynamic 3.0/3.1 inspired **`CWEN_DYNAMIC_INT8=1`** (runs fast `Q8_0` INT8 on `Q4_0`/`Q4_1` projections while keeping Qwen3.8's quantization-sensitive `Q5_K` `ssm_out` and `Q6_K` `output.weight` exact FP32). Added CWENR v5 benchmark chart (`docs/assets/v0100_cwenr_v5.svg`) and Unsloth Dynamic 2.0/3.0/3.1 deep research synthesis in `docs/RESEARCH_NOTES.md`.
- **v0.11.0**: **Native GGML `T_Q4_K` (type 12) + CWENR v5 `Q4_KR2`** (`CWENR_F_Q4K_PACK2=6`) unlocking **Unsloth Dynamic 3.0/3.1 `UD-Q4_K_XL` / `Q4_K_M` / `Q4_K_S` GGUFs** natively in `cwen` (including `embed_token_to`, `gemv`, `gemvb`, `CWEN_DYNAMIC_INT8=1`, `tools/gguf_util.py`, and `tools/repack_q4.py`). `block_q4_kr2` (`296 B`, +2.8% size) packs 2 rows inline in 1 sequential stream with pre-unpacked 6-bit scales/mins: `Q4_K` (`10240x5120`) reaches **`2.11 ms` (`14.0 GB/s` on 2 vCPUs, 1.40x vs native `Q4_K`, `0.00e+00` bit-exact)** on `Q8_K` INT8 and **`4.23 ms` (1.36x)** on exact FP32; `ffn_down` (`5120x17408`) reaches **`3.98 ms` (`12.6 GB/s`, 1.21x)** on INT8 and **`7.77 ms` (1.30x)** on FP32 (`docs/assets/v0110_q4k_unsloth.svg`).
- **v0.12.0**: **CWENR v5 `Q5_KR2` (`CWENR_F_Q5K_PACK2=7`) + Unpack-Once 2-Row x B-Col `gemvb` (`B<=8`)**, bringing CWENR v5 to **100% coverage** of all quantized weight matrices (`Q4_0R4`, `Q4_0RSI`, `Q4_1R4`, `Q4_KR2`, `Q5_KR2`, `Q6_KRS`). `block_q5_kr2` (`360 B`, +2.3% size) repacks all 48 `ssm_out` layers (and Unsloth `Q5_K` layers) into a single sequential stream with pre-unpacked 6-bit scales/mins: **`1.40 ms` vs `3.83 ms` (2.73x faster, `0.00e+00` bit-exact)** on `Q8_K` INT8 and **`3.38 ms` vs `4.92 ms` (1.45x faster)** on exact FP32 (also accelerating `CWEN_DYNAMIC_INT8=1`). Unpack-once 2-row x B-col `gemvb` for `Q4_K`, `Q4_KR2`, `Q5_KR2`, and `Q6_KRS` reaches **`71.7 GF/s`** (`1.46 ms/tok`, **2.40x agg**, `0.00e+00` vs `B=1`) on `Q6_KRS B=8`, **`51.6 GF/s`** on `Q4_KR2 B=8`, and **`51.5 GF/s`** on `Q5_KR2 B=8` (`docs/assets/v0120_q5kr2_bcol.svg`).
- **v0.13.0**: **Unpack-Once 4-Row x B-Col `gemvb` (`B<=8`) for CWENR v5 `Q4_0R4`/`Q4_1R4` + End-to-End Fused CWENR v5 Layer Dispatch** (`mlp`, `layer_linear`, `layer_full`). `dot_q4_0r4_4row_bcol_q8` and `dot_q4_1r4_4row_bcol_q8` unpack each 72B/80B 4-row tile once across up to 8 batch columns, reaching **`95.7 GF/s`** (`1.10 ms/tok`, **1.77x**, `0.00e+00` bit-exact vs `B=1`) on `Q4_0R4` (`10240x5120`) and **`95.5 GF/s`** (`1.87 ms/tok`, **2.03x**, `0.00e+00`) on `Q4_1R4` (`5120x17408`) on 2-vCPU AVX2. Added `mlp_down_omp` and fused CWENR v5 multi-row dispatch (`T_Q4_0R4`, `T_Q4_1R4`, `T_Q4_KR2`, `T_Q5_KR2`, `T_Q4_K`) into `mlp()`, `layer_linear()`, and `layer_full()`, eliminating the single-row scalar fallback across all 64 `ffn_down` layers (`44.09 -> 6.31 ms` **6.99x** exact FP32, `44.09 -> 3.85 ms` **11.44x** INT8, saving **~2.58 s/tok** across 64 layers; `docs/assets/v0130_r4_bcol_fused.svg`).
- **v0.14.0**: **Native 512-bit AVX-512 VNNI (`vpdpbusd %zmm`) for CWENR v5 + Callgrind & FlameGraph Refresh**. Added true 512-bit ZMM `_mm512_dpbusd_epi32` fast paths (64 weights per instruction) to `dot_q4_0r4_4row_q8`, `dot_q4_1r4_4row_q8` (2-block unrolled), `dot_q4_kr2_2row_q8k`, `dot_q5_kr2_2row_q8k`, and `dot_q6_krs_2row_q8k` (4 ZMM `vpdpbusd` per 256-weight superblock; 72 native ZMM `vpdpbusd` instructions verified under `-DCWEN_AVX512 -Werror`). Refreshed Valgrind Callgrind (`--cache-sim=yes`) on the identical 97M-op multi-kernel workload with CWENR v5 + unpack-once B-col: **`Ir = 49.14M` (-87.4% vs `v0.1.0` `389.62M`, 7.93x fewer instructions)**, **`Dr = 44.30M` (-67.2%, 3.05x fewer)**, and **`D1mr = 1.36M` (-48.9%, 1.96x fewer L1d read misses)** (`docs/assets/v0140_callgrind_vnni.svg`, `docs/assets/flamegraph_v0140.svg`).
- **v0.15.0**: **CWENR v5 `Q8_0R4` (`CWENR_F_Q8_PACK4=8`, 0% size overhead) + FR-Spec Draft `lm_head` Masking (`CWEN_SPEC_TOPV=N`) + 3D Walkthrough Refresh**. Added `block_q8_0r4` (`136 B`, 4-row inline `Q8_0` for Unsloth Dynamic 3.1 sensitive layers) with exact `int8 x int8` AVX2 `sign_epi8` + 512-bit AVX-512 VNNI + unpack-once 4-row x B-col `gemvb` (`tools/repack_q4.py --sidecar-version 5`): `Q8_0 (5120x5120)` jumps from `2.03 ms` GGUF FP32 to **`1.82 ms` (1.12x)** FP32, **`1.24 ms` (42.3 GF/s, 1.64x)** INT8 `B=1`, and **`88.2 GF/s` (`0.59 ms/tok`, 2.08x, `0.00e+00` bit-exact vs `B=1`)** at `B=8` (kept exact FP32 under `CWEN_DYNAMIC_INT8=1`). Added opt-in lossless FR-Spec `CWEN_SPEC_TOPV=N` masking for `dflash_draft` and `mtp_draft` `lm_head`, accelerating `Q6_KRS` (`248320x5120`) draft head by **7.03x** (`64.30 -> 9.14 ms`, `0.00e+00`) at `B=1` and **7.52x** (`261.11 -> 34.73 ms`, saving `226 ms/round`) at `B=8` (`docs/assets/v0150_q8r4_frspec.svg`). Updated 3D Three.js visual walkthrough (`docs/visual-walkthrough/index.html`) through `v0.15.0`.
- **v0.16.0**: **System I/O, Kernel Overhead (-48.7% syscall time), Streaming OMP Fusion, Static BSS (-20.5%), & Repeatable Chart Generator**. Eliminated `madvise` TLB shootdown storm on tiny `< 256 KiB` 1D tensors (`madvise_range`), raised streaming `lm_head` strip `4096 -> 8192` and dropped redundant trailing `madvise`, fused `mlp()` under `CWEN_STREAM=1` into one OpenMP team (eliminating 192 extra OMP forks/token), and unioned disjoint `Q8act_blk`/`Q8k_act_blk` (`-598 KiB` static BSS: `2.78 -> 2.21 MiB`). Measured on 3-token streaming decode (2-vCPU Xeon AVX2, n=3 median, bit-exact): **wall `7.136 -> 6.461 s` (-9.5%, +10.5% tok/s, stdev `0.096 s`)**, **kernel `sys` `2.679 -> 2.223 s` (-17.0%)**, **`minflt` `719,444 -> 523,812` (-27.2%, 195K fewer faults)**, **syscall time `1.001 -> 0.513 s` (-48.7%, `madvise` -36.9%, `futex` -54.8% time)**, Peak RSS `117.0-119.5 MiB` (-94.0% vs `v0.1.0`). Added repeatable offline chart generator `tools/gen_perf_charts.py` + `docs/assets/perf_summary_v0160.json` -> `docs/assets/v0160_system_scaling.svg`. Verified across GCC + Clang (`-Werror`), AVX-512, `cppcheck`, and `make verify-reproducible`.
- **v0.17.0**: **Real 15.17 GiB `Qwen3.8-27B-Q4_0.gguf` + CWENR v5 Validation, Async Per-Layer `posix_fadvise` Streaming, Estrin `exp256`/`silu256`, `dot_q4_1r4_4row_sy`, & Full CI Lint Pass**. Downloaded and verified the pinned 15.0 GiB `Qwen3.8-27B-Q4_0.gguf` (`sha256 ede16c7b`), repacked all 410 tensors into CWENR v5 (`15.17 GiB`), and passed `make verify` + 4-layer `compare_e2e.py` (`CWEN_KV_F32=1`, `max_abs <= 9.9e-5`, `cos = 1.00000000`) with bit-exact decode chain `17 15 17 15` across FP32, `INT8+DAMP`, `STREAM=0/1`, and `CWEN_BATCH=8`. Added per-layer contiguous CWENR v5 `LayerR_lo/hi` tracking with async `POSIX_FADV_WILLNEED` lookahead before each layer and `POSIX_FADV_DONTNEED` page-cache release after each layer, cutting real-27B 4-token kernel `sys` time by **-17.9%** (`38.23 -> 31.37 s`, wall `50.84 -> 48.48 s`, `majflt -13.7%`) under `INT8+DAMP` and **-22.7%** (`37.88 -> 29.27 s`, wall `53.25 -> 50.00 s`) under FP32 on a 7.8 GiB RAM VM; `CWEN_BATCH=8` hits **0.367 tok/s aggregate (4.42x vs B=1, 15.1x vs STREAM=0)** at **519 MiB Peak RSS**. Added Estrin polynomial `exp256` + direct-division `silu256`, precomputed `sy_buf` in `dot_q4_1r4_4row_sy`, `docs/assets/perf_summary_v0170.json` + `docs/assets/v0170_real27b_perf.svg`, and fixed all `ruff` lint/format issues in `tools/` so `make lint` (`shellcheck` + `cppcheck` + `ruff` + `ty`) passes 100% cleanly.
- **v0.18.0**: **Streaming `MADV_HUGEPAGE`, Coalesced Per-Layer Eviction (`forward` + `forward_batch`), & `Q4_0RSI` INT8 1.99x Speedup**. Enabled `MADV_HUGEPAGE` on streaming `mmap` and coalesced per-tensor `MADV_DONTNEED` calls inside CWENR v5 layers into one per-layer `stream_layer_begin`/`stream_layer_end` eviction + `posix_fadvise` pair in both `forward()` and `forward_batch()`, while removing inner-loop `prefetchnta` from `dot_q4_0rsi_2mat_q8`, `dot_q4_0rsi_q8`, and `dot_q4_0rsi_2row_q8` (which fought Intel's L2 hardware streamer). On real 15.17 GiB `Qwen3.8-27B-Q4_0.gguf` + CWENR v5 (2-vCPU Xeon AVX2, 7.8 GiB RAM, bit-exact `17 15`): **`blk.0.ffn_gate.weight` (`Q4_0RSI` INT8) `13.52 -> 6.78 ms` (1.99x faster)**; interleaved `B=1` 1-token A/B cut **kernel `sys` `6.43 -> 1.38 s` (-78.6%)**, **`majflt` `1,817 -> 431` (-76.3%)**, and **mean wall `19.28 -> 16.32 s` (-15.3%, best `14.18 s`)**; **`CWEN_BATCH=8` (16 tokens) jumped `43.54 -> 33.76 s` (`0.367 -> 0.474 tok/s` aggregate, +29.1%)** with `usr` -37.8%, `sys` -79.5% (`14.76 -> 3.03 s`), and `majflt` -75.5% (`3,489 -> 855`). (Rejected synchronous `MADV_POPULATE_READ` after A/B showed main-thread `iowait` regression `48.48 -> 64.26 s`, and rejected `MADV_COLD` at 4.5x slower I/O.)
- **v0.19.0**: **Self-Update (`update` / `upgrade`), `version` Subcommand, & One-Command `install.sh`**. Added `update` / `upgrade` (`[--check] [--json] [--repo OWNER/REPO]`) with strict semver comparison against GitHub Releases and safe `fork`/`execvp` execution, `version` / `--version` / `-V`, and root `install.sh` for single-command setup.
- **v0.20.0**: **Renamed Binary to `cwen`**. Renamed default `Makefile` target and compiled binary from `./run` to `./cwen` with `~/.local/bin/cwen` symlink in `install.sh`.
- **v0.21.0**: **Renamed Single-File Source to `cwen.c`**. Renamed `run.c` to `cwen.c` and updated all build, CI, tool, and documentation references across 28 files; verified reproducible builds (`make verify-reproducible`) and full lint suite.
- **v0.22.0**: **Complete Streaming I/O Pipeline (`output.weight` Strips + `forward_block` + 2-Layer Lookahead)**. Added `fadvise_tensor` strip-ahead `POSIX_FADV_WILLNEED` and post-strip `POSIX_FADV_DONTNEED` for `output.weight` (~1.3 GiB in `.cwenr` v5, eliminating 1.3 GiB page-cache bloat) + hoisted single `quant_x_q8_K` across all 31 streaming `lm_head` strips; wired coalesced `stream_layer_begin`/`stream_layer_end` into `forward_block()` (prefill & speculative verify, cutting ~640 per-tensor `madvise` calls/pass to 64); added deduplicated 2-layer `posix_fadvise` lookahead (`MemAvailable >= 2 GiB`), skipped redundant intra-layer `stream_prefetch` and startup `drop_gguf_q4_pages` when streaming, and fixed resident-mode `MAP_POPULATE` order so `MADV_HUGEPAGE` applies before `MADV_POPULATE_READ`. Interleaved real-27B `B=1` 1-token A/B: mean wall **`14.86 -> 13.40 s` (-9.9%, best `12.25 s` / `0.082 tok/s`)**, `majflt` **-7.4%**.
- **v0.23.0**: **GEMV Register-Spill Elimination, 2-Row `Q4_0RSI`, & 7.9x FP32 `gemvb` Speedup**. Sunk superblock scale/min loads below inner loops in `dot_q6_krs_2row_q8k` (`output.weight` INT8 `75.09 -> 68.17 ms`, **-9.2%, 1.10x**) and `dot_q5_kr2_2row_q8k` (`ssm_out` INT8 `1.521 -> 1.440 ms`, **-5.3%**); packed batched bias/min accumulators into `__m128` registers and removed inner-loop `prefetchnta` in `dot_q4_2row_bcol_q8` and `dot_q4_1_2row_bcol_q8` (`gemvb_dual_same_shape` stack refs down to `1`); added 0-spill 2-row x 2-mat `dot_q4_0rsi_2mat_2row_q8` (`frame=0B, rsp_refs=0`, halving `qx` loads across `mlp()`, `gemv_dual`, and `layer_full`) with vectorized `f16x4_to_f32x4` scale loads; wired AVX2 `*_sy` kernels (`dot_q5_kr2_2row_sy`, `dot_q4_kr2_2row_sy`, `dot_q4_1r4_4row_sy`) with zero-BSS aliased `Sy_act_blk` into FP32 `gemvb`, accelerating `blk.0.ssm_out.weight` (`T_Q5_KR2`) by **7.72x-7.94x** (`B=2: 71.92 -> 9.32 ms`, `B=4: 137.50 -> 17.32 ms`) and fixing `B=5..8` `bench_spec` FP32 parity across all 5 tensor types.
- **v0.24.0**: **Fused `mlp()` Activation/Quantization, `qh` Zero-Copy `rmsnorm`, & AVX2 `vec_norm2_128`**. Added register-resident `quant_q8_0_blk32_avx2` and fused 32-element `silu_mul` + parallel `Q8_0` quantization (or parallel `sy_buf` in FP32) directly inside the `mlp()` OpenMP loop with a race-free stack `qx_xb` copy, eliminating 64 `#pragma omp single` barriers/token, 8.7 MiB/token of `hb` write+read traffic in INT8 mode, redundant CWENR v5 streaming `omp single` barriers, and dead `quant_x_q8_0` flags on `T_Q5_K`/`T_Q6_K` (real-27B `mlp(0)` INT8 `11.25 -> 10.80 ms`, **-4.0%**, bit-exact `0.110705`). Eliminated 24 KiB/layer `qh` `memcpy` in `layer_full`, `layer_full_blk`, and `layer_full_batch` (`384 KiB/tok` at `B=1`, `3.07 MiB/step` at `B=8`) by running `rmsnorm` directly from `qfull_g`/`Bqfull` into `qh`/`Bqh`. Vectorized `vec_norm2_128` with AVX2. (Reverted `gdn_head_damp` Pass B.2 register-fused Q8_0 update after interleaved A/B showed +9% regression `32.44 -> 35.37 ms` from AVX2 register spills vs L1d `tmp_row`.) Verified 4-layer real-weights `compare_e2e.py` (`CWEN_KV_F32=1`, `max_abs <= 9.9e-5`, `cos >= 0.99999994`).

- **v0.25.0**: **4-Col Strip Specialization for Batched `Q5_KR2`, `Q6_KRS`, & `Q4_KR2` (`-25.7%` `ssm_out`, `-21.0%` `output.weight` at `B=8`)**. Replaced runtime `bn<=8` stack-spilling loops (179-270 stack refs) in `dot_q5_kr2_2row_bcol_q8k`, `dot_q6_krs_2row_bcol_q8k`, and `dot_q4_kr2_2row_bcol_q8k` with compile-time-unrolled 4-col strip helpers, sunk superblock scale/min loads below inner loops, and chunked `Q6_KRS` weights 32 B at a time to fit the 16-YMM AVX2 register file. Interleaved real-27B `B=8` INT8 A/B (bit-exact checksums): **`blk.0.ssm_out.weight` (`T_Q5_KR2`) `9.35 -> 6.95 ms` (-25.7%, 1.35x)** and **`output.weight` (`T_Q6_KRS`) `250.99 -> 198.30 ms` (-21.0%, 1.27x, saving 52.7 ms/step)**. (Reverted 2-col split on 4-row `dot_q4_0r4_4row_bcol_q8` / `dot_q4_1r4_4row_bcol_q8` after A/B proved unpack-once `bn<=8` beats 4x nibble/scale unpack on `ffn_down` `15.46` vs `18.88 ms`.)

- **v0.26.0**: **Port-5 Unpack & Duplicate-Load Elimination (`1.19 tok/s` Resident 27B Ceiling, 83.6% of Raw DRAM Bandwidth)**. Rewrote `q4_unpack_u8_256` from `_mm256_inserti128_si256` to `_mm256_broadcastsi128_si256` + `_mm256_srli_epi16` + `_mm256_blend_epi32(0xF0)`, eliminating 100% of GCC's duplicate `vmovdqu` weight loads (`vinserti128=0`, `vmovdqu` down to `qx` loads only) and moving nibble merge off Port 5 onto Ports 0/1/5; added `bcast_dup128` + `_mm256_permute_ps` in `dot_q4_0rsi_2mat_2row_q8`, `dot_q4_0r4_4row_q8`, `dot_q4_1r4_4row_q8`, `dot_q8_0r4_4row_q8`, and `R4` `bcol` kernels (cutting Port-5 scale broadcasts from 7 to 5 uops/block). Interleaved real-27B A/B vs `v0.25.0` (3/3 rounds won, bit-exact): **`layer_linear(0)` `13.68 -> 12.88 ms` (-5.9%, best `12.40 ms`)**, **`layer_full(3)` `11.70 -> 11.00 ms` (-6.0%, best `10.91 ms`)**, **`attn_qkv` `B=8` `9.10 -> 8.51 ms` (-6.5%, `100.6 GF/s`)**, and **`ffn_down` `B=8` `16.37 -> 14.46 ms` (-11.6%, `98.6 GF/s`)**. Resident 27B 2-vCPU ceiling reaches **`838 ms/tok` (`1.19 tok/s`, `18.10 GiB/s` = 83.6% of `21.64 GiB/s` raw AVX2 DRAM read ceiling)**, while streaming reaches **`12.95 s` / `1.26 GB/s`** against the **`1.1 GB/s` `O_DIRECT`** disk ceiling.

## 2026-08-26: repo hygiene sweep, and two bugs it turned up

Audit of the tree against the shared agent rules. Most findings were hygiene,
but writing a check for one of them found a live correctness bug.

### The GA scored genomes on numbers the kernel never computed
`eval_expr` evaluates the evolved `thr = f(M, K)` tree in Python's exact
integers; `expr_to_c` emitted C that `gemv_use_omp` read back into an `int`.
For a tree containing a product, the two diverge once the value passes 2^31:
at `M=17408, K=5120` one genome evaluated to 155155693568 in Python and
536870912 in the compiled kernel, and signed overflow is undefined besides.
The emitted expression now computes in `long long` and `gemv_use_omp` takes it
as one; the `//` guard also excludes -1, since `LLONG_MIN / -1` traps the same
way division by zero does.

`tools/ga_expr_check.py` (`make ga-check`) pins the two evaluators together
over 60 random trees by compiling the emitted C and comparing, and checks that
the `best.json` parser rejects malformed trees rather than passing them to the
C emitter. It is what found the overflow.

### restore_expr accepted anything
It read `golden/ga_log/best.json`, a trust boundary, and returned whatever it
could not recognise unchanged, so a malformed tree reached `expr_to_c` and
became broken C in `cwen_tune.h`. It now validates and raises. Typing the
expression tree (`type Expr = int | Var | tuple[Op, Expr, Expr]`) is what
exposed it: mypy flagged the dead `isinstance(b, tuple)` guards in
`crossover_expr` and the unreachable tail in `restore_expr`, both hidden while
eleven signatures were annotated `Any`.

### Hygiene
- `HANDOFF.md` untracked and gitignored; the durable parts (measurement traps,
  remaining work) moved into `docs/DESIGN.md` where they get maintained.
- Ten `.pyc` files untracked. `.gitignore` had listed the directory since
  before they were committed, so the ignore was inert.
- `tools/download.sh` and `tools/autoresearch.sh` no longer embed Python
  heredocs. The download moved to `tools/hf_fetch.py`; the autoresearch parser
  collapsed to one `sed`, replacing a grep chain plus a Python fallback that
  did the same job two ways.
- Hardcoded paths gone: `tools/flame_profile.sh` walks up for the project root,
  and the drafter checkpoint default lives in `pack_dflash.drafter_safetensors()`
  honouring `HF_HOME`, imported by `q8si_check.py` instead of duplicated.
- FlameGraph is pinned. `tools/vendor/` records the upstream revision
  (`41fee1f`), carries the CDDL text its headers point at, and `check.sh` diffs
  the tree against it. README credits it.
- `tools/fuzz_loader.c` defaults its scratch to `.scratch`, not `/tmp`: a fuzz
  run writes a candidate GGUF per iteration and /tmp is tmpfs here.
- Em dashes removed from every tracked file.
- `--help` documents `CWEN_MTP`, `CWEN_PF_T0`, `CWEN_NO_PF`, `CWEN_PIPE_PF`,
  which were implemented but undocumented.
- Three overlapping 2026-08-25 changelog entries merged into one. The merged
  text drops a claim that the AVX-512 `dot_q8s`/`dot_q8si` branches had been
  fixed: they had not, and were still uncompilable a day later.
- `docs/assets/mtp-stream.mmd` diagrams the nextn stream: which path writes
  which slot, and what a rejected tail undoes.

## 2026-08-26: MTP nextn drafter works (PR18 finished)

### The nextn forward was wrong in eight places
`mtp_capture_hidden()` was never called, so every draft was conditioned on a
zeroed hidden state. That alone pinned acceptance at zero; behind it sat a
forward pass written against the *drafter's* geometry instead of the target's:

- `wk` and `wv` both wrote `kvm`, so V clobbered K, and both caches were then
  filled from that one buffer
- head loops used `DL_NH=32 / DL_HD=128` (DFlash2) where `blk.64` is
  `NH=24 / NKV=4 / HD=256`, and the K/V cache stride was `NKV*DL_HD`
- the q/gate split was missing entirely (they interleave per head), so the
  output gate never applied
- RoPE used the drafter's rotate-half table (64 pairs, `theta^{+2i/HD}`, no
  minus sign) instead of the target's sectioned `rope_apply`
- attention read V out of `NKc` at a bogus offset
- `silu_mul` writes its *first* argument; `ffn_down` was fed the second
- the head applied `output_norm` on top of `shared_head_norm`, then ran the
  lm_head on the un-normed hidden anyway

Rewritten against `ref/qwen35.cpp`'s `graph_mtp`: stream slot *j* pairs token
*t_j* with the target's final normed hidden *h_{j-1}* and predicts *t_{j+1}*,
so slot 0 has no predecessor and the stream starts at slot 1. Geometry is the
target's full-attn layer, so `rope_apply` and a generalized
`attention_heads_kv` are reused rather than re-derived. `mtp_commit()` folds
one step per verified position (prefill included); chained drafts recurse on
the nextn layer's own output. Binding is now validated per tensor (shape and
`matmul_type_ok`) instead of silently leaving a zeroed `Tensor` for `gemv`.

Acceptance 0 -> **1.43 to 8.00 kept/cycle** at `-d 8`, depending on workload
(per-case numbers in the table below), output byte-identical to serial decode
on every prompt tested. Selected automatically when `blk.64` is present and no
`CWEN_DFLASH` outranks it; `CWEN_MTP=0` opts out.

Same suite, wall-clock, three resident engines rotating frames so every arm
samples the same load window (loadavg ~42, 24 generated tokens per frame, so
prefill dominates and these understate steady-state decode). Before column is
the same suite run at the start of this session, after the nextn forward was
correct but before the driver and kernel fixes:

| case | plain s | `-d 8` | `-d 3` | (before: `-d 8` / `-d 3`) |
|---|---|---|---|---|
| repeat | 69.6 | **1.15x** | **1.16x** | 0.90x / 0.85x |
| strawberry | 30.3 | **1.10x** | **1.37x** | 1.02x / 1.44x |
| code | 61.7 | **1.15x** | **1.26x** | 0.85x / 0.77x |
| count | 70.8 | **1.12x** | 1.08x | 1.09x / 0.86x |
| prose | 35.8 | 0.90x | 0.93x | 0.74x / 0.68x |

`prose` is the drafter-hostile case (1.43 kept/cycle): the rejection cost
dominates, exactly as DFlash2 does on drifting text.

### Short walks stopped costing k+1 full forwards
A rejected tail restored the snapshot and then re-ran the kept prefix through
`forward_ex` once per token. It now re-scores that prefix with a single
`forward_block(blk,k+1,0)`: the weights stream once either way, and `ustar`
already came from `Blogits`, so the lm_head sweeps are skipped too.

### Adaptive sizing is AIMD on full accepts, not on acceptance rate
The rolling-rate rule rewarded exactly the draft lengths that short-walk every
cycle: drafting 6 and keeping 5 rates at 83% and grows E, while every one of
those cycles pays a rollback. It now drops straight to what the target took
(`E_cap = max(min_draft, k)`) and probes upward only after four clean cycles.

Together these two took a repeat prompt at `-d 8` from 62.6s to 35.0s (AVX2,
same load window). They were applied together, so neither number is
attributable to one of them alone.

### Where a drafted cycle's time goes (`CWEN_SPEC_DEBUG=1`)
Per draft token (AVX2 build, loaded box): nextn layer 8.7 ms, shared lm_head
**27.8 ms**.
The head, not the layer, sets the draft budget; DFlash2 sidesteps it with a
top-16 selector walk. Commits cost one nextn step per verified position (also
8.7 ms), prefill included.

### Unpack-once batched GEMV: 1.6-2.1x on the verify sweep
`gemvb` called a per-column dot B times per row, redoing the nibble split, the
int8->f32 widen and the scale multiply each time; only the weight *load* was
shared. `gemvb` also had no interleaved path at all. `T_Q4_0RSI`, which is
164 of 352 tensors and includes the two widest matrices in the model
(`ffn_gate`/`ffn_up`, 17408x5120), fell through to the generic per-column
`gemv_row` loop.

Both layouts now dequantize each 32-weight block once into two `__m512` and FMA
them against every column, one accumulator per column so `B <= 8` fits the
register file. Wider blocks and non-AVX-512 builds keep the old path;
`-DCWEN_NO_BCOL` compiles it out for A/B.

Min-of-R over alternating runs, `bench_spec` (loadavg ~45, so read the ratios,
not the absolutes. `B=1` is the control: it does not take the new path):

| tensor | layout | B=1 | B=2 | B=4 | B=8 |
|---|---|---|---|---|---|
| `blk.0.attn_qkv` | Q4_0RS | 1.07x | 2.15x | 1.13x | **1.61x** |
| `blk.0.ffn_gate` | Q4_0RSI | 1.03x | 1.22x | 1.75x | **2.07x** |

Correctness is gated by `bench_spec`, which checks every GEMVB B against B
independent `gemv` calls.

### An AVX-512 Q4 kernel needs its *activation* vector 64B-aligned
`dot_q4_0rs_avx512` loads the activation with `_mm512_load_ps`, so every buffer
that reaches `gemv` as `x` has to be `__attribute__((aligned(64)))`, which is
why every activation global in the engine already carries it. `mtp_step`'s
static buffers did not, and only `-flto` exposed it: without LTO the aligned
load never materialized and the AVX-512 build passed, with LTO it faulted in
`dot_q4_0rs_2row` on `ln`, 32 bytes off a cache line. Worth remembering that
"AVX2 build is green" says nothing about this class of bug.

### `-d 15` is now reachable
`DL_BLOCK` (8) is the DFlash2 drafter's own walk limit; it was also capping the
verify block for every other drafter. The block only has to fit `SPEC_BMAX`,
which `CWEN_SPEC_MAX_DRAFT` is already validated against, so MTP can propose up
to 15: measured 11.00 kept/cycle on `spec_check.ids` at `-d 15`.

### CI now compiles the AVX-512 config
It only ever built AVX2, which is how two broken 512-bit kernels sat in the
tree for a release and how the unaligned-load fault above would have shipped.
Compile-only (runners may lack the ISA), and ordered before the AVX2 build so
later steps still run the AVX2 binary.

### `tools/measure_when_quiet.sh`
Blocks until the 1-minute loadavg drops under a ceiling (default: half the
cores), then execs the command; exits 75 if the window never opened, so a
caller can tell "never ran" from "ran and failed". Every absolute tok/s number
in this repo needs it: under load 21 the verify-block ceiling measures 1.46x
at B=8 against the documented quiet-box 3.91x.

### Do not A/B kernels with `perf stat` on the decode path
`perf stat -e instructions:u ./run ... -d 8` reports ~21.7G instructions and
5s of task-clock for a run that burns ~400 CPU-seconds: the counters are
inherited by only part of the process, and they stay stable across
configurations that do genuinely different work, which makes them look
trustworthy. Wall-clock min-of-R on `bench_spec` and `tools/spec_e2e.py` are
the measurements that hold up.

### The AVX-512 build did not compile
`dot_q8s` and `dot_q8si` carried half-finished 512-bit branches (`__m256`
scales into `_mm512_mul_ps`, an undeclared `acc`, 8-byte loads converted as if
16-wide). Both are Q8S/Q8SI split-container kernels, the layout already
measured *slower* than blocks, so the branches are deleted rather than
rewritten: AVX-512 builds use the AVX2 kernel there. `make AVX512=1` is clean
under `-Werror` again.

## 2026-08-25: adaptive draft sizing + residency mode + profiling

### Adaptive draft sizing
Rolling 8-cycle window tracks kept-draft ratio; below 25% shrinks E_cap by
one, above 50% grows by one, bounded to [min_draft, max_draft]. Prevents
wasting verify sweeps when the drafter can't find proposals (drifting text,
novel content). Strawberry acceptance unchanged at 5.71 avg kept.

### CWEN_RESIDENCY=1
Memory-hygiene package from cachelm L3-residency learnings applied to a
model that cannot fit cache: THP hints on heap arenas, mlock weight mmap,
prefault large allocations, next-layer software prefetch, T0 hint.
Standalone knobs: CWEN_PF_T0, CWEN_NO_PF, CWEN_PIPE_PF.

### Profiling
Interactive flamegraph (`docs/assets/flamegraph-dflash2.svg`) generated via
perf record + FlameGraph on 128-tok strawberry DFlash2 workload (32,695
samples). 88% self-time in four dot kernels streaming weights at memory
bandwidth. Tooling in `tools/flame_profile.sh`.

### Comparison charts
Acceptance by workload, container layout A/B, verify-block ceiling, drafter
precision study, generated from measured data and embedded in README and
`docs/DESIGN.md`.

### Multi-column gemvb: attempted, reverted
L1-resident weights made the re-reads free, so sharing them across columns
bought nothing. Superseded 2026-08-26 by `dot_q4_bcol`, which cuts the
repeated *dequantization* rather than the repeated load.

### PR18 MTP: structural only
NextnW binding, nextn KV cache, autoregressive `mtp_draft()` behind the
`mtp_on` flag. Runs losslessly but every proposal is rejected. Fixed
2026-08-26.

## 2026-08-24: drafter paired split-Q8 (.spec v2)

- `.spec` container version bumped 1 -> 2: the packer now emits split-Q8
  tensor types (3=Q8S single matrix, 4=Q8SI two matrices paired row-wise) so
  `df_layer` streams each weight once per verify block instead of running two
  gemv passes (k/v land in one `attn_kv`, gate/up in one `mlp_gu`). Engines
  built before this change reject v2 files with `dflash: unsupported version`
  (previously they would have failed per-tensor with
  `unknown tensor type`); the loader still reads every v1 file unchanged, and
  re-packing with the new `tools/pack_dflash.py` is the only migration step.
- **Removed** `pack_dflash.py --prec q8|mixed|q4`: q8 was the only preset
  that produced a usable drafter (measured acceptance: mixed 0.33, q4 0.00),
  so the flag only made broken containers. Scripts invoking the packer must
  drop the flag; output precision is now always split/paired Q8.
- Removed `tools/dflash_ref.py` (numpy reference for drafter dumps; no longer
  referenced by any gate).

## 2026-08-24: spec context-cap room gate + cache-load hardening

- Speculative decode no longer emits the bonus token when a full-accept block
  lands flush at the `CWEN_CTX` cap: serial decode never emits without a free
  slot, so spec could previously return one token more than the window held.
  Token streams are otherwise unchanged.
- `ng_load` (NGC2 cache) now rejects out-of-vocab key ids while reading, so a
  corrupt or foreign cache file cannot plant entries that never match but
  survive every future save.
- New reproducible-build gate: `make verify-reproducible`
  (`tools/check_reproducible.sh`) rebuilds ./run in a second build dir under
  different path/locale/TZ/SOURCE_DATE_EPOCH and requires byte-identical
  binaries.

## 2026-08-24: context-cap truncation signal

- Both decode drivers (serial and speculative) used to stop silently when the
  context window filled mid-generation: a caller asking for more tokens than the
  window had room for got a short stream indistinguishable from a complete
  answer (greedy argmax has no EOS, so a short count has exactly one cause).
  They now print `cwen: context window full (CWEN_CTX=N); emitted X of Y
  requested tokens` on stderr when the count falls short, mirroring the existing
  prompt-truncation warning in main(). Token streams are unchanged; verified
  byte-identical stdout before/after on fit, partial, and zero-room cases.

## 2026-08-24: n-gram cache correctness pass

- Full n-gram maps no longer freeze: `ng_evict_one` drops a least-hit entry
  (llama.cpp ngram-cache eviction style) so long sessions and repeated runs
  keep learning past the 2^18-entry cap. Equal-count victims rotate through
  the table instead of hammering one corner; backward-shift deletion keeps
  linear-probe chains intact.
- Persisted map format bumped to NGC2 (`CWEN_NGRAM_CACHE`): the header now
  carries n_key plus vocab size, so a map never merges across configs or
  models. Old or corrupt cache files now degrade to a cold start with a note
  instead of exiting the process; truncated tails keep what loaded. Saves go
  through `<path>.tmp` + rename so crashes cannot leave torn files.
- Harness `.scratch/test_ngcache.c`: fills to cap, forces thousands of
  evictions with probe-chain integrity checks, LFU survival, chained draft
  proposals, save/load roundtrip, and corrupt/stale/truncated file handling.

## 2026-08-23: ngram-cache, long context (YaRN), drafter precision study

- **n-gram counted map** (`CWEN_NGRAM_CACHE=FILE`, llama.cpp ngram-cache style): FNV-hashed key(N confirmed tokens) -> {most recent continuation, hits}, updated from history as it grows; drafts via chained lookups, history scan kept as longer-proposal fallback; binary persistence loaded at startup / saved at exit. Round trip proven: run 2 loaded 31 entries and drafted a full 8-token accept on its first cycle. Lossless throughout.
- **Long context**: compile-time cap raised to 32768; `CWEN_CTX=N` sizes KV + drafter caches at runtime (every bound checks the runtime cap; strides shared). **Opt-in YaRN** (`CWEN_ROPE_YARN=orig,factor[,bf,bs]`) implements transformers `_compute_yarn_parameters` on this file's pinned inv axis (theta^(-idx/64), llama.cpp-verified): correction-dim ramp + get_mscale cos/sin scaling; defaults bit-stable. Verified: goldens green, 8.4k-token prefill at ctx 8192 completes, plain-vs-DFlash2 streams IDENTICAL, factor 16 measurably changes outputs.
- **Drafter precision study** (`pack_dflash.py --prec q8|mixed|q4`): strawberry 48 tok acceptance - q8 avg kept 5.71 (5/7 full), mixed (attn q8 + mlp q4) 0.33, q4 0.00. All three byte-identical output vs serial. Conclusion: the DFlash2 drafter needs ~Q8 everywhere; do not ship q4 drafts.

## 2026-08-24: split-Q8 drafter container experiment (negative result)

- `pack_dflash.py --layout split`: CWENR-style split streams for the drafter (Q8S singles, Q8SI gate/up + k/v pairs). Loader + kernels (dot_q8s, dot_q8si, df_dual_gemvb) verified numerically exact; lossless gate passes.
- **Measured: split layout is 0.19-0.60x block-Q8 on decode tok/s** (interleaved A/B, best-of-3). At Q4 the split wins because nibble unpacking dominates and separating scales enables pure-nibble streams; at Q8 the block format's inline f16 scale already sits next to its qs bytes, so one load serves both. Split turns every scale read into a distant second stream that defeats prefetching.
- Verdict: blocks is correct and optimal at Q8; split kept behind `--layout split` as a lossless-but-slower option. Do not use for production drafter containers.
- Also fixed: dflash_commit ctx-K/V matvec now routes through df_dual_gemvb when pairs are bound (was calling gemv on unbound separate k/v tensors); loader accepts manifest types 3/4 with per-type byte accounting.

## 2026-08-23: speculation technique comparison documented

- DESIGN.md "Speculative decoding landscape": baseline / MTP / DFlash / DFlash2 side by side (published Qwen3.8-27B acceptance lengths: MTP 4.28 mean vs DFlash2 4.80; DFlash superseded) plus every cwen-measured number: serial ~2.8 tok/s quiet-box, ngram 1.4-3.6x pattern workloads, DFlash2 Q8_0 avg kept 5.2-6.0 and 1.66x repeat-heavy wall (0.8x drifting), verify ceiling B=2/4/8 = 1.46x/2.69x/3.91x.
- Recorded the Q4-drafter trap and the two standing headroom items (unpack-once batched GEMV kernels; adaptive draft sizing). MTP flagged as PR18 candidate: `blk.64.nextn.*` tensors already ship in the loaded GGUF; nobody has published an MTP-vs-DFlash2 CPU comparison.
- n-gram counted map + persistent cache (llama.cpp ngram-cache style) noted as open option in DESIGN.md; not built.

## 2026-08-23: PR17 trained DFlash2 drafter (CWEN_DFLASH)

- `tools/pack_dflash.py`: packs `incoai/Qwen3.8-27B-DFlash2` safetensors (1.92B BF16) into `model/dflash2.spec`, a manifest+payload container; drafter matmuls as **Q8_0**, norms/conv bases F32. Q4_0 for the drafter is a trap: acceptance dropped to literally zero (the drafter must reproduce the target's exact argmax; 4-bit noise flips top-1 every time). Q8_0 restored ~5-6 kept tokens per drafted cycle.
- run.c: `.spec` loader with geometry checks, rotate-half RoPE tables (theta 1e7, distinct from target mRoPE), grouped dynamic depthwise convs (`prepare`/`finish` halves from one projection of the sublayer input, zero pad at window start), incremental context injection (fc[25600->5120]+hidden_norm once per committed token; per-layer K/V cached post-norm+rope), bidirectional noise-window attention over [ctx | window] with 2048 sliding mask, selector greedy walk (top-16, <A*proj(h),B> edges); tap capture feeds commits from both serial and block forwards.
- Lossless gate: byte-identical streams vs serial decode on strawberry/repeat/loop prompts including short-walk rejections.
- Measured (loaded box): strawberry repeat 64 tok **1.66x** vs plain (7/9 full accepts, avg kept 6.0); drifting workloads with frequent rejections land ~0.8x (snapshot+replay cost); cooldown softens but does not eliminate.
- Debugging notes kept: ASan caught a double-advance in df_q8_row; a long "divergence" hunt was prolonged by comparison scripts with their own uint8-wrap and double-increment bugs; C scalar == numpy scalar exactly once both were fixed.

## 2026-08-23: config fail-fast pass

- `CWEN_SPEC_DEBUG` is parsed once in `spec_config_init` with the other spec knobs: invalid values exit with a named error before the model load (they used to be ignored), and the server loop no longer re-reads environ on every request frame.
- `CWEN_OMP_THREADS` below 1 exits with a named error instead of silently clamping to 1, same silent-reinterpretation class the strict env parsers were written to kill.
- `./run --help` now lists `CWEN_DUMP_LOGITS` and `CWEN_SPEC_DEBUG`; both were in the README table but had drifted out of the help text.

## 2026-08-23: harness trust boundaries

- Engine stdout is now parsed strictly by `tools/bench_toks.py` and `tools/spec_check.py`: every whitespace-separated field must be a decimal token id or the run fails naming the field. The old filter silently dropped non-numeric junk, so a corrupted stream shrank the pinned-chain comparison (test_speed_gates EXPECT) and the spec losslessness gate instead of failing them; empty output stays valid (n_predict=0 prefill).
- `tools/spec_e2e.py` Server: stderr is drained continuously by a daemon thread (an undrained stderr pipe could block the engine mid-frame once it wrote ~64 KiB of summaries/traces; reachable today via an inherited CWEN_SPEC_DEBUG=1), reply reads are deadline-bounded (`--timeout`, default 900 s, also bounds startup), and engine death mid-reply now fails with exit status plus a stderr tail instead of a bare struct.error. A wedged engine gets a short shutdown grace after its frame times out.
- Verified against stub engines (roundtrip, mid-frame death, hang timeout, stderr flood >64 KiB, exit before ready) and one real `./run ... prompt1.ids 4` decode through the strict parser.

## 2026-08-23: spec microbench + e2e suite

- `tools/spec_sweep.py`: OFAT parameter sweep over resident servers (decode-only tok/s via `(t(n)-t(1))/(n-1)` so prefill cancels; min-of-reps; per-frame acceptance stats attributed by frame order; drift probe warns when box load moves >25% between bookends). First attempt was aborted mid-run by a load spike (0.5 tok/s plain at load 44); sweet-spot sweep still pending a quiet window.

- `bench_spec` (`make bench-spec`, `-DCWEN_BENCH_SPEC`): three sections. GEMVB checks `gemvb` output against B separate `gemv` calls (exact) and reports ms/iter + weight GB/s for qkv/gate/down/ssm_out/lm_head at B in {1,2,4,8}; SNAP times the parallel snapshot save+load pair (~45-60 ms, the per-drafted-cycle fixed cost); BLOCK sweeps verify-block vs serial forwards, arms alternating rep-by-rep with min-of-R (sequential phases and means both tracked machine drift, not code).
- Findings: naive `gemvb` scales near-linearly with B without unpack-once kernels; row-pair fast paths recovered the B=1 regression. AVX512 sweep: B=2 1.46x, B=4 2.69x, B=8 3.91x block-vs-serial.
- `tools/spec_e2e.py`: multi-prompt lossless gate over the K16 frame server; engines resident simultaneously with frames rotating per case to share load windows. Quick suite PASS twice: all frames byte-identical across plain/d8/d3; drafting engages on repetitive cases only; non-drafting cases sit at parity within box noise.
- AVX512 coverage: `tools/test_speed_gates.sh` green (goldens 4/4, pinned chain exact, deterministic); spec lossless re-verified under AVX512 including forced rejections (`CWEN_SPEC_NGRAM_N=4 CWEN_SPEC_MIN_DRAFT=1` on the drifting prompt: 8 drafted, 4 full accept, 4 short walks through snapshot rollback+replay, streams identical).
- Driver now takes the plain serial step when no drafts are proposed (undrafted cycles no longer pay block machinery); spec stats line counts full accepts in avg kept.
- `env_bool` restructured so every path returns (clang fuzz build warned: the exit reroute macro hides noreturn).

## 2026-08-23: block speculation (DFlash-style verify + n-gram drafter)

- `CWEN_SPEC=1` (or CLI `-d/--draft-tokens N`, alias `--spec-draft-n-max`, llama.cpp-style): greedy block speculation with a zero-weight prompt-lookup drafter. One batched forward (`forward_block`) scores `[pending token | drafts]`; every weight matrix streams once per block via new `gemvb` (row-hot across all B activations). Verify walk accepts the longest argmax-matching prefix plus the target's bonus token; short walks restore a GDN snapshot (`Srec`+`Cstate`) and replay only the kept prefix serially.
- Lossless gate: token streams byte-identical to serial decode on all checks run (generic prompt 32 tok, strawberry repeat 96 tok at max_draft 3 and 8; `diff` clean). Drafter fires only on history repeats; cooldown after repeated full rejects keeps non-repetitive work near break-even.
- `tools/spec_check.py`: A/B equivalence runner (plain vs spec streams must be identical).
- Knobs: `CWEN_SPEC_NGRAM_N` (16), `CWEN_SPEC_MAX_DRAFT` (8), `CWEN_SPEC_MIN_DRAFT` (2), `CWEN_SPEC_COOLDOWN` (8); CLI flag wins over env and implies `CWEN_SPEC=1`.
- Known bounds: dumps cover prefill only under spec; trained DFlash2 drafter slots in behind `ngram_draft`'s contract (DESIGN.md PR17) once drafter weights are packaged.

## 2026-08-23: sidecar freshness stamp (cache-correctness pass)

- CWENR header reserved[8] is now a source stamp: `{u32 "CWEN", u32 src_pages}`; `repack_q4.py` writes it, `load_cwenr` enforces it (stale sidecar dropped with a message, full-GGUF fallback). Replacing a GGUF without repacking used to silently serve old weights from the sidecar.
- `model/Qwen3.8-27B-Q4_0.cwenr` stamped in place (bytes 24..31); Qwen3.6 sidecar left untagged (source GGUF no longer on disk, trusted legacy).
- Verified: tokens identical across sidecar-bound / stale-rejected / untagged paths (`0 198 2 220`); gemv goldens PASS; fuzz build compiles (stamp gate bypassed under `CWEN_FUZZ_LOADER` since the harness pairs one blob as both files).

## 2026-08-16: I100 cap

Loop reached 100 iterations (jsonl iters 0–99). Tokens stayed `17 15 17 15 95859 17 15 17` except I64 FAST_SILU (quality fail).

Best honest keep: **I06 GDN_OMP=1 + I03 AVX-512 GDN** at **2.792 tok/s** (n=8 ~4.04s). Later reconfirms drifted to ~4.6–4.7s n=8 from machine heat/variance. Do not treat 2.899/3.037/3.228 prints as wins; they were slow-n=2 artifacts.

## 2026-08-16: I05–I21 (resume)

- I05 CWENR v4 sidecar 12.44 GiB: tokens match, decode 2.682 (no metric win; keep layout)
- I06 `CWEN_IDEA_GDN_OMP=1`: **2.792 tok/s keep** (best so far)
- I07 `-funroll-loops`: 2.756 revert
- I08–I11 OMP 8/12/20/24: all worse than 16
- I12 CONV_OMP: 2.685 revert
- I13 aligned `_mm512_load_ps`: 2.566 revert loads; `aligned_alloc` kept
- I14 PIPE_PF: 2.730 revert
- I15–I21 schedule sweep: `dynamic,32` first print 2.899 was n=2 artifact; confirm 2.693. Keep `static,32`
- RoPE sin/cos table added (quality-neutral). Next: fuse ssm_alpha/beta

## 2026-08-16: I04 pad + vector SiLU

- Masked zero-pad (`load_pad16`/`store_pad16`) on rmsnorm, l2norm, residual, f32 gemv, SiLU
- Cephes-style `exp512` / `silu512` (not FAST_SILU)
- Tokens unchanged `[17, 15, 17, 15, 95859, 17, 15, 17]`
- decode_tok_s **2.723** (n=8 median 3.970s, better than I03 4.119s; decode-only lower because n=2 also sped up)
- Production dims already divide 16; pad path is unused except the predicted-true branch

## 2026-08-16: I03 GDN AVX-512

- 16-wide FMA + 2-row unroll in `gdn_step` (C-Kernel-Engine)
- decode_tok_s **2.759** (was 2.635). Tokens match. **keep**

## 2026-08-16: I02 clang-22

- 2.427 tok/s. Tokens match. **revert** to gcc 16.2.1

## 2026-08-16: baseline I01

- gcc 16.2.1, `make AVX512=1`, OMP=16, schedule `static,32`
- decode_tok_s = **2.635** (n=2 median 1.781s, n=8 median 4.057s)
- tokens `[17, 15, 17, 15, 95859, 17, 15, 17]` deterministic across 6 runs
- BOS-only prompt; chain is the coherence oracle, not a chat eval
- Historical 3.6 ~2.73 tok/s with CWENR; 3.8 has no sidecar yet

## 2026-08-16: session start

- Weights present: `model/Qwen3.8-27B-Q4_0.gguf` (15G).
- GGUF: `qwen35`, 65 blocks, MTP `blk.64.nextn.*`, one Q8_0 tensor (`eh_proj`).
- Engine still binds 64 text layers. MTP unused.
- Paper 2608.03893 logged as **skip** for this metric (cross-model KV, not single-model decode).
- MTP added to the try-list (I07/I08).
- Baseline not measured yet.
