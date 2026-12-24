# Research Notes & Experiment Log

Deep research synthesis and empirical experiment log for `cwen` (Pure-C Qwen3.8-27B CPU inference: 48 GatedDeltaNet recurrent layers + 16 full GQA attention layers).

---

## 1. The Core Roofline Model

From [The Memory-Bandwidth Wall](https://maci0.github.io/memory-bandwidth-wall-slides/) (`bandwidth / bytes_per_token = tok/s`), single-stream `B=1` decode on a 27B Q4 model (~14.4 GiB weights) is fundamentally memory-bandwidth bound once kernel dequant overhead is eliminated. Every optimization in `cwen` targets one of four levers:

```mermaid
flowchart LR
  M["tok/s = Bandwidth / Bytes_per_token"] --> L1["1. Eliminate ALU/Dequant Overhead<br/>Pure SIMD unpack, Q8_K superblocks,<br/>4-row INT8, fused layer OpenMP"]
  M --> L2["2. Minimize Bytes Read & Stored<br/>L_FULL=16 lazy FP16/Q8_0 KV,<br/>L_LIN=48 FP16 Srec, BlockMask sparsity,<br/>PlanarQuant 4-bit V, CWEN_STREAM"]
  M --> L3["3. Maximize Tokens per Weight Read<br/>Multi-sequence batching (-b B),<br/>unpack-once 2xB GEMVB,<br/>lossless MTP/DFlash2/n-gram spec"]
  M --> L4["4. Skip Repeated Work<br/>Shared-prefix prefill / RadixAttention,<br/>zero-GEMV gdn_replay_prefix rollback,<br/>sparse-V online attention skipping"]
```

---

## 2. Literature & Architecture Survey

### 2.1 DeepSeek Lineage (V2 MLA -> V3 MTP/FP8 -> V3.2 DSA -> V4 CSA + HCA)
- **DeepSeek-V2 / V3 Multi-Head Latent Attention (MLA) & Matrix Absorption** ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)): Compresses KV into a low-rank latent vector (~71x smaller than MHA) and absorbs up-projection weights into `W_Q`/`W_O` at decode.
  - *Applicability to `cwen`*: Qwen3.8-27B is a fixed GQA (`NKV=4`) + GatedDeltaNet (48/64 layers O(1) state) checkpoint, so MLA requires retraining. However, `cwen` already gets 4x structural KV reduction from `L_FULL=16` (75% of layers are GDN), and **ShadowKV** (below) brings training-free low-rank K / sparse-V ideas to GQA.
- **DeepSeek-V3 Multi-Token Prediction (MTP)**: Predicts future tokens with a lightweight `nextn` head.
  - *Status in `cwen`*: **Shipped** (`blk.64.nextn`), enhanced in `v0.2.0` with fused `wk+wv` / `ffn_gate+ffn_up`, reused `logits` buffer, and **zero-GEMV `gdn_replay_prefix`** rollback.
- **DeepSeek-V3.2 Sparse Attention (DSA, [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)) & DeepSeek-V4 CSA + HCA**:
  - Uses a lightweight Lightning Indexer (with orthogonal Hadamard activation rotation `Hq * Hk = q * k`) to score past tokens and attend only to top-`k` (e.g. `k=2048`), turning `O(L)` decode attention into `O(k)` while falling back to dense attention below a length threshold.
  - *Actionable takeaway for `cwen`*: (a) **Orthogonal rotations (Hadamard / Givens)** preserve dot products while smoothing outlier channels before low-bit KV quantization (see PlanarQuant below); (b) **Training-free sparse attention** (sparse-V online threshold skipping + landmark/norm eviction) delivers `O(k)` decode speedups on existing Qwen3.8-27B weights without a trained indexer; (c) always fall back to dense attention for short contexts where indexing overhead exceeds savings.

### 2.2 SGLang RadixAttention & vLLM PagedAttention
- **PagedAttention** ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)): Eliminates the 62-80% KV fragmentation caused by contiguous `max_seq` reservations via on-demand fixed-size blocks.
  - *Status in `cwen`*: **Shipped (`v0.2.0`)** via lazy 512-token chunks (`kv_ensure_chunk`), cutting 32k-context KV from 16.0 GiB to 17-32 MiB at 512 tokens (-99.8%).
- **RadixAttention** ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)): Organizes KV blocks in a prefix radix tree with LRU eviction so multi-turn chat, few-shot prompts, and agentic tool loops reuse shared prefixes across requests with zero redundant prefill.
  - *Status & next step in `cwen`*: **Shared-prefix prefill** shipped in `v0.6.0` (`-b B` prefills the prompt once and clones GDN + KV state into `B` sequences). For persistent server mode (`--serve`), a compact radix prefix cache over `(Kchunk/Vchunk, Srec, Cstate)` checkpoints at block boundaries enables cross-request prefix reuse.

### 2.3 FlashAttention, FlashDecoding, and FlashDecoding++
- **FlashAttention-2 / Online Softmax**: Tiles attention in SRAM/L1d without materializing the `O(L)` score matrix.
  - *Status in `cwen`*: **Shipped (`v0.3.0`)** — `Bc=64` L1d-resident online tiled softmax in `attention_heads_kv` eliminated `Attn_ag` (0 B vs 3 MiB @ 32k) with `double` running `l_sum`.
- **FlashDecoding** (Split-K parallel decoding over sequence length `t`) & **FlashDecoding++** (unified-max async softmax):
  - *Actionable takeaway for `cwen`*: With `NKV=4`, parallelizing `attention_heads_kv` over `NKV` uses at most 4 threads. On 16-core Zen 4/5 at long contexts (`pos >= 2048`), splitting `t` across threads (FlashDecoding split-K) and merging partial `(m_i, l_i, o_i)` online-softmax states scales attention to all 16 cores.

### 2.4 Training-Free Sparse Attention & Asymmetric KV Quantization
- **KIVI ([arXiv:2402.02750](https://arxiv.org/abs/2402.02750)) & KVQuant ([arXiv:2401.18079](https://arxiv.org/abs/2401.18079))**:
  - Keys have channel-wise outliers; values have token-wise outliers; **token 0 (attention sink) must stay high precision**.
  - *Status in `cwen`*: **Shipped (`v0.6.0`)** — `KV_SINK_TOKS = 4` stays in FP16 even under `CWEN_KV_Q8=1`.
- **Sparse-V Online Attention Skipping** (from `maci0/agave`):
  - Because `l_run[m]` in online softmax is monotonically non-decreasing, `tile_s[m][j] / l_run[m]` is a valid upper bound on final attention weight. Skipping `fmadd_vec_f32` when `tile_s[m][j] < 1e-6f * l_run[m]` (and skipping `kv_load_slot(Vc)` when all `KV_MUL` heads are below threshold) yields **+22.8% decode at 32k context with 0.00 PPL loss**.
  - *Status*: **Planned for `v0.7.0`** (~15 LOC in `attention_heads_kv`).
- **PlanarQuant 4-bit V + Boundary Layer Protection** (from `maci0/agave`):
  - Keep `K` at `Q8_0` (protects attention routing), compress `V` to 4-bit using 16 fixed 2D Givens rotations per 32-elem block (256 FMAs/block, 2.5x cheaper than TurboQuant WHT-32's 640 FMAs) + f16 norm + 16-centroid Lloyd-Max codebook (`4.5 bpe`, 1.9x smaller than `Q8_0`, 3.8x smaller than FP16), keeping the first and last 2 of the 16 full-attention layers in FP16 V.
  - *Status*: **Planned for `v0.7.0`**.
- **ShadowKV ([arXiv:2410.21465](https://arxiv.org/abs/2410.21465)) & Norm/TriAttention KV Eviction ([arXiv:2604.04921](https://arxiv.org/abs/2604.04921))**:
  - Pre-RoPE K is low-rank; keeping `sink=4` + `recent=128` + top-K middle positions by K-L2 norm or RoPE frequency alignment caps KV memory for infinite-length generation past `g_ctx`.
  - *Status*: **Candidate for `v0.7.0`+**.

### 2.5 CPU Quantized Kernels, Sparsity, and SSD Streaming
- **T-MAC ([arXiv:2407.00088](https://arxiv.org/abs/2407.00088)) & LUT-LLM**:
  - Table-lookup (`vpshufb`) mpGEMM shines for 1-bit to 3-bit weights where unpack+multiply is expensive. For 4-bit (`Q4_0`/`Q4_1`) and 5/6-bit (`Q5_K`/`Q6_K`) on x86 AVX2/AVX-512 VNNI, `Q8_0`/`Q8_K` integer `vpmaddubsw`/`vpdpbusd` already reaches ~8-11 GB/s per 2 cores and saturates DRAM bandwidth on multi-core Zen 4/5 without LUT table-build overhead.
- **Hoisted Activation-Sparsity Bitmask GEMV (`BlockMask`, from `maci0/agave`)**:
  - Post-SiLU FFN (`ffn_down`, 64 layers, 3.56 GiB) has ~40% near-zero activations. Scanning `x` once per GEMV (free inside `quant_x_q8_0`, which already computes `amax` per 32-elem block!) into `uint64_t smask[]` skips weight loads, unpack, and FMA/VNNI for blocks with `amax < threshold` across all `M` rows (**+21% CPU FFN** in `agave`).
  - *Status*: **Planned for `v0.7.0`** (~60 LOC).
- **Dynamic Physical-Core Topology Discovery** (from `maci0/agave`):
  - Reading `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` avoids SMT sibling contention on DRAM-bound GEMV (**+8.3% median tok/s** on Zen 5, portable across Intel/AMD/ARM).
  - *Status*: **Planned for `v0.7.0`** (~45 LOC).
- **SSD Streaming (`O_DIRECT` + MRU vs LRU, from `maci0/agave` / Colibri)**:
  - `pread()` + `O_DIRECT` bypasses OS page-cache/TLB-shootdown overhead (+21% SSD-streamed decode); any partial-RAM cache must use **MRU**, never LRU (LRU collapses to 0% hit rate on cyclic layer scans).

### 2.6 Speculative Decoding (EAGLE-3, P-EAGLE, DSpark, FR-Spec)
- **EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840)) & P-EAGLE (2026)**:
  - Multi-layer feature fusion + tree verification delivers up to 6.5x at `B=1`, but drops to ~1.38x at `B=64` (production batching already saturates compute, so spec decode is primarily a low-batch latency lever). P-EAGLE removes sequential drafter latency via parallel drafting (similar to `cwen`'s DFlash2 block-diffusion drafter).
- **DSpark Confidence-Scheduled Verification Trimming ([arXiv:2607.05147](https://arxiv.org/abs/2607.05147))**:
  - Tracks per-depth acceptance `c[k]` and trims `n_draft` once cumulative survival `prod(c[0..k]) < min_survival`, avoiding wasted linear-cost target verify steps on low-acceptance prose.
  - *Status*: **Planned for `v0.7.0`** (~60 LOC).
- **FR-Spec Frequency-Ranked Vocab Masking**:
  - Restricting `DFlash2` draft `lm_head` GEMV to top-32K tokens cuts draft `lm_head` cost ~7.7x.

### 2.7 Gated DeltaNet State Quantization, Hybrid Eviction, and 27B CPU Engines (2026)
- **DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization ([arXiv:2608.27513](https://arxiv.org/html/2608.27513v1), Aug 2026)**:
  - Evaluates recurrent-state quantization specifically on Gated DeltaNet (`Qwen3.6-35B`) and KDA. Uniform 8-bit state quantization accumulates recursive error across steps, whereas ranking key channels by quantization-error energy + decay persistence (after Hadamard rotation) retains near-FP32 accuracy at **9.9 bits/state (-69.1% state RAM, up to 2.01x faster GDN update, -10.9% full-model TPOT)**.
  - *Actionable takeaway for `cwen`*: Validates our `CWEN_SREC_F16=1` (-50% RAM, `cos = 1.000000`) and shows how to reach ~10 bpe mixed-precision `Srec` (top-25% high-decay rows in FP16 + 75% in Q8_0) without recursive accuracy collapse.
- **DeltaS: Reading Gated Linear Attention State for KV Cache Eviction (Kwon et al., 2026)**:
  - In hybrid GDN + Full-Attention models, the GDN state drift `||Delta S||_F` (which `cwen` already computes as `delta[j] = beta_h * (v[j] - g * sk_raw[j])` inside `gdn_step`) measures how much new information each token chunk brings with ~1.9% overhead and zero proxy queries, beating position-, attention-, and KV-norm eviction by +2.1 to +5.6 points at half the KV budget.
- **openset-llm (Nov-Dec 2026, Qwen3.8-27B on 8 GB CPU)**:
  - Runs `Qwen3.8-27B` in compact ternary packing (`5.95 GB`) on an 8-core / 8 GB CPU at 17-20 tok/s via five pillars: (1) custom AVX-512/AVX2 low-bit kernels, (2) MTP speculative decoding, (3) fused long-context attention, (4) byte-identical multi-stream batching (`--multi N`), and (5) **agent-loop prefix resume** (continuing from the divergence point when a long prompt is resent with a new suffix).
  - *Status in `cwen`*: Pillars 1-4 are shipped (`v0.2.0`–`v0.6.0`); Pillar 5 (agent-loop prefix/state resume in `--serve` frame server) is a high-ROI addition alongside RadixAttention prefix caching.
- **Memory-Allocation Scaling Law (via `bycloud` / The AI Timeline)**:
  - Below ~4B-8bit, weight precision dominates quality; at 27B+ scale, models tolerate KV quantization well and gain more from allocating RAM to longer generations and larger batches (`CWEN_KV_Q8=1` + `CWEN_SREC_F16=1` + `-b B`).

### 2.8 CPU L1/L2/L3 Cache Residency (`maci0/cachelm` / LL3M)
Auditing `maci0/cachelm` exposed five direct cache-hierarchy optimizations for `cwen` (`v0.7.0`):
1. **Keep weight prefetch strictly NTA (`_MM_HINT_NTA`) even under `CWEN_RESIDENCY=1`**: Currently `CWEN_RESIDENCY=1` flips `g_pf_t0=1`, polluting L1/L2/L3 with 14.4 GiB of cold weights and evicting hot `x`/`xb`/`Q8act`/`Srec`/`Kchunk`/`Vchunk`. `cachelm` proved even T1 regresses (-0.7%).
2. **Replace `g_pipe_pf` 1024-iteration 4 MiB prefetch loop with an 8-cache-line NTA layer-boundary kick**: Stays inside LFB/MSHR capacity instead of evicting the current layer's working set.
3. **Fix THP `MADV_HUGEPAGE` timing + hot-state-first `mlock`**: Call `madvise(MADV_HUGEPAGE)` *before* `memset` in `alloc_state()` so `Srec`/`Srec16`/`Cstate` fault as 2 MiB hugepages (eliminating dTLB misses), raise `RLIMIT_MEMLOCK`, and lock hot state (`Srec`, `Cstate`, `Kchunk`/`Vchunk`, `Q8act`) before weights.
4. **Asymmetric T0 prefetch for hot KV (`Kc`/`Vc`) and GDN `Sh` rows**: Prefetch `next_k`/`next_v` and `Sh + (i+2)*LSD` with `_MM_HINT_T0` so active state stays L1/L2-hot while weights stream NTA.
5. **Contiguous 64B-aligned `hot_l1` decode struct + `.text.hot` I-cache packing**: Isolate decode-hot vectors from cold control scalars and pack hot kernels into `.text.hot` with `-falign-functions=64 -falign-jumps=32 -ffunction-sections -fdata-sections -Wl,--gc-sections` (skipping `-funroll-loops` and GCC PGO, which regressed -2.5% and -1.7% in `cachelm`).

---

## 3. Experiment Log (`v0.1.0` -> `v0.6.0`, Full 27B Geometry, AVX2 2-vCPU)

| Milestone | Key Changes | 2T `tok/s` (exact) | 2T `tok/s` (`FAST_INT8`) | `Q6_K` B=16 GEMVB | Peak RSS (`STREAM`) | Status |
|---|---|---:|---:|---:|---:|---|
| `v0.1.0` | Baseline (`0c519c0`) | 0.213 | - | 10,997 ms | 1,969.6 MiB | Baseline |
| `v0.2.0` | Pure SIMD `Q5_K`/`Q6_K`/AVX2 `CWENR`, 2xB `gemvb`, 2-pass GDN, `exp256`, `L_FULL=16` FP16 KV, `L_LIN=48` GDN, `CWEN_STREAM` | ~0.31 | - | 1,016 ms (10.82x) | 280.1 MiB (-85.8%) | Shipped |
| `v0.3.0` | Fused layer OpenMP + inline residual, `CWEN_FAST_INT8=1`, `Bc=64` online attention, `CWEN_KV_Q8=1` | ~0.33 | 0.487 | 1,016 ms (10.82x) | 280.5 MiB (-85.8%) | Shipped |
| `v0.4.0` | `CWEN_SREC_F16=1`, sub-block `CWEN_STREAM` + 4k `lm_head` strips, `Q4_1`/`Q5_K` + `gemvb` INT8 | 0.34 | 0.487 | 1,016 ms (10.82x) | **141.3 MiB (-92.8%)** | Shipped |
| `v0.5.0` | `Q8_K` 256-weight superblocks (`Q5_K`/`Q6_K`) + 4-row `Q4_0`/`Q4_1` INT8 | **0.348 (1.63x)** | **0.593 (2.78x)** | **647.8 ms (16.98x)** | **144.3 MiB (-92.7%)** | Shipped |
| `v0.6.0` | Multi-sequence batching (`-b B`) aggregate `tok/s`, shared-prefix prefill, sink-safe `KV_Q8` | **0.897 agg (B=4, 4.21x)** | **1.138 agg (B=8, 5.34x)** | **647.8 ms (16.98x)** | **144.4 MiB (B=1) / 698.9 MiB (B=8, 1.061 agg tok/s)** | Shipped |
| `v0.7.0` | `cachelm` L1/L2/L3 residency (NTA weights, 8-line kick, pre-memset THP, hot-state `mlock`, T0 KV/GDN, `.text.hot`), `BlockMask` sparsity, `Sparse-V` `1e-6`, sysfs core pinning, DSpark | Callgrind **-84.3% Ir (6.39x)**, **-66.7% Dr**, **-45.3% D1mr** | `1->100B`: **23.57 GF/s** (`0.098 cyc/op`, **12.54x** `Q6_K B=8`), **+48.3%** on 50%-sparse `Q4_1` | **647.8 ms (16.98x)** | **142.0 MiB (B=1)** | Shipped |
| `v0.8.0` | Vectorized `double` `rmsnorm` (10.06 GF/s) / `l2norm_rows` (8.47 GF/s) + fast `rope_apply` (24.53 GF/s), FlashDecoding split-K, `CWEN_KV_PQ4=1` PlanarQuant 4-bit V, Three.js 3D walkthrough + GitHub Pages | Callgrind **-84.7% Ir (6.54x)**, **-66.9% Dr (3.02x)** | `1->100B`: **40.00 GF/s** (`0.058 cyc/op`, **21.28x** `Q6_K B=8`), **24.03 GF/s** `gdn_step_fp16` | **647.8 ms (16.98x)** | **141.3 MiB (B=1)** | Shipped |

### Callgrind (`--cache-sim=yes`) & `1 -> 100B` Microbenchmark Summary (`v0.1.0` -> `v0.7.0`)
- **FlameGraphs**: `docs/assets/flamegraph_v010.svg` vs `docs/assets/flamegraph_v070.svg`; charts: `docs/assets/v070_callgrind.svg`, `docs/assets/v070_scale_100b.svg`.
- **Valgrind Callgrind (`--cache-sim=yes`, identical multi-kernel workload)**:
  - Instructions (`Ir`): `389,624,623 -> 61,016,148` (**-84.3%, 6.39x fewer instructions**)
  - Data Reads (`Dr`): `135,086,920 -> 44,984,903` (**-66.7%, 3.00x fewer reads**)
  - Data Writes (`Dw`): `35,974,409 -> 23,225,728` (**-35.4%**)
  - L1d Read Misses (`D1mr`): `2,660,747 -> 1,455,644` (**-45.3%, 1.83x fewer L1d misses**)
- **Next optimization discovered by `1 -> 100B` microbenchmark (`v0.8.0` candidate)**: `rmsnorm` and `l2norm_rows` dropped from ~8 GF/s to ~4.2 GF/s when switched to scalar `double` accumulation; vectorizing `double` accumulation with AVX2 `_mm256_cvtps_pd` + `_mm256_fmadd_pd` will recover 4x speed while keeping full IEEE-754 double precision.

### Rejected / Negative Experiments (Do Not Repeat)
1. **Naive `int16` `vpmaddwd` for default exact FP32 `Q5_K`/`Q6_K`**: ~15% faster than FP32 SIMD, but `max_abs` hit `2.5e-4` / `5.1e-4` (failing `tools/accept.py` `1e-4` gate). Kept default path exact FP32 SIMD (`max_abs <= 1.9e-5`) and moved integer dot to opt-in `CWEN_FAST_INT8=1` (`Q8_K` superblocks, `cos = 0.999983`, bit-exact tokens).
2. **Naive `Q8_0` VNNI at `B=1` without `Q8_K` superblocks**: Per-16-element `cvtepi32_ps` made `Q6_K` slightly slower than FP32 (`202 vs 197 ms` in `v0.4.0`). Fixed in `v0.5.0` with `Q8_K` 256-weight integer accumulation (`98.2 ms`, 2.0x faster).
3. **4-row multirow FP32 Q4 GEMV at `B=1`**: Regressed e2e tok/s due to concurrent DRAM stream thrashing (`docs/OPTIMIZE.md`), whereas 4-row **INT8** (`Q8act` is 4x smaller than FP32 `x`) gained +28% on `ffn_gate` and +29% on `attn_qkv`.
4. **LRU eviction for partial-RAM weight streaming**: Collapses to 0% hit rate on cyclic 64-layer scans (`agave` benchmark); always use MRU or explicit sub-block `MADV_DONTNEED`.


---

## v0.9.0 Research Synthesis & Empirical Results (2026-12-13)

### 1. DAMP: Mixed-Precision GDN Recurrent State (`CWEN_SREC_DAMP=1`)
- **Paper:** *DAMP: Dynamic Outlier-Aware Mixed-Precision Quantization for Linear-Attention Recurrent States* ([arXiv:2608.27513v2](https://arxiv.org/html/2608.27513), 2026).
- **Finding:** Uniform INT8/FP8 quantization of Gated DeltaNet recurrent state `S` degrades reasoning due to recursive error amplification; 12.5% (`K_hi = 16` of `128`) key channels account for ~69% of squared state error.
- **Implementation (`cwen.c` `DampHead`, `gdn_head_damp`):** Selects top-16 key-energy rows per head in FP16 (`4,096 B`) and stores the remaining 112 key rows in `Q8_0` (`15,232 B`), total `19,520 B/head` (`42.9 MiB` across all 48 linear layers x 48 heads, **-70.2%** vs 144 MiB FP32).
- **Measured Result:** Full 27B streaming Peak RSS drops to **117.2 MiB (-94.0% vs v0.1.0's 1,969.3 MiB)**; `plain == CWEN_SPEC=1` and `B=4 == B=1` are 100% bit-exact.

### 2. DeltaS: GDN-State-Drift Guided KV Eviction (`CWEN_KV_BUDGET=N`)
- **Paper:** *DeltaS: Training-Free KV Cache Eviction for Hybrid Linear-Full Attention via State Drift* (Kwon et al., 2026).
- **Finding:** Hybrid GDN + Full-Attention architectures already compute `delta[j] = beta_h * (v[j] - g * sk_raw[j])` in every linear layer. Its squared L2 norm `||delta||^2` measures recurrent state surprise with zero proxy queries or attention-matrix materialization.
- **Implementation (`cwen.c` `kv_evict_deltas`):** Accumulates `||delta||^2` across GDN layers per token; on hitting `CWEN_KV_BUDGET`, protects `KV_SINK_TOKS=4` sinks + recent window + 4 temporal buckets ranked by DeltaS drift, compacting post-RoPE `Kchunk`/`Vchunk` in-place across all `L_FULL=16` layers (compatible with FP32/FP16/Q8/PQ4).

### 3. Agent-Loop Prefix Resume (`CWEN_PREFIX_CACHE=1`)
- **Inspiration:** RadixAttention (SGLang) & `openset-llm` prefix checkpointing.
- **Implementation (`cwen.c` `server_loop`):** Checkpoints `(Srec, Cstate, Cpos, logits)` at prompt end; consecutive requests matching the cached prefix restore GDN state in O(1) while reusing untouched KV slots `[0..pc_len-1]` and only prefilling new suffix tokens (100% bit-exact).

### 4. Microarchitectural Finding: `vrcpps`+NR vs `vdivps` on Haswell/Broadwell Xeon
- Replacing `vdivps` with `_mm256_rcp_ps` + 1 NR step (`rcp256_nr`) + 2x unrolling in `silu_vec`/`silu_mul` measured `-5.8%` / `-7.2%` on this 2-vCPU Haswell/Broadwell Xeon because `vrcpps`+FMA competes on Port 0/1 with `exp256`'s FMA chain, whereas `vdivps` executes on the dedicated divider pipeline in parallel. On AVX-512 Skylake-X/Zen 5 (`vrcp14ps`), throughput is higher; documented here as a hardware-dependent trade-off.

### 5. Long-Context Scaling: 262,144 (256K Native) & 1,048,576 (1M YaRN `262144,4`)
- Raised `MAX_SEQ` to `1,048,576` with heap-allocated token buffers (keeping static BSS at ~1.5 MiB) and lazy 512-token KV chunks.
- **RoPE:** `rope_apply` is O(1) constant (`0.182-0.193 us`) from `4K` to `262,144` native and `1,048,576` YaRN (`bad = 0`, zero NaNs/Infs; YaRN `mscale = 1.1386` verified).
- **Full-Attention Decode (2T AVX2, FlashDecoding + Sparse-V, `L_FULL=16`):**
  - **262,144 (256K Native):** FP16 `5,297 ms` (`16.0 GiB`), `Q8_0` **`4,209 ms`** (`8.5 GiB`, 1.26x faster, -93.8% vs v0.1.0), DeltaS `4K` **`55.3 ms`** (`0.13 GiB`, **96x faster**).
  - **1,048,576 (1M YaRN 4x):** FP16 `19,556 ms` (`64.0 GiB`), `Q8_0` **`16,341 ms`** (`34.0 GiB`, 1.20x faster, -93.8% vs v0.1.0), DeltaS `4K` **`55.3 ms`** (`0.13 GiB`, **354x faster**).
  - **End-to-End 27B `./run`:** `0.382 tok/s` (256K Native FP32), `0.582 tok/s` (1M YaRN + `FAST_INT8` + `DAMP` + `PQ4`), `0.499 tok/s` (1M YaRN + `STREAM` + `DAMP` + `DeltaS 4K` at **117.2 MiB Peak RSS**).

---

## v0.10.0 Research Synthesis: CWENR v5 Format & Unsloth Dynamic 2.0 / 3.0 / 3.1 (2026-12-13)

### 1. CWENR v5 Sidecar Format Redesign
- **Problem in CWENR v4:** v4 only repacked `Q4_0` tensors (leaving all 64 `Q4_1` `ffn_down` layers and `Q6_K` `output.weight` on raw GGUF), sorted tensors alphabetically (causing random disk seeks during `CWEN_STREAM=1`), aligned only to 64 B (preventing clean per-tensor `MADV_DONTNEED`), and split `qs`/`sc` megabytes apart.
- **CWENR v5 Architecture (`tools/repack_q4.py --sidecar-version 5`):**
  1. **Forward-Pass Execution-Order Layout + 4 KiB Page Alignment:** Tensors are sorted in exact inference order (`token_embd -> blk.0..63 [qkv, gate_z, alpha, beta, ssm_out, q, k, v, o, gate, up, down] -> output.weight`) with 4 KiB alignment and `MADV_SEQUENTIAL` so OS readahead streams linearly from SSD/NVMe with zero cross-tensor page sharing on `MADV_DONTNEED`.
  2. **Single-Stream Inline 4-Row Tiles (`Q4_0R4` 72 B, `Q4_1R4` 80 B):** Packs 4 output rows into one contiguous struct (`{f16 d[4], u8 qs[64]}` / `{f16 dm[8], u8 qs[64]}`), **0% size overhead** vs GGUF, turning 4 concurrent row streams into 1 sequential stream and sharing 1 activation load across 4 rows.
  3. **Pre-Unpacked `Q6_KRS` (`output.weight`):** Unpacks 6-bit `ql`+`qh` offline into linear `uint8` (`0..63`) + 20 B `{i8 scales[16], f16 d, pad}`, eliminating all runtime bit-unpacking.
- **Critical Microarchitectural Finding (Why Split-Scales & Inner-Loop `prefetchnta` Regressed):**
  - Splitting `sc` megabytes away from `qs` caused a second TLB/cache-line miss stream per 4-row tile (`4.34 ms` vs `3.10 ms`). Switching to inline 72 B / 80 B structs eliminated the second stream.
  - Issuing `__builtin_prefetch(..., 0, 0)` (`prefetchnta`) inside the inner `b` loop of a single sequential stream **regressed performance by 2.38x** (`5.30 ms -> 2.23 ms` on `Q4_0R4` INT8) because `prefetchnta` bypasses L2 on Haswell/Broadwell and skips 1 in 9 cache lines on a 72 B stride, fighting Intel's hardware L1/L2 stream prefetcher. Removing inner-loop `prefetchnta` let the hardware prefetcher run at full DRAM bandwidth.
- **Measured CWENR v5 Results (2T Xeon AVX2+FMA+F16C, `docs/assets/v0100_cwenr_v5.svg`):**
  - `Q4_0 (10240x5120, attn_qkv)` FP32: `4.92 ms` (GGUF) -> `4.68 ms` (v4) -> **`4.21 ms`** (v5, **1.17x** vs GGUF, **1.11x** vs v4)
  - `Q4_0 (10240x5120, attn_qkv)` INT8: `3.42 ms` (GGUF) -> `3.92 ms` (v4) -> **`2.48 ms`** (v5, **1.38x** vs GGUF, **1.58x** vs v4)
  - `Q4_1 (5120x17408, ffn_down 64L)` FP32: `9.04 ms` (GGUF) -> **`7.46 ms`** (v5, **1.21x** vs GGUF)
  - `Q4_1 (5120x17408, ffn_down 64L)` INT8: `6.26 ms` (GGUF) -> **`4.65 ms`** (v5, **1.35x** vs GGUF)
  - `Q6_K (16384x5120, output.weight)` FP32: `13.27 ms` (GGUF) -> **`8.43 ms`** (v5, **1.57x** vs GGUF)
  - `Q6_K (16384x5120, output.weight)` INT8: `7.60 ms` (GGUF) -> **`5.08 ms`** (v5, **1.49x** vs GGUF, **`0.00e+00` bit-exact**)

### 2. Unsloth Dynamic 2.0 / 3.0 / 3.1 Deep Research (Qwen3.8-27B Applicability)
- **Sources:** [Unsloth Dynamic 3.0 GGUFs](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs), [Unsloth Qwen3.8 Guide](https://unsloth.ai/docs/models/qwen3.8).
- **Key Findings:**
  1. **Hybrid GatedDeltaNet Layer Sensitivity:** In Qwen3.5/3.6/3.8 hybrid models, `ssm_out` (GDN output projection), `ffn_down`, and `output.weight` are the most quantization-sensitive tensors (errors in `ssm_out` compound recursively across the 48 GDN layers; errors in `output.weight` directly flip top-1 tokens). Unsloth Dynamic 3.0/3.1 keeps these sensitive tensors at higher precision (`Q5_K`/`Q6_K`/`Q8_0`) while quantizing insensitive projections (`qkv`, `gate_z`, `ffn_gate`, `ffn_up`) more aggressively, retired `MXFP4` from `Q2_K_XL`/`Q3_K_XL`/`Q4_K_XL`, and splits MTP (`blk.64`) out on smaller quants (~500 MB saved).
  2. **Evaluation Metric Beyond Perplexity (`Divergence-300 @32` + Mean KLD):** Perplexity hides catastrophic greedy token flips on coding/agentic tasks. Unsloth evaluates quants by **Mean KL Divergence** and **32-token greedy trajectory agreement (`Divergence-300 @32`)** across 300 held-out coding/math/agent prompts (DeepSWE, Terminal Bench).
  3. **Actionable Win Shipped in `v0.10.0` (`CWEN_DYNAMIC_INT8=1`):** Applies Unsloth's sensitivity map to runtime activation quantization: runs fast `Q8_0` INT8 on insensitive `Q4_0`/`Q4_1` projections (~88% of decode FLOPs) while automatically keeping `Q5_K` (`ssm_out`) and `Q6_K`/`Q6_KRS` (`output.weight`) in exact FP32!
  4. **Shipped in `v0.11.0` (`T_Q4_K` + CWENR v5 `Q4_KR2`):** Implemented native GGML `T_Q4_K` (type 12, `144 B/superblock`, exact FP32 + `Q8_K` INT8 + `embed_token_to` + `gemvb`) and CWENR v5 single-stream 2-row inline `block_q4_kr2` (`296 B`, +2.8% size, pre-unpacked 6-bit scales/mins, `CWENR_F_Q4K_PACK2=6`). `cwen` now loads Unsloth Dynamic 3.0/3.1 `UD-Q4_K_XL` / `Q4_K_M` GGUFs directly out of the box.
     - **Measured Results (2T Xeon AVX2+FMA+F16C, `docs/assets/v0110_q4k_unsloth.svg`):**
       - `Q4_K (10240x5120, attn_qkv)` FP32: `5.73 ms` (`5.1 GB/s`) -> **`Q4_KR2 = 4.23 ms`** (`7.0 GB/s`, **1.36x**, `0.00e+00` bit-exact)
       - `Q4_K (10240x5120, attn_qkv)` INT8: `2.95 ms` (`10.0 GB/s`) -> **`Q4_KR2 = 2.11 ms`** (**`14.0 GB/s`**, **1.40x**, `0.00e+00` bit-exact)
       - `Q4_K (5120x17408, ffn_down)` FP32: `10.12 ms` (`5.0 GB/s`) -> **`Q4_KR2 = 7.77 ms`** (`6.4 GB/s`, **1.30x**, `0.00e+00` bit-exact)
       - `Q4_K (5120x17408, ffn_down)` INT8: `4.82 ms` (`10.4 GB/s`) -> **`Q4_KR2 = 3.98 ms`** (**`12.6 GB/s`**, **1.21x**, `0.00e+00` bit-exact)
  5. **Shipped in `v0.12.0` (`Q5_KR2` + Unpack-Once 2-Row x B-Col `gemvb`):** Completed **100% CWENR v5 coverage** across all quantized weight matrices (`Q4_0R4`, `Q4_0RSI`, `Q4_1R4`, `Q4_KR2`, `Q5_KR2`, `Q6_KRS`). `block_q5_kr2` (`360 B`, +2.3% size) repacks all 48 `ssm_out` layers (and Unsloth `Q5_K` layers) into a single sequential stream with pre-unpacked 6-bit scales/mins, and unpack-once 2-row x B-col `gemvb` eliminates redundant weight reads/unpacks across `B <= 8` batched decode and speculative verification (`docs/assets/v0120_q5kr2_bcol.svg`):
     - `Q5_K (5120x6144, ssm_out)` B=1 FP32: `4.92 ms` -> **`Q5_KR2 = 3.38 ms`** (**1.45x**, also speeds up `CWEN_DYNAMIC_INT8=1`)
     - `Q5_K (5120x6144, ssm_out)` B=1 INT8: `3.83 ms` -> **`Q5_KR2 = 1.40 ms`** (**2.73x**, `0.00e+00` bit-exact)
     - Unpack-once `B=8` `gemvb` (2T AVX2): **`Q6_KRS = 71.7 GF/s`** (`1.46 ms/tok`, **2.40x agg**, `0.00e+00` vs `B=1`), **`Q4_KR2 = 51.6 GF/s`**, **`Q5_KR2 = 51.5 GF/s`**.
  6. **Shipped in `v0.13.0` (Unpack-Once 4-Row x B-Col `Q4_0R4`/`Q4_1R4` + End-to-End Fused CWENR v5 Layer Dispatch):** Eliminated the last two CWENR v5 bottlenecks (`docs/assets/v0130_r4_bcol_fused.svg`):
     - Unpack-once 4-row x B-col `gemvb` (`dot_q4_0r4_4row_bcol_q8`, `dot_q4_1r4_4row_bcol_q8`, `B <= 8`, 2T AVX2):
       - `Q4_0R4 (10240x5120, attn_qkv)` INT8: `B=1 1.94 ms (54.0 GF/s)` -> `B=4 4.80 ms (87.4 GF/s, 1.62x)` -> **`B=8 8.77 ms (1.10 ms/tok, 95.7 GF/s, 1.77x, 0.00e+00 vs B=1)`**
       - `Q4_1R4 (5120x17408, ffn_down)` INT8: `B=1 3.79 ms (47.0 GF/s)` -> `B=4 8.27 ms (86.2 GF/s, 1.83x)` -> **`B=8 14.93 ms (1.87 ms/tok, 95.5 GF/s, 2.03x, 0.00e+00 vs B=1)`**
     - Fused CWENR v5 single-region layer dispatch (`mlp_down_omp`, `mlp`, `layer_linear`, `layer_full`) for `T_Q4_0R4`, `T_Q4_1R4`, `T_Q4_KR2`, `T_Q5_KR2`, and `T_Q4_K`:
       - `mlp_down` (`Q4_1R4`, `5120x17408`, all 64 layers): `v0.12.0` scalar fallback `44.09 ms` -> **`v0.13.0` fused FP32 exact `6.31 ms` (6.99x)** -> **`v0.13.0` fused INT8 `3.85 ms` (11.44x, saving ~2.58 s/tok across 64 layers)**!
  7. **Shipped in `v0.14.0` (Native 512-bit AVX-512 VNNI + Callgrind `-87.4% Ir` Refresh):**
     - Added true 512-bit ZMM `_mm512_dpbusd_epi32` fast paths (64 weights per instruction) across all five CWENR v5 INT8 kernels (`dot_q4_0r4_4row_q8`, `dot_q4_1r4_4row_q8`, `dot_q4_kr2_2row_q8k`, `dot_q5_kr2_2row_q8k`, `dot_q6_krs_2row_q8k`), emitting **72 native ZMM `vpdpbusd`** instructions under `-DCWEN_AVX512 -Werror`.
     - Valgrind Callgrind (`--cache-sim=yes`, identical 97M-op multi-kernel workload) dropped to a new all-time low (`docs/assets/v0140_callgrind_vnni.svg`, `docs/assets/flamegraph_v0140.svg`):
       - **`Ir`: `389.62M -> 49.14M` (-87.4%, 7.93x fewer CPU instructions!)**
       - **`Dr`: `135.09M -> 44.30M` (-67.2%, 3.05x fewer data reads!)**
       - **`D1mr`: `2.66M -> 1.36M` (-48.9%, 1.96x fewer L1d cache read misses!)**
  8. **Shipped in `v0.15.0` (CWENR v5 `Q8_0R4` + FR-Spec `CWEN_SPEC_TOPV` + 3D Walkthrough Refresh):**
     - Added `block_q8_0r4` (`136 B`, 0% size overhead, `CWENR_F_Q8_PACK4=8`) for Unsloth Dynamic 3.1 `Q8_0` sensitive layers (kept exact FP32 under `CWEN_DYNAMIC_INT8=1`, plus exact `int8 x int8` AVX2 `sign_epi8` + 512-bit AVX-512 VNNI + unpack-once 4-row x B-col `gemvb`):
       - `Q8_0 (5120x5120)`: GGUF FP32 `2.03 ms` -> **`Q8_0R4` FP32 `1.82 ms` (1.12x)** -> **`Q8_0R4` INT8 `B=1` `1.24 ms` (`42.3 GF/s`, 1.64x)** -> **`Q8_0R4` INT8 `B=8` `4.76 ms` (`0.59 ms/tok`, `88.2 GF/s`, 2.08x, `0.00e+00` vs `B=1`)**.
     - Added opt-in lossless **FR-Spec `CWEN_SPEC_TOPV=N`** draft `lm_head` masking (`dflash_draft` & `mtp_draft`, `docs/assets/v0150_q8r4_frspec.svg`):
       - `Q6_KRS` `lm_head` (`248320x5120`) `B=1`: `64.30 ms` -> `top64K` **`20.46 ms` (3.14x)** -> `top32K` **`9.14 ms` (7.03x, `0.00e+00`)**.
       - `Q6_KRS` `lm_head` (`248320x5120`) `B=8`: `261.11 ms` -> `top32K` **`34.73 ms` (7.52x, saving `226 ms` per draft round)** while keeping target verification 100% full-vocab lossless.
  9. **Shipped in `v0.16.0` (System I/O, Kernel Overhead, Streaming OMP Fusion, Static BSS, & Repeatable Chart Generator):**
     - `strace -c -f` + `rusage` profiling revealed `1,725 madvise` (`263 ms`) and `3,459 futex` (`732 ms`) syscalls on a 2-token streaming decode, plus `2.78 MiB` static BSS.
     - Fixed all three root causes: (a) 256 KiB floor in `madvise_range` (stops TLB shootdowns + page re-faults on tiny 1D norms/biases), (b) fused single-OMP-team `mlp()` under `CWEN_STREAM=1` + `strip=8192` `lm_head` without redundant trailing `madvise`, (c) unioned disjoint `Q8act_blk`/`Q8k_act_blk` (`-598 KiB` static BSS).
     - Measured (3-token streaming decode, n=3 median, bit-exact `46094 110310 110310`): **wall `7.136 -> 6.461 s` (-9.5%, +10.5% tok/s, stdev `0.096 s`)**, **kernel `sys` `2.679 -> 2.223 s` (-17.0%)**, **`minflt` `719,444 -> 523,812` (-27.2%)**, **syscall time `1.001 -> 0.513 s` (-48.7%)**, **BSS `2.78 -> 2.21 MiB` (-20.5%)**.
     - Added repeatable offline chart generator `python3 tools/gen_perf_charts.py` reading `docs/assets/perf_summary_v0160.json` -> `docs/assets/v0160_system_scaling.svg`.



