<div align="center">

<img src="docs/assets/logo.svg" alt="cwen" width="640"/>

**Pure-C inference for Qwen3.8-27B on the CPU you already own.**

mmap Q4 GGUF · AVX2/AVX-512 kernels · GatedDeltaNet hybrid · lossless speculative decoding off the model's own MTP head · single-file `cwen.c`

`make` · `./cwen model.gguf prompt.ids 96 -d 8` · lossless

</div>

---

## What it is

cwen is a from-scratch, dependency-free C engine that mmaps a Q4_0-quantized
Qwen3.8-27B GGUF and decodes on a desktop CPU (AMD Zen 3+ baseline, AVX-512
optional). One translation unit (`cwen.c`) holds the whole stack: GGUF/CWENR
loaders, quantized GEMV kernels, the qwen3.5 hybrid backbone (GatedDeltaNet +
periodic full attention), speculative decoding with two swappable drafters,
and a stdin/stdout frame server for harnesses.

Design goals: correctness gates before speed, bandwidth-honest kernels, no
heap repacking at load, and every knob failing loudly instead of silently.

## Features

- **Quantized CPU decode** - fused unpack+MAC GEMV for Q4_0/Q4_1/Q5_K/Q6_K/
  Q8_0/F32 plus offline CWENR sidecar layout (split scales, interleaved pairs)
  that halves weight traffic; OpenMP over output rows, one CCD by default.
- **Hybrid backbone** - GatedDeltaNet recurrent layers with periodic full
  attention (1:3), interleaved partial mRoPE, depthwise causal conv.
- **Speculative decoding, lossless** - block verify with batched GEMV
  (weights stream once per block), greedy prefix walk + bonus token,
  snapshot/rollback of recurrent state. Bit-identical to serial decode:
  - *n-gram drafter* - prompt-lookup over token history, zero weights;
    optional counted map persisted across runs (`CWEN_NGRAM_CACHE`).
  - **MTP nextn drafter** - the model's own `blk.64` head, already in the
    GGUF. Auto-detected, no sidecar, no download (`CWEN_MTP=0` opts out).
  - **DFlash2 drafter** - trained 5-layer block-diffusion model conditioned
    on target hidden states, with grouped dynamic convs and a top-16
    candidate selector. Packs to ~2 GB Q8_0.
- **Long context** - runtime context window to 32k (`CWEN_CTX`) and opt-in
  YaRN rope scaling (`CWEN_ROPE_YARN`).
- **Verification culture** - gemv goldens vs numpy, e2e residual compares vs
  a numpy reference, a pinned decode-chain gate, loader fuzzing,
  microbenchmarks, and an interleaved A/B suite proving speculation never
  changes output.

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/maci0/cwen/main/install.sh | bash
```

Or from an existing checkout:

```bash
./install.sh
./cwen update --check   # or ./cwen upgrade to update in place
```

### CWENR v5 weight sidecar

The GGUF stores per-block scales inline in arbitrary tensor order; the **CWENR v5 sidecar** repacks `Q4_0`, `Q4_1`, `Q4_K` (Unsloth Dynamic 3.0/3.1 `UD-Q4_K_XL` / `Q4_K_M`), and `Q6_K` offline in **forward-pass execution order** with **4 KiB page alignment** (`MADV_SEQUENTIAL` streaming):
- **Interleaved dual-mat pairs (`Q4_0RSI`)**: `ffn_gate+ffn_up` and `attn_k+attn_v` interleaved so one sweep produces two outputs.
- **Single-stream inline 4-row tiles (`Q4_0R4` 72 B, `Q4_1R4` 80 B)**: 0% size overhead vs GGUF, turning 4 concurrent row streams into 1 sequential hardware-prefetched stream (**1.38x** faster on `Q4_0` INT8 / **1.58x** vs v4; **1.35x** faster on 64-layer `ffn_down` `Q4_1` INT8).
- **Single-stream inline 2-row `Q4_KR2` (296 B)**: pre-unpacks 6-bit `Q4_K` scales/mins offline (**1.40x** faster on `Q8_K` INT8 at **14.0 GB/s** on 2 vCPUs, **1.36x** on exact FP32, `0.00e+00` bit-exact).
- **Pre-unpacked `Q6_KRS` (`output.weight`)**: unpacks 6-bit `ql`+`qh` offline into linear `uint8` (`0..63`) + 20 B scales (**1.57x** faster on exact FP32, **1.49x** faster on `INT8` with `0.00e+00` bit-exact error).

```bash
make repack        # -> model/<name>.cwenr (CWENR v5, auto-mmap)
```

Same tokens, same API - detection is automatic, `CWEN_REPACK=FILE` overrides,
and a missing sidecar falls back to plain GGUF. Combine with `CWEN_DYNAMIC_INT8=1`
(Unsloth Dynamic-inspired sensitivity-aware INT8: fast `Q8_0`/`Q8_K` on `Q4_0`/`Q4_1`/`Q4_K`
while keeping `Q5_K` `ssm_out` and `Q6_K` `output.weight` exact FP32).

### Speculative decoding

```bash
# the model's own MTP nextn head: no sidecar, picked up automatically
CWEN_SPEC=1 ./cwen model.gguf prompt.ids 256 -d 8

# n-gram drafter instead (zero weights; great on repeats/code/tool calls)
CWEN_MTP=0 CWEN_SPEC=1 ./cwen model.gguf prompt.ids 256 -d 8

# trained DFlash2 drafter (~2 GiB sidecar, one-time pack)
# fetch incoai/Qwen3.8-27B-DFlash2 with any HF client; the packer defaults
# to the HF-cache snapshot (pass a path if you keep it elsewhere)
.venv/bin/python tools/pack_dflash.py        # packs it -> model/dflash2.spec
CWEN_DFLASH=model/dflash2.spec ./cwen model.gguf prompt.ids 256 -d 8

# persistent n-gram map + long context
CWEN_SPEC=1 CWEN_NGRAM_CACHE=ngc.bin CWEN_CTX=16384 \
  CWEN_ROPE_YARN=8192,4 ./cwen model.gguf prompt.ids 512 -d 8
```

Drafted blocks are verified in one sweep; accepted prefixes are exact target
argmaxes, so output is bit-identical to serial decoding.

## Performance

Measured on Zen 5 (9950X, one CCD), AVX-512, shared-box conditions:

| Configuration | Result |
|---|---|
| Serial decode | ~2.8 tok/s |
| + n-gram drafter (pattern workloads) | 1.4-3.6x |
| + MTP nextn drafter (no sidecar) | 1.08-1.37x on 4 of 5 workloads, 0.90x on prose; 1.4-8.0 tokens kept/cycle |
| + DFlash2 drafter (repeat-heavy) | **1.66x wall**, 5-6 tokens kept/cycle |
| Verify-block ceiling (B=8) | 3.91x vs serial forwards |

Acceptance is precision-sensitive: drafter weights want **Q8_0 or better**
(Q4_0 acceptance measured at zero).
<div align="center">
<img src="docs/assets/v070_scale_100b.svg" width="400" />
&nbsp;
<img src="docs/assets/v070_callgrind.svg" width="400" />
</div>

### Long-Context Scaling: 262,144 (256K Native) & 1,048,576 (1M YaRN)

`CWEN_CTX` supports up to **1,048,576 tokens** (`262,144` native, `1,048,576` via `CWEN_ROPE_YARN=262144,4`) with O(1) `rope_apply` (`0.18-0.19 us`) and lazy 512-token KV chunks. Measured on 2-vCPU AVX2+FMA (Qwen3.8-27B, `L_FULL=16`, FlashDecoding + Sparse-V):

| Context | Mode | 16L Attention (ms/tok) | 16L KV RAM | Notes |
|---|---|---:|---:|---|
| 262,144 (256K Native) | FP16 (default) | 5,297 ms | 16.0 GiB | -88.4% vs v0.1.0 FP32 (137.4 GiB) |
| 262,144 (256K Native) | `CWEN_KV_Q8=1` (sink4) | 4,209 ms | 8.5 GiB | 1.26x faster, -93.8% KV RAM |
| 262,144 (256K Native) | `CWEN_KV_BUDGET=4096` (DeltaS) | **55.3 ms** | **0.13 GiB** | **96x faster**, O(1) bounded memory |
| 1,048,576 (1M YaRN 4x) | FP16 (default) | 19,556 ms | 64.0 GiB | -88.4% vs v0.1.0 FP32 (549.8 GiB) |
| 1,048,576 (1M YaRN 4x) | `CWEN_KV_Q8=1` (sink4) | 16,341 ms | 34.0 GiB | 1.20x faster, -93.8% KV RAM |
| 1,048,576 (1M YaRN 4x) | `CWEN_KV_BUDGET=4096` (DeltaS) | **55.3 ms** | **0.13 GiB** | **354x faster**, **117.2 MiB** total 27B RSS w/ `STREAM+DAMP` |

<div align="center">
<img src="docs/assets/v0120_q5kr2_bcol.svg" width="820" />
<img src="docs/assets/v0130_r4_bcol_fused.svg" width="820" />
<img src="docs/assets/v0140_callgrind_vnni.svg" width="820" />
<img src="docs/assets/v0150_q8r4_frspec.svg" width="820" />
<img src="docs/assets/v0160_system_scaling.svg" width="820" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v0110_q4k_unsloth.svg" width="820" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v0100_cwenr_v5.svg" width="820" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v090_long_ctx_256k_1m.svg" width="820" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v060_batch_toks.svg" width="810" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v050_toks.svg" width="810" />
</div>
<br/>
<div align="center">
<img src="docs/assets/v050_speedup.svg" width="400" />
&nbsp;
<img src="docs/assets/v050_memory.svg" width="400" />
</div>
<br/>
<div align="center">
<img src="docs/assets/acceptance.svg" width="400" />
&nbsp;
<img src="docs/assets/block_ceiling.svg" width="400" />
</div>

Runtime optimization knobs (`v0.8.0`): `-b B` / `CWEN_BATCH=B` (multi-sequence batching `B=1..8`, **5.34x** agg `tok/s`), `CWEN_STREAM=1` (**141-144 MiB** 27B Peak RSS), `CWEN_SREC_F16=1` (FP16 GDN state), `CWEN_KV_Q8=1` (lazy Q8_0 KV with `pos < 4` FP16 sink protection), `CWEN_KV_PQ4=1` (asymmetric `Q8_0` K + 4.5 bpe Givens-rotated `PlanarQuant` V), `CWEN_FAST_INT8=1` (`Q8_K` superblock + 4-row INT8 SIMD), `CWEN_ACT_SPARSITY=<f>` (hoisted `BlockMask` activation sparsity), `CWEN_PIN_CORES=1` (sysfs physical-core pinning), `CWEN_DSPARK_MIN_SURV=<f>` (DSpark draft trimming).

Interactive website & 3D visual walkthrough: **[maci0.github.io/cwen](https://maci0.github.io/cwen/)** ([3D Walkthrough](https://maci0.github.io/cwen/visual-walkthrough/)) · [docs/DESIGN.md](docs/DESIGN.md) · [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) · Callgrind FlameGraphs (`docs/assets/flamegraph_v010.svg` vs `flamegraph_v080.svg`).

## Repository map

| Path | Role |
|---|---|
| `cwen.c` | model, state, caches, orchestration, and fused call sites |
| `cwen_backend.h` | tensor/layout contract, backend interface, and shared dispatch |
| `cwen_scalar.h` | portable scalar reference backend |
| `cwen_x86.h` | AVX2 and AVX-512 backend implementations |
| `cwen_tune.h` | GA-tuned OpenMP/kernel constants |
| `Makefile` | build, goldens, benches, lint, fuzz entry points (`make help`) |
| `tools/` | download, tokenize, goldens, numpy references, packing, sweeps, fuzzing |
| `docs/DESIGN.md` | architecture, key decisions, PR history, technique comparison |
| `docs/OPTIMIZE.md` | per-kernel optimization lab notes |
| `docs/research/` | autoresearch loop journal |
| `docs/THREAT_MODEL.md` | loader threat model for fuzzing |
| `ref/` | llama.cpp sources kept locally for study (not part of the build) |

Weights, sidecars, goldens and outputs are generated at runtime and gitignored.

## Correctness & testing

```bash
make verify        # gemv goldens vs the model on disk
make verify-reproducible   # rebuild-and-compare: byte-identical binary across path/locale/TZ
make verify-e2e    # 4-layer residual compare vs numpy reference
make bench-spec    # speculation microbench: batched GEMV, rollback, block sweep
.venv/bin/python tools/spec_e2e.py --quick   # plain-vs-spec stream equality suite
make fuzz-run      # libFuzzer + ASan over GGUF/CWENR/.spec/frame parsers
make lint          # cppcheck + shellcheck + ruff + ty
```

The durable gate (`tools/test_speed_gates.sh`) pins the decode chain so
weight or kernel changes cannot silently alter output.

## Docs

- [docs/DESIGN.md](docs/DESIGN.md) - why GGUF Q4_0, the hybrid backbone, key
  decisions K1-K18, speculative-decoding landscape with measured numbers
- [docs/OPTIMIZE.md](docs/OPTIMIZE.md) - kernel optimization loop history
- [CHANGELOG.md](CHANGELOG.md) - dated lab notebook
- [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) - what the loaders defend against

## Credits

- Qwen3.8-27B by [Qwen](https://huggingface.co/Qwen); GGUF quant ecosystem by
  [ggml](https://github.com/ggml-org)/llama.cpp contributors
- [DFlash2](https://inco.ai/blog/dflash2/) by Inco AI (drafter checkpoint
  `incoai/Qwen3.8-27B-DFlash2`, Apache-2.0)
- Reference study material: llama.cpp sources under `ref/` (MIT)
- [FlameGraph](https://github.com/brendangregg/FlameGraph) by Brendan Gregg,
  vendored as `tools/flamegraph.pl` and `tools/stackcollapse-perf.pl` (CDDL-1.0,
  text in `tools/vendor/cddl1.txt`; pin and drift check in `tools/vendor/`)

## License

[MIT](LICENSE). Model weights and drafter checkpoints keep their own licenses.
