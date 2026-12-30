/* cwen: mmap Q4 GGUF Qwen3.8-27B, CPU decode. Zen3+ AVX2. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <assert.h>
#include <time.h>
#include <errno.h>
#ifndef CWEN_VERSION
#define CWEN_VERSION "v0.26.0"
#endif
#ifndef CWEN_DEFAULT_REPO
#define CWEN_DEFAULT_REPO "maci0/cwen"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define CWEN_HOT __attribute__((hot, section(".text.hot")))
#else
#define CWEN_HOT
#endif
#include "cwen_tune.h"
/* Bench and fuzz builds compile this whole TU but call a fraction of it;
   they carry their own -Werror, so silence unused statics there only.
   Production builds keep full unused-function discipline. */
#if defined(CWEN_BENCH_Q4_GEMV) || defined(CWEN_BENCH_SPEC) || defined(CWEN_FUZZ_LOADER)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#ifdef CWEN_FUZZ_LOADER
/* libFuzzer harness support (tools/fuzz_loader.c): the parsers reject
   malformed files via exit(); reroute those to a recoverable jump so a single
   process can keep fuzzing. Not defined for production builds. */
#include <setjmp.h>
static jmp_buf cw_fuzz_jmp;
static int cw_fuzz_armed;
static void cw_fuzz_exit(int rc){ (void)rc; if(cw_fuzz_armed) longjmp(cw_fuzz_jmp,1); abort(); }
#define exit(rc) cw_fuzz_exit(rc)
#endif
/* Idea A/B flags (tools/idea_bench.py): default 0 unless noted. */
#ifndef CWEN_IDEA_FAST_SILU
#define CWEN_IDEA_FAST_SILU 0
#endif
#ifndef CWEN_IDEA_MADVISE
#define CWEN_IDEA_MADVISE 0
#endif
#ifndef CWEN_IDEA_CCD
#define CWEN_IDEA_CCD 1 /* pin OMP first 16 cores */
#endif
#ifndef CWEN_IDEA_PF_T0
#define CWEN_IDEA_PF_T0 0
#endif
#ifndef CWEN_IDEA_NO_PF
#define CWEN_IDEA_NO_PF 0
#endif
#ifndef CWEN_IDEA_PIPE_PF
#define CWEN_IDEA_PIPE_PF 0
#endif
#ifndef CWEN_IDEA_COLLAPSE
#define CWEN_IDEA_COLLAPSE 0
#endif
#ifndef CWEN_IDEA_SERIAL_MLP
#define CWEN_IDEA_SERIAL_MLP 0
#endif
#ifndef CWEN_IDEA_GDN_OMP
#define CWEN_IDEA_GDN_OMP 1 /* parallel GDN over LVH heads (I06 keep) */
#endif
#ifndef CWEN_IDEA_PAIR_GEMV
#define CWEN_IDEA_PAIR_GEMV 1 /* one OMP team: qkv+gate_z (measured) */
#endif
#ifndef CWEN_IDEA_PF_ONE
#define CWEN_IDEA_PF_ONE 0 /* fused mlp: prefetch only gate stream */
#endif
#ifndef CWEN_IDEA_MADV_SEQ
#define CWEN_IDEA_MADV_SEQ 0 /* MADV_SEQUENTIAL on current layer mats */
#endif
#ifndef CWEN_IDEA_NO_SILU_OMP
#define CWEN_IDEA_NO_SILU_OMP 1 /* serial silu: drop GOMP fork (elementwise cheap) */
#endif
#ifndef CWEN_IDEA_CONV_OMP
#define CWEN_IDEA_CONV_OMP 0 /* parallel conv1d over channels */
#endif
/* ---- dims (Qwen3.8-27B / GGUF qwen35 hybrid; docs/DESIGN.md "Model geometry") ---- */
enum {
  H = 5120, I = 17408, V = 248320, L = 64, MAX_SEQ = 1048576,
  NH = 24, NKV = 4, HD = 256, NROT = 64,
  LKH = 16, LVH = 48, LSD = 128, CONV_K = 4, QKV_DIM = 10240,
  FULL_INT = 4, L_FULL = L / FULL_INT, L_LIN = L - L / FULL_INT,
  KV_CHUNK = 512, KV_MAX_CHUNKS = (MAX_SEQ + KV_CHUNK - 1) / KV_CHUNK
};
static inline int full_idx(int layer) { return layer / FULL_INT; }
static inline int lin_idx(int layer)  { return layer - layer / FULL_INT; }
static const float RMS_EPS = 1e-6f;
static const float ROPE_THETA = 1e7f;
static const int ROPE_SEC[3] = {11, 11, 10};

/* ---- ggml types ---- */
/* ggml type ids this build can size or compute (unknown quants: row_bytes 0,
   validators reject). F16/Q4_K never appear in the pinned model or sidecar. */
enum { T_F32=0, T_Q4_0=2, T_Q4_1=3, T_Q8_0=8, T_Q4_K=12, T_Q5_K=13, T_Q6_K=14,
       T_Q4_0R=100,   /* packed 20B {qs,d} from CWENR v2 */
       T_Q4_0RS=101,  /* split: qs[16*nb*ne1] + f16 sc[nb*ne1] (v3) */
       T_Q4_0RSI=102, /* interleaved dual: (qsA|qsB)*nb, (scA|scB)*nb per row (v4) */
       T_Q8S=103,     /* drafter split Q8: int8 stream + f16 scale channel */
       T_Q8SI=104,    /* drafter paired split Q8: rows alternate A,B */
       T_Q4_0R4=105,  /* CWENR v5: 4-row inline Q4_0 (72B: f16 d[4] + u8 qs[64]) */
       T_Q4_1R4=106,  /* CWENR v5: 4-row inline Q4_1 (80B: f16 dm[8] + u8 qs[64]) */
       T_Q6_KRS=107,  /* CWENR v5: pre-unpacked uint8 qs[256] (0..63) + 20B sc sidecar */
       T_Q4_KR2=108,  /* CWENR v5: 2-row inline Q4_K (296B, pre-unpacked 6-bit sc/mn) */
       T_Q5_KR2=109,  /* CWENR v5: 2-row inline Q5_K (360B, pre-unpacked 6-bit sc/mn) */
       T_Q8_0R4=110 };/* CWENR v5: 4-row inline Q8_0 (136B: f16 d[4] + i8 qs[128]) */
#define QK4 32
#define QK_K 256
/* CWENR directory flags (v4/v5) */
enum { CWENR_F_SOLO=0, CWENR_F_IL_A=1, CWENR_F_IL_B=2,
       CWENR_F_PACK4=3, CWENR_F_Q41_PACK4=4, CWENR_F_Q6K_SPLIT=5,
       CWENR_F_Q4K_PACK2=6, CWENR_F_Q5K_PACK2=7, CWENR_F_Q8_PACK4=8 };
/* reserved[24..31] stamp: {u32 tag "CWEN", u32 source GGUF size in 4KiB pages} */
#define CWENR_STAMP_TAG 0x4e455743u /* "CWEN" */
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
_Static_assert(sizeof(block_q8_0)==34, "q8_0 size");
typedef struct { uint16_t d[4]; int8_t qs[128]; } block_q8_0r4;
_Static_assert(sizeof(block_q8_0r4)==136, "q8_0r4 size");
typedef struct { uint16_t d; uint8_t qs[16]; } block_pq4;
_Static_assert(sizeof(block_pq4)==18, "pq4 size");
typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;
typedef struct { uint16_t d, m; uint8_t qs[16]; } block_q4_1;
typedef struct {
  uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[QK_K/2];
} block_q4_K;
_Static_assert(sizeof(block_q4_K)==144, "q4_K size");
typedef struct {
  uint16_t d[2], dmin[2];
  uint8_t sc[2][8], mn[2][8];
  uint8_t qs[2][QK_K/2];
} block_q4_kr2;
_Static_assert(sizeof(block_q4_kr2)==296, "q4_kr2 size");
typedef struct {
  uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2];
} block_q5_K;
typedef struct {
  uint16_t d[2], dmin[2];
  uint8_t sc[2][8], mn[2][8];
  uint8_t qh[2][QK_K/8];
  uint8_t qs[2][QK_K/2];
} block_q5_kr2;
_Static_assert(sizeof(block_q5_kr2)==360, "q5_kr2 size");
typedef struct {
  uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; uint16_t d;
} block_q6_K;
typedef struct {
  int8_t scales[QK_K/16]; uint16_t d; uint16_t pad;
} block_q6_krs_sc;
_Static_assert(sizeof(block_q6_krs_sc)==20, "q6_krs_sc size");
typedef struct { uint16_t d[4]; uint8_t qs[64]; } block_q4_0r4;
_Static_assert(sizeof(block_q4_0r4)==72, "q4_0r4 size");
typedef struct { uint16_t dm[8]; uint8_t qs[64]; } block_q4_1r4;
_Static_assert(sizeof(block_q4_1r4)==80, "q4_1r4 size");

/* Q4_0R dense offline (CWENR v2): 20B {qs[16], f32 d}. v2 load splits to
   T_Q4_0RS; v3 binds qs+f16 scales; v4 interleaves dual-mat pairs; v5 adds
   4-row inline Q4_0R4/Q4_1R4/Q8_0R4, 2-row inline Q4_KR2/Q5_KR2, and Q6_KRS. */
typedef struct { uint8_t qs[16]; float d; } __attribute__((packed)) block_q4_0r;
_Static_assert(sizeof(block_q4_0r)==20, "q4_0r size");
static inline size_t q4r_nb(int ne0){ return (size_t)(ne0/QK4); }
static inline size_t q4r_row_bytes(int ne0){ return q4r_nb(ne0)*sizeof(block_q4_0r); }
static inline size_t q4rs_row_qs(int ne0){ return q4r_nb(ne0)*16u; }
static inline size_t q4rsi_row_qs(int ne0){ return q4r_nb(ne0)*32u; } /* qsA|qsB */
/* GGUF blob sizes (for MADV_DONTNEED after CWENR rebind). */
static inline size_t q4_0_nbytes(int ne0, int ne1){
  return (size_t)(ne0/QK4)*sizeof(block_q4_0)*(size_t)ne1;
}
static inline size_t gguf_tensor_nbytes(int type, int ne0, int ne1){
  if(type==T_Q4_0) return q4_0_nbytes(ne0,ne1);
  if(type==T_Q4_1) return (size_t)(ne0/QK4)*sizeof(block_q4_1)*(size_t)ne1;
  if(type==T_Q8_0) return (size_t)(ne0/QK4)*sizeof(block_q8_0)*(size_t)ne1;
  if(type==T_Q4_K) return (size_t)(ne0/QK_K)*sizeof(block_q4_K)*(size_t)ne1;
  if(type==T_Q5_K) return (size_t)(ne0/QK_K)*sizeof(block_q5_K)*(size_t)ne1;
  if(type==T_Q6_K) return (size_t)(ne0/QK_K)*sizeof(block_q6_K)*(size_t)ne1;
  return 0;
}

/* ---- globals: model ---- */
static void *Gmap; static size_t Gmap_len;
static void *Rmap; static size_t Rmap_len; /* offline .cwenr mmap (Q4_0R blobs) */
static int Rfd = -1; /* kept open for CWENR v5 per-layer posix_fadvise streaming */
static size_t LayerR_lo[L], LayerR_hi[L]; /* contiguous file-offset span per layer */
static void *Q4qs_arena; static void *Q4sc_arena; /* qs uint8, scales f16 (half BW) */
static size_t Q4qs_n, Q4sc_n; /* live byte counts (fuzzer invariant checks) */
/* pair_side: 0=A/solo, 1=B (second half of interleaved block) */
typedef struct { const void *data; const void *scales; int type; int ne0, ne1; int pair_side; } Tensor;
static Tensor Tens[1024]; static char Tnames[1024][96]; static int Ntens;

typedef struct {
  Tensor attn_norm, post_norm;
  /* linear (GDN) */
  Tensor qkv, gate_z, ssm_a, ssm_dt, ssm_alpha, ssm_beta, ssm_conv, ssm_norm, ssm_out;
  /* full attn */
  Tensor wq, wk, wv, wo, q_norm, k_norm;
  /* mlp */
  Tensor ffn_gate, ffn_up, ffn_down;
  int is_linear;
} LayerW;
static LayerW W[L];
static Tensor tok_embd, output_norm, output;

/* ---- globals: state (64B-aligned for cache-line / AVX loads) ---- */
static float x[H] __attribute__((aligned(64)));
static float xb[H] __attribute__((aligned(64)));
static float hb[I] __attribute__((aligned(64)));
static float hb2[I] __attribute__((aligned(64)));
static float qkvb[QKV_DIM] __attribute__((aligned(64)));
static float zb[LVH*LSD] __attribute__((aligned(64)));
static float ab[LVH], bb[LVH];
static float qh[NH*HD] __attribute__((aligned(64)));
static float kh[NKV*HD] __attribute__((aligned(64)));
static float vh[NKV*HD] __attribute__((aligned(64)));
static float gateq[NH*HD] __attribute__((aligned(64)));
static float qfull_g[NH*HD*2] __attribute__((aligned(64)));
static float yatt_g[NH*HD] __attribute__((aligned(64)));
static float *logits; /* V floats, heap */
/* GDN state: compacted to L_LIN=48 linear layers via lin_idx(layer) */
enum { SREC_F32=0, SREC_F16=1, SREC_DAMP=2 };
#define DAMP_KHI 16
#define DAMP_KLO (LSD - DAMP_KHI)
typedef struct {
  uint8_t    hi_idx[DAMP_KHI];              /* top-16 energy key rows stored in FP16 */
  uint8_t    lo_idx[DAMP_KLO];              /* remaining 112 key rows stored in Q8_0 */
  uint8_t    inited;                        /* 0 until first step selects top-16 |k| */
  uint8_t    pad[63];                       /* 64B alignment for hi_rows */
  uint16_t   hi_rows[DAMP_KHI][LSD];        /* 16 * 128 * 2 = 4096 B */
  block_q8_0 lo_rows[DAMP_KLO][LSD / QK4];  /* 112 * 4 * 34 = 15232 B */
} DampHead; /* 19,520 B/head -> 48*48 = 2304 heads -> 42.9 MiB (-70.2% vs FP32) */
static float    *Srec;     /* L_LIN * LVH * LSD * LSD (FP32 default) */
static uint16_t *Srec16;   /* L_LIN * LVH * LSD * LSD (FP16 when CWEN_SREC_F16=1) */
static DampHead *SrecDamp; /* L_LIN * LVH (mixed FP16/Q8_0 when CWEN_SREC_DAMP=1) */
static int g_srec_mode;    /* SREC_F32 (default), SREC_F16, or SREC_DAMP */
static inline size_t srec_bytes(void) {
  if(g_srec_mode==SREC_DAMP) return (size_t)L_LIN * LVH * sizeof(DampHead);
  return (size_t)L_LIN * LVH * LSD * LSD * (g_srec_mode==SREC_F16 ? sizeof(uint16_t) : sizeof(float));
}
static inline void *srec_active_ptr(void) {
  if(g_srec_mode==SREC_DAMP) return SrecDamp;
  return (g_srec_mode==SREC_F16) ? (void*)Srec16 : (void*)Srec;
}
static float  *Cstate;       /* L_LIN * (CONV_K-1) * QKV_DIM (SoA ring buffer per layer) */
static uint8_t Cpos[L_LIN];  /* per-layer circular ring head in 0..2 (zero-shift conv1d) */
/* KV cache: compacted to L_FULL=16 full-attn layers, lazy KV_CHUNK slabs, FP16 default */
enum { KV_F16=0, KV_F32=1, KV_Q8=2, KV_PQ4=3, KV_SINK_TOKS=4 };
static void *Kchunk[L_FULL][KV_MAX_CHUNKS];
static void *Vchunk[L_FULL][KV_MAX_CHUNKS];
static uint16_t *Ksink, *Vsink; /* FP16 attention-sink slots [L_FULL][KV_SINK_TOKS][NKV*HD] when KV_Q8/KV_PQ4 */
static int g_kv_mode; /* KV_F16 (default), KV_F32 (CWEN_KV_F32=1), KV_Q8 (CWEN_KV_Q8=1), KV_PQ4 (CWEN_KV_PQ4=1) */
static int g_kv_budget; /* CWEN_KV_BUDGET=N: DeltaS GDN-drift guided KV eviction cap (0=off) */
static int kv_n;        /* active KV slots when g_kv_budget > 0 */
static float *DeltaS_score; /* per-slot accumulated ||Delta S||^2 drift score [g_kv_budget+1] */
static long long g_deltas_evictions, g_deltas_evicted_toks;
static int g_prefix_cache;  /* CWEN_PREFIX_CACHE=1: agent-loop prefix checkpoint in server_loop */
static int g_stream_mode = -1; /* -1=auto, 0=resident, 1=stream (CWEN_STREAM) */
static int g_streaming;        /* effective weight streaming flag */
#define MAX_Q8_ACT_BLK 1024
#define MAX_Q8_K_ACT_BLK (MAX_Q8_ACT_BLK / 8)
typedef struct {
  int8_t qs[32];     /* symmetric int8 activations */
  float  d;          /* block scale = amax / 127.0f */
  float  sum_y;      /* exact sum(x[0..31]) for Q4_1 min terms */
  float  dsum8;      /* -8.0f * d * sum(qs[0..31]) for Q4_0 */
} block_q8_act;
typedef struct {
  float   d;              /* superblock scale = amax / 127.0f */
  int8_t  qs[QK_K];       /* 256 symmetric int8 activations */
  int16_t bsums[QK_K/16]; /* 16 sub-block sums of 16 int8s */
} block_q8_K;
static block_q8_act Q8act[MAX_Q8_ACT_BLK] __attribute__((aligned(64)));
static uint64_t Q8act_mask[MAX_Q8_ACT_BLK / 64 + 1] __attribute__((aligned(64)));
static int Q8act_sparse; /* 1 if any 32-elem block in Q8act was masked zero */
static float g_act_sparse_thresh = 0.0f; /* CWEN_ACT_SPARSITY: skip blocks with amax <= thresh */
static block_q8_K   Q8k_act[MAX_Q8_K_ACT_BLK] __attribute__((aligned(64)));
static int g_fast_int8; /* CWEN_FAST_INT8=1: on-the-fly Q8_0/Q8_K act + int dot */
static int g_dynamic_int8; /* CWEN_DYNAMIC_INT8=1: INT8 on Q4_0/Q4_1, exact FP32 on Q5_K/Q6_K */
static int pos_n; /* current sequence length after embed */
/* Runtime context cap (CWEN_CTX). Compile-time MAX_SEQ is the hard ceiling;
   KV/drafter caches size to this, every sequence bound checks against it. */
static int g_ctx = 4096;
static int g_yarn_on;             /* CWEN_ROPE_YARN present */
static double Yarn_orig_max, Yarn_factor, Yarn_beta_fast=32.0, Yarn_beta_slow=1.0;

/* ---- block speculation (DFlash-style verify, n-gram drafter) ----
   A drafter proposes a block after the pending token; one batched forward
   scores the whole block (every weight matrix streams once, not once per
   position); a greedy walk keeps the longest verified prefix plus the
   target's own next pick (the bonus). Greedy output is bit-identical to
   serial decode. The trained DFlash2 drafter plugs in behind ngram_draft's
   contract (propose <= max_draft ids from history) without touching this
   machinery; see docs/DESIGN.md PR17. */
#define SPEC_BMAX 16
/* Q8act_blk (Q4/Q8) and Q8k_act_blk (Q4_K/Q5_K/Q6_K) have strictly disjoint lifetimes
   inside single-matrix gemvb(): aliasing them in a union saves 598 KiB of static BSS. */
static union {
  block_q8_act q8[SPEC_BMAX * MAX_Q8_ACT_BLK];
  block_q8_K   q8k[SPEC_BMAX * MAX_Q8_K_ACT_BLK];
  float        sy[SPEC_BMAX * 1024];
} Q8_blk_u __attribute__((aligned(64)));
#define Q8act_blk   (Q8_blk_u.q8)
#define Q8k_act_blk (Q8_blk_u.q8k)
#define Sy_act_blk  (Q8_blk_u.sy)
#define PF_CHUNK 8   /* prefill rows per batched pass (prefill_forward) */
static int spec_enabled;
static int Scfg_n_key = 16;     /* lookup key length (recent-match scan) */
static int Scfg_max_draft = 8;  /* block = 1 pending + up to N drafts */
static int Scfg_min_draft = 2;  /* below this a block pass is not worth it */
static int Scfg_cooldown = 8;   /* plain steps after repeated full rejects */
static int Scfg_debug;          /* per-cycle speculation trace (CWEN_SPEC_DEBUG=1) */
static float Scfg_dspark_min_surv = 0.25f; /* CWEN_DSPARK_MIN_SURV (0 disables) */
static int Scfg_spec_topv = 0; /* CWEN_SPEC_TOPV (FR-Spec draft lm_head cap; 0=full V) */
/* block scratch: per-position activations (aliased arena; Blogits when spec_enabled or g_batch>1) */
static int g_blk_bmax;
static float *B_arena;
static float *BXres, *Bxbn, *Bxb2, *Blogits;
static float *Bqkvb, *Bzb, *Bgdno, *Bhb, *Bhb2;
static float *Bqh, *Bgateq, *Bkh, *Bvh, *Byatt, *Bqfull;
static float *Sab, *Sbb;        /* per-position GDN decay/beta */
static float    *SnapS, *SnapC; /* pre-block GDN snapshots (L_LIN, lazy-allocated) */
static uint16_t *SnapS16;       /* FP16 pre-block GDN snapshot (when CWEN_SREC_F16=1) */
static DampHead *SnapSDamp;     /* DAMP pre-block GDN snapshot (when CWEN_SREC_DAMP=1) */
static uint8_t   SnapCpos[L_LIN];
static float *Rpl_qkv, *Rpl_ab, *Rpl_bb; /* saved linear inputs for zero-GEMV rollback */
static int Rpl_bmax, spec_record_gdn;
#define BATCH_MAX 8
static int g_batch = 1;         /* -b B / CWEN_BATCH=B (1..BATCH_MAX) */
typedef struct {
  float    *Srec;
  uint16_t *Srec16;
  DampHead *SrecDamp;
  float    *Cstate;
  uint8_t   Cpos[L_LIN];
  void     *Kchunk[L_FULL][KV_MAX_CHUNKS];
  void     *Vchunk[L_FULL][KV_MAX_CHUNKS];
  uint16_t *Ksink;
  uint16_t *Vsink;
  int       pos;
} BatchSeq;
static BatchSeq *Bseq;          /* NULL when g_batch==1; [g_batch] when g_batch>1 */
/* ---- n-gram counted map (llama.cpp ngram-cache style) ----
   Key of Scfg_n_key confirmed tokens -> {most recent continuation, hit
   count}. Updated from history as it grows; drafts by chained lookup (tail
   -> tok -> shifted key -> ...), falling back to the scan above when the map
   has nothing to say. A full table evicts its least-hit entry so long
   sessions keep learning. CWEN_NGRAM_CACHE=path persists entries across
   runs; the file header carries n_key+vocab so maps never merge across
   configs. */
typedef struct {
  int *keys;                  /* cap*NKEY inline keys */
  int *tok;                   /* cap */
  int *cnt;                   /* cap */
  unsigned char *used;
  size_t cap, used_n;
} NGMap;
static NGMap NGM;
#define NG_CAP ((size_t)1<<18)


/* ---- DFlash2 drafter (trained proposal model, PR17) ----
   5-layer sliding-window transformer conditioned on target hidden states.
   Weights ship in a .spec container (tools/pack_dflash.py); embeddings and
   the candidate lm_head are borrowed from the target model. Enable with
   CWEN_DFLASH=<path>; implies CWEN_SPEC=1. Reference semantics:
   github.com/z-lab/dflash dflash/model_mlx.py (GroupedDynamicCausalConv,
   CandidateSelector greedy walk, bidirectional noise window). */
enum { DL_LAYERS = 5, DL_HD = 128, DL_NH = 32, DL_NKV = 8, DL_KV = 1024,
       DL_Q = 4096, DL_I = 17408, DL_WIN = 2048, DL_RANK = 256,
       DL_TOPK = 16, DL_BLOCK = 8, DL_TAPN = 5, DL_CTXIN = 5 * H };
static const int DL_TAPS[DL_TAPN] = { 5, 19, 33, 47, 61 };
#define DL_MASKTOK 248070
#define DL_ROPE_THETA 1e7f
typedef struct {
  Tensor q, k, v, o, gate, up, down;
  Tensor gu, kv;                /* paired split-Q8: gate+up, k+v */
  Tensor ln1, ln2, qn, kn;
  Tensor ac_base, mc_base;      /* [2*2*H] f32 */
  Tensor ac_proj, mc_proj;      /* [H -> 2*k*groups] */
} DraftW;
static DraftW DW[DL_LAYERS];
static Tensor Dw_fc, Dw_hnorm, Dw_norm, Dw_pred, Dw_succ, Dw_hproj;
static int dflash_on;

/* ---- MTP nextn layer (PR18) ---- */
typedef struct {
  Tensor attn_norm, post_norm;
  Tensor wq, wk, wv, wo;
  Tensor q_norm, k_norm;
  Tensor ffn_gate, ffn_up, ffn_down;
  Tensor eh_proj;
  Tensor enorm, hnorm;
  Tensor shared_head_norm;
} NextnW;
static NextnW NW;
static int mtp_on;    /* blk.64 present and fully bound */
static int mtp_use;   /* ...and selected as this run's drafter */
static float *NKc, *NVc;   /* nextn K/V cache [g_ctx][NKV*HD] */
static float NHprev[H] __attribute__((aligned(64)));  /* target final normed hidden at mtp_hpos */
/* nextn scratch, file scope like the target path's x/xb/qh/... : every buffer
   that reaches gemv as the activation vector must be 64B aligned, because the
   AVX-512 Q4 kernels load it with _mm512_load_ps. */
static float Nemb[H]        __attribute__((aligned(64)));
static float Ncat[2*H]      __attribute__((aligned(64)));
static float Nxw[H]         __attribute__((aligned(64)));
static float Nresid[H]      __attribute__((aligned(64)));
static float Nln[H]         __attribute__((aligned(64)));
static float Nop[H]         __attribute__((aligned(64)));
static float Nqfull[NH*HD*2] __attribute__((aligned(64)));
static float Nqh[NH*HD]     __attribute__((aligned(64)));
static float Ngq[NH*HD]     __attribute__((aligned(64)));
static float Nao[NH*HD]     __attribute__((aligned(64)));
static float Nkh[NKV*HD]    __attribute__((aligned(64)));
static float Nvh[NKV*HD]    __attribute__((aligned(64)));
static float Nffg[I]        __attribute__((aligned(64)));
static float Nffu[I]        __attribute__((aligned(64)));
/* Verified-commit block rows, allocated only for MTP. Row strides 2*H, H,
   and NKV*HD are all 64-byte multiples, preserving activation alignment. */
static float *NBcat, *NBh, *NBxw, *NBln, *NBkh, *NBvh;
static int mtp_hpos=-1;
static float *DTapSer, *DTapBlk;   /* tap captures: serial / per-block-row */
static float *Dctx;                /* single committed context temp row [H] */
static uint16_t *Dkc, *Dvc;        /* drafter FP16 KV ring buffers [DL_LAYERS][DL_WIN][DL_KV] */
static float *Dhw, *Dln_t, *Din_t, *DdynA, *DdynM, *Dq_t, *Dkw_t, *Dvw_t,
             *Dao_t, *Doh_t;
static float *Dg_t, *Dpred_r, *Dsucc_rows;
static int *Dcand;
static float *DRcos, *DRsin;       /* dynamic [g_ctx * (DL_HD/2)], only when dflash_on */
static uint8_t *DRdone;            /* dynamic [g_ctx], only when dflash_on */
static float *Datt;                /* dynamic [DL_WIN + DL_BLOCK], only when dflash_on */

/* ---- f16 ---- */
static inline float f16_to_f32(uint16_t h) {
  uint32_t s = (h>>15)&1, e = (h>>10)&0x1f, f = h&0x3ff, u;
  if (e==0) { if (!f) return s ? -0.f : 0.f; /* denorm */ float x=ldexpf((float)f, -24); return s?-x:x; }
  if (e==31) return f ? NAN : (s ? -INFINITY : INFINITY);
  u = (s<<31) | ((e-15+127)<<23) | (f<<13);
  float r; memcpy(&r,&u,4); return r;
}

/* ---- math helpers ---- */
#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
  __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
  lo=_mm_add_ps(lo,hi); lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
  __m128 sh=_mm_movehdup_ps(lo); return _mm_cvtss_f32(_mm_add_ss(lo,sh));
}
static inline double hsum256d(__m256d v) {
  __m128d lo=_mm256_castpd256_pd128(v), hi=_mm256_extractf128_pd(v,1);
  lo=_mm_add_pd(lo,hi);
  return _mm_cvtsd_f64(_mm_add_sd(lo,_mm_unpackhi_pd(lo,lo)));
}
/* Cephes-style exp with Estrin polynomial; safe lower clamp + underflow mask so x < -87.336544f -> 0.0f. */
static inline __m256 exp256(__m256 x) {
  __m256 hi=_mm256_set1_ps(88.3762626647949f);
  __m256 lo=_mm256_set1_ps(-87.336544f);
  __m256 under=_mm256_cmp_ps(x,lo,_CMP_LT_OQ);
  x=_mm256_min_ps(x,hi);
  x=_mm256_max_ps(x,lo);
  __m256 n=_mm256_round_ps(_mm256_mul_ps(x,_mm256_set1_ps(1.4426950408889634f)),
                           _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
  __m256 r=_mm256_fnmadd_ps(n,_mm256_set1_ps(0.693359375f),x);
  r=_mm256_fnmadd_ps(n,_mm256_set1_ps(-2.12194440e-4f),r);
  __m256 r2=_mm256_mul_ps(r,r);
  __m256 r4=_mm256_mul_ps(r2,r2);
  __m256 p01=_mm256_fmadd_ps(r,_mm256_set1_ps(1.6666665459e-1f),_mm256_set1_ps(5.0000001201e-1f));
  __m256 p23=_mm256_fmadd_ps(r,_mm256_set1_ps(8.3334519073e-3f),_mm256_set1_ps(4.1665795894e-2f));
  __m256 p45=_mm256_fmadd_ps(r,_mm256_set1_ps(1.9875691500e-4f),_mm256_set1_ps(1.3981999507e-3f));
  __m256 y=_mm256_fmadd_ps(r2,p23,p01);
  y=_mm256_fmadd_ps(r4,p45,y);
  y=_mm256_fmadd_ps(y,r2,_mm256_add_ps(r,_mm256_set1_ps(1.f)));
  __m256i two=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n),_mm256_set1_epi32(127)),23);
  y=_mm256_mul_ps(y,_mm256_castsi256_ps(two));
  return _mm256_andnot_ps(under,y);
}
static inline __m256 sigmoid256(__m256 x) {
  __m256 one=_mm256_set1_ps(1.f);
  __m256 nx=_mm256_xor_ps(x,_mm256_set1_ps(-0.0f));
  return _mm256_div_ps(one,_mm256_add_ps(one,exp256(nx)));
}
static inline __m256 silu256(__m256 x) {
  __m256 one=_mm256_set1_ps(1.f);
  __m256 nx=_mm256_xor_ps(x,_mm256_set1_ps(-0.0f));
  return _mm256_div_ps(x,_mm256_add_ps(one,exp256(nx)));
}
#endif
#if defined(CWEN_AVX512)
/* Cephes-style exp; scalef_ps handles full exponent range without -Inf underflow. */
static inline __m512 exp512(__m512 x) {
  x=_mm512_min_ps(x,_mm512_set1_ps(88.3762626647949f));
  x=_mm512_max_ps(x,_mm512_set1_ps(-103.972077f));
  __m512 n=_mm512_roundscale_ps(_mm512_mul_ps(x,_mm512_set1_ps(1.4426950408889634f)),
                               _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
  __m512 r=_mm512_fnmadd_ps(n,_mm512_set1_ps(0.693359375f),x);
  r=_mm512_fnmadd_ps(n,_mm512_set1_ps(-2.12194440e-4f),r);
  __m512 y=_mm512_set1_ps(1.9875691500e-4f);
  y=_mm512_fmadd_ps(y,r,_mm512_set1_ps(1.3981999507e-3f));
  y=_mm512_fmadd_ps(y,r,_mm512_set1_ps(8.3334519073e-3f));
  y=_mm512_fmadd_ps(y,r,_mm512_set1_ps(4.1665795894e-2f));
  y=_mm512_fmadd_ps(y,r,_mm512_set1_ps(1.6666665459e-1f));
  y=_mm512_fmadd_ps(y,r,_mm512_set1_ps(5.0000001201e-1f));
  y=_mm512_fmadd_ps(y,_mm512_mul_ps(r,r),r);
  y=_mm512_add_ps(y,_mm512_set1_ps(1.f));
  return _mm512_scalef_ps(y,n);
}
static inline __m512 rcp512_nr(__m512 d) {
  __m512 r = _mm512_rcp14_ps(d);
  return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.f)));
}
static inline __m512 sigmoid512(__m512 x) {
  __m512 one=_mm512_set1_ps(1.f);
  return rcp512_nr(_mm512_add_ps(one,exp512(_mm512_sub_ps(_mm512_setzero_ps(),x))));
}
static inline __m512 silu512(__m512 x) {
  return _mm512_mul_ps(x,sigmoid512(x));
}
/* Zero-pad last SIMD lane for linear reduce; mask-store so extra lanes never commit. */
static inline __m512 load_pad16(const float *p, int n, int i) {
  if(i+16<=n) return _mm512_loadu_ps(p+i);
  __mmask16 m=(__mmask16)((1u<<(n-i))-1u);
  return _mm512_maskz_loadu_ps(m, p+i);
}
static inline void store_pad16(float *p, int n, int i, __m512 v) {
  if(i+16<=n){ _mm512_storeu_ps(p+i,v); return; }
  __mmask16 m=(__mmask16)((1u<<(n-i))-1u);
  _mm512_mask_storeu_ps(p+i,m,v);
}
#endif
static void rmsnorm(float *o, const float *x, const float *w, int n) {
  double ss=0.0;
#if defined(CWEN_AVX512)
  __m512d vss0=_mm512_setzero_pd(), vss1=_mm512_setzero_pd();
  __m512d vss2=_mm512_setzero_pd(), vss3=_mm512_setzero_pd();
  int i=0;
  for(;i+32<=n;i+=32){
    __m512 v0=_mm512_loadu_ps(x+i), v1=_mm512_loadu_ps(x+i+16);
    __m512d d0=_mm512_cvtps_pd(_mm512_castps512_ps256(v0));
    __m512d d1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v0,1));
    __m512d d2=_mm512_cvtps_pd(_mm512_castps512_ps256(v1));
    __m512d d3=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v1,1));
    vss0=_mm512_fmadd_pd(d0,d0,vss0);
    vss1=_mm512_fmadd_pd(d1,d1,vss1);
    vss2=_mm512_fmadd_pd(d2,d2,vss2);
    vss3=_mm512_fmadd_pd(d3,d3,vss3);
  }
  for(;i<n;i+=16){
    __m512 v=load_pad16(x,n,i);
    __m512d d0=_mm512_cvtps_pd(_mm512_castps512_ps256(v));
    __m512d d1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v,1));
    vss0=_mm512_fmadd_pd(d0,d0,vss0);
    vss1=_mm512_fmadd_pd(d1,d1,vss1);
  }
  ss=_mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(vss0,vss1),_mm512_add_pd(vss2,vss3)));
  float s=(float)(1.0/sqrt(ss/(double)n+(double)RMS_EPS)); __m512 vs=_mm512_set1_ps(s);
  for(i=0;i+32<=n;i+=32){
    _mm512_storeu_ps(o+i,   _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(w+i),   _mm512_loadu_ps(x+i)),   vs));
    _mm512_storeu_ps(o+i+16,_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(w+i+16),_mm512_loadu_ps(x+i+16)),vs));
  }
  for(;i<n;i+=16)
    store_pad16(o,n,i,_mm512_mul_ps(_mm512_mul_ps(load_pad16(w,n,i),load_pad16(x,n,i)),vs));
#elif defined(__AVX2__)
  __m256d vss0=_mm256_setzero_pd(), vss1=_mm256_setzero_pd();
  __m256d vss2=_mm256_setzero_pd(), vss3=_mm256_setzero_pd();
  int i=0;
  for(;i+16<=n;i+=16){
    __m256d d0=_mm256_cvtps_pd(_mm_loadu_ps(x+i));
    __m256d d1=_mm256_cvtps_pd(_mm_loadu_ps(x+i+4));
    __m256d d2=_mm256_cvtps_pd(_mm_loadu_ps(x+i+8));
    __m256d d3=_mm256_cvtps_pd(_mm_loadu_ps(x+i+12));
    vss0=_mm256_fmadd_pd(d0,d0,vss0);
    vss1=_mm256_fmadd_pd(d1,d1,vss1);
    vss2=_mm256_fmadd_pd(d2,d2,vss2);
    vss3=_mm256_fmadd_pd(d3,d3,vss3);
  }
  for(;i+8<=n;i+=8){
    __m256d d0=_mm256_cvtps_pd(_mm_loadu_ps(x+i));
    __m256d d1=_mm256_cvtps_pd(_mm_loadu_ps(x+i+4));
    vss0=_mm256_fmadd_pd(d0,d0,vss0);
    vss1=_mm256_fmadd_pd(d1,d1,vss1);
  }
  ss=hsum256d(_mm256_add_pd(_mm256_add_pd(vss0,vss1),_mm256_add_pd(vss2,vss3)));
  for(;i<n;i++) ss+=(double)x[i]*(double)x[i];
  float s=(float)(1.0/sqrt(ss/(double)n+(double)RMS_EPS)); __m256 vs=_mm256_set1_ps(s);
  for(i=0;i+16<=n;i+=16){
    _mm256_storeu_ps(o+i,  _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(w+i),  _mm256_loadu_ps(x+i)),  vs));
    _mm256_storeu_ps(o+i+8,_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(w+i+8),_mm256_loadu_ps(x+i+8)),vs));
  }
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(o+i,_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(w+i),_mm256_loadu_ps(x+i)),vs));
  for(;i<n;i++) o[i]=w[i]*x[i]*s;
#else
  for(int i=0;i<n;i++) ss+=(double)x[i]*(double)x[i];
  float s=(float)(1.0/sqrt(ss/(double)n+(double)RMS_EPS));
  for(int i=0;i<n;i++) o[i]=w[i]*x[i]*s;
#endif
}
/* Fast sigmoid: clipped rational approx (idea FAST_SILU). Quality-rejected
   (broke the argmax chain); reachable only via the flag. */
static inline float sigmoid_fast(float x) {
  if(x>12.f) return 1.f;
  if(x<-12.f) return 0.f;
  /* 0.5 + 0.5*x*(1 - |x|/6 + x^2/24) clipped rational-ish */
  float a=fabsf(x), y=0.5f*x/(1.f+0.25f*a+0.0625f*a*a)+0.5f;
  return y<0.f?0.f:(y>1.f?1.f:y);
}
static inline float silu_one(float x) {
#if CWEN_IDEA_FAST_SILU
  return x*sigmoid_fast(x);
#else
  return x*(1.f/(1.f+expf(-x)));
#endif
}
static inline void silu_vec(float *restrict x, int n) {
#if defined(CWEN_AVX512)
  int i=0;
  for(;i<n;i+=16) store_pad16(x,n,i,silu512(load_pad16(x,n,i)));
#elif defined(__AVX2__)
  int i=0;
  for(;i+16<=n;i+=16){
    __m256 v0=_mm256_loadu_ps(x+i), v1=_mm256_loadu_ps(x+i+8);
    _mm256_storeu_ps(x+i,silu256(v0));
    _mm256_storeu_ps(x+i+8,silu256(v1));
  }
  for(;i+8<=n;i+=8) _mm256_storeu_ps(x+i,silu256(_mm256_loadu_ps(x+i)));
  for(;i<n;i++) x[i]=silu_one(x[i]);
#else
  for(int i=0;i<n;i++) x[i]=silu_one(x[i]);
#endif
}
static float softplus(float x) { return x>20.f ? x : log1pf(expf(x)); }
static float sigmoid(float x) {
#if CWEN_IDEA_FAST_SILU
  return sigmoid_fast(x);
#else
  return 1.f/(1.f+expf(-x));
#endif
}
static void l2norm_rows(float *restrict x, int rows, int dim) {
  for(int r=0;r<rows;r++) {
    float *p=x+r*dim; double ss=0.0;
#if defined(CWEN_AVX512)
    __m512d vss0=_mm512_setzero_pd(), vss1=_mm512_setzero_pd();
    __m512d vss2=_mm512_setzero_pd(), vss3=_mm512_setzero_pd();
    int i=0;
    for(;i+32<=dim;i+=32){
      __m512 v0=_mm512_loadu_ps(p+i), v1=_mm512_loadu_ps(p+i+16);
      __m512d d0=_mm512_cvtps_pd(_mm512_castps512_ps256(v0));
      __m512d d1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v0,1));
      __m512d d2=_mm512_cvtps_pd(_mm512_castps512_ps256(v1));
      __m512d d3=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v1,1));
      vss0=_mm512_fmadd_pd(d0,d0,vss0);
      vss1=_mm512_fmadd_pd(d1,d1,vss1);
      vss2=_mm512_fmadd_pd(d2,d2,vss2);
      vss3=_mm512_fmadd_pd(d3,d3,vss3);
    }
    for(;i<dim;i+=16){
      __m512 v=load_pad16(p,dim,i);
      __m512d d0=_mm512_cvtps_pd(_mm512_castps512_ps256(v));
      __m512d d1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v,1));
      vss0=_mm512_fmadd_pd(d0,d0,vss0);
      vss1=_mm512_fmadd_pd(d1,d1,vss1);
    }
    ss=_mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(vss0,vss1),_mm512_add_pd(vss2,vss3)));
    float s=(float)(1.0/sqrt(ss+(double)RMS_EPS)); __m512 vs=_mm512_set1_ps(s);
    for(i=0;i+32<=dim;i+=32){
      _mm512_storeu_ps(p+i,   _mm512_mul_ps(_mm512_loadu_ps(p+i),   vs));
      _mm512_storeu_ps(p+i+16,_mm512_mul_ps(_mm512_loadu_ps(p+i+16),vs));
    }
    for(;i<dim;i+=16) store_pad16(p,dim,i,_mm512_mul_ps(load_pad16(p,dim,i),vs));
#elif defined(__AVX2__)
    __m256d vss0=_mm256_setzero_pd(), vss1=_mm256_setzero_pd();
    __m256d vss2=_mm256_setzero_pd(), vss3=_mm256_setzero_pd();
    int i=0;
    for(;i+16<=dim;i+=16){
      __m256d d0=_mm256_cvtps_pd(_mm_loadu_ps(p+i));
      __m256d d1=_mm256_cvtps_pd(_mm_loadu_ps(p+i+4));
      __m256d d2=_mm256_cvtps_pd(_mm_loadu_ps(p+i+8));
      __m256d d3=_mm256_cvtps_pd(_mm_loadu_ps(p+i+12));
      vss0=_mm256_fmadd_pd(d0,d0,vss0);
      vss1=_mm256_fmadd_pd(d1,d1,vss1);
      vss2=_mm256_fmadd_pd(d2,d2,vss2);
      vss3=_mm256_fmadd_pd(d3,d3,vss3);
    }
    for(;i+8<=dim;i+=8){
      __m256d d0=_mm256_cvtps_pd(_mm_loadu_ps(p+i));
      __m256d d1=_mm256_cvtps_pd(_mm_loadu_ps(p+i+4));
      vss0=_mm256_fmadd_pd(d0,d0,vss0);
      vss1=_mm256_fmadd_pd(d1,d1,vss1);
    }
    ss=hsum256d(_mm256_add_pd(_mm256_add_pd(vss0,vss1),_mm256_add_pd(vss2,vss3)));
    for(;i<dim;i++) ss+=(double)p[i]*(double)p[i];
    float s=(float)(1.0/sqrt(ss+(double)RMS_EPS)); __m256 vs=_mm256_set1_ps(s);
    for(i=0;i+16<=dim;i+=16){
      _mm256_storeu_ps(p+i,  _mm256_mul_ps(_mm256_loadu_ps(p+i),  vs));
      _mm256_storeu_ps(p+i+8,_mm256_mul_ps(_mm256_loadu_ps(p+i+8),vs));
    }
    for(;i+8<=dim;i+=8) _mm256_storeu_ps(p+i,_mm256_mul_ps(_mm256_loadu_ps(p+i),vs));
    for(;i<dim;i++) p[i]*=s;
#else
    for(int i=0;i<dim;i++) ss+=(double)p[i]*(double)p[i];
    float s=(float)(1.0/sqrt(ss+(double)RMS_EPS));
    for(int i=0;i<dim;i++) p[i]*=s;
#endif
  }
}

/* ---- quant dequant one row -> f32, then dot ---- */
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
  if (j < 4) { *d = q[j]&63; *m = q[j+4]&63; }
  else { *d = (q[j+4]&0xF)|((q[j-4]>>6)<<4); *m = (q[j+4]>>4)|((q[j-0]>>6)<<4); }
}
/* Scalar fallback shared by every Q4_0-family kernel's non-SIMD path:
   one 16-byte block, low nibble -> yy[j], high nibble -> yy[j+16], both -8. */
static inline float dot_nib16(const uint8_t *restrict q, float d, const float *restrict yy) {
  float s=0;
  for(int j=0;j<16;j++)
    s+=((int)(q[j]&0xF)-8)*d*yy[j]+((int)(q[j]>>4)-8)*d*yy[j+16];
  return s;
}

#if defined(__F16C__)
static inline float f16_fast(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
static inline uint16_t f32_to_f16(float x) {
  return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT));
}
#else
static inline float f16_fast(uint16_t h) { return f16_to_f32(h); }
static inline uint16_t f32_to_f16(float x) {
  /* Software round-to-nearest-even, bit-matching _mm_cvtps_ph: a plain
     exponent-field shift wraps small exponents through unsigned arithmetic
     (1e-8f decoded as a ~65504-scale value) and maps Inf onto a finite
     number, silently corrupting CWENR v2 split scales on non-F16C builds. */
  union { float f; uint32_t u; } v; v.f=x;
  uint32_t sign=(v.u>>16)&0x8000u, rest=v.u&0x7fffffffu;
  if(rest>=0x7f800000u) /* Inf; NaN -> canonical quiet NaN */
    return (uint16_t)(sign|0x7c00u|(rest>0x7f800000u?0x0200u:0));
  if(rest<0x33000000u) /* |x| < 2^-25: rounds to zero, keeps signed zero */
    return (uint16_t)sign;
  uint32_t e=rest>>23, m=rest&0x7fffffu;
  if(e<113){ /* half denormal range: quantize to 2^-24 units, RNE */
    uint32_t t=0x800000u|m, sh=126u-e, half=1u<<(sh-1);
    uint32_t r=t>>sh, rem=t&((half<<1)-1u);
    if(rem>half||(rem==half&&(r&1u))) r++;
    return (uint16_t)(sign+r);
  }
  uint32_t he=e-112u, r=m>>13u, rem=m&0x1fffu;
  if(rem>0x1000u||(rem==0x1000u&&(r&1u))){ if(++r==0x400u){ r=0; he++; } }
  if(he>=31u) return (uint16_t)(sign|0x7c00u);
  return (uint16_t)(sign|(he<<10)|r);
}
#endif

static inline void f32_to_f16_vec(uint16_t *restrict dst, const float *restrict src, int n) {
  int i=0;
#if defined(CWEN_AVX512)
  for(;i+16<=n;i+=16)
    _mm256_storeu_si256((__m256i*)(dst+i),
      _mm512_cvtps_ph(_mm512_loadu_ps(src+i), _MM_FROUND_TO_NEAREST_INT));
#elif defined(__F16C__) && defined(__AVX2__)
  for(;i+8<=n;i+=8)
    _mm_storeu_si128((__m128i*)(dst+i),
      _mm256_cvtps_ph(_mm256_loadu_ps(src+i), _MM_FROUND_TO_NEAREST_INT));
#endif
  for(;i<n;i++) dst[i]=f32_to_f16(src[i]);
}

static inline void f16_to_f32_vec(float *restrict dst, const uint16_t *restrict src, int n) {
  int i=0;
#if defined(CWEN_AVX512)
  for(;i+16<=n;i+=16)
    _mm512_storeu_ps(dst+i, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(src+i))));
#elif defined(__F16C__) && defined(__AVX2__)
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(dst+i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src+i))));
#endif
  for(;i<n;i++) dst[i]=f16_fast(src[i]);
}

static inline void f32_to_q8_vec(block_q8_0 *restrict dst, const float *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    __m512 v0=_mm512_loadu_ps(xx+0), v1=_mm512_loadu_ps(xx+16);
    float amax=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0),_mm512_abs_ps(v1)));
    float d=amax*(1.0f/127.0f);
    float id=(amax>0.0f)?(127.0f/amax):0.0f;
    __m512 vid=_mm512_set1_ps(id);
    __m512i i0=_mm512_cvtps_epi32(_mm512_mul_ps(v0,vid));
    __m512i i1=_mm512_cvtps_epi32(_mm512_mul_ps(v1,vid));
    dst[b].d=f32_to_f16(d);
    _mm_storeu_si128((__m128i*)(dst[b].qs+0),_mm512_cvtsepi32_epi8(i0));
    _mm_storeu_si128((__m128i*)(dst[b].qs+16),_mm512_cvtsepi32_epi8(i1));
  }
#elif defined(__AVX2__)
  const __m256 sign=_mm256_set1_ps(-0.0f);
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    __m256 v0=_mm256_loadu_ps(xx+0),  v1=_mm256_loadu_ps(xx+8);
    __m256 v2=_mm256_loadu_ps(xx+16), v3=_mm256_loadu_ps(xx+24);
    __m256 a0=_mm256_max_ps(_mm256_andnot_ps(sign,v0),_mm256_andnot_ps(sign,v1));
    __m256 a1=_mm256_max_ps(_mm256_andnot_ps(sign,v2),_mm256_andnot_ps(sign,v3));
    __m256 am=_mm256_max_ps(a0,a1);
    __m128 m4=_mm_max_ps(_mm256_castps256_ps128(am),_mm256_extractf128_ps(am,1));
    m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4));
    m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
    float amax=_mm_cvtss_f32(m4);
    float d=amax*(1.0f/127.0f);
    float id=(amax>0.0f)?(127.0f/amax):0.0f;
    __m256 vid=_mm256_set1_ps(id);
    __m256i i0=_mm256_cvtps_epi32(_mm256_mul_ps(v0,vid));
    __m256i i1=_mm256_cvtps_epi32(_mm256_mul_ps(v1,vid));
    __m256i i2=_mm256_cvtps_epi32(_mm256_mul_ps(v2,vid));
    __m256i i3=_mm256_cvtps_epi32(_mm256_mul_ps(v3,vid));
    __m256i p0=_mm256_permute4x64_epi64(_mm256_packs_epi32(i0,i1),0xD8);
    __m256i p1=_mm256_permute4x64_epi64(_mm256_packs_epi32(i2,i3),0xD8);
    __m256i b32=_mm256_permute4x64_epi64(_mm256_packs_epi16(p0,p1),0xD8);
    dst[b].d=f32_to_f16(d);
    _mm256_storeu_si256((__m256i*)dst[b].qs,b32);
  }
#else
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    float amax=0.0f;
    for(int j=0;j<QK4;j++){ float a=fabsf(xx[j]); if(a>amax) amax=a; }
    float d=amax*(1.0f/127.0f);
    float id=(amax>0.0f)?(127.0f/amax):0.0f;
    dst[b].d=f32_to_f16(d);
    for(int j=0;j<QK4;j++){
      int32_t q=(int32_t)lrintf(xx[j]*id);
      if(q>127) q=127; else if(q<-127) q=-127;
      dst[b].qs[j]=(int8_t)q;
    }
  }
#endif
}

static inline void q8_to_f32_vec(float *restrict dst, const block_q8_0 *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  for(int b=0;b<nb;b++){
    float *out=dst+(size_t)b*QK4;
    __m512 vd=_mm512_set1_ps(f16_fast(src[b].d));
    __m256i q=_mm256_loadu_si256((const __m256i*)src[b].qs);
    _mm512_storeu_ps(out+0,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))),vd));
    _mm512_storeu_ps(out+16,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q,1))),vd));
  }
#elif defined(__AVX2__)
  for(int b=0;b<nb;b++){
    float *out=dst+(size_t)b*QK4;
    __m256 vd=_mm256_set1_ps(f16_fast(src[b].d));
    __m128i ql=_mm_loadu_si128((const __m128i*)src[b].qs);
    __m128i qh=_mm_loadu_si128((const __m128i*)(src[b].qs+16));
    _mm256_storeu_ps(out+0,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql)),vd));
    _mm256_storeu_ps(out+8,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql,8))),vd));
    _mm256_storeu_ps(out+16,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh)),vd));
    _mm256_storeu_ps(out+24,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh,8))),vd));
  }
#else
  for(int b=0;b<nb;b++){
    float *out=dst+(size_t)b*QK4;
    float d=f16_fast(src[b].d);
    for(int j=0;j<QK4;j++) out[j]=(float)src[b].qs[j]*d;
  }
#endif
}

/* PlanarQuant 4-bit (PQ4): 16 fixed 2D Givens rotations per 32-elem block +
   RMS normalization + 16-centroid N(0,1) Lloyd-Max codebook (18 bytes / 32 elems = 4.5 bpe). */
static const float PQ4_CB[16] = {
  -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
   0.1284f,  0.3881f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
static const float PQ4_MID[15] = {
  -2.40080f, -1.84350f, -1.43710f, -1.09925f, -0.79955f, -0.52245f, -0.25825f, 0.00000f,
   0.25825f,  0.52245f,  0.79955f,  1.09925f,  1.43710f,  1.84350f,  2.40080f
};
static const float PQ4_C32[32] __attribute__((aligned(64))) = {
  0.9987955f, 0.9987955f, 0.9891765f, 0.9891765f, 0.9700313f, 0.9700313f, 0.9415441f, 0.9415441f,
  0.9039893f, 0.9039893f, 0.8577286f, 0.8577286f, 0.8032075f, 0.8032075f, 0.7409511f, 0.7409511f,
  0.6715590f, 0.6715590f, 0.5956993f, 0.5956993f, 0.5141027f, 0.5141027f, 0.4275551f, 0.4275551f,
  0.3368899f, 0.3368899f, 0.2429802f, 0.2429802f, 0.1467305f, 0.1467305f, 0.0490677f, 0.0490677f
};
static const float PQ4_S32[32] __attribute__((aligned(64))) = {
  0.0490677f, 0.0490677f, 0.1467305f, 0.1467305f, 0.2429802f, 0.2429802f, 0.3368899f, 0.3368899f,
  0.4275551f, 0.4275551f, 0.5141027f, 0.5141027f, 0.5956993f, 0.5956993f, 0.6715590f, 0.6715590f,
  0.7409511f, 0.7409511f, 0.8032075f, 0.8032075f, 0.8577286f, 0.8577286f, 0.9039893f, 0.9039893f,
  0.9415441f, 0.9415441f, 0.9700313f, 0.9700313f, 0.9891765f, 0.9891765f, 0.9987955f, 0.9987955f
};
static inline uint8_t pq4_nearest(float v) {
  int idx = (v >= PQ4_MID[7]) ? 8 : 0;
  idx += (v >= PQ4_MID[idx + 3]) ? 4 : 0;
  idx += (v >= PQ4_MID[idx + 1]) ? 2 : 0;
  idx += (v >= PQ4_MID[idx])     ? 1 : 0;
  return (uint8_t)idx;
}
static inline void f32_to_pq4_vec(block_pq4 *restrict dst, const float *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float rot[QK4] __attribute__((aligned(64)));
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    float ss=0.0f;
#if defined(CWEN_AVX512)
    __m512 vss=_mm512_setzero_ps();
    for(int j=0;j<QK4;j+=16){
      __m512 xv=_mm512_loadu_ps(xx+j);
      vss=_mm512_fmadd_ps(xv,xv,vss);
      __m512 xw=_mm512_permute_ps(xv,0xB1);
      __m512 rv=_mm512_fmaddsub_ps(xv,_mm512_load_ps(PQ4_C32+j),
                                   _mm512_mul_ps(xw,_mm512_load_ps(PQ4_S32+j)));
      _mm512_store_ps(rot+j,rv);
    }
    ss=_mm512_reduce_add_ps(vss);
#elif defined(__AVX2__)
    __m256 vss0=_mm256_setzero_ps(), vss1=_mm256_setzero_ps();
    for(int j=0;j<QK4;j+=16){
      __m256 x0=_mm256_loadu_ps(xx+j),   x1=_mm256_loadu_ps(xx+j+8);
      vss0=_mm256_fmadd_ps(x0,x0,vss0);
      vss1=_mm256_fmadd_ps(x1,x1,vss1);
      __m256 r0=_mm256_fmaddsub_ps(x0,_mm256_load_ps(PQ4_C32+j),
                                   _mm256_mul_ps(_mm256_permute_ps(x0,0xB1),_mm256_load_ps(PQ4_S32+j)));
      __m256 r1=_mm256_fmaddsub_ps(x1,_mm256_load_ps(PQ4_C32+j+8),
                                   _mm256_mul_ps(_mm256_permute_ps(x1,0xB1),_mm256_load_ps(PQ4_S32+j+8)));
      _mm256_store_ps(rot+j,r0);
      _mm256_store_ps(rot+j+8,r1);
    }
    ss=hsum256(_mm256_add_ps(vss0,vss1));
#else
    for(int j=0;j<QK4;j+=2){
      float a=xx[j], bv=xx[j+1], c=PQ4_C32[j], s=PQ4_S32[j];
      ss+=a*a+bv*bv;
      rot[j]=a*c-bv*s;
      rot[j+1]=bv*c+a*s;
    }
#endif
    float rms=sqrtf(ss*(1.0f/(float)QK4));
    if(!(rms>1e-7f)){
      dst[b].d=0;
      memset(dst[b].qs,0,16);
      continue;
    }
    uint16_t d16=f32_to_f16(rms);
    float d_eff=f16_fast(d16);
    float inv=(d_eff>0.0f)?(1.0f/d_eff):0.0f;
    dst[b].d=d16;
    for(int j=0;j<16;j++){
      uint8_t lo=pq4_nearest(rot[2*j]*inv);
      uint8_t hi=pq4_nearest(rot[2*j+1]*inv);
      dst[b].qs[j]=(uint8_t)(lo|(hi<<4));
    }
  }
}
static inline void pq4_to_f32_vec(float *restrict dst, const block_pq4 *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float tmp[QK4] __attribute__((aligned(64)));
  for(int b=0;b<nb;b++){
    float *out=dst+(size_t)b*QK4;
    float d=f16_fast(src[b].d);
    if(d==0.0f){ memset(out,0,QK4*sizeof(float)); continue; }
    const uint8_t *qs=src[b].qs;
    for(int j=0;j<16;j++){
      uint8_t byte=qs[j];
      tmp[2*j]  =PQ4_CB[byte&0xFu];
      tmp[2*j+1]=PQ4_CB[byte>>4];
    }
#if defined(CWEN_AVX512)
    __m512 vd=_mm512_set1_ps(d);
    for(int j=0;j<QK4;j+=16){
      __m512 y=_mm512_mul_ps(_mm512_load_ps(tmp+j),vd);
      __m512 yw=_mm512_permute_ps(y,0xB1);
      _mm512_storeu_ps(out+j,_mm512_fmsubadd_ps(y,_mm512_load_ps(PQ4_C32+j),
                                                _mm512_mul_ps(yw,_mm512_load_ps(PQ4_S32+j))));
    }
#elif defined(__AVX2__)
    __m256 vd=_mm256_set1_ps(d);
    for(int j=0;j<QK4;j+=8){
      __m256 y=_mm256_mul_ps(_mm256_load_ps(tmp+j),vd);
      __m256 yw=_mm256_permute_ps(y,0xB1);
      _mm256_storeu_ps(out+j,_mm256_fmsubadd_ps(y,_mm256_load_ps(PQ4_C32+j),
                                                _mm256_mul_ps(yw,_mm256_load_ps(PQ4_S32+j))));
    }
#else
    for(int j=0;j<QK4;j+=2){
      float a=tmp[j]*d, bv=tmp[j+1]*d, c=PQ4_C32[j], s=PQ4_S32[j];
      out[j]=a*c+bv*s;
      out[j+1]=bv*c-a*s;
    }
#endif
  }
}

static inline float dot_f32_f16(const float *restrict a, const uint16_t *restrict b, int n) {
#if defined(CWEN_AVX512)
  __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps();
  int i=0;
  for(;i+32<=n;i+=32){
    s0=_mm512_fmadd_ps(_mm512_loadu_ps(a+i),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b+i))), s0);
    s1=_mm512_fmadd_ps(_mm512_loadu_ps(a+i+16),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b+i+16))), s1);
  }
  for(;i+16<=n;i+=16)
    s0=_mm512_fmadd_ps(_mm512_loadu_ps(a+i),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b+i))), s0);
  float s=_mm512_reduce_add_ps(_mm512_add_ps(s0,s1));
  for(;i<n;i++) s+=a[i]*f16_fast(b[i]);
  return s;
#elif defined(__F16C__) && defined(__AVX2__)
  __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
  int i=0;
  for(;i+16<=n;i+=16){
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),
                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i))), s0);
    s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),
                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i+8))), s1);
  }
  for(;i+8<=n;i+=8)
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),
                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i))), s0);
  float s=hsum256(_mm256_add_ps(s0,s1));
  for(;i<n;i++) s+=a[i]*f16_fast(b[i]);
  return s;
#else
  float s=0.f;
  for(int i=0;i<n;i++) s+=a[i]*f16_fast(b[i]);
  return s;
#endif
}

#if defined(__AVX2__)
static inline void i8x16_to_f32x16(__m128i a, __m256 *o0, __m256 *o1) {
  *o0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
  *o1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a,8)));
}
/* Scale-factored Q4_0 block dot against preloaded 32 floats (y0..y3):
   returns unscaled sum of 32 products packed in 8 lanes (6 FP ops vs 8). */
static inline __m256 q4_nib_dot_y4_avx2(__m128i q, __m128i m4, __m128i m8,
                                        __m256 y0, __m256 y1, __m256 y2, __m256 y3) {
  __m128i lo=_mm_sub_epi8(_mm_and_si128(q,m4),m8);
  __m128i hi=_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,4),m4),m8);
  __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),y2,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),y0));
  __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),y3,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),y1));
  return _mm256_add_ps(t0,t1);
}
/* Scale-factored Q4_0 block FMA into dual accumulators (6 FP ops vs 8). */
static inline void q4_nib_fma_avx2(__m128i q, __m128i m4, __m128i m8,
                                   __m256 vd, const float *restrict yy,
                                   __m256 *acc0, __m256 *acc1) {
  __m128i lo=_mm_sub_epi8(_mm_and_si128(q,m4),m8);
  __m128i hi=_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,4),m4),m8);
  __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),_mm256_loadu_ps(yy+16),
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),_mm256_loadu_ps(yy+0)));
  __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),_mm256_loadu_ps(yy+24),
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),_mm256_loadu_ps(yy+8)));
  *acc0=_mm256_fmadd_ps(t0,vd,*acc0);
  *acc1=_mm256_fmadd_ps(t1,vd,*acc1);
}
/* Scale-factored unsigned Q4_1 nibble dot against preloaded y0..y3. */
static inline __m256 q4_1_nib_dot_y4_avx2(__m128i q, __m128i m4,
                                          __m256 y0, __m256 y1, __m256 y2, __m256 y3) {
  __m128i lo=_mm_and_si128(q,m4);
  __m128i hi=_mm_and_si128(_mm_srli_epi16(q,4),m4);
  __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),y2,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),y0));
  __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),y3,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),y1));
  return _mm256_add_ps(t0,t1);
}
/* Dual-acc FMA chains with scale factoring; NTA prefetch for streaming W. */
static inline float __attribute__((hot))
dot_q4_0_avx(const block_q4_0 *restrict x, const float *restrict y, int nb) {
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf = CWEN_PREFETCH > 0 ? CWEN_PREFETCH : 4;
  int i=0;
  for(; i+1<nb; i+=2) {
    if(i+pf<nb) __builtin_prefetch(x+i+pf,0,0);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)x[i].qs),m4,m8,
                    _mm256_set1_ps(f16_fast(x[i].d)),y+i*QK4,&acc0,&acc1);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)x[i+1].qs),m4,m8,
                    _mm256_set1_ps(f16_fast(x[i+1].d)),y+(i+1)*QK4,&acc0,&acc1);
  }
  for(;i<nb;i++){
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)x[i].qs),m4,m8,
                    _mm256_set1_ps(f16_fast(x[i].d)),y+i*QK4,&acc0,&acc1);
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
}
#if defined(CWEN_AVX512)
/* Scale-factored Q4_0 block FMA on AVX-512 (3 FP ops vs 4). */
static inline __m512 q4_nib_fma_avx512(__m128i q, __m128i m4, __m128i m8,
                                       __m512 vd, __m512 yl, __m512 yh, __m512 acc) {
  __m128i lo=_mm_sub_epi8(_mm_and_si128(q,m4),m8);
  __m128i hi=_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q,4),m4),m8);
  __m512 t=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)),yh,
                           _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)),yl));
  return _mm512_fmadd_ps(t,vd,acc);
}
/* 4-way acc + 2-block unroll with scale factoring. */
static inline float __attribute__((hot))
dot_q4_0_avx512(const block_q4_0 *restrict x, const float *restrict y, int nb) {
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf = CWEN_Q4_PF_BLOCKS > 0 ? CWEN_Q4_PF_BLOCKS : 8;
  int i=0;
  for(;i+3<nb;i+=4){
    if(i+pf<nb) __builtin_prefetch(x+i+pf,0,0);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)x[i+0].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(x[i+0].d)),
                         _mm512_loadu_ps(y+(i+0)*QK4),_mm512_loadu_ps(y+(i+0)*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)x[i+1].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(x[i+1].d)),
                         _mm512_loadu_ps(y+(i+1)*QK4),_mm512_loadu_ps(y+(i+1)*QK4+16),a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)x[i+2].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(x[i+2].d)),
                         _mm512_loadu_ps(y+(i+2)*QK4),_mm512_loadu_ps(y+(i+2)*QK4+16),a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)x[i+3].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(x[i+3].d)),
                         _mm512_loadu_ps(y+(i+3)*QK4),_mm512_loadu_ps(y+(i+3)*QK4+16),a3);
  }
  for(;i<nb;i++){
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)x[i].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(x[i].d)),
                         _mm512_loadu_ps(y+i*QK4),_mm512_loadu_ps(y+i*QK4+16),a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
}
static inline float __attribute__((hot))
dot_q4_1_avx512(const block_q4_1 *restrict x, const float *restrict y, int nb) {
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf = CWEN_Q4_PF_BLOCKS > 0 ? CWEN_Q4_PF_BLOCKS : 8;
  for(int i=0;i<nb;i++){
    if(i+pf<nb) __builtin_prefetch(x+i+pf,0,0);
    __m512 vd=_mm512_set1_ps(f16_fast(x[i].d)), vm=_mm512_set1_ps(f16_fast(x[i].m));
    __m128i q=_mm_loadu_si128((const __m128i*)x[i].qs);
    __m128i lo=_mm_and_si128(q,m4), hi=_mm_and_si128(_mm_srli_epi16(q,4),m4);
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    __m512 t=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)),yh,
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)),yl));
    a0=_mm512_fmadd_ps(t,vd,a0);
    a1=_mm512_fmadd_ps(_mm512_add_ps(yl,yh),vm,a1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
}
/* Q4_0R AVX-512: 4-acc, 8-block SW pipeline, scale-factored FMA. */
static inline float __attribute__((hot))
dot_q4_0r_avx512(const block_q4_0r *restrict w, const float *restrict y, int nb) {
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf = CWEN_Q4_PF_BLOCKS > 0 ? CWEN_Q4_PF_BLOCKS : 16;
  int pf2 = pf + (pf>0?pf:8);
  int i=0;
  for(;i+7<nb;i+=8){
    if(i+pf<nb) __builtin_prefetch(w+i+pf,0,0);
    if(i+pf2<nb) __builtin_prefetch(w+i+pf2,0,0);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+0].qs),m4,m8,_mm512_set1_ps(w[i+0].d),
                         _mm512_loadu_ps(y+(i+0)*QK4),_mm512_loadu_ps(y+(i+0)*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+1].qs),m4,m8,_mm512_set1_ps(w[i+1].d),
                         _mm512_loadu_ps(y+(i+1)*QK4),_mm512_loadu_ps(y+(i+1)*QK4+16),a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+2].qs),m4,m8,_mm512_set1_ps(w[i+2].d),
                         _mm512_loadu_ps(y+(i+2)*QK4),_mm512_loadu_ps(y+(i+2)*QK4+16),a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+3].qs),m4,m8,_mm512_set1_ps(w[i+3].d),
                         _mm512_loadu_ps(y+(i+3)*QK4),_mm512_loadu_ps(y+(i+3)*QK4+16),a3);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+4].qs),m4,m8,_mm512_set1_ps(w[i+4].d),
                         _mm512_loadu_ps(y+(i+4)*QK4),_mm512_loadu_ps(y+(i+4)*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+5].qs),m4,m8,_mm512_set1_ps(w[i+5].d),
                         _mm512_loadu_ps(y+(i+5)*QK4),_mm512_loadu_ps(y+(i+5)*QK4+16),a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+6].qs),m4,m8,_mm512_set1_ps(w[i+6].d),
                         _mm512_loadu_ps(y+(i+6)*QK4),_mm512_loadu_ps(y+(i+6)*QK4+16),a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i+7].qs),m4,m8,_mm512_set1_ps(w[i+7].d),
                         _mm512_loadu_ps(y+(i+7)*QK4),_mm512_loadu_ps(y+(i+7)*QK4+16),a3);
  }
  for(;i<nb;i++){
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w[i].qs),m4,m8,_mm512_set1_ps(w[i].d),
                         _mm512_loadu_ps(y+i*QK4),_mm512_loadu_ps(y+i*QK4+16),a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
}
/* Split Q4_0RS: dense qs[16*nb] + vectorized f16 scales[nb] + scale-factored FMA. */
static inline float __attribute__((hot))
dot_q4_0rs_avx512(const uint8_t *restrict qs, const uint16_t *restrict sc,
                  const float *restrict y, int nb) {
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf = CWEN_Q4_PF_BLOCKS > 0 ? CWEN_Q4_PF_BLOCKS : 16;
  int pf2 = pf + (pf>0?pf:8);
  int i=0;
  for(;i+7<nb;i+=8){
    if(i+pf<nb){
      __builtin_prefetch(qs+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(sc+i+pf,0,0);
    }
    if(i+pf2<nb){
      __builtin_prefetch(qs+(size_t)(i+pf2)*16,0,0);
      __builtin_prefetch(sc+i+pf2,0,0);
    }
    float sf[8];
    _mm256_storeu_ps(sf,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc+i))));
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+0)*16)),m4,m8,_mm512_set1_ps(sf[0]),
                         _mm512_loadu_ps(y+(i+0)*QK4),_mm512_loadu_ps(y+(i+0)*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+1)*16)),m4,m8,_mm512_set1_ps(sf[1]),
                         _mm512_loadu_ps(y+(i+1)*QK4),_mm512_loadu_ps(y+(i+1)*QK4+16),a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+2)*16)),m4,m8,_mm512_set1_ps(sf[2]),
                         _mm512_loadu_ps(y+(i+2)*QK4),_mm512_loadu_ps(y+(i+2)*QK4+16),a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+3)*16)),m4,m8,_mm512_set1_ps(sf[3]),
                         _mm512_loadu_ps(y+(i+3)*QK4),_mm512_loadu_ps(y+(i+3)*QK4+16),a3);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+4)*16)),m4,m8,_mm512_set1_ps(sf[4]),
                         _mm512_loadu_ps(y+(i+4)*QK4),_mm512_loadu_ps(y+(i+4)*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+5)*16)),m4,m8,_mm512_set1_ps(sf[5]),
                         _mm512_loadu_ps(y+(i+5)*QK4),_mm512_loadu_ps(y+(i+5)*QK4+16),a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+6)*16)),m4,m8,_mm512_set1_ps(sf[6]),
                         _mm512_loadu_ps(y+(i+6)*QK4),_mm512_loadu_ps(y+(i+6)*QK4+16),a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+7)*16)),m4,m8,_mm512_set1_ps(sf[7]),
                         _mm512_loadu_ps(y+(i+7)*QK4),_mm512_loadu_ps(y+(i+7)*QK4+16),a3);
  }
  for(;i<nb;i++){
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m4,m8,_mm512_set1_ps(f16_fast(sc[i])),
                         _mm512_loadu_ps(y+i*QK4),_mm512_loadu_ps(y+i*QK4+16),a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
}
#endif /* CWEN_AVX512 */
static inline __m128 f16x4_to_f32x4(const uint16_t *p) {
#if defined(__F16C__)
  return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p));
#else
  return _mm_set_ps(f16_fast(p[3]),f16_fast(p[2]),f16_fast(p[1]),f16_fast(p[0]));
#endif
}
static inline __m256 bcast_f32_0(__m128 v) { return _mm256_broadcastss_ps(v); }
static inline __m256 bcast_f32_1(__m128 v) { return _mm256_broadcastss_ps(_mm_permute_ps(v, 0x55)); }
static inline __m256 bcast_f32_2(__m128 v) { return _mm256_broadcastss_ps(_mm_permute_ps(v, 0xAA)); }
static inline __m256 bcast_f32_3(__m128 v) { return _mm256_broadcastss_ps(_mm_permute_ps(v, 0xFF)); }
static inline __m256 bcast_dup128(__m128 v) { return _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1); }
#endif /* __AVX2__ */

static float CWEN_HOT
dot_q4_0rs(const uint8_t *restrict qs, const uint16_t *restrict sc, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  return dot_q4_0rs_avx512(qs,sc,y,nb);
#elif defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+3<nb;i+=4){
    if(i+pf<nb){
      __builtin_prefetch(qs+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(sc+i+pf,0,0);
    }
    __m128 d4=f16x4_to_f32x4(sc+i);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m4,m8,
                    bcast_f32_0(d4),y+i*QK4,&acc0,&acc1);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+1)*16)),m4,m8,
                    bcast_f32_1(d4),y+(i+1)*QK4,&acc0,&acc1);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+2)*16)),m4,m8,
                    bcast_f32_2(d4),y+(i+2)*QK4,&acc0,&acc1);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+3)*16)),m4,m8,
                    bcast_f32_3(d4),y+(i+3)*QK4,&acc0,&acc1);
  }
  for(;i<nb;i++){
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m4,m8,
                    _mm256_set1_ps(f16_fast(sc[i])),y+i*QK4,&acc0,&acc1);
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
#else
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(sc[i]); const float *yy=y+i*QK4; const uint8_t *q=qs+(size_t)i*16;
    sum += dot_nib16(q,d,yy);
  }
  return sum;
#endif
}

/* Two rows, one pass over activation y (halves act loads). */
static void CWEN_HOT
dot_q4_0rs_2row(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:16;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){
      __builtin_prefetch(qs0+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(qs1+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(sc0+i+pf,0,0);
      __builtin_prefetch(sc1+i+pf,0,0);
    }
    __m512 yl0=_mm512_loadu_ps(y+i*QK4), yh0=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc0[i])),yl0,yh0,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc1[i])),yl0,yh0,b0);
    __m512 yl1=_mm512_loadu_ps(y+(i+1)*QK4), yh1=_mm512_loadu_ps(y+(i+1)*QK4+16);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs0+(size_t)(i+1)*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc0[i+1])),yl1,yh1,a1);
    b1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs1+(size_t)(i+1)*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc1[i+1])),yl1,yh1,b1);
  }
  for(;i<nb;i++){
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc0[i])),yl,yh,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(sc1[i])),yl,yh,b0);
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+3<nb;i+=4){
    if(i+pf<nb){
      __builtin_prefetch(qs0+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(qs1+(size_t)(i+pf)*16,0,0);
    }
    __m128 d0_4=f16x4_to_f32x4(sc0+i), d1_4=f16x4_to_f32x4(sc1+i);
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_0(d0_4),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_0(d1_4),b0);
    yy+=QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs0+(size_t)(i+1)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_1(d0_4),a1);
    b1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs1+(size_t)(i+1)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_1(d1_4),b1);
    yy+=QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs0+(size_t)(i+2)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_2(d0_4),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs1+(size_t)(i+2)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_2(d1_4),b0);
    yy+=QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs0+(size_t)(i+3)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_3(d0_4),a1);
    b1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs1+(size_t)(i+3)*16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_3(d1_4),b1);
  }
  for(;i<nb;i++){
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(sc0[i])),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(sc1[i])),b0);
  }
  *o0=hsum256(_mm256_add_ps(a0,a1));
  *o1=hsum256(_mm256_add_ps(b0,b1));
#else
  float s0=0,s1=0;
  for(int i=0;i<nb;i++){
    float d0=f16_fast(sc0[i]), d1=f16_fast(sc1[i]); const float *yy=y+i*QK4;
    const uint8_t *q0=qs0+(size_t)i*16, *q1=qs1+(size_t)i*16;
    s0+=dot_nib16(q0,d0,yy); s1+=dot_nib16(q1,d1,yy);
  }
  *o0=s0; *o1=s1;
#endif
}

/* Two mats, same row, one pass over x (ffn_gate+ffn_up / wk+wv). */
static void CWEN_HOT
dot_q4_0rs_2mat(const uint8_t *restrict qsa, const uint16_t *restrict sca,
                const uint8_t *restrict qsb, const uint16_t *restrict scb,
                const float *restrict y, int n, float *restrict oa, float *restrict ob) {
  dot_q4_0rs_2row(qsa,sca,qsb,scb,y,n,oa,ob);
}

/* Interleaved dual-mat (CWENR v4): one qs stream (qa|qb)*nb, scales (sca|scb)*nb.
   Single sequential DRAM stream for gate+up / wk+wv. */
static void CWEN_HOT
dot_q4_0rsi_2mat(const uint8_t *restrict qsab, const uint16_t *restrict scab,
                 const float *restrict y, int n, float *restrict oa, float *restrict ob) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:16;
  int pf2=pf+(pf>0?pf:8);
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){
      __builtin_prefetch(qsab+(size_t)(i+pf)*32,0,0);
      __builtin_prefetch(scab+2*(i+pf),0,0);
    }
    if(i+pf2<nb) __builtin_prefetch(qsab+(size_t)(i+pf2)*32,0,0);
    const uint8_t *q0=qsab+(size_t)i*32;
    __m512 yl0=_mm512_loadu_ps(y+i*QK4), yh0=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)q0),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i])),yl0,yh0,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(q0+16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i+1])),yl0,yh0,b0);
    const uint8_t *q1=q0+32;
    __m512 yl1=_mm512_loadu_ps(y+(i+1)*QK4), yh1=_mm512_loadu_ps(y+(i+1)*QK4+16);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)q1),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*(i+1)])),yl1,yh1,a1);
    b1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(q1+16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*(i+1)+1])),yl1,yh1,b1);
  }
  for(;i<nb;i++){
    const uint8_t *q0=qsab+(size_t)i*32;
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)q0),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i])),yl,yh,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(q0+16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i+1])),yl,yh,b0);
  }
  *oa=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
  *ob=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){
      __builtin_prefetch(qsab+(size_t)(i+pf)*32,0,0);
      __builtin_prefetch(scab+2*(i+pf),0,0);
    }
    __m128 d4=f16x4_to_f32x4(scab+2*i);
    const uint8_t *q0=qsab+(size_t)i*32;
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)q0),m4,m8,y0,y1,y2,y3),
                       bcast_f32_0(d4),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(q0+16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_1(d4),b0);
    q0+=32; yy+=QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)q0),m4,m8,y0,y1,y2,y3),
                       bcast_f32_2(d4),a1);
    b1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(q0+16)),m4,m8,y0,y1,y2,y3),
                       bcast_f32_3(d4),b1);
  }
  for(;i<nb;i++){
    const uint8_t *q0=qsab+(size_t)i*32;
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)q0),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(scab[2*i])),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(q0+16)),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(scab[2*i+1])),b0);
  }
  *oa=hsum256(_mm256_add_ps(a0,a1));
  *ob=hsum256(_mm256_add_ps(b0,b1));
#else
  float sa=0,sb=0;
  for(int i=0;i<nb;i++){
    float da=f16_fast(scab[2*i]), db=f16_fast(scab[2*i+1]);
    const float *yy=y+i*QK4;
    const uint8_t *qa=qsab+(size_t)i*32, *qb=qa+16;
    sa+=dot_nib16(qa,da,yy); sb+=dot_nib16(qb,db,yy);
  }
  *oa=sa; *ob=sb;
#endif
}

/* Single side of interleaved dual (pair_side 0=A, 1=B). */
static float CWEN_HOT
dot_q4_0rsi(const uint8_t *restrict qsab, const uint16_t *restrict scab,
            int side, const float *restrict y, int n) {
  assert(n%QK4==0);
  assert(side==0||side==1);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:16;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb) __builtin_prefetch(qsab+(size_t)(i+pf)*32,0,0);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i+side])),
                         _mm512_loadu_ps(y+i*QK4),_mm512_loadu_ps(y+i*QK4+16),a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qsab+(size_t)(i+1)*32+(size_t)side*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*(i+1)+side])),
                         _mm512_loadu_ps(y+(i+1)*QK4),_mm512_loadu_ps(y+(i+1)*QK4+16),a1);
  }
  for(;i<nb;i++){
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m4,m8,
                         _mm512_set1_ps(f16_fast(scab[2*i+side])),
                         _mm512_loadu_ps(y+i*QK4),_mm512_loadu_ps(y+i*QK4+16),a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
#elif defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb) __builtin_prefetch(qsab+(size_t)(i+pf)*32,0,0);
    __m128 d4=f16x4_to_f32x4(scab+2*i);
    __m256 vd0=side?bcast_f32_1(d4):bcast_f32_0(d4);
    __m256 vd1=side?bcast_f32_3(d4):bcast_f32_2(d4);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m4,m8,
                    vd0,y+i*QK4,&acc0,&acc1);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qsab+(size_t)(i+1)*32+(size_t)side*16)),m4,m8,
                    vd1,y+(i+1)*QK4,&acc0,&acc1);
  }
  for(;i<nb;i++){
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m4,m8,
                    _mm256_set1_ps(f16_fast(scab[2*i+side])),y+i*QK4,&acc0,&acc1);
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
#else
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(scab[2*i+side]); const float *yy=y+i*QK4;
    const uint8_t *q=qsab+(size_t)i*32+side*16;
    sum+=dot_nib16(q,d,yy);
  }
  return sum;
#endif
}

static float CWEN_HOT
dot_q4_0r(const block_q4_0r *restrict w, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  return dot_q4_0r_avx512(w,y,nb);
#elif defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb) __builtin_prefetch(w+i+pf,0,0);
    q4_nib_fma_avx2(_mm_loadu_si128((const __m128i*)w[i].qs),m4,m8,
                    _mm256_set1_ps(w[i].d),y+i*QK4,&acc0,&acc1);
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
#else
  float sum=0;
  for(int i=0;i<nb;i++){
    float sc=w[i].d; const float *yy=y+i*QK4; const uint8_t *q=w[i].qs;
    sum += dot_nib16(q,sc,yy);
  }
  return sum;
#endif
}

static float CWEN_HOT
dot_q4_0(const block_q4_0 *restrict x, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  return dot_q4_0_avx512(x,y,nb);
#elif defined(__AVX2__)
  return dot_q4_0_avx(x,y,nb);
#else
  float sum=0;
  for(int i=0;i<nb;i++) {
    float d=f16_to_f32(x[i].d); const float *yy=y+i*QK4;
    sum += dot_nib16(x[i].qs,d,yy);
  }
  return sum;
#endif
}

/* Two Q4_0 rows, one pass over activation y (halves y loads). */
static void CWEN_HOT
dot_q4_0_2row(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:12;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    __m512 yl0=_mm512_loadu_ps(y+i*QK4), yh0=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w0[i].d)),yl0,yh0,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w1[i].d)),yl0,yh0,b0);
    __m512 yl1=_mm512_loadu_ps(y+(i+1)*QK4), yh1=_mm512_loadu_ps(y+(i+1)*QK4+16);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w0[i+1].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w0[i+1].d)),yl1,yh1,a1);
    b1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w1[i+1].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w1[i+1].d)),yl1,yh1,b1);
  }
  for(;i<nb;i++){
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w0[i].d)),yl,yh,a0);
    b0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,m8,
                         _mm512_set1_ps(f16_fast(w1[i].d)),yl,yh,b0);
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i].d)),b0);
    yy=y+(i+1)*QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i+1].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i+1].d)),a1);
    b1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i+1].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i+1].d)),b1);
  }
  for(;i<nb;i++){
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,m8,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i].d)),b0);
  }
  *o0=hsum256(_mm256_add_ps(a0,a1));
  *o1=hsum256(_mm256_add_ps(b0,b1));
#else
  *o0=dot_q4_0(w0,y,n); *o1=dot_q4_0(w1,y,n);
#endif
}

static float CWEN_HOT
dot_q4_1(const block_q4_1 *restrict x, const float *restrict y, int n) {
  assert(n%QK4==0); int nb=n/QK4;
#if defined(CWEN_AVX512)
  return dot_q4_1_avx512(x,y,nb);
#elif defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf = CWEN_PREFETCH > 0 ? CWEN_PREFETCH : 4;
  for(int i=0;i<nb;i++) {
    if(i+pf<nb) __builtin_prefetch(x+i+pf,0,0);
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    __m256 t=q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)x[i].qs),m4,y0,y1,y2,y3);
    __m256 sy=_mm256_add_ps(_mm256_add_ps(y0,y2),_mm256_add_ps(y1,y3));
    acc0=_mm256_fmadd_ps(t,_mm256_set1_ps(f16_fast(x[i].d)),acc0);
    acc1=_mm256_fmadd_ps(sy,_mm256_set1_ps(f16_fast(x[i].m)),acc1);
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
#else
  float sum=0;
  for(int i=0;i<nb;i++) {
    float d=f16_to_f32(x[i].d), m=f16_to_f32(x[i].m); const float *yy=y+i*QK4;
    for(int j=0;j<QK4/2;j++) {
      int x0=x[i].qs[j]&0xF, x1=x[i].qs[j]>>4;
      sum += (x0*d+m)*yy[j] + (x1*d+m)*yy[j+QK4/2];
    }
  }
  return sum;
#endif
}

/* Two Q4_1 rows with precomputed per-block sum_y[nb]: eliminates vector m broadcasts
   and cuts 25% of vector FP ops on ffn_down. */
static void CWEN_HOT
dot_q4_1_2row_sy(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:12;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    __m128i q0=_mm_loadu_si128((const __m128i*)w0[i].qs);
    __m128i q1=_mm_loadu_si128((const __m128i*)w1[i].qs);
    __m512 t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q0,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q0,m4))),yl));
    __m512 t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q1,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q1,m4))),yl));
    a0=_mm512_fmadd_ps(t0,_mm512_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm512_fmadd_ps(t1,_mm512_set1_ps(f16_fast(w1[i].d)),b0);
    ms0+=f16_fast(w0[i].m)*sy[i]; ms1+=f16_fast(w1[i].m)*sy[i];
    yl=_mm512_loadu_ps(y+(i+1)*QK4); yh=_mm512_loadu_ps(y+(i+1)*QK4+16);
    q0=_mm_loadu_si128((const __m128i*)w0[i+1].qs);
    q1=_mm_loadu_si128((const __m128i*)w1[i+1].qs);
    t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q0,4),m4))),yh,
                       _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q0,m4))),yl));
    t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q1,4),m4))),yh,
                       _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q1,m4))),yl));
    a1=_mm512_fmadd_ps(t0,_mm512_set1_ps(f16_fast(w0[i+1].d)),a1);
    b1=_mm512_fmadd_ps(t1,_mm512_set1_ps(f16_fast(w1[i+1].d)),b1);
    ms0+=f16_fast(w0[i+1].m)*sy[i+1]; ms1+=f16_fast(w1[i+1].m)*sy[i+1];
  }
  for(;i<nb;i++){
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    __m128i q0=_mm_loadu_si128((const __m128i*)w0[i].qs);
    __m128i q1=_mm_loadu_si128((const __m128i*)w1[i].qs);
    __m512 t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q0,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q0,m4))),yl));
    __m512 t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q1,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q1,m4))),yl));
    a0=_mm512_fmadd_ps(t0,_mm512_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm512_fmadd_ps(t1,_mm512_set1_ps(f16_fast(w1[i].d)),b0);
    ms0+=f16_fast(w0[i].m)*sy[i]; ms1+=f16_fast(w1[i].m)*sy[i];
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1))+ms0;
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1))+ms1;
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i].d)),b0);
    ms0+=f16_fast(w0[i].m)*sy[i]; ms1+=f16_fast(w1[i].m)*sy[i];
    yy=y+(i+1)*QK4;
    y0=_mm256_loadu_ps(yy+0); y1=_mm256_loadu_ps(yy+8);
    y2=_mm256_loadu_ps(yy+16); y3=_mm256_loadu_ps(yy+24);
    a1=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i+1].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i+1].d)),a1);
    b1=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i+1].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i+1].d)),b1);
    ms0+=f16_fast(w0[i+1].m)*sy[i+1]; ms1+=f16_fast(w1[i+1].m)*sy[i+1];
  }
  for(;i<nb;i++){
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i].d)),a0);
    b0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i].d)),b0);
    ms0+=f16_fast(w0[i].m)*sy[i]; ms1+=f16_fast(w1[i].m)*sy[i];
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+ms0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+ms1;
#else
  (void)sy;
  *o0=dot_q4_1(w0,y,n); *o1=dot_q4_1(w1,y,n);
#endif
}
/* Two Q4_1 rows, one pass over y (ffn_down). */
static void CWEN_HOT
dot_q4_1_2row(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:12;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    __m512 yl=_mm512_loadu_ps(y+i*QK4), yh=_mm512_loadu_ps(y+i*QK4+16);
    __m512 sy=_mm512_add_ps(yl,yh);
    __m128i q0=_mm_loadu_si128((const __m128i*)w0[i].qs);
    __m128i q1=_mm_loadu_si128((const __m128i*)w1[i].qs);
    __m512 t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q0,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q0,m4))),yl));
    __m512 t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q1,4),m4))),yh,
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q1,m4))),yl));
    a0=_mm512_fmadd_ps(t0,_mm512_set1_ps(f16_fast(w0[i].d)),a0);
    a1=_mm512_fmadd_ps(sy,_mm512_set1_ps(f16_fast(w0[i].m)),a1);
    b0=_mm512_fmadd_ps(t1,_mm512_set1_ps(f16_fast(w1[i].d)),b0);
    b1=_mm512_fmadd_ps(sy,_mm512_set1_ps(f16_fast(w1[i].m)),b1);
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f);
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    const float *yy=y+i*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    __m256 sy=_mm256_add_ps(_mm256_add_ps(y0,y2),_mm256_add_ps(y1,y3));
    a0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w0[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w0[i].d)),a0);
    a1=_mm256_fmadd_ps(sy,_mm256_set1_ps(f16_fast(w0[i].m)),a1);
    b0=_mm256_fmadd_ps(q4_1_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)w1[i].qs),m4,y0,y1,y2,y3),
                       _mm256_set1_ps(f16_fast(w1[i].d)),b0);
    b1=_mm256_fmadd_ps(sy,_mm256_set1_ps(f16_fast(w1[i].m)),b1);
  }
  *o0=hsum256(_mm256_add_ps(a0,a1));
  *o1=hsum256(_mm256_add_ps(b0,b1));
#else
  (void)nb;
  *o0=dot_q4_1(w0,y,n); *o1=dot_q4_1(w1,y,n);
#endif
}
/* Q5_K: pure SIMD vector unpack + 4-acc FMA (ssm_out). */
static float CWEN_HOT
dot_q5_K(const block_q5_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=x[i].qs;
    __m128i qh0=_mm_loadu_si128((const __m128i*)x[i].qh);
    __m128i qh1=_mm_loadu_si128((const __m128i*)(x[i].qh+16));
    const float d=f16_fast(x[i].d), mn=f16_fast(x[i].dmin);
    int is=0;
    __builtin_prefetch(x+i+1,0,0);
    for(int j=0;j<QK_K;j+=64){
      uint8_t sc,m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m);
      __m512 vd1=_mm512_set1_ps(d*(float)sc), vm1=_mm512_set1_ps(mn*(float)m);
      get_scale_min_k4(is+1,x[i].scales,&sc,&m);
      __m512 vd2=_mm512_set1_ps(d*(float)sc), vm2=_mm512_set1_ps(mn*(float)m);
      __m128i ql0=_mm_loadu_si128((const __m128i*)ql);
      __m128i ql1=_mm_loadu_si128((const __m128i*)(ql+16));
      __m128i q0l=_mm_or_si128(_mm_and_si128(ql0,m0f),_mm_slli_epi16(_mm_and_si128(qh0,m01),4));
      __m128i q1l=_mm_or_si128(_mm_and_si128(ql1,m0f),_mm_slli_epi16(_mm_and_si128(qh1,m01),4));
      __m128i q0h=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0,m02),3));
      __m128i q1h=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1,m02),3));
      a0=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0l)),vd1,vm1),_mm512_loadu_ps(yy+0),a0);
      a1=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1l)),vd1,vm1),_mm512_loadu_ps(yy+16),a1);
      a2=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0h)),vd2,vm2),_mm512_loadu_ps(yy+32),a2);
      a3=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1h)),vd2,vm2),_mm512_loadu_ps(yy+48),a3);
      qh0=_mm_srli_epi16(qh0,2); qh1=_mm_srli_epi16(qh1,2);
      yy+=64; ql+=32; is+=2;
    }
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=x[i].qs;
    __m128i qh0=_mm_loadu_si128((const __m128i*)x[i].qh);
    __m128i qh1=_mm_loadu_si128((const __m128i*)(x[i].qh+16));
    const float d=f16_fast(x[i].d), mn=f16_fast(x[i].dmin);
    int is=0;
    __builtin_prefetch(x+i+1,0,0);
    for(int j=0;j<QK_K;j+=64){
      uint8_t sc,m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m);
      __m256 vd1=_mm256_set1_ps(d*(float)sc), vm1=_mm256_set1_ps(mn*(float)m);
      __m128i ql0=_mm_loadu_si128((const __m128i*)ql);
      __m128i ql1=_mm_loadu_si128((const __m128i*)(ql+16));
      __m128i q0l=_mm_or_si128(_mm_and_si128(ql0,m0f),_mm_slli_epi16(_mm_and_si128(qh0,m01),4));
      __m128i q1l=_mm_or_si128(_mm_and_si128(ql1,m0f),_mm_slli_epi16(_mm_and_si128(qh1,m01),4));
      a0=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0l)),vd1,vm1),_mm256_loadu_ps(yy+0),a0);
      a1=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0l,8))),vd1,vm1),_mm256_loadu_ps(yy+8),a1);
      a2=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1l)),vd1,vm1),_mm256_loadu_ps(yy+16),a2);
      a3=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1l,8))),vd1,vm1),_mm256_loadu_ps(yy+24),a3);
      get_scale_min_k4(is+1,x[i].scales,&sc,&m);
      __m256 vd2=_mm256_set1_ps(d*(float)sc), vm2=_mm256_set1_ps(mn*(float)m);
      __m128i q0h=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0,m02),3));
      __m128i q1h=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1,m02),3));
      a0=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0h)),vd2,vm2),_mm256_loadu_ps(yy+32),a0);
      a1=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0h,8))),vd2,vm2),_mm256_loadu_ps(yy+40),a1);
      a2=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1h)),vd2,vm2),_mm256_loadu_ps(yy+48),a2);
      a3=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1h,8))),vd2,vm2),_mm256_loadu_ps(yy+56),a3);
      qh0=_mm_srli_epi16(qh0,2); qh1=_mm_srli_epi16(qh1,2);
      yy+=64; ql+=32; is+=2;
    }
  }
  return hsum256(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
#else
  float sum=0; const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++) {
    const uint8_t *ql=x[i].qs, *qh=x[i].qh;
    float d=f16_fast(x[i].d), min=f16_fast(x[i].dmin);
    int is=0; uint8_t u1=1,u2=2;
    for(int j=0;j<QK_K;j+=64) {
      uint8_t sc,m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m); float d1=d*sc,m1=min*m;
      get_scale_min_k4(is+1,x[i].scales,&sc,&m); float d2=d*sc,m2=min*m;
      for(int l=0;l<32;l++) sum += (d1*((ql[l]&0xF)+(qh[l]&u1?16:0))-m1)*yy[l];
      for(int l=0;l<32;l++) sum += (d2*((ql[l]>>4)+(qh[l]&u2?16:0))-m2)*yy[32+l];
      yy+=64; ql+=32; is+=2; u1<<=2; u2<<=2;
    }
  }
  return sum;
#endif
}
#if defined(__AVX2__)
/* Assemble one 16-weight Q6_K scale group as signed int8 in [-32..31]:
   nibble of qv (hi=0 low, 1 high) joined with 2-bit field at shift sh of hv. */
static inline __m128i q6k_i8(__m128i qv, __m128i hv, int hi, int sh) {
  const __m128i lo=_mm_and_si128(hi?_mm_srli_epi16(qv,4):qv,_mm_set1_epi8(0x0F));
  const __m128i h2=_mm_and_si128(_mm_srli_epi16(hv,sh),_mm_set1_epi8(0x03));
  return _mm_sub_epi8(_mm_or_si128(lo,_mm_slli_epi16(h2,4)),_mm_set1_epi8(32));
}
static inline __m256 q6k_grp_dot_avx2(__m128i qv, __m128i hv, int hi, int sh,
                                      __m256 y0, __m256 y1) {
  const __m128i q=q6k_i8(qv,hv,hi,sh);
  const __m256 f0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
  const __m256 f1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q,8)));
  return _mm256_fmadd_ps(f1,y1,_mm256_mul_ps(f0,y0));
}
#endif
#if defined(CWEN_AVX512)
static inline __m512 q6k_grp(__m128i qv, __m128i hv, int hi, int sh, float dsc) {
  const __m128i q=q6k_i8(qv,hv,hi,sh);
  return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),_mm512_set1_ps(dsc));
}
#endif
/* Q6_K: pure SIMD vector unpack on AVX-512 and AVX2 (lm_head). */
static float CWEN_HOT
dot_q6_K(const block_q6_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 acc[8];
  for(int g=0;g<8;g++) acc[g]=_mm512_setzero_ps();
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(x[i].d);
    const uint8_t *ql=x[i].ql, *qh=x[i].qh; const int8_t *sc=x[i].scales;
    __builtin_prefetch(x+i+1,0,0);
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv=_mm_loadu_si128((const __m128i*)(qh+hg*16));
        const __m128i qa=_mm_loadu_si128((const __m128i*)(ql+hg*16));
        const __m128i qb=_mm_loadu_si128((const __m128i*)(ql+32+hg*16));
#pragma GCC unroll 4
        for(int s=0;s<4;s++){
          const int g=s*2+hg;
          const __m512 w=q6k_grp((s&1)?qb:qa,hv,s>>1,s*2,d*(float)sc[g]);
          acc[g]=_mm512_fmadd_ps(w,_mm512_loadu_ps(yy+s*32+hg*16),acc[g]);
        }
      }
      yy+=128; ql+=64; qh+=32; sc+=8;
    }
  }
  const __m512 s01=_mm512_add_ps(acc[0],acc[1]),s23=_mm512_add_ps(acc[2],acc[3]);
  const __m512 s45=_mm512_add_ps(acc[4],acc[5]),s67=_mm512_add_ps(acc[6],acc[7]);
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s01,s23),_mm512_add_ps(s45,s67)));
#elif defined(__AVX2__)
  __m256 acc[4];
  for(int s=0;s<4;s++) acc[s]=_mm256_setzero_ps();
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(x[i].d);
    const uint8_t *ql=x[i].ql, *qh=x[i].qh; const int8_t *sc=x[i].scales;
    __builtin_prefetch(x+i+1,0,0);
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv=_mm_loadu_si128((const __m128i*)(qh+hg*16));
        const __m128i qa=_mm_loadu_si128((const __m128i*)(ql+hg*16));
        const __m128i qb=_mm_loadu_si128((const __m128i*)(ql+32+hg*16));
#pragma GCC unroll 4
        for(int s=0;s<4;s++){
          const int g=s*2+hg;
          const int off=s*32+hg*16;
          __m256 t=q6k_grp_dot_avx2((s&1)?qb:qa,hv,s>>1,s*2,
                                    _mm256_loadu_ps(yy+off),_mm256_loadu_ps(yy+off+8));
          acc[s]=_mm256_fmadd_ps(t,_mm256_set1_ps(d*(float)sc[g]),acc[s]);
        }
      }
      yy+=128; ql+=64; qh+=32; sc+=8;
    }
  }
  return hsum256(_mm256_add_ps(_mm256_add_ps(acc[0],acc[1]),_mm256_add_ps(acc[2],acc[3])));
#else
  float sum=0; const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++) {
    float d=f16_fast(x[i].d);
    const uint8_t *ql=x[i].ql, *qh=x[i].qh; const int8_t *sc=x[i].scales;
    for(int n0=0;n0<QK_K;n0+=128) {
      for(int l=0;l<32;l++) {
        int is=l/16;
        int8_t q1=(int8_t)((ql[l]&0xF)|(((qh[l]>>0)&3)<<4))-32;
        int8_t q2=(int8_t)((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32;
        int8_t q3=(int8_t)((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32;
        int8_t q4=(int8_t)((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
        sum += d*sc[is+0]*q1*yy[l] + d*sc[is+2]*q2*yy[l+32]
             + d*sc[is+4]*q3*yy[l+64] + d*sc[is+6]*q4*yy[l+96];
      }
      yy+=128; ql+=64; qh+=32; sc+=8;
    }
  }
  return sum;
#endif
}
/* Two Q6_K rows, one pass over activation y (lm_head). */
static void CWEN_HOT
dot_q6_K_2row(const block_q6_K *restrict x0, const block_q6_K *restrict x1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  __m512 b2=_mm512_setzero_ps(), b3=_mm512_setzero_ps();
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(x0[i].d), d1=f16_fast(x1[i].d);
    const uint8_t *ql0=x0[i].ql, *qh0=x0[i].qh; const int8_t *sc0=x0[i].scales;
    const uint8_t *ql1=x1[i].ql, *qh1=x1[i].qh; const int8_t *sc1=x1[i].scales;
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv0=_mm_loadu_si128((const __m128i*)(qh0+hg*16));
        const __m128i qa0=_mm_loadu_si128((const __m128i*)(ql0+hg*16));
        const __m128i qb0=_mm_loadu_si128((const __m128i*)(ql0+32+hg*16));
        const __m128i hv1=_mm_loadu_si128((const __m128i*)(qh1+hg*16));
        const __m128i qa1=_mm_loadu_si128((const __m128i*)(ql1+hg*16));
        const __m128i qb1=_mm_loadu_si128((const __m128i*)(ql1+32+hg*16));
        __m512 yv;
        yv=_mm512_loadu_ps(yy+0*32+hg*16);
        a0=_mm512_fmadd_ps(q6k_grp(qa0,hv0,0,0,d0*(float)sc0[0+hg]),yv,a0);
        b0=_mm512_fmadd_ps(q6k_grp(qa1,hv1,0,0,d1*(float)sc1[0+hg]),yv,b0);
        yv=_mm512_loadu_ps(yy+1*32+hg*16);
        a1=_mm512_fmadd_ps(q6k_grp(qb0,hv0,0,2,d0*(float)sc0[2+hg]),yv,a1);
        b1=_mm512_fmadd_ps(q6k_grp(qb1,hv1,0,2,d1*(float)sc1[2+hg]),yv,b1);
        yv=_mm512_loadu_ps(yy+2*32+hg*16);
        a2=_mm512_fmadd_ps(q6k_grp(qa0,hv0,1,4,d0*(float)sc0[4+hg]),yv,a2);
        b2=_mm512_fmadd_ps(q6k_grp(qa1,hv1,1,4,d1*(float)sc1[4+hg]),yv,b2);
        yv=_mm512_loadu_ps(yy+3*32+hg*16);
        a3=_mm512_fmadd_ps(q6k_grp(qb0,hv0,1,6,d0*(float)sc0[6+hg]),yv,a3);
        b3=_mm512_fmadd_ps(q6k_grp(qb1,hv1,1,6,d1*(float)sc1[6+hg]),yv,b3);
      }
      yy+=128; ql0+=64; qh0+=32; sc0+=8; ql1+=64; qh1+=32; sc1+=8;
    }
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(b0,b1),_mm512_add_ps(b2,b3)));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(x0[i].d), d1=f16_fast(x1[i].d);
    const uint8_t *ql0=x0[i].ql, *qh0=x0[i].qh; const int8_t *sc0=x0[i].scales;
    const uint8_t *ql1=x1[i].ql, *qh1=x1[i].qh; const int8_t *sc1=x1[i].scales;
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv0=_mm_loadu_si128((const __m128i*)(qh0+hg*16));
        const __m128i qa0=_mm_loadu_si128((const __m128i*)(ql0+hg*16));
        const __m128i qb0=_mm_loadu_si128((const __m128i*)(ql0+32+hg*16));
        const __m128i hv1=_mm_loadu_si128((const __m128i*)(qh1+hg*16));
        const __m128i qa1=_mm_loadu_si128((const __m128i*)(ql1+hg*16));
        const __m128i qb1=_mm_loadu_si128((const __m128i*)(ql1+32+hg*16));
        __m256 y0, y1;
        y0=_mm256_loadu_ps(yy+0*32+hg*16); y1=_mm256_loadu_ps(yy+0*32+hg*16+8);
        a0=_mm256_fmadd_ps(q6k_grp_dot_avx2(qa0,hv0,0,0,y0,y1),_mm256_set1_ps(d0*(float)sc0[0+hg]),a0);
        b0=_mm256_fmadd_ps(q6k_grp_dot_avx2(qa1,hv1,0,0,y0,y1),_mm256_set1_ps(d1*(float)sc1[0+hg]),b0);
        y0=_mm256_loadu_ps(yy+1*32+hg*16); y1=_mm256_loadu_ps(yy+1*32+hg*16+8);
        a1=_mm256_fmadd_ps(q6k_grp_dot_avx2(qb0,hv0,0,2,y0,y1),_mm256_set1_ps(d0*(float)sc0[2+hg]),a1);
        b1=_mm256_fmadd_ps(q6k_grp_dot_avx2(qb1,hv1,0,2,y0,y1),_mm256_set1_ps(d1*(float)sc1[2+hg]),b1);
        y0=_mm256_loadu_ps(yy+2*32+hg*16); y1=_mm256_loadu_ps(yy+2*32+hg*16+8);
        a0=_mm256_fmadd_ps(q6k_grp_dot_avx2(qa0,hv0,1,4,y0,y1),_mm256_set1_ps(d0*(float)sc0[4+hg]),a0);
        b0=_mm256_fmadd_ps(q6k_grp_dot_avx2(qa1,hv1,1,4,y0,y1),_mm256_set1_ps(d1*(float)sc1[4+hg]),b0);
        y0=_mm256_loadu_ps(yy+3*32+hg*16); y1=_mm256_loadu_ps(yy+3*32+hg*16+8);
        a1=_mm256_fmadd_ps(q6k_grp_dot_avx2(qb0,hv0,1,6,y0,y1),_mm256_set1_ps(d0*(float)sc0[6+hg]),a1);
        b1=_mm256_fmadd_ps(q6k_grp_dot_avx2(qb1,hv1,1,6,y0,y1),_mm256_set1_ps(d1*(float)sc1[6+hg]),b1);
      }
      yy+=128; ql0+=64; qh0+=32; sc0+=8; ql1+=64; qh1+=32; sc1+=8;
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1));
  *o1=hsum256(_mm256_add_ps(b0,b1));
#else
  *o0=dot_q6_K(x0,y,n); *o1=dot_q6_K(x1,y,n);
#endif
}
/* Two Q5_K rows with precomputed per-32-weight sum_y[K/32]: shares y loads
   and eliminates vector dmin broadcasts (-25% vector FP ops, exact FP32). */
static void CWEN_HOT
dot_q5_K_2row_sy(const block_q5_K *restrict x0, const block_q5_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 b0=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
  const float *yy=y;
  int sb=0;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    __m128i qh0a=_mm_loadu_si128((const __m128i*)x0[i].qh), qh0b=_mm_loadu_si128((const __m128i*)(x0[i].qh+16));
    __m128i qh1a=_mm_loadu_si128((const __m128i*)x1[i].qh), qh1b=_mm_loadu_si128((const __m128i*)(x1[i].qh+16));
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t s0,m0,s1,m1;
      const __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      const __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      __m512 y0=_mm512_loadu_ps(yy+0), y1=_mm512_loadu_ps(yy+16);
      __m128i q0a=_mm_or_si128(_mm_and_si128(l0a,m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m01),4));
      __m128i q0b=_mm_or_si128(_mm_and_si128(l0b,m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m01),4));
      __m128i q1a=_mm_or_si128(_mm_and_si128(l1a,m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m01),4));
      __m128i q1b=_mm_or_si128(_mm_and_si128(l1b,m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m01),4));
      __m512 t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0b)),y1,
                                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0a)),y0));
      __m512 t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1b)),y1,
                                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1a)),y0));
      get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
      a0=_mm512_fmadd_ps(t0,_mm512_set1_ps(d0*(float)s0),a0);
      b0=_mm512_fmadd_ps(t1,_mm512_set1_ps(d1*(float)s1),b0);
      ms0-=mn0*(float)m0*sy[sb]; ms1-=mn1*(float)m1*sy[sb];
      sb++;
      y0=_mm512_loadu_ps(yy+32); y1=_mm512_loadu_ps(yy+48);
      q0a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m02),3));
      q0b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m02),3));
      q1a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m02),3));
      q1b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m02),3));
      t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0b)),y1,
                         _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0a)),y0));
      t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1b)),y1,
                         _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1a)),y0));
      get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
      a1=_mm512_fmadd_ps(t0,_mm512_set1_ps(d0*(float)s0),a1);
      b1=_mm512_fmadd_ps(t1,_mm512_set1_ps(d1*(float)s1),b1);
      ms0-=mn0*(float)m0*sy[sb]; ms1-=mn1*(float)m1*sy[sb];
      sb++;
      qh0a=_mm_srli_epi16(qh0a,2); qh0b=_mm_srli_epi16(qh0b,2);
      qh1a=_mm_srli_epi16(qh1a,2); qh1b=_mm_srli_epi16(qh1b,2);
      yy+=64; ql0+=32; ql1+=32;
    }
  }
  *o0=_mm512_reduce_add_ps(_mm512_add_ps(a0,a1))+ms0;
  *o1=_mm512_reduce_add_ps(_mm512_add_ps(b0,b1))+ms1;
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
  const float *yy=y;
  int sb=0;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    __m128i qh0a=_mm_loadu_si128((const __m128i*)x0[i].qh), qh0b=_mm_loadu_si128((const __m128i*)(x0[i].qh+16));
    __m128i qh1a=_mm_loadu_si128((const __m128i*)x1[i].qh), qh1b=_mm_loadu_si128((const __m128i*)(x1[i].qh+16));
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t s0,m0,s1,m1;
      const __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      const __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
      __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
      __m128i q0a=_mm_or_si128(_mm_and_si128(l0a,m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m01),4));
      __m128i q0b=_mm_or_si128(_mm_and_si128(l0b,m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m01),4));
      __m128i q1a=_mm_or_si128(_mm_and_si128(l1a,m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m01),4));
      __m128i q1b=_mm_or_si128(_mm_and_si128(l1b,m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m01),4));
      __m256 t0=_mm256_add_ps(
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0)),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1)));
      __m256 t1=_mm256_add_ps(
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0)),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1)));
      get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
      a0=_mm256_fmadd_ps(t0,_mm256_set1_ps(d0*(float)s0),a0);
      b0=_mm256_fmadd_ps(t1,_mm256_set1_ps(d1*(float)s1),b0);
      ms0-=mn0*(float)m0*sy[sb]; ms1-=mn1*(float)m1*sy[sb];
      sb++;
      y0=_mm256_loadu_ps(yy+32); y1=_mm256_loadu_ps(yy+40);
      y2=_mm256_loadu_ps(yy+48); y3=_mm256_loadu_ps(yy+56);
      q0a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m02),3));
      q0b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m02),3));
      q1a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m02),3));
      q1b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m02),3));
      t0=_mm256_add_ps(
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0)),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1)));
      t1=_mm256_add_ps(
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0)),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1)));
      get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
      a1=_mm256_fmadd_ps(t0,_mm256_set1_ps(d0*(float)s0),a1);
      b1=_mm256_fmadd_ps(t1,_mm256_set1_ps(d1*(float)s1),b1);
      ms0-=mn0*(float)m0*sy[sb]; ms1-=mn1*(float)m1*sy[sb];
      sb++;
      qh0a=_mm_srli_epi16(qh0a,2); qh0b=_mm_srli_epi16(qh0b,2);
      qh1a=_mm_srli_epi16(qh1a,2); qh1b=_mm_srli_epi16(qh1b,2);
      yy+=64; ql0+=32; ql1+=32;
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+ms0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+ms1;
#else
  (void)sy;
  *o0=dot_q5_K(x0,y,n); *o1=dot_q5_K(x1,y,n);
#endif
}
static float CWEN_HOT
dot_q8_0(const block_q8_0 *restrict w, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  int i=0;
  for(;i+1<nb;i+=2){
    __m256i q0=_mm256_loadu_si256((const __m256i*)w[i].qs);
    __m512 t0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q0,1))),
                              _mm512_loadu_ps(y+i*QK4+16),
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q0))),
                                            _mm512_loadu_ps(y+i*QK4)));
    a0=_mm512_fmadd_ps(t0,_mm512_set1_ps(f16_fast(w[i].d)),a0);
    __m256i q1=_mm256_loadu_si256((const __m256i*)w[i+1].qs);
    __m512 t1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q1,1))),
                              _mm512_loadu_ps(y+(i+1)*QK4+16),
                              _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q1))),
                                            _mm512_loadu_ps(y+(i+1)*QK4)));
    a1=_mm512_fmadd_ps(t1,_mm512_set1_ps(f16_fast(w[i+1].d)),a1);
  }
  for(;i<nb;i++){
    __m256i q=_mm256_loadu_si256((const __m256i*)w[i].qs);
    __m512 t=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q,1))),
                             _mm512_loadu_ps(y+i*QK4+16),
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))),
                                           _mm512_loadu_ps(y+i*QK4)));
    a0=_mm512_fmadd_ps(t,_mm512_set1_ps(f16_fast(w[i].d)),a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0,a1));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  for(int i=0;i<nb;i++){
    __m128i ql=_mm_loadu_si128((const __m128i*)w[i].qs);
    __m128i qh=_mm_loadu_si128((const __m128i*)(w[i].qs+16));
    __m256 vd=_mm256_set1_ps(f16_fast(w[i].d));
    const float *yy=y+i*QK4;
    __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh)),_mm256_loadu_ps(yy+16),
                              _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql)),_mm256_loadu_ps(yy+0)));
    __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh,8))),_mm256_loadu_ps(yy+24),
                              _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql,8))),_mm256_loadu_ps(yy+8)));
    a0=_mm256_fmadd_ps(t0,vd,a0);
    a1=_mm256_fmadd_ps(t1,vd,a1);
  }
  return hsum256(_mm256_add_ps(a0,a1));
#else
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(w[i].d); const float *yy=y+i*QK4;
    for(int j=0;j<32;j++) sum += (float)w[i].qs[j]*d*yy[j];
  }
  return sum;
#endif
}
static float dot_f32(const float *restrict w, const float *restrict x, int n) {
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  int i=0;
  for(;i+64<=n;i+=64){
    a0=_mm512_fmadd_ps(_mm512_loadu_ps(w+i+0),_mm512_loadu_ps(x+i+0),a0);
    a1=_mm512_fmadd_ps(_mm512_loadu_ps(w+i+16),_mm512_loadu_ps(x+i+16),a1);
    a2=_mm512_fmadd_ps(_mm512_loadu_ps(w+i+32),_mm512_loadu_ps(x+i+32),a2);
    a3=_mm512_fmadd_ps(_mm512_loadu_ps(w+i+48),_mm512_loadu_ps(x+i+48),a3);
  }
  for(;i<n;i+=16)
    a0=_mm512_fmadd_ps(load_pad16(w,n,i),load_pad16(x,n,i),a0);
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  int i=0;
  for(;i+32<=n;i+=32){
    a0=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+0),_mm256_loadu_ps(x+i+0),a0);
    a1=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+8),_mm256_loadu_ps(x+i+8),a1);
    a2=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+16),_mm256_loadu_ps(x+i+16),a2);
    a3=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+24),_mm256_loadu_ps(x+i+24),a3);
  }
  for(;i+8<=n;i+=8) a0=_mm256_fmadd_ps(_mm256_loadu_ps(w+i),_mm256_loadu_ps(x+i),a0);
  float s=hsum256(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
  for(;i<n;i++) s+=w[i]*x[i];
  return s;
#else
  float s=0; for(int i=0;i<n;i++) s+=w[i]*x[i]; return s;
#endif
}

/* ---- On-the-fly Q8_0 activation quantization + integer dot (CWEN_FAST_INT8=1) ----
   Unsigned weight nibbles/6-bit values (u in [0..15] or [0..63]) x signed int8
   activations (q in [-127..127]) via vpmaddubsw+vpmaddwd (AVX2) or vpdpbusd
   (AVX-512 VNNI). Max pairwise sum is 63*127*2 = 16002 < 32767: zero int16
   overflow, zero sign-flip overhead. Zero-point offset (-8 or -32) is folded
   via precomputed per-block activation sums dsum8 / dsum32_{lo,hi}. */
#if defined(__AVX2__)
static inline int32_t hsum256_epi32(__m256i v) {
  __m128i s=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
  s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0x4E));
  s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0xB1));
  return _mm_cvtsi128_si32(s);
}
static inline __m256i u8_i8_dot32_i32(__m256i u, __m256i q, __m256i ones16) {
#if defined(CWEN_AVX512)
  (void)ones16;
  return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, q);
#else
  return _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), ones16);
#endif
}
static inline __m256i q4_unpack_u8_256(__m128i q128, __m256i m0f) {
  __m256i q2=_mm256_broadcastsi128_si256(q128);
  __m256i hi=_mm256_srli_epi16(q2,4);
  return _mm256_and_si256(_mm256_blend_epi32(q2,hi,0xF0),m0f);
}
static inline void quant_q8_0_blk32_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                         block_q8_act *restrict dst) {
  const __m256 sign=_mm256_set1_ps(-0.0f);
  __m256 a0=_mm256_max_ps(_mm256_andnot_ps(sign,v0),_mm256_andnot_ps(sign,v1));
  __m256 a1=_mm256_max_ps(_mm256_andnot_ps(sign,v2),_mm256_andnot_ps(sign,v3));
  __m256 am=_mm256_max_ps(a0,a1);
  __m128 m4=_mm_max_ps(_mm256_castps256_ps128(am),_mm256_extractf128_ps(am,1));
  m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4));
  m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
  float amax=_mm_cvtss_f32(m4);
  if(amax<=0.0f){
    _mm256_storeu_si256((__m256i*)dst->qs,_mm256_setzero_si256());
    dst->d=0.0f; dst->sum_y=0.0f; dst->dsum8=0.0f;
    return;
  }
  float d=amax*(1.0f/127.0f);
  __m256 vid=_mm256_set1_ps(127.0f/amax);
  __m256i i0=_mm256_cvtps_epi32(_mm256_mul_ps(v0,vid));
  __m256i i1=_mm256_cvtps_epi32(_mm256_mul_ps(v1,vid));
  __m256i i2=_mm256_cvtps_epi32(_mm256_mul_ps(v2,vid));
  __m256i i3=_mm256_cvtps_epi32(_mm256_mul_ps(v3,vid));
  __m256i p0=_mm256_permute4x64_epi64(_mm256_packs_epi32(i0,i1),0xD8);
  __m256i p1=_mm256_permute4x64_epi64(_mm256_packs_epi32(i2,i3),0xD8);
  __m256i b32=_mm256_permute4x64_epi64(_mm256_packs_epi16(p0,p1),0xD8);
  _mm256_storeu_si256((__m256i*)dst->qs,b32);
  int32_t s32=hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(i0,i1),_mm256_add_epi32(i2,i3)));
  dst->d=d;
  dst->sum_y=hsum256(_mm256_add_ps(_mm256_add_ps(v0,v1),_mm256_add_ps(v2,v3)));
  dst->dsum8=-8.0f*d*(float)s32;
}
#endif

static void CWEN_HOT
quant_x_q8_0(const float *restrict src, block_q8_act *restrict dst, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  int record_mask=(dst==Q8act);
  int any_zero=0;
  float thresh=g_act_sparse_thresh;
  if(record_mask){
    int nw=(nb+63)/64;
    for(int w=0;w<nw;w++) Q8act_mask[w]=0;
  }
#if defined(__AVX2__)
  const __m256 sign=_mm256_set1_ps(-0.0f);
  const __m256i z256=_mm256_setzero_si256();
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    __m256 v0=_mm256_loadu_ps(xx+0),  v1=_mm256_loadu_ps(xx+8);
    __m256 v2=_mm256_loadu_ps(xx+16), v3=_mm256_loadu_ps(xx+24);
    __m256 a0=_mm256_max_ps(_mm256_andnot_ps(sign,v0),_mm256_andnot_ps(sign,v1));
    __m256 a1=_mm256_max_ps(_mm256_andnot_ps(sign,v2),_mm256_andnot_ps(sign,v3));
    __m256 am=_mm256_max_ps(a0,a1);
    __m128 m4=_mm_max_ps(_mm256_castps256_ps128(am),_mm256_extractf128_ps(am,1));
    m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4));
    m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
    float amax=_mm_cvtss_f32(m4);
    if(amax<=thresh){
      _mm256_storeu_si256((__m256i*)dst[b].qs,z256);
      dst[b].d=0.0f; dst[b].sum_y=0.0f; dst[b].dsum8=0.0f;
      any_zero=1;
      continue;
    }
    if(record_mask) Q8act_mask[b>>6]|=(1ULL<<(b&63));
    float d=amax*(1.0f/127.0f);
    float id=127.0f/amax;
    __m256 vid=_mm256_set1_ps(id);
    __m256i i0=_mm256_cvtps_epi32(_mm256_mul_ps(v0,vid));
    __m256i i1=_mm256_cvtps_epi32(_mm256_mul_ps(v1,vid));
    __m256i i2=_mm256_cvtps_epi32(_mm256_mul_ps(v2,vid));
    __m256i i3=_mm256_cvtps_epi32(_mm256_mul_ps(v3,vid));
    __m256i p0=_mm256_permute4x64_epi64(_mm256_packs_epi32(i0,i1),0xD8);
    __m256i p1=_mm256_permute4x64_epi64(_mm256_packs_epi32(i2,i3),0xD8);
    __m256i b32=_mm256_permute4x64_epi64(_mm256_packs_epi16(p0,p1),0xD8);
    _mm256_storeu_si256((__m256i*)dst[b].qs,b32);
    int32_t s32=hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(i0,i1),_mm256_add_epi32(i2,i3)));
    dst[b].d=d;
    dst[b].sum_y=hsum256(_mm256_add_ps(_mm256_add_ps(v0,v1),_mm256_add_ps(v2,v3)));
    dst[b].dsum8=-8.0f*d*(float)s32;
  }
#else
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    float amax=0.0f, sy=0.0f;
    for(int j=0;j<QK4;j++){ sy+=xx[j]; float a=fabsf(xx[j]); if(a>amax) amax=a; }
    if(amax<=thresh){
      memset(dst[b].qs,0,32);
      dst[b].d=0.0f; dst[b].sum_y=0.0f; dst[b].dsum8=0.0f;
      any_zero=1;
      continue;
    }
    if(record_mask) Q8act_mask[b>>6]|=(1ULL<<(b&63));
    float d=amax*(1.0f/127.0f);
    float id=127.0f/amax;
    int32_t s32=0;
    for(int j=0;j<QK4;j++){
      int32_t q=(int32_t)lrintf(xx[j]*id);
      if(q>127) q=127; else if(q<-127) q=-127;
      dst[b].qs[j]=(int8_t)q; s32+=q;
    }
    dst[b].d=d;
    dst[b].sum_y=sy;
    dst[b].dsum8=-8.0f*d*(float)s32;
  }
#endif
  if(record_mask) Q8act_sparse=any_zero;
}

static inline void
quant_x_q8_0_blk(const float *restrict X, int xs, block_q8_act *restrict dst, int K, int B) {
  int nb=K/QK4;
  for(int b=0;b<B;b++) quant_x_q8_0(X+(size_t)b*xs, dst+(size_t)b*nb, K);
}

static void CWEN_HOT
quant_x_q8_K(const float *restrict src, block_q8_K *restrict dst, int n) {
  assert(n%QK_K==0);
  int nb=n/QK_K;
#if defined(__AVX2__)
  const __m256 sign=_mm256_set1_ps(-0.0f);
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK_K;
    __m256 am0=_mm256_setzero_ps(), am1=_mm256_setzero_ps();
    __m256 am2=_mm256_setzero_ps(), am3=_mm256_setzero_ps();
    for(int g=0;g<QK_K;g+=32){
      am0=_mm256_max_ps(am0,_mm256_andnot_ps(sign,_mm256_loadu_ps(xx+g+0)));
      am1=_mm256_max_ps(am1,_mm256_andnot_ps(sign,_mm256_loadu_ps(xx+g+8)));
      am2=_mm256_max_ps(am2,_mm256_andnot_ps(sign,_mm256_loadu_ps(xx+g+16)));
      am3=_mm256_max_ps(am3,_mm256_andnot_ps(sign,_mm256_loadu_ps(xx+g+24)));
    }
    __m256 am=_mm256_max_ps(_mm256_max_ps(am0,am1),_mm256_max_ps(am2,am3));
    __m128 m4=_mm_max_ps(_mm256_castps256_ps128(am),_mm256_extractf128_ps(am,1));
    m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4));
    m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
    float amax=_mm_cvtss_f32(m4);
    float d=amax*(1.0f/127.0f);
    float id=(amax>0.0f)?(127.0f/amax):0.0f;
    __m256 vid=_mm256_set1_ps(id);
    dst[b].d=d;
    for(int g=0;g<8;g++){
      const float *xg=xx+g*32;
      __m256i i0=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg+0),vid));
      __m256i i1=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg+8),vid));
      __m256i i2=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg+16),vid));
      __m256i i3=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg+24),vid));
      __m256i p0=_mm256_permute4x64_epi64(_mm256_packs_epi32(i0,i1),0xD8);
      __m256i p1=_mm256_permute4x64_epi64(_mm256_packs_epi32(i2,i3),0xD8);
      __m256i b32=_mm256_permute4x64_epi64(_mm256_packs_epi16(p0,p1),0xD8);
      _mm256_storeu_si256((__m256i*)(dst[b].qs+g*32),b32);
      dst[b].bsums[2*g+0]=(int16_t)hsum256_epi32(_mm256_add_epi32(i0,i1));
      dst[b].bsums[2*g+1]=(int16_t)hsum256_epi32(_mm256_add_epi32(i2,i3));
    }
  }
#else
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK_K;
    float amax=0.0f;
    for(int j=0;j<QK_K;j++){ float a=fabsf(xx[j]); if(a>amax) amax=a; }
    float d=amax*(1.0f/127.0f);
    float id=(amax>0.0f)?(127.0f/amax):0.0f;
    dst[b].d=d;
    for(int g=0;g<16;g++){
      int32_t s=0;
      for(int j=0;j<16;j++){
        int32_t q=(int32_t)lrintf(xx[g*16+j]*id);
        if(q>127) q=127; else if(q<-127) q=-127;
        dst[b].qs[g*16+j]=(int8_t)q; s+=q;
      }
      dst[b].bsums[g]=(int16_t)s;
    }
  }
#endif
}

static inline void
quant_x_q8_K_blk(const float *restrict X, int xs, block_q8_K *restrict dst, int K, int B) {
  int nb=K/QK_K;
  for(int b=0;b<B;b++) quant_x_q8_K(X+(size_t)b*xs, dst+(size_t)b*nb, K);
}

static float CWEN_HOT
dot_q4_0_q8(const block_q4_0 *restrict w, const block_q8_act *restrict qx, int nb) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  float bias=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        float dw=f16_fast(w[i].d);
        __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                           _mm256_set1_ps(dw*qx[i].d),a0);
        bias+=dw*qx[i].dsum8;
      }
    }
    return hsum256(a0)+bias;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb) __builtin_prefetch(w+i+pf,0,0);
    {
      float dw=f16_fast(w[i].d);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(dw*qx[i].d),a0);
      bias+=dw*qx[i].dsum8;
    }
    {
      float dw=f16_fast(w[i+1].d);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i+1].qs),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(dw*qx[i+1].d),a1);
      bias+=dw*qx[i+1].dsum8;
    }
  }
  for(;i<nb;i++){
    float dw=f16_fast(w[i].d);
    __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                       _mm256_set1_ps(dw*qx[i].d),a0);
    bias+=dw*qx[i].dsum8;
  }
  return hsum256(_mm256_add_ps(a0,a1))+bias;
#else
  float sum=0.0f;
  for(int i=0;i<nb;i++){
    if(qx==Q8act && Q8act_sparse && !((Q8act_mask[i>>6]>>(i&63))&1ULL)) continue;
    int32_t s=0;
    for(int j=0;j<16;j++){
      s+=(int32_t)(w[i].qs[j]&0x0f)*(int32_t)qx[i].qs[j];
      s+=(int32_t)(w[i].qs[j]>>4)*(int32_t)qx[i].qs[j+16];
    }
    float dw=f16_fast(w[i].d);
    sum+=dw*(qx[i].d*(float)s+qx[i].dsum8);
  }
  return sum;
#endif
}

static void CWEN_HOT
dot_q4_0_2row_q8(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float bias0=0.0f, bias1=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        float dx=qx[i].d, ds8=qx[i].dsum8;
        float d0=f16_fast(w0[i].d), d1=f16_fast(w1[i].d);
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
        b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
        bias0+=d0*ds8; bias1+=d1*ds8;
      }
    }
    *o0=hsum256(a0)+bias0; *o1=hsum256(b0)+bias1;
    return;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      float dx=qx[i].d, ds8=qx[i].dsum8;
      float d0=f16_fast(w0[i].d), d1=f16_fast(w1[i].d);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      float dx=qx[i+1].d, ds8=qx[i+1].dsum8;
      float d0=f16_fast(w0[i+1].d), d1=f16_fast(w1[i+1].d);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i+1].qs),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i+1].qs),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a1);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b1);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
  }
  for(;i<nb;i++){
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    float dx=qx[i].d, ds8=qx[i].dsum8;
    float d0=f16_fast(w0[i].d), d1=f16_fast(w1[i].d);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
    bias0+=d0*ds8; bias1+=d1*ds8;
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+bias0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+bias1;
#else
  *o0=dot_q4_0_q8(w0,qx,nb); *o1=dot_q4_0_q8(w1,qx,nb);
#endif
}

static void CWEN_HOT
dot_q4_0_4row_q8(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
                 const block_q4_0 *restrict w2, const block_q4_0 *restrict w3,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1,
                 float *restrict o2, float *restrict o3) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  float bias0=0.0f, bias1=0.0f, bias2=0.0f, bias3=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        const __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        const float dx=qx[i].d, ds8=qx[i].dsum8;
        const float d0=f16_fast(w0[i].d), d1=f16_fast(w1[i].d);
        const float d2=f16_fast(w2[i].d), d3=f16_fast(w3[i].d);
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
        __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w2[i].qs),m0f);
        __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w3[i].qs),m0f);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
        a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),a1);
        a2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,qv,ones16)),_mm256_set1_ps(d2*dx),a2);
        a3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,qv,ones16)),_mm256_set1_ps(d3*dx),a3);
        bias0+=d0*ds8; bias1+=d1*ds8; bias2+=d2*ds8; bias3+=d3*ds8;
      }
    }
    *o0=hsum256(a0)+bias0; *o1=hsum256(a1)+bias1;
    *o2=hsum256(a2)+bias2; *o3=hsum256(a3)+bias3;
    return;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){
      __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0);
      __builtin_prefetch(w2+i+pf,0,0); __builtin_prefetch(w3+i+pf,0,0);
    }
    const __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    const float dx=qx[i].d, ds8=qx[i].dsum8;
    const float d0=f16_fast(w0[i].d), d1=f16_fast(w1[i].d);
    const float d2=f16_fast(w2[i].d), d3=f16_fast(w3[i].d);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
    __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w2[i].qs),m0f);
    __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w3[i].qs),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
    a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),a1);
    a2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,qv,ones16)),_mm256_set1_ps(d2*dx),a2);
    a3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,qv,ones16)),_mm256_set1_ps(d3*dx),a3);
    bias0+=d0*ds8; bias1+=d1*ds8; bias2+=d2*ds8; bias3+=d3*ds8;
  }
  *o0=hsum256(a0)+bias0; *o1=hsum256(a1)+bias1;
  *o2=hsum256(a2)+bias2; *o3=hsum256(a3)+bias3;
#else
  *o0=dot_q4_0_q8(w0,qx,nb); *o1=dot_q4_0_q8(w1,qx,nb);
  *o2=dot_q4_0_q8(w2,qx,nb); *o3=dot_q4_0_q8(w3,qx,nb);
#endif
}

static float CWEN_HOT
dot_q4_0rs_q8(const uint8_t *restrict qs, const uint16_t *restrict sc,
              const block_q8_act *restrict qx, int nb) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  float bias=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        float dw=f16_fast(sc[i]);
        __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m0f);
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                           _mm256_set1_ps(dw*qx[i].d),a0);
        bias+=dw*qx[i].dsum8;
      }
    }
    return hsum256(a0)+bias;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(qs+(size_t)(i+pf)*16,0,0); __builtin_prefetch(sc+i+pf,0,0); }
    {
      float dw=f16_fast(sc[i]);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(dw*qx[i].d),a0);
      bias+=dw*qx[i].dsum8;
    }
    {
      float dw=f16_fast(sc[i+1]);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs+(size_t)(i+1)*16)),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(dw*qx[i+1].d),a1);
      bias+=dw*qx[i+1].dsum8;
    }
  }
  for(;i<nb;i++){
    float dw=f16_fast(sc[i]);
    __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs+(size_t)i*16)),m0f);
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                       _mm256_set1_ps(dw*qx[i].d),a0);
    bias+=dw*qx[i].dsum8;
  }
  return hsum256(_mm256_add_ps(a0,a1))+bias;
#else
  float sum=0.0f;
  for(int i=0;i<nb;i++){
    if(qx==Q8act && Q8act_sparse && !((Q8act_mask[i>>6]>>(i&63))&1ULL)) continue;
    const uint8_t *q=qs+(size_t)i*16;
    int32_t s=0;
    for(int j=0;j<16;j++){
      s+=(int32_t)(q[j]&0x0f)*(int32_t)qx[i].qs[j];
      s+=(int32_t)(q[j]>>4)*(int32_t)qx[i].qs[j+16];
    }
    float dw=f16_fast(sc[i]);
    sum+=dw*(qx[i].d*(float)s+qx[i].dsum8);
  }
  return sum;
#endif
}

static void CWEN_HOT
dot_q4_0rs_2row_q8(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                   const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float bias0=0.0f, bias1=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        float dx=qx[i].d, ds8=qx[i].dsum8;
        float d0=f16_fast(sc0[i]), d1=f16_fast(sc1[i]);
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m0f);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m0f);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
        b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
        bias0+=d0*ds8; bias1+=d1*ds8;
      }
    }
    *o0=hsum256(a0)+bias0; *o1=hsum256(b0)+bias1;
    return;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){
      __builtin_prefetch(qs0+(size_t)(i+pf)*16,0,0);
      __builtin_prefetch(qs1+(size_t)(i+pf)*16,0,0);
    }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      float dx=qx[i].d, ds8=qx[i].dsum8;
      float d0=f16_fast(sc0[i]), d1=f16_fast(sc1[i]);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      float dx=qx[i+1].d, ds8=qx[i+1].dsum8;
      float d0=f16_fast(sc0[i+1]), d1=f16_fast(sc1[i+1]);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs0+(size_t)(i+1)*16)),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs1+(size_t)(i+1)*16)),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a1);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b1);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
  }
  for(;i<nb;i++){
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    float dx=qx[i].d, ds8=qx[i].dsum8;
    float d0=f16_fast(sc0[i]), d1=f16_fast(sc1[i]);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*16)),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*16)),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
    bias0+=d0*ds8; bias1+=d1*ds8;
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+bias0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+bias1;
#else
  *o0=dot_q4_0rs_q8(qs0,sc0,qx,nb); *o1=dot_q4_0rs_q8(qs1,sc1,qx,nb);
#endif
}

static void CWEN_HOT
dot_q4_0rsi_2mat_q8(const uint8_t *restrict qsab, const uint16_t *restrict scab,
                    const block_q8_act *restrict qx, int nb,
                    float *restrict oa, float *restrict ob) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float biasa=0.0f, biasb=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  int i=0;
  for(;i+1<nb;i+=2){
    const uint8_t *q0=qsab+(size_t)i*32;
    float sc4[4];
    _mm_storeu_ps(sc4,f16x4_to_f32x4(scab+2*i));
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      float dx=qx[i].d, ds8=qx[i].dsum8;
      float da=sc4[0], db=sc4[1];
      __m256i ua=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
      __m256i ub=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ua,qv,ones16)),_mm256_set1_ps(da*dx),a0);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ub,qv,ones16)),_mm256_set1_ps(db*dx),b0);
      biasa+=da*ds8; biasb+=db*ds8;
    }
    q0+=32;
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      float dx=qx[i+1].d, ds8=qx[i+1].dsum8;
      float da=sc4[2], db=sc4[3];
      __m256i ua=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
      __m256i ub=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ua,qv,ones16)),_mm256_set1_ps(da*dx),a1);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ub,qv,ones16)),_mm256_set1_ps(db*dx),b1);
      biasa+=da*ds8; biasb+=db*ds8;
    }
  }
  for(;i<nb;i++){
    const uint8_t *q0=qsab+(size_t)i*32;
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    float dx=qx[i].d, ds8=qx[i].dsum8;
    float da=f16_fast(scab[2*i]), db=f16_fast(scab[2*i+1]);
    __m256i ua=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
    __m256i ub=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ua,qv,ones16)),_mm256_set1_ps(da*dx),a0);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(ub,qv,ones16)),_mm256_set1_ps(db*dx),b0);
    biasa+=da*ds8; biasb+=db*ds8;
  }
  *oa=hsum256(_mm256_add_ps(a0,a1))+biasa;
  *ob=hsum256(_mm256_add_ps(b0,b1))+biasb;
#else
  float sa=0.0f, sb=0.0f;
  for(int i=0;i<nb;i++){
    const uint8_t *qa=qsab+(size_t)i*32, *qb=qa+16;
    int32_t ia=0, ib=0;
    for(int j=0;j<16;j++){
      ia+=(int32_t)(qa[j]&0x0f)*(int32_t)qx[i].qs[j]+(int32_t)(qa[j]>>4)*(int32_t)qx[i].qs[j+16];
      ib+=(int32_t)(qb[j]&0x0f)*(int32_t)qx[i].qs[j]+(int32_t)(qb[j]>>4)*(int32_t)qx[i].qs[j+16];
    }
    sa+=f16_fast(scab[2*i])*(qx[i].d*(float)ia+qx[i].dsum8);
    sb+=f16_fast(scab[2*i+1])*(qx[i].d*(float)ib+qx[i].dsum8);
  }
  *oa=sa; *ob=sb;
#endif
}

/* 2-row x 2-mat Q4_0RSI int8 kernel: halves qx[i] loads (4 outputs per qx load)
   and packs all 4 bias accumulators into one __m128 register. */
static void CWEN_HOT
dot_q4_0rsi_2mat_2row_q8(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                         const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                         const block_q8_act *restrict qx, int nb,
                         float *restrict oa0, float *restrict ob0,
                         float *restrict oa1, float *restrict ob1) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), b0=_mm256_setzero_ps();
  __m256 a1=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  __m128 vbias=_mm_setzero_ps();
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  int i=0;
  for(;i+1<nb;i+=2){
    __m128 s0=f16x4_to_f32x4(sc0+2*i);
    __m128 s1=f16x4_to_f32x4(sc1+2*i);
    /* Pack [da0, db0, da1, db1] for block i and block i+1 */
    __m128 d_i0=_mm_movelh_ps(s0,s1);
    __m128 d_i1=_mm_movehl_ps(s1,s0);
    {
      const uint8_t *q0=qs0+(size_t)i*32, *q1=qs1+(size_t)i*32;
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      __m256 dm8=bcast_dup128(_mm_mul_ps(d_i0,_mm_set1_ps(qx[i].d)));
      vbias=_mm_fmadd_ps(d_i0,_mm_set1_ps(qx[i].dsum8),vbias);
      __m256i u;
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0x00),a0);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0x55),b0);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q1),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0xaa),a1);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q1+16)),m0f);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0xff),b1);
    }
    {
      const uint8_t *q0=qs0+(size_t)(i+1)*32, *q1=qs1+(size_t)(i+1)*32;
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      __m256 dm8=bcast_dup128(_mm_mul_ps(d_i1,_mm_set1_ps(qx[i+1].d)));
      vbias=_mm_fmadd_ps(d_i1,_mm_set1_ps(qx[i+1].dsum8),vbias);
      __m256i u;
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0x00),a0);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0x55),b0);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q1),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0xaa),a1);
      u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q1+16)),m0f);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_permute_ps(dm8,0xff),b1);
    }
  }
  for(;i<nb;i++){
    const uint8_t *q0=qs0+(size_t)i*32, *q1=qs1+(size_t)i*32;
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    __m128 d_i=_mm_set_ps(f16_fast(sc1[2*i+1]),f16_fast(sc1[2*i]),f16_fast(sc0[2*i+1]),f16_fast(sc0[2*i]));
    __m128 dmul=_mm_mul_ps(d_i,_mm_set1_ps(qx[i].d));
    vbias=_mm_fmadd_ps(d_i,_mm_set1_ps(qx[i].dsum8),vbias);
    __m256i u;
    u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q0),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_broadcastss_ps(dmul),a0);
    u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q0+16)),m0f);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_broadcastss_ps(_mm_permute_ps(dmul,0x55)),b0);
    u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)q1),m0f);
    a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_broadcastss_ps(_mm_permute_ps(dmul,0xaa)),a1);
    u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(q1+16)),m0f);
    b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_broadcastss_ps(_mm_permute_ps(dmul,0xff)),b1);
  }
  float bs[4]; _mm_storeu_ps(bs,vbias);
  *oa0=hsum256(a0)+bs[0]; *ob0=hsum256(b0)+bs[1];
  *oa1=hsum256(a1)+bs[2]; *ob1=hsum256(b1)+bs[3];
#else
  dot_q4_0rsi_2mat_q8(qs0,sc0,qx,nb,oa0,ob0);
  dot_q4_0rsi_2mat_q8(qs1,sc1,qx,nb,oa1,ob1);
#endif
}

static float CWEN_HOT
dot_q4_0rsi_q8(const uint8_t *restrict qsab, const uint16_t *restrict scab,
               int side, const block_q8_act *restrict qx, int nb) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  float bias=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  int i=0;
  for(;i+1<nb;i+=2){
    {
      float dw=f16_fast(scab[2*i+side]);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_set1_ps(dw*qx[i].d),a0);
      bias+=dw*qx[i].dsum8;
    }
    {
      float dw=f16_fast(scab[2*(i+1)+side]);
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab+(size_t)(i+1)*32+(size_t)side*16)),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_set1_ps(dw*qx[i+1].d),a1);
      bias+=dw*qx[i+1].dsum8;
    }
  }
  for(;i<nb;i++){
    float dw=f16_fast(scab[2*i+side]);
    __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab+(size_t)i*32+(size_t)side*16)),m0f);
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),_mm256_set1_ps(dw*qx[i].d),a0);
    bias+=dw*qx[i].dsum8;
  }
  return hsum256(_mm256_add_ps(a0,a1))+bias;
#else
  float s0=0.0f, s1=0.0f;
  dot_q4_0rsi_2mat_q8(qsab,scab,qx,nb,&s0,&s1);
  return side?s1:s0;
#endif
}

static void CWEN_HOT
dot_q4_0rsi_2row_q8(const uint8_t *restrict qsab0, const uint16_t *restrict scab0,
                    const uint8_t *restrict qsab1, const uint16_t *restrict scab1,
                    int side, const block_q8_act *restrict qx, int nb,
                    float *restrict o0, float *restrict o1) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float bias0=0.0f, bias1=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  int i=0;
  for(;i+1<nb;i+=2){
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      float dx=qx[i].d, ds8=qx[i].dsum8;
      float d0=f16_fast(scab0[2*i+side]), d1=f16_fast(scab1[2*i+side]);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab0+(size_t)i*32+(size_t)side*16)),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab1+(size_t)i*32+(size_t)side*16)),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      float dx=qx[i+1].d, ds8=qx[i+1].dsum8;
      float d0=f16_fast(scab0[2*(i+1)+side]), d1=f16_fast(scab1[2*(i+1)+side]);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab0+(size_t)(i+1)*32+(size_t)side*16)),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab1+(size_t)(i+1)*32+(size_t)side*16)),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a1);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b1);
      bias0+=d0*ds8; bias1+=d1*ds8;
    }
  }
  for(;i<nb;i++){
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    float dx=qx[i].d, ds8=qx[i].dsum8;
    float d0=f16_fast(scab0[2*i+side]), d1=f16_fast(scab1[2*i+side]);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab0+(size_t)i*32+(size_t)side*16)),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qsab1+(size_t)i*32+(size_t)side*16)),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),b0);
    bias0+=d0*ds8; bias1+=d1*ds8;
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+bias0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+bias1;
#else
  *o0=dot_q4_0rsi_q8(qsab0,scab0,side,qx,nb);
  *o1=dot_q4_0rsi_q8(qsab1,scab1,side,qx,nb);
#endif
}

static float CWEN_HOT
dot_q4_1_q8(const block_q4_1 *restrict w, const block_q8_act *restrict qx, int nb) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  float ms=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                           _mm256_set1_ps(f16_fast(w[i].d)*qx[i].d),a0);
        ms+=f16_fast(w[i].m)*qx[i].sum_y;
      }
    }
    return hsum256(a0)+ms;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb) __builtin_prefetch(w+i+pf,0,0);
    {
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(f16_fast(w[i].d)*qx[i].d),a0);
      ms+=f16_fast(w[i].m)*qx[i].sum_y;
    }
    {
      __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i+1].qs),m0f);
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                         _mm256_set1_ps(f16_fast(w[i+1].d)*qx[i+1].d),a1);
      ms+=f16_fast(w[i+1].m)*qx[i+1].sum_y;
    }
  }
  for(;i<nb;i++){
    __m256i u=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w[i].qs),m0f);
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u,qv,ones16)),
                       _mm256_set1_ps(f16_fast(w[i].d)*qx[i].d),a0);
    ms+=f16_fast(w[i].m)*qx[i].sum_y;
  }
  return hsum256(_mm256_add_ps(a0,a1))+ms;
#else
  float sum=0.0f;
  for(int i=0;i<nb;i++){
    if(qx==Q8act && Q8act_sparse && !((Q8act_mask[i>>6]>>(i&63))&1ULL)) continue;
    int32_t s=0;
    for(int j=0;j<16;j++){
      s+=(int32_t)(w[i].qs[j]&0x0f)*(int32_t)qx[i].qs[j];
      s+=(int32_t)(w[i].qs[j]>>4)*(int32_t)qx[i].qs[j+16];
    }
    sum+=f16_fast(w[i].d)*qx[i].d*(float)s+f16_fast(w[i].m)*qx[i].sum_y;
  }
  return sum;
#endif
}

static void CWEN_HOT
dot_q4_1_2row_q8(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        float dx=qx[i].d, sy=qx[i].sum_y;
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i].d)*dx),a0);
        b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i].d)*dx),b0);
        ms0+=f16_fast(w0[i].m)*sy; ms1+=f16_fast(w1[i].m)*sy;
      }
    }
    *o0=hsum256(a0)+ms0; *o1=hsum256(b0)+ms1;
    return;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int i=0;
  for(;i+1<nb;i+=2){
    if(i+pf<nb){ __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0); }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
      float dx=qx[i].d, sy=qx[i].sum_y;
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
      a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i].d)*dx),a0);
      b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i].d)*dx),b0);
      ms0+=f16_fast(w0[i].m)*sy; ms1+=f16_fast(w1[i].m)*sy;
    }
    {
      __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i+1].qs);
      float dx=qx[i+1].d, sy=qx[i+1].sum_y;
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i+1].qs),m0f);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i+1].qs),m0f);
      a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i+1].d)*dx),a1);
      b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i+1].d)*dx),b1);
      ms0+=f16_fast(w0[i+1].m)*sy; ms1+=f16_fast(w1[i+1].m)*sy;
    }
  }
  for(;i<nb;i++){
    __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    float dx=qx[i].d, sy=qx[i].sum_y;
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i].d)*dx),a0);
    b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i].d)*dx),b0);
    ms0+=f16_fast(w0[i].m)*sy; ms1+=f16_fast(w1[i].m)*sy;
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+ms0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+ms1;
#else
  *o0=dot_q4_1_q8(w0,qx,nb); *o1=dot_q4_1_q8(w1,qx,nb);
#endif
}

static void CWEN_HOT
dot_q4_1_4row_q8(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const block_q4_1 *restrict w2, const block_q4_1 *restrict w3,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1,
                 float *restrict o2, float *restrict o3) {
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  float ms0=0.0f, ms1=0.0f, ms2=0.0f, ms3=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int i=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        const __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
        const float dx=qx[i].d, sy=qx[i].sum_y;
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
        __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w2[i].qs),m0f);
        __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w3[i].qs),m0f);
        a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i].d)*dx),a0);
        a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i].d)*dx),a1);
        a2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,qv,ones16)),_mm256_set1_ps(f16_fast(w2[i].d)*dx),a2);
        a3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,qv,ones16)),_mm256_set1_ps(f16_fast(w3[i].d)*dx),a3);
        ms0+=f16_fast(w0[i].m)*sy; ms1+=f16_fast(w1[i].m)*sy;
        ms2+=f16_fast(w2[i].m)*sy; ms3+=f16_fast(w3[i].m)*sy;
      }
    }
    *o0=hsum256(a0)+ms0; *o1=hsum256(a1)+ms1;
    *o2=hsum256(a2)+ms2; *o3=hsum256(a3)+ms3;
    return;
  }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){
      __builtin_prefetch(w0+i+pf,0,0); __builtin_prefetch(w1+i+pf,0,0);
      __builtin_prefetch(w2+i+pf,0,0); __builtin_prefetch(w3+i+pf,0,0);
    }
    const __m256i qv=_mm256_loadu_si256((const __m256i*)qx[i].qs);
    const float dx=qx[i].d, sy=qx[i].sum_y;
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w0[i].qs),m0f);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w1[i].qs),m0f);
    __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w2[i].qs),m0f);
    __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)w3[i].qs),m0f);
    a0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(f16_fast(w0[i].d)*dx),a0);
    a1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(f16_fast(w1[i].d)*dx),a1);
    a2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,qv,ones16)),_mm256_set1_ps(f16_fast(w2[i].d)*dx),a2);
    a3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,qv,ones16)),_mm256_set1_ps(f16_fast(w3[i].d)*dx),a3);
    ms0+=f16_fast(w0[i].m)*sy; ms1+=f16_fast(w1[i].m)*sy;
    ms2+=f16_fast(w2[i].m)*sy; ms3+=f16_fast(w3[i].m)*sy;
  }
  *o0=hsum256(a0)+ms0; *o1=hsum256(a1)+ms1;
  *o2=hsum256(a2)+ms2; *o3=hsum256(a3)+ms3;
#else
  *o0=dot_q4_1_q8(w0,qx,nb); *o1=dot_q4_1_q8(w1,qx,nb);
  *o2=dot_q4_1_q8(w2,qx,nb); *o3=dot_q4_1_q8(w3,qx,nb);
#endif
}

#if defined(__AVX2__)
static inline __m256i q5_unpack_lo_u8_256(__m256i l, __m256i qhv, __m256i m0f, __m256i m01) {
  return _mm256_or_si256(_mm256_and_si256(l,m0f),
                         _mm256_slli_epi16(_mm256_and_si256(qhv,m01),4));
}
static inline __m256i q5_unpack_hi_u8_256(__m256i l, __m256i qhv, __m256i m0f, __m256i m02) {
  return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l,4),m0f),
                         _mm256_slli_epi16(_mm256_and_si256(qhv,m02),3));
}
static inline __m256i q5k_q8k_step(__m256i u, __m256i qv, uint8_t sc, __m256i acc) {
#if defined(CWEN_AVX512)
  __m256i dp=_mm256_dpbusd_epi32(_mm256_setzero_si256(),u,qv);
  return _mm256_add_epi32(acc,_mm256_mullo_epi32(dp,_mm256_set1_epi32((int)sc)));
#else
  return _mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(u,qv),_mm256_set1_epi16((short)sc)));
#endif
}
static inline __m256i q6k_q8k_step(__m256i u, __m256i qv, __m256i vsc16, __m256i acc) {
#if defined(CWEN_AVX512)
  __m256i dp=_mm256_dpbusd_epi32(_mm256_setzero_si256(),u,qv);
  __m256i vsc32=_mm256_srai_epi32(_mm256_slli_epi32(vsc16,16),16);
  return _mm256_add_epi32(acc,_mm256_mullo_epi32(dp,vsc32));
#else
  return _mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(u,qv),vsc16));
#endif
}
#endif

static float CWEN_HOT
dot_q5_K_q8k(const block_q5_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv=_mm256_setzero_ps();
  float ms=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d), mn=f16_fast(w[i].dmin), dy=qx[i].d;
    const uint8_t *ql=w[i].qs;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i qhv=_mm256_loadu_si256((const __m256i*)w[i].qh);
    __m256i acc=_mm256_setzero_si256();
    int32_t msum=0;
    __builtin_prefetch(w+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t sc, m;
      __m256i lv=_mm256_loadu_si256((const __m256i*)ql);
      get_scale_min_k4(is+0,w[i].scales,&sc,&m);
      acc=q5k_q8k_step(q5_unpack_lo_u8_256(lv,qhv,m0f,m01),
                       _mm256_loadu_si256((const __m256i*)yq),sc,acc);
      msum+=(int32_t)m*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1]);
      get_scale_min_k4(is+1,w[i].scales,&sc,&m);
      acc=q5k_q8k_step(q5_unpack_hi_u8_256(lv,qhv,m0f,m02),
                       _mm256_loadu_si256((const __m256i*)(yq+32)),sc,acc);
      msum+=(int32_t)m*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
      qhv=_mm256_srli_epi16(qhv,2);
      ql+=32; yq+=64;
    }
    sumv=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),_mm256_set1_ps(d*dy),sumv);
    ms-=mn*dy*(float)msum;
  }
  return hsum256(sumv)+ms;
#else
  float sum=0.0f;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d), mn=f16_fast(w[i].dmin), dy=qx[i].d;
    const uint8_t *ql=w[i].qs, *qh=w[i].qh;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    int32_t isum=0, msum=0;
    uint8_t u1=1, u2=2;
    for(int is=0;is<8;is+=2){
      uint8_t sc, m;
      get_scale_min_k4(is+0,w[i].scales,&sc,&m);
      int32_t s0=0;
      for(int l=0;l<32;l++){
        uint8_t q5=(uint8_t)((ql[l]&0x0f)|((qh[l]&u1)?16:0));
        s0+=(int32_t)q5*(int32_t)yq[l];
      }
      isum+=(int32_t)sc*s0;
      msum+=(int32_t)m*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1]);
      get_scale_min_k4(is+1,w[i].scales,&sc,&m);
      int32_t s1=0;
      for(int l=0;l<32;l++){
        uint8_t q5=(uint8_t)((ql[l]>>4)|((qh[l]&u2)?16:0));
        s1+=(int32_t)q5*(int32_t)yq[32+l];
      }
      isum+=(int32_t)sc*s1;
      msum+=(int32_t)m*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
      ql+=32; yq+=64; u1=(uint8_t)(u1<<2); u2=(uint8_t)(u2<<2);
    }
    sum+=d*dy*(float)isum - mn*dy*(float)msum;
  }
  return sum;
#endif
}

static void CWEN_HOT
dot_q5_K_2row_q8k(const block_q5_K *restrict w0, const block_q5_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  float ms0=0.0f, ms1=0.0f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(w0[i].d), mn0=f16_fast(w0[i].dmin);
    const float d1=f16_fast(w1[i].d), mn1=f16_fast(w1[i].dmin);
    const float dy=qx[i].d;
    const uint8_t *ql0=w0[i].qs, *ql1=w1[i].qs;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i qh0=_mm256_loadu_si256((const __m256i*)w0[i].qh);
    __m256i qh1=_mm256_loadu_si256((const __m256i*)w1[i].qh);
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    int32_t msum0=0, msum1=0;
    __builtin_prefetch(w0+i+1,0,0); __builtin_prefetch(w1+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t s0, m0, s1, m1;
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)yq);
        int32_t bsum32=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
        get_scale_min_k4(is+0,w0[i].scales,&s0,&m0);
        get_scale_min_k4(is+0,w1[i].scales,&s1,&m1);
        acc0=q5k_q8k_step(q5_unpack_lo_u8_256(l0,qh0,m0f,m01),qv,s0,acc0);
        acc1=q5k_q8k_step(q5_unpack_lo_u8_256(l1,qh1,m0f,m01),qv,s1,acc1);
        msum0+=(int32_t)m0*bsum32; msum1+=(int32_t)m1*bsum32;
      }
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)(yq+32));
        int32_t bsum32=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
        get_scale_min_k4(is+1,w0[i].scales,&s0,&m0);
        get_scale_min_k4(is+1,w1[i].scales,&s1,&m1);
        acc0=q5k_q8k_step(q5_unpack_hi_u8_256(l0,qh0,m0f,m02),qv,s0,acc0);
        acc1=q5k_q8k_step(q5_unpack_hi_u8_256(l1,qh1,m0f,m02),qv,s1,acc1);
        msum0+=(int32_t)m0*bsum32; msum1+=(int32_t)m1*bsum32;
      }
      qh0=_mm256_srli_epi16(qh0,2); qh1=_mm256_srli_epi16(qh1,2);
      ql0+=32; ql1+=32; yq+=64;
    }
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(d0*dy),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0;
    ms1-=mn1*dy*(float)msum1;
  }
  *o0=hsum256(sumv0)+ms0;
  *o1=hsum256(sumv1)+ms1;
#else
  *o0=dot_q5_K_q8k(w0,qx,n); *o1=dot_q5_K_q8k(w1,qx,n);
#endif
}

static float CWEN_HOT
dot_q6_K_q8k(const block_q6_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv=_mm256_setzero_ps();
  const __m256i m0f=_mm256_set1_epi8(0x0f), m03=_mm256_set1_epi8(0x03);
  const __m256i shuf01=_mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
  const __m256i shuf23=_mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
  const __m256i shuf45=_mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
  const __m256i shuf67=_mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d)*qx[i].d;
    const uint8_t *ql=w[i].ql, *qh=w[i].qh;
    const int8_t *yq=qx[i].qs;
    __builtin_prefetch(w+i+1,0,0);
    const __m256i sc_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w[i].scales));
    const __m256i bsums=_mm256_loadu_si256((const __m256i*)qx[i].bsums);
    __m256i acc=_mm256_setzero_si256();
    for(int half=0;half<2;half++){
      __m256i sc_h=_mm256_broadcastsi128_si256(half?_mm256_extracti128_si256(sc_all,1):_mm256_castsi256_si128(sc_all));
      __m256i ql0=_mm256_loadu_si256((const __m256i*)ql);
      __m256i ql1=_mm256_loadu_si256((const __m256i*)(ql+32));
      __m256i qhv=_mm256_loadu_si256((const __m256i*)qh);
      __m256i u1=_mm256_or_si256(_mm256_and_si256(ql0,m0f),_mm256_slli_epi16(_mm256_and_si256(qhv,m03),4));
      __m256i u2=_mm256_or_si256(_mm256_and_si256(ql1,m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv,2),m03),4));
      __m256i u3=_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv,4),m03),4));
      __m256i u4=_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv,6),m03),4));
      acc=q6k_q8k_step(u1,_mm256_loadu_si256((const __m256i*)(yq+0)),_mm256_shuffle_epi8(sc_h,shuf01),acc);
      acc=q6k_q8k_step(u2,_mm256_loadu_si256((const __m256i*)(yq+32)),_mm256_shuffle_epi8(sc_h,shuf23),acc);
      acc=q6k_q8k_step(u3,_mm256_loadu_si256((const __m256i*)(yq+64)),_mm256_shuffle_epi8(sc_h,shuf45),acc);
      acc=q6k_q8k_step(u4,_mm256_loadu_si256((const __m256i*)(yq+96)),_mm256_shuffle_epi8(sc_h,shuf67),acc);
      yq+=128; ql+=64; qh+=32;
    }
    acc=_mm256_sub_epi32(acc,_mm256_slli_epi32(_mm256_madd_epi16(sc_all,bsums),5));
    sumv=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),_mm256_set1_ps(d),sumv);
  }
  return hsum256(sumv);
#else
  float sum=0.0f;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d)*qx[i].d;
    const uint8_t *ql=w[i].ql, *qh=w[i].qh; const int8_t *sc=w[i].scales;
    const int8_t *yq=qx[i].qs;
    int32_t isum=0;
    for(int half=0;half<2;half++){
      for(int l=0;l<32;l++){
        int is=l/16;
        int32_t q1=(int32_t)((ql[l]&0xF)|(((qh[l]>>0)&3)<<4))-32;
        int32_t q2=(int32_t)((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32;
        int32_t q3=(int32_t)((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32;
        int32_t q4=(int32_t)((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
        isum+=(int32_t)sc[is+0]*(q1*(int32_t)yq[0+l])
             +(int32_t)sc[is+2]*(q2*(int32_t)yq[32+l])
             +(int32_t)sc[is+4]*(q3*(int32_t)yq[64+l])
             +(int32_t)sc[is+6]*(q4*(int32_t)yq[96+l]);
      }
      yq+=128; ql+=64; qh+=32; sc+=8;
    }
    sum+=d*(float)isum;
  }
  return sum;
#endif
}

static void CWEN_HOT
dot_q6_K_2row_q8k(const block_q6_K *restrict w0, const block_q6_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  const __m256i m0f=_mm256_set1_epi8(0x0f), m03=_mm256_set1_epi8(0x03);
  const __m256i shuf01=_mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
  const __m256i shuf23=_mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
  const __m256i shuf45=_mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
  const __m256i shuf67=_mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float dy=qx[i].d;
    const float d0=f16_fast(w0[i].d)*dy, d1=f16_fast(w1[i].d)*dy;
    const uint8_t *ql0=w0[i].ql, *qh0=w0[i].qh;
    const uint8_t *ql1=w1[i].ql, *qh1=w1[i].qh;
    const int8_t *yq=qx[i].qs;
    __builtin_prefetch(w0+i+1,0,0); __builtin_prefetch(w1+i+1,0,0);
    const __m256i sc0_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w0[i].scales));
    const __m256i sc1_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)w1[i].scales));
    const __m256i bsums=_mm256_loadu_si256((const __m256i*)qx[i].bsums);
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    for(int half=0;half<2;half++){
      __m256i sc0_h=_mm256_broadcastsi128_si256(half?_mm256_extracti128_si256(sc0_all,1):_mm256_castsi256_si128(sc0_all));
      __m256i sc1_h=_mm256_broadcastsi128_si256(half?_mm256_extracti128_si256(sc1_all,1):_mm256_castsi256_si128(sc1_all));
      __m256i q0a=_mm256_loadu_si256((const __m256i*)ql0), q0b=_mm256_loadu_si256((const __m256i*)(ql0+32));
      __m256i h0v=_mm256_loadu_si256((const __m256i*)qh0);
      __m256i q1a=_mm256_loadu_si256((const __m256i*)ql1), q1b=_mm256_loadu_si256((const __m256i*)(ql1+32));
      __m256i h1v=_mm256_loadu_si256((const __m256i*)qh1);
      __m256i qv;
      qv=_mm256_loadu_si256((const __m256i*)(yq+0));
      acc0=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(q0a,m0f),_mm256_slli_epi16(_mm256_and_si256(h0v,m03),4)),qv,_mm256_shuffle_epi8(sc0_h,shuf01),acc0);
      acc1=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(q1a,m0f),_mm256_slli_epi16(_mm256_and_si256(h1v,m03),4)),qv,_mm256_shuffle_epi8(sc1_h,shuf01),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+32));
      acc0=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(q0b,m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,2),m03),4)),qv,_mm256_shuffle_epi8(sc0_h,shuf23),acc0);
      acc1=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(q1b,m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,2),m03),4)),qv,_mm256_shuffle_epi8(sc1_h,shuf23),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+64));
      acc0=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0a,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,4),m03),4)),qv,_mm256_shuffle_epi8(sc0_h,shuf45),acc0);
      acc1=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1a,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,4),m03),4)),qv,_mm256_shuffle_epi8(sc1_h,shuf45),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+96));
      acc0=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0b,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,6),m03),4)),qv,_mm256_shuffle_epi8(sc0_h,shuf67),acc0);
      acc1=q6k_q8k_step(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1b,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,6),m03),4)),qv,_mm256_shuffle_epi8(sc1_h,shuf67),acc1);
      yq+=128; ql0+=64; qh0+=32; ql1+=64; qh1+=32;
    }
    acc0=_mm256_sub_epi32(acc0,_mm256_slli_epi32(_mm256_madd_epi16(sc0_all,bsums),5));
    acc1=_mm256_sub_epi32(acc1,_mm256_slli_epi32(_mm256_madd_epi16(sc1_all,bsums),5));
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(d0),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(d1),sumv1);
  }
  *o0=hsum256(sumv0);
  *o1=hsum256(sumv1);
#else
  *o0=dot_q6_K_q8k(w0,qx,n); *o1=dot_q6_K_q8k(w1,qx,n);
#endif
}

/* ---- CWENR v5 SIMD kernels: single-stream 4-row packed Q4_0R4 (72B) / Q4_1R4 (80B) and pre-unpacked Q6_KRS ---- */

/* Single-row exact FP32 dot on inline 4-row packed Q4_0R4 (fallback for gemv_row). */
static float CWEN_HOT
dot_q4_0r4_row(const block_q4_0r4 *restrict w, int lane, const float *restrict y, int n) {
  int nb=n/QK4;
  float sum=0.f;
  for(int b=0;b<nb;b++)
    sum+=dot_nib16(w[b].qs+(size_t)lane*16u, f16_fast(w[b].d[lane]), y+b*QK4);
  return sum;
}

/* 4-row exact FP32 dot on CWENR v5 Q4_0R4: 1 single contiguous 72B/block stream! */
static void CWEN_HOT
dot_q4_0r4_4row(const block_q4_0r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3) {
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  for(int b=0;b<nb;b++){
    const uint8_t *qb=w[b].qs;
    __m512 yl=_mm512_loadu_ps(y+b*QK4), yh=_mm512_loadu_ps(y+b*QK4+16);
    a0=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4,m8,_mm512_set1_ps(f16_fast(w[b].d[0])),yl,yh,a0);
    a1=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qb+16)),m4,m8,_mm512_set1_ps(f16_fast(w[b].d[1])),yl,yh,a1);
    a2=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qb+32)),m4,m8,_mm512_set1_ps(f16_fast(w[b].d[2])),yl,yh,a2);
    a3=q4_nib_fma_avx512(_mm_loadu_si128((const __m128i*)(qb+48)),m4,m8,_mm512_set1_ps(f16_fast(w[b].d[3])),yl,yh,a3);
  }
  *o0=_mm512_reduce_add_ps(a0); *o1=_mm512_reduce_add_ps(a1);
  *o2=_mm512_reduce_add_ps(a2); *o3=_mm512_reduce_add_ps(a3);
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
  for(int b=0;b<nb;b++){
    const uint8_t *qb=w[b].qs;
    __m128 d4=f16x4_to_f32x4(w[b].d);
    const float *yy=y+b*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4,m8,y0,y1,y2,y3),bcast_f32_0(d4),a0);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+16)),m4,m8,y0,y1,y2,y3),bcast_f32_1(d4),a1);
    a2=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+32)),m4,m8,y0,y1,y2,y3),bcast_f32_2(d4),a2);
    a3=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+48)),m4,m8,y0,y1,y2,y3),bcast_f32_3(d4),a3);
  }
  *o0=hsum256(a0); *o1=hsum256(a1); *o2=hsum256(a2); *o3=hsum256(a3);
#else
  *o0=dot_q4_0r4_row(w,0,y,n); *o1=dot_q4_0r4_row(w,1,y,n);
  *o2=dot_q4_0r4_row(w,2,y,n); *o3=dot_q4_0r4_row(w,3,y,n);
#endif
}

/* 4-row INT8 dot on CWENR v5 Q4_0R4 (single contiguous 72B/block stream + hoisted BlockMask). */
static void CWEN_HOT
dot_q4_0r4_4row_q8(const block_q4_0r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
#if defined(CWEN_AVX512)
  if(!(qx==Q8act && Q8act_sparse) && (nb&1)==0){
    __m512 acc0=_mm512_setzero_ps(), acc1=_mm512_setzero_ps();
    __m512 acc2=_mm512_setzero_ps(), acc3=_mm512_setzero_ps();
    const __m256i m4=_mm256_set1_epi8(0x0f);
    const __m512i z0=_mm512_setzero_si512();
    __m128 sb=_mm_setzero_ps();
    for(int b=0;b<nb;b+=2){
      const uint8_t *qa=w[b].qs, *qb=w[b+1].qs;
      __m128 d4a=f16x4_to_f32x4(w[b].d), d4b=f16x4_to_f32x4(w[b+1].d);
      __m128 dy4a=_mm_mul_ps(d4a,_mm_set1_ps(qx[b].d));
      __m128 dy4b=_mm_mul_ps(d4b,_mm_set1_ps(qx[b+1].d));
      sb=_mm_fmadd_ps(d4a,_mm_set1_ps(qx[b].dsum8),sb);
      sb=_mm_fmadd_ps(d4b,_mm_set1_ps(qx[b+1].dsum8),sb);
      __m512i yv=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)qx[b].qs)),
                                    _mm256_loadu_si256((const __m256i*)qx[b+1].qs),1);
      __m512i u0=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+ 0)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4),1);
      __m512i u1=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+16)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4),1);
      __m512i u2=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+32)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4),1);
      __m512i u3=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+48)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4),1);
      __m512 s0=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_0(dy4a)),bcast_f32_0(dy4b),1);
      __m512 s1=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_1(dy4a)),bcast_f32_1(dy4b),1);
      __m512 s2=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_2(dy4a)),bcast_f32_2(dy4b),1);
      __m512 s3=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_3(dy4a)),bcast_f32_3(dy4b),1);
      acc0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u0,yv)),s0,acc0);
      acc1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u1,yv)),s1,acc1);
      acc2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u2,yv)),s2,acc2);
      acc3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u3,yv)),s3,acc3);
    }
    float sba[4]; _mm_storeu_ps(sba,sb);
    *o0=_mm512_reduce_add_ps(acc0)+sba[0]; *o1=_mm512_reduce_add_ps(acc1)+sba[1];
    *o2=_mm512_reduce_add_ps(acc2)+sba[2]; *o3=_mm512_reduce_add_ps(acc3)+sba[3];
    return;
  }
#endif
#if defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  __m256 acc2=_mm256_setzero_ps(), acc3=_mm256_setzero_ps();
  const __m256i m4=_mm256_set1_epi8(0x0f), ones=_mm256_set1_epi16(1);
  __m128 sb=_mm_setzero_ps();
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int b=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        const uint8_t *qb=w[b].qs;
        __m128 d4=f16x4_to_f32x4(w[b].d);
        __m256 dy8=bcast_dup128(_mm_mul_ps(d4,_mm_set1_ps(qx[b].d)));
        sb=_mm_fmadd_ps(d4,_mm_set1_ps(qx[b].dsum8),sb);
        __m256i yv=_mm256_loadu_si256((const __m256i*)qx[b].qs);
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
        __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
        __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
        acc0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0);
        acc1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1);
        acc2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2);
        acc3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3);
      }
    }
  } else {
    for(int b=0;b<nb;b++){
      const uint8_t *qb=w[b].qs;
      __m128 d4=f16x4_to_f32x4(w[b].d);
      __m256 dy8=bcast_dup128(_mm_mul_ps(d4,_mm_set1_ps(qx[b].d)));
      sb=_mm_fmadd_ps(d4,_mm_set1_ps(qx[b].dsum8),sb);
      __m256i yv=_mm256_loadu_si256((const __m256i*)qx[b].qs);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
      __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
      __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
      acc0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0);
      acc1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1);
      acc2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2);
      acc3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3);
    }
  }
  float sba[4]; _mm_storeu_ps(sba,sb);
  *o0=hsum256(acc0)+sba[0]; *o1=hsum256(acc1)+sba[1];
  *o2=hsum256(acc2)+sba[2]; *o3=hsum256(acc3)+sba[3];
#else
  float s0=0.f, s1=0.f, s2=0.f, s3=0.f;
  for(int b=0;b<nb;b++){
    const int8_t *yq=qx[b].qs; float dy=qx[b].d, ds8=qx[b].dsum8;
    float *oo[4]={&s0,&s1,&s2,&s3};
    for(int r=0;r<4;r++){
      int32_t isum=0; const uint8_t *q=w[b].qs+(size_t)r*16u;
      for(int j=0;j<16;j++) isum+=(int)(q[j]&0xf)*(int)yq[j]+(int)(q[j]>>4)*(int)yq[j+16];
      *oo[r]+=f16_fast(w[b].d[r])*(dy*(float)isum+ds8);
    }
  }
  *o0=s0; *o1=s1; *o2=s2; *o3=s3;
#endif
}

/* Single-row exact FP32 dot on inline 4-row packed Q4_1R4. */
static float CWEN_HOT
dot_q4_1r4_row(const block_q4_1r4 *restrict w, int lane, const float *restrict y, int n) {
  int nb=n/QK4;
  float sum=0.f;
  for(int b=0;b<nb;b++){
    const uint8_t *q=w[b].qs+(size_t)lane*16u;
    float d=f16_fast(w[b].dm[lane*2+0]), m=f16_fast(w[b].dm[lane*2+1]);
    const float *yy=y+b*QK4;
    float s=0.f, sy=0.f;
    for(int j=0;j<16;j++){
      s+=(float)(q[j]&0xf)*yy[j]+(float)(q[j]>>4)*yy[j+16];
      sy+=yy[j]+yy[j+16];
    }
    sum+=d*s+m*sy;
  }
  return sum;
}

/* 4-row exact FP32 dot on CWENR v5 Q4_1R4 (single contiguous 80B/block stream). */
static void CWEN_HOT
dot_q4_1r4_4row(const block_q4_1r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3) {
  int nb=n/QK4;
#if defined(__AVX2__) && defined(__F16C__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), z0=_mm_setzero_si128();
  __m128 mb=_mm_setzero_ps();
  for(int b=0;b<nb;b++){
    const uint8_t *qb=w[b].qs;
    __m256 dm8=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b].dm));
    __m128 dmlo=_mm256_castps256_ps128(dm8), dmhi=_mm256_extractf128_ps(dm8,1);
    __m128 d4=_mm_shuffle_ps(dmlo,dmhi,0x88);
    __m128 m4v=_mm_shuffle_ps(dmlo,dmhi,0xDD);
    const float *yy=y+b*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    float sy=hsum256(_mm256_add_ps(_mm256_add_ps(y0,y1),_mm256_add_ps(y2,y3)));
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4,z0,y0,y1,y2,y3),bcast_f32_0(d4),a0);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+16)),m4,z0,y0,y1,y2,y3),bcast_f32_1(d4),a1);
    a2=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+32)),m4,z0,y0,y1,y2,y3),bcast_f32_2(d4),a2);
    a3=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+48)),m4,z0,y0,y1,y2,y3),bcast_f32_3(d4),a3);
    mb=_mm_fmadd_ps(m4v,_mm_set1_ps(sy),mb);
  }
  float mba[4]; _mm_storeu_ps(mba,mb);
  *o0=hsum256(a0)+mba[0]; *o1=hsum256(a1)+mba[1];
  *o2=hsum256(a2)+mba[2]; *o3=hsum256(a3)+mba[3];
#else
  *o0=dot_q4_1r4_row(w,0,y,n); *o1=dot_q4_1r4_row(w,1,y,n);
  *o2=dot_q4_1r4_row(w,2,y,n); *o3=dot_q4_1r4_row(w,3,y,n);
#endif
}

/* 4-row exact FP32 dot on CWENR v5 Q4_1R4 using precomputed per-block y sums sy_buf. */
static void CWEN_HOT
dot_q4_1r4_4row_sy(const block_q4_1r4 *restrict w, const float *restrict y,
                   const float *restrict sy_buf, int n,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
  int nb=n/QK4;
#if defined(__AVX2__) && defined(__F16C__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  const __m128i m4=_mm_set1_epi8(0x0f), z0=_mm_setzero_si128();
  __m128 mb=_mm_setzero_ps();
  for(int b=0;b<nb;b++){
    const uint8_t *qb=w[b].qs;
    __m256 dm8=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b].dm));
    __m128 dmlo=_mm256_castps256_ps128(dm8), dmhi=_mm256_extractf128_ps(dm8,1);
    __m128 d4=_mm_shuffle_ps(dmlo,dmhi,0x88);
    __m128 m4v=_mm_shuffle_ps(dmlo,dmhi,0xDD);
    const float *yy=y+b*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    a0=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4,z0,y0,y1,y2,y3),bcast_f32_0(d4),a0);
    a1=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+16)),m4,z0,y0,y1,y2,y3),bcast_f32_1(d4),a1);
    a2=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+32)),m4,z0,y0,y1,y2,y3),bcast_f32_2(d4),a2);
    a3=_mm256_fmadd_ps(q4_nib_dot_y4_avx2(_mm_loadu_si128((const __m128i*)(qb+48)),m4,z0,y0,y1,y2,y3),bcast_f32_3(d4),a3);
    mb=_mm_fmadd_ps(m4v,_mm_set1_ps(sy_buf[b]),mb);
  }
  float mba[4]; _mm_storeu_ps(mba,mb);
  *o0=hsum256(a0)+mba[0]; *o1=hsum256(a1)+mba[1];
  *o2=hsum256(a2)+mba[2]; *o3=hsum256(a3)+mba[3];
#else
  (void)sy_buf;
  dot_q4_1r4_4row(w,y,n,o0,o1,o2,o3);
#endif
}

/* 4-row INT8 dot on CWENR v5 Q4_1R4 (single contiguous 80B/block stream + hoisted BlockMask). */
static void CWEN_HOT
dot_q4_1r4_4row_q8(const block_q4_1r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
#if defined(CWEN_AVX512)
  if(!(qx==Q8act && Q8act_sparse) && (nb&1)==0){
    __m512 acc0=_mm512_setzero_ps(), acc1=_mm512_setzero_ps();
    __m512 acc2=_mm512_setzero_ps(), acc3=_mm512_setzero_ps();
    const __m256i m4=_mm256_set1_epi8(0x0f);
    const __m512i z0=_mm512_setzero_si512();
    __m128 mb=_mm_setzero_ps();
    for(int b=0;b<nb;b+=2){
      const uint8_t *qa=w[b].qs, *qb=w[b+1].qs;
      __m256 dm8a=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b].dm));
      __m256 dm8b=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b+1].dm));
      __m128 dmloa=_mm256_castps256_ps128(dm8a), dmhia=_mm256_extractf128_ps(dm8a,1);
      __m128 dmlob=_mm256_castps256_ps128(dm8b), dmhib=_mm256_extractf128_ps(dm8b,1);
      __m128 dy4a=_mm_mul_ps(_mm_shuffle_ps(dmloa,dmhia,0x88),_mm_set1_ps(qx[b].d));
      __m128 dy4b=_mm_mul_ps(_mm_shuffle_ps(dmlob,dmhib,0x88),_mm_set1_ps(qx[b+1].d));
      mb=_mm_fmadd_ps(_mm_shuffle_ps(dmloa,dmhia,0xDD),_mm_set1_ps(qx[b].sum_y),mb);
      mb=_mm_fmadd_ps(_mm_shuffle_ps(dmlob,dmhib,0xDD),_mm_set1_ps(qx[b+1].sum_y),mb);
      __m512i yv=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)qx[b].qs)),
                                    _mm256_loadu_si256((const __m256i*)qx[b+1].qs),1);
      __m512i u0=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+ 0)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4),1);
      __m512i u1=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+16)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4),1);
      __m512i u2=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+32)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4),1);
      __m512i u3=_mm512_inserti64x4(_mm512_castsi256_si512(q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qa+48)),m4)),
                                    q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4),1);
      __m512 s0=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_0(dy4a)),bcast_f32_0(dy4b),1);
      __m512 s1=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_1(dy4a)),bcast_f32_1(dy4b),1);
      __m512 s2=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_2(dy4a)),bcast_f32_2(dy4b),1);
      __m512 s3=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_3(dy4a)),bcast_f32_3(dy4b),1);
      acc0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u0,yv)),s0,acc0);
      acc1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u1,yv)),s1,acc1);
      acc2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u2,yv)),s2,acc2);
      acc3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u3,yv)),s3,acc3);
    }
    float mba[4]; _mm_storeu_ps(mba,mb);
    *o0=_mm512_reduce_add_ps(acc0)+mba[0]; *o1=_mm512_reduce_add_ps(acc1)+mba[1];
    *o2=_mm512_reduce_add_ps(acc2)+mba[2]; *o3=_mm512_reduce_add_ps(acc3)+mba[3];
    return;
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  __m256 acc2=_mm256_setzero_ps(), acc3=_mm256_setzero_ps();
  const __m256i m4=_mm256_set1_epi8(0x0f), ones=_mm256_set1_epi16(1);
  __m128 mb=_mm_setzero_ps();
  if(qx==Q8act && Q8act_sparse){
    int nw=(nb+63)/64;
    for(int wk=0;wk<nw;wk++){
      uint64_t bits=Q8act_mask[wk];
      while(bits){
        int b=(wk<<6)+__builtin_ctzll(bits);
        bits&=bits-1;
        const uint8_t *qb=w[b].qs;
        __m256 dm8=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b].dm));
        __m128 dmlo=_mm256_castps256_ps128(dm8), dmhi=_mm256_extractf128_ps(dm8,1);
        __m256 dy8=bcast_dup128(_mm_mul_ps(_mm_shuffle_ps(dmlo,dmhi,0x88),_mm_set1_ps(qx[b].d)));
        mb=_mm_fmadd_ps(_mm_shuffle_ps(dmlo,dmhi,0xDD),_mm_set1_ps(qx[b].sum_y),mb);
        __m256i yv=_mm256_loadu_si256((const __m256i*)qx[b].qs);
        __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
        __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
        __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
        __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
        acc0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0);
        acc1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1);
        acc2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2);
        acc3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3);
      }
    }
  } else {
    for(int b=0;b<nb;b++){
      const uint8_t *qb=w[b].qs;
      __m256 dm8=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[b].dm));
      __m128 dmlo=_mm256_castps256_ps128(dm8), dmhi=_mm256_extractf128_ps(dm8,1);
      __m256 dy8=bcast_dup128(_mm_mul_ps(_mm_shuffle_ps(dmlo,dmhi,0x88),_mm_set1_ps(qx[b].d)));
      mb=_mm_fmadd_ps(_mm_shuffle_ps(dmlo,dmhi,0xDD),_mm_set1_ps(qx[b].sum_y),mb);
      __m256i yv=_mm256_loadu_si256((const __m256i*)qx[b].qs);
      __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
      __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
      __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
      __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
      acc0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0);
      acc1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1);
      acc2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2);
      acc3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3);
    }
  }
  float mba[4]; _mm_storeu_ps(mba,mb);
  *o0=hsum256(acc0)+mba[0]; *o1=hsum256(acc1)+mba[1];
  *o2=hsum256(acc2)+mba[2]; *o3=hsum256(acc3)+mba[3];
#else
  float s0=0.f, s1=0.f, s2=0.f, s3=0.f;
  for(int b=0;b<nb;b++){
    const int8_t *yq=qx[b].qs; float dy=qx[b].d, sy=qx[b].sum_y;
    float *oo[4]={&s0,&s1,&s2,&s3};
    for(int r=0;r<4;r++){
      int32_t isum=0; const uint8_t *q=w[b].qs+(size_t)r*16u;
      for(int j=0;j<16;j++) isum+=(int)(q[j]&0xf)*(int)yq[j]+(int)(q[j]>>4)*(int)yq[j+16];
      *oo[r]+=f16_fast(w[b].dm[r*2])*dy*(float)isum+f16_fast(w[b].dm[r*2+1])*sy;
    }
  }
  *o0=s0; *o1=s1; *o2=s2; *o3=s3;
#endif
}

#if defined(__AVX2__)
/* Exact signed int8 x int8 -> 8x int32 dot (handles -128 exactly via sign_epi8). */
static inline __m256i i8_i8_dot32_i32(__m256i a, __m256i b, __m256i ones16) {
  __m256i ax=_mm256_sign_epi8(a, a);
  __m256i bx=_mm256_sign_epi8(b, a);
  return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, bx), ones16);
}
#endif

/* Single-row exact FP32 dot on CWENR v5 Q8_0R4 (136B/4-row tile, 0% overhead). */
static float CWEN_HOT
dot_q8_0r4_row(const block_q8_0r4 *restrict w, int lane, const float *restrict y, int n) {
  int nb=n/QK4;
  float sum=0.f;
  for(int b=0;b<nb;b++){
    const int8_t *q=w[b].qs+(size_t)lane*32u;
    float d=f16_fast(w[b].d[lane]);
    const float *yy=y+b*QK4;
    float s=0.f;
    for(int j=0;j<32;j++) s+=(float)q[j]*yy[j];
    sum+=d*s;
  }
  return sum;
}

/* 4-row exact FP32 dot on CWENR v5 Q8_0R4 (single sequential 136B/block stream). */
static void CWEN_HOT
dot_q8_0r4_4row(const block_q8_0r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3) {
#if defined(__AVX2__)
  int nb=n/QK4;
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  for(int b=0;b<nb;b++){
    const int8_t *qb=w[b].qs;
    __m128 d4=f16x4_to_f32x4(w[b].d);
    const float *yy=y+b*QK4;
    __m256 y0=_mm256_loadu_ps(yy+0),  y1=_mm256_loadu_ps(yy+8);
    __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
    for(int r=0;r<4;r++){
      const int8_t *qr=qb+(size_t)r*32u;
      __m128i lo=_mm_loadu_si128((const __m128i*)(qr+0));
      __m128i hi=_mm_loadu_si128((const __m128i*)(qr+16));
      __m256 t=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),y0);
      t=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),y1,t);
      t=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),y2,t);
      t=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),y3,t);
      if(r==0)      a0=_mm256_fmadd_ps(t,bcast_f32_0(d4),a0);
      else if(r==1) a1=_mm256_fmadd_ps(t,bcast_f32_1(d4),a1);
      else if(r==2) a2=_mm256_fmadd_ps(t,bcast_f32_2(d4),a2);
      else          a3=_mm256_fmadd_ps(t,bcast_f32_3(d4),a3);
    }
  }
  *o0=hsum256(a0); *o1=hsum256(a1); *o2=hsum256(a2); *o3=hsum256(a3);
#else
  *o0=dot_q8_0r4_row(w,0,y,n); *o1=dot_q8_0r4_row(w,1,y,n);
  *o2=dot_q8_0r4_row(w,2,y,n); *o3=dot_q8_0r4_row(w,3,y,n);
#endif
}

/* 4-row INT8 dot on CWENR v5 Q8_0R4 (zero bit-unpacking; 512-bit VNNI or AVX2 sign_epi8). */
static void CWEN_HOT
dot_q8_0r4_4row_q8(const block_q8_0r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
#if defined(CWEN_AVX512)
  if(!(qx==Q8act && Q8act_sparse) && (nb&1)==0){
    __m512 acc0=_mm512_setzero_ps(), acc1=_mm512_setzero_ps();
    __m512 acc2=_mm512_setzero_ps(), acc3=_mm512_setzero_ps();
    const __m512i z0=_mm512_setzero_si512(), x80=_mm512_set1_epi8((char)0x80);
    __m128 sb=_mm_setzero_ps();
    for(int b=0;b<nb;b+=2){
      const int8_t *qa=w[b].qs, *qb=w[b+1].qs;
      __m128 d4a=f16x4_to_f32x4(w[b].d), d4b=f16x4_to_f32x4(w[b+1].d);
      __m128 dy4a=_mm_mul_ps(d4a,_mm_set1_ps(qx[b].d));
      __m128 dy4b=_mm_mul_ps(d4b,_mm_set1_ps(qx[b+1].d));
      sb=_mm_fmadd_ps(d4a,_mm_set1_ps(16.0f*qx[b].dsum8),sb);
      sb=_mm_fmadd_ps(d4b,_mm_set1_ps(16.0f*qx[b+1].dsum8),sb);
      __m512i yv=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)qx[b].qs)),
                                    _mm256_loadu_si256((const __m256i*)qx[b+1].qs),1);
      __m512i u0=_mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(qa+ 0))),
                                                     _mm256_loadu_si256((const __m256i*)(qb+ 0)),1),x80);
      __m512i u1=_mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(qa+32))),
                                                     _mm256_loadu_si256((const __m256i*)(qb+32)),1),x80);
      __m512i u2=_mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(qa+64))),
                                                     _mm256_loadu_si256((const __m256i*)(qb+64)),1),x80);
      __m512i u3=_mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(qa+96))),
                                                     _mm256_loadu_si256((const __m256i*)(qb+96)),1),x80);
      __m512 s0=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_0(dy4a)),bcast_f32_0(dy4b),1);
      __m512 s1=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_1(dy4a)),bcast_f32_1(dy4b),1);
      __m512 s2=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_2(dy4a)),bcast_f32_2(dy4b),1);
      __m512 s3=_mm512_insertf32x8(_mm512_castps256_ps512(bcast_f32_3(dy4a)),bcast_f32_3(dy4b),1);
      acc0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u0,yv)),s0,acc0);
      acc1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u1,yv)),s1,acc1);
      acc2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u2,yv)),s2,acc2);
      acc3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0,u3,yv)),s3,acc3);
    }
    float sba[4]; _mm_storeu_ps(sba,sb);
    *o0=_mm512_reduce_add_ps(acc0)+sba[0]; *o1=_mm512_reduce_add_ps(acc1)+sba[1];
    *o2=_mm512_reduce_add_ps(acc2)+sba[2]; *o3=_mm512_reduce_add_ps(acc3)+sba[3];
    return;
  }
#endif
#if defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  __m256 acc2=_mm256_setzero_ps(), acc3=_mm256_setzero_ps();
  const __m256i ones=_mm256_set1_epi16(1);
  for(int b=0;b<nb;b++){
    const int8_t *qb=w[b].qs;
    __m256 dy8=bcast_dup128(_mm_mul_ps(f16x4_to_f32x4(w[b].d),_mm_set1_ps(qx[b].d)));
    __m256i yv=_mm256_loadu_si256((const __m256i*)qx[b].qs);
    acc0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(i8_i8_dot32_i32(_mm256_loadu_si256((const __m256i*)(qb+ 0)),yv,ones)),_mm256_permute_ps(dy8,0x00),acc0);
    acc1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(i8_i8_dot32_i32(_mm256_loadu_si256((const __m256i*)(qb+32)),yv,ones)),_mm256_permute_ps(dy8,0x55),acc1);
    acc2=_mm256_fmadd_ps(_mm256_cvtepi32_ps(i8_i8_dot32_i32(_mm256_loadu_si256((const __m256i*)(qb+64)),yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2);
    acc3=_mm256_fmadd_ps(_mm256_cvtepi32_ps(i8_i8_dot32_i32(_mm256_loadu_si256((const __m256i*)(qb+96)),yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3);
  }
  *o0=hsum256(acc0); *o1=hsum256(acc1); *o2=hsum256(acc2); *o3=hsum256(acc3);
#else
  float s0=0.f, s1=0.f, s2=0.f, s3=0.f;
  for(int b=0;b<nb;b++){
    const int8_t *yq=qx[b].qs; float dy=qx[b].d;
    float *oo[4]={&s0,&s1,&s2,&s3};
    for(int r=0;r<4;r++){
      int32_t isum=0; const int8_t *q=w[b].qs+(size_t)r*32u;
      for(int j=0;j<32;j++) isum+=(int)q[j]*(int)yq[j];
      *oo[r]+=f16_fast(w[b].d[r])*dy*(float)isum;
    }
  }
  *o0=s0; *o1=s1; *o2=s2; *o3=s3;
#endif
}

/* Pre-unpacked CWENR v5 Q6_KRS exact FP32 dot: zero bit-unpacking at runtime! */
static float CWEN_HOT
dot_q6_krs(const uint8_t *restrict qs, const block_q6_krs_sc *restrict sc,
           const float *restrict y, int n) {
  int nb=n/QK_K;
#if defined(__AVX2__)
  __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
  const __m128i c32=_mm_set1_epi8(32);
  for(int i=0;i<nb;i++){
    float d=f16_fast(sc[i].d);
    const uint8_t *q=qs+(size_t)i*QK_K;
    const float *yy=y+(size_t)i*QK_K;
    for(int g=0;g<16;g++){
      __m256 vd=_mm256_set1_ps(d*(float)sc[i].scales[g]);
      __m128i qv=_mm_sub_epi8(_mm_loadu_si128((const __m128i*)(q+g*16)),c32);
      __m256 t0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qv)),_mm256_loadu_ps(yy+g*16));
      __m256 t1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qv,8))),_mm256_loadu_ps(yy+g*16+8));
      acc0=_mm256_fmadd_ps(t0,vd,acc0);
      acc1=_mm256_fmadd_ps(t1,vd,acc1);
    }
  }
  return hsum256(_mm256_add_ps(acc0,acc1));
#else
  float sum=0.f;
  for(int i=0;i<nb;i++){
    float d=f16_fast(sc[i].d);
    const uint8_t *q=qs+(size_t)i*QK_K;
    const float *yy=y+(size_t)i*QK_K;
    for(int g=0;g<16;g++){
      float ds=d*(float)sc[i].scales[g];
      for(int j=0;j<16;j++) sum+=ds*(float)((int)q[g*16+j]-32)*yy[g*16+j];
    }
  }
  return sum;
#endif
}

/* Pre-unpacked CWENR v5 Q6_KRS 2-row exact FP32 dot (halves activation loads). */
static void CWEN_HOT
dot_q6_krs_2row(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                const float *restrict y, int n,
                float *restrict o0, float *restrict o1) {
  int nb=n/QK_K;
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  const __m128i c32=_mm_set1_epi8(32);
  for(int i=0;i<nb;i++){
    float d0=f16_fast(sc0[i].d), d1=f16_fast(sc1[i].d);
    const uint8_t *q0=qs0+(size_t)i*QK_K, *q1=qs1+(size_t)i*QK_K;
    const float *yy=y+(size_t)i*QK_K;
    for(int g=0;g<16;g++){
      __m256 y0=_mm256_loadu_ps(yy+g*16), y1=_mm256_loadu_ps(yy+g*16+8);
      __m128i v0=_mm_sub_epi8(_mm_loadu_si128((const __m128i*)(q0+g*16)),c32);
      __m256 vd0=_mm256_set1_ps(d0*(float)sc0[i].scales[g]);
      a0=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)),y0),vd0,a0);
      a1=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0,8))),y1),vd0,a1);
      __m128i v1=_mm_sub_epi8(_mm_loadu_si128((const __m128i*)(q1+g*16)),c32);
      __m256 vd1=_mm256_set1_ps(d1*(float)sc1[i].scales[g]);
      b0=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)),y0),vd1,b0);
      b1=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1,8))),y1),vd1,b1);
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1));
  *o1=hsum256(_mm256_add_ps(b0,b1));
#else
  *o0=dot_q6_krs(qs0,sc0,y,n); *o1=dot_q6_krs(qs1,sc1,y,n);
#endif
}

/* Pre-unpacked CWENR v5 Q6_KRS 2-row Q8_K integer dot: direct vpmaddubsw/vpdpbusd, ZERO bit-unpacking! */
static void CWEN_HOT
dot_q6_krs_2row_q8k(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                    const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                    const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  int nb=n/QK_K;
#if defined(CWEN_AVX512)
  __m512 sumv0=_mm512_setzero_ps(), sumv1=_mm512_setzero_ps();
  const __m512i z0=_mm512_setzero_si512();
  const __m512i idx0=_mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);
  const __m512i idx1=_mm512_set_epi32(7,7,7,7, 6,6,6,6, 5,5,5,5, 4,4,4,4);
  const __m512i idx2=_mm512_set_epi32(11,11,11,11, 10,10,10,10, 9,9,9,9, 8,8,8,8);
  const __m512i idx3=_mm512_set_epi32(15,15,15,15, 14,14,14,14, 13,13,13,13, 12,12,12,12);
  for(int i=0;i<nb;i++){
    const float d0=f16_fast(sc0[i].d)*qx[i].d;
    const float d1=f16_fast(sc1[i].d)*qx[i].d;
    const __m512i sc0_all=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)sc0[i].scales));
    const __m512i sc1_all=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)sc1[i].scales));
    const __m512i bsums=_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)qx[i].bsums));
    const uint8_t *q0=qs0+(size_t)i*QK_K, *q1=qs1+(size_t)i*QK_K;
    const int8_t *yq=qx[i].qs;
    __m512i qv=_mm512_loadu_si512(yq+0);
    __m512i acc0=_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q0+0),qv),_mm512_permutexvar_epi32(idx0,sc0_all));
    __m512i acc1=_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q1+0),qv),_mm512_permutexvar_epi32(idx0,sc1_all));
    qv=_mm512_loadu_si512(yq+64);
    acc0=_mm512_add_epi32(acc0,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q0+64),qv),_mm512_permutexvar_epi32(idx1,sc0_all)));
    acc1=_mm512_add_epi32(acc1,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q1+64),qv),_mm512_permutexvar_epi32(idx1,sc1_all)));
    qv=_mm512_loadu_si512(yq+128);
    acc0=_mm512_add_epi32(acc0,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q0+128),qv),_mm512_permutexvar_epi32(idx2,sc0_all)));
    acc1=_mm512_add_epi32(acc1,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q1+128),qv),_mm512_permutexvar_epi32(idx2,sc1_all)));
    qv=_mm512_loadu_si512(yq+192);
    acc0=_mm512_add_epi32(acc0,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q0+192),qv),_mm512_permutexvar_epi32(idx3,sc0_all)));
    acc1=_mm512_add_epi32(acc1,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,_mm512_loadu_si512(q1+192),qv),_mm512_permutexvar_epi32(idx3,sc1_all)));
    acc0=_mm512_sub_epi32(acc0,_mm512_slli_epi32(_mm512_mullo_epi32(sc0_all,bsums),5));
    acc1=_mm512_sub_epi32(acc1,_mm512_slli_epi32(_mm512_mullo_epi32(sc1_all,bsums),5));
    sumv0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0),_mm512_set1_ps(d0),sumv0);
    sumv1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1),_mm512_set1_ps(d1),sumv1);
  }
  *o0=_mm512_reduce_add_ps(sumv0);
  *o1=_mm512_reduce_add_ps(sumv1);
#elif defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  const __m256i shuf01=_mm256_set_epi8(
    3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2, 1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0);
  const __m256i shuf23=_mm256_set_epi8(
    7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6, 5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4);
  const __m256i shuf45=_mm256_set_epi8(
    11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10, 9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8);
  const __m256i shuf67=_mm256_set_epi8(
    15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14, 13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12);
  for(int i=0;i<nb;i++){
    const __m256i sc0_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc0[i].scales));
    const __m256i sc1_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc1[i].scales));
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    const uint8_t *q0=qs0+(size_t)i*QK_K, *q1=qs1+(size_t)i*QK_K;
    const int8_t *yq=qx[i].qs;
    for(int half=0;half<2;half++){
      __m256i sc0_h=half?_mm256_permute2x128_si256(sc0_all,sc0_all,0x11):_mm256_permute2x128_si256(sc0_all,sc0_all,0x00);
      __m256i sc1_h=half?_mm256_permute2x128_si256(sc1_all,sc1_all,0x11):_mm256_permute2x128_si256(sc1_all,sc1_all,0x00);
      __m256i qv=_mm256_loadu_si256((const __m256i*)(yq+0));
      acc0=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q0+0)), qv,_mm256_shuffle_epi8(sc0_h,shuf01),acc0);
      acc1=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q1+0)), qv,_mm256_shuffle_epi8(sc1_h,shuf01),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+32));
      acc0=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q0+32)),qv,_mm256_shuffle_epi8(sc0_h,shuf23),acc0);
      acc1=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q1+32)),qv,_mm256_shuffle_epi8(sc1_h,shuf23),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+64));
      acc0=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q0+64)),qv,_mm256_shuffle_epi8(sc0_h,shuf45),acc0);
      acc1=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q1+64)),qv,_mm256_shuffle_epi8(sc1_h,shuf45),acc1);
      qv=_mm256_loadu_si256((const __m256i*)(yq+96));
      acc0=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q0+96)),qv,_mm256_shuffle_epi8(sc0_h,shuf67),acc0);
      acc1=q6k_q8k_step(_mm256_loadu_si256((const __m256i*)(q1+96)),qv,_mm256_shuffle_epi8(sc1_h,shuf67),acc1);
      yq+=128; q0+=128; q1+=128;
    }
    const __m256i bsums=_mm256_loadu_si256((const __m256i*)qx[i].bsums);
    acc0=_mm256_sub_epi32(acc0,_mm256_slli_epi32(_mm256_madd_epi16(sc0_all,bsums),5));
    acc1=_mm256_sub_epi32(acc1,_mm256_slli_epi32(_mm256_madd_epi16(sc1_all,bsums),5));
    const float dy=qx[i].d;
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(f16_fast(sc0[i].d)*dy),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(f16_fast(sc1[i].d)*dy),sumv1);
  }
  *o0=hsum256(sumv0);
  *o1=hsum256(sumv1);
#else
  float s0=0.f, s1=0.f;
  for(int i=0;i<nb;i++){
    float d0=f16_fast(sc0[i].d)*qx[i].d, d1=f16_fast(sc1[i].d)*qx[i].d;
    const uint8_t *q0=qs0+(size_t)i*QK_K, *q1=qs1+(size_t)i*QK_K;
    int32_t a0=0, a1=0;
    for(int g=0;g<16;g++){
      int32_t g0=0, g1=0;
      for(int j=0;j<16;j++){
        g0+=(int)q0[g*16+j]*(int)qx[i].qs[g*16+j];
        g1+=(int)q1[g*16+j]*(int)qx[i].qs[g*16+j];
      }
      a0+=(int)sc0[i].scales[g]*(g0-32*(int)qx[i].bsums[g]);
      a1+=(int)sc1[i].scales[g]*(g1-32*(int)qx[i].bsums[g]);
    }
    s0+=d0*(float)a0; s1+=d1*(float)a1;
  }
  *o0=s0; *o1=s1;
#endif
}

/* ---- Native GGML Q4_K (type 12, Unsloth Dynamic 3.0/3.1 UD-Q4_K_XL) & CWENR v5 Q4_KR2 ---- */

/* Exact FP32 Q4_K dot product (144 B / 256 weights). */
static float CWEN_HOT
dot_q4_K(const block_q4_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
  const __m128i m0f=_mm_set1_epi8(0x0F);
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=x[i].qs;
    const float d=f16_fast(x[i].d), mn=f16_fast(x[i].dmin);
    int is=0;
    for(int j=0;j<QK_K;j+=64){
      uint8_t sc, m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m);
      __m512 vd1=_mm512_set1_ps(d*(float)sc), vm1=_mm512_set1_ps(mn*(float)m);
      get_scale_min_k4(is+1,x[i].scales,&sc,&m);
      __m512 vd2=_mm512_set1_ps(d*(float)sc), vm2=_mm512_set1_ps(mn*(float)m);
      __m128i ql0=_mm_loadu_si128((const __m128i*)ql);
      __m128i ql1=_mm_loadu_si128((const __m128i*)(ql+16));
      __m128i q0l=_mm_and_si128(ql0,m0f), q1l=_mm_and_si128(ql1,m0f);
      __m128i q0h=_mm_and_si128(_mm_srli_epi16(ql0,4),m0f), q1h=_mm_and_si128(_mm_srli_epi16(ql1,4),m0f);
      a0=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0l)),vd1,vm1),_mm512_loadu_ps(yy+0),a0);
      a1=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1l)),vd1,vm1),_mm512_loadu_ps(yy+16),a1);
      a2=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0h)),vd2,vm2),_mm512_loadu_ps(yy+32),a2);
      a3=_mm512_fmadd_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1h)),vd2,vm2),_mm512_loadu_ps(yy+48),a3);
      yy+=64; ql+=32; is+=2;
    }
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
#elif defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
  const __m128i m0f=_mm_set1_epi8(0x0F);
  const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=x[i].qs;
    const float d=f16_fast(x[i].d), mn=f16_fast(x[i].dmin);
    int is=0;
    for(int j=0;j<QK_K;j+=64){
      uint8_t sc, m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m);
      __m256 vd1=_mm256_set1_ps(d*(float)sc), vm1=_mm256_set1_ps(mn*(float)m);
      __m128i ql0=_mm_loadu_si128((const __m128i*)ql);
      __m128i ql1=_mm_loadu_si128((const __m128i*)(ql+16));
      __m128i q0l=_mm_and_si128(ql0,m0f), q1l=_mm_and_si128(ql1,m0f);
      a0=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0l)),vd1,vm1),_mm256_loadu_ps(yy+0),a0);
      a1=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0l,8))),vd1,vm1),_mm256_loadu_ps(yy+8),a1);
      a2=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1l)),vd1,vm1),_mm256_loadu_ps(yy+16),a2);
      a3=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1l,8))),vd1,vm1),_mm256_loadu_ps(yy+24),a3);
      get_scale_min_k4(is+1,x[i].scales,&sc,&m);
      __m256 vd2=_mm256_set1_ps(d*(float)sc), vm2=_mm256_set1_ps(mn*(float)m);
      __m128i q0h=_mm_and_si128(_mm_srli_epi16(ql0,4),m0f), q1h=_mm_and_si128(_mm_srli_epi16(ql1,4),m0f);
      a0=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0h)),vd2,vm2),_mm256_loadu_ps(yy+32),a0);
      a1=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0h,8))),vd2,vm2),_mm256_loadu_ps(yy+40),a1);
      a2=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1h)),vd2,vm2),_mm256_loadu_ps(yy+48),a2);
      a3=_mm256_fmadd_ps(_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1h,8))),vd2,vm2),_mm256_loadu_ps(yy+56),a3);
      yy+=64; ql+=32; is+=2;
    }
  }
  return hsum256(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
#else
  float sum=0.f; const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=x[i].qs;
    float d=f16_fast(x[i].d), mn=f16_fast(x[i].dmin);
    int is=0;
    for(int j=0;j<QK_K;j+=64){
      uint8_t sc, m;
      get_scale_min_k4(is+0,x[i].scales,&sc,&m); float d1=d*(float)sc, m1=mn*(float)m;
      get_scale_min_k4(is+1,x[i].scales,&sc,&m); float d2=d*(float)sc, m2=mn*(float)m;
      for(int l=0;l<32;l++) sum+=(d1*(float)(ql[l]&0xF)-m1)*yy[l];
      for(int l=0;l<32;l++) sum+=(d2*(float)(ql[l]>>4)-m2)*yy[32+l];
      yy+=64; ql+=32; is+=2;
    }
  }
  return sum;
#endif
}

/* 2-row exact FP32 Q4_K dot using precomputed 32-elem activation sums sy[n/32]. */
static void CWEN_HOT
dot_q4_K_2row_sy(const block_q4_K *restrict x0, const block_q4_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float mb0=0.f, mb1=0.f;
  const __m128i m0f=_mm_set1_epi8(0x0F);
  const float *yy=y;
  int sy_idx=0;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    int is=0;
    for(int j=0;j<QK_K;j+=64){
      uint8_t s0, m0, s1, m1;
      __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      {
        __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
        __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
        get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
        get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
        __m128i q0a=_mm_and_si128(l0a,m0f), q0b=_mm_and_si128(l0b,m0f);
        __m128i q1a=_mm_and_si128(l1a,m0f), q1b=_mm_and_si128(l1b,m0f);
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)s0);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)s1);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)m0*s_y; mb1-=mn1*(float)m1*s_y;
      }
      {
        __m256 y0=_mm256_loadu_ps(yy+32), y1=_mm256_loadu_ps(yy+40);
        __m256 y2=_mm256_loadu_ps(yy+48), y3=_mm256_loadu_ps(yy+56);
        get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
        get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
        __m128i q0a=_mm_and_si128(_mm_srli_epi16(l0a,4),m0f), q0b=_mm_and_si128(_mm_srli_epi16(l0b,4),m0f);
        __m128i q1a=_mm_and_si128(_mm_srli_epi16(l1a,4),m0f), q1b=_mm_and_si128(_mm_srli_epi16(l1b,4),m0f);
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)s0);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)s1);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)m0*s_y; mb1-=mn1*(float)m1*s_y;
      }
      yy+=64; ql0+=32; ql1+=32; is+=2;
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+mb0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+mb1;
#else
  (void)sy;
  *o0=dot_q4_K(x0,y,n); *o1=dot_q4_K(x1,y,n);
#endif
}

/* Single-row Q8_K integer dot on native GGML Q4_K. */
static float CWEN_HOT
dot_q4_K_q8k(const block_q4_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv=_mm256_setzero_ps();
  float ms=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d), mn=f16_fast(w[i].dmin), dy=qx[i].d;
    const uint8_t *ql=w[i].qs;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i acc=_mm256_setzero_si256();
    int32_t msum=0;
    for(int is=0;is<8;is+=2){
      uint8_t sc, m;
      __m256i lv=_mm256_loadu_si256((const __m256i*)ql);
      get_scale_min_k4(is+0,w[i].scales,&sc,&m);
      acc=q5k_q8k_step(_mm256_and_si256(lv,m0f),_mm256_loadu_si256((const __m256i*)yq),sc,acc);
      msum+=(int32_t)m*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1]);
      get_scale_min_k4(is+1,w[i].scales,&sc,&m);
      acc=q5k_q8k_step(_mm256_and_si256(_mm256_srli_epi16(lv,4),m0f),_mm256_loadu_si256((const __m256i*)(yq+32)),sc,acc);
      msum+=(int32_t)m*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
      ql+=32; yq+=64;
    }
    sumv=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),_mm256_set1_ps(d*dy),sumv);
    ms-=mn*dy*(float)msum;
  }
  return hsum256(sumv)+ms;
#else
  float sum=0.f;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d=f16_fast(w[i].d), mn=f16_fast(w[i].dmin), dy=qx[i].d;
    const uint8_t *ql=w[i].qs;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    int32_t isum=0, msum=0;
    for(int is=0;is<8;is+=2){
      uint8_t sc, m;
      get_scale_min_k4(is+0,w[i].scales,&sc,&m);
      int32_t s0=0;
      for(int l=0;l<32;l++) s0+=(int32_t)(ql[l]&0x0f)*(int32_t)yq[l];
      isum+=(int32_t)sc*s0;
      msum+=(int32_t)m*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1]);
      get_scale_min_k4(is+1,w[i].scales,&sc,&m);
      int32_t s1=0;
      for(int l=0;l<32;l++) s1+=(int32_t)(ql[l]>>4)*(int32_t)yq[32+l];
      isum+=(int32_t)sc*s1;
      msum+=(int32_t)m*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
      ql+=32; yq+=64;
    }
    sum+=d*dy*(float)isum-mn*dy*(float)msum;
  }
  return sum;
#endif
}

/* 2-row Q8_K integer dot on native GGML Q4_K. */
static void CWEN_HOT
dot_q4_K_2row_q8k(const block_q4_K *restrict w0, const block_q4_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  float ms0=0.f, ms1=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(w0[i].d), mn0=f16_fast(w0[i].dmin);
    const float d1=f16_fast(w1[i].d), mn1=f16_fast(w1[i].dmin);
    const float dy=qx[i].d;
    const uint8_t *ql0=w0[i].qs, *ql1=w1[i].qs;
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    int32_t msum0=0, msum1=0;
    for(int is=0;is<8;is+=2){
      uint8_t s0, m0, s1, m1;
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)yq);
        int32_t bsum32=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
        get_scale_min_k4(is+0,w0[i].scales,&s0,&m0);
        get_scale_min_k4(is+0,w1[i].scales,&s1,&m1);
        acc0=q5k_q8k_step(_mm256_and_si256(l0,m0f),qv,s0,acc0);
        acc1=q5k_q8k_step(_mm256_and_si256(l1,m0f),qv,s1,acc1);
        msum0+=(int32_t)m0*bsum32; msum1+=(int32_t)m1*bsum32;
      }
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)(yq+32));
        int32_t bsum32=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
        get_scale_min_k4(is+1,w0[i].scales,&s0,&m0);
        get_scale_min_k4(is+1,w1[i].scales,&s1,&m1);
        acc0=q5k_q8k_step(_mm256_and_si256(_mm256_srli_epi16(l0,4),m0f),qv,s0,acc0);
        acc1=q5k_q8k_step(_mm256_and_si256(_mm256_srli_epi16(l1,4),m0f),qv,s1,acc1);
        msum0+=(int32_t)m0*bsum32; msum1+=(int32_t)m1*bsum32;
      }
      ql0+=32; ql1+=32; yq+=64;
    }
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(d0*dy),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0; ms1-=mn1*dy*(float)msum1;
  }
  *o0=hsum256(sumv0)+ms0; *o1=hsum256(sumv1)+ms1;
#else
  *o0=dot_q4_K_q8k(w0,qx,n); *o1=dot_q4_K_q8k(w1,qx,n);
#endif
}

/* Single-row exact FP32 fallback on CWENR v5 2-row inline Q4_KR2. */
static float CWEN_HOT
dot_q4_kr2_row(const block_q4_kr2 *restrict w, int lane, const float *restrict y, int n) {
  float sum=0.f; const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=w[i].qs[lane];
    float d=f16_fast(w[i].d[lane]), mn=f16_fast(w[i].dmin[lane]);
    for(int is=0;is<8;is+=2){
      float d1=d*(float)w[i].sc[lane][is+0], m1=mn*(float)w[i].mn[lane][is+0];
      float d2=d*(float)w[i].sc[lane][is+1], m2=mn*(float)w[i].mn[lane][is+1];
      for(int l=0;l<32;l++) sum+=(d1*(float)(ql[l]&0xF)-m1)*yy[l];
      for(int l=0;l<32;l++) sum+=(d2*(float)(ql[l]>>4)-m2)*yy[32+l];
      yy+=64; ql+=32;
    }
  }
  return sum;
}

/* 2-row exact FP32 dot on CWENR v5 Q4_KR2: 1 sequential stream, zero 6-bit scale unpacking. */
static void CWEN_HOT
dot_q4_kr2_2row_sy(const block_q4_kr2 *restrict w, const float *restrict y,
                   const float *restrict sy, int n,
                   float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float mb0=0.f, mb1=0.f;
  const __m128i m0f=_mm_set1_epi8(0x0F);
  const float *yy=y;
  int sy_idx=0;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    for(int is=0;is<8;is+=2){
      __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      {
        __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
        __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
        __m128i q0a=_mm_and_si128(l0a,m0f), q0b=_mm_and_si128(l0b,m0f);
        __m128i q1a=_mm_and_si128(l1a,m0f), q1b=_mm_and_si128(l1b,m0f);
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)w[i].sc[0][is+0]);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)w[i].sc[1][is+0]);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)w[i].mn[0][is+0]*s_y; mb1-=mn1*(float)w[i].mn[1][is+0]*s_y;
      }
      {
        __m256 y0=_mm256_loadu_ps(yy+32), y1=_mm256_loadu_ps(yy+40);
        __m256 y2=_mm256_loadu_ps(yy+48), y3=_mm256_loadu_ps(yy+56);
        __m128i q0a=_mm_and_si128(_mm_srli_epi16(l0a,4),m0f), q0b=_mm_and_si128(_mm_srli_epi16(l0b,4),m0f);
        __m128i q1a=_mm_and_si128(_mm_srli_epi16(l1a,4),m0f), q1b=_mm_and_si128(_mm_srli_epi16(l1b,4),m0f);
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)w[i].sc[0][is+1]);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)w[i].sc[1][is+1]);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)w[i].mn[0][is+1]*s_y; mb1-=mn1*(float)w[i].mn[1][is+1]*s_y;
      }
      yy+=64; ql0+=32; ql1+=32;
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+mb0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+mb1;
#else
  (void)sy;
  *o0=dot_q4_kr2_row(w,0,y,n); *o1=dot_q4_kr2_row(w,1,y,n);
#endif
}

/* 2-row Q8_K integer dot on CWENR v5 Q4_KR2: 1 sequential stream, zero 6-bit scale unpacking. */
static void CWEN_HOT
dot_q4_kr2_2row_q8k(const block_q4_kr2 *restrict w, const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 sumv0=_mm512_setzero_ps(), sumv1=_mm512_setzero_ps();
  float ms0=0.f, ms1=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  const __m512i z0=_mm512_setzero_si512();
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    const float dy=qx[i].d;
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m512i acc0=_mm512_setzero_si512(), acc1=_mm512_setzero_si512();
    int32_t msum0=0, msum1=0;
    for(int is=0;is<8;is+=2){
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      __m512i u0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(l0,m0f)),
                                    _mm256_and_si256(_mm256_srli_epi16(l0,4),m0f),1);
      __m512i u1=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(l1,m0f)),
                                    _mm256_and_si256(_mm256_srli_epi16(l1,4),m0f),1);
      __m512i qv=_mm512_loadu_si512(yq);
      __m512i s0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(w[i].sc[0][is+0])),
                                    _mm256_set1_epi32(w[i].sc[0][is+1]),1);
      __m512i s1=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(w[i].sc[1][is+0])),
                                    _mm256_set1_epi32(w[i].sc[1][is+1]),1);
      acc0=_mm512_add_epi32(acc0,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,u0,qv),s0));
      acc1=_mm512_add_epi32(acc1,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,u1,qv),s1));
      int32_t ba=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
      int32_t bb=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
      msum0+=(int32_t)w[i].mn[0][is+0]*ba+(int32_t)w[i].mn[0][is+1]*bb;
      msum1+=(int32_t)w[i].mn[1][is+0]*ba+(int32_t)w[i].mn[1][is+1]*bb;
      ql0+=32; ql1+=32; yq+=64;
    }
    sumv0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0),_mm512_set1_ps(d0*dy),sumv0);
    sumv1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1),_mm512_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0; ms1-=mn1*dy*(float)msum1;
  }
  *o0=_mm512_reduce_add_ps(sumv0)+ms0; *o1=_mm512_reduce_add_ps(sumv1)+ms1;
#elif defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  float ms0=0.f, ms1=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    const float dy=qx[i].d;
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    int32_t msum0=0, msum1=0;
    for(int is=0;is<8;is+=2){
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)yq);
        int32_t bsum32=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
        acc0=q5k_q8k_step(_mm256_and_si256(l0,m0f),qv,w[i].sc[0][is+0],acc0);
        acc1=q5k_q8k_step(_mm256_and_si256(l1,m0f),qv,w[i].sc[1][is+0],acc1);
        msum0+=(int32_t)w[i].mn[0][is+0]*bsum32;
        msum1+=(int32_t)w[i].mn[1][is+0]*bsum32;
      }
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)(yq+32));
        int32_t bsum32=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
        acc0=q5k_q8k_step(_mm256_and_si256(_mm256_srli_epi16(l0,4),m0f),qv,w[i].sc[0][is+1],acc0);
        acc1=q5k_q8k_step(_mm256_and_si256(_mm256_srli_epi16(l1,4),m0f),qv,w[i].sc[1][is+1],acc1);
        msum0+=(int32_t)w[i].mn[0][is+1]*bsum32;
        msum1+=(int32_t)w[i].mn[1][is+1]*bsum32;
      }
      ql0+=32; ql1+=32; yq+=64;
    }
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(d0*dy),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0; ms1-=mn1*dy*(float)msum1;
  }
  *o0=hsum256(sumv0)+ms0; *o1=hsum256(sumv1)+ms1;
#else
  float s0=0.f, s1=0.f;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float dy=qx[i].d;
    const int16_t *bs=qx[i].bsums;
    float *oo[2]={&s0,&s1};
    for(int r=0;r<2;r++){
      const uint8_t *ql=w[i].qs[r]; const int8_t *yq=qx[i].qs;
      int32_t isum=0, msum=0;
      for(int is=0;is<8;is+=2){
        int32_t a=0, b=0;
        for(int l=0;l<32;l++) a+=(int32_t)(ql[l]&0x0f)*(int32_t)yq[l];
        for(int l=0;l<32;l++) b+=(int32_t)(ql[l]>>4)*(int32_t)yq[32+l];
        isum+=(int32_t)w[i].sc[r][is+0]*a+(int32_t)w[i].sc[r][is+1]*b;
        msum+=(int32_t)w[i].mn[r][is+0]*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1])
             +(int32_t)w[i].mn[r][is+1]*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
        ql+=32; yq+=64;
      }
      *oo[r]+=f16_fast(w[i].d[r])*dy*(float)isum-f16_fast(w[i].dmin[r])*dy*(float)msum;
    }
  }
  *o0=s0; *o1=s1;
#endif
}

/* ---- CWENR v5 Q5_KR2 (48 ssm_out layers + Unsloth Q5_K): 1 sequential stream, zero 6-bit scale unpack ---- */

static float CWEN_HOT
dot_q5_kr2_row(const block_q5_kr2 *restrict w, int lane, const float *restrict y, int n) {
  float sum=0.f; const float *yy=y;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql=w[i].qs[lane], *qh=w[i].qh[lane];
    float d=f16_fast(w[i].d[lane]), mn=f16_fast(w[i].dmin[lane]);
    uint8_t u1=1, u2=2;
    for(int is=0;is<8;is+=2){
      float d1=d*(float)w[i].sc[lane][is+0], m1=mn*(float)w[i].mn[lane][is+0];
      float d2=d*(float)w[i].sc[lane][is+1], m2=mn*(float)w[i].mn[lane][is+1];
      for(int l=0;l<32;l++) sum+=(d1*(float)((ql[l]&0xF)+((qh[l]&u1)?16:0))-m1)*yy[l];
      for(int l=0;l<32;l++) sum+=(d2*(float)((ql[l]>>4)+((qh[l]&u2)?16:0))-m2)*yy[32+l];
      yy+=64; ql+=32; u1=(uint8_t)(u1<<2); u2=(uint8_t)(u2<<2);
    }
  }
  return sum;
}

static void CWEN_HOT
dot_q5_kr2_2row_sy(const block_q5_kr2 *restrict w, const float *restrict y,
                   const float *restrict sy, int n,
                   float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  __m256 b0=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
  float mb0=0.f, mb1=0.f;
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
  const float *yy=y;
  int sy_idx=0;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    __m128i qh0a=_mm_loadu_si128((const __m128i*)w[i].qh[0]), qh0b=_mm_loadu_si128((const __m128i*)(w[i].qh[0]+16));
    __m128i qh1a=_mm_loadu_si128((const __m128i*)w[i].qh[1]), qh1b=_mm_loadu_si128((const __m128i*)(w[i].qh[1]+16));
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    for(int is=0;is<8;is+=2){
      __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      {
        __m256 y0=_mm256_loadu_ps(yy+0), y1=_mm256_loadu_ps(yy+8);
        __m256 y2=_mm256_loadu_ps(yy+16), y3=_mm256_loadu_ps(yy+24);
        __m128i q0a=_mm_or_si128(_mm_and_si128(l0a,m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m01),4));
        __m128i q0b=_mm_or_si128(_mm_and_si128(l0b,m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m01),4));
        __m128i q1a=_mm_or_si128(_mm_and_si128(l1a,m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m01),4));
        __m128i q1b=_mm_or_si128(_mm_and_si128(l1b,m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m01),4));
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)w[i].sc[0][is+0]);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)w[i].sc[1][is+0]);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)w[i].mn[0][is+0]*s_y; mb1-=mn1*(float)w[i].mn[1][is+0]*s_y;
      }
      {
        __m256 y0=_mm256_loadu_ps(yy+32), y1=_mm256_loadu_ps(yy+40);
        __m256 y2=_mm256_loadu_ps(yy+48), y3=_mm256_loadu_ps(yy+56);
        __m128i q0a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m02),3));
        __m128i q0b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m02),3));
        __m128i q1a=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m02),3));
        __m128i q1b=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m02),3));
        __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a,8))),y1));
        __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b,8))),y3));
        __m256 vd0=_mm256_set1_ps(d0*(float)w[i].sc[0][is+1]);
        a0=_mm256_fmadd_ps(t0,vd0,a0); a1=_mm256_fmadd_ps(t1,vd0,a1);
        __m256 u0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)),y0,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a,8))),y1));
        __m256 u1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)),y2,
                                  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b,8))),y3));
        __m256 vd1=_mm256_set1_ps(d1*(float)w[i].sc[1][is+1]);
        b0=_mm256_fmadd_ps(u0,vd1,b0); b1=_mm256_fmadd_ps(u1,vd1,b1);
        float s_y=sy[sy_idx++];
        mb0-=mn0*(float)w[i].mn[0][is+1]*s_y; mb1-=mn1*(float)w[i].mn[1][is+1]*s_y;
      }
      qh0a=_mm_srli_epi16(qh0a,2); qh0b=_mm_srli_epi16(qh0b,2);
      qh1a=_mm_srli_epi16(qh1a,2); qh1b=_mm_srli_epi16(qh1b,2);
      yy+=64; ql0+=32; ql1+=32;
    }
  }
  *o0=hsum256(_mm256_add_ps(a0,a1))+mb0;
  *o1=hsum256(_mm256_add_ps(b0,b1))+mb1;
#else
  (void)sy;
  *o0=dot_q5_kr2_row(w,0,y,n); *o1=dot_q5_kr2_row(w,1,y,n);
#endif
}

static void CWEN_HOT
dot_q5_kr2_2row_q8k(const block_q5_kr2 *restrict w, const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
#if defined(CWEN_AVX512)
  __m512 sumv0=_mm512_setzero_ps(), sumv1=_mm512_setzero_ps();
  float ms0=0.f, ms1=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  const __m512i z0=_mm512_setzero_si512();
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    const float dy=qx[i].d;
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i qh0=_mm256_loadu_si256((const __m256i*)w[i].qh[0]);
    __m256i qh1=_mm256_loadu_si256((const __m256i*)w[i].qh[1]);
    __m512i acc0=_mm512_setzero_si512(), acc1=_mm512_setzero_si512();
    int32_t msum0=0, msum1=0;
    for(int is=0;is<8;is+=2){
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      __m512i u0=_mm512_inserti64x4(_mm512_castsi256_si512(q5_unpack_lo_u8_256(l0,qh0,m0f,m01)),
                                    q5_unpack_hi_u8_256(l0,qh0,m0f,m02),1);
      __m512i u1=_mm512_inserti64x4(_mm512_castsi256_si512(q5_unpack_lo_u8_256(l1,qh1,m0f,m01)),
                                    q5_unpack_hi_u8_256(l1,qh1,m0f,m02),1);
      __m512i qv=_mm512_loadu_si512(yq);
      __m512i s0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(w[i].sc[0][is+0])),
                                    _mm256_set1_epi32(w[i].sc[0][is+1]),1);
      __m512i s1=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(w[i].sc[1][is+0])),
                                    _mm256_set1_epi32(w[i].sc[1][is+1]),1);
      acc0=_mm512_add_epi32(acc0,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,u0,qv),s0));
      acc1=_mm512_add_epi32(acc1,_mm512_mullo_epi32(_mm512_dpbusd_epi32(z0,u1,qv),s1));
      int32_t ba=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
      int32_t bb=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
      msum0+=(int32_t)w[i].mn[0][is+0]*ba+(int32_t)w[i].mn[0][is+1]*bb;
      msum1+=(int32_t)w[i].mn[1][is+0]*ba+(int32_t)w[i].mn[1][is+1]*bb;
      qh0=_mm256_srli_epi16(qh0,2); qh1=_mm256_srli_epi16(qh1,2);
      ql0+=32; ql1+=32; yq+=64;
    }
    sumv0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0),_mm512_set1_ps(d0*dy),sumv0);
    sumv1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1),_mm512_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0; ms1-=mn1*dy*(float)msum1;
  }
  *o0=_mm512_reduce_add_ps(sumv0)+ms0; *o1=_mm512_reduce_add_ps(sumv1)+ms1;
#elif defined(__AVX2__)
  __m256 sumv0=_mm256_setzero_ps(), sumv1=_mm256_setzero_ps();
  float ms0=0.f, ms1=0.f;
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    const int8_t *yq=qx[i].qs;
    const int16_t *bs=qx[i].bsums;
    __m256i qh0=_mm256_loadu_si256((const __m256i*)w[i].qh[0]);
    __m256i qh1=_mm256_loadu_si256((const __m256i*)w[i].qh[1]);
    __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
    int32_t msum0=0, msum1=0;
    for(int is=0;is<8;is+=2){
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)yq);
        int32_t bsum32=(int32_t)bs[2*is+0]+(int32_t)bs[2*is+1];
        acc0=q5k_q8k_step(q5_unpack_lo_u8_256(l0,qh0,m0f,m01),qv,w[i].sc[0][is+0],acc0);
        acc1=q5k_q8k_step(q5_unpack_lo_u8_256(l1,qh1,m0f,m01),qv,w[i].sc[1][is+0],acc1);
        msum0+=(int32_t)w[i].mn[0][is+0]*bsum32; msum1+=(int32_t)w[i].mn[1][is+0]*bsum32;
      }
      {
        __m256i qv=_mm256_loadu_si256((const __m256i*)(yq+32));
        int32_t bsum32=(int32_t)bs[2*is+2]+(int32_t)bs[2*is+3];
        acc0=q5k_q8k_step(q5_unpack_hi_u8_256(l0,qh0,m0f,m02),qv,w[i].sc[0][is+1],acc0);
        acc1=q5k_q8k_step(q5_unpack_hi_u8_256(l1,qh1,m0f,m02),qv,w[i].sc[1][is+1],acc1);
        msum0+=(int32_t)w[i].mn[0][is+1]*bsum32; msum1+=(int32_t)w[i].mn[1][is+1]*bsum32;
      }
      qh0=_mm256_srli_epi16(qh0,2); qh1=_mm256_srli_epi16(qh1,2);
      ql0+=32; ql1+=32; yq+=64;
    }
    const float dy=qx[i].d;
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
    sumv0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0),_mm256_set1_ps(d0*dy),sumv0);
    sumv1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1),_mm256_set1_ps(d1*dy),sumv1);
    ms0-=mn0*dy*(float)msum0; ms1-=mn1*dy*(float)msum1;
  }
  *o0=hsum256(sumv0)+ms0; *o1=hsum256(sumv1)+ms1;
#else
  float s0=0.f, s1=0.f;
  for(int i=0,nb=n/QK_K;i<nb;i++){
    const float dy=qx[i].d;
    const int16_t *bs=qx[i].bsums;
    float *oo[2]={&s0,&s1};
    for(int r=0;r<2;r++){
      const uint8_t *ql=w[i].qs[r], *qh=w[i].qh[r]; const int8_t *yq=qx[i].qs;
      int32_t isum=0, msum=0; uint8_t u1=1, u2=2;
      for(int is=0;is<8;is+=2){
        int32_t a=0, b=0;
        for(int l=0;l<32;l++) a+=(int32_t)((ql[l]&0x0f)|((qh[l]&u1)?16:0))*(int32_t)yq[l];
        for(int l=0;l<32;l++) b+=(int32_t)((ql[l]>>4)|((qh[l]&u2)?16:0))*(int32_t)yq[32+l];
        isum+=(int32_t)w[i].sc[r][is+0]*a+(int32_t)w[i].sc[r][is+1]*b;
        msum+=(int32_t)w[i].mn[r][is+0]*((int32_t)bs[2*is+0]+(int32_t)bs[2*is+1])
             +(int32_t)w[i].mn[r][is+1]*((int32_t)bs[2*is+2]+(int32_t)bs[2*is+3]);
        ql+=32; yq+=64; u1=(uint8_t)(u1<<2); u2=(uint8_t)(u2<<2);
      }
      *oo[r]+=f16_fast(w[i].d[r])*dy*(float)isum-f16_fast(w[i].dmin[r])*dy*(float)msum;
    }
  }
  *o0=s0; *o1=s1;
#endif
}

/* ---- Unpack-once 2-row x B-col Q8_K batched kernels (B <= 8) for Q4_K / Q4_KR2 / Q5_KR2 / Q6_KRS ---- */
#if defined(__AVX2__)
static void CWEN_HOT
dot_q4_K_2row_bcol_q8k(const block_q4_K *restrict w0, const block_q4_K *restrict w1,
                       const block_q8_K *restrict QX, int n,
                       float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  __m256 sv0[8], sv1[8]; float ms0[8], ms1[8];
  for(int b=0;b<bn;b++){ sv0[b]=_mm256_setzero_ps(); sv1[b]=_mm256_setzero_ps(); ms0[b]=0.f; ms1[b]=0.f; }
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  for(int i=0;i<nb;i++){
    const float d0=f16_fast(w0[i].d), mn0=f16_fast(w0[i].dmin);
    const float d1=f16_fast(w1[i].d), mn1=f16_fast(w1[i].dmin);
    __m256i acc0[8], acc1[8]; int32_t msum0[8], msum1[8];
    for(int b=0;b<bn;b++){ acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256(); msum0[b]=0; msum1[b]=0; }
    const uint8_t *ql0=w0[i].qs, *ql1=w1[i].qs;
    for(int is=0;is<8;is+=2){
      uint8_t s0a, m0a, s1a, m1a, s0b, m0b, s1b, m1b;
      get_scale_min_k4(is+0,w0[i].scales,&s0a,&m0a); get_scale_min_k4(is+0,w1[i].scales,&s1a,&m1a);
      get_scale_min_k4(is+1,w0[i].scales,&s0b,&m0b); get_scale_min_k4(is+1,w1[i].scales,&s1b,&m1b);
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0), l1=_mm256_loadu_si256((const __m256i*)ql1);
      __m256i u0a=_mm256_and_si256(l0,m0f), u1a=_mm256_and_si256(l1,m0f);
      __m256i u0b=_mm256_and_si256(_mm256_srli_epi16(l0,4),m0f), u1b=_mm256_and_si256(_mm256_srli_epi16(l1,4),m0f);
      int off=is*32;
      for(int b=0;b<bn;b++){
        const block_q8_K *qb=&QX[(size_t)b*nb+i];
        __m256i qva=_mm256_loadu_si256((const __m256i*)(qb->qs+off));
        __m256i qvb=_mm256_loadu_si256((const __m256i*)(qb->qs+off+32));
        acc0[b]=q5k_q8k_step(u0a,qva,s0a,acc0[b]); acc1[b]=q5k_q8k_step(u1a,qva,s1a,acc1[b]);
        acc0[b]=q5k_q8k_step(u0b,qvb,s0b,acc0[b]); acc1[b]=q5k_q8k_step(u1b,qvb,s1b,acc1[b]);
        int32_t ba=(int32_t)qb->bsums[2*is+0]+(int32_t)qb->bsums[2*is+1];
        int32_t bb=(int32_t)qb->bsums[2*is+2]+(int32_t)qb->bsums[2*is+3];
        msum0[b]+=(int32_t)m0a*ba+(int32_t)m0b*bb;
        msum1[b]+=(int32_t)m1a*ba+(int32_t)m1b*bb;
      }
      ql0+=32; ql1+=32;
    }
    for(int b=0;b<bn;b++){
      float dy=QX[(size_t)b*nb+i].d;
      sv0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0[b]),_mm256_set1_ps(d0*dy),sv0[b]);
      sv1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1[b]),_mm256_set1_ps(d1*dy),sv1[b]);
      ms0[b]-=mn0*dy*(float)msum0[b]; ms1[b]-=mn1*dy*(float)msum1[b];
    }
  }
  for(int b=0;b<bn;b++){
    Y[(size_t)b*ys+0]=hsum256(sv0[b])+ms0[b];
    Y[(size_t)b*ys+1]=hsum256(sv1[b])+ms1[b];
  }
}

static inline __attribute__((always_inline)) void
dot_q4_kr2_2row_bcol_q8k_n(const block_q4_kr2 *restrict w, const block_q8_K *restrict QX,
                           int n, float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  __m256 sv0[4], sv1[4]; float ms0[4], ms1[4];
  for(int b=0;b<bn;b++){ sv0[b]=_mm256_setzero_ps(); sv1[b]=_mm256_setzero_ps(); ms0[b]=0.f; ms1[b]=0.f; }
  const __m256i m0f=_mm256_set1_epi8(0x0f);
  for(int i=0;i<nb;i++){
    __m256i acc0[4], acc1[4]; int32_t msum0[4], msum1[4];
    for(int b=0;b<bn;b++){ acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256(); msum0[b]=0; msum1[b]=0; }
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    for(int is=0;is<8;is+=2){
      uint8_t s0a=w[i].sc[0][is+0], m0a=w[i].mn[0][is+0], s1a=w[i].sc[1][is+0], m1a=w[i].mn[1][is+0];
      uint8_t s0b=w[i].sc[0][is+1], m0b=w[i].mn[0][is+1], s1b=w[i].sc[1][is+1], m1b=w[i].mn[1][is+1];
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0), l1=_mm256_loadu_si256((const __m256i*)ql1);
      __m256i u0a=_mm256_and_si256(l0,m0f), u1a=_mm256_and_si256(l1,m0f);
      int off=is*32;
#pragma GCC unroll 4
      for(int b=0;b<bn;b++){
        const block_q8_K *qb=&QX[(size_t)b*nb+i];
        __m256i qva=_mm256_loadu_si256((const __m256i*)(qb->qs+off));
        acc0[b]=q5k_q8k_step(u0a,qva,s0a,acc0[b]);
        acc1[b]=q5k_q8k_step(u1a,qva,s1a,acc1[b]);
      }
      __m256i u0b=_mm256_and_si256(_mm256_srli_epi16(l0,4),m0f), u1b=_mm256_and_si256(_mm256_srli_epi16(l1,4),m0f);
#pragma GCC unroll 4
      for(int b=0;b<bn;b++){
        const block_q8_K *qb=&QX[(size_t)b*nb+i];
        __m256i qvb=_mm256_loadu_si256((const __m256i*)(qb->qs+off+32));
        acc0[b]=q5k_q8k_step(u0b,qvb,s0b,acc0[b]);
        acc1[b]=q5k_q8k_step(u1b,qvb,s1b,acc1[b]);
        int32_t ba=(int32_t)qb->bsums[2*is+0]+(int32_t)qb->bsums[2*is+1];
        int32_t bb=(int32_t)qb->bsums[2*is+2]+(int32_t)qb->bsums[2*is+3];
        msum0[b]+=(int32_t)m0a*ba+(int32_t)m0b*bb;
        msum1[b]+=(int32_t)m1a*ba+(int32_t)m1b*bb;
      }
      ql0+=32; ql1+=32;
    }
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
#pragma GCC unroll 4
    for(int b=0;b<bn;b++){
      float dy=QX[(size_t)b*nb+i].d;
      sv0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0[b]),_mm256_set1_ps(d0*dy),sv0[b]);
      sv1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1[b]),_mm256_set1_ps(d1*dy),sv1[b]);
      ms0[b]-=mn0*dy*(float)msum0[b]; ms1[b]-=mn1*dy*(float)msum1[b];
    }
  }
  for(int b=0;b<bn;b++){
    Y[(size_t)b*ys+0]=hsum256(sv0[b])+ms0[b];
    Y[(size_t)b*ys+1]=hsum256(sv1[b])+ms1[b];
  }
}

static void CWEN_HOT
dot_q4_kr2_2row_bcol_q8k(const block_q4_kr2 *restrict w, const block_q8_K *restrict QX,
                         int n, float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  for(int b0=0;b0<bn;b0+=4){
    int rem=bn-b0; if(rem>4) rem=4;
    const block_q8_K *qb=QX+(size_t)b0*nb;
    float *yb=Y+(size_t)b0*ys;
    if(rem==4)      dot_q4_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,4);
    else if(rem==3) dot_q4_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,3);
    else if(rem==2) dot_q4_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,2);
    else            dot_q4_kr2_2row_q8k(w,qb,n,yb,yb+1);
  }
}

static inline __attribute__((always_inline)) void
dot_q5_kr2_2row_bcol_q8k_n(const block_q5_kr2 *restrict w, const block_q8_K *restrict QX,
                           int n, float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  __m256 sv0[4], sv1[4]; float ms0[4], ms1[4];
  for(int b=0;b<bn;b++){ sv0[b]=_mm256_setzero_ps(); sv1[b]=_mm256_setzero_ps(); ms0[b]=0.f; ms1[b]=0.f; }
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  for(int i=0;i<nb;i++){
    __m256i acc0[4], acc1[4]; int32_t msum0[4], msum1[4];
    for(int b=0;b<bn;b++){ acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256(); msum0[b]=0; msum1[b]=0; }
    __m256i qh0=_mm256_loadu_si256((const __m256i*)w[i].qh[0]);
    __m256i qh1=_mm256_loadu_si256((const __m256i*)w[i].qh[1]);
    const uint8_t *ql0=w[i].qs[0], *ql1=w[i].qs[1];
    for(int is=0;is<8;is+=2){
      uint8_t s0a=w[i].sc[0][is+0], m0a=w[i].mn[0][is+0], s1a=w[i].sc[1][is+0], m1a=w[i].mn[1][is+0];
      uint8_t s0b=w[i].sc[0][is+1], m0b=w[i].mn[0][is+1], s1b=w[i].sc[1][is+1], m1b=w[i].mn[1][is+1];
      __m256i l0=_mm256_loadu_si256((const __m256i*)ql0), l1=_mm256_loadu_si256((const __m256i*)ql1);
      __m256i u0a=q5_unpack_lo_u8_256(l0,qh0,m0f,m01), u1a=q5_unpack_lo_u8_256(l1,qh1,m0f,m01);
      int off=is*32;
#pragma GCC unroll 4
      for(int b=0;b<bn;b++){
        const block_q8_K *qb=&QX[(size_t)b*nb+i];
        __m256i qva=_mm256_loadu_si256((const __m256i*)(qb->qs+off));
        acc0[b]=q5k_q8k_step(u0a,qva,s0a,acc0[b]);
        acc1[b]=q5k_q8k_step(u1a,qva,s1a,acc1[b]);
      }
      __m256i u0b=q5_unpack_hi_u8_256(l0,qh0,m0f,m02), u1b=q5_unpack_hi_u8_256(l1,qh1,m0f,m02);
#pragma GCC unroll 4
      for(int b=0;b<bn;b++){
        const block_q8_K *qb=&QX[(size_t)b*nb+i];
        __m256i qvb=_mm256_loadu_si256((const __m256i*)(qb->qs+off+32));
        acc0[b]=q5k_q8k_step(u0b,qvb,s0b,acc0[b]);
        acc1[b]=q5k_q8k_step(u1b,qvb,s1b,acc1[b]);
        int32_t ba=(int32_t)qb->bsums[2*is+0]+(int32_t)qb->bsums[2*is+1];
        int32_t bb=(int32_t)qb->bsums[2*is+2]+(int32_t)qb->bsums[2*is+3];
        msum0[b]+=(int32_t)m0a*ba+(int32_t)m0b*bb;
        msum1[b]+=(int32_t)m1a*ba+(int32_t)m1b*bb;
      }
      qh0=_mm256_srli_epi16(qh0,2); qh1=_mm256_srli_epi16(qh1,2);
      ql0+=32; ql1+=32;
    }
    const float d0=f16_fast(w[i].d[0]), mn0=f16_fast(w[i].dmin[0]);
    const float d1=f16_fast(w[i].d[1]), mn1=f16_fast(w[i].dmin[1]);
#pragma GCC unroll 4
    for(int b=0;b<bn;b++){
      float dy=QX[(size_t)b*nb+i].d;
      sv0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0[b]),_mm256_set1_ps(d0*dy),sv0[b]);
      sv1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1[b]),_mm256_set1_ps(d1*dy),sv1[b]);
      ms0[b]-=mn0*dy*(float)msum0[b]; ms1[b]-=mn1*dy*(float)msum1[b];
    }
  }
  for(int b=0;b<bn;b++){
    Y[(size_t)b*ys+0]=hsum256(sv0[b])+ms0[b];
    Y[(size_t)b*ys+1]=hsum256(sv1[b])+ms1[b];
  }
}

static void CWEN_HOT
dot_q5_kr2_2row_bcol_q8k(const block_q5_kr2 *restrict w, const block_q8_K *restrict QX,
                         int n, float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  for(int b0=0;b0<bn;b0+=4){
    int rem=bn-b0; if(rem>4) rem=4;
    const block_q8_K *qb=QX+(size_t)b0*nb;
    float *yb=Y+(size_t)b0*ys;
    if(rem==4)      dot_q5_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,4);
    else if(rem==3) dot_q5_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,3);
    else if(rem==2) dot_q5_kr2_2row_bcol_q8k_n(w,qb,n,yb,ys,2);
    else            dot_q5_kr2_2row_q8k(w,qb,n,yb,yb+1);
  }
}

static inline __attribute__((always_inline)) void
dot_q6_krs_2row_bcol_q8k_n(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                           const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                           const block_q8_K *restrict QX, int n,
                           float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  __m256 sv0[4], sv1[4];
  for(int b=0;b<bn;b++){ sv0[b]=_mm256_setzero_ps(); sv1[b]=_mm256_setzero_ps(); }
  const __m256i shuf[4]={
    _mm256_set_epi8( 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,  1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0),
    _mm256_set_epi8( 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6,  5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4),
    _mm256_set_epi8(11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,  9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8),
    _mm256_set_epi8(15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14, 13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12)
  };
  for(int i=0;i<nb;i++){
    const __m256i sc0_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc0[i].scales));
    const __m256i sc1_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc1[i].scales));
    __m256i acc0[4], acc1[4];
    for(int b=0;b<bn;b++){ acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256(); }
    const uint8_t *q0=qs0+(size_t)i*QK_K, *q1=qs1+(size_t)i*QK_K;
    for(int half=0;half<2;half++){
      __m256i sc0_h=half?_mm256_permute2x128_si256(sc0_all,sc0_all,0x11):_mm256_permute2x128_si256(sc0_all,sc0_all,0x00);
      __m256i sc1_h=half?_mm256_permute2x128_si256(sc1_all,sc1_all,0x11):_mm256_permute2x128_si256(sc1_all,sc1_all,0x00);
      int off=half*128;
      for(int c=0;c<4;c++){
        __m256i s0=_mm256_shuffle_epi8(sc0_h,shuf[c]);
        __m256i s1=_mm256_shuffle_epi8(sc1_h,shuf[c]);
        __m256i w0=_mm256_loadu_si256((const __m256i*)(q0+c*32));
        __m256i w1=_mm256_loadu_si256((const __m256i*)(q1+c*32));
#pragma GCC unroll 4
        for(int b=0;b<bn;b++){
          __m256i qv=_mm256_loadu_si256((const __m256i*)(QX[(size_t)b*nb+i].qs+off+c*32));
          acc0[b]=q6k_q8k_step(w0,qv,s0,acc0[b]);
          acc1[b]=q6k_q8k_step(w1,qv,s1,acc1[b]);
        }
      }
      q0+=128; q1+=128;
    }
    const float d0w=f16_fast(sc0[i].d), d1w=f16_fast(sc1[i].d);
#pragma GCC unroll 4
    for(int b=0;b<bn;b++){
      const block_q8_K *qb=&QX[(size_t)b*nb+i];
      __m256i bsums=_mm256_loadu_si256((const __m256i*)qb->bsums);
      acc0[b]=_mm256_sub_epi32(acc0[b],_mm256_slli_epi32(_mm256_madd_epi16(sc0_all,bsums),5));
      acc1[b]=_mm256_sub_epi32(acc1[b],_mm256_slli_epi32(_mm256_madd_epi16(sc1_all,bsums),5));
      sv0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0[b]),_mm256_set1_ps(d0w*qb->d),sv0[b]);
      sv1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1[b]),_mm256_set1_ps(d1w*qb->d),sv1[b]);
    }
  }
  for(int b=0;b<bn;b++){
    Y[(size_t)b*ys+0]=hsum256(sv0[b]);
    Y[(size_t)b*ys+1]=hsum256(sv1[b]);
  }
}

static void CWEN_HOT
dot_q6_krs_2row_bcol_q8k(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                         const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                         const block_q8_K *restrict QX, int n,
                         float *restrict Y, int ys, int bn) {
  int nb=n/QK_K;
  for(int b0=0;b0<bn;b0+=4){
    int rem=bn-b0; if(rem>4) rem=4;
    const block_q8_K *qb=QX+(size_t)b0*nb;
    float *yb=Y+(size_t)b0*ys;
    if(rem==4)      dot_q6_krs_2row_bcol_q8k_n(qs0,sc0,qs1,sc1,qb,n,yb,ys,4);
    else if(rem==3) dot_q6_krs_2row_bcol_q8k_n(qs0,sc0,qs1,sc1,qb,n,yb,ys,3);
    else if(rem==2) dot_q6_krs_2row_bcol_q8k_n(qs0,sc0,qs1,sc1,qb,n,yb,ys,2);
    else            dot_q6_krs_2row_q8k(qs0,sc0,qs1,sc1,qb,n,yb,yb+1);
  }
}

/* Unpack-once 4-row x B-col INT8 dot on CWENR v5 Q4_0R4 (single contiguous 72B/block stream).
   Bit-exact against B=1 dot_q4_0r4_4row_q8. */
static void CWEN_HOT
dot_q4_0r4_4row_bcol_q8(const block_q4_0r4 *restrict w, const block_q8_act *restrict QX,
                        int nb, float *restrict Y, int ys, int bn) {
  __m256 acc0[8], acc1[8], acc2[8], acc3[8];
  __m128 sb[8];
  for(int b=0;b<bn;b++){
    acc0[b]=_mm256_setzero_ps(); acc1[b]=_mm256_setzero_ps();
    acc2[b]=_mm256_setzero_ps(); acc3[b]=_mm256_setzero_ps();
    sb[b]=_mm_setzero_ps();
  }
  const __m256i m4=_mm256_set1_epi8(0x0f), ones=_mm256_set1_epi16(1);
  for(int k=0;k<nb;k++){
    const uint8_t *qb=w[k].qs;
    __m128 d4=f16x4_to_f32x4(w[k].d);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
    __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
    __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
    for(int b=0;b<bn;b++){
      const block_q8_act *q=&QX[(size_t)b*nb+k];
      __m256 dy8=bcast_dup128(_mm_mul_ps(d4,_mm_set1_ps(q->d)));
      sb[b]=_mm_fmadd_ps(d4,_mm_set1_ps(q->dsum8),sb[b]);
      __m256i yv=_mm256_loadu_si256((const __m256i*)q->qs);
      acc0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0[b]);
      acc1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1[b]);
      acc2[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2[b]);
      acc3[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3[b]);
    }
  }
  for(int b=0;b<bn;b++){
    float sba[4]; _mm_storeu_ps(sba,sb[b]);
    float *yb=Y+(size_t)b*ys;
    yb[0]=hsum256(acc0[b])+sba[0]; yb[1]=hsum256(acc1[b])+sba[1];
    yb[2]=hsum256(acc2[b])+sba[2]; yb[3]=hsum256(acc3[b])+sba[3];
  }
}

#if defined(__F16C__)
/* Unpack-once 4-row x B-col INT8 dot on CWENR v5 Q4_1R4 (single contiguous 80B/block stream).
   Bit-exact against B=1 dot_q4_1r4_4row_q8. */
static void CWEN_HOT
dot_q4_1r4_4row_bcol_q8(const block_q4_1r4 *restrict w, const block_q8_act *restrict QX,
                        int nb, float *restrict Y, int ys, int bn) {
  __m256 acc0[8], acc1[8], acc2[8], acc3[8];
  __m128 mb[8];
  for(int b=0;b<bn;b++){
    acc0[b]=_mm256_setzero_ps(); acc1[b]=_mm256_setzero_ps();
    acc2[b]=_mm256_setzero_ps(); acc3[b]=_mm256_setzero_ps();
    mb[b]=_mm_setzero_ps();
  }
  const __m256i m4=_mm256_set1_epi8(0x0f), ones=_mm256_set1_epi16(1);
  for(int k=0;k<nb;k++){
    const uint8_t *qb=w[k].qs;
    __m256 dm8=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)w[k].dm));
    __m128 dmlo=_mm256_castps256_ps128(dm8), dmhi=_mm256_extractf128_ps(dm8,1);
    __m128 d4=_mm_shuffle_ps(dmlo,dmhi,0x88);
    __m128 m4v=_mm_shuffle_ps(dmlo,dmhi,0xDD);
    __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+ 0)),m4);
    __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+16)),m4);
    __m256i u2=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+32)),m4);
    __m256i u3=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qb+48)),m4);
    for(int b=0;b<bn;b++){
      const block_q8_act *q=&QX[(size_t)b*nb+k];
      __m256 dy8=bcast_dup128(_mm_mul_ps(d4,_mm_set1_ps(q->d)));
      mb[b]=_mm_fmadd_ps(m4v,_mm_set1_ps(q->sum_y),mb[b]);
      __m256i yv=_mm256_loadu_si256((const __m256i*)q->qs);
      acc0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,yv,ones)),_mm256_permute_ps(dy8,0x00),acc0[b]);
      acc1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,yv,ones)),_mm256_permute_ps(dy8,0x55),acc1[b]);
      acc2[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u2,yv,ones)),_mm256_permute_ps(dy8,0xAA),acc2[b]);
      acc3[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u3,yv,ones)),_mm256_permute_ps(dy8,0xFF),acc3[b]);
    }
  }
  for(int b=0;b<bn;b++){
    float mba[4]; _mm_storeu_ps(mba,mb[b]);
    float *yb=Y+(size_t)b*ys;
    yb[0]=hsum256(acc0[b])+mba[0]; yb[1]=hsum256(acc1[b])+mba[1];
    yb[2]=hsum256(acc2[b])+mba[2]; yb[3]=hsum256(acc3[b])+mba[3];
  }
}
#endif /* __F16C__ */

/* Unpack-once 4-row x B-col INT8 dot on CWENR v5 Q8_0R4 (single contiguous 136B/block stream).
   Bit-exact against B=1 dot_q8_0r4_4row_q8. */
static void CWEN_HOT
dot_q8_0r4_4row_bcol_q8(const block_q8_0r4 *restrict w, const block_q8_act *restrict QX,
                        int nb, float *restrict Y, int ys, int bn) {
  __m256 acc0[8], acc1[8], acc2[8], acc3[8];
  for(int b=0;b<bn;b++){
    acc0[b]=_mm256_setzero_ps(); acc1[b]=_mm256_setzero_ps();
    acc2[b]=_mm256_setzero_ps(); acc3[b]=_mm256_setzero_ps();
  }
  const __m256i ones=_mm256_set1_epi16(1);
  for(int k=0;k<nb;k++){
    const int8_t *qb=w[k].qs;
    __m128 d4=f16x4_to_f32x4(w[k].d);
    __m256i w0=_mm256_loadu_si256((const __m256i*)(qb+ 0));
    __m256i w1=_mm256_loadu_si256((const __m256i*)(qb+32));
    __m256i w2=_mm256_loadu_si256((const __m256i*)(qb+64));
    __m256i w3=_mm256_loadu_si256((const __m256i*)(qb+96));
    __m256i a0=_mm256_sign_epi8(w0,w0), a1=_mm256_sign_epi8(w1,w1);
    __m256i a2=_mm256_sign_epi8(w2,w2), a3=_mm256_sign_epi8(w3,w3);
    for(int b=0;b<bn;b++){
      const block_q8_act *q=&QX[(size_t)b*nb+k];
      __m128 dy4=_mm_mul_ps(d4,_mm_set1_ps(q->d));
      __m256i yv=_mm256_loadu_si256((const __m256i*)q->qs);
      acc0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(a0,_mm256_sign_epi8(yv,w0)),ones)),bcast_f32_0(dy4),acc0[b]);
      acc1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(a1,_mm256_sign_epi8(yv,w1)),ones)),bcast_f32_1(dy4),acc1[b]);
      acc2[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(a2,_mm256_sign_epi8(yv,w2)),ones)),bcast_f32_2(dy4),acc2[b]);
      acc3[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(a3,_mm256_sign_epi8(yv,w3)),ones)),bcast_f32_3(dy4),acc3[b]);
    }
  }
  for(int b=0;b<bn;b++){
    float *yb=Y+(size_t)b*ys;
    yb[0]=hsum256(acc0[b]); yb[1]=hsum256(acc1[b]);
    yb[2]=hsum256(acc2[b]); yb[3]=hsum256(acc3[b]);
  }
}
#endif /* __AVX2__ */

/* W is [ne0=K, ne1=M] row-major quant rows; y[M] = W x */
static size_t row_bytes(int type, int ne0) {
  switch(type) {
    case T_F32: return (size_t)ne0*4;
    case T_Q4_0: return (size_t)(ne0/QK4)*sizeof(block_q4_0);
    case T_Q4_0R: return q4r_row_bytes(ne0);
    case T_Q4_0RS: return q4rs_row_qs(ne0); /* qs only; scales side channel */
    case T_Q4_0RSI: return q4rsi_row_qs(ne0); /* interleaved qsA|qsB per block */
    case T_Q4_0R4: return (size_t)(ne0/QK4)*sizeof(block_q4_0); /* 4-row inline: 72B/4 = 18B/blk/row */
    case T_Q4_1: return (size_t)(ne0/QK4)*sizeof(block_q4_1);
    case T_Q4_1R4: return (size_t)(ne0/QK4)*sizeof(block_q4_1); /* 4-row inline: 80B/4 = 20B/blk/row */
    case T_Q8_0: return (size_t)(ne0/QK4)*sizeof(block_q8_0);
    case T_Q8_0R4: return (size_t)(ne0/QK4)*sizeof(block_q8_0); /* 4-row inline: 136B/4 = 34B/blk/row */
    case T_Q8S:  return (size_t)ne0 + (size_t)(ne0/QK4)*2;
    case T_Q4_K: return (size_t)(ne0/QK_K)*sizeof(block_q4_K);
    case T_Q4_KR2: return (size_t)(ne0/QK_K)*(sizeof(block_q4_kr2)/2); /* 2-row inline: 296B/2 = 148B/blk/row */
    case T_Q5_K: return (size_t)(ne0/QK_K)*sizeof(block_q5_K);
    case T_Q5_KR2: return (size_t)(ne0/QK_K)*(sizeof(block_q5_kr2)/2); /* 2-row inline: 360B/2 = 180B/blk/row */
    case T_Q6_K: return (size_t)(ne0/QK_K)*sizeof(block_q6_K);
    case T_Q6_KRS: return (size_t)ne0; /* 256B/superblock pre-unpacked uint8 qs */
    default: return 0; /* unused tensors (e.g. unknown quants) */
  }
}
/* Types the gemv dispatch actually computes. Kept next to row_bytes so the
   three lists (this, row_bytes, gemv/gemv_row switches) cannot drift apart:
   load-time validators accept exactly these. */
static int matmul_type_ok(int ty) {
  switch(ty){
    case T_F32: case T_Q4_0: case T_Q4_1: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K:
    case T_Q4_0R: case T_Q4_0RS: case T_Q4_0RSI:
    case T_Q4_0R4: case T_Q4_1R4: case T_Q6_KRS: case T_Q4_KR2: case T_Q5_KR2: case T_Q8_0R4:
    case T_Q8S: return 1; /* split-Q8 (drafter); Q8SI consumed via df_dual_gemvb */
    default: return 0;
  }
}
/* prefetch control (runtime knobs: CWEN_RESIDENCY, CWEN_PF_T0, CWEN_NO_PF) */
static int g_no_pf;      /* disable weight prefetch entirely */
static int g_pf_t0 = CWEN_IDEA_PF_T0; /* use T0 (all levels) instead of NTA */
static int g_pipe_pf;    /* prefetch next layer's first weights */
static __attribute__((unused)) int g_residency;  /* THP+mlock+prefault memory hygiene */

static inline void cwen_pf_w(const void *p) {
  if(g_no_pf) return;
  if(g_pf_t0) __builtin_prefetch(p,0,3);
  else __builtin_prefetch(p,0,0); /* NTA */
}

/* Row kernel: static inline so fused call sites can be one OMP loop + inlined bodies.
   Globals hold activations; pass only W / x / row index. */
/* split-Q8 dot (drafter): int8 stream contiguous, f16 scale channel beside it.
   Scales pointer comes from the Tensor; row index selects both rows. */
static inline float dot_q8s(const Tensor *restrict W, const float *restrict x,
                            int row) {
  const int K=W->ne0, nb=K/QK4;
  const int8_t *q=(const int8_t*)W->data+(size_t)row*K;
  const uint16_t *sc=(const uint16_t*)W->scales+(size_t)row*nb;
#if defined(__AVX2__)
  __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
  for(int b=0;b<nb;b++){
    const __m128i ql=_mm_loadu_si128((const __m128i*)(q+b*32));
    const __m128i qh=_mm_loadu_si128((const __m128i*)(q+b*32+16));
    const __m256 vd=_mm256_set1_ps(f16_fast(sc[b]));
    const float *xx=x+b*32;
    __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh)),_mm256_loadu_ps(xx+16),
                              _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql)),_mm256_loadu_ps(xx+0)));
    __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh,8))),_mm256_loadu_ps(xx+24),
                              _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql,8))),_mm256_loadu_ps(xx+8)));
    a0=_mm256_fmadd_ps(t0,vd,a0);
    a1=_mm256_fmadd_ps(t1,vd,a1);
  }
  return hsum256(_mm256_add_ps(a0,a1));
#else
  float s=0;
  for(int b=0;b<nb;b++){
    float d=f16_fast(sc[b]); const float *xx=x+b*32;
    for(int j=0;j<32;j++) s+=(float)q[b*32+j]*d*xx[j];
  }
  return s;
#endif
}
static inline float gemv_row(const Tensor *W, const float *x, int i) {
  /* an unknown type here would return 0.f and poison downstream activations
     silently; load-time validators accept exactly matmul_type_ok's set */
  assert(matmul_type_ok(W->type));
  size_t rb=row_bytes(W->type,W->ne0);
  const void *row=(const char*)W->data+(size_t)i*rb;
  int K=W->ne0;
  switch(W->type){
    case T_Q4_0RS: {
      int nb=(int)q4r_nb(K);
      return dot_q4_0rs((const uint8_t*)row, (const uint16_t*)W->scales+(size_t)i*nb, x, K);
    }
    case T_Q4_0RSI: {
      int nb=(int)q4r_nb(K);
      return dot_q4_0rsi((const uint8_t*)row, (const uint16_t*)W->scales+(size_t)i*(nb*2),
                         W->pair_side, x, K);
    }
    case T_Q4_0R4: {
      int nb=(int)q4r_nb(K), g=i>>2, lane=i&3;
      return dot_q4_0r4_row((const block_q4_0r4*)W->data+(size_t)g*nb, lane, x, K);
    }
    case T_Q4_1R4: {
      int nb=(int)q4r_nb(K), g=i>>2, lane=i&3;
      return dot_q4_1r4_row((const block_q4_1r4*)W->data+(size_t)g*nb, lane, x, K);
    }
    case T_Q6_KRS: {
      int nbk=K/QK_K;
      return dot_q6_krs((const uint8_t*)row, (const block_q6_krs_sc*)W->scales+(size_t)i*nbk, x, K);
    }
    case T_Q4_KR2: {
      int nbk=K/QK_K, g=i>>1, lane=i&1;
      return dot_q4_kr2_row((const block_q4_kr2*)W->data+(size_t)g*nbk, lane, x, K);
    }
    case T_Q5_KR2: {
      int nbk=K/QK_K, g=i>>1, lane=i&1;
      return dot_q5_kr2_row((const block_q5_kr2*)W->data+(size_t)g*nbk, lane, x, K);
    }
    case T_Q8_0R4: {
      int nb=(int)q4r_nb(K), g=i>>2, lane=i&3;
      return dot_q8_0r4_row((const block_q8_0r4*)W->data+(size_t)g*nb, lane, x, K);
    }
    case T_Q4_0R: return dot_q4_0r((const block_q4_0r*)row,x,K);
    case T_Q4_0:  return dot_q4_0((const block_q4_0*)row,x,K);
    case T_Q4_1:  return dot_q4_1((const block_q4_1*)row,x,K);
    case T_Q4_K:  return dot_q4_K((const block_q4_K*)row,x,K);
    case T_Q5_K:  return dot_q5_K((const block_q5_K*)row,x,K);
    case T_Q6_K:  return dot_q6_K((const block_q6_K*)row,x,K);
    case T_Q8_0:  return dot_q8_0((const block_q8_0*)row,x,K);
    case T_Q8S:   return dot_q8s(W,x,i); /* split layout: needs row index */
    case T_F32:   return dot_f32((const float*)row,x,K);
    default: return 0.f;
  }
}
static inline void gemv_pf_row(const Tensor *W, int i, int pfd, int M) {
  if(i+pfd>=M) return;
  size_t rb=row_bytes(W->type,W->ne0);
  cwen_pf_w((const char*)W->data+(size_t)(i+pfd)*rb);
}

/* Parallel if row-work amortizes GOMP fork (~300 regions/token was still a tax). */
static inline int gemv_use_omp(int M, int K) {
  /* long long, not int: the GA's evolved expression multiplies M and K, and a
     32-bit intermediate would overflow (undefined) on the wide mats while the
     GA scored the genome on Python's exact value. tools/ga_expr_check.py pins
     the two evaluators together. */
  long long thr = CWEN_OMP_THRESH_EXPR(M, K);
  if(M<=thr) return 0;
  long blocks = (long)M * ((long)K > 0 ? ((long)K/32) : 1);
  return blocks >= 4096; /* was 2048; cut medium-mat forks */
}

static inline void compute_sy_buf(const float *restrict x, float *restrict sy, int n32) {
  for(int b=0;b<n32;b++){
    const float *xx=x+(size_t)b*32;
#if defined(__AVX2__)
    __m256 s0=_mm256_add_ps(_mm256_loadu_ps(xx+0),_mm256_loadu_ps(xx+8));
    __m256 s1=_mm256_add_ps(_mm256_loadu_ps(xx+16),_mm256_loadu_ps(xx+24));
    sy[b]=hsum256(_mm256_add_ps(s0,s1));
#else
    float s=0.0f; for(int j=0;j<32;j++) s+=xx[j]; sy[b]=s;
#endif
  }
}

/* Monomorphic gemv: hoist type once (per-row switch blocked inlining of hot dots). */
#define GEMV_TYPED(dotfn, T) do{ \
  const T *_base=(const T*)W->data; \
  size_t _rb=row_bytes(W->type,K); \
  int _pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4; \
  int _omp=gemv_use_omp(M,K); \
  _Pragma("omp parallel for schedule(static) if(_omp)") \
  for(int i=0;i<M;i++){ \
    if(i+_pfd<M) cwen_pf_w((const char*)_base+(size_t)(i+_pfd)*_rb); \
    float _v=dotfn((const T*)((const char*)_base+(size_t)i*_rb),x,K); \
    if(accum) y[i]+=_v; else y[i]=_v; \
  } \
}while(0)

static void CWEN_HOT
gemv_impl(const Tensor *W, const float *restrict x, float *restrict y, int accum) {
  /* gemv writes nothing for a type outside its dispatch table: an unchecked
     tensor would serve stale output with no error (see rebind_layers_from_tens) */
  assert(matmul_type_ok(W->type));
  int M=W->ne1, K=W->ne0;
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int use_omp=gemv_use_omp(M,K);
  if(W->type==T_Q4_0R4){
    int nb=(int)q4r_nb(K);
    const block_q4_0r4 *w=(const block_q4_0r4*)W->data;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK;
    if(fast) quant_x_q8_0(x,Q8act,K);
    int ng=M/4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      if(g+2<ng) cwen_pf_w(w+(size_t)(g+2)*nb);
      float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
      if(fast) dot_q4_0r4_4row_q8(w+(size_t)g*nb, Q8act, nb, &r0,&r1,&r2,&r3);
      else     dot_q4_0r4_4row(w+(size_t)g*nb, x, K, &r0,&r1,&r2,&r3);
      int i=g*4;
      if(accum){ y[i]+=r0; y[i+1]+=r1; y[i+2]+=r2; y[i+3]+=r3; }
      else     { y[i]=r0;  y[i+1]=r1;  y[i+2]=r2;  y[i+3]=r3; }
    }
    return;
  }
  if(W->type==T_Q4_1R4){
    int nb=(int)q4r_nb(K);
    const block_q4_1r4 *w=(const block_q4_1r4*)W->data;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK;
    float sy_buf[1024];
    int use_sy=(!fast && nb<=1024);
    if(fast) quant_x_q8_0(x,Q8act,K);
    else if(use_sy) compute_sy_buf(x,sy_buf,nb);
    int ng=M/4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      if(g+2<ng) cwen_pf_w(w+(size_t)(g+2)*nb);
      float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
      if(fast) dot_q4_1r4_4row_q8(w+(size_t)g*nb, Q8act, nb, &r0,&r1,&r2,&r3);
      else if(use_sy) dot_q4_1r4_4row_sy(w+(size_t)g*nb, x, sy_buf, K, &r0,&r1,&r2,&r3);
      else     dot_q4_1r4_4row(w+(size_t)g*nb, x, K, &r0,&r1,&r2,&r3);
      int i=g*4;
      if(accum){ y[i]+=r0; y[i+1]+=r1; y[i+2]+=r2; y[i+3]+=r3; }
      else     { y[i]=r0;  y[i+1]=r1;  y[i+2]=r2;  y[i+3]=r3; }
    }
    return;
  }
  if(W->type==T_Q4_KR2){
    int nbk=K/QK_K, n32=K/32, ng=M/2;
    const block_q4_kr2 *w=(const block_q4_kr2*)W->data;
    int fast=g_fast_int8 && nbk<=MAX_Q8_K_ACT_BLK;
    float sy_buf[1024];
    int use_sy=(!fast && n32<=1024);
    if(fast) quant_x_q8_K(x,Q8k_act,K);
    else if(use_sy) compute_sy_buf(x,sy_buf,n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      float r0=0.f, r1=0.f;
      if(fast) dot_q4_kr2_2row_q8k(w+(size_t)g*nbk, Q8k_act, K, &r0, &r1);
      else if(use_sy) dot_q4_kr2_2row_sy(w+(size_t)g*nbk, x, sy_buf, K, &r0, &r1);
      else { r0=dot_q4_kr2_row(w+(size_t)g*nbk,0,x,K); r1=dot_q4_kr2_row(w+(size_t)g*nbk,1,x,K); }
      int i=g*2;
      if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
    }
    return;
  }
  if(W->type==T_Q5_KR2){
    int nbk=K/QK_K, n32=K/32, ng=M/2;
    const block_q5_kr2 *w=(const block_q5_kr2*)W->data;
    int fast=g_fast_int8 && !g_dynamic_int8 && nbk<=MAX_Q8_K_ACT_BLK;
    float sy_buf[1024];
    int use_sy=(!fast && n32<=1024);
    if(fast) quant_x_q8_K(x,Q8k_act,K);
    else if(use_sy) compute_sy_buf(x,sy_buf,n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      float r0=0.f, r1=0.f;
      if(fast) dot_q5_kr2_2row_q8k(w+(size_t)g*nbk, Q8k_act, K, &r0, &r1);
      else if(use_sy) dot_q5_kr2_2row_sy(w+(size_t)g*nbk, x, sy_buf, K, &r0, &r1);
      else { r0=dot_q5_kr2_row(w+(size_t)g*nbk,0,x,K); r1=dot_q5_kr2_row(w+(size_t)g*nbk,1,x,K); }
      int i=g*2;
      if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
    }
    return;
  }
  if(W->type==T_Q8_0R4){
    int nb=(int)q4r_nb(K), ng=M/4;
    const block_q8_0r4 *w=(const block_q8_0r4*)W->data;
    int fast=g_fast_int8 && !g_dynamic_int8 && nb<=MAX_Q8_ACT_BLK;
    if(fast) quant_x_q8_0(x,Q8act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
      if(fast) dot_q8_0r4_4row_q8(w+(size_t)g*nb, Q8act, nb, &r0,&r1,&r2,&r3);
      else     dot_q8_0r4_4row(w+(size_t)g*nb, x, K, &r0,&r1,&r2,&r3);
      int i=g*4;
      if(accum){ y[i]+=r0; y[i+1]+=r1; y[i+2]+=r2; y[i+3]+=r3; }
      else     { y[i]=r0;  y[i+1]=r1;  y[i+2]=r2;  y[i+3]=r3;  }
    }
    return;
  }
  if(W->type==T_Q4_K){
    const block_q4_K *base=(const block_q4_K*)W->data;
    int nblk=K/QK_K, n32=K/32;
    int fast=g_fast_int8 && nblk<=MAX_Q8_K_ACT_BLK;
    float sy_buf[1024];
    int use_sy=(!fast && n32<=1024);
    if(fast) quant_x_q8_K(x,Q8k_act,K);
    else if(use_sy) compute_sy_buf(x,sy_buf,n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        float r0=0.f, r1=0.f;
        if(fast) dot_q4_K_2row_q8k(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, Q8k_act, K, &r0, &r1);
        else if(use_sy) dot_q4_K_2row_sy(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, x, sy_buf, K, &r0, &r1);
        else { r0=dot_q4_K(base+(size_t)i*nblk,x,K); r1=dot_q4_K(base+(size_t)(i+1)*nblk,x,K); }
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=fast?dot_q4_K_q8k(base+(size_t)i*nblk,Q8k_act,K):dot_q4_K(base+(size_t)i*nblk,x,K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q6_KRS){
    int nbk=K/QK_K;
    const uint8_t *qs=(const uint8_t*)W->data;
    const block_q6_krs_sc *sc=(const block_q6_krs_sc*)W->scales;
    int fast=g_fast_int8 && !g_dynamic_int8 && nbk<=MAX_Q8_K_ACT_BLK;
    if(fast) quant_x_q8_K(x,Q8k_act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w(qs+(size_t)(i+pfd)*K);
          cwen_pf_w(qs+(size_t)(i+pfd+1)*K);
        }
        float r0=0.f, r1=0.f;
        if(fast) dot_q6_krs_2row_q8k(qs+(size_t)i*K, sc+(size_t)i*nbk,
                                     qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk, Q8k_act, K, &r0, &r1);
        else     dot_q6_krs_2row(qs+(size_t)i*K, sc+(size_t)i*nbk,
                                 qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk, x, K, &r0, &r1);
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=dot_q6_krs(qs+(size_t)i*K, sc+(size_t)i*nbk, x, K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q4_0RS){
    /* split-stream + multi-row (shared activation loads) */
    int nb=(int)q4r_nb(K);
    const uint8_t *qs=(const uint8_t*)W->data;
    const uint16_t *sc=(const uint16_t*)W->scales;
    size_t rqs=(size_t)nb*16, rsc=(size_t)nb;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK;
    if(fast) quant_x_q8_0(x,Q8act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
          cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
        }
        float r0=0.0f, r1=0.0f;
        if(fast) dot_q4_0rs_2row_q8(qs+(size_t)i*rqs, sc+(size_t)i*rsc,
                                    qs+(size_t)(i+1)*rqs, sc+(size_t)(i+1)*rsc, Q8act, nb, &r0, &r1);
        else     dot_q4_0rs_2row(qs+(size_t)i*rqs, sc+(size_t)i*rsc,
                                 qs+(size_t)(i+1)*rqs, sc+(size_t)(i+1)*rsc, x, K, &r0, &r1);
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=fast?dot_q4_0rs_q8(qs+(size_t)i*rqs, sc+(size_t)i*rsc, Q8act, nb)
                     :dot_q4_0rs(qs+(size_t)i*rqs, sc+(size_t)i*rsc, x, K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q4_0RSI){
    /* single-side of interleaved pair (prefer dual-mat at call sites) */
    int nb=(int)q4r_nb(K);
    const uint8_t *qs=(const uint8_t*)W->data;
    const uint16_t *sc=(const uint16_t*)W->scales;
    int side=W->pair_side;
    size_t rqs=q4rsi_row_qs(K), rsc=(size_t)nb*2;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK;
    if(fast){
      quant_x_q8_0(x,Q8act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
            cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
          }
          float r0=0.0f, r1=0.0f;
          dot_q4_0rsi_2row_q8(qs+(size_t)i*rqs, sc+(size_t)i*rsc,
                              qs+(size_t)(i+1)*rqs, sc+(size_t)(i+1)*rsc,
                              side, Q8act, nb, &r0, &r1);
          if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
        } else {
          float r0=dot_q4_0rsi_q8(qs+(size_t)i*rqs, sc+(size_t)i*rsc, side, Q8act, nb);
          if(accum) y[i]+=r0; else y[i]=r0;
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i++){
      if(i+pfd<M) cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
      float r0=dot_q4_0rsi(qs+(size_t)i*rqs, sc+(size_t)i*rsc, side, x, K);
      if(accum) y[i]+=r0; else y[i]=r0;
    }
    return;
  }
  if(W->type==T_Q4_1){
    /* multi-row Q4_1 + precomputed per-block sum_y: cuts 25% FP ops on ffn_down */
    const block_q4_1 *base=(const block_q4_1*)W->data;
    size_t rb=row_bytes(T_Q4_1,K);
    int nblk=K/QK4;
    int fast=g_fast_int8 && nblk<=MAX_Q8_ACT_BLK;
    if(fast){
      quant_x_q8_0(x,Q8act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=4){
        if(i+3<M){
          if(i+pfd+3<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+2)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+3)*rb);
          }
          float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
          dot_q4_1_4row_q8(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk,
                           base+(size_t)(i+2)*nblk, base+(size_t)(i+3)*nblk,
                           Q8act, nblk, &r0, &r1, &r2, &r3);
          if(accum){ y[i]+=r0; y[i+1]+=r1; y[i+2]+=r2; y[i+3]+=r3; }
          else     { y[i]=r0;  y[i+1]=r1;  y[i+2]=r2;  y[i+3]=r3;  }
        } else {
          for(int j=i;j<M;j++){
            float r0=dot_q4_1_q8(base+(size_t)j*nblk, Q8act, nblk);
            if(accum) y[j]+=r0; else y[j]=r0;
          }
        }
      }
      return;
    }
    float sy_buf[1024];
    int use_sy=(nblk<=1024);
    if(use_sy) compute_sy_buf(x,sy_buf,nblk);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        float r0=0.0f, r1=0.0f;
        if(use_sy) dot_q4_1_2row_sy(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, x, sy_buf, K, &r0, &r1);
        else dot_q4_1_2row(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, x, K, &r0, &r1);
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=dot_q4_1(base+(size_t)i*nblk, x, K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q4_0){
    const block_q4_0 *base=(const block_q4_0*)W->data;
    size_t rb=row_bytes(T_Q4_0,K);
    int nblk=K/QK4;
    int fast=g_fast_int8 && nblk<=MAX_Q8_ACT_BLK;
    if(fast){
      quant_x_q8_0(x,Q8act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=4){
        if(i+3<M){
          if(i+pfd+3<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+2)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+3)*rb);
          }
          float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
          dot_q4_0_4row_q8(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk,
                           base+(size_t)(i+2)*nblk, base+(size_t)(i+3)*nblk,
                           Q8act, nblk, &r0, &r1, &r2, &r3);
          if(accum){ y[i]+=r0; y[i+1]+=r1; y[i+2]+=r2; y[i+3]+=r3; }
          else     { y[i]=r0;  y[i+1]=r1;  y[i+2]=r2;  y[i+3]=r3;  }
        } else {
          for(int j=i;j<M;j++){
            float r0=dot_q4_0_q8(base+(size_t)j*nblk, Q8act, nblk);
            if(accum) y[j]+=r0; else y[j]=r0;
          }
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        float r0=0.0f, r1=0.0f;
        dot_q4_0_2row(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, x, K, &r0, &r1);
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=dot_q4_0(base+(size_t)i*nblk, x, K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q5_K){
    const block_q5_K *base=(const block_q5_K*)W->data;
    size_t rb=row_bytes(T_Q5_K,K);
    int nblk=K/QK_K;
    int n32=K/32;
    int fast=g_fast_int8 && !g_dynamic_int8 && nblk<=MAX_Q8_K_ACT_BLK;
    float sy_buf[1024];
    int use_sy=(!fast && n32<=1024);
    if(fast) quant_x_q8_K(x,Q8k_act,K);
    else if(use_sy) compute_sy_buf(x,sy_buf,n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        float r0=0.0f, r1=0.0f;
        if(fast) dot_q5_K_2row_q8k(base+(size_t)i*nblk,base+(size_t)(i+1)*nblk,Q8k_act,K,&r0,&r1);
        else if(use_sy) dot_q5_K_2row_sy(base+(size_t)i*nblk,base+(size_t)(i+1)*nblk,x,sy_buf,K,&r0,&r1);
        else { r0=dot_q5_K(base+(size_t)i*nblk,x,K); r1=dot_q5_K(base+(size_t)(i+1)*nblk,x,K); }
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=fast?dot_q5_K_q8k(base+(size_t)i*nblk,Q8k_act,K)
                     :dot_q5_K(base+(size_t)i*nblk,x,K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  if(W->type==T_Q6_K){
    const block_q6_K *base=(const block_q6_K*)W->data;
    size_t rb=row_bytes(T_Q6_K,K);
    int nblk=K/QK_K;
    int fast=g_fast_int8 && !g_dynamic_int8 && nblk<=MAX_Q8_K_ACT_BLK;
    if(fast) quant_x_q8_K(x,Q8k_act,K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        float r0=0.0f, r1=0.0f;
        if(fast) dot_q6_K_2row_q8k(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, Q8k_act, K, &r0, &r1);
        else     dot_q6_K_2row(base+(size_t)i*nblk, base+(size_t)(i+1)*nblk, x, K, &r0, &r1);
        if(accum){ y[i]+=r0; y[i+1]+=r1; } else { y[i]=r0; y[i+1]=r1; }
      } else {
        float r0=fast?dot_q6_K_q8k(base+(size_t)i*nblk, Q8k_act, K)
                     :dot_q6_K(base+(size_t)i*nblk, x, K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
    }
    return;
  }
  switch(W->type){
    case T_Q4_0R: GEMV_TYPED(dot_q4_0r, block_q4_0r); return;
    case T_Q8_0:  GEMV_TYPED(dot_q8_0,  block_q8_0);  return;
    case T_F32: {
      const float *base=(const float*)W->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i++){
        if(i+pfd<M) cwen_pf_w(base+(size_t)(i+pfd)*K);
        float r0=dot_f32(base+(size_t)i*K,x,K);
        if(accum) y[i]+=r0; else y[i]=r0;
      }
      return;
    }
    default: break;
  }
}

static inline void gemv(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 0);
}
static inline void gemv_add(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 1);
}

#if defined(__AVX2__) && !defined(CWEN_NO_BCOL)
#if defined(CWEN_AVX512)
#define CWEN_BCOL_STRIP 8
#else
#define CWEN_BCOL_STRIP 4
#endif

/* Unpack-once 2-row x B-col Q4_0-family kernel (Q4_0, Q4_0RS, Q4_0RSI, and
   dual-mat Q4_0RS/Q4_0RSI). Each 32-weight block unpacks once across B cols;
   each activation load is shared by both rows. B is a compile-time constant
   <= CWEN_BCOL_STRIP so accumulators stay in registers with zero spills. */
static inline __attribute__((always_inline)) void
dot_q4_2row_bcol(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                 const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                 size_t qstr, size_t scstr,
                 const float *restrict X, int xs, int nb,
                 float *restrict Y0, int ys0, float *restrict Y1, int ys1, int B) {
  const __m128i m4=_mm_set1_epi8(0x0f), m8=_mm_set1_epi8(8);
#if defined(CWEN_AVX512)
  __m512 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm512_setzero_ps(); a1[b]=_mm512_setzero_ps(); }
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:12;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){
      __builtin_prefetch(qs0+(size_t)(i+pf)*qstr,0,0);
      if(qstr!=32) __builtin_prefetch(qs1+(size_t)(i+pf)*qstr,0,0);
    }
    const __m128i q0=_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*qstr));
    const __m128i q1=_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*qstr));
    const __m512 d0=_mm512_set1_ps(f16_fast(sc0[(size_t)i*scstr]));
    const __m512 d1=_mm512_set1_ps(f16_fast(sc1[(size_t)i*scstr]));
    const __m512 w0l=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(q0,m4),m8))),d0);
    const __m512 w1l=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(q1,m4),m8))),d1);
    const float *xb=X+(size_t)i*QK4;
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const __m512 xv=_mm512_loadu_ps(xb+(size_t)b*xs);
      a0[b]=_mm512_fmadd_ps(w0l,xv,a0[b]);
      a1[b]=_mm512_fmadd_ps(w1l,xv,a1[b]);
    }
    const __m512 w0h=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0,4),m4),m8))),d0);
    const __m512 w1h=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1,4),m4),m8))),d1);
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const __m512 xv=_mm512_loadu_ps(xb+(size_t)b*xs+16);
      a0[b]=_mm512_fmadd_ps(w0h,xv,a0[b]);
      a1[b]=_mm512_fmadd_ps(w1h,xv,a1[b]);
    }
  }
  for(int b=0;b<B;b++){
    Y0[(size_t)b*ys0]=_mm512_reduce_add_ps(a0[b]);
    Y1[(size_t)b*ys1]=_mm512_reduce_add_ps(a1[b]);
  }
#else
  __m256 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm256_setzero_ps(); a1[b]=_mm256_setzero_ps(); }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){
      __builtin_prefetch(qs0+(size_t)(i+pf)*qstr,0,0);
      if(qstr!=32) __builtin_prefetch(qs1+(size_t)(i+pf)*qstr,0,0);
    }
    const __m128i q0=_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*qstr));
    const __m128i q1=_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*qstr));
    const __m256 d0=_mm256_set1_ps(f16_fast(sc0[(size_t)i*scstr]));
    const __m256 d1=_mm256_set1_ps(f16_fast(sc1[(size_t)i*scstr]));
    const __m128i lo0=_mm_sub_epi8(_mm_and_si128(q0,m4),m8);
    const __m128i lo1=_mm_sub_epi8(_mm_and_si128(q1,m4),m8);
    const float *xb=X+(size_t)i*QK4;
    {
      const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),d0);
      const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)),d1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+0);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    {
      const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0,8))),d0);
      const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1,8))),d1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+8);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    const __m128i hi0=_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0,4),m4),m8);
    const __m128i hi1=_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1,4),m4),m8);
    {
      const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),d0);
      const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)),d1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+16);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    {
      const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0,8))),d0);
      const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1,8))),d1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+24);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
  }
  for(int b=0;b<B;b++){
    Y0[(size_t)b*ys0]=hsum256(a0[b]);
    Y1[(size_t)b*ys1]=hsum256(a1[b]);
  }
#endif
}

/* Unpack-once 2-row x B-col Q4_1 kernel (ffn_down). */
static inline __attribute__((always_inline)) void
dot_q4_1_2row_bcol(const block_q4_1 *restrict x0, const block_q4_1 *restrict x1,
                   const float *restrict X, int xs, int nb,
                   float *restrict Y, int ys, int B) {
  const __m128i m4=_mm_set1_epi8(0x0f);
#if defined(CWEN_AVX512)
  __m512 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm512_setzero_ps(); a1[b]=_mm512_setzero_ps(); }
  int pf=CWEN_Q4_PF_BLOCKS>0?CWEN_Q4_PF_BLOCKS:12;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){ __builtin_prefetch(x0+i+pf,0,0); __builtin_prefetch(x1+i+pf,0,0); }
    const __m128i q0=_mm_loadu_si128((const __m128i*)x0[i].qs);
    const __m128i q1=_mm_loadu_si128((const __m128i*)x1[i].qs);
    const __m512 d0=_mm512_set1_ps(f16_fast(x0[i].d)), m0=_mm512_set1_ps(f16_fast(x0[i].m));
    const __m512 d1=_mm512_set1_ps(f16_fast(x1[i].d)), m1=_mm512_set1_ps(f16_fast(x1[i].m));
    const __m512 w0l=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q0,m4))),d0,m0);
    const __m512 w1l=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(q1,m4))),d1,m1);
    const float *xb=X+(size_t)i*QK4;
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const __m512 xv=_mm512_loadu_ps(xb+(size_t)b*xs);
      a0[b]=_mm512_fmadd_ps(w0l,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1l,xv,a1[b]);
    }
    const __m512 w0h=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q0,4),m4))),d0,m0);
    const __m512 w1h=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_and_si128(_mm_srli_epi16(q1,4),m4))),d1,m1);
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const __m512 xv=_mm512_loadu_ps(xb+(size_t)b*xs+16);
      a0[b]=_mm512_fmadd_ps(w0h,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1h,xv,a1[b]);
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=_mm512_reduce_add_ps(a0[b]);
    Y[(size_t)b*ys+1]=_mm512_reduce_add_ps(a1[b]);
  }
#else
  __m256 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm256_setzero_ps(); a1[b]=_mm256_setzero_ps(); }
  int pf=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  for(int i=0;i<nb;i++){
    if(i+pf<nb){ __builtin_prefetch(x0+i+pf,0,0); __builtin_prefetch(x1+i+pf,0,0); }
    const __m128i q0=_mm_loadu_si128((const __m128i*)x0[i].qs);
    const __m128i q1=_mm_loadu_si128((const __m128i*)x1[i].qs);
    const __m256 d0=_mm256_set1_ps(f16_fast(x0[i].d)), m0=_mm256_set1_ps(f16_fast(x0[i].m));
    const __m256 d1=_mm256_set1_ps(f16_fast(x1[i].d)), m1=_mm256_set1_ps(f16_fast(x1[i].m));
    const __m128i lo0=_mm_and_si128(q0,m4), lo1=_mm_and_si128(q1,m4);
    const float *xb=X+(size_t)i*QK4;
    {
      const __m256 w0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),d0,m0);
      const __m256 w1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)),d1,m1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+0);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    {
      const __m256 w0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0,8))),d0,m0);
      const __m256 w1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1,8))),d1,m1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+8);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    const __m128i hi0=_mm_and_si128(_mm_srli_epi16(q0,4),m4);
    const __m128i hi1=_mm_and_si128(_mm_srli_epi16(q1,4),m4);
    {
      const __m256 w0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),d0,m0);
      const __m256 w1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)),d1,m1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+16);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
    {
      const __m256 w0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0,8))),d0,m0);
      const __m256 w1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1,8))),d1,m1);
#pragma GCC unroll 4
      for(int b=0;b<B;b++){
        const __m256 xv=_mm256_loadu_ps(xb+(size_t)b*xs+24);
        a0[b]=_mm256_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm256_fmadd_ps(w1,xv,a1[b]);
      }
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=hsum256(a0[b]);
    Y[(size_t)b*ys+1]=hsum256(a1[b]);
  }
#endif
}

/* Unpack-once 2-row x B-col Q5_K kernel (ssm_out). */
static inline __attribute__((always_inline)) void
dot_q5_2row_bcol(const block_q5_K *restrict x0, const block_q5_K *restrict x1,
                 const float *restrict X, int xs, int K,
                 float *restrict Y, int ys, int B) {
  const __m128i m0f=_mm_set1_epi8(0x0F), m01=_mm_set1_epi8(0x01), m02=_mm_set1_epi8(0x02);
#if defined(CWEN_AVX512)
  __m512 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm512_setzero_ps(); a1[b]=_mm512_setzero_ps(); }
  const float *y0=X;
  for(int i=0,nb=K/QK_K;i<nb;i++){
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    __m128i qh0a=_mm_loadu_si128((const __m128i*)x0[i].qh), qh0b=_mm_loadu_si128((const __m128i*)(x0[i].qh+16));
    __m128i qh1a=_mm_loadu_si128((const __m128i*)x1[i].qh), qh1b=_mm_loadu_si128((const __m128i*)(x1[i].qh+16));
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t s0,m0,s1,m1;
      const __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      const __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
      const __m512 vd0=_mm512_set1_ps(d0*(float)s0), vm0=_mm512_set1_ps(mn0*(float)m0);
      const __m512 vd1=_mm512_set1_ps(d1*(float)s1), vm1=_mm512_set1_ps(mn1*(float)m1);
      {
        const __m128i q0=_mm_or_si128(_mm_and_si128(l0a,m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m01),4));
        const __m128i q1=_mm_or_si128(_mm_and_si128(l1a,m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m01),4));
        const __m512 w0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)),vd0,vm0);
        const __m512 w1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)),vd1,vm1);
#pragma GCC unroll 8
        for(int b=0;b<B;b++){ const __m512 xv=_mm512_loadu_ps(y0+(size_t)b*xs+0); a0[b]=_mm512_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1,xv,a1[b]); }
      }
      {
        const __m128i q0=_mm_or_si128(_mm_and_si128(l0b,m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m01),4));
        const __m128i q1=_mm_or_si128(_mm_and_si128(l1b,m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m01),4));
        const __m512 w0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)),vd0,vm0);
        const __m512 w1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)),vd1,vm1);
#pragma GCC unroll 8
        for(int b=0;b<B;b++){ const __m512 xv=_mm512_loadu_ps(y0+(size_t)b*xs+16); a0[b]=_mm512_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1,xv,a1[b]); }
      }
      get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
      const __m512 vd0h=_mm512_set1_ps(d0*(float)s0), vm0h=_mm512_set1_ps(mn0*(float)m0);
      const __m512 vd1h=_mm512_set1_ps(d1*(float)s1), vm1h=_mm512_set1_ps(mn1*(float)m1);
      {
        const __m128i q0=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m02),3));
        const __m128i q1=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m02),3));
        const __m512 w0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)),vd0h,vm0h);
        const __m512 w1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)),vd1h,vm1h);
#pragma GCC unroll 8
        for(int b=0;b<B;b++){ const __m512 xv=_mm512_loadu_ps(y0+(size_t)b*xs+32); a0[b]=_mm512_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1,xv,a1[b]); }
      }
      {
        const __m128i q0=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m02),3));
        const __m128i q1=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m02),3));
        const __m512 w0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)),vd0h,vm0h);
        const __m512 w1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)),vd1h,vm1h);
#pragma GCC unroll 8
        for(int b=0;b<B;b++){ const __m512 xv=_mm512_loadu_ps(y0+(size_t)b*xs+48); a0[b]=_mm512_fmadd_ps(w0,xv,a0[b]); a1[b]=_mm512_fmadd_ps(w1,xv,a1[b]); }
      }
      qh0a=_mm_srli_epi16(qh0a,2); qh0b=_mm_srli_epi16(qh0b,2);
      qh1a=_mm_srli_epi16(qh1a,2); qh1b=_mm_srli_epi16(qh1b,2);
      y0+=64; ql0+=32; ql1+=32;
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=_mm512_reduce_add_ps(a0[b]);
    Y[(size_t)b*ys+1]=_mm512_reduce_add_ps(a1[b]);
  }
#else
  __m256 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=_mm256_setzero_ps(); a1[b]=_mm256_setzero_ps(); }
  const float *y0=X;
#define Q5_BCOL_FMA16(q0v, q1v, vd0v, vm0v, vd1v, vm1v, off) do{ \
    { const __m256 _w0=_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32((q0v))),(vd0v),(vm0v)); \
      const __m256 _w1=_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32((q1v))),(vd1v),(vm1v)); \
      for(int _b=0;_b<B;_b++){ const __m256 _xv=_mm256_loadu_ps(y0+(size_t)_b*xs+(off)); \
        a0[_b]=_mm256_fmadd_ps(_w0,_xv,a0[_b]); a1[_b]=_mm256_fmadd_ps(_w1,_xv,a1[_b]); } } \
    { const __m256 _w0=_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128((q0v),8))),(vd0v),(vm0v)); \
      const __m256 _w1=_mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128((q1v),8))),(vd1v),(vm1v)); \
      for(int _b=0;_b<B;_b++){ const __m256 _xv=_mm256_loadu_ps(y0+(size_t)_b*xs+(off)+8); \
        a0[_b]=_mm256_fmadd_ps(_w0,_xv,a0[_b]); a1[_b]=_mm256_fmadd_ps(_w1,_xv,a1[_b]); } } \
  }while(0)
  for(int i=0,nb=K/QK_K;i<nb;i++){
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    __m128i qh0a=_mm_loadu_si128((const __m128i*)x0[i].qh), qh0b=_mm_loadu_si128((const __m128i*)(x0[i].qh+16));
    __m128i qh1a=_mm_loadu_si128((const __m128i*)x1[i].qh), qh1b=_mm_loadu_si128((const __m128i*)(x1[i].qh+16));
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    for(int is=0;is<8;is+=2){
      uint8_t s0,m0,s1,m1;
      const __m128i l0a=_mm_loadu_si128((const __m128i*)ql0), l0b=_mm_loadu_si128((const __m128i*)(ql0+16));
      const __m128i l1a=_mm_loadu_si128((const __m128i*)ql1), l1b=_mm_loadu_si128((const __m128i*)(ql1+16));
      get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
      const __m256 vd0=_mm256_set1_ps(d0*(float)s0), vm0=_mm256_set1_ps(mn0*(float)m0);
      const __m256 vd1=_mm256_set1_ps(d1*(float)s1), vm1=_mm256_set1_ps(mn1*(float)m1);
      Q5_BCOL_FMA16(_mm_or_si128(_mm_and_si128(l0a,m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m01),4)),
                    _mm_or_si128(_mm_and_si128(l1a,m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m01),4)),
                    vd0,vm0,vd1,vm1,0);
      Q5_BCOL_FMA16(_mm_or_si128(_mm_and_si128(l0b,m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m01),4)),
                    _mm_or_si128(_mm_and_si128(l1b,m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m01),4)),
                    vd0,vm0,vd1,vm1,16);
      get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
      get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
      const __m256 vd0h=_mm256_set1_ps(d0*(float)s0), vm0h=_mm256_set1_ps(mn0*(float)m0);
      const __m256 vd1h=_mm256_set1_ps(d1*(float)s1), vm1h=_mm256_set1_ps(mn1*(float)m1);
      Q5_BCOL_FMA16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0a,m02),3)),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1a,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1a,m02),3)),
                    vd0h,vm0h,vd1h,vm1h,32);
      Q5_BCOL_FMA16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh0b,m02),3)),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1b,4),m0f),_mm_slli_epi16(_mm_and_si128(qh1b,m02),3)),
                    vd0h,vm0h,vd1h,vm1h,48);
      qh0a=_mm_srli_epi16(qh0a,2); qh0b=_mm_srli_epi16(qh0b,2);
      qh1a=_mm_srli_epi16(qh1a,2); qh1b=_mm_srli_epi16(qh1b,2);
      y0+=64; ql0+=32; ql1+=32;
    }
  }
#undef Q5_BCOL_FMA16
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=hsum256(a0[b]);
    Y[(size_t)b*ys+1]=hsum256(a1[b]);
  }
#endif
}

/* Unpack-once 2-row x B-col Q6_K kernel (output.weight).
   Two-level per-superblock summation (d0/d1 factored out per 256 weights)
   keeps rounding drift well below 1e-4 across all B up to SPEC_BMAX. */
static inline __attribute__((always_inline)) void
dot_q6_2row_bcol(const block_q6_K *restrict x0, const block_q6_K *restrict x1,
                 const float *restrict X, int xs, int K,
                 float *restrict Y, int ys, int B) {
#if defined(CWEN_AVX512)
  float a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=0.0f; a1[b]=0.0f; }
  const float *y0=X;
  for(int i=0,nb=K/QK_K;i<nb;i++){
    const float d0=f16_fast(x0[i].d), d1=f16_fast(x1[i].d);
    const uint8_t *ql0=x0[i].ql, *qh0=x0[i].qh; const int8_t *sc0=x0[i].scales;
    const uint8_t *ql1=x1[i].ql, *qh1=x1[i].qh; const int8_t *sc1=x1[i].scales;
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    __m512 s0[CWEN_BCOL_STRIP], s1[CWEN_BCOL_STRIP];
    for(int b=0;b<B;b++){ s0[b]=_mm512_setzero_ps(); s1[b]=_mm512_setzero_ps(); }
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv0=_mm_loadu_si128((const __m128i*)(qh0+hg*16));
        const __m128i qa0=_mm_loadu_si128((const __m128i*)(ql0+hg*16));
        const __m128i qb0=_mm_loadu_si128((const __m128i*)(ql0+32+hg*16));
        const __m128i hv1=_mm_loadu_si128((const __m128i*)(qh1+hg*16));
        const __m128i qa1=_mm_loadu_si128((const __m128i*)(ql1+hg*16));
        const __m128i qb1=_mm_loadu_si128((const __m128i*)(ql1+32+hg*16));
#pragma GCC unroll 4
        for(int s=0;s<4;s++){
          const int g=s*2+hg, off=s*32+hg*16;
          const __m512 w0=q6k_grp((s&1)?qb0:qa0,hv0,s>>1,s*2,(float)sc0[g]);
          const __m512 w1=q6k_grp((s&1)?qb1:qa1,hv1,s>>1,s*2,(float)sc1[g]);
#pragma GCC unroll 8
          for(int b=0;b<B;b++){
            const __m512 xv=_mm512_loadu_ps(y0+(size_t)b*xs+off);
            s0[b]=_mm512_fmadd_ps(w0,xv,s0[b]);
            s1[b]=_mm512_fmadd_ps(w1,xv,s1[b]);
          }
        }
      }
      y0+=128; ql0+=64; qh0+=32; sc0+=8; ql1+=64; qh1+=32; sc1+=8;
    }
    for(int b=0;b<B;b++){
      a0[b]+=d0*_mm512_reduce_add_ps(s0[b]);
      a1[b]+=d1*_mm512_reduce_add_ps(s1[b]);
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=a0[b];
    Y[(size_t)b*ys+1]=a1[b];
  }
#else
  float a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=0.0f; a1[b]=0.0f; }
  const float *y0=X;
  for(int i=0,nb=K/QK_K;i<nb;i++){
    const float d0=f16_fast(x0[i].d), d1=f16_fast(x1[i].d);
    const uint8_t *ql0=x0[i].ql, *qh0=x0[i].qh; const int8_t *sc0=x0[i].scales;
    const uint8_t *ql1=x1[i].ql, *qh1=x1[i].qh; const int8_t *sc1=x1[i].scales;
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    __m256 s0[CWEN_BCOL_STRIP], s1[CWEN_BCOL_STRIP];
    for(int b=0;b<B;b++){ s0[b]=_mm256_setzero_ps(); s1[b]=_mm256_setzero_ps(); }
    for(int half=0;half<2;half++){
#pragma GCC unroll 2
      for(int hg=0;hg<2;hg++){
        const __m128i hv0=_mm_loadu_si128((const __m128i*)(qh0+hg*16));
        const __m128i qa0=_mm_loadu_si128((const __m128i*)(ql0+hg*16));
        const __m128i qb0=_mm_loadu_si128((const __m128i*)(ql0+32+hg*16));
        const __m128i hv1=_mm_loadu_si128((const __m128i*)(qh1+hg*16));
        const __m128i qa1=_mm_loadu_si128((const __m128i*)(ql1+hg*16));
        const __m128i qb1=_mm_loadu_si128((const __m128i*)(ql1+32+hg*16));
#pragma GCC unroll 4
        for(int s=0;s<4;s++){
          const int g=s*2+hg, off=s*32+hg*16;
          const __m128i q0=q6k_i8((s&1)?qb0:qa0,hv0,s>>1,s*2);
          const __m128i q1=q6k_i8((s&1)?qb1:qa1,hv1,s>>1,s*2);
          const __m256 s0v=_mm256_set1_ps((float)sc0[g]);
          const __m256 s1v=_mm256_set1_ps((float)sc1[g]);
          {
            const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),s0v);
            const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),s1v);
#pragma GCC unroll 4
            for(int b=0;b<B;b++){
              const __m256 xv=_mm256_loadu_ps(y0+(size_t)b*xs+off);
              s0[b]=_mm256_fmadd_ps(w0,xv,s0[b]); s1[b]=_mm256_fmadd_ps(w1,xv,s1[b]);
            }
          }
          {
            const __m256 w0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0,8))),s0v);
            const __m256 w1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1,8))),s1v);
#pragma GCC unroll 4
            for(int b=0;b<B;b++){
              const __m256 xv=_mm256_loadu_ps(y0+(size_t)b*xs+off+8);
              s0[b]=_mm256_fmadd_ps(w0,xv,s0[b]); s1[b]=_mm256_fmadd_ps(w1,xv,s1[b]);
            }
          }
        }
      }
      y0+=128; ql0+=64; qh0+=32; sc0+=8; ql1+=64; qh1+=32; sc1+=8;
    }
    for(int b=0;b<B;b++){
      a0[b]+=d0*hsum256(s0[b]);
      a1[b]+=d1*hsum256(s1[b]);
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=a0[b];
    Y[(size_t)b*ys+1]=a1[b];
  }
#endif
}

/* Unpack-once 2-row x B-col int8 Q4_0-family kernel (CWEN_FAST_INT8=1).
   Uses vpmaddubsw+vpmaddwd (AVX2) or vpdpbusd (AVX-512 VNNI) via u8_i8_dot32_i32. */
static inline __attribute__((always_inline)) void
dot_q4_2row_bcol_q8(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                    const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                    size_t qstr, size_t scstr,
                    const block_q8_act *restrict qx, int nb,
                    float *restrict Y0, int ys0, float *restrict Y1, int ys1, int B) {
  __m256 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){
    a0[b]=_mm256_setzero_ps(); a1[b]=_mm256_setzero_ps();
  }
#if CWEN_BCOL_STRIP <= 4
  __m128 vb0=_mm_setzero_ps(), vb1=_mm_setzero_ps();
#else
  float bias0[CWEN_BCOL_STRIP], bias1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ bias0[b]=0.0f; bias1[b]=0.0f; }
#endif
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  for(int i=0;i<nb;i++){
    const __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs0+(size_t)i*qstr)),m0f);
    const __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)(qs1+(size_t)i*qstr)),m0f);
    const float d0=f16_fast(sc0[(size_t)i*scstr]);
    const float d1=f16_fast(sc1[(size_t)i*scstr]);
#if CWEN_BCOL_STRIP <= 4
    float ds_arr[4]={0.f,0.f,0.f,0.f};
#endif
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const block_q8_act *qb=qx+(size_t)b*nb+i;
      const __m256i qv=_mm256_loadu_si256((const __m256i*)qb->qs);
      const float dx=qb->d;
      a0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0[b]);
      a1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),a1[b]);
#if CWEN_BCOL_STRIP <= 4
      ds_arr[b]=qb->dsum8;
#else
      const float ds8=qb->dsum8;
      bias0[b]+=d0*ds8; bias1[b]+=d1*ds8;
#endif
    }
#if CWEN_BCOL_STRIP <= 4
    __m128 vds=_mm_loadu_ps(ds_arr);
    vb0=_mm_fmadd_ps(_mm_set1_ps(d0),vds,vb0);
    vb1=_mm_fmadd_ps(_mm_set1_ps(d1),vds,vb1);
#endif
  }
#if CWEN_BCOL_STRIP <= 4
  float bias0[4], bias1[4];
  _mm_storeu_ps(bias0,vb0); _mm_storeu_ps(bias1,vb1);
#endif
  for(int b=0;b<B;b++){
    Y0[(size_t)b*ys0]=hsum256(a0[b])+bias0[b];
    Y1[(size_t)b*ys1]=hsum256(a1[b])+bias1[b];
  }
}

/* Unpack-once 2-row x B-col int8 Q4_1 kernel (ffn_down, CWEN_FAST_INT8=1). */
static inline __attribute__((always_inline)) void
dot_q4_1_2row_bcol_q8(const block_q4_1 *restrict x0, const block_q4_1 *restrict x1,
                      const block_q8_act *restrict qx, int nb,
                      float *restrict Y, int ys, int B) {
  __m256 a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){
    a0[b]=_mm256_setzero_ps(); a1[b]=_mm256_setzero_ps();
  }
#if CWEN_BCOL_STRIP <= 4
  __m128 vm0=_mm_setzero_ps(), vm1=_mm_setzero_ps();
#else
  float ms0[CWEN_BCOL_STRIP], ms1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ ms0[b]=0.0f; ms1[b]=0.0f; }
#endif
  const __m256i m0f=_mm256_set1_epi8(0x0f), ones16=_mm256_set1_epi16(1);
  for(int i=0;i<nb;i++){
    const __m256i u0=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)x0[i].qs),m0f);
    const __m256i u1=q4_unpack_u8_256(_mm_loadu_si128((const __m128i*)x1[i].qs),m0f);
    const float d0=f16_fast(x0[i].d), m0=f16_fast(x0[i].m);
    const float d1=f16_fast(x1[i].d), m1=f16_fast(x1[i].m);
#if CWEN_BCOL_STRIP <= 4
    float sy_arr[4]={0.f,0.f,0.f,0.f};
#endif
#pragma GCC unroll 8
    for(int b=0;b<B;b++){
      const block_q8_act *qb=qx+(size_t)b*nb+i;
      const __m256i qv=_mm256_loadu_si256((const __m256i*)qb->qs);
      const float dx=qb->d;
      a0[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u0,qv,ones16)),_mm256_set1_ps(d0*dx),a0[b]);
      a1[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(u8_i8_dot32_i32(u1,qv,ones16)),_mm256_set1_ps(d1*dx),a1[b]);
#if CWEN_BCOL_STRIP <= 4
      sy_arr[b]=qb->sum_y;
#else
      const float sy=qb->sum_y;
      ms0[b]+=m0*sy; ms1[b]+=m1*sy;
#endif
    }
#if CWEN_BCOL_STRIP <= 4
    __m128 vsy=_mm_loadu_ps(sy_arr);
    vm0=_mm_fmadd_ps(_mm_set1_ps(m0),vsy,vm0);
    vm1=_mm_fmadd_ps(_mm_set1_ps(m1),vsy,vm1);
#endif
  }
#if CWEN_BCOL_STRIP <= 4
  float ms0[4], ms1[4];
  _mm_storeu_ps(ms0,vm0); _mm_storeu_ps(ms1,vm1);
#endif
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=hsum256(a0[b])+ms0[b];
    Y[(size_t)b*ys+1]=hsum256(a1[b])+ms1[b];
  }
}

/* Unpack-once 2-row x B-col Q8_K int8 Q5_K kernel (ssm_out, CWEN_FAST_INT8=1). */
static inline __attribute__((always_inline)) void
dot_q5_K_2row_bcol_q8k(const block_q5_K *restrict x0, const block_q5_K *restrict x1,
                       const block_q8_K *restrict qx, int K,
                       float *restrict Y, int ys, int B) {
  float a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=0.0f; a1[b]=0.0f; }
  const __m256i m0f=_mm256_set1_epi8(0x0f), m01=_mm256_set1_epi8(0x01), m02=_mm256_set1_epi8(0x02);
  const int nb=K/QK_K;
  for(int i=0;i<nb;i++){
    const float d0=f16_fast(x0[i].d), mn0=f16_fast(x0[i].dmin);
    const float d1=f16_fast(x1[i].d), mn1=f16_fast(x1[i].dmin);
    const uint8_t *ql0=x0[i].qs, *ql1=x1[i].qs;
    __m256i qh0=_mm256_loadu_si256((const __m256i*)x0[i].qh);
    __m256i qh1=_mm256_loadu_si256((const __m256i*)x1[i].qh);
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    __m256i acc0[CWEN_BCOL_STRIP], acc1[CWEN_BCOL_STRIP];
    int32_t msum0[CWEN_BCOL_STRIP], msum1[CWEN_BCOL_STRIP];
    for(int b=0;b<B;b++){
      acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256();
      msum0[b]=0; msum1[b]=0;
    }
    for(int is=0;is<8;is+=2){
      uint8_t s0, m0, s1, m1;
      const __m256i l0=_mm256_loadu_si256((const __m256i*)ql0);
      const __m256i l1=_mm256_loadu_si256((const __m256i*)ql1);
      {
        get_scale_min_k4(is+0,x0[i].scales,&s0,&m0);
        get_scale_min_k4(is+0,x1[i].scales,&s1,&m1);
        const __m256i u0=q5_unpack_lo_u8_256(l0,qh0,m0f,m01);
        const __m256i u1=q5_unpack_lo_u8_256(l1,qh1,m0f,m01);
        const int qoff=is*32;
#pragma GCC unroll 8
        for(int b=0;b<B;b++){
          const block_q8_K *yb=qx+(size_t)b*nb+i;
          const __m256i qv=_mm256_loadu_si256((const __m256i*)(yb->qs+qoff));
          const int32_t bsum32=(int32_t)yb->bsums[2*is+0]+(int32_t)yb->bsums[2*is+1];
          acc0[b]=q5k_q8k_step(u0,qv,s0,acc0[b]);
          acc1[b]=q5k_q8k_step(u1,qv,s1,acc1[b]);
          msum0[b]+=(int32_t)m0*bsum32;
          msum1[b]+=(int32_t)m1*bsum32;
        }
      }
      {
        get_scale_min_k4(is+1,x0[i].scales,&s0,&m0);
        get_scale_min_k4(is+1,x1[i].scales,&s1,&m1);
        const __m256i u0=q5_unpack_hi_u8_256(l0,qh0,m0f,m02);
        const __m256i u1=q5_unpack_hi_u8_256(l1,qh1,m0f,m02);
        const int qoff=is*32+32;
#pragma GCC unroll 8
        for(int b=0;b<B;b++){
          const block_q8_K *yb=qx+(size_t)b*nb+i;
          const __m256i qv=_mm256_loadu_si256((const __m256i*)(yb->qs+qoff));
          const int32_t bsum32=(int32_t)yb->bsums[2*is+2]+(int32_t)yb->bsums[2*is+3];
          acc0[b]=q5k_q8k_step(u0,qv,s0,acc0[b]);
          acc1[b]=q5k_q8k_step(u1,qv,s1,acc1[b]);
          msum0[b]+=(int32_t)m0*bsum32;
          msum1[b]+=(int32_t)m1*bsum32;
        }
      }
      qh0=_mm256_srli_epi16(qh0,2); qh1=_mm256_srli_epi16(qh1,2);
      ql0+=32; ql1+=32;
    }
    for(int b=0;b<B;b++){
      const float dy=qx[(size_t)b*nb+i].d;
      a0[b]+=d0*dy*(float)hsum256_epi32(acc0[b]) - mn0*dy*(float)msum0[b];
      a1[b]+=d1*dy*(float)hsum256_epi32(acc1[b]) - mn1*dy*(float)msum1[b];
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=a0[b];
    Y[(size_t)b*ys+1]=a1[b];
  }
}

static inline __attribute__((always_inline)) void
q6k_bcol_step_q8k(__m256i u0, __m256i u1, __m256i vsc0, __m256i vsc1,
                  const block_q8_K *restrict qx, int nb, int sb_idx, int qoff,
                  __m256i *acc0, __m256i *acc1, int B) {
#pragma GCC unroll 8
  for(int b=0;b<B;b++){
    const __m256i qv=_mm256_loadu_si256((const __m256i*)(qx[(size_t)b*nb+sb_idx].qs+qoff));
    acc0[b]=q6k_q8k_step(u0,qv,vsc0,acc0[b]);
    acc1[b]=q6k_q8k_step(u1,qv,vsc1,acc1[b]);
  }
}

/* Unpack-once 2-row x B-col Q8_K int8 Q6_K kernel (output.weight, CWEN_FAST_INT8=1).
   Accumulates all 16 sub-blocks in pure int32; 1 float FMA per 256 weights. */
static inline __attribute__((always_inline)) void
dot_q6_K_2row_bcol_q8k(const block_q6_K *restrict x0, const block_q6_K *restrict x1,
                       const block_q8_K *restrict qx, int K,
                       float *restrict Y, int ys, int B) {
  float a0[CWEN_BCOL_STRIP], a1[CWEN_BCOL_STRIP];
  for(int b=0;b<B;b++){ a0[b]=0.0f; a1[b]=0.0f; }
  const __m256i m0f=_mm256_set1_epi8(0x0f), m03=_mm256_set1_epi8(0x03);
  const __m256i shuf01=_mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
  const __m256i shuf23=_mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
  const __m256i shuf45=_mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
  const __m256i shuf67=_mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
  const int nb=K/QK_K;
  for(int i=0;i<nb;i++){
    const float d0=f16_fast(x0[i].d), d1=f16_fast(x1[i].d);
    const uint8_t *ql0=x0[i].ql, *qh0=x0[i].qh;
    const uint8_t *ql1=x1[i].ql, *qh1=x1[i].qh;
    __builtin_prefetch(x0+i+1,0,0); __builtin_prefetch(x1+i+1,0,0);
    const __m256i sc0_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x0[i].scales));
    const __m256i sc1_all=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x1[i].scales));
    __m256i acc0[CWEN_BCOL_STRIP], acc1[CWEN_BCOL_STRIP];
    for(int b=0;b<B;b++){
      acc0[b]=_mm256_setzero_si256(); acc1[b]=_mm256_setzero_si256();
    }
    for(int half=0;half<2;half++){
      const int hq=half*128;
      const __m256i sc0_h=_mm256_broadcastsi128_si256(half?_mm256_extracti128_si256(sc0_all,1):_mm256_castsi256_si128(sc0_all));
      const __m256i sc1_h=_mm256_broadcastsi128_si256(half?_mm256_extracti128_si256(sc1_all,1):_mm256_castsi256_si128(sc1_all));
      const __m256i q0a=_mm256_loadu_si256((const __m256i*)ql0), q0b=_mm256_loadu_si256((const __m256i*)(ql0+32));
      const __m256i h0v=_mm256_loadu_si256((const __m256i*)qh0);
      const __m256i q1a=_mm256_loadu_si256((const __m256i*)ql1), q1b=_mm256_loadu_si256((const __m256i*)(ql1+32));
      const __m256i h1v=_mm256_loadu_si256((const __m256i*)qh1);
      q6k_bcol_step_q8k(_mm256_or_si256(_mm256_and_si256(q0a,m0f),_mm256_slli_epi16(_mm256_and_si256(h0v,m03),4)),
                        _mm256_or_si256(_mm256_and_si256(q1a,m0f),_mm256_slli_epi16(_mm256_and_si256(h1v,m03),4)),
                        _mm256_shuffle_epi8(sc0_h,shuf01),_mm256_shuffle_epi8(sc1_h,shuf01),qx,nb,i,hq+0,acc0,acc1,B);
      q6k_bcol_step_q8k(_mm256_or_si256(_mm256_and_si256(q0b,m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,2),m03),4)),
                        _mm256_or_si256(_mm256_and_si256(q1b,m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,2),m03),4)),
                        _mm256_shuffle_epi8(sc0_h,shuf23),_mm256_shuffle_epi8(sc1_h,shuf23),qx,nb,i,hq+32,acc0,acc1,B);
      q6k_bcol_step_q8k(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0a,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,4),m03),4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1a,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,4),m03),4)),
                        _mm256_shuffle_epi8(sc0_h,shuf45),_mm256_shuffle_epi8(sc1_h,shuf45),qx,nb,i,hq+64,acc0,acc1,B);
      q6k_bcol_step_q8k(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0b,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h0v,6),m03),4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1b,4),m0f),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h1v,6),m03),4)),
                        _mm256_shuffle_epi8(sc0_h,shuf67),_mm256_shuffle_epi8(sc1_h,shuf67),qx,nb,i,hq+96,acc0,acc1,B);
      ql0+=64; qh0+=32; ql1+=64; qh1+=32;
    }
    for(int b=0;b<B;b++){
      const block_q8_K *yb=qx+(size_t)b*nb+i;
      const __m256i bsums=_mm256_loadu_si256((const __m256i*)yb->bsums);
      int32_t s0=hsum256_epi32(_mm256_sub_epi32(acc0[b],_mm256_slli_epi32(_mm256_madd_epi16(sc0_all,bsums),5)));
      int32_t s1=hsum256_epi32(_mm256_sub_epi32(acc1[b],_mm256_slli_epi32(_mm256_madd_epi16(sc1_all,bsums),5)));
      a0[b]+=d0*yb->d*(float)s0;
      a1[b]+=d1*yb->d*(float)s1;
    }
  }
  for(int b=0;b<B;b++){
    Y[(size_t)b*ys+0]=a0[b];
    Y[(size_t)b*ys+1]=a1[b];
  }
}

/* Strip-chunking dispatch macro: chunks any B>=2 in strips of CWEN_BCOL_STRIP
   inside the row loop so weight rows stay L1d-hot and B=9 never falls off a cliff. */
#if defined(CWEN_AVX512)
#define GEMVB_STRIP_DISPATCH(B, call_n, call_1) do{ \
  int _b0=0; \
  for(;_b0+8<=(B);_b0+=8) call_n(_b0, 8); \
  switch((B)-_b0){ \
    case 1: call_1(_b0); break; \
    case 2: call_n(_b0, 2); break; \
    case 3: call_n(_b0, 3); break; \
    case 4: call_n(_b0, 4); break; \
    case 5: call_n(_b0, 5); break; \
    case 6: call_n(_b0, 6); break; \
    case 7: call_n(_b0, 7); break; \
    default: break; \
  } \
}while(0)
#else
#define GEMVB_STRIP_DISPATCH(B, call_n, call_1) do{ \
  int _b0=0; \
  for(;_b0+4<=(B);_b0+=4) call_n(_b0, 4); \
  switch((B)-_b0){ \
    case 1: call_1(_b0); break; \
    case 2: call_n(_b0, 2); break; \
    case 3: call_n(_b0, 3); break; \
    default: break; \
  } \
}while(0)
#endif
#endif /* __AVX2__ && !CWEN_NO_BCOL */

/* Batched gemv: Y[b*ys+j] = row j of W dotted against activation column b.
   Strip-chunked 2-row x B-col unpack-once kernels keep weights L1-hot across
   strips and share activation loads across row pairs on both AVX2 and AVX-512. */
static void CWEN_HOT
gemvb(const Tensor *Wt, const float *X, int xs, float *Y, int ys, int B) {
  if(B==1){ gemv(Wt,X,Y); return; }
  int M=Wt->ne1, K=Wt->ne0;
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int use_omp=gemv_use_omp(M,K);
#if defined(__AVX2__) && !defined(CWEN_NO_BCOL)
  if(Wt->type==T_Q4_0){
    const block_q4_0 *base=(const block_q4_0*)Wt->data;
    int nb=K/QK4;
    size_t rb=row_bytes(T_Q4_0,K);
    if(g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
          }
          const block_q4_0 *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q40Q_N(b0, bn) dot_q4_2row_bcol_q8(r0->qs,&r0->d,r1->qs,&r1->d,sizeof(block_q4_0),sizeof(block_q4_0)/2, \
                                            Q8act_blk+(size_t)(b0)*nb,nb,Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q40Q_1(b0) dot_q4_0_2row_q8(r0,r1,Q8act_blk+(size_t)(b0)*nb,nb,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q40Q_N,_Q40Q_1);
#undef _Q40Q_N
#undef _Q40Q_1
        } else {
          for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_0_q8(base+(size_t)i*nb,Q8act_blk+(size_t)b*nb,nb);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        const block_q4_0 *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q40_N(b0, bn) dot_q4_2row_bcol(r0->qs,&r0->d,r1->qs,&r1->d,sizeof(block_q4_0),sizeof(block_q4_0)/2, \
                                        X+(size_t)(b0)*xs,xs,nb,Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q40_1(b0) dot_q4_0_2row(r0,r1,X+(size_t)(b0)*xs,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
        GEMVB_STRIP_DISPATCH(B,_Q40_N,_Q40_1);
#undef _Q40_N
#undef _Q40_1
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_0(base+(size_t)i*nb,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q4_0RS){
    int nb=(int)q4r_nb(K);
    const uint8_t *qs=(const uint8_t*)Wt->data;
    const uint16_t *sc=(const uint16_t*)Wt->scales;
    size_t rqs=(size_t)nb*16, rsc=(size_t)nb;
    if(g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
            cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
          }
          const uint8_t *qa=qs+(size_t)i*rqs, *qb=qs+(size_t)(i+1)*rqs;
          const uint16_t *sa=sc+(size_t)i*rsc, *sb=sc+(size_t)(i+1)*rsc;
#define _Q4RSQ_N(b0, bn) dot_q4_2row_bcol_q8(qa,sa,qb,sb,16,1,Q8act_blk+(size_t)(b0)*nb,nb, \
                                             Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q4RSQ_1(b0) dot_q4_0rs_2row_q8(qa,sa,qb,sb,Q8act_blk+(size_t)(b0)*nb,nb,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q4RSQ_N,_Q4RSQ_1);
#undef _Q4RSQ_N
#undef _Q4RSQ_1
        } else {
          for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_0rs_q8(qs+(size_t)i*rqs,sc+(size_t)i*rsc,Q8act_blk+(size_t)b*nb,nb);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
          cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
        }
        const uint8_t *qa=qs+(size_t)i*rqs, *qb=qs+(size_t)(i+1)*rqs;
        const uint16_t *sa=sc+(size_t)i*rsc, *sb=sc+(size_t)(i+1)*rsc;
#define _Q4RS_N(b0, bn) dot_q4_2row_bcol(qa,sa,qb,sb,16,1,X+(size_t)(b0)*xs,xs,nb, \
                                         Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q4RS_1(b0) dot_q4_0rs_2row(qa,sa,qb,sb,X+(size_t)(b0)*xs,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
        GEMVB_STRIP_DISPATCH(B,_Q4RS_N,_Q4RS_1);
#undef _Q4RS_N
#undef _Q4RS_1
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_0rs(qs+(size_t)i*rqs,sc+(size_t)i*rsc,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q4_0RSI){
    int nb=(int)q4r_nb(K);
    const uint8_t *qs=(const uint8_t*)Wt->data;
    const uint16_t *sc=(const uint16_t*)Wt->scales;
    size_t rqs=q4rsi_row_qs(K), rsc=(size_t)nb*2;
    int side=Wt->pair_side;
    if(g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
            cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
          }
          const uint8_t *qa=qs+(size_t)i*rqs+(size_t)side*16, *qb=qs+(size_t)(i+1)*rqs+(size_t)side*16;
          const uint16_t *sa=sc+(size_t)i*rsc+side, *sb=sc+(size_t)(i+1)*rsc+side;
#define _Q4RSIQ_N(b0, bn) dot_q4_2row_bcol_q8(qa,sa,qb,sb,32,2,Q8act_blk+(size_t)(b0)*nb,nb, \
                                              Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q4RSIQ_1(b0) dot_q4_0rsi_2row_q8(qs+(size_t)i*rqs,sc+(size_t)i*rsc, \
                                          qs+(size_t)(i+1)*rqs,sc+(size_t)(i+1)*rsc, \
                                          side,Q8act_blk+(size_t)(b0)*nb,nb, \
                                          Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q4RSIQ_N,_Q4RSIQ_1);
#undef _Q4RSIQ_N
#undef _Q4RSIQ_1
        } else {
          for(int b=0;b<B;b++)
            Y[(size_t)b*ys+i]=dot_q4_0rsi_q8(qs+(size_t)i*rqs,sc+(size_t)i*rsc,side,Q8act_blk+(size_t)b*nb,nb);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w(qs+(size_t)(i+pfd)*rqs);
          cwen_pf_w(qs+(size_t)(i+pfd+1)*rqs);
        }
        const uint8_t *qa=qs+(size_t)i*rqs+(size_t)side*16, *qb=qs+(size_t)(i+1)*rqs+(size_t)side*16;
        const uint16_t *sa=sc+(size_t)i*rsc+side, *sb=sc+(size_t)(i+1)*rsc+side;
#define _Q4RSI_N(b0, bn) dot_q4_2row_bcol(qa,sa,qb,sb,32,2,X+(size_t)(b0)*xs,xs,nb, \
                                          Y+(size_t)(b0)*ys+i,ys,Y+(size_t)(b0)*ys+i+1,ys,bn)
#define _Q4RSI_1(b0) do{ \
          Y[(size_t)(b0)*ys+i]=dot_q4_0rsi(qs+(size_t)i*rqs,sc+(size_t)i*rsc,side,X+(size_t)(b0)*xs,K); \
          Y[(size_t)(b0)*ys+i+1]=dot_q4_0rsi(qs+(size_t)(i+1)*rqs,sc+(size_t)(i+1)*rsc,side,X+(size_t)(b0)*xs,K); \
        }while(0)
        GEMVB_STRIP_DISPATCH(B,_Q4RSI_N,_Q4RSI_1);
#undef _Q4RSI_N
#undef _Q4RSI_1
      } else {
        for(int b=0;b<B;b++)
          Y[(size_t)b*ys+i]=dot_q4_0rsi(qs+(size_t)i*rqs,sc+(size_t)i*rsc,side,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q4_1){
    const block_q4_1 *base=(const block_q4_1*)Wt->data;
    int nb=K/QK4;
    size_t rb=row_bytes(T_Q4_1,K);
    if(g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
          }
          const block_q4_1 *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q41Q_N(b0, bn) dot_q4_1_2row_bcol_q8(r0,r1,Q8act_blk+(size_t)(b0)*nb,nb,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q41Q_1(b0) dot_q4_1_2row_q8(r0,r1,Q8act_blk+(size_t)(b0)*nb,nb,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q41Q_N,_Q41Q_1);
#undef _Q41Q_N
#undef _Q41Q_1
        } else {
          for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_1_q8(base+(size_t)i*nb,Q8act_blk+(size_t)b*nb,nb);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        const block_q4_1 *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q41_N(b0, bn) dot_q4_1_2row_bcol(r0,r1,X+(size_t)(b0)*xs,xs,nb,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q41_1(b0) dot_q4_1_2row(r0,r1,X+(size_t)(b0)*xs,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
        GEMVB_STRIP_DISPATCH(B,_Q41_N,_Q41_1);
#undef _Q41_N
#undef _Q41_1
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q4_1(base+(size_t)i*nb,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q5_K){
    const block_q5_K *base=(const block_q5_K*)Wt->data;
    int nb=K/QK_K;
    size_t rb=row_bytes(T_Q5_K,K);
    if(g_fast_int8 && !g_dynamic_int8 && nb<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
          }
          const block_q5_K *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q5KQ_N(b0, bn) dot_q5_K_2row_bcol_q8k(r0,r1,Q8k_act_blk+(size_t)(b0)*nb,K,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q5KQ_1(b0) dot_q5_K_2row_q8k(r0,r1,Q8k_act_blk+(size_t)(b0)*nb,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q5KQ_N,_Q5KQ_1);
#undef _Q5KQ_N
#undef _Q5KQ_1
        } else {
          for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q5_K_q8k(base+(size_t)i*nb,Q8k_act_blk+(size_t)b*nb,K);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        const block_q5_K *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q5K_N(b0, bn) dot_q5_2row_bcol(r0,r1,X+(size_t)(b0)*xs,xs,K,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q5K_1(b0) do{ \
          Y[(size_t)(b0)*ys+i]=dot_q5_K(r0,X+(size_t)(b0)*xs,K); \
          Y[(size_t)(b0)*ys+i+1]=dot_q5_K(r1,X+(size_t)(b0)*xs,K); \
        }while(0)
        GEMVB_STRIP_DISPATCH(B,_Q5K_N,_Q5K_1);
#undef _Q5K_N
#undef _Q5K_1
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q5_K(base+(size_t)i*nb,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q6_K){
    const block_q6_K *base=(const block_q6_K*)Wt->data;
    int nb=K/QK_K;
    size_t rb=row_bytes(T_Q6_K,K);
    if(g_fast_int8 && !g_dynamic_int8 && nb<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX){
      quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
      for(int i=0;i<M;i+=2){
        if(i+1<M){
          if(i+pfd+1<M){
            cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
          }
          const block_q6_K *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q6KQ_N(b0, bn) dot_q6_K_2row_bcol_q8k(r0,r1,Q8k_act_blk+(size_t)(b0)*nb,K,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q6KQ_1(b0) dot_q6_K_2row_q8k(r0,r1,Q8k_act_blk+(size_t)(b0)*nb,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
          GEMVB_STRIP_DISPATCH(B,_Q6KQ_N,_Q6KQ_1);
#undef _Q6KQ_N
#undef _Q6KQ_1
        } else {
          for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q6_K_q8k(base+(size_t)i*nb,Q8k_act_blk+(size_t)b*nb,K);
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(i+pfd+1<M){
          cwen_pf_w((const char*)base+(size_t)(i+pfd)*rb);
          cwen_pf_w((const char*)base+(size_t)(i+pfd+1)*rb);
        }
        const block_q6_K *r0=base+(size_t)i*nb, *r1=base+(size_t)(i+1)*nb;
#define _Q6K_N(b0, bn) dot_q6_2row_bcol(r0,r1,X+(size_t)(b0)*xs,xs,K,Y+(size_t)(b0)*ys+i,ys,bn)
#define _Q6K_1(b0) dot_q6_K_2row(r0,r1,X+(size_t)(b0)*xs,K,Y+(size_t)(b0)*ys+i,Y+(size_t)(b0)*ys+i+1)
        GEMVB_STRIP_DISPATCH(B,_Q6K_N,_Q6K_1);
#undef _Q6K_N
#undef _Q6K_1
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q6_K(base+(size_t)i*nb,X+(size_t)b*xs,K);
      }
    }
    return;
  }
#endif /* __AVX2__ && !CWEN_NO_BCOL */
  if(Wt->type==T_Q4_0R4){
    int nb=(int)q4r_nb(K), ng=M/4;
    const block_q4_0r4 *w=(const block_q4_0r4*)Wt->data;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX;
    if(fast) quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      int i=g*4;
      const block_q4_0r4 *wg=w+(size_t)g*nb;
      if(fast){
#if defined(__AVX2__)
        for(int b0=0;b0<B;b0+=8){
          int bn=B-b0; if(bn>8) bn=8;
          if(bn>=2) dot_q4_0r4_4row_bcol_q8(wg, Q8act_blk+(size_t)b0*nb, nb, Y+(size_t)b0*ys+i, ys, bn);
          else {
            float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
            dot_q4_0r4_4row_q8(wg, Q8act_blk+(size_t)b0*nb, nb, &r0,&r1,&r2,&r3);
            float *yb=Y+(size_t)b0*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
          }
        }
#else
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          dot_q4_0r4_4row_q8(wg, Q8act_blk+(size_t)b*nb, nb, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
#endif
      } else {
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          dot_q4_0r4_4row(wg, X+(size_t)b*xs, K, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
      }
    }
    return;
  }
  if(Wt->type==T_Q4_1R4){
    int nb=(int)q4r_nb(K), n32=K/32, ng=M/4;
    const block_q4_1r4 *w=(const block_q4_1r4*)Wt->data;
    int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX;
    int use_sy=(!fast && n32<=1024 && B<=SPEC_BMAX);
    if(fast) quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
    else if(use_sy) for(int b=0;b<B;b++) compute_sy_buf(X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      int i=g*4;
      const block_q4_1r4 *wg=w+(size_t)g*nb;
      if(fast){
#if defined(__AVX2__) && defined(__F16C__)
        for(int b0=0;b0<B;b0+=8){
          int bn=B-b0; if(bn>8) bn=8;
          if(bn>=2) dot_q4_1r4_4row_bcol_q8(wg, Q8act_blk+(size_t)b0*nb, nb, Y+(size_t)b0*ys+i, ys, bn);
          else {
            float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
            dot_q4_1r4_4row_q8(wg, Q8act_blk+(size_t)b0*nb, nb, &r0,&r1,&r2,&r3);
            float *yb=Y+(size_t)b0*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
          }
        }
#else
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          dot_q4_1r4_4row_q8(wg, Q8act_blk+(size_t)b*nb, nb, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
#endif
      } else {
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          if(use_sy) dot_q4_1r4_4row_sy(wg, X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, K, &r0,&r1,&r2,&r3);
          else       dot_q4_1r4_4row(wg, X+(size_t)b*xs, K, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
      }
    }
    return;
  }
  if(Wt->type==T_Q4_KR2){
    int nbk=K/QK_K, n32=K/32, ng=M/2;
    const block_q4_kr2 *w=(const block_q4_kr2*)Wt->data;
    int fast=g_fast_int8 && nbk<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX;
    int use_sy=(!fast && n32<=1024 && B<=SPEC_BMAX);
    if(fast) quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
    else if(use_sy) for(int b=0;b<B;b++) compute_sy_buf(X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      int i=g*2;
      if(fast){
#if defined(__AVX2__)
        const block_q4_kr2 *wg=w+(size_t)g*nbk;
        for(int b0=0;b0<B;b0+=8){
          int bn=B-b0; if(bn>8) bn=8;
          if(bn>=2) dot_q4_kr2_2row_bcol_q8k(wg, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, ys, bn);
          else      dot_q4_kr2_2row_q8k(wg, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, Y+(size_t)b0*ys+i+1);
        }
#else
        for(int b=0;b<B;b++) dot_q4_kr2_2row_q8k(w+(size_t)g*nbk, Q8k_act_blk+(size_t)b*nbk, K, Y+(size_t)b*ys+i, Y+(size_t)b*ys+i+1);
#endif
      } else {
        for(int b=0;b<B;b++){
          if(use_sy) dot_q4_kr2_2row_sy(w+(size_t)g*nbk, X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, K, &Y[(size_t)b*ys+i], &Y[(size_t)b*ys+i+1]);
          else {
            Y[(size_t)b*ys+i]  =dot_q4_kr2_row(w+(size_t)g*nbk,0,X+(size_t)b*xs,K);
            Y[(size_t)b*ys+i+1]=dot_q4_kr2_row(w+(size_t)g*nbk,1,X+(size_t)b*xs,K);
          }
        }
      }
    }
    return;
  }
  if(Wt->type==T_Q5_KR2){
    int nbk=K/QK_K, n32=K/32, ng=M/2;
    const block_q5_kr2 *w=(const block_q5_kr2*)Wt->data;
    int fast=g_fast_int8 && !g_dynamic_int8 && nbk<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX;
    int use_sy=(!fast && n32<=1024 && B<=SPEC_BMAX);
    if(fast) quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
    else if(use_sy) for(int b=0;b<B;b++) compute_sy_buf(X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, n32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      int i=g*2;
      if(fast){
#if defined(__AVX2__)
        const block_q5_kr2 *wg=w+(size_t)g*nbk;
        for(int b0=0;b0<B;b0+=8){
          int bn=B-b0; if(bn>8) bn=8;
          if(bn>=2) dot_q5_kr2_2row_bcol_q8k(wg, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, ys, bn);
          else      dot_q5_kr2_2row_q8k(wg, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, Y+(size_t)b0*ys+i+1);
        }
#else
        for(int b=0;b<B;b++) dot_q5_kr2_2row_q8k(w+(size_t)g*nbk, Q8k_act_blk+(size_t)b*nbk, K, Y+(size_t)b*ys+i, Y+(size_t)b*ys+i+1);
#endif
      } else {
        for(int b=0;b<B;b++){
          if(use_sy) dot_q5_kr2_2row_sy(w+(size_t)g*nbk, X+(size_t)b*xs, Sy_act_blk+(size_t)b*1024, K, &Y[(size_t)b*ys+i], &Y[(size_t)b*ys+i+1]);
          else {
            Y[(size_t)b*ys+i]  =dot_q5_kr2_row(w+(size_t)g*nbk,0,X+(size_t)b*xs,K);
            Y[(size_t)b*ys+i+1]=dot_q5_kr2_row(w+(size_t)g*nbk,1,X+(size_t)b*xs,K);
          }
        }
      }
    }
    return;
  }
  if(Wt->type==T_Q8_0R4){
    int nb=(int)q4r_nb(K), ng=M/4;
    const block_q8_0r4 *w=(const block_q8_0r4*)Wt->data;
    int fast=g_fast_int8 && !g_dynamic_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX;
    if(fast) quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int g=0;g<ng;g++){
      int i=g*4;
      const block_q8_0r4 *wg=w+(size_t)g*nb;
      if(fast){
#if defined(__AVX2__)
        for(int b0=0;b0<B;b0+=8){
          int bn=B-b0; if(bn>8) bn=8;
          if(bn>=2) dot_q8_0r4_4row_bcol_q8(wg, Q8act_blk+(size_t)b0*nb, nb, Y+(size_t)b0*ys+i, ys, bn);
          else {
            float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
            dot_q8_0r4_4row_q8(wg, Q8act_blk+(size_t)b0*nb, nb, &r0,&r1,&r2,&r3);
            float *yb=Y+(size_t)b0*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
          }
        }
#else
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          dot_q8_0r4_4row_q8(wg, Q8act_blk+(size_t)b*nb, nb, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
#endif
      } else {
        for(int b=0;b<B;b++){
          float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
          dot_q8_0r4_4row(wg, X+(size_t)b*xs, K, &r0,&r1,&r2,&r3);
          float *yb=Y+(size_t)b*ys+i; yb[0]=r0; yb[1]=r1; yb[2]=r2; yb[3]=r3;
        }
      }
    }
    return;
  }
  if(Wt->type==T_Q4_K){
    int nbk=K/QK_K;
    const block_q4_K *base=(const block_q4_K*)Wt->data;
    int fast=g_fast_int8 && nbk<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX;
    if(fast) quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(fast){
#if defined(__AVX2__)
          const block_q4_K *r0=base+(size_t)i*nbk, *r1=base+(size_t)(i+1)*nbk;
          for(int b0=0;b0<B;b0+=8){
            int bn=B-b0; if(bn>8) bn=8;
            if(bn>=2) dot_q4_K_2row_bcol_q8k(r0, r1, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, ys, bn);
            else      dot_q4_K_2row_q8k(r0, r1, Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, Y+(size_t)b0*ys+i+1);
          }
#else
          for(int b=0;b<B;b++) dot_q4_K_2row_q8k(base+(size_t)i*nbk, base+(size_t)(i+1)*nbk, Q8k_act_blk+(size_t)b*nbk, K, Y+(size_t)b*ys+i, Y+(size_t)b*ys+i+1);
#endif
        } else {
          for(int b=0;b<B;b++){
            Y[(size_t)b*ys+i]  =dot_q4_K(base+(size_t)i*nbk, X+(size_t)b*xs, K);
            Y[(size_t)b*ys+i+1]=dot_q4_K(base+(size_t)(i+1)*nbk, X+(size_t)b*xs, K);
          }
        }
      } else {
        for(int b=0;b<B;b++)
          Y[(size_t)b*ys+i]=fast?dot_q4_K_q8k(base+(size_t)i*nbk,Q8k_act_blk+(size_t)b*nbk,K)
                                :dot_q4_K(base+(size_t)i*nbk,X+(size_t)b*xs,K);
      }
    }
    return;
  }
  if(Wt->type==T_Q6_KRS){
    int nbk=K/QK_K;
    const uint8_t *qs=(const uint8_t*)Wt->data;
    const block_q6_krs_sc *sc=(const block_q6_krs_sc*)Wt->scales;
    int fast=g_fast_int8 && !g_dynamic_int8 && nbk<=MAX_Q8_K_ACT_BLK && B<=SPEC_BMAX;
    if(fast) quant_x_q8_K_blk(X,xs,Q8k_act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i+=2){
      if(i+1<M){
        if(fast){
#if defined(__AVX2__)
          for(int b0=0;b0<B;b0+=8){
            int bn=B-b0; if(bn>8) bn=8;
            if(bn>=2) dot_q6_krs_2row_bcol_q8k(qs+(size_t)i*K, sc+(size_t)i*nbk,
                                               qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk,
                                               Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, ys, bn);
            else      dot_q6_krs_2row_q8k(qs+(size_t)i*K, sc+(size_t)i*nbk,
                                          qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk,
                                          Q8k_act_blk+(size_t)b0*nbk, K, Y+(size_t)b0*ys+i, Y+(size_t)b0*ys+i+1);
          }
#else
          for(int b=0;b<B;b++) dot_q6_krs_2row_q8k(qs+(size_t)i*K, sc+(size_t)i*nbk,
                                                   qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk,
                                                   Q8k_act_blk+(size_t)b*nbk, K, Y+(size_t)b*ys+i, Y+(size_t)b*ys+i+1);
#endif
        } else {
          for(int b=0;b<B;b++){
            Y[(size_t)b*ys+i]  =dot_q6_krs(qs+(size_t)i*K, sc+(size_t)i*nbk, X+(size_t)b*xs, K);
            Y[(size_t)b*ys+i+1]=dot_q6_krs(qs+(size_t)(i+1)*K, sc+(size_t)(i+1)*nbk, X+(size_t)b*xs, K);
          }
        }
      } else {
        for(int b=0;b<B;b++) Y[(size_t)b*ys+i]=dot_q6_krs(qs+(size_t)i*K, sc+(size_t)i*nbk, X+(size_t)b*xs, K);
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
  for(int i=0;i<M;i++){
    gemv_pf_row(Wt,i,pfd,M);
    const float *xb=X;
    for(int b=0;b<B;b++,xb+=xs) Y[(size_t)b*ys+i]=gemv_row(Wt,xb,i);
  }
}

/* residual: x += delta  (static inline, globals or pointers) */
static inline void residual_add(float *dst, const float *delta, int n) {
#if defined(CWEN_AVX512)
  for(int i=0;i<n;i+=16)
    store_pad16(dst,n,i,_mm512_add_ps(load_pad16(dst,n,i),load_pad16(delta,n,i)));
#elif defined(__AVX2__)
  int i=0;
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(dst+i,_mm256_add_ps(_mm256_loadu_ps(dst+i),_mm256_loadu_ps(delta+i)));
  for(;i<n;i++) dst[i]+=delta[i];
#else
  for(int i=0;i<n;i++) dst[i]+=delta[i];
#endif
}
/* silu(a)*b into a, serial by default (NO_SILU_OMP=1): GOMP fork > elementwise work. */
static inline void silu_mul(float *a, const float *b, int n) {
#if !CWEN_IDEA_NO_SILU_OMP
  if(n>=1024){
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i=0;i<n;i++) a[i]=silu_one(a[i])*b[i];
    return;
  }
#endif
#if defined(CWEN_AVX512)
  for(int i=0;i<n;i+=16)
    store_pad16(a,n,i,_mm512_mul_ps(silu512(load_pad16(a,n,i)),load_pad16(b,n,i)));
#elif defined(__AVX2__)
  int i=0;
  for(;i+16<=n;i+=16){
    __m256 a0=_mm256_loadu_ps(a+i),   a1=_mm256_loadu_ps(a+i+8);
    __m256 b0=_mm256_loadu_ps(b+i),   b1=_mm256_loadu_ps(b+i+8);
    _mm256_storeu_ps(a+i,  _mm256_mul_ps(silu256(a0),b0));
    _mm256_storeu_ps(a+i+8,_mm256_mul_ps(silu256(a1),b1));
  }
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(a+i,_mm256_mul_ps(silu256(_mm256_loadu_ps(a+i)),_mm256_loadu_ps(b+i)));
  for(;i<n;i++) a[i]=silu_one(a[i])*b[i];
#else
  for(int i=0;i<n;i++) a[i]=silu_one(a[i])*b[i];
#endif
}

/* Single-row GEMV using pre-quantized Q8_0 activations when available. */
static inline float
gemv_row_q8(const Tensor *W, const float *restrict x,
            const block_q8_act *restrict qx, int i) {
  if(!qx) return gemv_row(W,x,i);
  int K=W->ne0;
  int nb=K/QK4;
  switch(W->type){
    case T_Q4_0:
      return dot_q4_0_q8((const block_q4_0*)W->data+(size_t)i*nb, qx, nb);
    case T_Q4_0RS:
      return dot_q4_0rs_q8((const uint8_t*)W->data+(size_t)i*((size_t)nb*16),
                           (const uint16_t*)W->scales+(size_t)i*nb, qx, nb);
    case T_Q4_0RSI:
      return dot_q4_0rsi_q8((const uint8_t*)W->data+(size_t)i*q4rsi_row_qs(K),
                            (const uint16_t*)W->scales+(size_t)i*((size_t)nb*2),
                            W->pair_side, qx, nb);
    case T_Q4_1:
      return dot_q4_1_q8((const block_q4_1*)W->data+(size_t)i*nb, qx, nb);
    default:
      return gemv_row(W,x,i);
  }
}

/* Two same-shape mats over one activation, row-locked: an interleaved CWENR v4
   pair (single data blob, A|B halves) or two split Q4_0RS streams. */
static inline int dual_mat_ok(const Tensor *Wa, const Tensor *Wb) {
  return (Wa->type==T_Q4_0RSI && Wb->type==T_Q4_0RSI && Wa->data==Wb->data) ||
         (Wa->type==T_Q4_0RS && Wb->type==T_Q4_0RS);
}
static void CWEN_HOT
gemv_dual_same_shape(const Tensor *Wa, const Tensor *Wb,
                     const float *restrict x, float *restrict ya, float *restrict yb) {
  int M=Wa->ne1, K=Wa->ne0;
  int il=(Wa->type==T_Q4_0RSI);
  int nb=(int)q4r_nb(K);
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  size_t rqs=il?q4rsi_row_qs(K):((size_t)nb*16);
  size_t rsc=il?((size_t)nb*2):(size_t)nb;
  const uint8_t *qa=(const uint8_t*)Wa->data, *qb=il?NULL:(const uint8_t*)Wb->data;
  const uint16_t *sa=(const uint16_t*)Wa->scales, *sb=il?NULL:(const uint16_t*)Wb->scales;
  int fast=g_fast_int8 && nb<=MAX_Q8_ACT_BLK;
  if(fast) quant_x_q8_0(x,Q8act,K);
  int use_omp=gemv_use_omp(M,K);
  if(fast && il){
    int M2=M&~1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M2;i+=2){
      if(i+pfd+1<M){
        cwen_pf_w(qa+(size_t)(i+pfd)*rqs);
        cwen_pf_w(qa+(size_t)(i+pfd+1)*rqs);
      }
      dot_q4_0rsi_2mat_2row_q8(qa+(size_t)i*rqs,sa+(size_t)i*rsc,
                               qa+(size_t)(i+1)*rqs,sa+(size_t)(i+1)*rsc,
                               Q8act,nb,ya+i,yb+i,ya+i+1,yb+i+1);
    }
    if(M2<M)
      dot_q4_0rsi_2mat_q8(qa+(size_t)M2*rqs,sa+(size_t)M2*rsc,Q8act,nb,ya+M2,yb+M2);
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
  for(int i=0;i<M;i++){
    if(i+pfd<M){
      cwen_pf_w(qa+(size_t)(i+pfd)*rqs);
      if(!il) cwen_pf_w(qb+(size_t)(i+pfd)*rqs);
    }
    if(fast){
      if(il) dot_q4_0rsi_2mat_q8(qa+(size_t)i*rqs,sa+(size_t)i*rsc,Q8act,nb,ya+i,yb+i);
      else   dot_q4_0rs_2row_q8(qa+(size_t)i*rqs,sa+(size_t)i*rsc,
                                qb+(size_t)i*rqs,sb+(size_t)i*rsc,Q8act,nb,ya+i,yb+i);
    } else {
      if(il) dot_q4_0rsi_2mat(qa+(size_t)i*rqs,sa+(size_t)i*rsc,x,K,ya+i,yb+i);
      else   dot_q4_0rs_2mat(qa+(size_t)i*rqs,sa+(size_t)i*rsc,
                             qb+(size_t)i*rqs,sb+(size_t)i*rsc,x,K,ya+i,yb+i);
    }
  }
}

/* Batched dual-mat gemv for paired T_Q4_0RSI / T_Q4_0RS: streams interleaved
   weights once across all B columns instead of twice (ffn_gate+up, wk+wv). */
static void CWEN_HOT
gemvb_dual_same_shape(const Tensor *Wa, const Tensor *Wb,
                      const float *X, int xs,
                      float *YA, int yas, float *YB, int ybs, int B) {
  if(B==1){ gemv_dual_same_shape(Wa,Wb,X,YA,YB); return; }
  int M=Wa->ne1, K=Wa->ne0;
  int il=(Wa->type==T_Q4_0RSI);
  int nb=(int)q4r_nb(K);
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  size_t rqs=il?q4rsi_row_qs(K):((size_t)nb*16);
  size_t rsc=il?((size_t)nb*2):(size_t)nb;
  const uint8_t *qa=(const uint8_t*)Wa->data, *qb=il?NULL:(const uint8_t*)Wb->data;
  const uint16_t *sa=(const uint16_t*)Wa->scales, *sb=il?NULL:(const uint16_t*)Wb->scales;
  int use_omp=gemv_use_omp(M,K);
#if defined(__AVX2__) && !defined(CWEN_NO_BCOL)
  if(g_fast_int8 && nb<=MAX_Q8_ACT_BLK && B<=SPEC_BMAX){
    quant_x_q8_0_blk(X,xs,Q8act_blk,K,B);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
    for(int i=0;i<M;i++){
      if(i+pfd<M){
        cwen_pf_w(qa+(size_t)(i+pfd)*rqs);
        if(!il) cwen_pf_w(qb+(size_t)(i+pfd)*rqs);
      }
      if(il){
        const uint8_t *qrow=qa+(size_t)i*rqs;
        const uint16_t *srow=sa+(size_t)i*rsc;
#define _DUALIQ_N(b0, bn) dot_q4_2row_bcol_q8(qrow,srow,qrow+16,srow+1,32,2, \
                                              Q8act_blk+(size_t)(b0)*nb,nb,YA+(size_t)(b0)*yas+i,yas,YB+(size_t)(b0)*ybs+i,ybs,bn)
#define _DUALIQ_1(b0) dot_q4_0rsi_2mat_q8(qrow,srow,Q8act_blk+(size_t)(b0)*nb,nb,YA+(size_t)(b0)*yas+i,YB+(size_t)(b0)*ybs+i)
        GEMVB_STRIP_DISPATCH(B,_DUALIQ_N,_DUALIQ_1);
#undef _DUALIQ_N
#undef _DUALIQ_1
      } else {
        const uint8_t *qar=qa+(size_t)i*rqs, *qbr=qb+(size_t)i*rqs;
        const uint16_t *sar=sa+(size_t)i*rsc, *sbr=sb+(size_t)i*rsc;
#define _DUALSQ_N(b0, bn) dot_q4_2row_bcol_q8(qar,sar,qbr,sbr,16,1, \
                                              Q8act_blk+(size_t)(b0)*nb,nb,YA+(size_t)(b0)*yas+i,yas,YB+(size_t)(b0)*ybs+i,ybs,bn)
#define _DUALSQ_1(b0) dot_q4_0rs_2row_q8(qar,sar,qbr,sbr,Q8act_blk+(size_t)(b0)*nb,nb,YA+(size_t)(b0)*yas+i,YB+(size_t)(b0)*ybs+i)
        GEMVB_STRIP_DISPATCH(B,_DUALSQ_N,_DUALSQ_1);
#undef _DUALSQ_N
#undef _DUALSQ_1
      }
    }
    return;
  }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp)
#endif
  for(int i=0;i<M;i++){
    if(i+pfd<M){
      cwen_pf_w(qa+(size_t)(i+pfd)*rqs);
      if(!il) cwen_pf_w(qb+(size_t)(i+pfd)*rqs);
    }
#if defined(__AVX2__) && !defined(CWEN_NO_BCOL)
    if(il){
      const uint8_t *qrow=qa+(size_t)i*rqs;
      const uint16_t *srow=sa+(size_t)i*rsc;
#define _DUALI_N(b0, bn) dot_q4_2row_bcol(qrow,srow,qrow+16,srow+1,32,2, \
                                          X+(size_t)(b0)*xs,xs,nb,YA+(size_t)(b0)*yas+i,yas,YB+(size_t)(b0)*ybs+i,ybs,bn)
#define _DUALI_1(b0) dot_q4_0rsi_2mat(qrow,srow,X+(size_t)(b0)*xs,K,YA+(size_t)(b0)*yas+i,YB+(size_t)(b0)*ybs+i)
      GEMVB_STRIP_DISPATCH(B,_DUALI_N,_DUALI_1);
#undef _DUALI_N
#undef _DUALI_1
    } else {
      const uint8_t *qar=qa+(size_t)i*rqs, *qbr=qb+(size_t)i*rqs;
      const uint16_t *sar=sa+(size_t)i*rsc, *sbr=sb+(size_t)i*rsc;
#define _DUALS_N(b0, bn) dot_q4_2row_bcol(qar,sar,qbr,sbr,16,1, \
                                          X+(size_t)(b0)*xs,xs,nb,YA+(size_t)(b0)*yas+i,yas,YB+(size_t)(b0)*ybs+i,ybs,bn)
#define _DUALS_1(b0) dot_q4_0rs_2mat(qar,sar,qbr,sbr,X+(size_t)(b0)*xs,K,YA+(size_t)(b0)*yas+i,YB+(size_t)(b0)*ybs+i)
      GEMVB_STRIP_DISPATCH(B,_DUALS_N,_DUALS_1);
#undef _DUALS_N
#undef _DUALS_1
    }
#else
    for(int b=0;b<B;b++){
      if(il) dot_q4_0rsi_2mat(qa+(size_t)i*rqs,sa+(size_t)i*rsc,X+(size_t)b*xs,K,YA+(size_t)b*yas+i,YB+(size_t)b*ybs+i);
      else   dot_q4_0rs_2mat(qa+(size_t)i*rqs,sa+(size_t)i*rsc,qb+(size_t)i*rqs,sb+(size_t)i*rsc,
                             X+(size_t)b*xs,K,YA+(size_t)b*yas+i,YB+(size_t)b*ybs+i);
    }
#endif
  }
}

/* embed: token_embd [H, V] Q4_0 / Q4_0R / Q4_0RS / Q6_K; row = token id */
static void embed_q6_k(const block_q6_K *b, float *out) {
  int nb = H / QK_K;
  for (int i = 0; i < nb; i++) {
    float d = f16_fast(b[i].d);
    const uint8_t *ql = b[i].ql, *qh = b[i].qh;
    const int8_t *sc = b[i].scales;
    float *o = out + (size_t)i * QK_K;
    for (int n0 = 0; n0 < QK_K; n0 += 128) {
      for (int l = 0; l < 32; l++) {
        int is = l / 16;
        o[n0 + l]      = d * sc[is + 0] * ((int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        o[n0 + l + 32] = d * sc[is + 2] * ((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        o[n0 + l + 64] = d * sc[is + 4] * ((int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        o[n0 + l + 96] = d * sc[is + 6] * ((int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
      }
      ql += 64; qh += 32; sc += 8;
    }
  }
}
static void embed_token_to(int token, float *dst) {
  /* token ids are untrusted input (prompt file / server frame): hard check,
     not assert, so no -DNDEBUG build turns this into an OOB read */
  if(token<0||token>=V){ fprintf(stderr,"token id %d out of range [0,%d)\n",token,V); exit(1); }
  size_t rb=row_bytes(tok_embd.type, tok_embd.ne0);
  const void *row=(const char*)tok_embd.data+(size_t)token*rb;
  int nb=H/QK4;
  if(tok_embd.type==T_Q4_0R4){
    int g=token>>2, lane=token&3;
    const block_q4_0r4 *w=(const block_q4_0r4*)tok_embd.data+(size_t)g*nb;
    for(int i=0;i<nb;i++){
      float d=f16_fast(w[i].d[lane]);
      const uint8_t *qi=w[i].qs+(size_t)lane*16u;
      for(int j=0;j<16;j++){
        dst[i*QK4+j]=(float)((qi[j]&0xF)-8)*d;
        dst[i*QK4+j+16]=(float)((qi[j]>>4)-8)*d;
      }
    }
  } else if(tok_embd.type==T_Q6_KRS){
    int nbk=H/QK_K;
    const uint8_t *q=(const uint8_t*)row;
    const block_q6_krs_sc *sc=(const block_q6_krs_sc*)tok_embd.scales+(size_t)token*nbk;
    for(int i=0;i<nbk;i++){
      float d=f16_fast(sc[i].d);
      const uint8_t *qi=q+(size_t)i*QK_K;
      for(int g=0;g<16;g++){
        float ds=d*(float)sc[i].scales[g];
        for(int j=0;j<16;j++) dst[i*QK_K+g*16+j]=ds*(float)((int)qi[g*16+j]-32);
      }
    }
  } else if(tok_embd.type==T_Q4_0RS){
    const uint8_t *q=(const uint8_t*)row;
    const uint16_t *sc=(const uint16_t*)tok_embd.scales+(size_t)token*nb;
    for(int i=0;i<nb;i++){
      float d=f16_fast(sc[i]); const uint8_t *qi=q+(size_t)i*16;
      for(int j=0;j<16;j++){
        dst[i*QK4+j]=(float)((qi[j]&0xF)-8)*d;
        dst[i*QK4+j+16]=(float)((qi[j]>>4)-8)*d;
      }
    }
  } else if(tok_embd.type==T_Q4_0R){
    const block_q4_0r *b=row;
    for(int i=0;i<nb;i++){
      float d=b[i].d; const uint8_t *qi=b[i].qs;
      for(int j=0;j<16;j++){
        dst[i*QK4+j]=(float)((qi[j]&0xF)-8)*d;
        dst[i*QK4+j+16]=(float)((qi[j]>>4)-8)*d;
      }
    }
  } else if (tok_embd.type==T_Q4_0) {
    const block_q4_0 *b=row;
    for(int i=0;i<nb;i++) {
      float d=f16_to_f32(b[i].d);
      for(int j=0;j<QK4/2;j++) {
        dst[i*QK4+j]=(float)((b[i].qs[j]&0xF)-8)*d;
        dst[i*QK4+j+QK4/2]=(float)((b[i].qs[j]>>4)-8)*d;
      }
    }
  } else if (tok_embd.type==T_Q4_K) {
    int nbk=H/QK_K;
    const block_q4_K *b=(const block_q4_K*)row;
    for(int i=0;i<nbk;i++){
      float d=f16_fast(b[i].d), mn=f16_fast(b[i].dmin);
      const uint8_t *ql=b[i].qs;
      for(int is=0;is<8;is+=2){
        uint8_t sc, m;
        get_scale_min_k4(is+0,b[i].scales,&sc,&m); float d1=d*(float)sc, m1=mn*(float)m;
        get_scale_min_k4(is+1,b[i].scales,&sc,&m); float d2=d*(float)sc, m2=mn*(float)m;
        for(int l=0;l<32;l++) dst[i*QK_K+is*32+l]=d1*(float)(ql[l]&0xF)-m1;
        for(int l=0;l<32;l++) dst[i*QK_K+is*32+32+l]=d2*(float)(ql[l]>>4)-m2;
        ql+=32;
      }
    }
  } else if (tok_embd.type==T_Q4_KR2) {
    int nbk=H/QK_K, g=token>>1, lane=token&1;
    const block_q4_kr2 *b=(const block_q4_kr2*)tok_embd.data+(size_t)g*nbk;
    for(int i=0;i<nbk;i++){
      float d=f16_fast(b[i].d[lane]), mn=f16_fast(b[i].dmin[lane]);
      const uint8_t *ql=b[i].qs[lane];
      for(int is=0;is<8;is+=2){
        float d1=d*(float)b[i].sc[lane][is+0], m1=mn*(float)b[i].mn[lane][is+0];
        float d2=d*(float)b[i].sc[lane][is+1], m2=mn*(float)b[i].mn[lane][is+1];
        for(int l=0;l<32;l++) dst[i*QK_K+is*32+l]=d1*(float)(ql[l]&0xF)-m1;
        for(int l=0;l<32;l++) dst[i*QK_K+is*32+32+l]=d2*(float)(ql[l]>>4)-m2;
        ql+=32;
      }
    }
  } else if (tok_embd.type==T_Q6_K) {
    embed_q6_k((const block_q6_K*)row, dst);
  } else { fprintf(stderr,"embed type %d\n",tok_embd.type); exit(1); }
}

/* ---- RoPE (partial, interleaved mRoPE text: same pos all sections) ----
   Angles depend only on (pos, idx), yet every head of every full-attn layer
   recomputed powf+sinf+cosf per token. Tables are filled once per position
   (identical inputs -> bit-identical results) and reused by all heads/layers. */
static float *Rope_cos;
static float *Rope_sin;
static uint8_t *Rope_done;
/* CWEN_ROPE_YARN="orig_max,factor[,beta_fast,beta_slow]" applies HF-style
   YaRN on top of this file's inv(p)=theta^(-p/NROT) parameterization
   (transformers modeling_rope_utils._compute_yarn_parameters): low pair
   indices extrapolate, high indices interpolate by 1/factor, smoothed ramp
   between the correction dimensions, cos/sin scaled by
   get_mscale(factor)=0.1*ln(factor)+1. Off by default; the checkpoint
   declares plain rope at 262144. */
static void rope_tables(int pos) {
  if(Rope_done[pos]) return;
  float mscale=1.f;
  double lo_floor=0.0, inv_span=0.0;
  if(g_yarn_on){
    double lth=log(ROPE_THETA);
    double cd_fast=0.5*(double)NROT*log(Yarn_orig_max/(Yarn_beta_fast*2.0*M_PI))/lth;
    double cd_slow=0.5*(double)NROT*log(Yarn_orig_max/(Yarn_beta_slow*2.0*M_PI))/lth;
    lo_floor=floor(cd_fast);
    double hi_ceil=ceil(cd_slow);
    if(lo_floor<0.0) lo_floor=0.0;
    if(hi_ceil>(double)NROT-1.0) hi_ceil=(double)NROT-1.0;
    inv_span=(hi_ceil>lo_floor)?(1.0/(hi_ceil-lo_floor)):0.0;
    mscale=Yarn_factor>1.0?(float)(0.1*log(Yarn_factor)+1.0):1.f;
  }
  float *cp=Rope_cos+(size_t)pos*(NROT/2);
  float *sp=Rope_sin+(size_t)pos*(NROT/2);
  int idx=0;
  for(int sec=0;sec<3;sec++) {
    int n=ROPE_SEC[sec];
    for(int p=0;p<n;p++) {
      float freq;
      if(g_yarn_on){
        double inv_e=1.0/pow(ROPE_THETA,(double)idx/(double)NROT);
        double inv_i=inv_e/Yarn_factor;
        /* correction dims in HF units (their pair index i_h = idx/2) */
        double ramp=((double)idx*0.5-lo_floor)*inv_span;
        if(ramp<0.0) ramp=0.0;
        if(ramp>1.0) ramp=1.0;
        freq=(float)(inv_i*ramp+inv_e*(1.0-ramp));
      } else {
        freq=1.f/powf(ROPE_THETA,(float)idx/(float)NROT);
      }
      float ang=(float)pos*freq;
      cp[idx]=cosf(ang)*mscale;
      sp[idx]=sinf(ang)*mscale;
      idx++;
    }
  }
  Rope_done[pos]=1;
}
static void rope_apply(float *q, int n_heads, int pos) {
  rope_tables(pos);
  const float *C=Rope_cos+(size_t)pos*(NROT/2), *S=Rope_sin+(size_t)pos*(NROT/2);
  const int npairs=ROPE_SEC[0]+ROPE_SEC[1]+ROPE_SEC[2]; /* 32; i1<NROT always holds */
#if defined(CWEN_AVX512)
  const __m512i dup=_mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
  int idx=0;
  for(;idx+32<=npairs;idx+=32) {
    __m512 c0=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(C+idx+0)));
    __m512 s0=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(S+idx+0)));
    __m512 c1=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(C+idx+8)));
    __m512 s1=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(S+idx+8)));
    __m512 c2=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(C+idx+16)));
    __m512 s2=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(S+idx+16)));
    __m512 c3=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(C+idx+24)));
    __m512 s3=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(S+idx+24)));
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      __m512 x0=_mm512_loadu_ps(v+0),  x1=_mm512_loadu_ps(v+16);
      __m512 x2=_mm512_loadu_ps(v+32), x3=_mm512_loadu_ps(v+48);
      _mm512_storeu_ps(v+0, _mm512_fmaddsub_ps(x0,c0,_mm512_mul_ps(_mm512_permute_ps(x0,0xB1),s0)));
      _mm512_storeu_ps(v+16,_mm512_fmaddsub_ps(x1,c1,_mm512_mul_ps(_mm512_permute_ps(x1,0xB1),s1)));
      _mm512_storeu_ps(v+32,_mm512_fmaddsub_ps(x2,c2,_mm512_mul_ps(_mm512_permute_ps(x2,0xB1),s2)));
      _mm512_storeu_ps(v+48,_mm512_fmaddsub_ps(x3,c3,_mm512_mul_ps(_mm512_permute_ps(x3,0xB1),s3)));
    }
  }
  for(;idx+8<=npairs;idx+=8) {
    __m512 c16=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(C+idx)));
    __m512 s16=_mm512_permutexvar_ps(dup,_mm512_castps256_ps512(_mm256_loadu_ps(S+idx)));
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      __m512 xv=_mm512_loadu_ps(v);
      _mm512_storeu_ps(v,_mm512_fmaddsub_ps(xv,c16,_mm512_mul_ps(_mm512_permute_ps(xv,0xB1),s16)));
    }
  }
  for(;idx<npairs;idx++) {
    float c=C[idx], s=S[idx];
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      float a=v[0], b=v[1];
      v[0]=a*c - b*s; v[1]=a*s + b*c;
    }
  }
#elif defined(__AVX2__)
  int idx=0;
  for(;idx+16<=npairs;idx+=16) {
    __m128 rc0=_mm_loadu_ps(C+idx+0),  rs0=_mm_loadu_ps(S+idx+0);
    __m128 rc1=_mm_loadu_ps(C+idx+4),  rs1=_mm_loadu_ps(S+idx+4);
    __m128 rc2=_mm_loadu_ps(C+idx+8),  rs2=_mm_loadu_ps(S+idx+8);
    __m128 rc3=_mm_loadu_ps(C+idx+12), rs3=_mm_loadu_ps(S+idx+12);
    __m256 c0=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rc0,rc0)),_mm_unpackhi_ps(rc0,rc0),1);
    __m256 s0=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rs0,rs0)),_mm_unpackhi_ps(rs0,rs0),1);
    __m256 c1=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rc1,rc1)),_mm_unpackhi_ps(rc1,rc1),1);
    __m256 s1=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rs1,rs1)),_mm_unpackhi_ps(rs1,rs1),1);
    __m256 c2=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rc2,rc2)),_mm_unpackhi_ps(rc2,rc2),1);
    __m256 s2=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rs2,rs2)),_mm_unpackhi_ps(rs2,rs2),1);
    __m256 c3=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rc3,rc3)),_mm_unpackhi_ps(rc3,rc3),1);
    __m256 s3=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(rs3,rs3)),_mm_unpackhi_ps(rs3,rs3),1);
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      __m256 x0=_mm256_loadu_ps(v+0),  x1=_mm256_loadu_ps(v+8);
      __m256 x2=_mm256_loadu_ps(v+16), x3=_mm256_loadu_ps(v+24);
      _mm256_storeu_ps(v+0, _mm256_fmaddsub_ps(x0,c0,_mm256_mul_ps(_mm256_permute_ps(x0,0xB1),s0)));
      _mm256_storeu_ps(v+8, _mm256_fmaddsub_ps(x1,c1,_mm256_mul_ps(_mm256_permute_ps(x1,0xB1),s1)));
      _mm256_storeu_ps(v+16,_mm256_fmaddsub_ps(x2,c2,_mm256_mul_ps(_mm256_permute_ps(x2,0xB1),s2)));
      _mm256_storeu_ps(v+24,_mm256_fmaddsub_ps(x3,c3,_mm256_mul_ps(_mm256_permute_ps(x3,0xB1),s3)));
    }
  }
  for(;idx+4<=npairs;idx+=4) {
    __m128 c4=_mm_loadu_ps(C+idx), s4=_mm_loadu_ps(S+idx);
    __m256 c8=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(c4,c4)),_mm_unpackhi_ps(c4,c4),1);
    __m256 s8=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(s4,s4)),_mm_unpackhi_ps(s4,s4),1);
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      __m256 xv=_mm256_loadu_ps(v);
      _mm256_storeu_ps(v,_mm256_fmaddsub_ps(xv,c8,_mm256_mul_ps(_mm256_permute_ps(xv,0xB1),s8)));
    }
  }
  for(;idx<npairs;idx++) {
    float c=C[idx], s=S[idx];
    for(int h=0;h<n_heads;h++) {
      float *v=q+(size_t)h*HD+(size_t)idx*2;
      float a=v[0], b=v[1];
      v[0]=a*c - b*s; v[1]=a*s + b*c;
    }
  }
#else
  for(int h=0;h<n_heads;h++) {
    float *v=q+(size_t)h*HD;
    for(int idx=0;idx<npairs;idx++) {
      float c=C[idx], s=S[idx];
      int i0=idx*2, i1=i0+1;
      float a=v[i0], b=v[i1];
      v[i0]=a*c - b*s; v[i1]=a*s + b*c;
    }
  }
#endif
}

static void touch_span(const void *p, size_t n, size_t stride) {
  if(!p||!n||!stride) return;
  const volatile char *c=(const volatile char*)p; volatile char s=0;
  for(size_t i=0;i<n;i+=stride) s^=c[i];
  (void)s;
}
/* File-backed weight map. warm=1 faults whole range; warm=0 only mmaps (used when
   CWENR will replace Q4_0 or CWEN_STREAM streams layers on demand). */
static void *mmap_resident_ex(int fd, size_t len, const char *tag, int warm) {
  int fl=MAP_PRIVATE;
#if defined(MAP_POPULATE) && !defined(MADV_POPULATE_READ)
  if(warm) fl|=MAP_POPULATE;
#endif
  void *p=mmap(NULL,len,PROT_READ,fl,fd,0);
  if(p==MAP_FAILED) return MAP_FAILED;
  if(warm){
#ifdef MADV_HUGEPAGE
    madvise(p,len,MADV_HUGEPAGE);
#endif
#if defined(MADV_POPULATE_READ)
    /* faults + reads every page after MADV_HUGEPAGE so 2 MiB THPs apply on first touch */
    madvise(p,len,MADV_POPULATE_READ);
#else
#ifdef MADV_WILLNEED
    madvise(p,len,MADV_WILLNEED);
#endif
    touch_span(p,len,4096);
#endif
    fprintf(stderr,"%s: resident %zu MiB in RAM\n",tag,len>>20);
  } else {
    if(g_streaming){
      madvise(p,len,MADV_SEQUENTIAL);
#ifdef MADV_HUGEPAGE
      madvise(p,len,MADV_HUGEPAGE);
#endif
      fprintf(stderr,"%s: mmap %zu MiB (streaming)\n",tag,len>>20);
    } else {
#ifdef MADV_HUGEPAGE
      madvise(p,len,MADV_HUGEPAGE);
#endif
      fprintf(stderr,"%s: mmap %zu MiB (deferred warm; CWENR path)\n",tag,len>>20);
    }
  }
  return p;
}
static size_t mem_available_bytes(void) {
  FILE *f=fopen("/proc/meminfo","r");
  if(!f) return 0;
  char line[256];
  size_t avail=0;
  while(fgets(line,sizeof line,f)){
    unsigned long long kb=0;
    if(sscanf(line,"MemAvailable: %llu kB",&kb)==1){
      avail=(size_t)kb*1024u;
      break;
    }
  }
  fclose(f);
  return avail;
}
static int ptr_in_map(const void *p, const void *base, size_t len) {
  return base && (const char*)p>=(const char*)base &&
         (const char*)p<(const char*)base+len;
}
static void madvise_range(const void *p, size_t n, int advice) {
  if(!p||n<(256u*1024u)) return; /* keep tiny 1D norms/biases resident; avoid TLB shootdown storm */
  const char *base=NULL;
  size_t blen=0;
  if(ptr_in_map(p,Gmap,Gmap_len)){ base=(const char*)Gmap; blen=Gmap_len; }
  else if(ptr_in_map(p,Rmap,Rmap_len)){ base=(const char*)Rmap; blen=Rmap_len; }
  else return; /* never MADV_DONTNEED anonymous heap */
  size_t off=(size_t)((const char*)p-base);
  if(n>blen-off) n=blen-off;
  uintptr_t start=(uintptr_t)p, end=start+n;
  if(advice==MADV_DONTNEED){
    uintptr_t ps=(start+4095u)&~(uintptr_t)4095u;
    uintptr_t pe=end&~(uintptr_t)4095u;
    if(pe>ps) madvise((void*)ps,pe-ps,MADV_DONTNEED);
  } else {
    uintptr_t ps=start&~(uintptr_t)4095u;
    uintptr_t pe=(end+4095u)&~(uintptr_t)4095u;
    uintptr_t map_end=(uintptr_t)base+blen;
    if(pe>map_end) pe=map_end;
    if(pe>ps) madvise((void*)ps,pe-ps,advice);
  }
}
static void madvise_tensor(const Tensor *t, int advice) {
  if(!t||!t->data) return;
  if(t->type==T_Q4_0RS){
    madvise_range(t->data, q4rs_row_qs(t->ne0)*(size_t)t->ne1, advice);
    if(t->scales) madvise_range(t->scales, q4r_nb(t->ne0)*2u*(size_t)t->ne1, advice);
  } else if(t->type==T_Q6_KRS){
    madvise_range(t->data, (size_t)t->ne0*(size_t)t->ne1, advice);
    if(t->scales) madvise_range(t->scales, (size_t)(t->ne0/QK_K)*sizeof(block_q6_krs_sc)*(size_t)t->ne1, advice);
  } else if(t->type==T_Q4_0RSI){
    madvise_range(t->data, q4rsi_row_qs(t->ne0)*(size_t)t->ne1, advice);
    if(t->scales) madvise_range(t->scales, q4r_nb(t->ne0)*4u*(size_t)t->ne1, advice);
  } else {
    madvise_range(t->data, row_bytes(t->type,t->ne0)*(size_t)t->ne1, advice);
  }
}
static void fadvise_range(const void *p, size_t n, int advice) {
  if(Rfd<0||!p||n<(256u*1024u)||!ptr_in_map(p,Rmap,Rmap_len)) return;
  size_t off=(size_t)((const char*)p-(const char*)Rmap);
  if(n>Rmap_len-off) n=Rmap_len-off;
  if(n>0) (void)posix_fadvise(Rfd, (off_t)off, (off_t)n, advice);
}
static void fadvise_tensor(const Tensor *t, int advice) {
  if(Rfd<0||!t||!t->data) return;
  if(t->type==T_Q6_KRS){
    fadvise_range(t->data, (size_t)t->ne0*(size_t)t->ne1, advice);
    if(t->scales) fadvise_range(t->scales, (size_t)(t->ne0/QK_K)*sizeof(block_q6_krs_sc)*(size_t)t->ne1, advice);
  } else if(t->type==T_Q4_0RS){
    fadvise_range(t->data, q4rs_row_qs(t->ne0)*(size_t)t->ne1, advice);
    if(t->scales) fadvise_range(t->scales, q4r_nb(t->ne0)*2u*(size_t)t->ne1, advice);
  } else if(t->type==T_Q4_0RSI){
    fadvise_range(t->data, q4rsi_row_qs(t->ne0)*(size_t)t->ne1, advice);
    if(t->scales) fadvise_range(t->scales, q4r_nb(t->ne0)*4u*(size_t)t->ne1, advice);
  } else {
    fadvise_range(t->data, row_bytes(t->type,t->ne0)*(size_t)t->ne1, advice);
  }
}
static int g_layer_evict_active; /* 1 while CWENR v5 per-layer coalesced eviction handles Rmap */
static int g_stream_depth2;      /* 1 when MemAvailable >= 2 GiB: 2-layer posix_fadvise lookahead */
static inline void stream_evict(const Tensor *t) {
  if(!g_streaming) return;
  if(g_layer_evict_active && t && ptr_in_map(t->data,Rmap,Rmap_len)) return;
  madvise_tensor(t, MADV_DONTNEED);
}
static inline void stream_prefetch(const Tensor *t) {
  if(!g_streaming) return;
  if(g_layer_evict_active && t && ptr_in_map(t->data,Rmap,Rmap_len)) return;
  madvise_tensor(t, MADV_WILLNEED);
}
static inline void stream_layer_begin(int l) {
  if(!g_streaming || Rfd<0 || !Rmap) return;
  if((!g_stream_depth2 || l==0) && l+1<L && LayerR_hi[l+1]>LayerR_lo[l+1])
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[l+1], (off_t)(LayerR_hi[l+1]-LayerR_lo[l+1]), POSIX_FADV_WILLNEED);
  if(g_stream_depth2 && l+2<L && LayerR_hi[l+2]>LayerR_lo[l+2])
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[l+2], (off_t)(LayerR_hi[l+2]-LayerR_lo[l+2]), POSIX_FADV_WILLNEED);
  if(l==L-1 && output.data && ptr_in_map(output.data,Rmap,Rmap_len)){
    Tensor sub=output;
    if(sub.ne1>8192) sub.ne1=8192;
    fadvise_tensor(&sub, POSIX_FADV_WILLNEED);
  }
  if(LayerR_hi[l]>LayerR_lo[l])
    g_layer_evict_active=1;
}
static inline void stream_layer_end(int l) {
  g_layer_evict_active=0;
  if(!g_streaming) return;
  if(Rfd>=0 && Rmap && LayerR_hi[l]>LayerR_lo[l]){
    size_t len=LayerR_hi[l]-LayerR_lo[l];
    madvise_range((const char*)Rmap+LayerR_lo[l], len, MADV_DONTNEED);
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[l], (off_t)len, POSIX_FADV_DONTNEED);
  } else if(l+1<L){
    stream_prefetch(W[l+1].is_linear ? &W[l+1].qkv : &W[l+1].wq);
  }
}
/* Page-in tensors still backed by Gmap (norms, Q5/Q6, F32, etc.). */
static void warm_live_gguf_tensors(void) {
  size_t n=0;
  for(int i=0;i<Ntens;i++){
    if(!Tens[i].data) continue;
    const char *p=(const char*)Tens[i].data;
    if(p<(const char*)Gmap || p>=(const char*)Gmap+Gmap_len) continue;
    size_t nb=row_bytes(Tens[i].type,Tens[i].ne0)*(size_t)Tens[i].ne1;
    if((Tens[i].type==T_Q4_0RS || Tens[i].type==T_Q4_0RSI) && Tens[i].scales){
      /* qs is in cwenr; already rebound off Gmap */
      continue;
    }
    touch_span(p, nb, 4096);
    n+=nb;
  }
  fprintf(stderr,"gguf: warm live tensors %zu MiB\n",n>>20);
}
/* Only called under CWEN_IDEA_MADV_SEQ / CWEN_IDEA_MADVISE experiments. */
static void __attribute__((unused)) madvise_span(const Tensor *t, int advice) {
  madvise_tensor(t, advice);
}
/* ---- GDN recurrent step (one token) ---- */
/* FP16 recurrent state head kernel: loads Sh16[i,j] -> FP32, computes all
   sk_raw, delta, S_new, o, and gated RMSNorm in FP32/double, stores S_new back
   to Sh16[i,j]. Halves Srec memory traffic (442 -> 221 MiB/tok) while keeping
   out==NULL replay bit-exact with out!=NULL. */
#if defined(CWEN_AVX512)
static inline __m512 gdn_load16_f16(const uint16_t *p) {
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));
}
static inline void gdn_store16_f16(uint16_t *p, __m512 v) {
  _mm256_storeu_si256((__m256i*)p, _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}
#endif
#if defined(__AVX2__) && defined(__F16C__)
static inline __m256 gdn_load8_f16(const uint16_t *p) {
  return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}
static inline void gdn_store8_f16(uint16_t *p, __m256 v) {
  _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}
#endif
static inline void gdn_head_f16(uint16_t *Sh, const float *q, const float *k,
                                const float *v, const float *wn, const float *z,
                                float g, float beta_h, float scale, float *oh) {
#if defined(CWEN_AVX512)
  __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps(),
         s2=_mm512_setzero_ps(), s3=_mm512_setzero_ps(),
         s4=_mm512_setzero_ps(), s5=_mm512_setzero_ps(),
         s6=_mm512_setzero_ps(), s7=_mm512_setzero_ps();
  for(int i=0;i<LSD;i++){
    if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
    const uint16_t *row=Sh+(size_t)i*LSD;
    __m512 vki=_mm512_set1_ps(k[i]);
    s0=_mm512_fmadd_ps(gdn_load16_f16(row+  0),vki,s0);
    s1=_mm512_fmadd_ps(gdn_load16_f16(row+ 16),vki,s1);
    s2=_mm512_fmadd_ps(gdn_load16_f16(row+ 32),vki,s2);
    s3=_mm512_fmadd_ps(gdn_load16_f16(row+ 48),vki,s3);
    s4=_mm512_fmadd_ps(gdn_load16_f16(row+ 64),vki,s4);
    s5=_mm512_fmadd_ps(gdn_load16_f16(row+ 80),vki,s5);
    s6=_mm512_fmadd_ps(gdn_load16_f16(row+ 96),vki,s6);
    s7=_mm512_fmadd_ps(gdn_load16_f16(row+112),vki,s7);
  }
  __m512 vg=_mm512_set1_ps(g), vb=_mm512_set1_ps(beta_h);
  __m512 d0=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s0,_mm512_loadu_ps(v+  0)));
  __m512 d1=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s1,_mm512_loadu_ps(v+ 16)));
  __m512 d2=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s2,_mm512_loadu_ps(v+ 32)));
  __m512 d3=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s3,_mm512_loadu_ps(v+ 48)));
  __m512 d4=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s4,_mm512_loadu_ps(v+ 64)));
  __m512 d5=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s5,_mm512_loadu_ps(v+ 80)));
  __m512 d6=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s6,_mm512_loadu_ps(v+ 96)));
  __m512 d7=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s7,_mm512_loadu_ps(v+112)));
  if(oh){
    __m512 o0=_mm512_setzero_ps(), o1=_mm512_setzero_ps(),
           o2=_mm512_setzero_ps(), o3=_mm512_setzero_ps(),
           o4=_mm512_setzero_ps(), o5=_mm512_setzero_ps(),
           o6=_mm512_setzero_ps(), o7=_mm512_setzero_ps();
    for(int i=0;i<LSD;i++){
      if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,1,3);
      uint16_t *row=Sh+(size_t)i*LSD;
      __m512 vki=_mm512_set1_ps(k[i]), vqi=_mm512_set1_ps(q[i]);
      __m512 t;
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+  0),_mm512_mul_ps(vki,d0)); gdn_store16_f16(row+  0,t); o0=_mm512_fmadd_ps(vqi,t,o0);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 16),_mm512_mul_ps(vki,d1)); gdn_store16_f16(row+ 16,t); o1=_mm512_fmadd_ps(vqi,t,o1);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 32),_mm512_mul_ps(vki,d2)); gdn_store16_f16(row+ 32,t); o2=_mm512_fmadd_ps(vqi,t,o2);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 48),_mm512_mul_ps(vki,d3)); gdn_store16_f16(row+ 48,t); o3=_mm512_fmadd_ps(vqi,t,o3);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 64),_mm512_mul_ps(vki,d4)); gdn_store16_f16(row+ 64,t); o4=_mm512_fmadd_ps(vqi,t,o4);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 80),_mm512_mul_ps(vki,d5)); gdn_store16_f16(row+ 80,t); o5=_mm512_fmadd_ps(vqi,t,o5);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 96),_mm512_mul_ps(vki,d6)); gdn_store16_f16(row+ 96,t); o6=_mm512_fmadd_ps(vqi,t,o6);
      t=_mm512_fmadd_ps(vg,gdn_load16_f16(row+112),_mm512_mul_ps(vki,d7)); gdn_store16_f16(row+112,t); o7=_mm512_fmadd_ps(vqi,t,o7);
    }
    __m512 vsc=_mm512_set1_ps(scale);
    __m512 ov[8]={
      _mm512_mul_ps(o0,vsc), _mm512_mul_ps(o1,vsc), _mm512_mul_ps(o2,vsc), _mm512_mul_ps(o3,vsc),
      _mm512_mul_ps(o4,vsc), _mm512_mul_ps(o5,vsc), _mm512_mul_ps(o6,vsc), _mm512_mul_ps(o7,vsc)
    };
    __m512d vss0=_mm512_setzero_pd(), vss1=_mm512_setzero_pd();
    for(int c=0;c<8;c++){
      __m512d r0=_mm512_cvtps_pd(_mm512_castps512_ps256(ov[c]));
      __m512d r1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(ov[c],1));
      vss0=_mm512_fmadd_pd(r0,r0,vss0);
      vss1=_mm512_fmadd_pd(r1,r1,vss1);
    }
    double ss=_mm512_reduce_add_pd(_mm512_add_pd(vss0,vss1));
    __m512 vrn=_mm512_set1_ps((float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS)));
    for(int c=0;c<8;c++){
      int j=c*16;
      __m512 gz=silu512(_mm512_loadu_ps(z+j));
      __m512 vw=_mm512_loadu_ps(wn+j);
      _mm512_storeu_ps(oh+j,_mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(vw,ov[c]),vrn),gz));
    }
  } else {
    for(int i=0;i<LSD;i++){
      if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,1,3);
      uint16_t *row=Sh+(size_t)i*LSD;
      __m512 vki=_mm512_set1_ps(k[i]);
      gdn_store16_f16(row+  0,_mm512_fmadd_ps(vg,gdn_load16_f16(row+  0),_mm512_mul_ps(vki,d0)));
      gdn_store16_f16(row+ 16,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 16),_mm512_mul_ps(vki,d1)));
      gdn_store16_f16(row+ 32,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 32),_mm512_mul_ps(vki,d2)));
      gdn_store16_f16(row+ 48,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 48),_mm512_mul_ps(vki,d3)));
      gdn_store16_f16(row+ 64,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 64),_mm512_mul_ps(vki,d4)));
      gdn_store16_f16(row+ 80,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 80),_mm512_mul_ps(vki,d5)));
      gdn_store16_f16(row+ 96,_mm512_fmadd_ps(vg,gdn_load16_f16(row+ 96),_mm512_mul_ps(vki,d6)));
      gdn_store16_f16(row+112,_mm512_fmadd_ps(vg,gdn_load16_f16(row+112),_mm512_mul_ps(vki,d7)));
    }
  }
#elif defined(__AVX2__) && defined(__F16C__)
  float sk_raw[LSD] __attribute__((aligned(64)));
  memset(sk_raw,0,sizeof sk_raw);
  for(int i=0;i<LSD;i+=4){
    if(i+4<LSD){
      __builtin_prefetch(Sh+(size_t)(i+4)*LSD,0,3);
      __builtin_prefetch(Sh+(size_t)(i+5)*LSD,0,3);
    }
    const uint16_t *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
    const uint16_t *r2=Sh+(size_t)(i+2)*LSD, *r3=Sh+(size_t)(i+3)*LSD;
    __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
    __m256 vk2=_mm256_set1_ps(k[i+2]), vk3=_mm256_set1_ps(k[i+3]);
    for(int j=0;j<LSD;j+=16){
      __m256 a0=_mm256_load_ps(sk_raw+j), a1=_mm256_load_ps(sk_raw+j+8);
      a0=_mm256_fmadd_ps(gdn_load8_f16(r0+j),vk0,a0);
      a1=_mm256_fmadd_ps(gdn_load8_f16(r0+j+8),vk0,a1);
      a0=_mm256_fmadd_ps(gdn_load8_f16(r1+j),vk1,a0);
      a1=_mm256_fmadd_ps(gdn_load8_f16(r1+j+8),vk1,a1);
      a0=_mm256_fmadd_ps(gdn_load8_f16(r2+j),vk2,a0);
      a1=_mm256_fmadd_ps(gdn_load8_f16(r2+j+8),vk2,a1);
      a0=_mm256_fmadd_ps(gdn_load8_f16(r3+j),vk3,a0);
      a1=_mm256_fmadd_ps(gdn_load8_f16(r3+j+8),vk3,a1);
      _mm256_store_ps(sk_raw+j,a0);
      _mm256_store_ps(sk_raw+j+8,a1);
    }
  }
  float delta[LSD] __attribute__((aligned(64)));
  __m256 vg=_mm256_set1_ps(g), vb=_mm256_set1_ps(beta_h);
  for(int j=0;j<LSD;j+=8)
    _mm256_store_ps(delta+j,_mm256_mul_ps(vb,_mm256_fnmadd_ps(vg,_mm256_load_ps(sk_raw+j),_mm256_loadu_ps(v+j))));
  if(oh){
    float obuf[LSD] __attribute__((aligned(64)));
    memset(obuf,0,sizeof obuf);
    for(int i=0;i<LSD;i+=2){
      if(i+2<LSD){
        __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
        __builtin_prefetch(Sh+(size_t)(i+3)*LSD,0,3);
      }
      uint16_t *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
      __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
      __m256 vq0=_mm256_set1_ps(q[i+0]), vq1=_mm256_set1_ps(q[i+1]);
      for(int j=0;j<LSD;j+=8){
        __m256 dj=_mm256_load_ps(delta+j);
        __m256 oj=_mm256_load_ps(obuf+j);
        __m256 s0=_mm256_fmadd_ps(vg,gdn_load8_f16(r0+j),_mm256_mul_ps(vk0,dj));
        gdn_store8_f16(r0+j,s0);
        oj=_mm256_fmadd_ps(vq0,s0,oj);
        __m256 s1=_mm256_fmadd_ps(vg,gdn_load8_f16(r1+j),_mm256_mul_ps(vk1,dj));
        gdn_store8_f16(r1+j,s1);
        oj=_mm256_fmadd_ps(vq1,s1,oj);
        _mm256_store_ps(obuf+j,oj);
      }
    }
    __m256 vsc=_mm256_set1_ps(scale);
    __m256d vss0=_mm256_setzero_pd(), vss1=_mm256_setzero_pd();
    for(int j=0;j<LSD;j+=8){
      __m256 oj=_mm256_mul_ps(_mm256_load_ps(obuf+j),vsc);
      _mm256_store_ps(obuf+j,oj);
      __m256d r0=_mm256_cvtps_pd(_mm256_castps256_ps128(oj));
      __m256d r1=_mm256_cvtps_pd(_mm256_extractf128_ps(oj,1));
      vss0=_mm256_fmadd_pd(r0,r0,vss0);
      vss1=_mm256_fmadd_pd(r1,r1,vss1);
    }
    double ss=hsum256d(_mm256_add_pd(vss0,vss1));
    __m256 vrn=_mm256_set1_ps((float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS)));
    for(int j=0;j<LSD;j+=8){
      __m256 gz=silu256(_mm256_loadu_ps(z+j));
      __m256 vw=_mm256_loadu_ps(wn+j);
      __m256 oj=_mm256_load_ps(obuf+j);
      _mm256_storeu_ps(oh+j,_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(vw,oj),vrn),gz));
    }
  } else {
    for(int i=0;i<LSD;i+=2){
      if(i+2<LSD){
        __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
        __builtin_prefetch(Sh+(size_t)(i+3)*LSD,0,3);
      }
      uint16_t *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
      __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
      for(int j=0;j<LSD;j+=8){
        __m256 dj=_mm256_load_ps(delta+j);
        gdn_store8_f16(r0+j,_mm256_fmadd_ps(vg,gdn_load8_f16(r0+j),_mm256_mul_ps(vk0,dj)));
        gdn_store8_f16(r1+j,_mm256_fmadd_ps(vg,gdn_load8_f16(r1+j),_mm256_mul_ps(vk1,dj)));
      }
    }
  }
#else
  float sk_raw[LSD];
  memset(sk_raw,0,sizeof sk_raw);
  for(int i=0;i<LSD;i++){
    float ki=k[i]; const uint16_t *row=Sh+(size_t)i*LSD;
    for(int j=0;j<LSD;j++) sk_raw[j]+=f16_fast(row[j])*ki;
  }
  float delta[LSD];
  for(int j=0;j<LSD;j++) delta[j]=beta_h*(v[j]-g*sk_raw[j]);
  if(oh){
    float obuf[LSD]; memset(obuf,0,sizeof obuf);
    for(int i=0;i<LSD;i++){
      float ki=k[i], qi=q[i]; uint16_t *row=Sh+(size_t)i*LSD;
      for(int j=0;j<LSD;j++){
        float sn=g*f16_fast(row[j])+ki*delta[j];
        row[j]=f32_to_f16(sn); obuf[j]+=qi*sn;
      }
    }
    double ss=0.0;
    for(int j=0;j<LSD;j++){ obuf[j]*=scale; ss+=(double)obuf[j]*(double)obuf[j]; }
    float rn=(float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS));
    for(int j=0;j<LSD;j++) oh[j]=wn[j]*obuf[j]*rn*silu_one(z[j]);
  } else {
    for(int i=0;i<LSD;i++){
      float ki=k[i]; uint16_t *row=Sh+(size_t)i*LSD;
      for(int j=0;j<LSD;j++) row[j]=f32_to_f16(g*f16_fast(row[j])+ki*delta[j]);
    }
  }
#endif
}
/* DAMP mixed-precision GDN recurrent state head kernel (arXiv:2608.27513):
   keeps top DAMP_KHI=16 key-energy rows in FP16 and stores the remaining
   DAMP_KLO=112 key rows in Q8_0 (32-elem value groups), cutting Srec RAM
   by 70.2% (144 -> 42.9 MiB) while preserving near-FP32 recurrent fidelity. */
static inline void damp_init_head(DampHead *dh, const float *k) {
  uint8_t is_hi[LSD];
  memset(is_hi, 0, sizeof is_hi);
  for(int h=0;h<DAMP_KHI;h++){
    int best=-1; float best_v=-1.f;
    for(int i=0;i<LSD;i++){
      if(is_hi[i]) continue;
      float av=fabsf(k[i]);
      if(av>best_v){ best_v=av; best=i; }
    }
    if(best<0) best=h;
    is_hi[best]=1;
    dh->hi_idx[h]=(uint8_t)best;
  }
  int lo=0;
  for(int i=0;i<LSD;i++)
    if(!is_hi[i]) dh->lo_idx[lo++]=(uint8_t)i;
  dh->inited=1;
}
static inline float vec_norm2_128(const float *a) {
#if defined(__AVX2__)
  __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
  for(int j=0;j<LSD;j+=16){
    __m256 v0=_mm256_loadu_ps(a+j), v1=_mm256_loadu_ps(a+j+8);
    s0=_mm256_fmadd_ps(v0,v0,s0);
    s1=_mm256_fmadd_ps(v1,v1,s1);
  }
  return hsum256(_mm256_add_ps(s0,s1));
#else
  float s=0.f;
  for(int j=0;j<LSD;j++) s+=a[j]*a[j];
  return s;
#endif
}
static inline void gdn_head_damp(DampHead *dh, const float *q, const float *k,
                                 const float *v, const float *wn, const float *z,
                                 float g, float beta_h, float scale, float *oh,
                                 float *drift_out) {
  if(!dh->inited) damp_init_head(dh, k);
  float sk_raw[LSD] __attribute__((aligned(64)));
  memset(sk_raw, 0, sizeof sk_raw);
  /* Pass A.1: top-16 FP16 rows */
#if defined(__AVX2__) && defined(__F16C__)
  for(int h=0;h<DAMP_KHI;h++){
    int i=dh->hi_idx[h];
    const uint16_t *row=dh->hi_rows[h];
    __m256 vki=_mm256_set1_ps(k[i]);
    for(int j=0;j<LSD;j+=16){
      __m256 a0=_mm256_load_ps(sk_raw+j), a1=_mm256_load_ps(sk_raw+j+8);
      a0=_mm256_fmadd_ps(gdn_load8_f16(row+j),vki,a0);
      a1=_mm256_fmadd_ps(gdn_load8_f16(row+j+8),vki,a1);
      _mm256_store_ps(sk_raw+j,a0);
      _mm256_store_ps(sk_raw+j+8,a1);
    }
  }
  /* Pass A.2: remaining 112 Q8_0 rows */
  for(int l=0;l<DAMP_KLO;l++){
    if(l+2<DAMP_KLO) __builtin_prefetch(&dh->lo_rows[l+2][0],0,3);
    int i=dh->lo_idx[l];
    float ki=k[i];
    const block_q8_0 *blks=dh->lo_rows[l];
    for(int b=0;b<LSD/QK4;b++){
      float sc=f16_fast(blks[b].d)*ki;
      if(sc==0.f) continue;
      __m256 vsc=_mm256_set1_ps(sc);
      const int8_t *qs=blks[b].qs;
      float *dst=sk_raw+b*QK4;
      for(int j=0;j<QK4;j+=8){
        __m256 qf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs+j))));
        _mm256_store_ps(dst+j,_mm256_fmadd_ps(qf,vsc,_mm256_load_ps(dst+j)));
      }
    }
  }
  float delta[LSD] __attribute__((aligned(64)));
  __m256 vg=_mm256_set1_ps(g), vb=_mm256_set1_ps(beta_h);
  for(int j=0;j<LSD;j+=8)
    _mm256_store_ps(delta+j,_mm256_mul_ps(vb,_mm256_fnmadd_ps(vg,_mm256_load_ps(sk_raw+j),_mm256_loadu_ps(v+j))));
  if(drift_out) *drift_out=vec_norm2_128(delta);
  float obuf[LSD] __attribute__((aligned(64)));
  if(oh) memset(obuf, 0, sizeof obuf);
  /* Pass B.1: update top-16 FP16 rows */
  for(int h=0;h<DAMP_KHI;h++){
    int i=dh->hi_idx[h];
    uint16_t *row=dh->hi_rows[h];
    __m256 vki=_mm256_set1_ps(k[i]);
    if(oh){
      __m256 vqi=_mm256_set1_ps(q[i]);
      for(int j=0;j<LSD;j+=8){
        __m256 sn=_mm256_fmadd_ps(vg,gdn_load8_f16(row+j),_mm256_mul_ps(vki,_mm256_load_ps(delta+j)));
        gdn_store8_f16(row+j,sn);
        _mm256_store_ps(obuf+j,_mm256_fmadd_ps(vqi,sn,_mm256_load_ps(obuf+j)));
      }
    } else {
      for(int j=0;j<LSD;j+=8){
        __m256 sn=_mm256_fmadd_ps(vg,gdn_load8_f16(row+j),_mm256_mul_ps(vki,_mm256_load_ps(delta+j)));
        gdn_store8_f16(row+j,sn);
      }
    }
  }
  /* Pass B.2: update remaining 112 Q8_0 rows */
  float tmp_row[LSD] __attribute__((aligned(64)));
  for(int l=0;l<DAMP_KLO;l++){
    if(l+2<DAMP_KLO) __builtin_prefetch(&dh->lo_rows[l+2][0],1,3);
    int i=dh->lo_idx[l];
    __m256 vki=_mm256_set1_ps(k[i]);
    block_q8_0 *blks=dh->lo_rows[l];
    q8_to_f32_vec(tmp_row, blks, LSD);
    if(oh){
      __m256 vqi=_mm256_set1_ps(q[i]);
      for(int j=0;j<LSD;j+=8){
        __m256 sn=_mm256_fmadd_ps(vg,_mm256_load_ps(tmp_row+j),_mm256_mul_ps(vki,_mm256_load_ps(delta+j)));
        _mm256_store_ps(tmp_row+j,sn);
        _mm256_store_ps(obuf+j,_mm256_fmadd_ps(vqi,sn,_mm256_load_ps(obuf+j)));
      }
    } else {
      for(int j=0;j<LSD;j+=8){
        __m256 sn=_mm256_fmadd_ps(vg,_mm256_load_ps(tmp_row+j),_mm256_mul_ps(vki,_mm256_load_ps(delta+j)));
        _mm256_store_ps(tmp_row+j,sn);
      }
    }
    f32_to_q8_vec(blks, tmp_row, LSD);
  }
  if(oh){
    __m256 vsc=_mm256_set1_ps(scale);
    __m256d vss0=_mm256_setzero_pd(), vss1=_mm256_setzero_pd();
    for(int j=0;j<LSD;j+=8){
      __m256 oj=_mm256_mul_ps(_mm256_load_ps(obuf+j),vsc);
      _mm256_store_ps(obuf+j,oj);
      __m256d r0=_mm256_cvtps_pd(_mm256_castps256_ps128(oj));
      __m256d r1=_mm256_cvtps_pd(_mm256_extractf128_ps(oj,1));
      vss0=_mm256_fmadd_pd(r0,r0,vss0);
      vss1=_mm256_fmadd_pd(r1,r1,vss1);
    }
    double ss=hsum256d(_mm256_add_pd(vss0,vss1));
    __m256 vrn=_mm256_set1_ps((float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS)));
    for(int j=0;j<LSD;j+=8){
      __m256 gz=silu256(_mm256_loadu_ps(z+j));
      __m256 vw=_mm256_loadu_ps(wn+j);
      __m256 oj=_mm256_load_ps(obuf+j);
      _mm256_storeu_ps(oh+j,_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(vw,oj),vrn),gz));
    }
  }
#else
  for(int h=0;h<DAMP_KHI;h++){
    int i=dh->hi_idx[h]; float ki=k[i];
    for(int j=0;j<LSD;j++) sk_raw[j]+=f16_fast(dh->hi_rows[h][j])*ki;
  }
  float tmp_row[LSD];
  for(int l=0;l<DAMP_KLO;l++){
    int i=dh->lo_idx[l]; float ki=k[i];
    q8_to_f32_vec(tmp_row, dh->lo_rows[l], LSD);
    for(int j=0;j<LSD;j++) sk_raw[j]+=tmp_row[j]*ki;
  }
  float delta[LSD];
  for(int j=0;j<LSD;j++) delta[j]=beta_h*(v[j]-g*sk_raw[j]);
  if(drift_out) *drift_out=vec_norm2_128(delta);
  float obuf[LSD];
  if(oh) memset(obuf, 0, sizeof obuf);
  for(int h=0;h<DAMP_KHI;h++){
    int i=dh->hi_idx[h]; float ki=k[i], qi=oh?q[i]:0.f;
    for(int j=0;j<LSD;j++){
      float sn=g*f16_fast(dh->hi_rows[h][j])+ki*delta[j];
      dh->hi_rows[h][j]=f32_to_f16(sn);
      if(oh) obuf[j]+=qi*sn;
    }
  }
  for(int l=0;l<DAMP_KLO;l++){
    int i=dh->lo_idx[l]; float ki=k[i], qi=oh?q[i]:0.f;
    q8_to_f32_vec(tmp_row, dh->lo_rows[l], LSD);
    for(int j=0;j<LSD;j++){
      float sn=g*tmp_row[j]+ki*delta[j];
      tmp_row[j]=sn;
      if(oh) obuf[j]+=qi*sn;
    }
    f32_to_q8_vec(dh->lo_rows[l], tmp_row, LSD);
  }
  if(oh){
    double ss=0.0;
    for(int j=0;j<LSD;j++){ obuf[j]*=scale; ss+=(double)obuf[j]*(double)obuf[j]; }
    float rn=(float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS));
    for(int j=0;j<LSD;j++) oh[j]=wn[j]*obuf[j]*rn*silu_one(z[j]);
  }
#endif
}
/* S[h][i][j] : head h, dim i (k), dim j (v); matches llama AR [Sv,Sv,H] with row=k.
   2-pass row-major fused update: Pass A reads Sh once to form sk_raw & delta;
   Pass B updates Sh in place and accumulates o[j] + gated RMSNorm inline.
   When out==NULL, skips q/o/RMSNorm for zero-GEMV speculative rollback. */
static void CWEN_HOT
gdn_step_state(int layer, float *srec, uint16_t *srec16, DampHead *srecdamp,
               float *qkv_mixed, float *z_row,
               float *decay, float *beta, float *out) {
  int li = lin_idx(layer);
  size_t loff = (size_t)li*LVH*LSD*LSD;
  float *S = (g_srec_mode==SREC_F32) ? (srec + loff) : NULL;
  uint16_t *S16 = (g_srec_mode==SREC_F16) ? (srec16 + loff) : NULL;
  DampHead *SD = (g_srec_mode==SREC_DAMP) ? (srecdamp + (size_t)li*LVH) : NULL;
  const float scale = 1.f/sqrtf((float)LSD);
  const float *wn = (const float*)W[layer].ssm_norm.data;
  float *q0=qkv_mixed, *k0=qkv_mixed+LKH*LSD, *v0=qkv_mixed+2*LKH*LSD;
  if(out) l2norm_rows(q0, LKH, LSD);
  l2norm_rows(k0, LKH, LSD);
  int track_drift = (g_kv_budget > 0 && out != NULL && DeltaS_score != NULL);
  float dnorm[LVH];
  if(track_drift) memset(dnorm, 0, sizeof dnorm);
#if CWEN_IDEA_GDN_OMP
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
#endif
  for(int hv=0;hv<LVH;hv++) {
    int hk = hv % LKH;
    const float *q=q0+hk*LSD, *k=k0+hk*LSD, *v=v0+hv*LSD;
    float g = expf(decay[hv]);
    float beta_h = beta[hv];
    if(SD){
      const float *z = out ? (z_row + (size_t)hv*LSD) : NULL;
      float *oh = out ? (out + (size_t)hv*LSD) : NULL;
      gdn_head_damp(SD + hv, q, k, v, wn, z, g, beta_h, scale, oh,
                    track_drift ? &dnorm[hv] : NULL);
      continue;
    }
    if(S16){
      const float *z = out ? (z_row + (size_t)hv*LSD) : NULL;
      float *oh = out ? (out + (size_t)hv*LSD) : NULL;
      gdn_head_f16(S16 + (size_t)hv*LSD*LSD, q, k, v, wn, z, g, beta_h, scale, oh);
      if(track_drift) dnorm[hv]=vec_norm2_128(v)*beta_h*beta_h;
      continue;
    }
    float *Sh = S + (size_t)hv*LSD*LSD;
#if defined(CWEN_AVX512)
    /* Pass A: 8 ZMM accumulators hold all LSD=128 elements of sk_raw in regs. */
    __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps(),
           s2=_mm512_setzero_ps(), s3=_mm512_setzero_ps(),
           s4=_mm512_setzero_ps(), s5=_mm512_setzero_ps(),
           s6=_mm512_setzero_ps(), s7=_mm512_setzero_ps();
    for(int i=0;i<LSD;i++){
      if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
      const float *row=Sh+(size_t)i*LSD;
      __m512 vki=_mm512_set1_ps(k[i]);
      s0=_mm512_fmadd_ps(_mm512_load_ps(row+  0),vki,s0);
      s1=_mm512_fmadd_ps(_mm512_load_ps(row+ 16),vki,s1);
      s2=_mm512_fmadd_ps(_mm512_load_ps(row+ 32),vki,s2);
      s3=_mm512_fmadd_ps(_mm512_load_ps(row+ 48),vki,s3);
      s4=_mm512_fmadd_ps(_mm512_load_ps(row+ 64),vki,s4);
      s5=_mm512_fmadd_ps(_mm512_load_ps(row+ 80),vki,s5);
      s6=_mm512_fmadd_ps(_mm512_load_ps(row+ 96),vki,s6);
      s7=_mm512_fmadd_ps(_mm512_load_ps(row+112),vki,s7);
    }
    __m512 vg=_mm512_set1_ps(g), vb=_mm512_set1_ps(beta_h);
    __m512 d0=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s0,_mm512_loadu_ps(v+  0)));
    __m512 d1=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s1,_mm512_loadu_ps(v+ 16)));
    __m512 d2=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s2,_mm512_loadu_ps(v+ 32)));
    __m512 d3=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s3,_mm512_loadu_ps(v+ 48)));
    __m512 d4=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s4,_mm512_loadu_ps(v+ 64)));
    __m512 d5=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s5,_mm512_loadu_ps(v+ 80)));
    __m512 d6=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s6,_mm512_loadu_ps(v+ 96)));
    __m512 d7=_mm512_mul_ps(vb,_mm512_fnmadd_ps(vg,s7,_mm512_loadu_ps(v+112)));
    if(track_drift){
      __m512 dn=_mm512_fmadd_ps(d0,d0,_mm512_fmadd_ps(d1,d1,_mm512_fmadd_ps(d2,d2,_mm512_fmadd_ps(d3,d3,
                _mm512_fmadd_ps(d4,d4,_mm512_fmadd_ps(d5,d5,_mm512_fmadd_ps(d6,d6,_mm512_mul_ps(d7,d7))))))));
      dnorm[hv]=_mm512_reduce_add_ps(dn);
    }
    /* Pass B: update Sh row-major + accumulate o in regs if out!=NULL. */
    if(out){
      __m512 o0=_mm512_setzero_ps(), o1=_mm512_setzero_ps(),
             o2=_mm512_setzero_ps(), o3=_mm512_setzero_ps(),
             o4=_mm512_setzero_ps(), o5=_mm512_setzero_ps(),
             o6=_mm512_setzero_ps(), o7=_mm512_setzero_ps();
      for(int i=0;i<LSD;i++){
        if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,1,3);
        float *row=Sh+(size_t)i*LSD;
        __m512 vki=_mm512_set1_ps(k[i]), vqi=_mm512_set1_ps(q[i]);
        __m512 t;
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+  0),_mm512_mul_ps(vki,d0)); _mm512_store_ps(row+  0,t); o0=_mm512_fmadd_ps(vqi,t,o0);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 16),_mm512_mul_ps(vki,d1)); _mm512_store_ps(row+ 16,t); o1=_mm512_fmadd_ps(vqi,t,o1);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 32),_mm512_mul_ps(vki,d2)); _mm512_store_ps(row+ 32,t); o2=_mm512_fmadd_ps(vqi,t,o2);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 48),_mm512_mul_ps(vki,d3)); _mm512_store_ps(row+ 48,t); o3=_mm512_fmadd_ps(vqi,t,o3);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 64),_mm512_mul_ps(vki,d4)); _mm512_store_ps(row+ 64,t); o4=_mm512_fmadd_ps(vqi,t,o4);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 80),_mm512_mul_ps(vki,d5)); _mm512_store_ps(row+ 80,t); o5=_mm512_fmadd_ps(vqi,t,o5);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 96),_mm512_mul_ps(vki,d6)); _mm512_store_ps(row+ 96,t); o6=_mm512_fmadd_ps(vqi,t,o6);
        t=_mm512_fmadd_ps(vg,_mm512_load_ps(row+112),_mm512_mul_ps(vki,d7)); _mm512_store_ps(row+112,t); o7=_mm512_fmadd_ps(vqi,t,o7);
      }
      __m512 vsc=_mm512_set1_ps(scale);
      __m512 ov[8]={
        _mm512_mul_ps(o0,vsc), _mm512_mul_ps(o1,vsc), _mm512_mul_ps(o2,vsc), _mm512_mul_ps(o3,vsc),
        _mm512_mul_ps(o4,vsc), _mm512_mul_ps(o5,vsc), _mm512_mul_ps(o6,vsc), _mm512_mul_ps(o7,vsc)
      };
      __m512d vss0=_mm512_setzero_pd(), vss1=_mm512_setzero_pd();
      for(int c=0;c<8;c++){
        __m512d r0=_mm512_cvtps_pd(_mm512_castps512_ps256(ov[c]));
        __m512d r1=_mm512_cvtps_pd(_mm512_extractf32x8_ps(ov[c],1));
        vss0=_mm512_fmadd_pd(r0,r0,vss0);
        vss1=_mm512_fmadd_pd(r1,r1,vss1);
      }
      double ss=_mm512_reduce_add_pd(_mm512_add_pd(vss0,vss1));
      __m512 vrn=_mm512_set1_ps((float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS)));
      float *oh=out+(size_t)hv*LSD;
      const float *z=z_row+(size_t)hv*LSD;
      for(int c=0;c<8;c++){
        int j=c*16;
        __m512 gz=silu512(_mm512_loadu_ps(z+j));
        __m512 vw=_mm512_loadu_ps(wn+j);
        _mm512_storeu_ps(oh+j,_mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(vw,ov[c]),vrn),gz));
      }
    } else {
      for(int i=0;i<LSD;i++){
        if(i+2<LSD) __builtin_prefetch(Sh+(size_t)(i+2)*LSD,1,3);
        float *row=Sh+(size_t)i*LSD;
        __m512 vki=_mm512_set1_ps(k[i]);
        _mm512_store_ps(row+  0,_mm512_fmadd_ps(vg,_mm512_load_ps(row+  0),_mm512_mul_ps(vki,d0)));
        _mm512_store_ps(row+ 16,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 16),_mm512_mul_ps(vki,d1)));
        _mm512_store_ps(row+ 32,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 32),_mm512_mul_ps(vki,d2)));
        _mm512_store_ps(row+ 48,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 48),_mm512_mul_ps(vki,d3)));
        _mm512_store_ps(row+ 64,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 64),_mm512_mul_ps(vki,d4)));
        _mm512_store_ps(row+ 80,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 80),_mm512_mul_ps(vki,d5)));
        _mm512_store_ps(row+ 96,_mm512_fmadd_ps(vg,_mm512_load_ps(row+ 96),_mm512_mul_ps(vki,d6)));
        _mm512_store_ps(row+112,_mm512_fmadd_ps(vg,_mm512_load_ps(row+112),_mm512_mul_ps(vki,d7)));
      }
    }
#elif defined(__AVX2__)
    /* Pass A: row-major 4-row unrolled read of Sh into L1-resident sk_raw[128]. */
    float sk_raw[LSD] __attribute__((aligned(64)));
    memset(sk_raw,0,sizeof sk_raw);
    for(int i=0;i<LSD;i+=4){
      if(i+4<LSD){
        __builtin_prefetch(Sh+(size_t)(i+4)*LSD,0,3);
        __builtin_prefetch(Sh+(size_t)(i+5)*LSD,0,3);
      }
      const float *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
      const float *r2=Sh+(size_t)(i+2)*LSD, *r3=Sh+(size_t)(i+3)*LSD;
      __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
      __m256 vk2=_mm256_set1_ps(k[i+2]), vk3=_mm256_set1_ps(k[i+3]);
      for(int j=0;j<LSD;j+=16){
        __m256 a0=_mm256_load_ps(sk_raw+j), a1=_mm256_load_ps(sk_raw+j+8);
        a0=_mm256_fmadd_ps(_mm256_load_ps(r0+j),vk0,a0);
        a1=_mm256_fmadd_ps(_mm256_load_ps(r0+j+8),vk0,a1);
        a0=_mm256_fmadd_ps(_mm256_load_ps(r1+j),vk1,a0);
        a1=_mm256_fmadd_ps(_mm256_load_ps(r1+j+8),vk1,a1);
        a0=_mm256_fmadd_ps(_mm256_load_ps(r2+j),vk2,a0);
        a1=_mm256_fmadd_ps(_mm256_load_ps(r2+j+8),vk2,a1);
        a0=_mm256_fmadd_ps(_mm256_load_ps(r3+j),vk3,a0);
        a1=_mm256_fmadd_ps(_mm256_load_ps(r3+j+8),vk3,a1);
        _mm256_store_ps(sk_raw+j,a0);
        _mm256_store_ps(sk_raw+j+8,a1);
      }
    }
    float delta[LSD] __attribute__((aligned(64)));
    __m256 vg=_mm256_set1_ps(g), vb=_mm256_set1_ps(beta_h);
    for(int j=0;j<LSD;j+=8)
      _mm256_store_ps(delta+j,_mm256_mul_ps(vb,_mm256_fnmadd_ps(vg,_mm256_load_ps(sk_raw+j),_mm256_loadu_ps(v+j))));
    if(track_drift) dnorm[hv]=vec_norm2_128(delta);
    /* Pass B: row-major 2-row fused Sh update + o accumulation + gated RMSNorm. */
    if(out){
      float obuf[LSD] __attribute__((aligned(64)));
      memset(obuf,0,sizeof obuf);
      for(int i=0;i<LSD;i+=2){
        if(i+2<LSD){
          __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
          __builtin_prefetch(Sh+(size_t)(i+3)*LSD,0,3);
        }
        float *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
        __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
        __m256 vq0=_mm256_set1_ps(q[i+0]), vq1=_mm256_set1_ps(q[i+1]);
        for(int j=0;j<LSD;j+=8){
          __m256 dj=_mm256_load_ps(delta+j);
          __m256 oj=_mm256_load_ps(obuf+j);
          __m256 s0=_mm256_fmadd_ps(vg,_mm256_load_ps(r0+j),_mm256_mul_ps(vk0,dj));
          _mm256_store_ps(r0+j,s0);
          oj=_mm256_fmadd_ps(vq0,s0,oj);
          __m256 s1=_mm256_fmadd_ps(vg,_mm256_load_ps(r1+j),_mm256_mul_ps(vk1,dj));
          _mm256_store_ps(r1+j,s1);
          oj=_mm256_fmadd_ps(vq1,s1,oj);
          _mm256_store_ps(obuf+j,oj);
        }
      }
      __m256 vsc=_mm256_set1_ps(scale);
      __m256d vss0=_mm256_setzero_pd(), vss1=_mm256_setzero_pd();
      for(int j=0;j<LSD;j+=8){
        __m256 oj=_mm256_mul_ps(_mm256_load_ps(obuf+j),vsc);
        _mm256_store_ps(obuf+j,oj);
        __m256d r0=_mm256_cvtps_pd(_mm256_castps256_ps128(oj));
        __m256d r1=_mm256_cvtps_pd(_mm256_extractf128_ps(oj,1));
        vss0=_mm256_fmadd_pd(r0,r0,vss0);
        vss1=_mm256_fmadd_pd(r1,r1,vss1);
      }
      double ss=hsum256d(_mm256_add_pd(vss0,vss1));
      __m256 vrn=_mm256_set1_ps((float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS)));
      float *oh=out+(size_t)hv*LSD;
      const float *z=z_row+(size_t)hv*LSD;
      for(int j=0;j<LSD;j+=8){
        __m256 gz=silu256(_mm256_loadu_ps(z+j));
        __m256 vw=_mm256_loadu_ps(wn+j);
        __m256 oj=_mm256_load_ps(obuf+j);
        _mm256_storeu_ps(oh+j,_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(vw,oj),vrn),gz));
      }
    } else {
      for(int i=0;i<LSD;i+=2){
        if(i+2<LSD){
          __builtin_prefetch(Sh+(size_t)(i+2)*LSD,0,3);
          __builtin_prefetch(Sh+(size_t)(i+3)*LSD,0,3);
        }
        float *r0=Sh+(size_t)(i+0)*LSD, *r1=Sh+(size_t)(i+1)*LSD;
        __m256 vk0=_mm256_set1_ps(k[i+0]), vk1=_mm256_set1_ps(k[i+1]);
        for(int j=0;j<LSD;j+=8){
          __m256 dj=_mm256_load_ps(delta+j);
          _mm256_store_ps(r0+j,_mm256_fmadd_ps(vg,_mm256_load_ps(r0+j),_mm256_mul_ps(vk0,dj)));
          _mm256_store_ps(r1+j,_mm256_fmadd_ps(vg,_mm256_load_ps(r1+j),_mm256_mul_ps(vk1,dj)));
        }
      }
    }
#else
    float sk_raw[LSD];
    memset(sk_raw,0,sizeof sk_raw);
    for(int i=0;i<LSD;i++){
      float ki=k[i]; const float *row=Sh+(size_t)i*LSD;
      for(int j=0;j<LSD;j++) sk_raw[j]+=row[j]*ki;
    }
    float delta[LSD];
    for(int j=0;j<LSD;j++) delta[j]=beta_h*(v[j]-g*sk_raw[j]);
    if(track_drift) dnorm[hv]=vec_norm2_128(delta);
    if(out){
      float obuf[LSD]; memset(obuf,0,sizeof obuf);
      for(int i=0;i<LSD;i++){
        float ki=k[i], qi=q[i]; float *row=Sh+(size_t)i*LSD;
        for(int j=0;j<LSD;j++){
          float sn=g*row[j]+ki*delta[j];
          row[j]=sn; obuf[j]+=qi*sn;
        }
      }
      double ss=0.0;
      for(int j=0;j<LSD;j++){ obuf[j]*=scale; ss+=(double)obuf[j]*(double)obuf[j]; }
      float rn=(float)(1.0/sqrt(ss/(double)LSD+(double)RMS_EPS));
      float *oh=out+(size_t)hv*LSD; const float *z=z_row+(size_t)hv*LSD;
      for(int j=0;j<LSD;j++) oh[j]=wn[j]*obuf[j]*rn*silu_one(z[j]);
    } else {
      for(int i=0;i<LSD;i++){
        float ki=k[i]; float *row=Sh+(size_t)i*LSD;
        for(int j=0;j<LSD;j++) row[j]=g*row[j]+ki*delta[j];
      }
    }
#endif
  }
  if(track_drift && kv_n<=g_kv_budget){
    float sum=0.f;
    for(int hv=0;hv<LVH;hv++) sum+=dnorm[hv];
    DeltaS_score[kv_n]+=sum;
  }
  /* ssm_out gemv is outside: must not call gemv from inside omp single */
}
static inline void gdn_step(int layer, float *qkv_mixed, float *z_row,
                            float *decay, float *beta, float *out) {
  gdn_step_state(layer, Srec, Srec16, SrecDamp, qkv_mixed, z_row, decay, beta, out);
}

#if defined(__AVX2__)
/* Transpose 8 channels x 4 taps of conv weights from AoS [8][4] to SoA [4][8]. */
static inline void conv_load_w8(const float *kw, __m256 *vw0, __m256 *vw1, __m256 *vw2, __m256 *vw3) {
  __m256 r0=_mm256_loadu_ps(kw+ 0), r1=_mm256_loadu_ps(kw+ 8);
  __m256 r2=_mm256_loadu_ps(kw+16), r3=_mm256_loadu_ps(kw+24);
  __m256 a0=_mm256_permute2f128_ps(r0,r2,0x20), a1=_mm256_permute2f128_ps(r0,r2,0x31);
  __m256 a2=_mm256_permute2f128_ps(r1,r3,0x20), a3=_mm256_permute2f128_ps(r1,r3,0x31);
  __m256 t0=_mm256_unpacklo_ps(a0,a1), t1=_mm256_unpackhi_ps(a0,a1);
  __m256 t2=_mm256_unpacklo_ps(a2,a3), t3=_mm256_unpackhi_ps(a2,a3);
  *vw0=_mm256_shuffle_ps(t0,t2,0x44);
  *vw1=_mm256_shuffle_ps(t0,t2,0xEE);
  *vw2=_mm256_shuffle_ps(t1,t3,0x44);
  *vw3=_mm256_shuffle_ps(t1,t3,0xEE);
}
#endif

/* depthwise conv update: mixed QKV row in qkv_mixed, circular SoA Cstate [3][QKV_DIM],
   kernel [QKV_DIM][CONV_K] F32. Overwrites only oldest slot s0 and advances ring head
   cpos_arr[li], eliminating 2/3 of Cstate stores (40 vs 120 KiB/layer). Fuses SiLU. */
static void conv1d_update_state(int layer, float *cstate, uint8_t *cpos_arr, float *qkv_mixed) {
  int li = lin_idx(layer);
  float *cs = cstate + (size_t)li*(CONV_K-1)*QKV_DIM;
  int p0 = cpos_arr[li];
  int p1 = (p0 == 2) ? 0 : (p0 + 1);
  int p2 = (p1 == 2) ? 0 : (p1 + 1);
  float *s0 = cs + (size_t)p0*QKV_DIM;
  const float *s1 = cs + (size_t)p1*QKV_DIM;
  const float *s2 = cs + (size_t)p2*QKV_DIM;
  const float *kw = (const float*)W[layer].ssm_conv.data;
#if CWEN_IDEA_CONV_OMP
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
#endif
  /* in-place is safe: channel c reads s0[c], s1[c], s2[c], qkv_mixed[c] and writes only s0[c] */
#if defined(CWEN_AVX512)
  for(int c=0;c<QKV_DIM;c+=16) {
    __m256 l0,l1,l2,l3, h0,h1,h2,h3;
    conv_load_w8(kw+(size_t)c*CONV_K, &l0,&l1,&l2,&l3);
    conv_load_w8(kw+(size_t)(c+8)*CONV_K, &h0,&h1,&h2,&h3);
    __m512 vw0=_mm512_insertf32x8(_mm512_castps256_ps512(l0),h0,1);
    __m512 vw1=_mm512_insertf32x8(_mm512_castps256_ps512(l1),h1,1);
    __m512 vw2=_mm512_insertf32x8(_mm512_castps256_ps512(l2),h2,1);
    __m512 vw3=_mm512_insertf32x8(_mm512_castps256_ps512(l3),h3,1);
    __m512 vs0=_mm512_load_ps(s0+c), vs1=_mm512_load_ps(s1+c), vs2=_mm512_load_ps(s2+c);
    __m512 vcur=_mm512_loadu_ps(qkv_mixed+c);
    __m512 y=_mm512_fmadd_ps(vcur,vw3,_mm512_fmadd_ps(vs2,vw2,_mm512_fmadd_ps(vs1,vw1,_mm512_mul_ps(vs0,vw0))));
    _mm512_store_ps(s0+c,vcur);
    _mm512_storeu_ps(qkv_mixed+c,silu512(y));
  }
#elif defined(__AVX2__)
  for(int c=0;c<QKV_DIM;c+=8) {
    __m256 vw0,vw1,vw2,vw3;
    conv_load_w8(kw+(size_t)c*CONV_K, &vw0,&vw1,&vw2,&vw3);
    __m256 vs0=_mm256_load_ps(s0+c), vs1=_mm256_load_ps(s1+c), vs2=_mm256_load_ps(s2+c);
    __m256 vcur=_mm256_loadu_ps(qkv_mixed+c);
    __m256 y=_mm256_fmadd_ps(vcur,vw3,_mm256_fmadd_ps(vs2,vw2,_mm256_fmadd_ps(vs1,vw1,_mm256_mul_ps(vs0,vw0))));
    _mm256_store_ps(s0+c,vcur);
    _mm256_storeu_ps(qkv_mixed+c,silu256(y));
  }
#else
  for(int c=0;c<QKV_DIM;c++) {
    const float *w=kw+c*CONV_K;
    float cur=qkv_mixed[c];
    qkv_mixed[c]=silu_one(s0[c]*w[0]+s1[c]*w[1]+s2[c]*w[2]+cur*w[3]);
    s0[c]=cur;
  }
#endif
  cpos_arr[li] = (uint8_t)p1;
}
static inline void conv1d_update(int layer, float *qkv_mixed) {
  conv1d_update_state(layer, Cstate, Cpos, qkv_mixed);
}

/* ---- layers ----
   Fuse shared-x gemvs by one OMP loop calling static inline gemv_row twice.
   Keep separate logical steps; no gemv2 API (see AGENTS.md). */
static inline void
mlp_down_omp(const Tensor *Wd, int Md, int Kd, int wd_nblk_q4,
             int wd_fast, int wd_fast_k, int wd_use_sy, float *sy_buf, int pfd, int hb_prepared) {
  if(!hb_prepared){
    if(wd_use_sy){
#ifdef _OPENMP
#pragma omp single
#endif
      compute_sy_buf(hb,sy_buf,wd_nblk_q4);
    } else if(wd_fast){
#ifdef _OPENMP
#pragma omp single
#endif
      quant_x_q8_0(hb,Q8act,Kd);
    } else if(wd_fast_k){
#ifdef _OPENMP
#pragma omp single
#endif
      quant_x_q8_K(hb,Q8k_act,Kd);
    }
  }
  if(Wd->type==T_Q4_1R4){
    int nbd=(int)q4r_nb(Kd), ng=Md/4;
    const block_q4_1r4 *bd=(const block_q4_1r4*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int g=0;g<ng;g++){
      int i=g*4; float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
      if(wd_fast) dot_q4_1r4_4row_q8(bd+(size_t)g*nbd, Q8act, nbd, &r0,&r1,&r2,&r3);
      else if(wd_use_sy) dot_q4_1r4_4row_sy(bd+(size_t)g*nbd, hb, sy_buf, Kd, &r0,&r1,&r2,&r3);
      else        dot_q4_1r4_4row(bd+(size_t)g*nbd, hb, Kd, &r0,&r1,&r2,&r3);
      x[i]+=r0; x[i+1]+=r1; x[i+2]+=r2; x[i+3]+=r3;
    }
  } else if(Wd->type==T_Q4_0R4){
    int nbd=(int)q4r_nb(Kd), ng=Md/4;
    const block_q4_0r4 *bd=(const block_q4_0r4*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int g=0;g<ng;g++){
      int i=g*4; float r0=0.f, r1=0.f, r2=0.f, r3=0.f;
      if(wd_fast) dot_q4_0r4_4row_q8(bd+(size_t)g*nbd, Q8act, nbd, &r0,&r1,&r2,&r3);
      else        dot_q4_0r4_4row(bd+(size_t)g*nbd, hb, Kd, &r0,&r1,&r2,&r3);
      x[i]+=r0; x[i+1]+=r1; x[i+2]+=r2; x[i+3]+=r3;
    }
  } else if(Wd->type==T_Q4_KR2){
    int nbk=Kd/QK_K, ng=Md/2;
    const block_q4_kr2 *bd=(const block_q4_kr2*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int g=0;g<ng;g++){
      int i=g*2; float r0=0.f, r1=0.f;
      if(wd_fast_k) dot_q4_kr2_2row_q8k(bd+(size_t)g*nbk, Q8k_act, Kd, &r0,&r1);
      else if(wd_use_sy) dot_q4_kr2_2row_sy(bd+(size_t)g*nbk, hb, sy_buf, Kd, &r0,&r1);
      else { r0=dot_q4_kr2_row(bd+(size_t)g*nbk, 0, hb, Kd); r1=dot_q4_kr2_row(bd+(size_t)g*nbk, 1, hb, Kd); }
      x[i]+=r0; x[i+1]+=r1;
    }
  } else if(Wd->type==T_Q5_KR2){
    int nbk=Kd/QK_K, ng=Md/2;
    const block_q5_kr2 *bd=(const block_q5_kr2*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int g=0;g<ng;g++){
      int i=g*2; float r0=0.f, r1=0.f;
      if(wd_fast_k) dot_q5_kr2_2row_q8k(bd+(size_t)g*nbk, Q8k_act, Kd, &r0,&r1);
      else if(wd_use_sy) dot_q5_kr2_2row_sy(bd+(size_t)g*nbk, hb, sy_buf, Kd, &r0,&r1);
      else { r0=dot_q5_kr2_row(bd+(size_t)g*nbk, 0, hb, Kd); r1=dot_q5_kr2_row(bd+(size_t)g*nbk, 1, hb, Kd); }
      x[i]+=r0; x[i+1]+=r1;
    }
  } else if(Wd->type==T_Q4_K){
    int nbk=Kd/QK_K;
    const block_q4_K *bd=(const block_q4_K*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i+=2){
      if(i+1<Md){
        float r0=0.f, r1=0.f;
        if(wd_fast_k) dot_q4_K_2row_q8k(bd+(size_t)i*nbk, bd+(size_t)(i+1)*nbk, Q8k_act, Kd, &r0,&r1);
        else { r0=dot_q4_K(bd+(size_t)i*nbk, hb, Kd); r1=dot_q4_K(bd+(size_t)(i+1)*nbk, hb, Kd); }
        x[i]+=r0; x[i+1]+=r1;
      } else {
        x[i]+=wd_fast_k?dot_q4_K_q8k(bd+(size_t)i*nbk, Q8k_act, Kd):dot_q4_K(bd+(size_t)i*nbk, hb, Kd);
      }
    }
  } else if(Wd->type==T_Q4_0RS){
    int nbd=(int)q4r_nb(Kd); size_t rqsd=(size_t)nbd*16, rscd=(size_t)nbd;
    const uint8_t *qd=(const uint8_t*)Wd->data;
    const uint16_t *sd=(const uint16_t*)Wd->scales;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i+=2){
      if(i+1<Md){
        float r0=0.0f, r1=0.0f;
        if(wd_fast) dot_q4_0rs_2row_q8(qd+(size_t)i*rqsd,sd+(size_t)i*rscd,
                                       qd+(size_t)(i+1)*rqsd,sd+(size_t)(i+1)*rscd,
                                       Q8act,nbd,&r0,&r1);
        else        dot_q4_0rs_2row(qd+(size_t)i*rqsd,sd+(size_t)i*rscd,
                                    qd+(size_t)(i+1)*rqsd,sd+(size_t)(i+1)*rscd,
                                    hb,Kd,&r0,&r1);
        x[i]+=r0; x[i+1]+=r1;
      } else {
        x[i]+=wd_fast?dot_q4_0rs_q8(qd+(size_t)i*rqsd,sd+(size_t)i*rscd,Q8act,nbd)
                     :dot_q4_0rs(qd+(size_t)i*rqsd,sd+(size_t)i*rscd,hb,Kd);
      }
    }
  } else if(wd_fast && Wd->type==T_Q4_1){
    const block_q4_1 *bd=(const block_q4_1*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i+=4){
      if(i+3<Md){
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        dot_q4_1_4row_q8(bd+(size_t)i*wd_nblk_q4, bd+(size_t)(i+1)*wd_nblk_q4,
                         bd+(size_t)(i+2)*wd_nblk_q4, bd+(size_t)(i+3)*wd_nblk_q4,
                         Q8act, wd_nblk_q4, &r0, &r1, &r2, &r3);
        x[i]+=r0; x[i+1]+=r1; x[i+2]+=r2; x[i+3]+=r3;
      } else {
        for(int j=i;j<Md;j++) x[j]+=dot_q4_1_q8(bd+(size_t)j*wd_nblk_q4, Q8act, wd_nblk_q4);
      }
    }
  } else if(Wd->type==T_Q4_1){
    const block_q4_1 *bd=(const block_q4_1*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i+=2){
      if(i+1<Md){
        float r0=0.0f, r1=0.0f;
        if(wd_use_sy) dot_q4_1_2row_sy(bd+(size_t)i*wd_nblk_q4, bd+(size_t)(i+1)*wd_nblk_q4, hb, sy_buf, Kd, &r0, &r1);
        else          dot_q4_1_2row(bd+(size_t)i*wd_nblk_q4, bd+(size_t)(i+1)*wd_nblk_q4, hb, Kd, &r0, &r1);
        x[i]+=r0; x[i+1]+=r1;
      } else {
        x[i]+=dot_q4_1(bd+(size_t)i*wd_nblk_q4, hb, Kd);
      }
    }
  } else if(wd_fast && Wd->type==T_Q4_0){
    const block_q4_0 *bd=(const block_q4_0*)Wd->data;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i+=4){
      if(i+3<Md){
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        dot_q4_0_4row_q8(bd+(size_t)i*wd_nblk_q4, bd+(size_t)(i+1)*wd_nblk_q4,
                         bd+(size_t)(i+2)*wd_nblk_q4, bd+(size_t)(i+3)*wd_nblk_q4,
                         Q8act, wd_nblk_q4, &r0, &r1, &r2, &r3);
        x[i]+=r0; x[i+1]+=r1; x[i+2]+=r2; x[i+3]+=r3;
      } else {
        for(int j=i;j<Md;j++) x[j]+=dot_q4_0_q8(bd+(size_t)j*wd_nblk_q4, Q8act, wd_nblk_q4);
      }
    }
  } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<Md;i++){
      gemv_pf_row(Wd,i,pfd,Md);
      x[i]+=gemv_row_q8(Wd,hb,wd_fast?Q8act:NULL,i);
    }
  }
}

static void mlp(int layer) {
  const Tensor *Wg=&W[layer].ffn_gate, *Wu=&W[layer].ffn_up, *Wd=&W[layer].ffn_down;
#if CWEN_IDEA_SERIAL_MLP
  gemv(Wg, xb, hb); gemv(Wu, xb, hb2);
  silu_mul(hb, hb2, I); gemv_add(Wd, hb, x);
  if(g_streaming){ stream_evict(Wg); stream_evict(Wu); stream_evict(Wd); }
  return;
#else
  int M=Wg->ne1, K=Wg->ne0;
  int Md=Wd->ne1, Kd=Wd->ne0;
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  /* One OMP team: fused (gate+up+silu) -> down+residual_add (one GOMP fork). */
  int gate_up_ok = (Wg->ne0==Wu->ne0 && Wg->ne1==Wu->ne1) && dual_mat_ok(Wg,Wu);
  int use=gemv_use_omp(M,K)||gemv_use_omp(Md,Kd);
  if(!use){
    if(gate_up_ok){ gemv_dual_same_shape(Wg,Wu,xb,hb,hb2); if(g_streaming) stream_evict(Wg); }
    else { gemv(Wg,xb,hb); if(g_streaming) stream_evict(Wg); gemv(Wu,xb,hb2); if(g_streaming) stream_evict(Wu); }
    silu_mul(hb, hb2, I);
    gemv_add(Wd, hb, x);
    if(g_streaming) stream_evict(Wd);
    return;
  }
  const block_q8_act *qx=NULL;
  if(g_fast_int8 && (K/QK4)<=MAX_Q8_ACT_BLK){ quant_x_q8_0(xb,Q8act,K); qx=Q8act; }
  float sy_buf[1024];
  int wd_nblk_q4=Kd/QK4, wd_nblk_k=Kd/QK_K;
  int wd_fast=(g_fast_int8 && wd_nblk_q4<=MAX_Q8_ACT_BLK &&
               (Wd->type==T_Q4_0RS || Wd->type==T_Q4_0 || Wd->type==T_Q4_0R4 ||
                Wd->type==T_Q4_1 || Wd->type==T_Q4_1R4));
  int wd_fast_k=(g_fast_int8 && (Kd%QK_K)==0 && wd_nblk_k<=MAX_Q8_K_ACT_BLK &&
                 (Wd->type==T_Q4_KR2 || Wd->type==T_Q4_K ||
                  (Wd->type==T_Q5_KR2 && !g_dynamic_int8)));
  int wd_use_sy=(!wd_fast && !wd_fast_k && wd_nblk_q4<=1024 &&
                 (Wd->type==T_Q4_1 || Wd->type==T_Q4_1R4 || Wd->type==T_Q4_KR2 || Wd->type==T_Q5_KR2));
  if(gate_up_ok){
    int nb=(int)q4r_nb(K);
    int il=(Wg->type==T_Q4_0RSI);
    size_t rqs=il?q4rsi_row_qs(K):((size_t)nb*16);
    size_t rsc=il?((size_t)nb*2):(size_t)nb;
    const uint8_t *qg=(const uint8_t*)Wg->data, *qu=il?NULL:(const uint8_t*)Wu->data;
    const uint16_t *sg=(const uint16_t*)Wg->scales, *su=il?NULL:(const uint16_t*)Wu->scales;
    int need_evict_gu=(g_streaming && !(Rfd>=0 && LayerR_hi[layer]>LayerR_lo[layer]));
    block_q8_act qx_xb[256] __attribute__((aligned(64)));
#if defined(__AVX2__) && !defined(CWEN_AVX512)
    int fuse_prep=((M&31)==0 && M==Kd && ((wd_fast && g_act_sparse_thresh==0.0f && nb<=256) || wd_use_sy));
    if(fuse_prep && wd_fast){
      if(qx){ memcpy(qx_xb, qx, (size_t)nb*sizeof(block_q8_act)); qx=qx_xb; }
      Q8act_sparse=0;
    }
#else
    (void)qx_xb;
    int fuse_prep=0;
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#if defined(CWEN_AVX512)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for(int i=0;i<M;i+=16){
        float gbuf[16] __attribute__((aligned(64))), ubuf[16] __attribute__((aligned(64)));
        int lim=i+16<=M?16:(M-i);
        if(qx && il){
          int k=0;
          for(;k+1<lim;k+=2){
            int r=i+k;
            if(r+pfd+1<M){ cwen_pf_w(qg+(size_t)(r+pfd)*rqs); cwen_pf_w(qg+(size_t)(r+pfd+1)*rqs); }
            dot_q4_0rsi_2mat_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                     qg+(size_t)(r+1)*rqs, sg+(size_t)(r+1)*rsc,
                                     qx, nb, gbuf+k, ubuf+k, gbuf+k+1, ubuf+k+1);
          }
          if(k<lim) dot_q4_0rsi_2mat_q8(qg+(size_t)(i+k)*rqs, sg+(size_t)(i+k)*rsc, qx, nb, gbuf+k, ubuf+k);
        } else {
          for(int k=0;k<lim;k++){
            int r=i+k;
            if(r+pfd<M){
              cwen_pf_w(qg+(size_t)(r+pfd)*rqs);
              if(!il) cwen_pf_w(qu+(size_t)(r+pfd)*rqs);
            }
            if(qx){
              dot_q4_0rs_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                 qu+(size_t)r*rqs, su+(size_t)r*rsc, qx, nb, gbuf+k, ubuf+k);
            } else {
              if(il) dot_q4_0rsi_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
              else   dot_q4_0rs_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                     qu+(size_t)r*rqs, su+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
            }
          }
        }
        if(lim==16)
          _mm512_storeu_ps(hb+i,_mm512_mul_ps(silu512(_mm512_load_ps(gbuf)),_mm512_load_ps(ubuf)));
        else
          for(int k=0;k<lim;k++) hb[i+k]=silu_one(gbuf[k])*ubuf[k];
      }
#elif defined(__AVX2__)
      if(fuse_prep){
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(int i=0;i<M;i+=32){
          __m256 hv[4];
          for(int g4=0;g4<4;g4++){
            int base=i+g4*8;
            float gbuf[8] __attribute__((aligned(32))), ubuf[8] __attribute__((aligned(32)));
            if(qx && il){
              for(int k=0;k<8;k+=2){
                int r=base+k;
                if(r+pfd+1<M){ cwen_pf_w(qg+(size_t)(r+pfd)*rqs); cwen_pf_w(qg+(size_t)(r+pfd+1)*rqs); }
                dot_q4_0rsi_2mat_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                         qg+(size_t)(r+1)*rqs, sg+(size_t)(r+1)*rsc,
                                         qx, nb, gbuf+k, ubuf+k, gbuf+k+1, ubuf+k+1);
              }
            } else {
              for(int k=0;k<8;k++){
                int r=base+k;
                if(r+pfd<M){
                  cwen_pf_w(qg+(size_t)(r+pfd)*rqs);
                  if(!il) cwen_pf_w(qu+(size_t)(r+pfd)*rqs);
                }
                if(qx){
                  dot_q4_0rs_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                     qu+(size_t)r*rqs, su+(size_t)r*rsc, qx, nb, gbuf+k, ubuf+k);
                } else {
                  if(il) dot_q4_0rsi_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
                  else   dot_q4_0rs_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                         qu+(size_t)r*rqs, su+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
                }
              }
            }
            hv[g4]=_mm256_mul_ps(silu256(_mm256_load_ps(gbuf)),_mm256_load_ps(ubuf));
          }
          if(wd_fast){
            quant_q8_0_blk32_avx2(hv[0],hv[1],hv[2],hv[3],&Q8act[i>>5]);
          } else {
            _mm256_storeu_ps(hb+i+0,hv[0]); _mm256_storeu_ps(hb+i+8,hv[1]);
            _mm256_storeu_ps(hb+i+16,hv[2]); _mm256_storeu_ps(hb+i+24,hv[3]);
            sy_buf[i>>5]=hsum256(_mm256_add_ps(_mm256_add_ps(hv[0],hv[1]),_mm256_add_ps(hv[2],hv[3])));
          }
        }
      } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for(int i=0;i<M;i+=8){
        float gbuf[8] __attribute__((aligned(32))), ubuf[8] __attribute__((aligned(32)));
        int lim=i+8<=M?8:(M-i);
        if(qx && il){
          int k=0;
          for(;k+1<lim;k+=2){
            int r=i+k;
            if(r+pfd+1<M){ cwen_pf_w(qg+(size_t)(r+pfd)*rqs); cwen_pf_w(qg+(size_t)(r+pfd+1)*rqs); }
            dot_q4_0rsi_2mat_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                     qg+(size_t)(r+1)*rqs, sg+(size_t)(r+1)*rsc,
                                     qx, nb, gbuf+k, ubuf+k, gbuf+k+1, ubuf+k+1);
          }
          if(k<lim) dot_q4_0rsi_2mat_q8(qg+(size_t)(i+k)*rqs, sg+(size_t)(i+k)*rsc, qx, nb, gbuf+k, ubuf+k);
        } else {
          for(int k=0;k<lim;k++){
            int r=i+k;
            if(r+pfd<M){
              cwen_pf_w(qg+(size_t)(r+pfd)*rqs);
              if(!il) cwen_pf_w(qu+(size_t)(r+pfd)*rqs);
            }
            if(qx){
              dot_q4_0rs_2row_q8(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                 qu+(size_t)r*rqs, su+(size_t)r*rsc, qx, nb, gbuf+k, ubuf+k);
            } else {
              if(il) dot_q4_0rsi_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
              else   dot_q4_0rs_2mat(qg+(size_t)r*rqs, sg+(size_t)r*rsc,
                                     qu+(size_t)r*rqs, su+(size_t)r*rsc, xb, K, gbuf+k, ubuf+k);
            }
          }
        }
        if(lim==8)
          _mm256_storeu_ps(hb+i,_mm256_mul_ps(silu256(_mm256_load_ps(gbuf)),_mm256_load_ps(ubuf)));
        else
          for(int k=0;k<lim;k++) hb[i+k]=silu_one(gbuf[k])*ubuf[k];
      }
      }
#else
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for(int i=0;i<M;i++){
        float gv=0.f, uv=0.f;
        if(qx){
          if(il) dot_q4_0rsi_2mat_q8(qg+(size_t)i*rqs, sg+(size_t)i*rsc, qx, nb, &gv, &uv);
          else   dot_q4_0rs_2row_q8(qg+(size_t)i*rqs, sg+(size_t)i*rsc,
                                    qu+(size_t)i*rqs, su+(size_t)i*rsc, qx, nb, &gv, &uv);
        } else {
          if(il) dot_q4_0rsi_2mat(qg+(size_t)i*rqs, sg+(size_t)i*rsc, xb, K, &gv, &uv);
          else   dot_q4_0rs_2mat(qg+(size_t)i*rqs, sg+(size_t)i*rsc,
                                 qu+(size_t)i*rqs, su+(size_t)i*rsc, xb, K, &gv, &uv);
        }
        hb[i]=silu_one(gv)*uv;
      }
#endif
      if(need_evict_gu){
#ifdef _OPENMP
#pragma omp single
#endif
        { stream_evict(Wg); if(!il) stream_evict(Wu); }
      }
      mlp_down_omp(Wd, Md, Kd, wd_nblk_q4, wd_fast, wd_fast_k, wd_use_sy, sy_buf, pfd, fuse_prep);
    }
    if(need_evict_gu) stream_evict(Wd);
    return;
  }
  int q4_pair=(qx!=NULL && Wg->type==T_Q4_0 && Wu->type==T_Q4_0 && Wg->ne0==Wu->ne0);
  int nb_gu=K/QK4;
  const block_q4_0 *bg_q4=q4_pair?(const block_q4_0*)Wg->data:NULL;
  const block_q4_0 *bu_q4=q4_pair?(const block_q4_0*)Wu->data:NULL;
#if defined(CWEN_AVX512) || defined(__AVX2__)
  int q4r4_pair=(Wg->type==T_Q4_0R4 && Wu->type==T_Q4_0R4 && Wg->ne0==Wu->ne0 && (M&3)==0);
  int q4kr2_pair=(Wg->type==T_Q4_KR2 && Wu->type==T_Q4_KR2 && Wg->ne0==Wu->ne0 && (M&1)==0);
  const block_q8_K *qxk=NULL;
  float sy_gu[1024];
  int gu_use_sy=0;
  if(q4kr2_pair){
    if(g_fast_int8 && (K%QK_K)==0 && (K/QK_K)<=MAX_Q8_K_ACT_BLK){
      quant_x_q8_K(xb,Q8k_act,K); qxk=Q8k_act;
    } else if(nb_gu<=1024){
      compute_sy_buf(xb,sy_gu,nb_gu); gu_use_sy=1;
    }
  }
  int nbk_gu=K/QK_K;
  const block_q4_0r4 *bg_r4=q4r4_pair?(const block_q4_0r4*)Wg->data:NULL;
  const block_q4_0r4 *bu_r4=q4r4_pair?(const block_q4_0r4*)Wu->data:NULL;
  const block_q4_kr2 *bg_kr2=q4kr2_pair?(const block_q4_kr2*)Wg->data:NULL;
  const block_q4_kr2 *bu_kr2=q4kr2_pair?(const block_q4_kr2*)Wu->data:NULL;
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
#if defined(CWEN_AVX512)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<M;i+=16){
      float gbuf[16] __attribute__((aligned(64))), ubuf[16] __attribute__((aligned(64)));
      int lim=i+16<=M?16:(M-i);
      if(q4r4_pair && (lim&3)==0){
        for(int k=0;k<lim;k+=4){
          int g=(i+k)>>2;
          if(qx){
            dot_q4_0r4_4row_q8(bg_r4+(size_t)g*nb_gu, qx, nb_gu, gbuf+k, gbuf+k+1, gbuf+k+2, gbuf+k+3);
            dot_q4_0r4_4row_q8(bu_r4+(size_t)g*nb_gu, qx, nb_gu, ubuf+k, ubuf+k+1, ubuf+k+2, ubuf+k+3);
          } else {
            dot_q4_0r4_4row(bg_r4+(size_t)g*nb_gu, xb, K, gbuf+k, gbuf+k+1, gbuf+k+2, gbuf+k+3);
            dot_q4_0r4_4row(bu_r4+(size_t)g*nb_gu, xb, K, ubuf+k, ubuf+k+1, ubuf+k+2, ubuf+k+3);
          }
        }
      } else if(q4kr2_pair && (lim&1)==0){
        for(int k=0;k<lim;k+=2){
          int g=(i+k)>>1;
          if(qxk){
            dot_q4_kr2_2row_q8k(bg_kr2+(size_t)g*nbk_gu, qxk, K, gbuf+k, gbuf+k+1);
            dot_q4_kr2_2row_q8k(bu_kr2+(size_t)g*nbk_gu, qxk, K, ubuf+k, ubuf+k+1);
          } else if(gu_use_sy){
            dot_q4_kr2_2row_sy(bg_kr2+(size_t)g*nbk_gu, xb, sy_gu, K, gbuf+k, gbuf+k+1);
            dot_q4_kr2_2row_sy(bu_kr2+(size_t)g*nbk_gu, xb, sy_gu, K, ubuf+k, ubuf+k+1);
          } else {
            gbuf[k]=dot_q4_kr2_row(bg_kr2+(size_t)g*nbk_gu, 0, xb, K);
            gbuf[k+1]=dot_q4_kr2_row(bg_kr2+(size_t)g*nbk_gu, 1, xb, K);
            ubuf[k]=dot_q4_kr2_row(bu_kr2+(size_t)g*nbk_gu, 0, xb, K);
            ubuf[k+1]=dot_q4_kr2_row(bu_kr2+(size_t)g*nbk_gu, 1, xb, K);
          }
        }
      } else if(q4_pair){
        for(int k=0;k<lim;k+=2){
          int r=i+k;
          if(k+1<lim){
            gemv_pf_row(Wg,r,pfd,M); gemv_pf_row(Wg,r+1,pfd,M);
#if !CWEN_IDEA_PF_ONE
            gemv_pf_row(Wu,r,pfd,M); gemv_pf_row(Wu,r+1,pfd,M);
#endif
            dot_q4_0_4row_q8(bg_q4+(size_t)r*nb_gu, bg_q4+(size_t)(r+1)*nb_gu,
                             bu_q4+(size_t)r*nb_gu, bu_q4+(size_t)(r+1)*nb_gu,
                             qx, nb_gu, gbuf+k, gbuf+k+1, ubuf+k, ubuf+k+1);
          } else {
            dot_q4_0_2row_q8(bg_q4+(size_t)r*nb_gu, bu_q4+(size_t)r*nb_gu, qx, nb_gu, gbuf+k, ubuf+k);
          }
        }
      } else {
        for(int k=0;k<lim;k++){
          int r=i+k;
          gemv_pf_row(Wg,r,pfd,M);
#if !CWEN_IDEA_PF_ONE
          gemv_pf_row(Wu,r,pfd,M);
#endif
          gbuf[k]=gemv_row_q8(Wg,xb,qx,r); ubuf[k]=gemv_row_q8(Wu,xb,qx,r);
        }
      }
      if(lim==16)
        _mm512_storeu_ps(hb+i,_mm512_mul_ps(silu512(_mm512_load_ps(gbuf)),_mm512_load_ps(ubuf)));
      else
        for(int k=0;k<lim;k++) hb[i+k]=silu_one(gbuf[k])*ubuf[k];
    }
#elif defined(__AVX2__)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<M;i+=8){
      float gbuf[8] __attribute__((aligned(32))), ubuf[8] __attribute__((aligned(32)));
      int lim=i+8<=M?8:(M-i);
      if(q4r4_pair && (lim&3)==0){
        for(int k=0;k<lim;k+=4){
          int g=(i+k)>>2;
          if(qx){
            dot_q4_0r4_4row_q8(bg_r4+(size_t)g*nb_gu, qx, nb_gu, gbuf+k, gbuf+k+1, gbuf+k+2, gbuf+k+3);
            dot_q4_0r4_4row_q8(bu_r4+(size_t)g*nb_gu, qx, nb_gu, ubuf+k, ubuf+k+1, ubuf+k+2, ubuf+k+3);
          } else {
            dot_q4_0r4_4row(bg_r4+(size_t)g*nb_gu, xb, K, gbuf+k, gbuf+k+1, gbuf+k+2, gbuf+k+3);
            dot_q4_0r4_4row(bu_r4+(size_t)g*nb_gu, xb, K, ubuf+k, ubuf+k+1, ubuf+k+2, ubuf+k+3);
          }
        }
      } else if(q4kr2_pair && (lim&1)==0){
        for(int k=0;k<lim;k+=2){
          int g=(i+k)>>1;
          if(qxk){
            dot_q4_kr2_2row_q8k(bg_kr2+(size_t)g*nbk_gu, qxk, K, gbuf+k, gbuf+k+1);
            dot_q4_kr2_2row_q8k(bu_kr2+(size_t)g*nbk_gu, qxk, K, ubuf+k, ubuf+k+1);
          } else if(gu_use_sy){
            dot_q4_kr2_2row_sy(bg_kr2+(size_t)g*nbk_gu, xb, sy_gu, K, gbuf+k, gbuf+k+1);
            dot_q4_kr2_2row_sy(bu_kr2+(size_t)g*nbk_gu, xb, sy_gu, K, ubuf+k, ubuf+k+1);
          } else {
            gbuf[k]=dot_q4_kr2_row(bg_kr2+(size_t)g*nbk_gu, 0, xb, K);
            gbuf[k+1]=dot_q4_kr2_row(bg_kr2+(size_t)g*nbk_gu, 1, xb, K);
            ubuf[k]=dot_q4_kr2_row(bu_kr2+(size_t)g*nbk_gu, 0, xb, K);
            ubuf[k+1]=dot_q4_kr2_row(bu_kr2+(size_t)g*nbk_gu, 1, xb, K);
          }
        }
      } else if(q4_pair){
        for(int k=0;k<lim;k+=2){
          int r=i+k;
          if(k+1<lim){
            gemv_pf_row(Wg,r,pfd,M); gemv_pf_row(Wg,r+1,pfd,M);
#if !CWEN_IDEA_PF_ONE
            gemv_pf_row(Wu,r,pfd,M); gemv_pf_row(Wu,r+1,pfd,M);
#endif
            dot_q4_0_4row_q8(bg_q4+(size_t)r*nb_gu, bg_q4+(size_t)(r+1)*nb_gu,
                             bu_q4+(size_t)r*nb_gu, bu_q4+(size_t)(r+1)*nb_gu,
                             qx, nb_gu, gbuf+k, gbuf+k+1, ubuf+k, ubuf+k+1);
          } else {
            dot_q4_0_2row_q8(bg_q4+(size_t)r*nb_gu, bu_q4+(size_t)r*nb_gu, qx, nb_gu, gbuf+k, ubuf+k);
          }
        }
      } else {
        for(int k=0;k<lim;k++){
          int r=i+k;
          gemv_pf_row(Wg,r,pfd,M);
#if !CWEN_IDEA_PF_ONE
          gemv_pf_row(Wu,r,pfd,M);
#endif
          gbuf[k]=gemv_row_q8(Wg,xb,qx,r); ubuf[k]=gemv_row_q8(Wu,xb,qx,r);
        }
      }
      if(lim==8)
        _mm256_storeu_ps(hb+i,_mm256_mul_ps(silu256(_mm256_load_ps(gbuf)),_mm256_load_ps(ubuf)));
      else
        for(int k=0;k<lim;k++) hb[i+k]=silu_one(gbuf[k])*ubuf[k];
    }
#else
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for(int i=0;i<M;i++){
      gemv_pf_row(Wg,i,pfd,M);
#if !CWEN_IDEA_PF_ONE
      gemv_pf_row(Wu,i,pfd,M);
#endif
      if(q4_pair){
        float gv=0.f, uv=0.f;
        dot_q4_0_2row_q8(bg_q4+(size_t)i*nb_gu, bu_q4+(size_t)i*nb_gu, qx, nb_gu, &gv, &uv);
        hb[i]=silu_one(gv)*uv;
      } else {
        hb[i]=silu_one(gemv_row_q8(Wg,xb,qx,i))*gemv_row_q8(Wu,xb,qx,i);
      }
    }
#endif
    if(g_streaming){
#ifdef _OPENMP
#pragma omp single
#endif
      { stream_evict(Wg); stream_evict(Wu); }
    }
    mlp_down_omp(Wd, Md, Kd, wd_nblk_q4, wd_fast, wd_fast_k, wd_use_sy, sy_buf, pfd, 0);
  }
  if(g_streaming) stream_evict(Wd);
#endif
}

static void layer_linear(int layer) {
  rmsnorm(xb, x, (const float*)W[layer].attn_norm.data, H);
#if CWEN_IDEA_MADV_SEQ
  madvise_span(&W[layer].qkv, MADV_SEQUENTIAL);
  madvise_span(&W[layer].ffn_gate, MADV_SEQUENTIAL);
#endif
  /* Fused shared-xb region: qkv + gate_z + ssm_alpha + ssm_beta in one OMP team */
  const Tensor *Wq=&W[layer].qkv, *Wz=&W[layer].gate_z;
  const Tensor *Wa=&W[layer].ssm_alpha, *Wb=&W[layer].ssm_beta;
  const float *dt=(const float*)W[layer].ssm_dt.data;
  const float *A=(const float*)W[layer].ssm_a.data;
  int Mq=Wq->ne1, Mz=Wz->ne1, K=Wq->ne0;
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int use_omp=gemv_use_omp(Mq,K)||gemv_use_omp(Mz,Wz->ne0);
  const block_q8_act *qx=NULL;
  if(g_fast_int8 && (K/QK4)<=MAX_Q8_ACT_BLK){ quant_x_q8_0(xb,Q8act,K); qx=Q8act; }
  const block_q8_K *qxk=NULL;
  float sy_lin[1024]; int lin_use_sy=0;
  if(Wq->type==T_Q4_KR2 || Wz->type==T_Q4_KR2){
    if(g_fast_int8 && (K%QK_K)==0 && (K/QK_K)<=MAX_Q8_K_ACT_BLK){
      quant_x_q8_K(xb,Q8k_act,K); qxk=Q8k_act;
    } else if((K/QK4)<=1024){
      compute_sy_buf(xb,sy_lin,K/QK4); lin_use_sy=1;
    }
  }
#ifdef _OPENMP
#pragma omp parallel if(use_omp)
#endif
  {
    if(Wq->type==T_Q4_0RS && Wz->type==T_Q4_0RS && Wq->ne0==Wz->ne0){
      int Mmin=Mq<Mz?Mq:Mz;
      int nb=(int)q4r_nb(K); size_t rqs=(size_t)nb*16, rsc=(size_t)nb;
      const uint8_t *qq=(const uint8_t*)Wq->data, *qz=(const uint8_t*)Wz->data;
      const uint16_t *sq=(const uint16_t*)Wq->scales, *sz=(const uint16_t*)Wz->scales;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mmin;i++){
        if(i+pfd<Mmin){ cwen_pf_w(qq+(size_t)(i+pfd)*rqs); cwen_pf_w(qz+(size_t)(i+pfd)*rqs); }
        if(qx) dot_q4_0rs_2row_q8(qq+(size_t)i*rqs,sq+(size_t)i*rsc,
                                  qz+(size_t)i*rqs,sz+(size_t)i*rsc,qx,nb,qkvb+i,zb+i);
        else   dot_q4_0rs_2mat(qq+(size_t)i*rqs,sq+(size_t)i*rsc,
                               qz+(size_t)i*rqs,sz+(size_t)i*rsc,xb,K,qkvb+i,zb+i);
      }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int j=Mmin;j<Mq;j+=2){
        if(j+1<Mq){
          if(j+pfd+1<Mq){ cwen_pf_w(qq+(size_t)(j+pfd)*rqs); cwen_pf_w(qq+(size_t)(j+pfd+1)*rqs); }
          if(qx) dot_q4_0rs_2row_q8(qq+(size_t)j*rqs,sq+(size_t)j*rsc,
                                    qq+(size_t)(j+1)*rqs,sq+(size_t)(j+1)*rsc,qx,nb,qkvb+j,qkvb+j+1);
          else   dot_q4_0rs_2row(qq+(size_t)j*rqs,sq+(size_t)j*rsc,
                                 qq+(size_t)(j+1)*rqs,sq+(size_t)(j+1)*rsc,xb,K,qkvb+j,qkvb+j+1);
        } else {
          qkvb[j]=qx?dot_q4_0rs_q8(qq+(size_t)j*rqs,sq+(size_t)j*rsc,qx,nb)
                    :dot_q4_0rs(qq+(size_t)j*rqs,sq+(size_t)j*rsc,xb,K);
        }
      }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int j=Mmin;j<Mz;j+=2){
        if(j+1<Mz){
          if(j+pfd+1<Mz){ cwen_pf_w(qz+(size_t)(j+pfd)*rqs); cwen_pf_w(qz+(size_t)(j+pfd+1)*rqs); }
          if(qx) dot_q4_0rs_2row_q8(qz+(size_t)j*rqs,sz+(size_t)j*rsc,
                                    qz+(size_t)(j+1)*rqs,sz+(size_t)(j+1)*rsc,qx,nb,zb+j,zb+j+1);
          else   dot_q4_0rs_2row(qz+(size_t)j*rqs,sz+(size_t)j*rsc,
                                 qz+(size_t)(j+1)*rqs,sz+(size_t)(j+1)*rsc,xb,K,zb+j,zb+j+1);
        } else {
          zb[j]=qx?dot_q4_0rs_q8(qz+(size_t)j*rqs,sz+(size_t)j*rsc,qx,nb)
                  :dot_q4_0rs(qz+(size_t)j*rqs,sz+(size_t)j*rsc,xb,K);
        }
      }
    } else {
      if(Wq->type==T_Q4_0R4){
        const block_q4_0r4 *bq=(const block_q4_0r4*)Wq->data;
        int nb=(int)q4r_nb(K), ng=Mq/4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int g=0;g<ng;g++){
          int i=g*4;
          if(qx) dot_q4_0r4_4row_q8(bq+(size_t)g*nb,qx,nb,qkvb+i,qkvb+i+1,qkvb+i+2,qkvb+i+3);
          else   dot_q4_0r4_4row(bq+(size_t)g*nb,xb,K,qkvb+i,qkvb+i+1,qkvb+i+2,qkvb+i+3);
        }
      } else if(Wq->type==T_Q4_KR2){
        const block_q4_kr2 *bq=(const block_q4_kr2*)Wq->data;
        int nbk=K/QK_K, ng=Mq/2;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int g=0;g<ng;g++){
          int i=g*2;
          if(qxk) dot_q4_kr2_2row_q8k(bq+(size_t)g*nbk,qxk,K,qkvb+i,qkvb+i+1);
          else if(lin_use_sy) dot_q4_kr2_2row_sy(bq+(size_t)g*nbk,xb,sy_lin,K,qkvb+i,qkvb+i+1);
          else { qkvb[i]=dot_q4_kr2_row(bq+(size_t)g*nbk,0,xb,K); qkvb[i+1]=dot_q4_kr2_row(bq+(size_t)g*nbk,1,xb,K); }
        }
      } else if(qx && Wq->type==T_Q4_0){
        const block_q4_0 *bq=(const block_q4_0*)Wq->data;
        size_t rb=row_bytes(T_Q4_0,K); int nb=K/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mq;i+=4){
          if(i+3<Mq){
            if(i+pfd+3<Mq){
              cwen_pf_w((const char*)bq+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+1)*rb);
              cwen_pf_w((const char*)bq+(size_t)(i+pfd+2)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+3)*rb);
            }
            dot_q4_0_4row_q8(bq+(size_t)i*nb,bq+(size_t)(i+1)*nb,bq+(size_t)(i+2)*nb,bq+(size_t)(i+3)*nb,
                             qx,nb,qkvb+i,qkvb+i+1,qkvb+i+2,qkvb+i+3);
          } else {
            for(int j=i;j<Mq;j++) qkvb[j]=dot_q4_0_q8(bq+(size_t)j*nb,qx,nb);
          }
        }
      } else if(Wq->type==T_Q4_0){
        const block_q4_0 *bq=(const block_q4_0*)Wq->data;
        size_t rb=row_bytes(T_Q4_0,K); int nb=K/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mq;i+=2){
          if(i+1<Mq){
            if(i+pfd+1<Mq){ cwen_pf_w((const char*)bq+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+1)*rb); }
            dot_q4_0_2row(bq+(size_t)i*nb,bq+(size_t)(i+1)*nb,xb,K,qkvb+i,qkvb+i+1);
          } else qkvb[i]=dot_q4_0(bq+(size_t)i*nb,xb,K);
        }
      } else {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mq;i++){ gemv_pf_row(Wq,i,pfd,Mq); qkvb[i]=gemv_row_q8(Wq,xb,qx,i); }
      }
      if(Wz->type==T_Q4_0R4){
        const block_q4_0r4 *bz=(const block_q4_0r4*)Wz->data;
        int Kz=Wz->ne0, nb=(int)q4r_nb(Kz), ng=Mz/4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int g=0;g<ng;g++){
          int i=g*4;
          if(qx) dot_q4_0r4_4row_q8(bz+(size_t)g*nb,qx,nb,zb+i,zb+i+1,zb+i+2,zb+i+3);
          else   dot_q4_0r4_4row(bz+(size_t)g*nb,xb,Kz,zb+i,zb+i+1,zb+i+2,zb+i+3);
        }
      } else if(Wz->type==T_Q4_KR2){
        const block_q4_kr2 *bz=(const block_q4_kr2*)Wz->data;
        int Kz=Wz->ne0, nbk=Kz/QK_K, ng=Mz/2;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int g=0;g<ng;g++){
          int i=g*2;
          if(qxk) dot_q4_kr2_2row_q8k(bz+(size_t)g*nbk,qxk,Kz,zb+i,zb+i+1);
          else if(lin_use_sy && Kz==K) dot_q4_kr2_2row_sy(bz+(size_t)g*nbk,xb,sy_lin,Kz,zb+i,zb+i+1);
          else { zb[i]=dot_q4_kr2_row(bz+(size_t)g*nbk,0,xb,Kz); zb[i+1]=dot_q4_kr2_row(bz+(size_t)g*nbk,1,xb,Kz); }
        }
      } else if(qx && Wz->type==T_Q4_0){
        const block_q4_0 *bz=(const block_q4_0*)Wz->data;
        int Kz=Wz->ne0; size_t rb=row_bytes(T_Q4_0,Kz); int nb=Kz/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mz;i+=4){
          if(i+3<Mz){
            if(i+pfd+3<Mz){
              cwen_pf_w((const char*)bz+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bz+(size_t)(i+pfd+1)*rb);
              cwen_pf_w((const char*)bz+(size_t)(i+pfd+2)*rb); cwen_pf_w((const char*)bz+(size_t)(i+pfd+3)*rb);
            }
            dot_q4_0_4row_q8(bz+(size_t)i*nb,bz+(size_t)(i+1)*nb,bz+(size_t)(i+2)*nb,bz+(size_t)(i+3)*nb,
                             qx,nb,zb+i,zb+i+1,zb+i+2,zb+i+3);
          } else {
            for(int j=i;j<Mz;j++) zb[j]=dot_q4_0_q8(bz+(size_t)j*nb,qx,nb);
          }
        }
      } else if(Wz->type==T_Q4_0){
        const block_q4_0 *bz=(const block_q4_0*)Wz->data;
        int Kz=Wz->ne0; size_t rb=row_bytes(T_Q4_0,Kz); int nb=Kz/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mz;i+=2){
          if(i+1<Mz){
            if(i+pfd+1<Mz){ cwen_pf_w((const char*)bz+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bz+(size_t)(i+pfd+1)*rb); }
            dot_q4_0_2row(bz+(size_t)i*nb,bz+(size_t)(i+1)*nb,xb,Kz,zb+i,zb+i+1);
          } else zb[i]=dot_q4_0(bz+(size_t)i*nb,xb,Kz);
        }
      } else {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mz;i++){ gemv_pf_row(Wz,i,pfd,Mz); zb[i]=gemv_row_q8(Wz,xb,qx,i); }
      }
    }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
    for(int i=0;i<LVH;i++){
      ab[i]=A[i]*softplus(gemv_row_q8(Wa,xb,qx,i)+dt[i]);
      bb[i]=sigmoid(gemv_row_q8(Wb,xb,qx,i));
    }
  }
  if(g_streaming){
    stream_evict(&W[layer].qkv); stream_evict(&W[layer].gate_z);
    stream_evict(&W[layer].ssm_alpha); stream_evict(&W[layer].ssm_beta);
    stream_evict(&W[layer].attn_norm);
    stream_prefetch(&W[layer].ssm_out);
  }
  conv1d_update(layer, qkvb);
  gdn_step(layer, qkvb, zb, ab, bb, hb);
  gemv_add(&W[layer].ssm_out, hb, x);
  if(g_streaming){
    stream_evict(&W[layer].ssm_out); stream_evict(&W[layer].ssm_a);
    stream_evict(&W[layer].ssm_dt); stream_evict(&W[layer].ssm_conv);
    stream_evict(&W[layer].ssm_norm);
  }
  rmsnorm(xb, x, (const float*)W[layer].post_norm.data, H);
  stream_evict(&W[layer].post_norm);
  mlp(layer);
}

static inline int kv_uses_sink(void) {
  return g_kv_mode==KV_Q8 || g_kv_mode==KV_PQ4;
}
static inline int kv_pq4_is_boundary(int fi) {
  return fi<2 || fi>=L_FULL-2;
}
static inline int kv_k_mode(void) {
  return (g_kv_mode==KV_PQ4)?KV_Q8:g_kv_mode;
}
static inline int kv_v_mode(int fi) {
  if(g_kv_mode!=KV_PQ4) return g_kv_mode;
  return kv_pq4_is_boundary(fi)?KV_F16:KV_PQ4;
}
static inline size_t kv_k_slot_bytes(void) {
  int km=kv_k_mode();
  return (km==KV_F32)?(size_t)NKV*HD*sizeof(float)
        :(km==KV_Q8) ?(size_t)NKV*(HD/QK4)*sizeof(block_q8_0)
                     :(size_t)NKV*HD*sizeof(uint16_t);
}
static inline size_t kv_v_slot_bytes(int fi) {
  int vm=kv_v_mode(fi);
  return (vm==KV_F32)?(size_t)NKV*HD*sizeof(float)
        :(vm==KV_Q8) ?(size_t)NKV*(HD/QK4)*sizeof(block_q8_0)
        :(vm==KV_PQ4)?(size_t)NKV*(HD/QK4)*sizeof(block_pq4)
                     :(size_t)NKV*HD*sizeof(uint16_t);
}
static inline size_t kv_sink_bytes(void) {
  return (size_t)L_FULL * KV_SINK_TOKS * NKV * HD * sizeof(uint16_t);
}
static inline void thp_hint(void *p, size_t len) {
#ifdef MADV_HUGEPAGE
  if(p && len) madvise(p, len, MADV_HUGEPAGE);
#else
  (void)p; (void)len;
#endif
}
static void kv_ensure_chunk_arr(void *Kc[L_FULL][KV_MAX_CHUNKS],
                                void *Vc[L_FULL][KV_MAX_CHUNKS], int fi, int ci) {
  if(Kc[fi][ci]) return;
  int ntok=g_ctx-ci*KV_CHUNK;
  if(ntok>KV_CHUNK) ntok=KV_CHUNK;
  size_t kbytes=((size_t)ntok*kv_k_slot_bytes()+63u)&~(size_t)63u;
  size_t vbytes=((size_t)ntok*kv_v_slot_bytes(fi)+63u)&~(size_t)63u;
  Kc[fi][ci]=aligned_alloc(64,kbytes);
  Vc[fi][ci]=aligned_alloc(64,vbytes);
  if(!Kc[fi][ci]||!Vc[fi][ci]){fprintf(stderr,"oom (kv chunk)\n");exit(1);}
  if(g_residency || kbytes>=(2u<<20)) thp_hint(Kc[fi][ci],kbytes);
  if(g_residency || vbytes>=(2u<<20)) thp_hint(Vc[fi][ci],vbytes);
}
static inline void kv_store_slot_arr(void *Kc[L_FULL][KV_MAX_CHUNKS],
                                     void *Vc[L_FULL][KV_MAX_CHUNKS],
                                     uint16_t *ksink, uint16_t *vsink,
                                     int layer, int pos, const float *k, const float *v) {
  int fi=full_idx(layer);
  if(kv_uses_sink() && ksink && vsink && pos<KV_SINK_TOKS){
    size_t el=((size_t)fi*KV_SINK_TOKS+(size_t)pos)*NKV*HD;
    f32_to_f16_vec(ksink+el, k, NKV*HD);
    f32_to_f16_vec(vsink+el, v, NKV*HD);
    return;
  }
  int ci=pos/KV_CHUNK, off=pos-ci*KV_CHUNK;
  kv_ensure_chunk_arr(Kc,Vc,fi,ci);
  int km=kv_k_mode(), vm=kv_v_mode(fi);
  if(km==KV_F32){
    memcpy((float*)Kc[fi][ci]+(size_t)off*NKV*HD, k, NKV*HD*sizeof(float));
  } else if(km==KV_Q8){
    f32_to_q8_vec((block_q8_0*)Kc[fi][ci]+(size_t)off*NKV*(HD/QK4), k, NKV*HD);
  } else {
    f32_to_f16_vec((uint16_t*)Kc[fi][ci]+(size_t)off*NKV*HD, k, NKV*HD);
  }
  if(vm==KV_F32){
    memcpy((float*)Vc[fi][ci]+(size_t)off*NKV*HD, v, NKV*HD*sizeof(float));
  } else if(vm==KV_Q8){
    f32_to_q8_vec((block_q8_0*)Vc[fi][ci]+(size_t)off*NKV*(HD/QK4), v, NKV*HD);
  } else if(vm==KV_PQ4){
    f32_to_pq4_vec((block_pq4*)Vc[fi][ci]+(size_t)off*NKV*(HD/QK4), v, NKV*HD);
  } else {
    f32_to_f16_vec((uint16_t*)Vc[fi][ci]+(size_t)off*NKV*HD, v, NKV*HD);
  }
}
static inline void kv_store_slot(int layer, int pos, const float *k, const float *v) {
  kv_store_slot_arr(Kchunk, Vchunk, Ksink, Vsink, layer, pos, k, v);
}
/* Copy one raw KV slot (src -> dst, both >= KV_SINK_TOKS) across all full-attn layers. */
static inline void kv_copy_slot(int fi, int dst, int src, size_t kb, size_t vb) {
  if(dst==src) return;
  int cd=dst/KV_CHUNK, od=dst-cd*KV_CHUNK;
  int cs=src/KV_CHUNK, os=src-cs*KV_CHUNK;
  memcpy((char*)Kchunk[fi][cd]+(size_t)od*kb, (const char*)Kchunk[fi][cs]+(size_t)os*kb, kb);
  memcpy((char*)Vchunk[fi][cd]+(size_t)od*vb, (const char*)Vchunk[fi][cs]+(size_t)os*vb, vb);
}
/* DeltaS (Kwon et al. 2026): evict lowest GDN-state-drift middle KV slots while
   protecting KV_SINK_TOKS=4 attention sinks and a recent sliding window, using
   4 temporal buckets so long-range facts are retained across the entire history. */
static void kv_evict_deltas(void) {
  if(kv_n < g_kv_budget) return;
  int n_sink = KV_SINK_TOKS;
  int evict_cnt = g_kv_budget / 8;
  if(evict_cnt < 1) evict_cnt = 1;
  int keep_total = g_kv_budget - evict_cnt;
  int n_recent = (keep_total - n_sink) / 2;
  if(n_recent > 128) n_recent = 128;
  if(n_recent < 4) n_recent = 4;
  if(n_sink + n_recent >= keep_total) n_recent = keep_total - n_sink;
  int mid_lo = n_sink;
  int mid_hi = kv_n - n_recent;
  int mid_n = mid_hi - mid_lo;
  int mid_keep = keep_total - n_sink - n_recent;
  if(mid_n <= 0 || mid_keep < 0) return;

  uint8_t *keep = calloc((size_t)kv_n, 1);
  if(!keep){ fprintf(stderr,"oom (deltas keep)\n"); exit(1); }
  for(int i=0;i<n_sink;i++) keep[i]=1;
  for(int i=mid_hi;i<kv_n;i++) keep[i]=1;

  /* Partition [mid_lo, mid_hi) into 4 temporal buckets and keep top-drift slots per bucket. */
  const int NB = 4;
  int kept_mid = 0;
  for(int b=0;b<NB;b++){
    int blo = mid_lo + (b * mid_n) / NB;
    int bhi = mid_lo + ((b + 1) * mid_n) / NB;
    int bn = bhi - blo;
    if(bn <= 0) continue;
    int bkeep = (b + 1 < NB) ? ((mid_keep * bn) / mid_n) : (mid_keep - kept_mid);
    if(bkeep > bn) bkeep = bn;
    for(int k=0;k<bkeep;k++){
      int best = -1; float best_s = -1.f;
      for(int i=blo;i<bhi;i++){
        if(keep[i]) continue;
        if(DeltaS_score[i] > best_s){ best_s = DeltaS_score[i]; best = i; }
      }
      if(best >= 0){ keep[best] = 1; kept_mid++; }
    }
  }

  /* Compact surviving slots in chronological order across all L_FULL=16 layers. */
  size_t kb = kv_k_slot_bytes();
  int dst = n_sink;
  for(int src=n_sink; src<kv_n; src++){
    if(!keep[src]) continue;
    if(dst != src){
      for(int fi=0;fi<L_FULL;fi++) kv_copy_slot(fi, dst, src, kb, kv_v_slot_bytes(fi));
      DeltaS_score[dst] = DeltaS_score[src];
    }
    dst++;
  }
  g_deltas_evictions++;
  g_deltas_evicted_toks += (long long)(kv_n - dst);
  kv_n = dst;
  free(keep);
}
static inline void fmadd_vec_f32(float *restrict o, const float *restrict v, float a, int n) {
  int i=0;
#if defined(CWEN_AVX512)
  __m512 va=_mm512_set1_ps(a);
  for(;i+16<=n;i+=16)
    _mm512_storeu_ps(o+i,_mm512_fmadd_ps(va,_mm512_loadu_ps(v+i),_mm512_loadu_ps(o+i)));
#elif defined(__AVX2__)
  __m256 va=_mm256_set1_ps(a);
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(o+i,_mm256_fmadd_ps(va,_mm256_loadu_ps(v+i),_mm256_loadu_ps(o+i)));
#endif
  for(;i<n;i++) o[i]+=a*v[i];
}
static inline void scale_vec_f32(float *restrict o, float a, int n) {
  int i=0;
#if defined(CWEN_AVX512)
  __m512 va=_mm512_set1_ps(a);
  for(;i+16<=n;i+=16)
    _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_loadu_ps(o+i),va));
#elif defined(__AVX2__)
  __m256 va=_mm256_set1_ps(a);
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(o+i,_mm256_mul_ps(_mm256_loadu_ps(o+i),va));
#endif
  for(;i<n;i++) o[i]*=a;
}
static inline const float *kv_load_slot(const void *chunk, int mode,
                                        int off, int hkv, float *buf) {
  size_t idx=(size_t)off*NKV+(size_t)hkv;
  if(mode==KV_F16){
    f16_to_f32_vec(buf,(const uint16_t*)chunk+idx*HD,HD);
    return buf;
  }
  if(mode==KV_Q8){
    q8_to_f32_vec(buf,(const block_q8_0*)chunk+idx*(HD/QK4),HD);
    return buf;
  }
  if(mode==KV_PQ4){
    pq4_to_f32_vec(buf,(const block_pq4*)chunk+idx*(HD/QK4),HD);
    return buf;
  }
  return (const float*)chunk+idx*HD;
}

static inline void kv_prefetch_slot_t0(const void *chunk, int mode, int off, int hkv) {
  size_t idx=(size_t)off*NKV+(size_t)hkv;
  const char *p;
  if(mode==KV_F16)      p=(const char*)((const uint16_t*)chunk+idx*HD);
  else if(mode==KV_Q8)  p=(const char*)((const block_q8_0*)chunk+idx*(HD/QK4));
  else if(mode==KV_PQ4) p=(const char*)((const block_pq4*)chunk+idx*(HD/QK4));
  else                  p=(const char*)((const float*)chunk+idx*HD);
  __builtin_prefetch(p,0,3);
  __builtin_prefetch(p+64,0,3);
  __builtin_prefetch(p+128,0,3);
  if(mode!=KV_PQ4) __builtin_prefetch(p+192,0,3);
}

/* Online tiled FlashAttention inner range [r0..r1] for one KV group hkv:
   outputs unnormalized og[KV_MUL][HD], max m_run[KV_MUL], and double l_run[KV_MUL]. */
static inline void
attention_kv_range(void *const *Kc,void *const *Vc,int chunk_len,int k_mode,int v_mode,
                   const uint16_t *ksink,const uint16_t *vsink,
                   int hkv,int r0,int r1,const float *qin,float scale,
                   float *og,float *m_run,double *l_run) {
  enum { KV_MUL = NH / NKV, ATTN_BC = 64 };
  float tile_s[KV_MUL][ATTN_BC] __attribute__((aligned(64)));
  float kvbuf[HD] __attribute__((aligned(64)));
  memset(og,0,(size_t)KV_MUL*HD*sizeof(float));
  for(int m=0;m<KV_MUL;m++){ m_run[m]=0.f; l_run[m]=0.0; }

  for(int b=r0;b<=r1;) {
    int ci=chunk_len?(b/chunk_len):0;
    int off0=chunk_len?(b-ci*chunk_len):b;
    int tend=b+ATTN_BC-1;
    if(chunk_len){
      int cend=(ci+1)*chunk_len-1;
      if(tend>cend) tend=cend;
    }
    if(tend>r1) tend=r1;
    int tlen=tend-b+1;

    /* 1. Stream K tile once per KV group and score all KV_MUL heads */
    for(int j=0;j<tlen;j++){
      if(j+1<tlen && !(ksink && b+j+1<KV_SINK_TOKS))
        kv_prefetch_slot_t0(Kc[ci],k_mode,off0+j+1,hkv);
      const float *k;
      if(ksink && b+j<KV_SINK_TOKS){
        f16_to_f32_vec(kvbuf, ksink+((size_t)(b+j)*NKV+(size_t)hkv)*HD, HD);
        k=kvbuf;
      } else {
        k=kv_load_slot(Kc[ci],k_mode,off0+j,hkv,kvbuf);
      }
      for(int m=0;m<KV_MUL;m++)
        tile_s[m][j]=dot_f32(qin+(size_t)(hkv*KV_MUL+m)*HD,k,HD)*scale;
    }

    /* 2. Online softmax update per head with double-precision l_sum */
    for(int m=0;m<KV_MUL;m++){
      float *at=tile_s[m];
      float tmax=at[0];
      for(int j=1;j<tlen;j++) if(at[j]>tmax) tmax=at[j];
      float m_new;
      if(b==r0){
        m_new=tmax;
        m_run[m]=m_new;
      } else if(tmax>m_run[m]){
        float alpha=expf(m_run[m]-tmax);
        l_run[m]*=(double)alpha;
        scale_vec_f32(og+(size_t)m*HD,alpha,HD);
        m_new=tmax;
        m_run[m]=m_new;
      } else {
        m_new=m_run[m];
      }
      double ltile=0.0;
      int j=0;
#if defined(CWEN_AVX512)
      __m512 vmx=_mm512_set1_ps(m_new);
      __m512d vs0=_mm512_setzero_pd(), vs1=_mm512_setzero_pd();
      for(;j+16<=tlen;j+=16){
        __m512 ev=exp512(_mm512_sub_ps(_mm512_loadu_ps(at+j),vmx));
        _mm512_storeu_ps(at+j,ev);
        vs0=_mm512_add_pd(vs0,_mm512_cvtps_pd(_mm512_castps512_ps256(ev)));
        vs1=_mm512_add_pd(vs1,_mm512_cvtps_pd(_mm512_extractf32x8_ps(ev,1)));
      }
      ltile=_mm512_reduce_add_pd(_mm512_add_pd(vs0,vs1));
#elif defined(__AVX2__)
      __m256 vmx=_mm256_set1_ps(m_new);
      __m256d vs0=_mm256_setzero_pd(), vs1=_mm256_setzero_pd();
      for(;j+8<=tlen;j+=8){
        __m256 ev=exp256(_mm256_sub_ps(_mm256_loadu_ps(at+j),vmx));
        _mm256_storeu_ps(at+j,ev);
        vs0=_mm256_add_pd(vs0,_mm256_cvtps_pd(_mm256_castps256_ps128(ev)));
        vs1=_mm256_add_pd(vs1,_mm256_cvtps_pd(_mm256_extractf128_ps(ev,1)));
      }
      ltile=hsum256d(_mm256_add_pd(vs0,vs1));
#endif
      for(;j<tlen;j++){ float ev=expf(at[j]-m_new); at[j]=ev; ltile+=(double)ev; }
      l_run[m]+=ltile;
    }

    /* 3. Stream V tile once per KV group (j outer, m inner) with Sparse-V skip */
    float v_thresh[KV_MUL];
    for(int m=0;m<KV_MUL;m++) v_thresh[m]=1e-6f*(float)l_run[m];
    for(int j=0;j<tlen;j++){
      unsigned active=0;
      for(int m=0;m<KV_MUL;m++)
        if(tile_s[m][j]>=v_thresh[m]) active|=(1u<<m);
      if(!active) continue;
      if(j+1<tlen && !(vsink && b+j+1<KV_SINK_TOKS)){
        int next_active=0;
        for(int m=0;m<KV_MUL;m++)
          if(tile_s[m][j+1]>=v_thresh[m]){ next_active=1; break; }
        if(next_active) kv_prefetch_slot_t0(Vc[ci],v_mode,off0+j+1,hkv);
      }
      const float *vv;
      if(vsink && b+j<KV_SINK_TOKS){
        f16_to_f32_vec(kvbuf, vsink+((size_t)(b+j)*NKV+(size_t)hkv)*HD, HD);
        vv=kvbuf;
      } else {
        vv=kv_load_slot(Vc[ci],v_mode,off0+j,hkv,kvbuf);
      }
      for(int m=0;m<KV_MUL;m++)
        if(active&(1u<<m))
          fmadd_vec_f32(og+(size_t)m*HD,vv,tile_s[m][j],HD);
    }

    b=tend+1;
  }
}

static inline void attention_apply_gate(float *restrict o, const float *restrict g, float inv) {
#if defined(CWEN_AVX512)
  __m512 vinv=_mm512_set1_ps(inv);
  for(int i=0;i<HD;i+=16)
    _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(o+i),vinv),
                                       sigmoid512(_mm512_loadu_ps(g+i))));
#elif defined(__AVX2__)
  __m256 vinv=_mm256_set1_ps(inv);
  for(int i=0;i<HD;i+=8)
    _mm256_storeu_ps(o+i,_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o+i),vinv),
                                       sigmoid256(_mm256_loadu_ps(g+i))));
#else
  for(int i=0;i<HD;i++) o[i]=(o[i]*inv)*sigmoid(g[i]);
#endif
}

/* causal GQA heads at sequence position pos: online tiled FlashAttention-style
   softmax over KV[t0..pos], sigmoid-gated, output NH*HD into yout. Shared by
   serial, block, batched, and MTP. Tiles of Bc=64 stay in L1d with zero heap
   score scratch; every K and V slot streams and dequants once per KV group.
   When ntok >= 1024 and omp_get_max_threads() > NKV, uses FlashDecoding Split-K
   (up to 8 splits per KV group) with exact double log-sum-exp merge.
   When ksink/vsink are non-NULL (KV_Q8 / KV_PQ4), positions < KV_SINK_TOKS
   are read from the FP16 attention-sink buffer so sink outliers never quantize. */
static void CWEN_HOT
attention_heads_kv(void *const *Kc,void *const *Vc,int chunk_len,int k_mode,int v_mode,
                   const uint16_t *ksink,const uint16_t *vsink,
                   int t0,int pos,
                   const float *qin,const float *gatein,float *yout) {
  enum { KV_MUL = NH / NKV, ATTN_BC = 64, FD_MAX_SPLITS = 8 };
  const float scale=1.f/sqrtf((float)HD);
  const int ntok=pos-t0+1;
  assert(t0>=0&&t0<=pos); /* an empty window would softmax uninitialized scores */

#ifdef _OPENMP
  int max_th=omp_get_max_threads();
  if(ntok>=1024 && max_th>NKV){
    int nsplits=(max_th+NKV-1)/NKV;
    if(nsplits>FD_MAX_SPLITS) nsplits=FD_MAX_SPLITS;
    if(nsplits>ntok/ATTN_BC)  nsplits=ntok/ATTN_BC;
    if(nsplits>=2){
      size_t o_bytes=((size_t)NKV*(size_t)nsplits*KV_MUL*HD*sizeof(float)+63u)&~(size_t)63u;
      float *part_o=(float*)aligned_alloc(64,o_bytes);
      if(part_o){
        float part_m[NKV*FD_MAX_SPLITS*KV_MUL];
        double part_l[NKV*FD_MAX_SPLITS*KV_MUL];
        int ntasks=NKV*nsplits;
#pragma omp parallel for schedule(static)
        for(int task=0;task<ntasks;task++){
          int hkv=task/nsplits;
          int s=task%nsplits;
          int r0=t0+(int)((int64_t)ntok*s/nsplits);
          int r1=t0+(int)((int64_t)ntok*(s+1)/nsplits)-1;
          attention_kv_range(Kc,Vc,chunk_len,k_mode,v_mode,ksink,vsink,
                             hkv,r0,r1,qin,scale,
                             part_o+(size_t)task*KV_MUL*HD,
                             part_m+(size_t)task*KV_MUL,
                             part_l+(size_t)task*KV_MUL);
        }
#pragma omp parallel for schedule(static)
        for(int hkv=0;hkv<NKV;hkv++){
          float *og=yout+(size_t)hkv*KV_MUL*HD;
          for(int m=0;m<KV_MUL;m++){
            int base=hkv*nsplits;
            float m_all=part_m[(size_t)base*KV_MUL+m];
            for(int s=1;s<nsplits;s++){
              float ms=part_m[(size_t)(base+s)*KV_MUL+m];
              if(ms>m_all) m_all=ms;
            }
            double l_all=0.0;
            float w_s[FD_MAX_SPLITS];
            for(int s=0;s<nsplits;s++){
              double sc=exp((double)part_m[(size_t)(base+s)*KV_MUL+m]-(double)m_all);
              l_all+=part_l[(size_t)(base+s)*KV_MUL+m]*sc;
              w_s[s]=(float)sc;
            }
            float *o=og+(size_t)m*HD;
            memset(o,0,HD*sizeof(float));
            for(int s=0;s<nsplits;s++){
              if(w_s[s]>0.0f)
                fmadd_vec_f32(o,part_o+((size_t)(base+s)*KV_MUL+(size_t)m)*HD,w_s[s],HD);
            }
            int h=hkv*KV_MUL+m;
            attention_apply_gate(o,gatein+(size_t)h*HD,(float)(1.0/l_all));
          }
        }
        free(part_o);
        return;
      }
    }
  }
#pragma omp parallel for schedule(static) if(ntok>=64)
#endif
  for(int hkv=0;hkv<NKV;hkv++) {
    float *og = yout+(size_t)hkv*KV_MUL*HD;
    float m_run[KV_MUL];
    double l_run[KV_MUL];
    attention_kv_range(Kc,Vc,chunk_len,k_mode,v_mode,ksink,vsink,
                       hkv,t0,pos,qin,scale,og,m_run,l_run);
    for(int m=0;m<KV_MUL;m++) {
      int h=hkv*KV_MUL+m;
      attention_apply_gate(og+(size_t)m*HD,gatein+(size_t)h*HD,(float)(1.0/l_run[m]));
    }
  }
}

static void attention_heads(int layer,int pos,const float *qin,const float *gatein,float *yout) {
  int fi=full_idx(layer);
  const uint16_t *ks=Ksink?(Ksink+(size_t)fi*KV_SINK_TOKS*NKV*HD):NULL;
  const uint16_t *vs=Vsink?(Vsink+(size_t)fi*KV_SINK_TOKS*NKV*HD):NULL;
  attention_heads_kv(Kchunk[fi],Vchunk[fi],KV_CHUNK,kv_k_mode(),kv_v_mode(fi),
                     ks,vs,0,pos,qin,gatein,yout);
}

static void layer_full(int layer) {
  rmsnorm(xb, x, (const float*)W[layer].attn_norm.data, H);
  /* Fused shared-xb region: wq + wk + wv in one OMP team (single barrier). */
  const Tensor *Wq=&W[layer].wq, *Wk=&W[layer].wk, *Wv=&W[layer].wv;
  int Mq=Wq->ne1, Mk=Wk->ne1, K=Wq->ne0;
  int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
  int use_omp=gemv_use_omp(Mq,K)||gemv_use_omp(Mk,Wk->ne0);
  const block_q8_act *qx=NULL;
  if(g_fast_int8 && (K/QK4)<=MAX_Q8_ACT_BLK){ quant_x_q8_0(xb,Q8act,K); qx=Q8act; }
  const block_q8_K *qxk=NULL;
  float sy_full[1024]; int full_use_sy=0;
  if(Wq->type==T_Q4_KR2 || Wk->type==T_Q4_KR2 || Wv->type==T_Q4_KR2){
    if(g_fast_int8 && (K%QK_K)==0 && (K/QK_K)<=MAX_Q8_K_ACT_BLK){
      quant_x_q8_K(xb,Q8k_act,K); qxk=Q8k_act;
    } else if((K/QK4)<=1024){
      compute_sy_buf(xb,sy_full,K/QK4); full_use_sy=1;
    }
  }
#ifdef _OPENMP
#pragma omp parallel if(use_omp)
#endif
  {
    if(Wq->type==T_Q4_0RS){
      int nb=(int)q4r_nb(K); size_t rqs=(size_t)nb*16, rsc=(size_t)nb;
      const uint8_t *qq=(const uint8_t*)Wq->data;
      const uint16_t *sq=(const uint16_t*)Wq->scales;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mq;i+=2){
        if(i+1<Mq){
          if(i+pfd+1<Mq){ cwen_pf_w(qq+(size_t)(i+pfd)*rqs); cwen_pf_w(qq+(size_t)(i+pfd+1)*rqs); }
          if(qx) dot_q4_0rs_2row_q8(qq+(size_t)i*rqs,sq+(size_t)i*rsc,
                                    qq+(size_t)(i+1)*rqs,sq+(size_t)(i+1)*rsc,qx,nb,qfull_g+i,qfull_g+i+1);
          else   dot_q4_0rs_2row(qq+(size_t)i*rqs,sq+(size_t)i*rsc,
                                 qq+(size_t)(i+1)*rqs,sq+(size_t)(i+1)*rsc,xb,K,qfull_g+i,qfull_g+i+1);
        } else {
          qfull_g[i]=qx?dot_q4_0rs_q8(qq+(size_t)i*rqs,sq+(size_t)i*rsc,qx,nb)
                       :dot_q4_0rs(qq+(size_t)i*rqs,sq+(size_t)i*rsc,xb,K);
        }
      }
    } else if(Wq->type==T_Q4_0R4){
      const block_q4_0r4 *bq=(const block_q4_0r4*)Wq->data;
      int nb=(int)q4r_nb(K), ng=Mq/4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int g=0;g<ng;g++){
        int i=g*4;
        if(qx) dot_q4_0r4_4row_q8(bq+(size_t)g*nb,qx,nb,qfull_g+i,qfull_g+i+1,qfull_g+i+2,qfull_g+i+3);
        else   dot_q4_0r4_4row(bq+(size_t)g*nb,xb,K,qfull_g+i,qfull_g+i+1,qfull_g+i+2,qfull_g+i+3);
      }
    } else if(Wq->type==T_Q4_KR2){
      const block_q4_kr2 *bq=(const block_q4_kr2*)Wq->data;
      int nbk=K/QK_K, ng=Mq/2;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int g=0;g<ng;g++){
        int i=g*2;
        if(qxk) dot_q4_kr2_2row_q8k(bq+(size_t)g*nbk,qxk,K,qfull_g+i,qfull_g+i+1);
        else if(full_use_sy) dot_q4_kr2_2row_sy(bq+(size_t)g*nbk,xb,sy_full,K,qfull_g+i,qfull_g+i+1);
        else { qfull_g[i]=dot_q4_kr2_row(bq+(size_t)g*nbk,0,xb,K); qfull_g[i+1]=dot_q4_kr2_row(bq+(size_t)g*nbk,1,xb,K); }
      }
    } else if(qx && Wq->type==T_Q4_0){
      const block_q4_0 *bq=(const block_q4_0*)Wq->data;
      size_t rb=row_bytes(T_Q4_0,K); int nb=K/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mq;i+=4){
        if(i+3<Mq){
          if(i+pfd+3<Mq){
            cwen_pf_w((const char*)bq+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+1)*rb);
            cwen_pf_w((const char*)bq+(size_t)(i+pfd+2)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+3)*rb);
          }
          dot_q4_0_4row_q8(bq+(size_t)i*nb,bq+(size_t)(i+1)*nb,bq+(size_t)(i+2)*nb,bq+(size_t)(i+3)*nb,
                           qx,nb,qfull_g+i,qfull_g+i+1,qfull_g+i+2,qfull_g+i+3);
        } else {
          for(int j=i;j<Mq;j++) qfull_g[j]=dot_q4_0_q8(bq+(size_t)j*nb,qx,nb);
        }
      }
    } else if(Wq->type==T_Q4_0){
      const block_q4_0 *bq=(const block_q4_0*)Wq->data;
      size_t rb=row_bytes(T_Q4_0,K); int nb=K/QK4;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mq;i+=2){
        if(i+1<Mq){
          if(i+pfd+1<Mq){ cwen_pf_w((const char*)bq+(size_t)(i+pfd)*rb); cwen_pf_w((const char*)bq+(size_t)(i+pfd+1)*rb); }
          dot_q4_0_2row(bq+(size_t)i*nb,bq+(size_t)(i+1)*nb,xb,K,qfull_g+i,qfull_g+i+1);
        } else {
          qfull_g[i]=dot_q4_0(bq+(size_t)i*nb,xb,K);
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mq;i++){ gemv_pf_row(Wq,i,pfd,Mq); qfull_g[i]=gemv_row_q8(Wq,xb,qx,i); }
    }
    if(dual_mat_ok(Wk,Wv)){
      int il=(Wk->type==T_Q4_0RSI);
      int Kk=Wk->ne0; int nb=(int)q4r_nb(Kk);
      size_t rqs=il?q4rsi_row_qs(Kk):((size_t)nb*16);
      size_t rsc=il?((size_t)nb*2):(size_t)nb;
      const uint8_t *qk=(const uint8_t*)Wk->data, *qv=il?NULL:(const uint8_t*)Wv->data;
      const uint16_t *sk=(const uint16_t*)Wk->scales, *sv=il?NULL:(const uint16_t*)Wv->scales;
      if(qx && il){
        int Mk2=Mk&~1;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for(int i=0;i<Mk2;i+=2){
          if(i+pfd+1<Mk){
            cwen_pf_w(qk+(size_t)(i+pfd)*rqs);
            cwen_pf_w(qk+(size_t)(i+pfd+1)*rqs);
          }
          dot_q4_0rsi_2mat_2row_q8(qk+(size_t)i*rqs,sk+(size_t)i*rsc,
                                   qk+(size_t)(i+1)*rqs,sk+(size_t)(i+1)*rsc,
                                   qx,nb,kh+i,vh+i,kh+i+1,vh+i+1);
        }
        if(Mk2<Mk){
#ifdef _OPENMP
#pragma omp single nowait
#endif
          dot_q4_0rsi_2mat_q8(qk+(size_t)Mk2*rqs,sk+(size_t)Mk2*rsc,qx,nb,kh+Mk2,vh+Mk2);
        }
      } else {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mk;i++){
        if(i+pfd<Mk){
          cwen_pf_w(qk+(size_t)(i+pfd)*rqs);
          if(!il) cwen_pf_w(qv+(size_t)(i+pfd)*rqs);
        }
        if(qx){
          dot_q4_0rs_2row_q8(qk+(size_t)i*rqs,sk+(size_t)i*rsc,
                             qv+(size_t)i*rqs,sv+(size_t)i*rsc,qx,nb,kh+i,vh+i);
        } else {
          if(il) dot_q4_0rsi_2mat(qk+(size_t)i*rqs,sk+(size_t)i*rsc,xb,Kk,kh+i,vh+i);
          else   dot_q4_0rs_2mat(qk+(size_t)i*rqs,sk+(size_t)i*rsc,
                                 qv+(size_t)i*rqs,sv+(size_t)i*rsc,xb,Kk,kh+i,vh+i);
        }
      }
      }
    } else if(Wk->type==T_Q4_0R4 && Wv->type==T_Q4_0R4){
      int Kk=Wk->ne0, nb=(int)q4r_nb(Kk), ng=Mk/4;
      const block_q4_0r4 *bk=(const block_q4_0r4*)Wk->data, *bv=(const block_q4_0r4*)Wv->data;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int g=0;g<ng;g++){
        int i=g*4;
        if(qx){
          dot_q4_0r4_4row_q8(bk+(size_t)g*nb,qx,nb,kh+i,kh+i+1,kh+i+2,kh+i+3);
          dot_q4_0r4_4row_q8(bv+(size_t)g*nb,qx,nb,vh+i,vh+i+1,vh+i+2,vh+i+3);
        } else {
          dot_q4_0r4_4row(bk+(size_t)g*nb,xb,Kk,kh+i,kh+i+1,kh+i+2,kh+i+3);
          dot_q4_0r4_4row(bv+(size_t)g*nb,xb,Kk,vh+i,vh+i+1,vh+i+2,vh+i+3);
        }
      }
    } else if(Wk->type==T_Q4_KR2 && Wv->type==T_Q4_KR2){
      int Kk=Wk->ne0, nbk=Kk/QK_K, ng=Mk/2;
      const block_q4_kr2 *bk=(const block_q4_kr2*)Wk->data, *bv=(const block_q4_kr2*)Wv->data;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int g=0;g<ng;g++){
        int i=g*2;
        if(qxk){
          dot_q4_kr2_2row_q8k(bk+(size_t)g*nbk,qxk,Kk,kh+i,kh+i+1);
          dot_q4_kr2_2row_q8k(bv+(size_t)g*nbk,qxk,Kk,vh+i,vh+i+1);
        } else if(full_use_sy && Kk==K){
          dot_q4_kr2_2row_sy(bk+(size_t)g*nbk,xb,sy_full,Kk,kh+i,kh+i+1);
          dot_q4_kr2_2row_sy(bv+(size_t)g*nbk,xb,sy_full,Kk,vh+i,vh+i+1);
        } else {
          kh[i]=dot_q4_kr2_row(bk+(size_t)g*nbk,0,xb,Kk); kh[i+1]=dot_q4_kr2_row(bk+(size_t)g*nbk,1,xb,Kk);
          vh[i]=dot_q4_kr2_row(bv+(size_t)g*nbk,0,xb,Kk); vh[i+1]=dot_q4_kr2_row(bv+(size_t)g*nbk,1,xb,Kk);
        }
      }
    } else if(Wk->type==T_Q4_0 && Wv->type==T_Q4_0){
      int Kk=Wk->ne0; size_t rb=row_bytes(T_Q4_0,Kk); int nb=Kk/QK4;
      const block_q4_0 *bk=(const block_q4_0*)Wk->data, *bv=(const block_q4_0*)Wv->data;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mk;i+=2){
        if(i+1<Mk){
          if(i+pfd+1<Mk){
            cwen_pf_w((const char*)bk+(size_t)(i+pfd)*rb);
            cwen_pf_w((const char*)bv+(size_t)(i+pfd)*rb);
          }
          if(qx){
            dot_q4_0_4row_q8(bk+(size_t)i*nb,bk+(size_t)(i+1)*nb,
                             bv+(size_t)i*nb,bv+(size_t)(i+1)*nb,
                             qx,nb,kh+i,kh+i+1,vh+i,vh+i+1);
          } else {
            dot_q4_0_2row(bk+(size_t)i*nb,bk+(size_t)(i+1)*nb,xb,Kk,kh+i,kh+i+1);
            dot_q4_0_2row(bv+(size_t)i*nb,bv+(size_t)(i+1)*nb,xb,Kk,vh+i,vh+i+1);
          }
        } else {
          kh[i]=qx?dot_q4_0_q8(bk+(size_t)i*nb,qx,nb):dot_q4_0(bk+(size_t)i*nb,xb,Kk);
          vh[i]=qx?dot_q4_0_q8(bv+(size_t)i*nb,qx,nb):dot_q4_0(bv+(size_t)i*nb,xb,Kk);
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
      for(int i=0;i<Mk;i++){
        gemv_pf_row(Wk,i,pfd,Mk); gemv_pf_row(Wv,i,pfd,Mk);
        kh[i]=gemv_row_q8(Wk,xb,qx,i); vh[i]=gemv_row_q8(Wv,xb,qx,i);
      }
    }
  }
  if(g_streaming){
    stream_evict(&W[layer].wq); stream_evict(&W[layer].wk);
    stream_evict(&W[layer].wv); stream_evict(&W[layer].attn_norm);
    stream_prefetch(&W[layer].wo);
  }
  const float *qn=(const float*)W[layer].q_norm.data;
  const float *kn=(const float*)W[layer].k_norm.data;
  for(int h=0;h<NH;h++) {
    rmsnorm(qh+h*HD, qfull_g+h*HD*2, qn, HD);
    memcpy(gateq+h*HD, qfull_g+h*HD*2+HD, HD*sizeof(float));
  }
  for(int h=0;h<NKV;h++) rmsnorm(kh+h*HD, kh+h*HD, kn, HD);
  rope_apply(qh, NH, pos_n);
  rope_apply(kh, NKV, pos_n);
  int kv_slot = g_kv_budget ? kv_n : pos_n;
  kv_store_slot(layer, kv_slot, kh, vh);
  attention_heads(layer, kv_slot, qh, gateq, yatt_g);
  gemv_add(&W[layer].wo, yatt_g, x);
  if(g_streaming){
    stream_evict(&W[layer].wo);
    stream_evict(&W[layer].q_norm); stream_evict(&W[layer].k_norm);
  }
  rmsnorm(xb, x, (const float*)W[layer].post_norm.data, H);
  stream_evict(&W[layer].post_norm);
  mlp(layer);
}

/* dump float vector for e2e goldens (CWEN_DUMP=dir, CWEN_DUMP_LAYERS=n).
   Failures are fatal: these files are the artifacts downstream compares
   judge correctness by, so continuing would either fail far from the cause
   or match a stale dump left by an earlier run. */
static void dump_f32(const char *dir, const char *name, const float *v, int n) {
  if(!dir||!dir[0]) return;
  char path[512]; snprintf(path,sizeof path,"%s/%s",dir,name);
  FILE *f=fopen(path,"wb");
  if(!f){ fprintf(stderr,"cwen: CWEN_DUMP open failed\n"); perror(path); exit(1); }
  size_t wr=fwrite(v,4,(size_t)n,f);
  int bad=wr!=(size_t)n;
  bad|=fclose(f)!=0; /* close even after a short write: never strand the fd */
  if(bad){
    fprintf(stderr,"cwen: CWEN_DUMP: short write %s (%zu/%d floats;"
            " disk full?)\n",path,wr,n);
    exit(1);
  }
}
/* Strict integer env parse: unset or empty -> return 0 and leave *out alone.
   Set but not a whole integer -> named error and exit; silent atoi fallbacks
   here have meant wrong dump limits and 1-thread runs. */
static int env_int(const char *name, int *out) {
  const char *e=getenv(name);
  if(!e||!e[0]) return 0;
  char *end; long v=strtol(e,&end,10);
  if(end==e||*end||v<INT_MIN||v>INT_MAX){
    fprintf(stderr,"cwen: %s=%s is not an integer\n",name,e);
    exit(1);
  }
  *out=(int)v;
  return 1;
}
/* Strict [lo,hi] CLI integer parse; exits 2 naming the argument, like every
   bad CLI argument. Shared by the bench and production mains so bounds and
   wording cannot drift apart. */
static int arg_int_range(const char *arg,long lo,long hi,
                         const char *prefix,const char *name){
  char *end;
  long v=strtol(arg,&end,10);
  if(end==arg||*end||v<lo||v>hi){
    fprintf(stderr,"%s%s must be an integer in [%ld,%ld], got '%s'\n",
            prefix,name,lo,hi,arg);
    exit(2);
  }
  return (int)v;
}
/* Strict boolean env parse: unset or empty -> return 0 and leave *out alone.
   Only "0"/"1" are accepted, matching CWEN_SPEC; presence-style truthiness
   (any value = on) made CWEN_SERVER=0 start the stdin server and
   CWEN_DUMP_LOGITS=0 emit logits dumps. */
static int env_bool(const char *name, int *out) {
  const char *e=getenv(name);
  if(!e||!e[0]) return 0;
  if(strcmp(e,"0")&&strcmp(e,"1")){
    fprintf(stderr,"cwen: %s must be 0 or 1\n",name);
    exit(1);
  }
  *out=(e[0]=='1');
  return 1;
}
/* Env is fixed for the process lifetime; these run once, not per token. */
static const char *dump_dir(void) {
  static const char *d; static int done;
  if(!done){ d=getenv("CWEN_DUMP"); done=1; }
  return d;
}
/* Startup check for CWEN_DUMP, same policy as every other env knob: a bad
   value must fail before the model load. Left to the first dump write it
   would cost a full load + prefill before dying on a typo'd directory. */
static void dump_dir_preflight(void) {
  const char *d=dump_dir();
  if(!d||!d[0]) return;
  struct stat st;
  if(stat(d,&st)||!S_ISDIR(st.st_mode)){
    fprintf(stderr,"cwen: CWEN_DUMP=%s is not a directory\n",d);
    exit(1);
  }
  if(access(d,W_OK|X_OK)){
    fprintf(stderr,"cwen: CWEN_DUMP=%s is not writable\n",d);
    exit(1);
  }
}
static int dump_layers_lim(void) {
  static int lim; static int done;
  if(!done){
    lim=L;
    if(env_int("CWEN_DUMP_LAYERS",&lim)){
      if(lim<0){
        fprintf(stderr,"cwen: CWEN_DUMP_LAYERS must be >=0\n");
        exit(1);
      }
      if(lim==0) lim=L; /* 0 = all layers, same convention as e2e_ref.py --layers */
    }
    done=1;
  }
  return lim;
}
static int dump_logits_flag(void) {
  static int on; static int done;
  if(!done){ env_bool("CWEN_DUMP_LOGITS",&on); done=1; }
  return on;
}

#if CWEN_IDEA_MADVISE
static void madvise_layer_ex(int l, int advice) {
  #define MV(t) madvise_tensor(&W[l].t, advice)
  MV(attn_norm); MV(post_norm);
  MV(ffn_gate); MV(ffn_up); MV(ffn_down);
  if(W[l].is_linear){
    MV(qkv); MV(gate_z); MV(ssm_a); MV(ssm_dt);
    MV(ssm_out); MV(ssm_alpha);
    MV(ssm_beta); MV(ssm_conv); MV(ssm_norm);
  } else {
    MV(wq); MV(wk); MV(wv); MV(wo);
    MV(q_norm); MV(k_norm);
  }
  #undef MV
}
static void madvise_layer(int l) { madvise_layer_ex(l, MADV_WILLNEED); }
#endif

static void gemv_lm_head_n(const float *restrict xv, float *restrict yv, int M_lim) {
  Tensor out_w=output;
  int lim=out_w.ne1;
  if(M_lim>0 && M_lim<lim){ lim=(M_lim & ~3); if(lim<4) lim=4; out_w.ne1=lim; }
  if(!g_streaming){
    gemv(&out_w, xv, yv);
    for(int r=lim;r<V;r++) yv[r]=-INFINITY;
    return;
  }
  const int strip=8192;
  size_t rb=row_bytes(out_w.type, out_w.ne0);
  if(!rb || out_w.type==T_Q4_0RS || out_w.type==T_Q4_0RSI){
    gemv(&out_w, xv, yv);
    for(int r=lim;r<V;r++) yv[r]=-INFINITY;
    madvise_tensor(&out_w, MADV_DONTNEED);
    fadvise_tensor(&out_w, POSIX_FADV_DONTNEED);
    return;
  }
  int q6k_fast=(out_w.type==T_Q6_KRS && out_w.scales && g_fast_int8 && !g_dynamic_int8 &&
                (out_w.ne0%QK_K)==0 && (out_w.ne0/QK_K)<=MAX_Q8_K_ACT_BLK);
  if(q6k_fast) quant_x_q8_K(xv, Q8k_act, out_w.ne0);
  for(int r=0;r<lim;r+=strip){
    int n=lim-r; if(n>strip) n=strip;
    if(r+strip<lim){
      int nn=lim-(r+strip); if(nn>strip) nn=strip;
      Tensor nxt=out_w;
      nxt.data=(const char*)out_w.data+(size_t)(r+strip)*rb;
      if(out_w.type==T_Q6_KRS && out_w.scales)
        nxt.scales=(const block_q6_krs_sc*)out_w.scales+(size_t)(r+strip)*(size_t)(out_w.ne0/QK_K);
      nxt.ne1=nn;
      fadvise_tensor(&nxt, POSIX_FADV_WILLNEED);
    }
    Tensor sub=out_w;
    sub.data=(const char*)out_w.data+(size_t)r*rb;
    if(out_w.type==T_Q6_KRS && out_w.scales)
      sub.scales=(const block_q6_krs_sc*)out_w.scales+(size_t)r*(size_t)(out_w.ne0/QK_K);
    sub.ne1=n;
    if(q6k_fast){
      int K=sub.ne0, nbk=K/QK_K;
      const uint8_t *qw=(const uint8_t*)sub.data;
      const block_q6_krs_sc *sw=(const block_q6_krs_sc*)sub.scales;
      float *yo=yv+r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(int i=0;i<n;i+=2){
        if(i+1<n){
          float r0=0.f, r1=0.f;
          dot_q6_krs_2row_q8k(qw+(size_t)i*(size_t)K, sw+(size_t)i*(size_t)nbk,
                              qw+(size_t)(i+1)*(size_t)K, sw+(size_t)(i+1)*(size_t)nbk,
                              Q8k_act, K, &r0, &r1);
          yo[i]=r0; yo[i+1]=r1;
        } else {
          yo[i]=dot_q6_krs(qw+(size_t)i*(size_t)K, sw+(size_t)i*(size_t)nbk, xv, K);
        }
      }
    } else {
      gemv(&sub, xv, yv+r);
    }
    madvise_tensor(&sub, MADV_DONTNEED);
    fadvise_tensor(&sub, POSIX_FADV_DONTNEED);
  }
  for(int r=lim;r<V;r++) yv[r]=-INFINITY;
}
static void gemv_lm_head(const float *restrict xv, float *restrict yv) {
  gemv_lm_head_n(xv, yv, 0);
}
static void gemvb_lm_head_n(const float *X, float *Y, int B, int M_lim) {
  Tensor out_w=output;
  int lim=out_w.ne1;
  if(M_lim>0 && M_lim<lim){ lim=(M_lim & ~3); if(lim<4) lim=4; out_w.ne1=lim; }
  if(!g_streaming){
    gemvb(&out_w, X, H, Y, V, B);
    for(int b=0;b<B;b++) for(int r=lim;r<V;r++) Y[(size_t)b*V+r]=-INFINITY;
    return;
  }
  const int strip=8192;
  size_t rb=row_bytes(out_w.type, out_w.ne0);
  if(!rb || out_w.type==T_Q4_0RS || out_w.type==T_Q4_0RSI){
    gemvb(&out_w, X, H, Y, V, B);
    for(int b=0;b<B;b++) for(int r=lim;r<V;r++) Y[(size_t)b*V+r]=-INFINITY;
    madvise_tensor(&out_w, MADV_DONTNEED);
    fadvise_tensor(&out_w, POSIX_FADV_DONTNEED);
    return;
  }
  for(int r=0;r<lim;r+=strip){
    int n=lim-r; if(n>strip) n=strip;
    if(r+strip<lim){
      int nn=lim-(r+strip); if(nn>strip) nn=strip;
      Tensor nxt=out_w;
      nxt.data=(const char*)out_w.data+(size_t)(r+strip)*rb;
      if(out_w.type==T_Q6_KRS && out_w.scales)
        nxt.scales=(const block_q6_krs_sc*)out_w.scales+(size_t)(r+strip)*(size_t)(out_w.ne0/QK_K);
      nxt.ne1=nn;
      fadvise_tensor(&nxt, POSIX_FADV_WILLNEED);
    }
    Tensor sub=out_w;
    sub.data=(const char*)out_w.data+(size_t)r*rb;
    if(out_w.type==T_Q6_KRS && out_w.scales)
      sub.scales=(const block_q6_krs_sc*)out_w.scales+(size_t)r*(size_t)(out_w.ne0/QK_K);
    sub.ne1=n;
    gemvb(&sub, X, H, Y+r, V, B);
    madvise_tensor(&sub, MADV_DONTNEED);
    fadvise_tensor(&sub, POSIX_FADV_DONTNEED);
  }
  for(int b=0;b<B;b++) for(int r=lim;r<V;r++) Y[(size_t)b*V+r]=-INFINITY;
}
static void gemvb_lm_head(const float *X, float *Y, int B) {
  gemvb_lm_head_n(X, Y, B, 0);
}

/* Logits dumps for the goldens: positional copy plus the stable name. */
static void dump_logits(const char *ddir) {
  if(!ddir||!ddir[0]) return;
  char nm[64];
  snprintf(nm,sizeof nm,"logits_pos%02d.bin",pos_n);
  dump_f32(ddir,nm,logits,V);
  dump_f32(ddir,"logits.bin",logits,V);
}

/* need_logits=0 skips the final rmsnorm + lm_head sweep (+logits dump): a
   prefill position whose logits nothing consumes would still pay the full
   Q6_K [V,H] gemv (~136 ms measured via bench_q4_gemv output.weight). Only
   the last prefill token's logits feed argmax. Dump mode keeps the head at
   every position so CWEN dumps stay byte-identical. */
static inline void prefetch_next_layer_nta(int next_l) {
  const Tensor *t0=W[next_l].is_linear?&W[next_l].qkv:&W[next_l].wq;
  const Tensor *t1=W[next_l].is_linear?&W[next_l].gate_z:&W[next_l].wk;
  const char *p0=(const char*)t0->data;
  const char *p1=(const char*)t1->data;
  if(p0) for(int c=0;c<4;c++) __builtin_prefetch(p0+(size_t)c*64,0,0);
  if(p1) for(int c=0;c<4;c++) __builtin_prefetch(p1+(size_t)c*64,0,0);
}

static void forward_ex(int token, int need_logits) {
  /* rope tables and KV slots index by pos_n; both decode drivers stop before
     MAX_SEQ, but the bound belongs to this function, not its callers */
  assert(pos_n>=0 && pos_n<g_ctx);
  if(g_kv_budget && DeltaS_score && kv_n<=g_kv_budget) DeltaS_score[kv_n]=0.f;
  const char *ddir=dump_dir();
  int lim=dump_layers_lim();
  embed_token_to(token,x);
  if(ddir){
    char nm[64];
    snprintf(nm,sizeof nm,"embed_pos%02d.bin", pos_n);
    dump_f32(ddir,nm,x,H);
    if(pos_n==0) dump_f32(ddir,"embed.bin",x,H);
  }
  if(g_streaming && Rfd>=0 && LayerR_hi[0]>LayerR_lo[0])
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[0], (off_t)(LayerR_hi[0]-LayerR_lo[0]), POSIX_FADV_WILLNEED);
  for(int l=0;l<L;l++) {
#if CWEN_IDEA_MADVISE
    if(l+1<L) madvise_layer(l+1);
#endif
    stream_layer_begin(l);
    if (W[l].is_linear) layer_linear(l);
    else layer_full(l);
    if(g_pipe_pf && l+1<L) prefetch_next_layer_nta(l+1);
    stream_layer_end(l);
    /* DFlash2 tap capture: residual stream after the tap layers */
    if(dflash_on){
      for(int i=0;i<DL_TAPN;i++)
        if(DL_TAPS[i]==l) memcpy(DTapSer+(size_t)i*H,x,H*sizeof(float));
    }
    if(ddir && l<lim){
      char nm[64];
      snprintf(nm,sizeof nm,"layer%02d_pos%02d.bin", l, pos_n);
      dump_f32(ddir,nm,x,H);
      if(pos_n==0){ snprintf(nm,sizeof nm,"layer%02d.bin", l); dump_f32(ddir,nm,x,H); }
    }
    if(ddir && lim<L && l+1>=lim){
      rmsnorm(xb, x, (const float*)output_norm.data, H);
      /* Head always runs at the boundary: the decode drivers argmax the
         shared logits buffer right after prefill, and skipping the sweep
         here would leave them scoring stale heap bytes as token ids. Only
         the dump is gated by CWEN_DUMP_LOGITS. */
      gemv_lm_head(xb, logits);
      if(dump_logits_flag()) dump_logits(ddir);
      if(g_kv_budget){ kv_n++; if(kv_n>=g_kv_budget) kv_evict_deltas(); }
      return;
    }
  }
  if(g_kv_budget){ kv_n++; if(kv_n>=g_kv_budget) kv_evict_deltas(); }
  if(!need_logits) return;
  rmsnorm(xb, x, (const float*)output_norm.data, H);
  gemv_lm_head(xb, logits);
  dump_logits(ddir);
}

static int argmax_of(const float *lg) {
  /* AVX2 8-wide max scan over V=248320 logits (~1MB) */
  int bi=0; float bv=lg[0];
  int i=0;
#if defined(__AVX2__)
  __m256 vmax=_mm256_set1_ps(bv);
  for(;i+8<=V;i+=8){
    __m256 v=_mm256_loadu_ps(lg+i);
    __m256 cmp=_mm256_cmp_ps(v,vmax,_CMP_GT_OQ);
    if(_mm256_movemask_ps(cmp)){
      float t[8] __attribute__((aligned(32))); _mm256_store_ps(t,v);
      for(int k=0;k<8;k++) if(t[k]>bv){bv=t[k];bi=i+k;}
      vmax=_mm256_set1_ps(bv);
    }
  }
#endif
  /* pointer walk: gcc13+flto misproves the indexed form as OOB once this
     inlines into the speculative driver (heap rows of Blogits) */
  { const float *p=lg+i,*pe=lg+V;
    for(;p<pe;p++,i++){ if(*p>bv){bv=*p;bi=i;} } }
  return bi;
}
static int argmax_logits(void){ return argmax_of(logits); }

/* ---- block speculation: batched verify pass ----
   Same math as calling forward() serially per position (GDN recurrence and
   causal attention run in order), but every weight matrix is streamed once
   for the whole block via gemvb. No CWEN_DUMP support: dumps stay a property
   of the serial path so golden bytes never depend on speculation. */

static void mlp_blk(int layer,int B) {
  const Tensor *Wg=&W[layer].ffn_gate, *Wu=&W[layer].ffn_up, *Wd=&W[layer].ffn_down;
  if(g_streaming && Wg->type!=T_Q4_0RSI){
    gemvb(Wg,Bxbn,H,Bhb,I,B); stream_evict(Wg);
    gemvb(Wu,Bxbn,H,Bhb2,I,B); stream_evict(Wu);
  } else if(dual_mat_ok(Wg,Wu)){
    gemvb_dual_same_shape(Wg,Wu,Bxbn,H,Bhb,I,Bhb2,I,B);
    stream_evict(Wg);
    if(Wg->type!=T_Q4_0RSI) stream_evict(Wu);
  } else {
    gemvb(Wg,Bxbn,H,Bhb,I,B); stream_evict(Wg);
    gemvb(Wu,Bxbn,H,Bhb2,I,B); stream_evict(Wu);
  }
  for(int b=0;b<B;b++) silu_mul(Bhb+(size_t)b*I,Bhb2+(size_t)b*I,I);
  gemvb(Wd,Bhb,I,Bxb2,H,B);
  stream_evict(Wd);
  for(int b=0;b<B;b++) residual_add(BXres+(size_t)b*H,Bxb2+(size_t)b*H,H);
}

static void layer_linear_blk(int layer,int B) {
  size_t Zh=(size_t)LVH*LSD;
  for(int b=0;b<B;b++)
    rmsnorm(Bxbn+(size_t)b*H,BXres+(size_t)b*H,(const float*)W[layer].attn_norm.data,H);
  stream_evict(&W[layer].attn_norm);
  gemvb(&W[layer].qkv,Bxbn,H,Bqkvb,QKV_DIM,B); stream_evict(&W[layer].qkv);
  gemvb(&W[layer].gate_z,Bxbn,H,Bzb,Zh,B); stream_evict(&W[layer].gate_z);
  gemvb(&W[layer].ssm_alpha,Bxbn,H,Sab,LVH,B); stream_evict(&W[layer].ssm_alpha);
  gemvb(&W[layer].ssm_beta,Bxbn,H,Sbb,LVH,B); stream_evict(&W[layer].ssm_beta);
  stream_prefetch(&W[layer].ssm_out);
  const float *dt=(const float*)W[layer].ssm_dt.data;
  const float *A=(const float*)W[layer].ssm_a.data;
  for(int b=0;b<B;b++)
    for(int i=0;i<LVH;i++){
      Sab[(size_t)b*LVH+i]=A[i]*softplus(Sab[(size_t)b*LVH+i]+dt[i]);
      Sbb[(size_t)b*LVH+i]=sigmoid(Sbb[(size_t)b*LVH+i]);
    }
  if(spec_record_gdn && B>1){
    int li=lin_idx(layer);
    int nsave=B-1; if(nsave>Rpl_bmax) nsave=Rpl_bmax;
    memcpy(Rpl_qkv+(size_t)li*Rpl_bmax*QKV_DIM, Bqkvb, (size_t)nsave*QKV_DIM*sizeof(float));
    memcpy(Rpl_ab +(size_t)li*Rpl_bmax*LVH,     Sab,   (size_t)nsave*LVH*sizeof(float));
    memcpy(Rpl_bb +(size_t)li*Rpl_bmax*LVH,     Sbb,   (size_t)nsave*LVH*sizeof(float));
  }
  /* stateful core stays sequential over the block, exactly like serial decode */
  for(int b=0;b<B;b++){
    conv1d_update(layer,Bqkvb+(size_t)b*QKV_DIM);
    gdn_step(layer,Bqkvb+(size_t)b*QKV_DIM,Bzb+(size_t)b*Zh,
             Sab+(size_t)b*LVH,Sbb+(size_t)b*LVH,Bgdno+(size_t)b*Zh);
  }
  gemvb(&W[layer].ssm_out,Bgdno,(int)Zh,Bxb2,H,B);
  if(g_streaming){
    stream_evict(&W[layer].ssm_out); stream_evict(&W[layer].ssm_a);
    stream_evict(&W[layer].ssm_dt); stream_evict(&W[layer].ssm_conv);
    stream_evict(&W[layer].ssm_norm);
  }
  for(int b=0;b<B;b++){
    residual_add(BXres+(size_t)b*H,Bxb2+(size_t)b*H,H);
    rmsnorm(Bxbn+(size_t)b*H,BXres+(size_t)b*H,(const float*)W[layer].post_norm.data,H);
  }
  stream_evict(&W[layer].post_norm);
  mlp_blk(layer,B);
}

static void layer_full_blk(int layer,int B,int pbase) {
  size_t Qo=(size_t)NH*HD, Ko=(size_t)NKV*HD;
  for(int b=0;b<B;b++)
    rmsnorm(Bxbn+(size_t)b*H,BXres+(size_t)b*H,(const float*)W[layer].attn_norm.data,H);
  stream_evict(&W[layer].attn_norm);
  gemvb(&W[layer].wq,Bxbn,H,Bqfull,Qo*2,B); stream_evict(&W[layer].wq);
  const float *qn=(const float*)W[layer].q_norm.data;
  const float *kn=(const float*)W[layer].k_norm.data;
  for(int b=0;b<B;b++)
    for(int h=0;h<NH;h++){
      rmsnorm(Bqh+(size_t)b*Qo+h*HD, Bqfull+(size_t)b*Qo*2+h*HD*2, qn, HD);
      memcpy(Bgateq+(size_t)b*Qo+h*HD, Bqfull+(size_t)b*Qo*2+h*HD*2+HD, HD*sizeof(float));
    }
  if(dual_mat_ok(&W[layer].wk,&W[layer].wv))
    gemvb_dual_same_shape(&W[layer].wk,&W[layer].wv,Bxbn,H,Bkh,Ko,Bvh,Ko,B);
  else {
    gemvb(&W[layer].wk,Bxbn,H,Bkh,Ko,B);
    gemvb(&W[layer].wv,Bxbn,H,Bvh,Ko,B);
  }
  stream_evict(&W[layer].wk); stream_evict(&W[layer].wv);
  stream_prefetch(&W[layer].wo);
  for(int b=0;b<B;b++){
    float *qs=Bqh+(size_t)b*Qo,*ks=Bkh+(size_t)b*Ko;
    int pos=pbase+b;
    for(int h=0;h<NKV;h++) rmsnorm(ks+h*HD,ks+h*HD,kn,HD);
    rope_apply(qs,NH,pos);
    rope_apply(ks,NKV,pos);
    kv_store_slot(layer,pos,ks,Bvh+(size_t)b*Ko);
    attention_heads(layer,pos,qs,Bgateq+(size_t)b*Qo,Byatt+(size_t)b*Qo);
  }
  gemvb(&W[layer].wo,Byatt,Qo,Bxb2,H,B);
  if(g_streaming){
    stream_evict(&W[layer].wo);
    stream_evict(&W[layer].q_norm); stream_evict(&W[layer].k_norm);
  }
  for(int b=0;b<B;b++){
    residual_add(BXres+(size_t)b*H,Bxb2+(size_t)b*H,H);
    rmsnorm(Bxbn+(size_t)b*H,BXres+(size_t)b*H,(const float*)W[layer].post_norm.data,H);
  }
  stream_evict(&W[layer].post_norm);
  mlp_blk(layer,B);
}

/* Score toks[0..B-1] occupying slots pos_n+1..pos_n+B in order; on return
   pos_n has advanced by B and Blogits[b] predicts the token after toks[b]
   for b < nlogits (0 skips the lm_head sweep entirely: prefill chunks pay
   it once, serially, after the last chunk instead of once per chunk).
   Caller guarantees pos_n+B < MAX_SEQ. */
static void forward_block(const int *toks,int B,int nlogits){
  assert(B>=1&&B<=g_blk_bmax);
  assert(nlogits>=0&&nlogits<=B);
  assert(nlogits==0||Blogits!=NULL);
  assert(pos_n>=0&&pos_n+B<g_ctx);
  int pbase=pos_n+1;
  for(int b=0;b<B;b++){
    if(toks[b]<0||toks[b]>=V){ fprintf(stderr,"token id %d out of range [0,%d)\n",toks[b],V); exit(1); }
    embed_token_to(toks[b],BXres+(size_t)b*H);
  }
  if(g_streaming && Rfd>=0 && LayerR_hi[0]>LayerR_lo[0])
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[0], (off_t)(LayerR_hi[0]-LayerR_lo[0]), POSIX_FADV_WILLNEED);
  for(int l=0;l<L;l++){
    stream_layer_begin(l);
    if(W[l].is_linear) layer_linear_blk(l,B);
    else layer_full_blk(l,B,pbase);
    stream_layer_end(l);
    /* DFlash2 tap capture: residual rows after the tap layers */
    if(dflash_on){
      for(int i=0;i<DL_TAPN;i++)
        if(DL_TAPS[i]==l)
          for(int b=0;b<B;b++)
            memcpy(DTapBlk+(size_t)b*DL_TAPN*H+(size_t)i*H,
                   BXres+(size_t)b*H,H*sizeof(float));
    }
  }
  if(nlogits>0){
    for(int b=0;b<nlogits;b++)
      rmsnorm(Bxbn+(size_t)b*H,BXres+(size_t)b*H,(const float*)output_norm.data,H);
    gemvb_lm_head(Bxbn,Blogits,nlogits);
  }
  pos_n=pbase+B-1;
}

/* GDN state is a dense accumulated recurrence: a rejected draft tail would
   poison every later step. Snapshot before a drafted block, restore when the
   walk stops short; full-attn KV needs nothing (slots past the accepted
   prefix are rewritten before any read, same invariant as reset_state).
   Copies are chunk-parallel and compacted to L_LIN=48 linear layers. */
static void snap_copy(void *dst,const void *src,size_t bytes){
  long long nt=1;
#ifdef _OPENMP
  nt=omp_get_max_threads();
#endif
  size_t chunk=(bytes+(size_t)nt-1)/(size_t)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(long long off=0;off<(long long)bytes;off+=(long long)chunk){
    size_t o=(size_t)off;
    size_t n=o+chunk<bytes?chunk:bytes-o;
    memcpy((char*)dst+o,(const char*)src+o,n);
  }
}
static void ensure_spec_snap(void){
  if(SnapS || SnapS16 || SnapSDamp) return;
  size_t sr_nb = srec_bytes();
  if(g_srec_mode==SREC_DAMP)      SnapSDamp=aligned_alloc(64,(sr_nb+63u)&~(size_t)63u);
  else if(g_srec_mode==SREC_F16)  SnapS16  =aligned_alloc(64,(sr_nb+63u)&~(size_t)63u);
  else                            SnapS    =aligned_alloc(64,(sr_nb+63u)&~(size_t)63u);
  SnapC=aligned_alloc(64,(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float));
  Rpl_bmax=Scfg_max_draft;
  Rpl_qkv=aligned_alloc(64,(size_t)L_LIN*(size_t)Rpl_bmax*QKV_DIM*sizeof(float));
  Rpl_ab =aligned_alloc(64,(size_t)L_LIN*(size_t)Rpl_bmax*LVH*sizeof(float));
  Rpl_bb =aligned_alloc(64,(size_t)L_LIN*(size_t)Rpl_bmax*LVH*sizeof(float));
  if(!(SnapS||SnapS16||SnapSDamp)||!SnapC||!Rpl_qkv||!Rpl_ab||!Rpl_bb){
    fprintf(stderr,"oom (spec snap)\n");exit(1);
  }
}
static inline void *snap_srec_ptr(void){
  if(g_srec_mode==SREC_DAMP) return SnapSDamp;
  return (g_srec_mode==SREC_F16) ? (void*)SnapS16 : (void*)SnapS;
}
static void snap_save(void){
  ensure_spec_snap();
  snap_copy(snap_srec_ptr(),srec_active_ptr(),srec_bytes());
  snap_copy(SnapC,Cstate,(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float));
  memcpy(SnapCpos,Cpos,sizeof Cpos);
}
static void snap_load(void){
  snap_copy(srec_active_ptr(),snap_srec_ptr(),srec_bytes());
  snap_copy(Cstate,SnapC,(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float));
  memcpy(Cpos,SnapCpos,sizeof Cpos);
}
/* Replay saved pre-conv1d linear inputs for b=0..nsteps-1 after snap_load()
   to restore Srec/Cstate with zero GEMVs on a short speculative walk. */
static void gdn_replay_prefix(int nsteps){
  for(int l=0;l<L;l++){
    if(!W[l].is_linear) continue;
    int li=lin_idx(l);
    float *qkv_l=Rpl_qkv+(size_t)li*Rpl_bmax*QKV_DIM;
    float *ab_l =Rpl_ab +(size_t)li*Rpl_bmax*LVH;
    float *bb_l =Rpl_bb +(size_t)li*Rpl_bmax*LVH;
    for(int b=0;b<nsteps;b++){
      float *qkv=qkv_l+(size_t)b*QKV_DIM;
      conv1d_update(l,qkv);
      gdn_step(l,qkv,NULL,ab_l+(size_t)b*LVH,bb_l+(size_t)b*LVH,NULL);
    }
  }
}

/* ---- DFlash2 drafter runtime ---- */

/* rotate-half RoPE on one DL_HD head at absolute position pos; the drafter
   uses plain theta=1e7 rope, not the target's interleaved mRoPE */
static void rope_std_apply(float *v,int pos) {
  float *C=DRcos+(size_t)pos*(DL_HD/2), *S=DRsin+(size_t)pos*(DL_HD/2);
  if(!DRdone[pos]){
    for(int i=0;i<DL_HD/2;i++){
      float freq=powf(DL_ROPE_THETA,-(float)(2*i)/(float)DL_HD);
      float ang=(float)pos*freq;
      C[i]=cosf(ang); S[i]=sinf(ang);
    }
    DRdone[pos]=1;
  }
  for(int i=0;i<DL_HD/2;i++){
    int i2=i+DL_HD/2;
    float a=v[i],b=v[i2];
    v[i]=a*C[i]-b*S[i];
    v[i2]=a*S[i]+b*C[i];
  }
}
/* per-head rmsnorm (q_norm/k_norm are [128] weights) */
static inline void df_head_norm(float *x,const float *w,int nh){
  for(int h=0;h<nh;h++)
    rmsnorm(x+(size_t)h*DL_HD,x+(size_t)h*DL_HD,w,DL_HD);
}
/* grouped dynamic depthwise conv, one window row. base = this half's
   [tap][chan] rows; dyn = this row's half slice ([tap][group]). tap1 reads
   the previous row of the same stream; the first row zero-pads, matching
   the reference _grouped_dynamic_convolve. */
static inline void df_conv_row(const float *x,const float *xprev,
                               const float *dyn,const float *base,float *out) {
  for(int c=0;c<H;c++){
    float acc=(base[c]+dyn[c>>4])*x[c];
    if(xprev) acc+=(base[H+c]+dyn[320+(c>>4)])*xprev[c];
    out[c]=acc;
  }
}
static void df_q8_row(const Tensor *t,int row,float *out,int cap) {
  int nb=t->ne0/32;
  if(nb*32>cap){fprintf(stderr,"dfq8 ovf: ne0=%d cap=%d\n",t->ne0,cap);exit(1);}
  const uint8_t *p=(const uint8_t*)t->data+(size_t)row*(size_t)nb*34;
  for(int b=0;b<nb;b++,p+=34){
    float d=f16_to_f32((uint16_t)(p[0]|(p[1]<<8)));
    float *o=out+(size_t)b*32;
    for(int j=0;j<32;j++) o[j]=(float)(int8_t)p[2+j]*d;
  }
}
/* top-DL_TOPK of one logits row into idx[] (unordered set is fine: the walk
   scores every candidate) */
static void df_top16(const float *lg,int *idx) {
  float mn[DL_TOPK];
  for(int k=0;k<DL_TOPK;k++){mn[k]=-INFINITY;idx[k]=0;}
  int mpos=0;
  for(int v=0;v<V;v++){
    float x=lg[v];
    if(x>mn[mpos]){
      mn[mpos]=x; idx[mpos]=v;
      mpos=0;
      for(int k=1;k<DL_TOPK;k++) if(mn[k]<mn[mpos]) mpos=k;
    }
  }
}
/* project committed context position pos through fc + hidden_norm once and
   append its per-layer K/V to the drafter caches (keys post-norm + rope at
   their absolute position; values raw). Called exactly once per token that
   becomes part of the verified context. taps points at [5][H] captured
   target residual states in layer order. */
/* paired split-Q8 dual dot: physical rows [2r]=A, [2r+1]=B share x loads */
static inline void dot_q8si(const Tensor *restrict W, int r,
                            const float *restrict x,
                            float *restrict ya, float *restrict yb) {
  const int K=W->ne0, nb=K/QK4;
  const size_t rb=(size_t)K+(size_t)nb*2;
  const int8_t *qa=(const int8_t*)W->data+(size_t)(2*r)*rb;
  const int8_t *qb=qa+rb;
  const uint16_t *sa=(const uint16_t*)(qa+K);
  const uint16_t *sb=(const uint16_t*)(qb+K);
#if defined(__AVX2__)
  __m256 aa0=_mm256_setzero_ps(), aa1=_mm256_setzero_ps();
  __m256 ab0=_mm256_setzero_ps(), ab1=_mm256_setzero_ps();
  for(int b=0;b<nb;b++){
    const __m256 da=_mm256_set1_ps(f16_fast(sa[b]));
    const __m256 db=_mm256_set1_ps(f16_fast(sb[b]));
    const float *xx=x+b*32;
    const __m256 x0=_mm256_loadu_ps(xx+0), x1=_mm256_loadu_ps(xx+8);
    const __m256 x2=_mm256_loadu_ps(xx+16), x3=_mm256_loadu_ps(xx+24);
    const __m128i al=_mm_loadu_si128((const __m128i*)(qa+b*32));
    const __m128i ah=_mm_loadu_si128((const __m128i*)(qa+b*32+16));
    const __m128i bl=_mm_loadu_si128((const __m128i*)(qb+b*32));
    const __m128i bh=_mm_loadu_si128((const __m128i*)(qb+b*32+16));
    __m256 ta0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ah)),x2,
                               _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(al)),x0));
    __m256 ta1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ah,8))),x3,
                               _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(al,8))),x1));
    __m256 tb0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bh)),x2,
                               _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bl)),x0));
    __m256 tb1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bh,8))),x3,
                               _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bl,8))),x1));
    aa0=_mm256_fmadd_ps(ta0,da,aa0); aa1=_mm256_fmadd_ps(ta1,da,aa1);
    ab0=_mm256_fmadd_ps(tb0,db,ab0); ab1=_mm256_fmadd_ps(tb1,db,ab1);
  }
  *ya=hsum256(_mm256_add_ps(aa0,aa1));
  *yb=hsum256(_mm256_add_ps(ab0,ab1));
#else
  float s0=0, s1=0;
  for(int b=0;b<nb;b++){
    float da=f16_fast(sa[b]), db=f16_fast(sb[b]); const float *xx=x+b*32;
    for(int j=0;j<32;j++){
      s0+=(float)qa[b*32+j]*da*xx[j];
      s1+=(float)qb[b*32+j]*db*xx[j];
    }
  }
  *ya=s0; *yb=s1;
#endif
}
/* batched dual pass over all B window columns for a Q8SI pair tensor */
static void df_dual_gemvb(const Tensor *Wt,const float *X,int xs,
                          float *YA,int yas,float *YB,int ybs,int B){
  const int M=Wt->ne1/2;   /* manifest ne1 counts both matrices' rows */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int r=0;r<M;r++)
    for(int b=0;b<B;b++)
      dot_q8si(Wt,r,X+(size_t)b*xs,YA+(size_t)b*yas+r,YB+(size_t)b*ybs+r);
}
static void dflash_commit(int pos,const float *taps) {
  assert(pos>=0&&pos<g_ctx);
  float *ctxrow=Dctx;
  gemv(&Dw_fc,taps,ctxrow);
  rmsnorm(ctxrow,ctxrow,(const float*)Dw_hnorm.data,H);
  size_t slot=(size_t)(pos&(DL_WIN-1));
  for(int l=0;l<DL_LAYERS;l++){
    DraftW *w=&DW[l];
    float kd[DL_KV] __attribute__((aligned(64)));
    float vd[DL_KV] __attribute__((aligned(64)));
    if(w->kv.data)
      df_dual_gemvb(&w->kv,ctxrow,H,kd,DL_KV,vd,DL_KV,1);
    else{
      gemv(&w->k,ctxrow,kd);
      gemv(&w->v,ctxrow,vd);
    }
    df_head_norm(kd,(const float*)DW[l].kn.data,DL_NKV);
    for(int h=0;h<DL_NKV;h++) rope_std_apply(kd+(size_t)h*DL_HD,pos);
    f32_to_f16_vec(Dkc+((size_t)l*DL_WIN+slot)*DL_KV, kd, DL_KV);
    f32_to_f16_vec(Dvc+((size_t)l*DL_WIN+slot)*DL_KV, vd, DL_KV);
  }
}
/* attention over visible keys for all B window rows of layer l. Visible set
   per query slot p=P+b: cached context keys j in [max(0,p-(WIN-1)), P-1]
   plus every noise-window key P..P+B-1 (bidirectional inside the block;
   the checkpoint's is_causal=false). */
static void df_attn_window(int l,int P,int B) {
  float scale=1.f/sqrtf((float)DL_HD);
  for(int b=0;b<B;b++){
    int qpos=P+b;
    int tstart=qpos-(DL_WIN-1); if(tstart<0)tstart=0;
    for(int h=0;h<DL_NH;h++){
      int hk=h/(DL_NH/DL_NKV);
      const float *qh=Dq_t+(size_t)b*DL_Q+(size_t)h*DL_HD;
      float mx=-INFINITY;
      for(int j=tstart;j<P+B;j++){
        float s;
        if(j<P){
          const uint16_t *kj=Dkc+((size_t)l*DL_WIN+(size_t)(j&(DL_WIN-1)))*DL_KV+(size_t)hk*DL_HD;
          s=dot_f32_f16(qh,kj,DL_HD)*scale;
        } else {
          const float *kj=Dkw_t+(size_t)(j-P)*DL_KV+(size_t)hk*DL_HD;
          s=dot_f32(qh,kj,DL_HD)*scale;
        }
        Datt[j-tstart]=s; if(s>mx)mx=s;
      }
      int nvis=P+B-tstart;
      double dsum=0.0;
      int n=0;
#if defined(CWEN_AVX512)
      __m512 vmx=_mm512_set1_ps(mx);
      __m512d vs0=_mm512_setzero_pd(), vs1=_mm512_setzero_pd();
      for(;n+16<=nvis;n+=16){
        __m512 ev=exp512(_mm512_sub_ps(_mm512_loadu_ps(Datt+n),vmx));
        _mm512_storeu_ps(Datt+n,ev);
        vs0=_mm512_add_pd(vs0,_mm512_cvtps_pd(_mm512_castps512_ps256(ev)));
        vs1=_mm512_add_pd(vs1,_mm512_cvtps_pd(_mm512_extractf32x8_ps(ev,1)));
      }
      dsum=_mm512_reduce_add_pd(_mm512_add_pd(vs0,vs1));
#elif defined(__AVX2__)
      __m256 vmx=_mm256_set1_ps(mx);
      __m256d vs0=_mm256_setzero_pd(), vs1=_mm256_setzero_pd();
      for(;n+8<=nvis;n+=8){
        __m256 ev=exp256(_mm256_sub_ps(_mm256_loadu_ps(Datt+n),vmx));
        _mm256_storeu_ps(Datt+n,ev);
        vs0=_mm256_add_pd(vs0,_mm256_cvtps_pd(_mm256_castps256_ps128(ev)));
        vs1=_mm256_add_pd(vs1,_mm256_cvtps_pd(_mm256_extractf128_ps(ev,1)));
      }
      dsum=hsum256d(_mm256_add_pd(vs0,vs1));
#endif
      for(;n<nvis;n++){ float ev=expf(Datt[n]-mx); Datt[n]=ev; dsum+=(double)ev; }
      float inv=(float)(1.0/dsum);
      float *o=Dao_t+(size_t)b*DL_Q+(size_t)h*DL_HD;
      memset(o,0,DL_HD*sizeof(float));
      for(int j=tstart;j<P+B;j++){
        float a=Datt[j-tstart]*inv;
        if(j<P){
          float vf[DL_HD] __attribute__((aligned(64)));
          const uint16_t *vj=Dvc+((size_t)l*DL_WIN+(size_t)(j&(DL_WIN-1)))*DL_KV+(size_t)hk*DL_HD;
          f16_to_f32_vec(vf,vj,DL_HD);
          fmadd_vec_f32(o,vf,a,DL_HD);
        } else {
          const float *vj=Dvw_t+(size_t)(j-P)*DL_KV+(size_t)hk*DL_HD;
          fmadd_vec_f32(o,vj,a,DL_HD);
        }
      }
    }
  }
}
/* one drafter layer over the B-row window; P = first window slot (absolute) */
static void df_layer(int l,int P,int B) {
  DraftW *w=&DW[l];
  for(int b=0;b<B;b++)
    rmsnorm(Dln_t+(size_t)b*H,Dhw+(size_t)b*H,(const float*)w->ln1.data,H);
  gemvb(&w->ac_proj,Dln_t,H,DdynA,1280,B);
  /* attention sublayer: conv in -> attn -> conv out, residual around */
  for(int b=0;b<B;b++)
    df_conv_row(Dln_t+(size_t)b*H,b?Dln_t+(size_t)(b-1)*H:NULL,
                DdynA+(size_t)b*1280,(const float*)w->ac_base.data,
                Din_t+(size_t)b*H);
  gemvb(&w->q,Din_t,H,Dq_t,DL_Q,B);
  if(w->kv.data) df_dual_gemvb(&w->kv,Din_t,H,Dkw_t,DL_KV,Dvw_t,DL_KV,B);
  else{ gemvb(&w->k,Din_t,H,Dkw_t,DL_KV,B);
        gemvb(&w->v,Din_t,H,Dvw_t,DL_KV,B); }
  for(int b=0;b<B;b++){
    int pos=P+b;
    df_head_norm(Dq_t+(size_t)b*DL_Q,(const float*)w->qn.data,DL_NH);
    df_head_norm(Dkw_t+(size_t)b*DL_KV,(const float*)w->kn.data,DL_NKV);
    for(int h=0;h<DL_NH;h++) rope_std_apply(Dq_t+(size_t)b*DL_Q+(size_t)h*DL_HD,pos);
    for(int h=0;h<DL_NKV;h++) rope_std_apply(Dkw_t+(size_t)b*DL_KV+(size_t)h*DL_HD,pos);
  }
  df_attn_window(l,P,B);
  gemvb(&w->o,Dao_t,DL_Q,Doh_t,H,B);
  for(int b=0;b<B;b++)
    df_conv_row(Doh_t+(size_t)b*H,b?Doh_t+(size_t)(b-1)*H:NULL,
                DdynA+(size_t)b*1280+640,
                (const float*)w->ac_base.data+2*H,
                Dln_t+(size_t)b*H);          /* scratch: ln rows are dead now */
  for(int b=0;b<B;b++)
    residual_add(Dhw+(size_t)b*H,Dln_t+(size_t)b*H,H);
  /* mlp sublayer, same wrap */
  for(int b=0;b<B;b++)
    rmsnorm(Dln_t+(size_t)b*H,Dhw+(size_t)b*H,(const float*)w->ln2.data,H);
  gemvb(&w->mc_proj,Dln_t,H,DdynM,1280,B);
  for(int b=0;b<B;b++)
    df_conv_row(Dln_t+(size_t)b*H,b?Dln_t+(size_t)(b-1)*H:NULL,
                DdynM+(size_t)b*1280,(const float*)w->mc_base.data,
                Din_t+(size_t)b*H);
  if(w->gu.data) df_dual_gemvb(&w->gu,Din_t,H,Bhb,I,Bhb2,I,B);
  else{ gemvb(&w->gate,Din_t,H,Bhb,I,B);
        gemvb(&w->up,Din_t,H,Bhb2,I,B); }
  for(int b=0;b<B;b++) silu_mul(Bhb+(size_t)b*I,Bhb2+(size_t)b*I,I);
  gemvb(&w->down,Bhb,I,Doh_t,H,B);
  for(int b=0;b<B;b++)
    df_conv_row(Doh_t+(size_t)b*H,b?Doh_t+(size_t)(b-1)*H:NULL,
                DdynM+(size_t)b*1280+640,
                (const float*)w->mc_base.data+2*H,
                Dln_t+(size_t)b*H);
  for(int b=0;b<B;b++)
    residual_add(Dhw+(size_t)b*H,Dln_t+(size_t)b*H,H);
}
/* propose up to max_d draft tokens after hist[hn-1] (the anchor). Window =
   [anchor, mask...]; slots 1..bs-1 each yield one candidate via the
   selector's greedy walk. Returns proposal count (may be 0 when no room). */
static int dflash_draft(const int *hist,int hn,int *out,int max_d){
  if(hn<1||max_d<=0) return 0;
  int room=MAX_SEQ-1-(pos_n+1);
  if(room<=0) return 0;
  int bs=max_d+1;                       /* anchor + drafts */
  if(bs>DL_BLOCK) bs=DL_BLOCK;
  if(bs>room+1) bs=room+1;
  if(bs<2) return 0;
  int E=bs-1,P=pos_n+1;
  int prev=hist[hn-1];
  if(prev<0||prev>=V) return 0;
  embed_token_to(prev,Dhw);
  for(int b=1;b<bs;b++) embed_token_to(DL_MASKTOK,Dhw+(size_t)b*H);
  for(int l=0;l<DL_LAYERS;l++) df_layer(l,P,bs);
  /* final norm; candidate logits for prediction slots 1..bs-1 */
  for(int s=1;s<bs;s++)
    rmsnorm(Doh_t+(size_t)(s-1)*H,Dhw+(size_t)s*H,(const float*)Dw_norm.data,H);
  gemvb_lm_head_n(Doh_t,Blogits,E,Scfg_spec_topv);
  /* selector: greedy path through per-slot top-K */
  for(int s=1;s<bs;s++){
    float pg[DL_RANK],best=-INFINITY; int bestc=0;
    gemv(&Dw_hproj,Doh_t+(size_t)(s-1)*H,Dg_t);
    df_q8_row(&Dw_pred,prev,Dpred_r,DL_RANK);
    for(int d=0;d<DL_RANK;d++) pg[d]=Dpred_r[d]*Dg_t[d];
    const float *lg=Blogits+(size_t)(s-1)*V;
    df_top16(lg,Dcand+(size_t)(s-1)*DL_TOPK);
    int *cand=Dcand+(size_t)(s-1)*DL_TOPK;
    for(int c=0;c<DL_TOPK;c++){
      df_q8_row(&Dw_succ,cand[c],Dsucc_rows+(size_t)c*DL_RANK,DL_RANK);
      float e=lg[cand[c]];                 /* unary = U_t(b) */
      for(int d=0;d<DL_RANK;d++) e+=pg[d]*Dsucc_rows[(size_t)c*DL_RANK+d];
      if(e>best){best=e;bestc=c;}
    }
    out[s-1]=cand[bestc];
    prev=cand[bestc];
  }
  return E;
}

/* ---- MTP forward (PR18) ----
   blk.64 is a full-attention decoder block with the same geometry as the
   target's full layers, fronted by the nextn projection. Slot j of the nextn
   stream pairs token t_j with the target's final normed hidden h_{j-1} and
   predicts t_{j+1}; slot 0 has no predecessor hidden, so the stream starts at
   slot 1 and attention runs over [1..pos]. RoPE is relative, so indexing the
   stream by the input token's own position (rather than the trained-time
   shift-by-one) leaves scores unchanged. */

/* one nextn step at stream slot `pos`: input token `token_id`, predecessor
   target hidden `h_target`. Writes K/V into the nextn cache at `pos` and
   returns the shared-head-normed hidden in out_h[H]. */
static void mtp_step(int token_id,int pos,const float *h_target,float *out_h){
  embed_token_to(token_id,Nemb);
  rmsnorm(Ncat,  Nemb,    (const float*)NW.enorm.data,H);
  rmsnorm(Ncat+H,h_target,(const float*)NW.hnorm.data,H);
  gemv(&NW.eh_proj,Ncat,Nxw);

  memcpy(Nresid,Nxw,H*sizeof(float));
  rmsnorm(Nln,Nxw,(const float*)NW.attn_norm.data,H);
  gemv(&NW.wq,Nln,Nqfull);
  for(int h=0;h<NH;h++){                       /* q and gate interleave per head */
    memcpy(Nqh+(size_t)h*HD,Nqfull+(size_t)h*HD*2,   HD*sizeof(float));
    memcpy(Ngq+(size_t)h*HD,Nqfull+(size_t)h*HD*2+HD,HD*sizeof(float));
  }
  {
    const Tensor *Wk=&NW.wk, *Wv=&NW.wv;
    int Mk=Wk->ne1;
    if(dual_mat_ok(Wk,Wv)){
      gemv_dual_same_shape(Wk,Wv,Nln,Nkh,Nvh);
    } else if(!gemv_use_omp(Mk,Wk->ne0)){
      for(int i=0;i<Mk;i++){ Nkh[i]=gemv_row(Wk,Nln,i); Nvh[i]=gemv_row(Wv,Nln,i); }
    } else {
      int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(int i=0;i<Mk;i++){
        gemv_pf_row(Wk,i,pfd,Mk); gemv_pf_row(Wv,i,pfd,Mk);
        Nkh[i]=gemv_row(Wk,Nln,i); Nvh[i]=gemv_row(Wv,Nln,i);
      }
    }
  }
  for(int h=0;h<NH;h++)  rmsnorm(Nqh+(size_t)h*HD,Nqh+(size_t)h*HD,(const float*)NW.q_norm.data,HD);
  for(int h=0;h<NKV;h++) rmsnorm(Nkh+(size_t)h*HD,Nkh+(size_t)h*HD,(const float*)NW.k_norm.data,HD);
  rope_apply(Nqh,NH,pos);
  rope_apply(Nkh,NKV,pos);
  memcpy(NKc+(size_t)pos*NKV*HD,Nkh,NKV*HD*sizeof(float));
  memcpy(NVc+(size_t)pos*NKV*HD,Nvh,NKV*HD*sizeof(float));
  { void *kc1=NKc, *vc1=NVc;
    attention_heads_kv(&kc1,&vc1,0,KV_F32,KV_F32,NULL,NULL,1,pos,Nqh,Ngq,Nao); }

  gemv(&NW.wo,Nao,Nop);
  residual_add(Nresid,Nop,H);
  rmsnorm(Nln,Nresid,(const float*)NW.post_norm.data,H);
  {
    const Tensor *Wg=&NW.ffn_gate, *Wu=&NW.ffn_up;
    int Mg=Wg->ne1;
    if(dual_mat_ok(Wg,Wu)){
      gemv_dual_same_shape(Wg,Wu,Nln,Nffg,Nffu);
      silu_mul(Nffg,Nffu,I);
    } else if(!gemv_use_omp(Mg,Wg->ne0)){
      for(int i=0;i<Mg;i++){ Nffg[i]=gemv_row(Wg,Nln,i); Nffu[i]=gemv_row(Wu,Nln,i); }
      silu_mul(Nffg,Nffu,I);
    } else {
      int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(int i=0;i<Mg;i+=8){
        float gbuf[8] __attribute__((aligned(32))), ubuf[8] __attribute__((aligned(32)));
        int lim=i+8<=Mg?8:(Mg-i);
        for(int k=0;k<lim;k++){
          int r=i+k;
          gemv_pf_row(Wg,r,pfd,Mg); gemv_pf_row(Wu,r,pfd,Mg);
          gbuf[k]=gemv_row(Wg,Nln,r); ubuf[k]=gemv_row(Wu,Nln,r);
        }
#if defined(__AVX2__)
        if(lim==8)
          _mm256_storeu_ps(Nffg+i,_mm256_mul_ps(silu256(_mm256_load_ps(gbuf)),_mm256_load_ps(ubuf)));
        else
#endif
          for(int k=0;k<lim;k++) Nffg[i+k]=silu_one(gbuf[k])*ubuf[k];
      }
    }
  }
  gemv(&NW.ffn_down,Nffg,Nop);
  residual_add(Nresid,Nop,H);
  rmsnorm(out_h,Nresid,(const float*)NW.shared_head_norm.data,H);
}

/* Verified positions need the nextn K/V slot, but none of the nextn output.
   Keep the live prefix in the same order as mtp_step; recursive drafts still
   use the full step above. */
static void mtp_commit_step(int token_id,int pos,const float *h_target){
  embed_token_to(token_id,Nemb);
  rmsnorm(Ncat,  Nemb,    (const float*)NW.enorm.data,H);
  rmsnorm(Ncat+H,h_target,(const float*)NW.hnorm.data,H);
  gemv(&NW.eh_proj,Ncat,Nxw);
  rmsnorm(Nln,Nxw,(const float*)NW.attn_norm.data,H);
  {
    const Tensor *Wk=&NW.wk, *Wv=&NW.wv;
    int Mk=Wk->ne1;
    if(dual_mat_ok(Wk,Wv)){
      gemv_dual_same_shape(Wk,Wv,Nln,Nkh,Nvh);
    } else if(!gemv_use_omp(Mk,Wk->ne0)){
      for(int i=0;i<Mk;i++){ Nkh[i]=gemv_row(Wk,Nln,i); Nvh[i]=gemv_row(Wv,Nln,i); }
    } else {
      int pfd=CWEN_PREFETCH>0?CWEN_PREFETCH:4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for(int i=0;i<Mk;i++){
        gemv_pf_row(Wk,i,pfd,Mk); gemv_pf_row(Wv,i,pfd,Mk);
        Nkh[i]=gemv_row(Wk,Nln,i); Nvh[i]=gemv_row(Wv,Nln,i);
      }
    }
  }
  for(int h=0;h<NKV;h++) rmsnorm(Nkh+(size_t)h*HD,Nkh+(size_t)h*HD,(const float*)NW.k_norm.data,HD);
  rope_apply(Nkh,NKV,pos);
  memcpy(NKc+(size_t)pos*NKV*HD,Nkh,NKV*HD*sizeof(float));
  memcpy(NVc+(size_t)pos*NKV*HD,Nvh,NKV*HD*sizeof(float));
}

/* Where a drafted cycle's time actually goes, under CWEN_SPEC_DEBUG=1: the
   nextn layer is ~2% of a target sweep but the shared lm_head it needs per
   proposal is ~7%, so the head, not the layer, sets the draft budget. */
static double mtp_t_step,mtp_t_head,mtp_t_commit; static long mtp_n_step,mtp_n_head;
static double mtp_now(void){
  if(!Scfg_debug) return 0.0;
  struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
  return (double)t.tv_sec+1e-9*(double)t.tv_nsec;
}

/* Serial verified commit: fold the token the target just scored at `pos` into
   the nextn stream, then park that position's final normed hidden for the next
   slot. x_pre is the target's residual stream before output_norm. */
static void mtp_commit(int pos,int token,const float *x_pre){
  if(!mtp_use) return;
  /* pos 0 has no predecessor hidden and no attendable slot (the stream starts
     at 1): stepping it would softmax an empty window. It only parks h_0. */
  if(pos>=1&&mtp_hpos==pos-1){
    double t0=mtp_now();
    mtp_commit_step(token,pos,NHprev);
    mtp_t_commit+=mtp_now()-t0;
  }
  rmsnorm(NHprev,x_pre,(const float*)output_norm.data,H);
  mtp_hpos=pos;
}

/* Commit B contiguous verified positions starting at pos. x_pre contains B
   target residual rows with stride xs floats. Entry NHprev is h_(pos-1); all
   of it is consumed before the final target hidden replaces it. */
static void mtp_commit_block(int pos,const int *tokens,const float *x_pre,int xs,int B){
  if(!mtp_use||B==0) return;
  assert(B>0&&B<=g_blk_bmax&&pos>=1&&pos+B<=g_ctx);
  if(B==1){ mtp_commit(pos,tokens[0],x_pre); return; }
  if(mtp_hpos!=pos-1){
    for(int b=0;b<B;b++) mtp_commit(pos+b,tokens[b],x_pre+(size_t)b*xs);
    return;
  }
  const int Ko=NKV*HD;
  for(int b=0;b<B;b++)
    rmsnorm(NBh+(size_t)b*H,x_pre+(size_t)b*xs,(const float*)output_norm.data,H);
  double t0=mtp_now();
  for(int b=0;b<B;b++){
    float *cat=NBcat+(size_t)b*2*H;
    const float *prev=b?NBh+(size_t)(b-1)*H:NHprev;
    embed_token_to(tokens[b],Nemb);
    rmsnorm(cat,  Nemb,(const float*)NW.enorm.data,H);
    rmsnorm(cat+H,prev,(const float*)NW.hnorm.data,H);
  }
  gemvb(&NW.eh_proj,NBcat,2*H,NBxw,H,B);
  for(int b=0;b<B;b++)
    rmsnorm(NBln+(size_t)b*H,NBxw+(size_t)b*H,(const float*)NW.attn_norm.data,H);
  if(dual_mat_ok(&NW.wk,&NW.wv)){
    gemvb_dual_same_shape(&NW.wk,&NW.wv,NBln,H,NBkh,Ko,NBvh,Ko,B);
  }else{
    gemvb(&NW.wk,NBln,H,NBkh,Ko,B);
    gemvb(&NW.wv,NBln,H,NBvh,Ko,B);
  }
  for(int b=0;b<B;b++){
    float *k=NBkh+(size_t)b*Ko;
    for(int h=0;h<NKV;h++) rmsnorm(k+(size_t)h*HD,k+(size_t)h*HD,(const float*)NW.k_norm.data,HD);
    rope_apply(k,NKV,pos+b);
    memcpy(NKc+(size_t)(pos+b)*Ko,k,Ko*sizeof(float));
    memcpy(NVc+(size_t)(pos+b)*Ko,NBvh+(size_t)b*Ko,Ko*sizeof(float));
  }
  mtp_t_commit+=mtp_now()-t0;
  memcpy(NHprev,NBh+(size_t)(B-1)*H,H*sizeof(float));
  mtp_hpos=pos+B-1;
}

/* Autoregressive drafting: slot pos_n+1 takes the pending token against the
   parked hidden, and every further slot recurses on the nextn layer's own
   output (the single-block MTP head has no deeper hidden to feed it). Slots
   past pos_n are speculative and get rewritten by the commit paths as tokens
   land, the same invariant the target's full-attn KV relies on. */
static int mtp_draft(int pend,int *out,int max_d){
  float hprev[H] __attribute__((aligned(64))), oh[H] __attribute__((aligned(64)));
  if(!mtp_use||mtp_hpos!=pos_n||max_d<=0) return 0;
  int n=max_d;
  if(pos_n+n>=g_ctx) n=g_ctx-1-pos_n;
  if(n<=0) return 0;
  memcpy(hprev,NHprev,sizeof hprev);
  int tok=pend;
  for(int t=0;t<n;t++){
    double t0=mtp_now();
    mtp_step(tok,pos_n+1+t,hprev,oh);
    double t1=mtp_now();
    gemv_lm_head_n(oh,logits,Scfg_spec_topv);
    out[t]=argmax_of(logits);
    double t2=mtp_now();
    mtp_t_step+=t1-t0; mtp_t_head+=t2-t1; mtp_n_step++; mtp_n_head++;
    tok=out[t];
    memcpy(hprev,oh,sizeof hprev);
  }
  return n;
}
static const uint8_t *Gend; /* mapped-GGUF end; all cursor reads are bounds-checked */
static uint64_t *G_offs;    /* tensor offsets (global so the fuzzer can free mid-parse) */
static void gguf_bad(const char *why){ fprintf(stderr,"gguf: %s\n",why); exit(1); }
static const uint8_t *adv(const uint8_t **p, size_t k){
  if((size_t)(Gend-*p)<k) gguf_bad("truncated");
  const uint8_t *q=*p; *p+=k; return q;
}
static uint64_t rd_u64(const uint8_t **p){ uint64_t v; memcpy(&v,adv(p,8),8); return v; }
static uint32_t rd_u32(const uint8_t **p){ uint32_t v; memcpy(&v,adv(p,4),4); return v; }
static void rd_str(const uint8_t **p, char *buf, int cap){
  uint64_t n=rd_u64(p);
  if(n>=(uint64_t)cap) gguf_bad("str long"); /* u64 compare: no int truncation */
  memcpy(buf,adv(p,(size_t)n),n); buf[n]=0;
}
static void skip_val(const uint8_t **p, uint32_t t, int depth){
  if(depth>64) gguf_bad("kv nest too deep"); /* hostile deep nesting would smash the stack */
  switch(t){
    case 0: case 1: case 7: adv(p,1); break;
    case 2: case 3: adv(p,2); break;
    case 4: case 5: case 6: adv(p,4); break;
    case 8: { uint64_t n=rd_u64(p); adv(p,(size_t)n); } break;
    case 9: {
      uint32_t at=rd_u32(p); uint64_t n=rd_u64(p);
      for(uint64_t i=0;i<n;i++) skip_val(p,at,depth+1);
    } break;
    case 10: case 11: case 12: adv(p,8); break;
    default: { char m[32]; snprintf(m,sizeof m,"kv type %u",t); gguf_bad(m); }
  }
}

static Tensor *find_tensor(const char *name) {
  for(int i=0;i<Ntens;i++) if(!strcmp(Tnames[i],name)) return &Tens[i];
  return NULL;
}
static const char *tens_name(const Tensor *t) { return Tnames[t-Tens]; }
static Tensor must(const char *name) {
  Tensor *t=find_tensor(name); if(!t){fprintf(stderr,"gguf: missing %s\n",name);exit(1);} return *t;
}

static int g_gguf_deferred_warm; /* set when CWENR will own Q4_0 */
static void rebind_layers_from_tens(void); /* binds W[] from Tens[], validating kernel contracts */
static void dflash_bad(const char *why);
static void load_gguf(const char *path) {
  int fd=open(path,O_RDONLY); if(fd<0){perror(path);exit(1);}
  struct stat st;
  if(fstat(fd,&st)){perror(path);exit(1);}
  if(st.st_size<20){fprintf(stderr,"gguf: %s: %lld bytes, not a gguf\n",path,(long long)st.st_size);exit(1);}
  Gmap_len=(size_t)st.st_size;
  if(g_stream_mode==1) g_streaming=1;
  else if(g_stream_mode==0) g_streaming=0;
  else {
    size_t avail=mem_available_bytes();
    g_streaming=(avail>0 && Gmap_len>(avail/4u)*3u)?1:0;
  }
  if(g_streaming)
    fprintf(stderr,"stream: active (gguf %zu MiB, mode=%s)\n",
            Gmap_len>>20, g_stream_mode==1?"forced":"auto");
  Gmap=mmap_resident_ex(fd,Gmap_len,"gguf", !g_gguf_deferred_warm && !g_streaming); close(fd);
  if(Gmap==MAP_FAILED){perror("mmap");exit(1);}
#if CWEN_IDEA_COLLAPSE && defined(MADV_COLLAPSE)
  madvise(Gmap,Gmap_len,MADV_COLLAPSE);
#endif
  const uint8_t *p=(const uint8_t*)Gmap, *begin=p;
  Gend=(const uint8_t*)Gmap+Gmap_len;
  /* size was checked against st_size before mmap; here only the magic */
  if(memcmp(p,"GGUF",4)){fprintf(stderr,"not gguf\n");exit(1);} p+=4;
  uint32_t ver=rd_u32(&p);
  /* v2/v3 share this parser's layout (u64 counts, 32B-aligned data). v1 counted
     in u32 and any later version may move fields: reject rather than misparse. */
  if(ver<2u||ver>3u){ char m[32]; snprintf(m,sizeof m,"gguf version %u",ver); gguf_bad(m); }
  uint64_t n_tensors=rd_u64(&p), n_kv=rd_u64(&p);
  for(uint64_t i=0;i<n_kv;i++){ char key[256]; rd_str(&p,key,sizeof key); uint32_t t=rd_u32(&p); skip_val(&p,t,0); }
  if(n_tensors>sizeof Tens/sizeof Tens[0]) gguf_bad("too many tensors");
  Ntens=(int)n_tensors;
  G_offs=calloc(n_tensors,8);
  if(!G_offs){fprintf(stderr,"oom\n");exit(1);}
  for(uint64_t i=0;i<n_tensors;i++){
    rd_str(&p,Tnames[i],96);
    uint32_t n_dims=rd_u32(&p);
    uint64_t dims[4]={1,1,1,1};
    if(n_dims>sizeof dims/sizeof dims[0]) gguf_bad("n_dims > 4");
    for(uint32_t d=0;d<n_dims;d++){
      dims[d]=rd_u64(&p);
      /* ne0/ne1 are ints downstream: reject zero and int-truncating values */
      if(dims[d]==0||dims[d]>(uint64_t)INT_MAX){
        /* %.200s: bounded precision so -Wformat-truncation is provable at O3/IPA */
        char m[256]; snprintf(m,sizeof m,"%.200s: dim %u = %llu",Tnames[i],d,(unsigned long long)dims[d]);
        gguf_bad(m);
      }
    }
    uint32_t typ=rd_u32(&p);
    /* T_Q4_0R/RS/RSI (100+) are internal tags only load_cwenr may set after
       binding; scales stay NULL until then, so a GGUF claiming one would pass
       the extent check and fault the first gemv. */
    if(typ>=(uint32_t)T_Q4_0R){
      char m[32]; snprintf(m,sizeof m,"reserved type %u",typ); gguf_bad(m);
    }
    G_offs[i]=rd_u64(&p);
    Tens[i].type=(int)typ;
    Tens[i].ne0=(int)dims[0];
    Tens[i].ne1=(int)(n_dims>1?dims[1]:1);
    Tens[i].pair_side=0;
    Tens[i].scales=NULL;
  }
  /* align data section */
  uint64_t data_off=(uint64_t)(p-begin);
  uint64_t align=32;
  data_off=(data_off+align-1)&~(align-1);
  for(int i=0;i<Ntens;i++){
    /* offsets are file-relative: keep every data pointer inside the mapping */
    if(data_off>=Gmap_len || G_offs[i]>=Gmap_len-data_off) gguf_bad("tensor offset oob");
    Tens[i].data=(const char*)Gmap+data_off+G_offs[i];
    /* kernels index data by row_bytes*ne1: keep the whole extent mapped too.
       row_bytes==0 marks types this build cannot size; they are never read.
       Product cannot overflow: both factors were INT_MAX-checked at parse. */
    uint64_t rb=(uint64_t)row_bytes(Tens[i].type,Tens[i].ne0);
    if(rb && rb*(uint64_t)Tens[i].ne1>Gmap_len-data_off-G_offs[i]){
      char m[128]; snprintf(m,sizeof m,"%s: extent beyond map",Tnames[i]); gguf_bad(m);
    }
  }
  free(G_offs); G_offs=NULL;

  rebind_layers_from_tens();
  fprintf(stderr,"loaded %d tensors from %s\n",Ntens,path);
}

/* Offline CWENR sidecar (tools/repack_q4.py). Rebinds GGUF Q4_0 tensors to
   mmap views in the sidecar: v3/v4 bind split/interleaved T_Q4_0RS/RSI, v2
   binds packed T_Q4_0R then splits at runtime.
   Returns -1 when the path does not fit (same as the .gguf branch): a silently
   truncated path would just miss an existing sidecar. */
static int cwenr_path_for(const char *gguf, char *out, size_t cap) {
  const char *env=getenv("CWEN_REPACK");
  if(env && env[0]){
    int k=snprintf(out,cap,"%s",env);
    return (k<0||(size_t)k>=cap)?-1:0;
  }
  /* foo.gguf → foo.cwenr */
  size_t n=strlen(gguf);
  if(n>5 && !strcmp(gguf+n-5,".gguf")){
    if(n-5+6>=cap) return -1;
    memcpy(out,gguf,n-5); memcpy(out+n-5,".cwenr",7);
    return 0;
  }
  int k=snprintf(out,cap,"%s.cwenr",gguf);
  return (k<0||(size_t)k>=cap)?-1:0;
}
/* Kernel contracts: rmsnorm/gdn/conv read these as raw float rows; a quantized
   type here would silently produce garbage activations. Matmul weights dispatch
   through gemv_row/embed_token_to, which return 0 or exit for unknown types. */
static Tensor must_f32(const char *name) {
  Tensor t=must(name);
  if(t.type!=T_F32){ fprintf(stderr,"gguf: %s: type %d, need F32\n",name,t.type); exit(1); }
  return t;
}
/* embed_token_to dispatches exactly these; the wider matmul accept-set would
   load fine and die mid-run ("embed type %d") on the first forward. */
static int embed_type_ok(int ty) {
  switch(ty){
    case T_Q4_0: case T_Q4_0R: case T_Q4_0RS: case T_Q4_0R4:
    case T_Q4_K: case T_Q4_KR2: case T_Q6_K: case T_Q6_KRS: return 1;
    default: return 0;
  }
}
static Tensor must_mat(const char *name) {
  Tensor t=must(name);
  if(!matmul_type_ok(t.type)){ fprintf(stderr,"gguf: %s: unsupported weight type %d\n",name,t.type); exit(1); }
  return t;
}
/* Kernels index activations and outputs by the compile-time dims in the enum
   above, so a declared weight shape that disagrees is an OOB read/write on a
   hostile model file. Mats are pinned exactly (ne1 drives writes into fixed
   buffers, ne0 drives reads of them). F32 vectors only need to *contain* the
   n floats kernels read, so a floor cannot reject any model that runs today. */
static void shape_bad(const char *name,int gne0,int gne1,int wne0,long long wneed){
  fprintf(stderr,"gguf: %s: shape (%d,%d), need (%d,%lld)\n",name,gne0,gne1,wne0,wneed);
  exit(1);
}
static Tensor must_mat_sh(const char *name,int ne0,int ne1){
  Tensor t=must_mat(name);
  if(t.ne0!=ne0||t.ne1!=ne1) shape_bad(name,t.ne0,t.ne1,ne0,(long long)ne1);
  return t;
}
static Tensor must_f32_n(const char *name,int n){
  Tensor t=must_f32(name);
  if((long long)t.ne0*t.ne1<n) shape_bad(name,t.ne0,t.ne1,n,-1);
  return t;
}
static void rebind_layers_from_tens(void) {
  tok_embd=must_mat("token_embd.weight");
  if(!embed_type_ok(tok_embd.type)){
    fprintf(stderr,"gguf: token_embd.weight: unsupported embed type %d\n",tok_embd.type);
    exit(1);
  }
  if(tok_embd.ne0!=H||tok_embd.ne1!=V) shape_bad("token_embd.weight",tok_embd.ne0,tok_embd.ne1,H,(long long)V);
  output_norm=must_f32_n("output_norm.weight",H);
  { Tensor *o=find_tensor("output.weight"); output = o ? *o : tok_embd; } /* tied embeddings */
  if(output.ne0!=H||output.ne1!=V) shape_bad("output.weight",output.ne0,output.ne1,H,(long long)V);
  /* gemv() writes nothing for a type outside its dispatch table: an unchecked
     lm_head would serve stale logits and argmax garbage with no error. */
  if(!matmul_type_ok(output.type)){
    fprintf(stderr,"gguf: output.weight: unsupported weight type %d\n",output.type);
    exit(1);
  }
  for(int l=0;l<L;l++){
    char n[96];
    W[l].is_linear=((l+1)%FULL_INT)!=0;
    snprintf(n,sizeof n,"blk.%d.attn_norm.weight",l); W[l].attn_norm=must_f32_n(n,H);
    snprintf(n,sizeof n,"blk.%d.post_attention_norm.weight",l); W[l].post_norm=must_f32_n(n,H);
    snprintf(n,sizeof n,"blk.%d.ffn_gate.weight",l); W[l].ffn_gate=must_mat_sh(n,H,I);
    snprintf(n,sizeof n,"blk.%d.ffn_up.weight",l); W[l].ffn_up=must_mat_sh(n,H,I);
    snprintf(n,sizeof n,"blk.%d.ffn_down.weight",l); W[l].ffn_down=must_mat_sh(n,I,H);
    if(W[l].is_linear){
      snprintf(n,sizeof n,"blk.%d.attn_qkv.weight",l); W[l].qkv=must_mat_sh(n,H,QKV_DIM);
      snprintf(n,sizeof n,"blk.%d.attn_gate.weight",l); W[l].gate_z=must_mat_sh(n,H,LVH*LSD);
      snprintf(n,sizeof n,"blk.%d.ssm_a",l); W[l].ssm_a=must_f32_n(n,LVH);
      snprintf(n,sizeof n,"blk.%d.ssm_dt.bias",l); W[l].ssm_dt=must_f32_n(n,LVH);
      snprintf(n,sizeof n,"blk.%d.ssm_alpha.weight",l); W[l].ssm_alpha=must_mat_sh(n,H,LVH);
      snprintf(n,sizeof n,"blk.%d.ssm_beta.weight",l); W[l].ssm_beta=must_mat_sh(n,H,LVH);
      snprintf(n,sizeof n,"blk.%d.ssm_conv1d.weight",l); W[l].ssm_conv=must_f32_n(n,CONV_K*QKV_DIM);
      snprintf(n,sizeof n,"blk.%d.ssm_norm.weight",l); W[l].ssm_norm=must_f32_n(n,LSD); /* one shared head_dim vector, broadcast over heads */
      snprintf(n,sizeof n,"blk.%d.ssm_out.weight",l); W[l].ssm_out=must_mat_sh(n,LVH*LSD,H);
    } else {
      snprintf(n,sizeof n,"blk.%d.attn_q.weight",l); W[l].wq=must_mat_sh(n,H,NH*HD*2);
      snprintf(n,sizeof n,"blk.%d.attn_k.weight",l); W[l].wk=must_mat_sh(n,H,NKV*HD);
      snprintf(n,sizeof n,"blk.%d.attn_v.weight",l); W[l].wv=must_mat_sh(n,H,NKV*HD);
      snprintf(n,sizeof n,"blk.%d.attn_output.weight",l); W[l].wo=must_mat_sh(n,NH*HD,H);
      snprintf(n,sizeof n,"blk.%d.attn_q_norm.weight",l); W[l].q_norm=must_f32_n(n,HD);
      snprintf(n,sizeof n,"blk.%d.attn_k_norm.weight",l); W[l].k_norm=must_f32_n(n,HD);
    }
  }
  /* ---- MTP nextn layer (blk.64) binding ---- */
  {
    memset(&NW,0,sizeof NW);
    Tensor *mtp_tp; char mtp_nn[96];
    #define MTP_BIND(f,suf) do{ \
      snprintf(mtp_nn,sizeof mtp_nn,"blk.64.%s",suf); \
      mtp_tp=find_tensor(mtp_nn); if(mtp_tp) NW.f=*mtp_tp; }while(0)
    MTP_BIND(attn_norm,"attn_norm.weight");
    MTP_BIND(post_norm,"post_attention_norm.weight");
    MTP_BIND(wq,"attn_q.weight");
    MTP_BIND(wk,"attn_k.weight");
    MTP_BIND(wv,"attn_v.weight");
    MTP_BIND(wo,"attn_output.weight");
    MTP_BIND(q_norm,"attn_q_norm.weight");
    MTP_BIND(k_norm,"attn_k_norm.weight");
    MTP_BIND(ffn_gate,"ffn_gate.weight");
    MTP_BIND(ffn_up,"ffn_up.weight");
    MTP_BIND(ffn_down,"ffn_down.weight");
    { snprintf(mtp_nn,sizeof mtp_nn,"blk.64.nextn.eh_proj.weight");
      mtp_tp=find_tensor(mtp_nn); if(mtp_tp){ NW.eh_proj=*mtp_tp; mtp_on=1; } }
    { snprintf(mtp_nn,sizeof mtp_nn,"blk.64.nextn.enorm.weight");
      mtp_tp=find_tensor(mtp_nn); if(mtp_tp) NW.enorm=*mtp_tp; }
    { snprintf(mtp_nn,sizeof mtp_nn,"blk.64.nextn.hnorm.weight");
      mtp_tp=find_tensor(mtp_nn); if(mtp_tp) NW.hnorm=*mtp_tp; }
    { snprintf(mtp_nn,sizeof mtp_nn,"blk.64.nextn.shared_head_norm.weight");
      mtp_tp=find_tensor(mtp_nn); if(mtp_tp) NW.shared_head_norm=*mtp_tp; }
    #undef MTP_BIND
    if(mtp_on){
      /* the drafter runs gemv straight off these; a partial bind would read
         a zeroed Tensor (null data, type 0) instead of failing here */
      const struct { const Tensor *t; const char *nm; int ne0,ne1; } req[] = {
        {&NW.wq,"blk.64.attn_q",H,NH*HD*2},   {&NW.wk,"blk.64.attn_k",H,NKV*HD},
        {&NW.wv,"blk.64.attn_v",H,NKV*HD},    {&NW.wo,"blk.64.attn_output",NH*HD,H},
        {&NW.ffn_gate,"blk.64.ffn_gate",H,I}, {&NW.ffn_up,"blk.64.ffn_up",H,I},
        {&NW.ffn_down,"blk.64.ffn_down",I,H}, {&NW.eh_proj,"blk.64.nextn.eh_proj",2*H,H},
      };
      for(size_t i=0;i<sizeof req/sizeof*req;i++){
        if(req[i].t->ne0!=req[i].ne0||req[i].t->ne1!=req[i].ne1)
          shape_bad(req[i].nm,req[i].t->ne0,req[i].t->ne1,req[i].ne0,req[i].ne1);
        if(!matmul_type_ok(req[i].t->type)){
          fprintf(stderr,"gguf: blk.64.%s: unsupported weight type %d\n",
                  req[i].nm,req[i].t->type);
          exit(1);
        }
      }
      const struct { const Tensor *t; const char *nm; int n; } vreq[] = {
        {&NW.attn_norm,"blk.64.attn_norm",H}, {&NW.post_norm,"blk.64.post_attention_norm",H},
        {&NW.q_norm,"blk.64.attn_q_norm",HD}, {&NW.k_norm,"blk.64.attn_k_norm",HD},
        {&NW.enorm,"blk.64.nextn.enorm",H},   {&NW.hnorm,"blk.64.nextn.hnorm",H},
        {&NW.shared_head_norm,"blk.64.nextn.shared_head_norm",H},
      };
      for(size_t i=0;i<sizeof vreq/sizeof*vreq;i++)
        if((long long)vreq[i].t->ne0*vreq[i].t->ne1<vreq[i].n)
          shape_bad(vreq[i].nm,vreq[i].t->ne0,vreq[i].t->ne1,vreq[i].n,-1);
      fprintf(stderr,"mtp: nextn layer bound\n");
    }
  }
}
/* Parse one CWENR directory entry and match it to a loaded GGUF Q4_0 tensor.
   Returns NULL (reason already printed) when the entry cannot apply; else the
   tensor plus its declared shape, both u64 payload fields, and (when flags is
   non-NULL, v4) the entry flag word. One copy of the guards so v2 and v3/v4
   cannot drift on what makes an entry bindable. */
static Tensor *cwenr_entry(const uint8_t *dir, uint32_t i, uint32_t ver,
                           int32_t *ne0, int32_t *ne1,
                           uint64_t *off_a, uint64_t *off_b, uint32_t *flags){
  const uint8_t *e=dir+32+(size_t)i*128;
  char name[96]; memcpy(name,e,96); name[95]=0;
  memcpy(ne0,e+96,4); memcpy(ne1,e+100,4);
  memcpy(off_a,e+104,8); memcpy(off_b,e+112,8);
  uint32_t fl=0;
  memcpy(&fl,e+120,4);
  if(flags) *flags=fl;
  Tensor *t=find_tensor(name);
  if(!t){ fprintf(stderr,"cwenr: unknown %s\n",name); return NULL; }
  if(ver>=5 && fl==CWENR_F_Q41_PACK4){
    if(t->type!=T_Q4_1){ fprintf(stderr,"cwenr: skip non-Q4_1 %s\n",name); return NULL; }
  } else if(ver>=5 && fl==CWENR_F_Q4K_PACK2){
    if(t->type!=T_Q4_K){ fprintf(stderr,"cwenr: skip non-Q4_K %s\n",name); return NULL; }
  } else if(ver>=5 && fl==CWENR_F_Q5K_PACK2){
    if(t->type!=T_Q5_K){ fprintf(stderr,"cwenr: skip non-Q5_K %s\n",name); return NULL; }
  } else if(ver>=5 && fl==CWENR_F_Q6K_SPLIT){
    if(t->type!=T_Q6_K){ fprintf(stderr,"cwenr: skip non-Q6_K %s\n",name); return NULL; }
  } else if(ver>=5 && fl==CWENR_F_Q8_PACK4){
    if(t->type!=T_Q8_0){ fprintf(stderr,"cwenr: skip non-Q8_0 %s\n",name); return NULL; }
  } else {
    if(t->type!=T_Q4_0){ fprintf(stderr,"cwenr: skip non-Q4_0 %s\n",name); return NULL; }
  }
  if(t->ne0!=*ne0||t->ne1!=*ne1){ fprintf(stderr,"cwenr: shape %s\n",name); return NULL; }
  return t;
}
static size_t drop_gguf_q4_pages(const Tensor *t, int32_t ne0, int32_t ne1) {
  if(!t->data||!Gmap) return 0;
  const char *old=(const char*)t->data;
  if(old<(const char*)Gmap || old>=(const char*)Gmap+Gmap_len) return 0;
  size_t nbytes=gguf_tensor_nbytes(t->type,ne0,ne1);
  if(!nbytes) return 0;
  uintptr_t pg=(uintptr_t)old&~(uintptr_t)4095;
  size_t span=nbytes+((uintptr_t)old-pg);
  if(pg+(uintptr_t)span<=(uintptr_t)Gmap+Gmap_len){
    madvise((void*)pg,span,MADV_DONTNEED);
    return nbytes;
  }
  return 0;
}
static void load_cwenr(const char *path, const char *src_gguf) {
  int fd=open(path,O_RDONLY); if(fd<0) return; /* optional */
  struct stat st;
  if(fstat(fd,&st)||st.st_size<32){
    fprintf(stderr,"cwenr: %s: unusable (%s), ignoring sidecar\n",path,st.st_size<32?"too small":"stat failed");
    close(fd); return;
  }
  Rmap_len=(size_t)st.st_size;
  Rmap=mmap_resident_ex(fd,Rmap_len,"cwenr",!g_streaming); close(fd);
  if(Rmap==MAP_FAILED){ Rmap=NULL; perror("cwenr mmap"); return; }
#if CWEN_IDEA_COLLAPSE && defined(MADV_COLLAPSE)
  madvise(Rmap,Rmap_len,MADV_COLLAPSE);
#endif
  const uint8_t *p=(const uint8_t*)Rmap;
  if(Rmap_len<32 || memcmp(p,"CWENR001",8)){
    fprintf(stderr,"cwenr: bad magic %s\n",path); munmap(Rmap,Rmap_len); Rmap=NULL; return;
  }
#ifndef CWEN_FUZZ_LOADER
  /* Staleness gate: a sidecar stamped by tools/repack_q4.py carries the source
     GGUF's size in pages. If the GGUF on disk no longer matches, the sidecar
     would silently serve old weights over the new model: drop it and fall back
     to the full-GGUF path. Untagged (zeros) = legacy sidecar, trusted as
     before. The fuzz harness feeds one blob as both GGUF and sidecar and is
     not testing coherence policy, so the gate is bypassed there. */
  {
    uint32_t tag,src_pages;
    memcpy(&tag,p+24,4); memcpy(&src_pages,p+28,4);
    if(tag==CWENR_STAMP_TAG){
      struct stat gs;
      uint64_t want=(src_gguf && stat(src_gguf,&gs)==0)
                    ? (((uint64_t)gs.st_size+4095)/4096) : 0;
      if((uint64_t)src_pages!=want){
        fprintf(stderr,
                "cwenr: stale sidecar %s (source %s changed since repack;"
                " regenerate with tools/repack_q4.py)\n",
                path,src_gguf?src_gguf:"(unknown)");
        munmap(Rmap,Rmap_len); Rmap=NULL; return;
      }
    }
  }
#endif
  uint32_t ver, n;
  uint64_t data_base;
  memcpy(&ver,p+8,4); memcpy(&n,p+12,4); memcpy(&data_base,p+16,8);
  /* v5 = exec-ordered 4KiB-aligned Q4_0R4/Q4_1R4/Q4_KR2/Q5_KR2/Q6_KRS/Q4_0RSI; v4 = pairs+solo; v3 = solo; v2 = 20B */
  if((ver!=2 && ver!=3 && ver!=4 && ver!=5) || n>1024 || data_base>=Rmap_len
     || 32u+(size_t)n*128u>Rmap_len){ /* entry directory must fit in file */
    fprintf(stderr,"cwenr: bad header ver=%u n=%u\n",ver,n);
    munmap(Rmap,Rmap_len); Rmap=NULL; return;
  }
  memset(LayerR_lo,0,sizeof LayerR_lo); memset(LayerR_hi,0,sizeof LayerR_hi);
  if(Rfd>=0){ close(Rfd); Rfd=-1; }
  if(ver>=5 && g_streaming){
    Rfd=open(path,O_RDONLY);
    g_stream_depth2=(mem_available_bytes()>=(2ULL<<30));
  }
  int bound=0;
  if(ver==3 || ver==4 || ver==5){
    size_t freed=0;
    int n_il=0, n_p4=0, n_q41=0, n_q4k=0, n_q5k=0, n_q6k=0, n_q8=0;
    for(uint32_t i=0;i<n;i++){
      int32_t ne0,ne1; uint64_t qs_off,sc_off; uint32_t flags=0;
      Tensor *t=cwenr_entry(p,i,ver,&ne0,&ne1,&qs_off,&sc_off,&flags);
      if(!t) continue;
      size_t qsb=0, scb=0;
      int new_type=T_Q4_0RS, side=0;
      if(flags==CWENR_F_IL_A || flags==CWENR_F_IL_B){
        size_t nblk=q4r_nb(ne0)*(size_t)ne1;
        qsb=nblk*32u; scb=nblk*4u;
        new_type=T_Q4_0RSI; side=(flags==CWENR_F_IL_B)?1:0;
      } else if(ver>=5 && flags==CWENR_F_PACK4){
        if((ne1&3)!=0) continue;
        size_t nblk=q4r_nb(ne0)*(size_t)(ne1/4);
        qsb=nblk*sizeof(block_q4_0r4); scb=0;
        new_type=T_Q4_0R4;
      } else if(ver>=5 && flags==CWENR_F_Q41_PACK4){
        if((ne1&3)!=0) continue;
        size_t nblk=q4r_nb(ne0)*(size_t)(ne1/4);
        qsb=nblk*sizeof(block_q4_1r4); scb=0;
        new_type=T_Q4_1R4;
      } else if(ver>=5 && flags==CWENR_F_Q4K_PACK2){
        if((ne0%QK_K)!=0 || (ne1&1)!=0) continue;
        size_t nbk=(size_t)(ne0/QK_K)*(size_t)(ne1/2);
        qsb=nbk*sizeof(block_q4_kr2); scb=0;
        new_type=T_Q4_KR2;
      } else if(ver>=5 && flags==CWENR_F_Q5K_PACK2){
        if((ne0%QK_K)!=0 || (ne1&1)!=0) continue;
        size_t nbk=(size_t)(ne0/QK_K)*(size_t)(ne1/2);
        qsb=nbk*sizeof(block_q5_kr2); scb=0;
        new_type=T_Q5_KR2;
      } else if(ver>=5 && flags==CWENR_F_Q6K_SPLIT){
        if((ne0%QK_K)!=0) continue;
        size_t nbk=(size_t)(ne0/QK_K)*(size_t)ne1;
        qsb=nbk*256u; scb=nbk*sizeof(block_q6_krs_sc);
        new_type=T_Q6_KRS;
      } else if(ver>=5 && flags==CWENR_F_Q8_PACK4){
        if((ne1&3)!=0) continue;
        size_t nblk=q4r_nb(ne0)*(size_t)(ne1/4);
        qsb=nblk*sizeof(block_q8_0r4); scb=0;
        new_type=T_Q8_0R4;
      } else {
        size_t nblk=q4r_nb(ne0)*(size_t)ne1;
        qsb=nblk*16u; scb=nblk*2u;
        new_type=T_Q4_0RS;
      }
      { /* remainder form: cannot wrap like data_base+off+size can */
        size_t rem=Rmap_len-(size_t)data_base;
        if(qs_off>rem || qsb>rem-qs_off || (scb && (sc_off>rem || scb>rem-sc_off))){
          fprintf(stderr,"cwenr: OOB %s\n",tens_name(t)); continue;
        }
      }
      /* Drop GGUF pages when resident: in streaming mode GGUF pages were never faulted. */
      if(!g_streaming) freed+=drop_gguf_q4_pages(t,ne0,ne1);
      t->data=(const char*)Rmap+data_base+qs_off;
      t->scales=scb?(const void*)((const char*)Rmap+data_base+sc_off):NULL;
      t->type=new_type;
      t->pair_side=side;
      if(ver>=5){
        const char *tn=tens_name(t);
        int lid=-1;
        if(tn && strncmp(tn,"blk.",4)==0 && sscanf(tn+4,"%d.",&lid)==1 && lid>=0 && lid<L){
          size_t lo=(size_t)data_base+(size_t)qs_off, hi=lo+qsb;
          if(scb){
            size_t slo=(size_t)data_base+(size_t)sc_off, shi=slo+scb;
            if(slo<lo) lo=slo;
            if(shi>hi) hi=shi;
          }
          if(LayerR_hi[lid]==0 || lo<LayerR_lo[lid]) LayerR_lo[lid]=lo;
          if(hi>LayerR_hi[lid]) LayerR_hi[lid]=hi;
        }
      }
      if(new_type==T_Q4_0RSI) n_il++;
      else if(new_type==T_Q4_0R4) n_p4++;
      else if(new_type==T_Q4_1R4) n_q41++;
      else if(new_type==T_Q4_KR2) n_q4k++;
      else if(new_type==T_Q5_KR2) n_q5k++;
      else if(new_type==T_Q6_KRS) n_q6k++;
      else if(new_type==T_Q8_0R4) n_q8++;
      bound++;
    }
    fprintf(stderr,"cwenr: v%u bound %d (il=%d p4=%d q41=%d q4k=%d q5k=%d q6k=%d q8=%d) mmap; DONTNEED %zu MiB GGUF\n",
            ver, bound, n_il, n_p4, n_q41, n_q4k, n_q5k, n_q6k, n_q8, freed>>20);
  } else {
    size_t freed=0;
    for(uint32_t i=0;i<n;i++){
      int32_t ne0,ne1; uint64_t off,nbytes;
      Tensor *t=cwenr_entry(p,i,ver,&ne0,&ne1,&off,&nbytes,NULL);
      if(!t) continue;
      { /* remainder form: cannot wrap like data_base+off+nbytes can */
        size_t rem=Rmap_len-(size_t)data_base;
        if(off>rem || nbytes>rem-off){ fprintf(stderr,"cwenr: OOB %s\n",tens_name(t)); continue; }
      }
      size_t expect=q4r_row_bytes(ne0)*(size_t)ne1;
      if(nbytes!=expect){ fprintf(stderr,"cwenr: size %s\n",tens_name(t)); continue; }
      freed+=drop_gguf_q4_pages(t,ne0,ne1);
      t->data=(const char*)Rmap+data_base+off;
      t->type=T_Q4_0R;
      t->scales=NULL;
      bound++;
    }
    if(freed)
      fprintf(stderr,"cwenr: v2 DONTNEED %zu MiB GGUF Q4\n",freed>>20);
    /* v2 fallback: runtime split packed 20B → qs + f16 scales */
    if(bound>0){
      size_t nblk=0;
      for(int i=0;i<Ntens;i++)
        if(Tens[i].type==T_Q4_0R)
          nblk += q4r_nb(Tens[i].ne0)*(size_t)Tens[i].ne1;
      Q4qs_arena=aligned_alloc(64, nblk*16u);
      Q4sc_arena=aligned_alloc(64, nblk*sizeof(uint16_t));
      if(!Q4qs_arena||!Q4sc_arena){fprintf(stderr,"cwenr: split oom\n");exit(1);}
      Q4qs_n=nblk*16u; Q4sc_n=nblk*sizeof(uint16_t);
      size_t oq=0, os=0;
      for(int i=0;i<Ntens;i++){
        if(Tens[i].type!=T_Q4_0R) continue;
        int nb=(int)q4r_nb(Tens[i].ne0), rows=Tens[i].ne1;
        const block_q4_0r *src=(const block_q4_0r*)Tens[i].data;
        uint8_t *qdst=(uint8_t*)Q4qs_arena+oq;
        uint16_t *sdst=(uint16_t*)Q4sc_arena+os;
        size_t nn=(size_t)nb*rows;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nn>4096)
#endif
        for(size_t b=0;b<nn;b++){
          memcpy(qdst+b*16, src[b].qs, 16);
          sdst[b]=f32_to_f16(src[b].d);
        }
        Tens[i].data=qdst; Tens[i].scales=sdst; Tens[i].type=T_Q4_0RS;
        oq+=nn*16; os+=nn;
      }
      fprintf(stderr,"cwenr: v2 runtime split %zu blocks\n",nblk);
      munmap(Rmap,Rmap_len); Rmap=NULL; Rmap_len=0;
    }
  }
  /* Nothing bound means the sidecar is unusable (stale names, all entries
     rejected): say so and drop the mapping instead of pinning it for the
     process lifetime behind a success-worded "bound 0" line. Tens[] is
     untouched in this case, so the load_gguf bindings stay authoritative. */
  if(!bound){
    fprintf(stderr,"cwenr: %s: no usable entries; ignoring sidecar\n",path);
    if(Rmap){munmap(Rmap,Rmap_len);Rmap=NULL;Rmap_len=0;}
    return;
  }
  rebind_layers_from_tens();
  fprintf(stderr,"cwenr: bound %d Q4 tensors from %s\n",bound,path);
}

/* ---- DFlash2 .spec container ----
   Header: "DFSP", u32 version, u32 count, then per tensor:
   char name[64]; u32 ne0,ne1,type; u64 offset,u64 nbytes (payload offsets
   are absolute from file start). Types: 0=F32, 1=Q4_0R, 2=Q8_0. */
static void *Dmap; static size_t Dmap_len;
static void dflash_bad(const char *why){
  fprintf(stderr,"dflash: %s\n",why); exit(1);
}
/* exact payload bytes a .spec entry must carry for its declared geometry
   (types: 0=F32, 1=Q4_0R, 2=Q8_0); shared by the loader and the fuzzer's
   post-load invariant walk */
static uint64_t dflash_tensor_bytes(uint32_t typ,uint32_t ne0,uint32_t ne1){
  switch(typ){
    case 0: return (uint64_t)ne0*ne1*4u;
    case 1: return (uint64_t)(ne0/QK4)*sizeof(block_q4_0r)*ne1;
    case 3: /* Q8S: int8 stream + f16 scale channel */
      return (uint64_t)ne1*((uint64_t)ne0+(uint64_t)(ne0/QK4)*2);
    case 4: /* Q8SI pair: manifest ne1 counts BOTH matrices' rows */
      return (uint64_t)ne1*((uint64_t)ne0+(uint64_t)(ne0/QK4)*2);
    default: return (uint64_t)(ne0/QK4)*sizeof(block_q8_0)*ne1;
  }
}
static void load_dflash(const char *path) {
  int fd=open(path,O_RDONLY);
  if(fd<0){perror(path);exit(1);}
  struct stat st;
  if(fstat(fd,&st)){perror(path);exit(1);}
  Dmap_len=(size_t)st.st_size;
  Dmap=mmap(NULL,Dmap_len,PROT_READ,MAP_PRIVATE,fd,0);
  close(fd);
  if(Dmap==MAP_FAILED){perror("mmap");exit(1);}
  const uint8_t *p=Dmap;
  if(Dmap_len<12||memcmp(p,"DFSP",4)) dflash_bad("bad magic");
  uint32_t ver,n;
  memcpy(&ver,p+4,4); memcpy(&n,p+8,4);
  if(ver!=1) dflash_bad("unsupported version");
  p+=12;                                   /* entries start after the header */
  /* duplicate-detection flags for the global drafter tensors; per-layer
     entries detect dups via dst[hit]->data instead */
  int seen_fc=0,seen_hn=0,seen_norm=0,seen_pred=0,seen_succ=0,seen_hp=0;
  for(uint32_t i=0;i<n;i++){
    if((size_t)(p-(const uint8_t*)Dmap)+96>(size_t)Dmap_len) dflash_bad("truncated header");
    char name[65]; memcpy(name,p,64); name[64]=0; p+=64;
    uint32_t ne0,ne1,typ; uint64_t off,nb;
    memcpy(&ne0,p,4);memcpy(&ne1,p+4,4);
    uint64_t typ8;
    memcpy(&typ8,p+8,8);                    /* type stored as u64 */
    memcpy(&off,p+16,8);memcpy(&nb,p+24,8); p+=32;
    typ=(uint32_t)typ8;
    /* dims must cast to a positive int and quant rows need whole QK4 blocks;
       nb is validated against this geometry below, never via Dmap_len-nb,
       which wraps when nb>Dmap_len and lets an oversized blob through */
    if(!ne0||!ne1||ne0>0x7fffffffu||ne1>0x7fffffffu||ne0%QK4)
      dflash_bad("bad tensor dims");
    if((uint64_t)Dmap_len<off||nb>Dmap_len-off){
      fprintf(stderr,"dflash: entry %u '%s' off=%llu nb=%llu len=%zu\n",
              i,name,(unsigned long long)off,(unsigned long long)nb,Dmap_len);
      dflash_bad("offset out of range");
    }
    if(nb!=dflash_tensor_bytes(typ,ne0,ne1)){
      fprintf(stderr,"dflash: entry %u '%s' nb=%llu expect=%llu\n",
              i,name,(unsigned long long)nb,
              (unsigned long long)dflash_tensor_bytes(typ,ne0,ne1));
      dflash_bad("nbytes does not match dims");
    }
    int ctype = typ==0?T_F32 : typ==1?T_Q4_0R : typ==2?T_Q8_0 :
                typ==3?T_Q8S  : T_Q8SI;
    Tensor t={ (const char*)Dmap+off,NULL,ctype,(int)ne0,(int)ne1,0 };
    if(ctype==T_Q8S)  t.scales=(const char*)Dmap+off+(size_t)ne0*(size_t)ne1;
    const char *suffix=NULL; int li=-1;
    if(!strncmp(name,"layers.",7)){
      char *endp; long idx=strtol(name+7,&endp,10);
      if(idx<0||idx>=DL_LAYERS||*endp!='.') dflash_bad("bad layer name");
      li=(int)idx; suffix=endp+1;
    }
    if(li>=0){
      DraftW *w=&DW[li];
      const char *m[]={ "q_proj","k_proj","v_proj","o_proj","gate","up","down",
                        "ln1","ln2","qn","kn","attn_conv_base","mlp_conv_base",
                        "attn_conv_proj","mlp_conv_proj","mlp_gu","attn_kv" };
      int hit=-1;
      for(unsigned k2=0;k2<sizeof m/sizeof*m;k2++)
        if(!strcmp(suffix,m[k2])){hit=(int)k2;break;}
      Tensor *dst[]={ &w->q,&w->k,&w->v,&w->o,&w->gate,&w->up,&w->down,
                      &w->ln1,&w->ln2,&w->qn,&w->kn,
                      &w->ac_base,&w->mc_base,&w->ac_proj,&w->mc_proj,
                      &w->gu,&w->kv };
      if(hit<0) dflash_bad("unknown drafter tensor");
      if(dst[hit]->data) { fprintf(stderr,"dflash: dup %s\n",name); dflash_bad("duplicate drafter tensor"); }
      *dst[hit]=t;
    }else{
      struct {const char *n; Tensor *t; int *f;} g[]={
        {"fc",&Dw_fc,&seen_fc},{"hidden_norm",&Dw_hnorm,&seen_hn},
        {"norm",&Dw_norm,&seen_norm},{"sel.pred",&Dw_pred,&seen_pred},
        {"sel.succ",&Dw_succ,&seen_succ},{"sel.hproj",&Dw_hproj,&seen_hp},
      };
      int hit=-1;
      for(unsigned k2=0;k2<sizeof g/sizeof*g;k2++)
        if(!strcmp(name,g[k2].n)){hit=(int)k2;break;}
      if(hit<0) dflash_bad("unknown drafter tensor");
      if(*g[hit].f) { fprintf(stderr,"dflash: dup %s\n",name); dflash_bad("duplicate drafter tensor"); }
      *g[hit].f=1; *g[hit].t=t;
    }
  }
  /* geometry checks against the trained checkpoint */
  if(Dw_fc.ne0!=DL_CTXIN||Dw_fc.ne1!=H) dflash_bad("fc shape mismatch");
  for(int l=0;l<DL_LAYERS;l++){
    DraftW *w=&DW[l];
    if(w->q.ne0!=H||w->q.ne1!=DL_Q) dflash_bad("q shape");
    if(w->kv.data){
      if(w->kv.ne0!=H||w->kv.ne1!=2*DL_KV) dflash_bad("attn_kv shape");
    }else{
      if(w->k.ne0!=H||w->k.ne1!=DL_KV) dflash_bad("k shape");
      if(w->v.ne0!=H||w->v.ne1!=DL_KV) dflash_bad("v shape");
    }
    if(w->o.ne0!=DL_Q||w->o.ne1!=H) dflash_bad("o shape");
    if(w->gu.data){
      if(w->gu.ne0!=H||w->gu.ne1!=2*I) dflash_bad("mlp_gu shape");
    }else{
      if(w->gate.ne0!=H||w->gate.ne1!=I) dflash_bad("gate shape");
      if(w->up.ne0!=H||w->up.ne1!=I) dflash_bad("up shape");
    }
    if(w->down.ne0!=I||w->down.ne1!=H) dflash_bad("down shape");
    if(w->ac_proj.ne0!=H||w->ac_proj.ne1!=1280) dflash_bad("conv proj shape");
    if(w->mc_proj.ne0!=H||w->mc_proj.ne1!=1280) dflash_bad("conv proj shape");
    if(w->ac_base.ne0!=20480||w->mc_base.ne0!=20480) dflash_bad("conv base shape");
    /* rmsnorm/df_head_norm read these as raw F32 rows of fixed length: a
       quantized or short entry would read past the .spec mapping */
    if(w->ln1.type!=T_F32||(long long)w->ln1.ne0*w->ln1.ne1<H) dflash_bad("ln1 shape");
    if(w->ln2.type!=T_F32||(long long)w->ln2.ne0*w->ln2.ne1<H) dflash_bad("ln2 shape");
    if(w->qn.type!=T_F32||(long long)w->qn.ne0*w->qn.ne1<DL_HD) dflash_bad("qn shape");
    if(w->kn.type!=T_F32||(long long)w->kn.ne0*w->kn.ne1<DL_HD) dflash_bad("kn shape");
  }
  if(Dw_hnorm.type!=T_F32||(long long)Dw_hnorm.ne0*Dw_hnorm.ne1<H)
    dflash_bad("hidden_norm shape");
  if(Dw_norm.type!=T_F32||(long long)Dw_norm.ne0*Dw_norm.ne1<H)
    dflash_bad("norm shape");
  /* df_q8_row walks fixed 34-byte Q8_0 blocks and indexes rows by token id:
     another type, fewer ranks (leaves the output tail uninitialized), or
     fewer rows reads past the .spec mapping */
  if(Dw_pred.type!=T_Q8_0||Dw_pred.ne0!=DL_RANK||Dw_pred.ne1!=V)
    dflash_bad("selector pred shape");
  if(Dw_succ.type!=T_Q8_0||Dw_succ.ne0!=DL_RANK||Dw_succ.ne1!=V)
    dflash_bad("selector succ shape");
  /* gemv writes ne1 outputs into Dg_t[DL_RANK] from an H-float row */
  if(Dw_hproj.ne0!=H||Dw_hproj.ne1!=DL_RANK) dflash_bad("sel hproj shape");
}

static void load_model(const char *gguf_path) {
  char rpath[512];
  g_gguf_deferred_warm=0;
  int have_path=cwenr_path_for(gguf_path,rpath,sizeof rpath)==0;
  if(have_path && access(rpath,R_OK)==0){
    g_gguf_deferred_warm=1; /* skip full GGUF page-in; CWENR holds Q4 */
    load_gguf(gguf_path);
    load_cwenr(rpath,gguf_path);
    if(!g_streaming) warm_live_gguf_tensors();
    return;
  }
  load_gguf(gguf_path);
  if(have_path)
    fprintf(stderr,"cwenr: no sidecar %s (Q4_0 GGUF path)\n",rpath);
  else
    fprintf(stderr,"cwenr: sidecar path for %s does not fit; skipping sidecar\n",gguf_path);
}

#ifdef CWEN_FUZZ_LOADER
/* Harness hooks (tools/fuzz_loader.c): reset all loader state between
   iterations, then run the parse path with exit() converted to a return. */
static int cw_in_region(const void *p,const void *base,size_t len){
  return base && (const char*)p>=(const char*)base
              && (const char*)p<(const char*)base+len;
}
void cw_fuzz_reset(void){
  if(Gmap){munmap(Gmap,Gmap_len);Gmap=NULL;} Gmap_len=0; Gend=NULL;
  free(G_offs); G_offs=NULL;
  if(Rmap){munmap(Rmap,Rmap_len);Rmap=NULL;} Rmap_len=0;
  if(Rfd>=0){close(Rfd);Rfd=-1;}
  memset(LayerR_lo,0,sizeof LayerR_lo); memset(LayerR_hi,0,sizeof LayerR_hi);
  free(Q4qs_arena); Q4qs_arena=NULL; Q4qs_n=0;
  free(Q4sc_arena); Q4sc_arena=NULL; Q4sc_n=0;
  Ntens=0; memset(Tens,0,sizeof Tens); memset(Tnames,0,sizeof Tnames);
  memset(W,0,sizeof W);
  memset(&tok_embd,0,sizeof tok_embd);
  memset(&output_norm,0,sizeof output_norm);
  memset(&output,0,sizeof output);
  /* DFlash .spec loader state */
  if(Dmap){munmap(Dmap,Dmap_len);Dmap=NULL;} Dmap_len=0;
  memset(DW,0,sizeof DW);
  Tensor *dwg[]={&Dw_fc,&Dw_hnorm,&Dw_norm,&Dw_pred,&Dw_succ,&Dw_hproj};
  for(unsigned i=0;i<sizeof dwg/sizeof dwg[0];i++)
    memset(dwg[i],0,sizeof(Tensor));
}
/* Returns 0 = parsed clean (invariants held), 1 = rejected via exit(), and
   aborts from the caller on 2 = invariant break. */
int cw_fuzz_once(const char *gguf,const char *cwenr){
  cw_fuzz_armed=0;
  if(setjmp(cw_fuzz_jmp)){ cw_fuzz_armed=0; return 1; }
  cw_fuzz_armed=1;
  setenv("CWEN_REPACK",cwenr,1);
  load_model(gguf);
  cw_fuzz_armed=0;
  /* invariant: every bound pointer stays inside a live backing region */
  for(int i=0;i<Ntens;i++){
    const char *d=Tens[i].data,*s=Tens[i].scales;
    if(d && !cw_in_region(d,Gmap,Gmap_len) && !cw_in_region(d,Rmap,Rmap_len)
        && !cw_in_region(d,Q4qs_arena,Q4qs_n)) return 2;
    if(s && !cw_in_region(s,Gmap,Gmap_len) && !cw_in_region(s,Rmap,Rmap_len)
        && !cw_in_region(s,Q4sc_arena,Q4sc_n)) return 2;
  }
  return 0;
}

/* ---- frame-protocol harness hooks (tools/fuzz_loader.c) ----
   Drive the request-frame parser over an arbitrary byte stream with the
   executor stubbed out, tracing each framing decision so the harness can
   diff it against an independent decoder of the documented protocol. */
static int server_read_frame(FILE *in,int *tokens,uint32_t *np_p,uint32_t *ng_p);

/* Runtime limits, so the harness mirrors validation without hardcoding them.
   server_read_frame bounds both header words by the context window (CWEN_CTX,
   default 4096), not by the MAX_SEQ enum ceiling. */
void cw_fuzz_limits(unsigned *vocab,unsigned *max_seq){
  *vocab=(unsigned)V; *max_seq=(unsigned)g_ctx;
}

/* Replay len bytes through server_read_frame. dec[i] is 0 for a rejected
   frame and 1 for an accepted one; pos[i] the input offset after the frame
   was fully consumed. EOF and truncated payloads terminate without a trace
   entry. Returns frames traced, or -1 if the caller's trace cap was hit. */
int cw_fuzz_server(const uint8_t *data,size_t len,
                   uint32_t *dec,uint64_t *pos,int cap){
  FILE *in=fmemopen((void*)data,len,"rb");
  if(!in) return -1;
  static int tokens[MAX_SEQ]; /* single-threaded fuzzer */
  int n=0;
  for(;;){
    uint32_t np,ng;
    int r=server_read_frame(in,tokens,&np,&ng);
    if(r<0) break;
    if(n>=cap){ n=-1; break; }
    long off=ftell(in); /* glibc: cursor sits after consumed bytes */
    dec[n]=(uint32_t)(r==1);
    pos[n]=(off>0)?(uint64_t)off:(uint64_t)len;
    n++;
  }
  fclose(in);
  return n;
}

/* ---- DFlash .spec harness hook ----
   Same pattern as cw_fuzz_once: exit-rejections recover via the armed jump,
   then every bound drafter tensor is asserted to lie fully inside the
   mapping it was bound from (start pointer and start+geometry), so an
   offset or nbytes regression reopens the OOB class as a fuzzer-visible
   abort instead of a silent out-of-map read. */
static int cw_fuzz_df_inside(const Tensor *t){
  if(!t->data) return 1;
  const char *d=t->data;
  if(d<(const char*)Dmap||d>=(const char*)Dmap+Dmap_len) return 0;
  uint32_t typ=t->type==T_F32?0u:t->type==T_Q4_0R?1u:2u;
  uint64_t nb=dflash_tensor_bytes(typ,(uint32_t)t->ne0,(uint32_t)t->ne1);
  return nb<=(uint64_t)Dmap_len-(uint64_t)(d-(const char*)Dmap);
}
int cw_fuzz_dflash(const char *path){
  cw_fuzz_armed=0;
  if(setjmp(cw_fuzz_jmp)){ cw_fuzz_armed=0; return 1; }
  cw_fuzz_armed=1;
  load_dflash(path);
  cw_fuzz_armed=0;
  for(int l=0;l<DL_LAYERS;l++){
    const DraftW *w=&DW[l];
    const Tensor *ts[]={ &w->q,&w->k,&w->v,&w->o,&w->gate,&w->up,&w->down,
                         &w->ln1,&w->ln2,&w->qn,&w->kn,
                         &w->ac_base,&w->mc_base,&w->ac_proj,&w->mc_proj };
    for(unsigned k=0;k<sizeof ts/sizeof ts[0];k++)
      if(!cw_fuzz_df_inside(ts[k])) return 2;
  }
  const Tensor *gs[]={ &Dw_fc,&Dw_hnorm,&Dw_norm,&Dw_pred,&Dw_succ,&Dw_hproj };
  for(unsigned k=0;k<sizeof gs/sizeof gs[0];k++)
    if(!cw_fuzz_df_inside(gs[k])) return 2;
  return 0;
}
#endif

#define ALIGN16(n) (((size_t)(n)+15u)&~(size_t)15u)
#define ALIGN64(n) (((size_t)(n)+63u)&~(size_t)63u)

static void alloc_state(void) {
  logits=aligned_alloc(64,ALIGN64((size_t)V*sizeof(float)));
  /* 64B align: GDN S is 128x128; compacted to L_LIN=48 linear layers */
  size_t sr_nb=srec_bytes();
  size_t cs_nb=(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float);
  if(g_srec_mode==SREC_DAMP){
    SrecDamp=aligned_alloc(64,ALIGN64(sr_nb));
    Srec=NULL; Srec16=NULL;
  } else if(g_srec_mode==SREC_F16){
    Srec16=aligned_alloc(64,ALIGN64(sr_nb));
    Srec=NULL; SrecDamp=NULL;
  } else {
    Srec=aligned_alloc(64,ALIGN64(sr_nb));
    Srec16=NULL; SrecDamp=NULL;
  }
  Cstate=aligned_alloc(64,ALIGN64(cs_nb));
  Rope_cos=aligned_alloc(64,ALIGN64((size_t)g_ctx*(NROT/2)*sizeof(float)));
  Rope_sin=aligned_alloc(64,ALIGN64((size_t)g_ctx*(NROT/2)*sizeof(float)));
  Rope_done=calloc((size_t)g_ctx,1);
  if(!logits||!srec_active_ptr()||!Cstate||!Rope_cos||!Rope_sin||!Rope_done){
    fprintf(stderr,"oom\n");exit(1);
  }
  thp_hint(srec_active_ptr(),ALIGN64(sr_nb));
  thp_hint(Cstate,ALIGN64(cs_nb));
  memset(srec_active_ptr(),0,sr_nb);
  memset(Cstate,0,cs_nb);
  memset(Cpos,0,sizeof Cpos);
  if(g_kv_budget>0){
    DeltaS_score=calloc((size_t)(g_kv_budget+1),sizeof(float));
    if(!DeltaS_score){fprintf(stderr,"oom (deltas)\n");exit(1);}
  }
  /* Target KV cache (Kchunk/Vchunk) is allocated lazily in KV_CHUNK slabs on first write.
     When CWEN_KV_Q8=1 or CWEN_KV_PQ4=1, keep the first KV_SINK_TOKS=4 positions in FP16 so
     attention-sink outliers never degrade under quantization. */
  if(kv_uses_sink()){
    Ksink=aligned_alloc(64,ALIGN64(kv_sink_bytes()));
    Vsink=aligned_alloc(64,ALIGN64(kv_sink_bytes()));
    if(!Ksink||!Vsink){fprintf(stderr,"oom (kv sink)\n");exit(1);}
  }
  if(mtp_use){
    NKc=aligned_alloc(64,ALIGN64((size_t)g_ctx*NKV*HD*sizeof(float)));
    NVc=aligned_alloc(64,ALIGN64((size_t)g_ctx*NKV*HD*sizeof(float)));
    if(!NKc||!NVc){fprintf(stderr,"oom (nextn kv)\n");exit(1);}
  }
  /* Block scratch: sized to max(PF_CHUNK, max_draft+1, g_batch).
     Non-overlapping per-phase buffers alias a single 2*B*I arena. */
  g_blk_bmax=PF_CHUNK;
  if(spec_enabled && Scfg_max_draft+1>g_blk_bmax) g_blk_bmax=Scfg_max_draft+1;
  if(g_batch>g_blk_bmax) g_blk_bmax=g_batch;
  size_t B=(size_t)g_blk_bmax;
  size_t Zh=(size_t)LVH*LSD, Qo=(size_t)NH*HD, Ko=(size_t)NKV*HD;
  BXres=aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
  Bxbn =aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
  Bxb2 =aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
  size_t arena_f=2u*B*I;
  B_arena=aligned_alloc(64,ALIGN64(arena_f*sizeof(float)));
  if(!BXres||!Bxbn||!Bxb2||!B_arena){fprintf(stderr,"oom\n");exit(1);}
  if(mtp_use){
    NBcat=aligned_alloc(64,ALIGN64(2u*B*H*sizeof(float)));
    NBh  =aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
    NBxw =aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
    NBln =aligned_alloc(64,ALIGN64(B*H*sizeof(float)));
    NBkh =aligned_alloc(64,ALIGN64(B*Ko*sizeof(float)));
    NBvh =aligned_alloc(64,ALIGN64(B*Ko*sizeof(float)));
    if(!NBcat||!NBh||!NBxw||!NBln||!NBkh||!NBvh){
      fprintf(stderr,"oom (nextn commit block)\n");exit(1);
    }
  }
  /* Phase A (mlp_blk / df_layer): Bhb + Bhb2 */
  Bhb =B_arena;
  Bhb2=B_arena+B*I;
  /* Phase B (layer_linear_blk): Bqkvb + Bzb + Sab + Sbb + Bgdno <= 2*B*I */
  {
    size_t off=0;
    Bqkvb=B_arena+off; off+=ALIGN16(B*QKV_DIM);
    Bzb  =B_arena+off; off+=ALIGN16(B*Zh);
    Sab  =B_arena+off; off+=ALIGN16(B*LVH);
    Sbb  =B_arena+off; off+=ALIGN16(B*LVH);
    Bgdno=B_arena+off; off+=ALIGN16(B*Zh);
    assert(off<=arena_f);
  }
  /* Phase C (layer_full_blk): Bqfull + Bqh + Bgateq + Bkh + Bvh + Byatt <= 2*B*I */
  {
    size_t off=0;
    Bqfull=B_arena+off; off+=ALIGN16(B*Qo*2u);
    Bqh   =B_arena+off; off+=ALIGN16(B*Qo);
    Bgateq=B_arena+off; off+=ALIGN16(B*Qo);
    Bkh   =B_arena+off; off+=ALIGN16(B*Ko);
    Bvh   =B_arena+off; off+=ALIGN16(B*Ko);
    Byatt =B_arena+off; off+=ALIGN16(B*Qo);
    assert(off<=arena_f);
  }
  if(g_batch>1){
    Blogits=aligned_alloc(64,ALIGN64((size_t)g_batch*V*sizeof(float)));
    Bseq=calloc((size_t)g_batch,sizeof(BatchSeq));
    if(!Blogits||!Bseq){fprintf(stderr,"oom (batch)\n");exit(1);}
    for(int s=1;s<g_batch;s++){
      void *bsr=NULL;
      if(g_srec_mode==SREC_DAMP)     { Bseq[s].SrecDamp=aligned_alloc(64,ALIGN64(sr_nb)); bsr=Bseq[s].SrecDamp; }
      else if(g_srec_mode==SREC_F16) { Bseq[s].Srec16  =aligned_alloc(64,ALIGN64(sr_nb)); bsr=Bseq[s].Srec16; }
      else                           { Bseq[s].Srec    =aligned_alloc(64,ALIGN64(sr_nb)); bsr=Bseq[s].Srec; }
      Bseq[s].Cstate=aligned_alloc(64,ALIGN64(cs_nb));
      if(!bsr||!Bseq[s].Cstate){
        fprintf(stderr,"oom (batch state)\n");exit(1);
      }
      thp_hint(bsr,ALIGN64(sr_nb));
      thp_hint(Bseq[s].Cstate,ALIGN64(cs_nb));
      if(kv_uses_sink()){
        Bseq[s].Ksink=aligned_alloc(64,ALIGN64(kv_sink_bytes()));
        Bseq[s].Vsink=aligned_alloc(64,ALIGN64(kv_sink_bytes()));
        if(!Bseq[s].Ksink||!Bseq[s].Vsink){fprintf(stderr,"oom (batch kv sink)\n");exit(1);}
      }
    }
    return;
  }
  if(!spec_enabled) return;
  /* Blogits only exists when speculation or batching is enabled; SnapS/SnapC/Rpl_* lazy-allocate on first draft. */
  Blogits=aligned_alloc(64,ALIGN64((size_t)(Scfg_max_draft+1)*V*sizeof(float)));
  if(!Blogits){fprintf(stderr,"oom (blogits)\n");exit(1);}
  /* n-gram counted map: drafting aid when no trained drafter is loaded */
  if(spec_enabled&&!dflash_on){
    NGM.cap=NG_CAP;
    NGM.keys=malloc(sizeof(int)*NG_CAP*(size_t)Scfg_n_key);
    NGM.tok=malloc(sizeof(int)*NG_CAP);
    NGM.cnt=calloc(NG_CAP,sizeof(int));
    NGM.used=calloc(NG_CAP,1);
    if(!NGM.keys||!NGM.tok||!NGM.cnt||!NGM.used){fprintf(stderr,"oom\n");exit(1);}
  }
  if(dflash_on){
    size_t kv=(size_t)DL_KV;
    DTapSer=aligned_alloc(64,ALIGN64((size_t)DL_TAPN*H*4));
    DTapBlk=aligned_alloc(64,ALIGN64(B*DL_TAPN*H*4));
    Dctx  =aligned_alloc(64,ALIGN64((size_t)H*4));
    Dkc   =aligned_alloc(64,ALIGN64((size_t)DL_LAYERS*DL_WIN*kv*sizeof(uint16_t)));
    Dvc   =aligned_alloc(64,ALIGN64((size_t)DL_LAYERS*DL_WIN*kv*sizeof(uint16_t)));
    DRcos =aligned_alloc(64,ALIGN64((size_t)g_ctx*(DL_HD/2)*sizeof(float)));
    DRsin =aligned_alloc(64,ALIGN64((size_t)g_ctx*(DL_HD/2)*sizeof(float)));
    DRdone=calloc((size_t)g_ctx,1);
    Datt  =aligned_alloc(64,ALIGN64((size_t)(DL_WIN+DL_BLOCK)*sizeof(float)));
    Dhw   =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*H*4));
    Dln_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*H*4));
    Din_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*H*4));
    Doh_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*H*4));
    DdynA =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*1280*4));
    DdynM =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*1280*4));
    Dq_t  =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*DL_Q*4));
    Dao_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*DL_Q*4));
    Dkw_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*kv*4));
    Dvw_t =aligned_alloc(64,ALIGN64((size_t)DL_BLOCK*kv*4));
    Dg_t  =aligned_alloc(64,ALIGN64(DL_RANK*4));
    Dpred_r=aligned_alloc(64,ALIGN64(DL_RANK*4));
    Dsucc_rows=aligned_alloc(64,ALIGN64((size_t)DL_TOPK*DL_RANK*4));
    Dcand =malloc(sizeof(int)*(size_t)DL_BLOCK*DL_TOPK);
    if(!DTapSer||!DTapBlk||!Dctx||!Dkc||!Dvc||!DRcos||!DRsin||!DRdone||!Datt||
       !Dhw||!Dln_t||!Din_t||!Doh_t||!DdynA||!DdynM||!Dq_t||!Dao_t||!Dkw_t||
       !Dvw_t||!Dg_t||!Dpred_r||!Dsucc_rows||!Dcand){fprintf(stderr,"oom\n");exit(1);}
  }
}

/* Fresh sequence state: scrub the compacted recurrent GDN state and rewind the KV
   cursor. K/V need no scrub: every slot read at t<=pos_n was written this
   sequence (layer_full stores kv at pos before attending). */
static void reset_state(void) {
  memset(srec_active_ptr(), 0, srec_bytes());
  memset(Cstate, 0, (size_t)L_LIN * QKV_DIM * (CONV_K - 1) * sizeof(float));
  memset(Cpos, 0, sizeof Cpos);
  pos_n = 0;
  kv_n = 0;
  if(DeltaS_score && g_kv_budget>0) memset(DeltaS_score, 0, (size_t)(g_kv_budget+1)*sizeof(float));
  mtp_hpos = -1;   /* nextn stream restarts with the new prompt */
}

static void free_state(void) {
  for(int fi=0;fi<L_FULL;fi++)
    for(int ci=0;ci<KV_MAX_CHUNKS;ci++){
      free(Kchunk[fi][ci]); Kchunk[fi][ci]=NULL;
      free(Vchunk[fi][ci]); Vchunk[fi][ci]=NULL;
    }
  if(Bseq){
    for(int s=0;s<g_batch;s++){
      for(int fi=0;fi<L_FULL;fi++)
        for(int ci=0;ci<KV_MAX_CHUNKS;ci++){
          free(Bseq[s].Kchunk[fi][ci]); Bseq[s].Kchunk[fi][ci]=NULL;
          free(Bseq[s].Vchunk[fi][ci]); Bseq[s].Vchunk[fi][ci]=NULL;
        }
      if(s>0){
        free(Bseq[s].Srec); free(Bseq[s].Srec16); free(Bseq[s].SrecDamp);
        free(Bseq[s].Cstate);
        free(Bseq[s].Ksink); free(Bseq[s].Vsink);
      }
    }
    free(Bseq); Bseq=NULL;
  }
  free(Ksink); Ksink=NULL; free(Vsink); Vsink=NULL;
  free(DeltaS_score); DeltaS_score=NULL;
  free(logits); logits=NULL;
  free(Srec); Srec=NULL; free(Srec16); Srec16=NULL; free(SrecDamp); SrecDamp=NULL;
  free(Cstate); Cstate=NULL;
  free(Rope_cos); Rope_cos=NULL;
  free(Rope_sin); Rope_sin=NULL;
  free(Rope_done); Rope_done=NULL;
  free(NKc); NKc=NULL; free(NVc); NVc=NULL;
  free(NBcat); NBcat=NULL; free(NBh); NBh=NULL;
  free(NBxw); NBxw=NULL; free(NBln); NBln=NULL;
  free(NBkh); NBkh=NULL; free(NBvh); NBvh=NULL;
  free(BXres); BXres=NULL; free(Bxbn); Bxbn=NULL; free(Bxb2); Bxb2=NULL;
  free(B_arena); B_arena=NULL;
  free(Blogits); Blogits=NULL;
  free(SnapS); SnapS=NULL; free(SnapS16); SnapS16=NULL; free(SnapSDamp); SnapSDamp=NULL; free(SnapC); SnapC=NULL;
  free(Rpl_qkv); Rpl_qkv=NULL; free(Rpl_ab); Rpl_ab=NULL; free(Rpl_bb); Rpl_bb=NULL;
  free(NGM.keys); NGM.keys=NULL; free(NGM.tok); NGM.tok=NULL;
  free(NGM.cnt); NGM.cnt=NULL; free(NGM.used); NGM.used=NULL;
  free(DTapSer); DTapSer=NULL; free(DTapBlk); DTapBlk=NULL;
  free(Dctx); Dctx=NULL; free(Dkc); Dkc=NULL; free(Dvc); Dvc=NULL;
  free(DRcos); DRcos=NULL; free(DRsin); DRsin=NULL; free(DRdone); DRdone=NULL;
  free(Datt); Datt=NULL;
  free(Dhw); Dhw=NULL; free(Dln_t); Dln_t=NULL; free(Din_t); Din_t=NULL; free(Doh_t); Doh_t=NULL;
  free(DdynA); DdynA=NULL; free(DdynM); DdynM=NULL;
  free(Dq_t); Dq_t=NULL; free(Dao_t); Dao_t=NULL; free(Dkw_t); Dkw_t=NULL; free(Dvw_t); Dvw_t=NULL;
  free(Dg_t); Dg_t=NULL; free(Dpred_r); Dpred_r=NULL; free(Dsucc_rows); Dsucc_rows=NULL;
  free(Dcand); Dcand=NULL;
}


/* Strict range-checked parse of the speculation knobs. Unset = default;
   set-but-invalid exits with a named error like every other env knob. */
static void spec_config_init(void) {
  int v;
  if(env_int("CWEN_SPEC",&v)){
    if(v!=0&&v!=1){fprintf(stderr,"cwen: CWEN_SPEC must be 0 or 1\n");exit(1);}
    spec_enabled=v;
  }
  if(env_int("CWEN_SPEC_NGRAM_N",&v)){
    if(v<2||v>256){fprintf(stderr,"cwen: CWEN_SPEC_NGRAM_N must be in [2,256]\n");exit(1);}
    Scfg_n_key=v;
  }
  if(env_int("CWEN_SPEC_MAX_DRAFT",&v)){
    if(v<1||v>SPEC_BMAX-1){
      fprintf(stderr,"cwen: CWEN_SPEC_MAX_DRAFT must be in [1,%d]\n",SPEC_BMAX-1);exit(1);}
    Scfg_max_draft=v;
  }
  if(env_int("CWEN_SPEC_MIN_DRAFT",&v)){
    if(v<1||v>Scfg_max_draft){
      fprintf(stderr,"cwen: CWEN_SPEC_MIN_DRAFT must be in [1,%d]\n",Scfg_max_draft);exit(1);}
    Scfg_min_draft=v;
  }
  if(env_int("CWEN_SPEC_COOLDOWN",&v)){
    if(v<0||v>100000){fprintf(stderr,"cwen: CWEN_SPEC_COOLDOWN must be in [0,100000]\n");exit(1);}
    Scfg_cooldown=v;
  }
  /* validated here, not per request: a bad value must fail before the model
     load, and the server loop must not re-read env on every frame */
  env_bool("CWEN_SPEC_DEBUG",&Scfg_debug);
  {
    const char *ds=getenv("CWEN_DSPARK_MIN_SURV");
    if(ds&&ds[0]){
      char *end=NULL;
      float fv=strtof(ds,&end);
      if(end==ds||*end!='\0'||!isfinite(fv)||fv<0.0f||fv>1.0f){
        fprintf(stderr,"cwen: CWEN_DSPARK_MIN_SURV must be in [0,1]\n");exit(1);
      }
      Scfg_dspark_min_surv=fv;
    }
  }
  {
    int tv=0;
    if(env_int("CWEN_SPEC_TOPV",&tv)){
      if(tv!=0 && (tv<256 || tv>V)){
        fprintf(stderr,"cwen: CWEN_SPEC_TOPV must be 0 or in [256,%d]\n",V);exit(1);
      }
      Scfg_spec_topv=tv;
    }
  }
  if(Scfg_min_draft>Scfg_max_draft){
    fprintf(stderr,"cwen: CWEN_SPEC_MIN_DRAFT (%d) exceeds CWEN_SPEC_MAX_DRAFT (%d)\n",
            Scfg_min_draft,Scfg_max_draft);
    exit(1);
  }
}

/* ---- memory residency (cachelm learnings applied to a large model) ----
   Full 12.7 GiB never fits L3 (32 MiB CCD). "Keeping attention layers in
   cache" means keeping KV + activations hot while weights stream. What
   transfers from small-model L3-residency work: THP on large arenas before
   first touch, RLIMIT_MEMLOCK raise + hot-state-first mlock, NTA weights. */
static size_t mlock_region(const void *p, size_t len) {
  if(!p || !len) return 0;
  return mlock(p,len)==0 ? len : 0;
}
static void residency_init(void){
  struct rlimit rl;
  if(getrlimit(RLIMIT_MEMLOCK,&rl)==0 && rl.rlim_cur<rl.rlim_max){
    rl.rlim_cur=rl.rlim_max;
    (void)setrlimit(RLIMIT_MEMLOCK,&rl);
  }
  /* Lock hot decode state first before cold weight mmaps. */
  size_t cs_nb=(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float);
  size_t hot_locked=0;
  hot_locked+=mlock_region(srec_active_ptr(),srec_bytes());
  hot_locked+=mlock_region(Cstate,cs_nb);
  hot_locked+=mlock_region(Q8act,sizeof Q8act);
  hot_locked+=mlock_region(Q8k_act,sizeof Q8k_act);
  if(Bseq){
    for(int s=1;s<g_batch;s++){
      const void *bsr=(g_srec_mode==SREC_DAMP)?(const void*)Bseq[s].SrecDamp
                     :(g_srec_mode==SREC_F16) ?(const void*)Bseq[s].Srec16
                                              :(const void*)Bseq[s].Srec;
      hot_locked+=mlock_region(bsr,srec_bytes());
      hot_locked+=mlock_region(Bseq[s].Cstate,cs_nb);
    }
  }
  if(hot_locked)
    fprintf(stderr,"residency: locked hot state %zu MiB\n",hot_locked>>20);
  if(g_streaming) return; /* streaming mode intentionally evicts weight pages */
  if(Gmap&&Gmap_len){
    if(Rmap){
      /* CWENR replaced Q4_0 tensors: only lock live tensors still backed by Gmap
         instead of re-faulting and double-pinning ~13 GiB of dead Q4_0 pages. */
      size_t locked=0;
      for(int i=0;i<Ntens;i++){
        if(!Tens[i].data) continue;
        if(!ptr_in_map(Tens[i].data,Gmap,Gmap_len)) continue;
        if((Tens[i].type==T_Q4_0RS||Tens[i].type==T_Q4_0RSI)&&Tens[i].scales) continue;
        size_t nb=row_bytes(Tens[i].type,Tens[i].ne0)*(size_t)Tens[i].ne1;
        if(nb && mlock(Tens[i].data,nb)==0) locked+=nb;
      }
      fprintf(stderr,"residency: locked live gguf %zu MiB\n",locked>>20);
    } else {
      if(mlock(Gmap,Gmap_len))
        fprintf(stderr,"residency: mlock gguf failed (%s)\n",strerror(errno));
      else fprintf(stderr,"residency: locked gguf %zu MiB\n",Gmap_len>>20);
    }
  }
  if(Rmap&&Rmap_len){
    if(mlock(Rmap,Rmap_len))
      fprintf(stderr,"residency: mlock cwenr failed (%s)\n",strerror(errno));
  }
}

/* Discover physical cores (one thread per core, skipping SMT siblings) via
   Linux sysfs thread_siblings_list and format as OMP_PLACES "{c0},{c1},...". */
static int discover_phys_cores_places(char *buf, size_t bufsz) {
  long nconf=sysconf(_SC_NPROCESSORS_CONF);
  if(nconf<1) nconf=64;
  if(nconf>256) nconf=256;
  size_t pos=0;
  int nphys=0;
  for(int cpu=0;cpu<(int)nconf;cpu++){
    char path[96], line[128];
    snprintf(path,sizeof path,"/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",cpu);
    FILE *f=fopen(path,"r");
    if(!f) continue;
    int ok=(fgets(line,sizeof line,f)!=NULL);
    fclose(f);
    if(!ok) continue;
    char *end=NULL;
    long first=strtol(line,&end,10);
    if(end==line || first!=cpu) continue;
    int w=snprintf(buf+pos,bufsz-pos,nphys?",{%d}":"{%d}",cpu);
    if(w<0 || (size_t)w>=bufsz-pos) break;
    pos+=(size_t)w;
    nphys++;
  }
  return nphys;
}

/* Apply GA-evolved OpenMP defaults unless the environment already sets them.
   libgomp parses its ICVs in a shared-library constructor that runs before
   main(), so setenv() from inside the process never reaches them (probe:
   OMP_PROC_BIND set in-main still reads back omp_proc_bind_false). When any
   knob is missing, export the tuned defaults plus the CWEN_OMPREEXEC marker
   and re-exec once; the second pass starts with a complete environment.
   Runs before load_model, so nothing expensive is redone. */
/* CWEN_CTX runtime cap + CWEN_ROPE_YARN + CWEN_KV_F32/CWEN_KV_Q8/CWEN_KV_PQ4 + CWEN_SREC_F16 + CWEN_STREAM + CWEN_BATCH;
   fail fast here so allocation sizes and every sequence bound agree from the start. */
static void rope_env_init(void) {
  int v, kv_f32=0, kv_q8=0, kv_pq4=0, srec_f16=0, srec_damp=0;
  if(env_int("CWEN_CTX",&v)){
    if(v<64||v>MAX_SEQ){
      fprintf(stderr,"cwen: CWEN_CTX must be in [64,%d]\n",MAX_SEQ);exit(1);}
    g_ctx=v;
  }
  env_bool("CWEN_KV_F32",&kv_f32);
  env_bool("CWEN_KV_Q8",&kv_q8);
  env_bool("CWEN_KV_PQ4",&kv_pq4);
  if(kv_f32+kv_q8+kv_pq4>1){
    fprintf(stderr,"cwen: CWEN_KV_F32, CWEN_KV_Q8, and CWEN_KV_PQ4 are mutually exclusive\n");exit(1);
  }
  g_kv_mode=kv_f32?KV_F32:(kv_q8?KV_Q8:(kv_pq4?KV_PQ4:KV_F16));
  env_bool("CWEN_SREC_F16",&srec_f16);
  env_bool("CWEN_SREC_DAMP",&srec_damp);
  if(srec_f16+srec_damp>1){
    fprintf(stderr,"cwen: CWEN_SREC_F16 and CWEN_SREC_DAMP are mutually exclusive\n");exit(1);
  }
  g_srec_mode=srec_damp?SREC_DAMP:(srec_f16?SREC_F16:SREC_F32);
  if(env_int("CWEN_KV_BUDGET",&v)){
    if(v<16||v>=g_ctx){
      fprintf(stderr,"cwen: CWEN_KV_BUDGET must be in [16,%d)\n",g_ctx);exit(1);}
    g_kv_budget=v;
  }
  env_bool("CWEN_PREFIX_CACHE",&g_prefix_cache);
  if(env_int("CWEN_STREAM",&v)){
    if(v!=0&&v!=1){fprintf(stderr,"cwen: CWEN_STREAM must be 0 or 1\n");exit(1);}
    g_stream_mode=v;
  }
  if(env_int("CWEN_BATCH",&v)){
    if(v<1||v>BATCH_MAX){
      fprintf(stderr,"cwen: CWEN_BATCH must be in [1,%d]\n",BATCH_MAX);exit(1);}
    g_batch=v;
  }
  const char *y=getenv("CWEN_ROPE_YARN");
  if(y&&y[0]){
    double vals[4]={0,0,32,1};
    int slot=0;
    const char *c=y;
    while(*c&&slot<4){
      char *end; double d=strtod(c,&end);
      if(end==c){fprintf(stderr,"cwen: CWEN_ROPE_YARN parse error at '%s'\n",c);exit(1);}
      vals[slot++]=d; c=end;
      while(*c==','||*c==' ') c++;
    }
    if(slot<2){fprintf(stderr,"cwen: CWEN_ROPE_YARN needs orig_max,factor\n");exit(1);}
    Yarn_orig_max=vals[0]; Yarn_factor=vals[1];
    if(slot>=3) Yarn_beta_fast=vals[2];
    if(slot>=4) Yarn_beta_slow=vals[3];
    if(Yarn_orig_max<1024||Yarn_factor<=1.0||Yarn_beta_fast<=0||Yarn_beta_slow<=0){
      fprintf(stderr,"cwen: CWEN_ROPE_YARN values out of range\n");exit(1);}
    g_yarn_on=1;
  }
  const char *kv_str=g_kv_mode==KV_F32?"f32":(g_kv_mode==KV_Q8?"q8_0(sink4)":(g_kv_mode==KV_PQ4?"pq4(k=q8,v=pq4/f16b,sink4)":"f16"));
  const char *sr_str=g_srec_mode==SREC_DAMP?", srec=damp(16f16+112q8)":(g_srec_mode==SREC_F16?", srec=f16":"");
  fprintf(stderr,"ctx: %d%s (kv=%s%s",g_ctx,g_yarn_on?" (yaRN)":"",kv_str,sr_str);
  if(g_kv_budget) fprintf(stderr,", deltas_budget=%d",g_kv_budget);
  if(g_prefix_cache) fprintf(stderr,", prefix_cache=1");
  fprintf(stderr,")\n");
}

static void cwen_omp_init(int argc,char **argv){
  (void)argc; /* argv is used by the re-exec below */
#ifdef _OPENMP
#ifndef CWEN_FUZZ_LOADER
  if(!getenv("CWEN_OMPREEXEC")
     &&(!getenv("OMP_WAIT_POLICY")||!getenv("GOMP_SPINCOUNT")
        ||!getenv("OMP_PROC_BIND")||!getenv("OMP_PLACES"))){
    char exe[4096];
    ssize_t n=readlink("/proc/self/exe",exe,sizeof exe-1);
    if(n>0){
      exe[n]=0;
      if(!getenv("OMP_WAIT_POLICY")) setenv("OMP_WAIT_POLICY","passive",0);
      if(!getenv("GOMP_SPINCOUNT")) setenv("GOMP_SPINCOUNT","100",0);
      /* Pin threads to physical cores (avoiding SMT sibling contention). */
      if(!getenv("OMP_PROC_BIND")) setenv("OMP_PROC_BIND","close",0);
      if(!getenv("OMP_PLACES")){
        int pin_cores=CWEN_IDEA_CCD;
        env_bool("CWEN_IDEA_CCD",&pin_cores);
        env_bool("CWEN_PIN_CORES",&pin_cores);
        char places[1024];
        if(pin_cores && discover_phys_cores_places(places,sizeof places)>0)
          setenv("OMP_PLACES",places,0);
        else
          setenv("OMP_PLACES","cores",0);
      }
      setenv("CWEN_OMPREEXEC","1",1);
      fprintf(stderr,"omp: re-exec with tuned OMP env\n");
      execv(exe,argv);
      perror("omp: execv"); /* keep going with the in-process defaults */
    }
  }
#endif
  /* BEFORE any other OMP call: passive wait stops worker spin during serial
     GDN/rmsnorm. Flamecharts showed ~8-17% in libgomp wait while one core
     runs serial; the env knobs above only take effect via the re-exec. */
  omp_set_dynamic(0);
  /* Thread count precedence: OMP_NUM_THREADS (any libgomp form: int, AUTO,
     "n,m" lists; applied by libgomp before main) > CWEN_OMP_THREADS env
     > compiled CWEN_OMP_THREADS (cwen_tune.h) > generic half-core cap. */
  int nproc=omp_get_num_procs();
  const char *omp_nt=getenv("OMP_NUM_THREADS");
  if(!(omp_nt&&omp_nt[0])){
    int nt;
    if(env_int("CWEN_OMP_THREADS",&nt)){
      if(nt<1){fprintf(stderr,"cwen: CWEN_OMP_THREADS must be >=1\n");exit(1);}
    }else{
      nt=CWEN_OMP_THREADS>0?CWEN_OMP_THREADS:nproc>16?16:(nproc>1?nproc/2:1);
      if(nt>nproc) nt=nproc;
    }
    omp_set_num_threads(nt);
  }
  fprintf(stderr,"omp: %d threads\n",omp_get_max_threads());
#endif
  env_bool("CWEN_FAST_INT8",&g_fast_int8);
  env_bool("CWEN_DYNAMIC_INT8",&g_dynamic_int8);
  if(g_dynamic_int8) g_fast_int8=1;
  {
    const char *sp=getenv("CWEN_ACT_SPARSITY");
    if(sp&&sp[0]){
      char *end=NULL;
      float fv=strtof(sp,&end);
      if(end==sp||*end!='\0'||!isfinite(fv)||fv<0.0f){
        fprintf(stderr,"cwen: CWEN_ACT_SPARSITY must be >= 0\n");exit(1);
      }
      g_act_sparse_thresh=fv;
    }
  }
  if(g_fast_int8){
    if(g_dynamic_int8)
      fprintf(stderr,"dot: dynamic int8 (Q8_0 act on Q4_0/Q4_1, exact FP32 on Q5_K/Q6_K)\n");
    else if(g_act_sparse_thresh>0.0f)
      fprintf(stderr,"dot: fast int8 (Q8_0 act, act_sparsity=%.4g)\n",(double)g_act_sparse_thresh);
    else
      fprintf(stderr,"dot: fast int8 (Q8_0 act)\n");
  }
}

/* ---- request-frame parser (shared: server frontend + loader fuzzer) ----
   Request frames: <u32 n_prompt><u32 n_gen><n_prompt * i32>, little-endian.
   0xffffffff in a header word is the reserved EOF sentinel and closes the
   stream. Kept out of the frontend #if chain so the fuzzer can drive it with
   a stubbed executor; bench builds silence -Wunused-function already. */

/* strict u32 from f; 0xffffffff marks EOF (also an invalid frame size) */
static uint32_t rd_u32f(FILE *f) {
  uint32_t v = 0;
  if (fread(&v,4,1,f)!=1) return 0xffffffffu;
  return v;
}

/* Consume a rejected frame's declared payload so the stream stays aligned for
   the next header; skipping it would parse prompt bytes as a frame header.
   glibc consumes fully-read items even when fread then falls short, so a
   truncated drain leaves the cursor at EOF either way: the next header read
   fails and the caller closes. */
static void drain_u32f(FILE *f, uint64_t n) {
  uint32_t buf[1024];
  while (n) {
    uint32_t take = n > 1024 ? 1024 : (uint32_t)n;
    if (fread(buf,4,take,f) != take) return; /* EOF mid-frame: caller sees it */
    n -= take;
  }
}

/* index of the first out-of-range token id, or -1 */
static int first_bad_token(const int *t, uint32_t n) {
  for (uint32_t i = 0; i < n; i++)
    if (t[i] < 0 || t[i] >= V) return (int)i;
  return -1;
}

/* Parse one request frame from in. Returns 1 with counts stored and tokens
   filled for a valid frame, 0 for a rejected frame (declared payload drained
   so the next header stays aligned), -1 on end-of-stream (truncated header or
   payload). Never executes: generation stays with the caller so the fuzzer
   can stub it and observe framing decisions in isolation. */
static int server_read_frame(FILE *in, int *tokens,
                             uint32_t *np_p, uint32_t *ng_p) {
  uint32_t n_prompt=rd_u32f(in);
  uint32_t n_gen=rd_u32f(in); /* past EOF both fail; one close path suffices */
  if(n_prompt==0xffffffffu||n_gen==0xffffffffu) return -1; /* EOF */
  if(!n_prompt||n_prompt>(unsigned)g_ctx||!n_gen||n_gen>(unsigned)g_ctx){
    fprintf(stderr,"cwen server: bad frame %u %u\n",n_prompt,n_gen);
    drain_u32f(in,n_prompt);
    return 0;
  }
  if(fread(tokens,4,n_prompt,in)!=n_prompt) return -1; /* EOF mid-payload */
  int bad=first_bad_token(tokens,n_prompt);
  if(bad>=0){
    fprintf(stderr,"cwen server: token %d out of range [0,%d)\n",tokens[bad],V);
    return 0;
  }
  *np_p=n_prompt; *ng_p=n_gen;
  return 1;
}

#ifdef CWEN_BENCH_Q4_GEMV
/* usage: bench_q4_gemv [MODEL] [GOLDEN_DIR] [ITERS]
   golden/dir has meta.json {name,ne0,ne1}, x.bin, y_ref.bin; writes y_c.bin
   The PASS/FAIL summary line format is parsed by tools/idea_bench.py,
   tools/ga_evolve.py, tools/median_bench.py, tools/test_*.sh: keep it. */
static void bench_usage(FILE *out) {
  fprintf(out,
    "usage: bench_q4_gemv [MODEL] [GOLDEN_DIR] [ITERS]\n"
    "Run one gemv kernel over a golden vector dir and compare against y_ref.\n"
    "\n"
    "Arguments:\n"
    "  MODEL       GGUF model path (default: model/Qwen3.8-27B-Q4_0.gguf)\n"
    "  GOLDEN_DIR  golden/<tensor>/ with meta.json, x.bin, y_ref.bin\n"
    "              (default: golden/blk_0_ffn_down_weight)\n"
    "  ITERS       timed iterations, >=1 (default: 3)\n"
    "\n"
    "Writes y_c.bin into GOLDEN_DIR; prints 'PASS|FAIL ... ms/iter' on stdout.\n"
    "Exits 0 on PASS, 1 on FAIL or error.\n");
}

static int read_meta_name(const char *dir, char *name, int *ne0, int *ne1) {
  char path[512]; snprintf(path,sizeof path,"%s/meta.json",dir);
  FILE *f=fopen(path,"r"); if(!f) return -1;
  char buf[4096]; size_t n=fread(buf,1,sizeof buf-1,f); fclose(f); buf[n]=0;
  const char *p=strstr(buf,"\"name\""); if(!p) return -1;
  p=strchr(p,':'); if(!p) return -1; p=strchr(p,'"'); if(!p) return -1; p++;
  const char *e=strchr(p,'"'); if(!e) return -1;
  int len=(int)(e-p); if(len>95) len=95; memcpy(name,p,len); name[len]=0;
  p=strstr(buf,"\"ne0\""); if(!p) return -1; p=strchr(p,':'); if(!p) return -1; *ne0=atoi(p+1);
  p=strstr(buf,"\"ne1\""); if(!p) return -1; p=strchr(p,':'); if(!p) return -1; *ne1=atoi(p+1);
  return 0;
}

/* Fixture preflight for bench_q4_gemv: page-in of the model is tens of
   seconds, so a missing or truncated golden file must fail here, in ms,
   with the path named, not after load_model. */
static void golden_preflight(const char *dir,int ne0,int ne1){
  static const char *fn[]={"x.bin","y_ref.bin"};
  const size_t want[2]={(size_t)ne0*4,(size_t)ne1*4};
  for(int i=0;i<2;i++){
    char path[512]; snprintf(path,sizeof path,"%s/%s",dir,fn[i]);
    struct stat st;
    if(stat(path,&st)||!S_ISREG(st.st_mode)){
      fprintf(stderr,"bench_q4_gemv: missing %s (generate goldens with 'make golden')\n",path);
      exit(1);
    }
    if((size_t)st.st_size<want[i]){
      fprintf(stderr,"bench_q4_gemv: %s: %lld bytes, need %zu (stale dump? re-run 'make golden')\n",
              path,(long long)st.st_size,want[i]);
      exit(1);
    }
  }
}
int main(int argc, char **argv) {
  if(argc>4){fprintf(stderr,"bench_q4_gemv: too many arguments (got %d, max 3)\n\n",argc-1);bench_usage(stderr);return 2;}
  /* same contract as ./run: -h/--help wins wherever it appears */
  for(int i=1;i<argc;i++)
    if(argv[i][0]=='-'&&argv[i][1]){
      if(!strcmp(argv[i],"-h")||!strcmp(argv[i],"--help")){bench_usage(stdout);return 0;}
      fprintf(stderr,"bench_q4_gemv: unknown option '%s'\n\n",argv[i]);bench_usage(stderr);return 2;
    }
  const char *model=argc>1?argv[1]:"model/Qwen3.8-27B-Q4_0.gguf";
  const char *gdir=argc>2?argv[2]:"golden/blk_0_ffn_down_weight";
  int iters=argc>3?arg_int_range(argv[3],1,INT_MAX,"bench_q4_gemv: ","ITERS"):3;
  cwen_omp_init(argc,argv);
  /* Cheap checks first: never pay the model load to learn the golden path
     is bad (fresh clones hit this before 'make golden'). */
  char name[96]; int ne0,ne1;
  if(read_meta_name(gdir,name,&ne0,&ne1)){
    fprintf(stderr,"bench_q4_gemv: cannot read %s/meta.json (generate goldens with 'make golden')\n",gdir);
    return 1;
  }
  golden_preflight(gdir,ne0,ne1);
  load_model(model);
  FILE *f;
  Tensor *t=find_tensor(name);
  if(!t){fprintf(stderr,"bench_q4_gemv: tensor '%s' not found in %s\n",name,model);return 1;}
  if(t->ne0!=ne0||t->ne1!=ne1){
    fprintf(stderr,"bench_q4_gemv: shape mismatch for %s: model (%d,%d), meta (%d,%d)\n",
            name,t->ne0,t->ne1,ne0,ne1);
    return 1;
  }
  float *xin=aligned_alloc(64,(size_t)ne0*4);
  float *yout=aligned_alloc(64,(size_t)ne1*4);
  float *yref=aligned_alloc(64,(size_t)ne1*4);
  if(!xin||!yout||!yref){fprintf(stderr,"oom\n");return 1;}
  char path[512];
  snprintf(path,sizeof path,"%s/x.bin",gdir);
  f=fopen(path,"rb");
  if(!f){perror(path);return 1;}
  if(fread(xin,4,ne0,f)!=(size_t)ne0){fprintf(stderr,"%s: short read\n",path);fclose(f);return 1;}
  fclose(f);
  snprintf(path,sizeof path,"%s/y_ref.bin",gdir);
  f=fopen(path,"rb");
  if(!f){perror(path);return 1;}
  if(fread(yref,4,ne1,f)!=(size_t)ne1){fprintf(stderr,"%s: short read\n",path);fclose(f);return 1;}
  fclose(f);
  /* warmup */
  gemv(t,xin,yout);
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  for(int i=0;i<iters;i++) gemv(t,xin,yout);
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double ms=((t1.tv_sec-t0.tv_sec)*1e3)+((t1.tv_nsec-t0.tv_nsec)*1e-6);
  float ma=0,mr=0; int bi=0;
  for(int i=0;i<ne1;i++){
    float d=fabsf(yout[i]-yref[i]);
    if(d>ma){ma=d;bi=i;}
    float r=d/fmaxf(fmaxf(fabsf(yout[i]),fabsf(yref[i])),1e-8f);
    if(r>mr) mr=r;
  }
  snprintf(path,sizeof path,"%s/y_c.bin",gdir);
  f=fopen(path,"wb");
  if(!f){perror(path);return 1;}
  int wbad=fwrite(yout,4,ne1,f)!=(size_t)ne1;
  wbad|=fclose(f)!=0; /* close even after a short write: never strand the fd */
  if(wbad){fprintf(stderr,"%s: write failed\n",path);return 1;}
  int ok=ma<=1e-4f || (ma<=5e-3f && mr<=2e-2f); /* abs primary; rel soft near 0 */
  printf("%s %s  max_abs=%.6g@%d max_rel=%.6g  %.3f ms/iter (n=%d)\n",
         ok?"PASS":"FAIL", name, (double)ma, bi, (double)mr, ms/iters, iters);
  return ok?0:1;
}
#elif defined(CWEN_BENCH_SPEC)
/* usage: bench_spec [MODEL] [ITERS] [BLOCK_B|-1]
   Microbenchmarks for the block-speculation machinery. One PASS line per
   section; exit 0 iff all pass.
     GEMVB <tensor> B=<b>  batched gemv ms/iter + effective weight GB/s,
                           output checked against B separate gemv calls,
                           abs tolerance 1e-4 (stated, never "exact": the
                           batched kernels reduce in a different order)
     SNAP                  GDN snapshot save+load pair (rollback cost)
     BLOCK B=<b>           reset+prefill-subtracted cost of one verify block
                           vs B serial forwards (the speculation break-even) */
static void bench_spec_usage(FILE *out) {
  fprintf(out,
    "usage: bench_spec [MODEL] [ITERS] [BLOCK_B|-1]\n"
    "Microbench gemvb scaling, GDN snapshot rollback, and verify-block cost.\n"
    "\n"
    "Arguments:\n"
    "  MODEL       GGUF model path (default: model/Qwen3.8-27B-Q4_0.gguf)\n"
    "  ITERS       timed iterations per point, >=1 (default: 2)\n"
    "  BLOCK_B     only this block width; 0 means all, -1 skips the block sweep\n");
}
static uint32_t bench_lcg(uint32_t *s){ *s=*s*1664525u+1013904223u; return *s>>8; }
static void bench_fill(float *v,int n,uint32_t *s){
  for(int i=0;i<n;i++) v[i]=((int)(bench_lcg(s)%4096)-2048)*(1.f/512.f);
}
static double bench_now(void){
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  return ts.tv_sec+ts.tv_nsec*1e-9;
}
static void bench_prefill(const int *pre,int P){
  pos_n=0;
  for(int i=0;i<P;i++){
    forward_ex(pre[i], i+1==P);
    if(i+1<P) pos_n++;
  }
}
int main(int argc,char **argv) {
  if(argc>4){fprintf(stderr,"bench_spec: too many arguments\n\n");bench_spec_usage(stderr);return 2;}
  /* same contract as ./run: -h/--help wins wherever it appears; any other
     option-shaped argument is a usage error, not a model path */
  for(int i=1;i<argc;i++)
    if(argv[i][0]=='-'&&argv[i][1] && !(i==3 && !strcmp(argv[i],"-1"))){
      if(!strcmp(argv[i],"-h")||!strcmp(argv[i],"--help")){bench_spec_usage(stdout);return 0;}
      fprintf(stderr,"bench_spec: unknown option '%s'\n\n",argv[i]);
      bench_spec_usage(stderr);return 2;
    }
  const char *model=argc>1?argv[1]:"model/Qwen3.8-27B-Q4_0.gguf";
  int iters=argc>2?arg_int_range(argv[2],1,INT_MAX,"bench_spec: ","ITERS"):2;
  int block_b=argc>3?arg_int_range(argv[3],-1,16,"bench_spec: ","BLOCK_B"):0;
  if(block_b==1){fprintf(stderr,"bench_spec: BLOCK_B must be -1, 0, or 2..16\n");return 1;}
  cwen_omp_init(argc,argv);
  rope_env_init();
  spec_enabled=1; /* alloc_state must map the block scratch + snapshots */
  load_model(model);
  if(g_residency) residency_init();
  alloc_state();
  static const char *names[]={"blk.0.attn_qkv.weight","blk.0.ffn_gate.weight",
                              "blk.0.ffn_down.weight","blk.0.ssm_out.weight",
                              "output.weight"};
  /* every B the bcol kernels serve, including the odd sizes; B=1 is the
     per-column control. Bs_wide completes B=9..16 for native Q6_K and
     CWENR v5 Q6_KRS against independent per-column references. */
  const int Bs[]={1,2,3,4,5,6,7,8};
  const int Bs_wide[]={9,10,11,12,13,14,15,16};
  const int block_Bs[]={2,4,8,9};
  int fails=0;
  /* --- GEMVB scaling + correctness vs B separate gemv calls ---
     The numerical contract is a stated absolute tolerance, not exact equality:
     gemvb reduces each row in a different f32 order than B independent gemv
     calls. Q5_KR2 needs 2e-4 because its independent gemv uses the vectorized
     sy reduction while the per-column path accumulates in scalar order. */
  printf("GEMVB tolerance: max |gemvb(B) - B independent gemv| <= 1e-4 abs"
         " (2e-4 for Q5_KR2 scalar/vector reduction order)\n");
  for(size_t ni=0;ni<sizeof names/sizeof*names;ni++){
    Tensor *t=find_tensor(names[ni]);
    if(!t){fprintf(stderr,"bench_spec: tensor '%s' not found\n",names[ni]);return 1;}
    int K=t->ne0,M=t->ne1,Bmax=16;
    float *x=aligned_alloc(64,(size_t)K*Bmax*4); /* Bmax activation columns */
    float *Y =aligned_alloc(64,(size_t)M*Bmax*4);
    float *Yr=aligned_alloc(64,(size_t)M*Bmax*4);
    if(!x||!Y||!Yr){fprintf(stderr,"oom\n");return 1;}
    uint32_t seed=0xc0ffeeu+(uint32_t)ni;
    bench_fill(x,K*Bmax,&seed);
    size_t wbytes=row_bytes(t->type,K)*(size_t)M;
    int nB=(int)(sizeof Bs/sizeof*Bs);
    int nwide=(t->type==T_Q6_K || t->type==T_Q6_KRS)?(int)(sizeof Bs_wide/sizeof*Bs_wide):0;
    for(int bi=0;bi<nB+nwide;bi++){
      int b=bi<nB?Bs[bi]:Bs_wide[bi-nB];
      memset(Y,0,(size_t)M*b*4); memset(Yr,0,(size_t)M*b*4);
      for(int bb=0;bb<b;bb++) gemv(t,x+(size_t)bb*K,Yr+(size_t)bb*M);
      gemvb(t,x,K,Y,M,b);
      float ma=0;
      for(size_t i=0;i<(size_t)M*b;i++){float d=fabsf(Y[i]-Yr[i]);if(d>ma)ma=d;}
      float tol=t->type==T_Q5_KR2?2e-4f:1e-4f;
      if(ma>tol){
        printf("FAIL GEMVB %s B=%d max_abs=%.6g tol_abs=%.6g\n",names[ni],b,(double)ma,(double)tol);
        fails++; continue;
      }
      double t0=bench_now();
      for(int it=0;it<iters;it++) gemvb(t,x,K,Y,M,b);
      double el=bench_now()-t0; /* one sample feeds both ms and GB/s */
      double ms=el*1e3/(double)iters;
      double gbps=wbytes*(double)iters/el*1e-9;
      printf("PASS GEMVB %-16s B=%d %9.3f ms/iter %8.1f GB/s(w)\n",
             names[ni],b,ms,gbps);
      fflush(stdout);
    }
    free(x);free(Y);free(Yr);
  }
  /* --- snapshot pair --- */
  {
    int R=iters*8;
    ensure_spec_snap();
    double t0=bench_now();
    for(int i=0;i<R;i++){ snap_save(); snap_load(); }
    double ms=(bench_now()-t0)*1e3/(double)R;
    printf("%s SNAP pair %.3f ms (Srec+Cstate rollback)\n","PASS",ms);
  }
  /* --- verify-block sweep vs serial forwards ---
     Anchor state once (reset+prefill), then time R repeats of the block or
     the serial equivalent in place; pos_n grows by b per repeat, bounded
     well below MAX_SEQ, so both arms see the same growing-context regime.
     No baseline subtraction: under machine load it produced noise larger
     than the signal. */
  if(block_b>=0){
    uint32_t s=0x5eed1234u;
    enum { P=32 };
    int pre[P+SPEC_BMAX];
    for(int i=0;i<P+SPEC_BMAX;i++) pre[i]=(int)(bench_lcg(&s)%V);
    int fails_b=0;
    int R=iters*2; if(R<4) R=4;
    /* B=1 is not a block regime: the driver takes the serial step when no
       drafts were proposed, so sweep starts at 2. Arms alternate rep-by-rep
       (sequential phases tracked machine drift, not code) and keep min-of-R:
       shared-box preemption inflates means. */
    int block_count=block_b>0?1:(int)(sizeof block_Bs/sizeof*block_Bs);
    for(int bi=0;bi<block_count;bi++){
      int b=block_b>0?block_b:block_Bs[bi];
      reset_state(); bench_prefill(pre,P);
      double blkms=1e30,serms=1e30;
      for(int r=0;r<R;r++){
        /* both arms advance pos_n by b per rep: re-anchor before the block
           would run past MAX_SEQ (forward_block asserts the bound), so any
           ITERS stays inside the documented [1,INT_MAX] domain */
        if(pos_n+2*b+2>=g_ctx){ reset_state(); bench_prefill(pre,P); }
        double t0=bench_now();
        forward_block(pre+P,b,b);
        double dt=(bench_now()-t0)*1e3;
        if(dt<blkms) blkms=dt;
        t0=bench_now();
        for(int i=0;i<b;i++){ pos_n++; forward_ex(pre[P+i],1); }
        dt=(bench_now()-t0)*1e3;
        if(dt<serms) serms=dt;
      }
      int ok=blkms<=serms*1.05;   /* batching must not lose to serial */
      printf("%s BLOCK B=%d serial %8.1f ms  block %8.1f ms  x%.2f\n",
             ok?"PASS":"FAIL",b,serms,blkms,serms/(blkms>0?blkms:1e-9));
      fflush(stdout);
      if(!ok) fails_b++;
    }
    fails+=fails_b;
  }
  return fails?1:0;
}
#else
/* Production frontends (CLI decode path, persistent frame server) share the
   n-gram cache below; the fuzz build compiles that block too so
   tools/fuzz_loader.c can drive ng_load/ng_save across the persistence
   boundary, and stubs everything else out behind its own main. */
#ifndef CWEN_FUZZ_LOADER
/* ---- persistent decode server ----
    Binary frames on stdin: <u32 n_prompt><u32 n_gen><n_prompt * i32>.
    Binary reply on stdout: <u32 n_out><n_out * i32>. Little-endian, host = x86. */


/* Generated-token sinks: the server appends to its reply buffer, the CLI
   prints streaming style. One prefill+decode loop serves both frontends. */
typedef void (*tok_emit)(int token,int idx,void *ud);
typedef struct { int *out; int n; } tok_sink;
static void sink_store(int token,int idx,void *ud){
  (void)idx;
  tok_sink *s=ud;
  s->out[s->n++]=token;
}
static void sink_print(int token,int idx,void *ud){
  (void)ud; /* separator goes before each token; main closes the line, so an
               early context-cap stop cannot strand a trailing space */
  printf(idx?" %d":"%d",token);
  fflush(stdout);
}
#endif /* !CWEN_FUZZ_LOADER */

/* ---- n-gram drafter (prompt-lookup) ----
   Find the most recent earlier occurrence of the trailing key and propose the
   tokens that followed it. O(history) scan; history is <= 2*MAX_SEQ ints.
   Contract: propose up to max_draft confirmed-plausible ids from history. A
   trained DFlash2 drafter replaces this function without touching the
   verify machinery. */
static int ngram_draft(const int *h,int hn,int *out,int n_key,int max_d){
  if(hn<=n_key||max_d<=0) return 0;
  const int *tail=h+hn-n_key;
  /* most recent match wins ties, but an older match with a longer run of
     following tokens drafts more: keep scanning for the best continuation */
  int best=0;
  for(int j=hn-n_key-1;j>=0&&best<max_d;j--){
    if(memcmp(h+j,tail,(size_t)n_key*sizeof(int))) continue;
    int avail=hn-(j+n_key);
    if(avail>best){
      int n=avail<max_d?avail:max_d;
      memcpy(out,h+j+n_key,(size_t)n*sizeof(int));
      best=n;
    }
  }
  return best;
}


static uint64_t ng_hash(const int *k,int n){
  uint64_t h=1469598103934665603ull;
  for(int i=0;i<n;i++){
    h^=(uint64_t)(uint32_t)k[i];
    h*=1099511628211ull;
    h^=h>>29;
  }
  return h;
}
/* returns entry index or -1; *slot_out receives insertion point when absent */
static size_t ng_find(const int *key,int *found){
  uint64_t h=ng_hash(key,Scfg_n_key);
  size_t i=(size_t)h&(NGM.cap-1);
  for(size_t p=0;p<NGM.cap;p++,i=(i+1)&(NGM.cap-1)){
    if(!NGM.used[i]){ if(found)*found=0; return i; }
    if(!memcmp(NGM.keys+(size_t)i*Scfg_n_key,key,(size_t)Scfg_n_key*sizeof(int))){
      if(found)*found=1;
      return i;
    }
  }
  if(found)*found=0;
  return NGM.cap; /* full */
}
static void ng_evict_one(void); /* LFU eviction, defined below ng_update_key */
/* hits>1 is the cache-restore path (ng_load): persisted counts re-enter the
   map so LFU eviction keeps cross-run frequency information. Merges saturate
   at INT_MAX instead of wrapping. */
static void ng_update_key_n(const int *key,int tok,int hits){
  int found;
  size_t i=ng_find(key,&found);
  if(found){
    NGM.cnt[i]=hits<INT_MAX-NGM.cnt[i]?NGM.cnt[i]+hits:INT_MAX;
    NGM.tok[i]=tok;
    return;
  }
  if(i==NGM.cap){                 /* full: evict least-hit, keep learning */
    ng_evict_one();
    i=ng_find(key,&found);
  }
  memcpy(NGM.keys+(size_t)i*Scfg_n_key,key,(size_t)Scfg_n_key*sizeof(int));
  NGM.tok[i]=tok; NGM.cnt[i]=hits; NGM.used[i]=1; NGM.used_n++;
}
static void ng_update_key(const int *key,int tok){ ng_update_key_n(key,tok,1); }
/* Table at cap and a fresh key wants in: drop one least-hit entry (llama.cpp
   ngram-cache eviction) instead of freezing the key set forever. Equal-count
   ties rotate through the table (NG_evict_hand) so victims spread instead of
   hammering one corner. Backward shift after the removal keeps linear-probe
   chains intact: a successor moves into the hole iff its home is not
   cyclically inside (hole, slot]. */
static size_t NG_evict_hand;
static void ng_evict_one(void){
  int mn=INT_MAX;
  for(size_t s=0;s<NGM.cap;s++)
    if(NGM.used[s]&&NGM.cnt[s]<mn) mn=NGM.cnt[s];
  size_t victim=NGM.cap;
  for(size_t k=0;k<NGM.cap&&victim==NGM.cap;k++){
    size_t s=(NG_evict_hand+k)&(NGM.cap-1);
    if(NGM.used[s]&&NGM.cnt[s]==mn) victim=s;
  }
  NG_evict_hand=(victim+1)&(NGM.cap-1);
  size_t hole=victim;
  for(size_t step=1;step<NGM.cap;step++){
    size_t j=(victim+step)&(NGM.cap-1);
    if(!NGM.used[j]) break;
    size_t home=(size_t)ng_hash(NGM.keys+(size_t)j*Scfg_n_key,Scfg_n_key)
               &(NGM.cap-1);
    size_t dh=(home-hole)&(NGM.cap-1), dj=(j-hole)&(NGM.cap-1);
    if(dh==0||dh>dj){
      memcpy(NGM.keys+(size_t)hole*Scfg_n_key,
             NGM.keys+(size_t)j*Scfg_n_key,(size_t)Scfg_n_key*sizeof(int));
      NGM.tok[hole]=NGM.tok[j]; NGM.cnt[hole]=NGM.cnt[j];
      NGM.used[hole]=1; NGM.used[j]=0;
      hole=j;
    }
  }
  NGM.used_n--;
}
/* fold hist[a..b) positions: every position p with p>=NKEY contributes
   key=hist[p-NKEY..p), tok=hist[p] */
static void ng_update_range(const int *h,int a,int b){
  if(!NGM.keys||Scfg_n_key<1) return;
  for(int p=a;p<b;p++){
    if(p-Scfg_n_key<0) continue;
    ng_update_key(h+p-Scfg_n_key,h[p]);
  }
}
/* chained proposals: tail lookup gives one token, shift, repeat */
static int ng_draft_map(const int *h,int hn,int *out,int max_d){
  static int key[256]; /* Scfg_n_key<=256 (validated) */
  if(hn<Scfg_n_key||max_d<=0) return 0;
  memcpy(key,h+hn-Scfg_n_key,(size_t)Scfg_n_key*sizeof(int));
  int n=0;
  while(n<max_d){
    int found;
    size_t i=ng_find(key,&found);
    if(!found) break;
    out[n]=NGM.tok[i];
    memmove(key,key+1,(size_t)(Scfg_n_key-1)*sizeof(int));
    key[Scfg_n_key-1]=out[n];
    n++;
  }
  return n;
}
/* Format NGC2: {magic,n_key,vocab,used} then records of {key[nk],tok,cnt}.
   n_key+vocab in the header refuse maps from another config/model instead of
   silently merging foreign continuations. */
#define NG_MAGIC 0x3243474eu /* "NGC2" LE */
static void ng_save(const char *path){
  char tmp[512];
  snprintf(tmp,sizeof tmp,"%s.tmp",path);
  FILE *f=fopen(tmp,"wb");
  if(!f){perror(tmp);return;}
  uint32_t nk=(uint32_t)Scfg_n_key, nwv=(uint32_t)V, used=(uint32_t)NGM.used_n;
  int bad=fwrite(&(uint32_t){NG_MAGIC},4,1,f)!=1;
  bad|=fwrite(&nk,4,1,f)!=1 || fwrite(&nwv,4,1,f)!=1 || fwrite(&used,4,1,f)!=1;
  for(size_t i=0;!bad&&i<NGM.cap;i++){
    if(!NGM.used[i]) continue;
    bad|=fwrite(NGM.keys+(size_t)i*Scfg_n_key,4,(size_t)Scfg_n_key,f)
         !=(size_t)Scfg_n_key;
    bad|=fwrite(&NGM.tok[i],4,1,f)!=1 || fwrite(&NGM.cnt[i],4,1,f)!=1;
  }
  bad|=fclose(f)!=0; /* close even after a short write: never strand the fd */
  if(bad){fprintf(stderr,"ngram cache: %s: write failed\n",tmp);remove(tmp);return;}
  if(rename(tmp,path)){perror(path);remove(tmp);}
}
static const char *NG_save_path;
static void ng_save_atexit(void){
  if(NG_save_path&&NG_save_path[0]&&NGM.used_n) ng_save(NG_save_path);
}
static void ng_load(const char *path){
  FILE *f=fopen(path,"rb");
  if(!f){
    /* missing file = cold start, not an error */
    fprintf(stderr,"ngram cache: %s: new map\n",path);
    return;
  }
  /* The map is an optional accelerator whose drafts are verified anyway: any
     load problem (stale format, other config, truncation) degrades to a cold
     start instead of failing the run. */
  uint32_t magic,nk,nwv,used;
  if(fread(&magic,4,1,f)!=1||fread(&nk,4,1,f)!=1||
     fread(&nwv,4,1,f)!=1||fread(&used,4,1,f)!=1){
    fprintf(stderr,"cwen: ngram cache %s: short header; ignoring\n",path);
    fclose(f); return;
  }
  if(magic!=NG_MAGIC){
    fprintf(stderr,"cwen: ngram cache %s: unknown format; ignoring\n",path);
    fclose(f); return;
  }
  if((int)nk!=Scfg_n_key||(int)nwv!=V){
    fprintf(stderr,"cwen: ngram cache %s: built with N=%u V=%u (running N=%d V=%d); ignoring\n",
            path,nk,nwv,Scfg_n_key,V);
    fclose(f); return;
  }
  if(fseek(f,16,SEEK_SET)){
    fprintf(stderr,"cwen: ngram cache %s: seek failed; ignoring\n",path);
    fclose(f); return;
  }
  static int key[256];
  uint32_t read_n=0;
  for(uint32_t i=0;i<used;i++){
    if(NGM.used_n>=NGM.cap) break; /* map full: nothing further can be added */
    if(fread(key,4,nk,f)!=(size_t)nk) break;
    int tok,cnt;
    if(fread(&tok,4,1,f)!=1||fread(&cnt,4,1,f)!=1) break; /* truncated tail */
    if(tok<0||tok>=V||cnt<1) continue;
    ng_update_key_n(key,tok,cnt); /* counts merge into the live map */
    read_n++;
  }
  fclose(f);
  fprintf(stderr,"ngram cache: loaded %u entries from %s\n",read_n,path);
}

#ifdef CWEN_FUZZ_LOADER
/* qsort comparator for packed {key[n_key],tok,cnt} rows; row width lives in
   a file-scope int because qsort comparators take no context. */
static int cw_fuzz_row;
static int cw_fuzz_rowcmp(const void *x,const void *y){
  return memcmp(x,y,(size_t)cw_fuzz_row*sizeof(int));
}
/* ---- ngram-cache harness hook (tools/fuzz_loader.c) ----
   Drive ng_load over an arbitrary NGC2 file against a fresh map, assert the
   post-load structural invariants (occupancy matches used_n; every entry
   carries an in-range continuation and a positive count), then cross back
   over the persistence boundary: ng_save to a second file, reload into a
   second fresh map, and diff the entry sets including hit counts. Any
   save/load drift (lost entries, lost counts, altered continuations)
   returns 2 and the harness aborts, so a deserialization regression becomes
   a fuzzer-visible liveness failure instead of silent cache decay.
   Returns 0 clean, 1 exit-rejected, 2 invariant or round-trip break. */
int cw_fuzz_ngcache(const char *path,const char *path2){
  static NGMap nm2;               /* reload target for the round trip */
  /* Both maps keep process lifetime: ~40 MiB resident beats per-iteration
     calloc churn under ASan quarantine. Occupancy resets each call. */
  if(!NGM.keys){
    NGM.cap=NG_CAP;
    NGM.keys=calloc(NGM.cap*(size_t)Scfg_n_key,sizeof(int));
    NGM.tok=calloc(NGM.cap,sizeof(int));
    NGM.cnt=calloc(NGM.cap,sizeof(int));
    NGM.used=calloc(NGM.cap,1);
    nm2.cap=NG_CAP;
    nm2.keys=calloc(nm2.cap*(size_t)Scfg_n_key,sizeof(int));
    nm2.tok=calloc(nm2.cap,sizeof(int));
    nm2.cnt=calloc(nm2.cap,sizeof(int));
    nm2.used=calloc(nm2.cap,1);
    if(!NGM.keys||!NGM.tok||!NGM.cnt||!NGM.used||
       !nm2.keys||!nm2.tok||!nm2.cnt||!nm2.used) abort();
  }
  memset(NGM.used,0,NGM.cap); NGM.used_n=0;
  memset(nm2.used,0,nm2.cap); nm2.used_n=0;

  int rc=0;
  cw_fuzz_armed=0;
  if(setjmp(cw_fuzz_jmp)){ cw_fuzz_armed=0; rc=1; }
  if(!rc){
    cw_fuzz_armed=1;
    ng_load(path);
    cw_fuzz_armed=0;
    size_t live=0;
    for(size_t i=0;i<NGM.cap;i++){
      if(!NGM.used[i]) continue;
      live++;
      if(NGM.tok[i]<0||NGM.tok[i]>=V||NGM.cnt[i]<1){ rc=2; break; }
    }
    if(rc==2||(size_t)live!=NGM.used_n) rc=2;
    else{
      ng_save(path2);
      /* ng_load fills the global map: swing NGM onto the secondary buffers
         for the reload, then swing the primary back for the diff */
      NGMap tmp=NGM; NGM=nm2;
      cw_fuzz_armed=1;
      ng_load(path2);
      cw_fuzz_armed=0;
      nm2=NGM; NGM=tmp;
      /* exact entry-set diff: sort packed {key,tok,cnt} rows from both maps
         and compare, so insertion-order differences cannot mask drift */
      size_t row=(size_t)Scfg_n_key+2;
      int *a=malloc(live*row*sizeof(int)),*b=malloc(live*row*sizeof(int));
      if(!a||!b) abort();
      size_t na=0,nb=0;
      const NGMap *maps[2]={&NGM,&nm2};
      int *dst[2]={a,b}; size_t *cnt_out[2]={&na,&nb};
      for(unsigned m=0;m<2;m++)
        for(size_t i=0;i<maps[m]->cap;i++){
          if(!maps[m]->used[i]) continue;
          int *r=dst[m]+(*cnt_out[m])*row;
          memcpy(r,maps[m]->keys+(size_t)i*Scfg_n_key,
                 (size_t)Scfg_n_key*sizeof(int));
          r[Scfg_n_key]=maps[m]->tok[i]; r[Scfg_n_key+1]=maps[m]->cnt[i];
          (*cnt_out[m])++;
        }
      cw_fuzz_row=(int)row;
      qsort(a,na,row,cw_fuzz_rowcmp); qsort(b,nb,row,cw_fuzz_rowcmp);
      if(na!=nb||memcmp(a,b,na*row*sizeof(int))) rc=2;
      free(a); free(b);
    }
  }
  return rc;
}
#endif /* CWEN_FUZZ_LOADER */

#ifndef CWEN_FUZZ_LOADER
/* ---- prefill ----
   Prompt tokens score through forward_block in PF_CHUNK-sized batches: every
   weight matrix streams once per chunk instead of once per token (the same
   batching the verify pass uses). Per-row math is bit-identical to the serial
   walk (same dot kernels, GDN/conv stay sequential, attention sees the same
   absolute slots), so decode chains and drafter taps are unchanged. Dump mode
   stays fully serial: CWEN_DUMP bytes are a property of the serial path.
   On return pos_n covers tokens[0..n_tok-1] and `logits` predicts after
   tokens[n_tok-1] (dump mode recomputes it per position inside forward_ex). */
static void prefill_forward(const int *tokens,int n_tok){
  pos_n=0;
  kv_n=0;
  const char *ddir=dump_dir();
  if((ddir&&ddir[0])||g_kv_budget||n_tok<2){
    for(int i=0;i<n_tok;i++){
      forward_ex(tokens[i], ddir&&ddir[0] ? 1 : i+1==n_tok);
      if(dflash_on) dflash_commit(pos_n,DTapSer);
      mtp_commit(pos_n,tokens[i],x);
      if(i+1<n_tok) pos_n++;
    }
    return;
  }
  forward_ex(tokens[0],0);            /* seeds slot 0; forward_block appends */
  if(dflash_on) dflash_commit(0,DTapSer);
  mtp_commit(0,tokens[0],x);
  int i=1;
  while(i<n_tok){
    int B=n_tok-i;
    if(B>PF_CHUNK) B=PF_CHUNK;
    if(B>g_ctx-1-pos_n) B=g_ctx-1-pos_n;
    if(B<=0) break;                   /* context cap reached */
    forward_block(tokens+i,B,0);
    if(dflash_on)
      for(int b=0;b<B;b++)
        dflash_commit(pos_n-B+1+b,DTapBlk+(size_t)b*DL_TAPN*H);
    mtp_commit_block(pos_n-B+1,tokens+i,BXres,H,B);
    if(i+B==n_tok){
      /* lm_head once, into the global the argmax reads (skipped in-block) */
      rmsnorm(xb,BXres+(size_t)(B-1)*H,(const float*)output_norm.data,H);
      gemv_lm_head(xb,logits);
    }
    i+=B;
  }
}

/* Greedy block speculation. Bit-identical output to generate_tokens' serial
   argmax loop: every emitted token is either an argmax of true target logits
   or a draft verified against them.

   Cycle invariant at the top: state covers hist[0..pos_n], hist[hn-1] is the
   pending token `pend` (confirmed but not yet in state), and `logits` from
   the previous cycle already scored it. The block [pend, drafts...] is scored
   by one forward_block sweep; Blogits[b] predicts after block[b]. The walk
   accepts draft k iff it equals the argmax of the logits at the preceding
   position; the first mismatch's argmax (or the last block position's) is
   the bonus token, again a plain target argmax. Full accepts keep the block
   state; short walks restore the GDN snapshot and replay only the kept
   prefix through the serial path. */
/* Greedy argmax has no EOS, so a count short of n_gen has exactly one cause:
   the context window filled first. Say so instead of leaving the caller to
   mistake truncation for a complete answer. */
static void warn_ctx_short(int n,int n_gen){
  if(n<n_gen)
    fprintf(stderr,
            "cwen: context window full (CWEN_CTX=%d); emitted %d of %d requested tokens\n",
            g_ctx,n,n_gen);
}

/* DSpark confidence-scheduled verification trimming (arXiv:2607.05147):
   trim draft length E once cumulative survival prod(c[0..d]) < min_surv,
   using a 0.75 prior below 4 samples at depth d. */
static int dspark_trim_draft(int E, const int *acc, const int *tot, float min_surv) {
  if(min_surv<=0.0f || E<=1) return E;
  float surv=1.0f;
  for(int d=0;d<E;d++){
    float c=(tot[d]>=4)?((float)acc[d]/(float)tot[d]):0.75f;
    surv*=c;
    if(surv<min_surv) return d+1;
  }
  return E;
}

static int generate_tokens_spec(const int *tokens,int n_tok,int n_gen,
                                tok_emit emit,void *emit_ud){
  int *hist=malloc((size_t)2*(size_t)g_ctx*sizeof(int));
  if(!hist){fprintf(stderr,"oom (spec hist)\n");exit(1);}
  int blk[SPEC_BMAX];
  int dspark_acc[SPEC_BMAX]={0}, dspark_tot[SPEC_BMAX]={0};
  if(dump_dir()&&dump_dir()[0])
    fprintf(stderr,"cwen: CWEN_DUMP covers prefill only under CWEN_SPEC=1\n");
  prefill_forward(tokens,n_tok);
  for(int i=0;i<n_tok;i++) hist[i]=tokens[i];
  long long cyc=0,draft_cyc=0,full=0,rej=0,acc_sum=0;  int hn=n_tok,upd=0;
  /* first pick: argmax over prefill logits becomes the pending token.
     n_gen==0 means prefill/dump only: emit nothing, like the serial path. */
  int g=0,n=0,streak=0,cool=0;
  /* Same room gate as the serial loop's first iteration: a prompt that
     filled the window emits nothing, so both drivers stay stream-identical
     at the cap (n_gen==0 means prefill/dump only: emit nothing either way). */
  if(n_gen>0&&pos_n+1<g_ctx){
    int pend=argmax_logits();
    hist[hn++]=pend;
    emit(pend,0,emit_ud);
    g=1; n=1;
  }
  if(NGM.keys){ ng_update_range(hist,upd,hn); upd=hn; }
  int spec_debug=Scfg_debug; /* parsed+validated once in spec_config_init */
  /* DL_BLOCK bounds the trained drafter's own walk; the verify block itself
     only has to fit SPEC_BMAX, which Scfg_max_draft is already checked against */
  const int cap_hard=(dflash_on&&Scfg_max_draft>DL_BLOCK)?DL_BLOCK:Scfg_max_draft;
  int E_cap=cap_hard;
  while(g<n_gen){
    if(pos_n+1>=g_ctx) break;            /* same context cap as serial path */
    int E=0;
    if(cool>0){ cool--; }
    else{
      int room=g_ctx-1-(pos_n+1);        /* block slots must stay in range */
      if(dflash_on){
        /* the trained drafter proposes every cycle; min_draft still gates
           tiny proposals, cooldown still protects against rejection streaks */
        int cap=E_cap<DL_BLOCK?E_cap:DL_BLOCK;
        E=dflash_draft(hist,hn,blk+1,cap<room?cap:room);
      }else if(mtp_use){
        E=mtp_draft(hist[hn-1],blk+1,E_cap<room?E_cap:room);
      }else{
        int cap=E_cap<room?E_cap:room;
        static int scan_tmp[SPEC_BMAX];
        if(NGM.keys){
          /* chained map lookups first; skip O(hn) scan when map already hit cap */
          E=ng_draft_map(hist,hn,blk+1,cap);
          if(E<cap){
            int esc=ngram_draft(hist,hn,scan_tmp,Scfg_n_key,cap);
            if(esc>E){ E=esc; memcpy(blk+1,scan_tmp,(size_t)E*sizeof(int)); }
          }
        }else{
          E=ngram_draft(hist,hn,blk+1,Scfg_n_key,cap);
        }
      }
      if(E>1) E=dspark_trim_draft(E,dspark_acc,dspark_tot,Scfg_dspark_min_surv);
      if(E&&E<Scfg_min_draft) E=0;
    }
    blk[0]=hist[hn-1];                   /* pend */
    if(spec_debug)
      fprintf(stderr,"spec dbg: cyc=%lld hn=%d pos_n=%d E=%d tail0=%d\n",
              cyc,hn,pos_n,E,hist[hn-1]);
    int k=0,ustar;
    cyc++;
    if(E==0){
      /* no proposal: plain step, exactly the serial decode cost */
      pos_n++;
      forward_ex(blk[0],1);
      if(dflash_on) dflash_commit(pos_n,DTapSer);
      mtp_commit(pos_n,blk[0],x);
      ustar=argmax_logits();
    }else{
      int B=E+1;
      snap_save(); draft_cyc++;
      spec_record_gdn=1;
      forward_block(blk,B,B);
      spec_record_gdn=0;
      int pick=argmax_of(Blogits);       /* predicts after pend */
      while(k<E&&pick==blk[k+1]){ k++; pick=argmax_of(Blogits+(size_t)k*V); }
      ustar=pick;
      acc_sum+=k;                        /* drafts kept this cycle */
      for(int d=0;d<k&&d<SPEC_BMAX;d++){ dspark_acc[d]++; dspark_tot[d]++; }
      if(k<E&&k<SPEC_BMAX) dspark_tot[k]++;
      if(k==E) full++;
      else rej++;
      /* Adaptive draft sizing (AIMD on full accepts). A short walk is what
         costs: the block sweep is wasted past row k and the kept prefix has
         to be re-scored. Acceptance *rate* is the wrong signal for that --
         drafting 6 and keeping 5 rates well and short-walks every time --
         so drop straight to what the target actually took, and probe upward
         only after a run of clean cycles. */
      {
        static int fa_streak=0;
        if(k==E){
          if(++fa_streak>=4 && E_cap<cap_hard){ E_cap++; fa_streak=0; }
        }else{
          fa_streak=0;
          E_cap = k>Scfg_min_draft ? k : Scfg_min_draft;
        }
      }
      if(k<E){
        /* short walk: restore GDN state via snapshot + zero-GEMV replay of the
           saved (qkv, ab, bb) prefix for b=0..k. K/V cache, BXres[0..k], and
           DTapBlk[0..k] are already causally exact from forward_block. */
        snap_load();
        pos_n-=(E-k);
        gdn_replay_prefix(k+1);
        if(dflash_on)
          for(int b=0;b<=k;b++)
            dflash_commit(pos_n-k+b,DTapBlk+(size_t)b*DL_TAPN*H);
        mtp_commit_block(pos_n-k,blk,BXres,H,k+1);
      }else{
        if(dflash_on)
          for(int b=0;b<B;b++)
            dflash_commit(pos_n-B+1+b,DTapBlk+(size_t)b*DL_TAPN*H);
        mtp_commit_block(pos_n-B+1,blk,BXres,H,B);
      }
    }
    /* confirmed: accepted drafts are real context too; record them so hist
       stays 1:1 with the positions state covers (cycle invariant above) */
    for(int i=0;i<k;i++) hist[hn++]=blk[i+1];
    hist[hn++]=ustar;
    if(NGM.keys){ ng_update_range(hist,upd,hn); upd=hn; }
    /* pend was already emitted when first confirmed; now the accepted
       drafts and the fresh bonus */
    for(int i=0;i<k&&g<n_gen;i++){ emit(blk[i+1],g,emit_ud); g++; n++; }
    if(g>=n_gen) break;
    if(pos_n+1>=g_ctx) break;       /* the bonus would occupy the next slot */
    emit(ustar,g,emit_ud); g++; n++;
    if(k==E) streak=0; else if(++streak>=3) { streak=0; cool=Scfg_cooldown; }
  }
  warn_ctx_short(n,n_gen);
  fprintf(stderr,"spec: %lld cycles (%lld drafted, %lld full accept, %lld short; "
                 "avg kept %.2f)\n",cyc,draft_cyc,full,rej,
          draft_cyc?(double)acc_sum/(double)draft_cyc:0.0);
  if(mtp_use&&Scfg_debug)
    fprintf(stderr,"mtp: step %.2fs/%ld  head %.2fs/%ld  commit %.2fs\n",
            mtp_t_step,mtp_n_step,mtp_t_head,mtp_n_head,mtp_t_commit);
  free(hist);
  return n;
}


/* Prefill, then argmax-decode. Stops at the MAX_SEQ context cap (a token is
   only emitted while there is room left to append it; a short count warns on
   stderr via warn_ctx_short) and skips the final forward unless CWEN_DUMP
   needs its logits. Returns tokens emitted.
   CWEN_SPEC=1 routes to the block-speculative driver instead; greedy output
   is identical, only faster when history repeats. */
static int generate_tokens(const int *tokens, int n_tok, int n_gen,
                            tok_emit emit, void *emit_ud) {
  if(spec_enabled) return generate_tokens_spec(tokens,n_tok,n_gen,emit,emit_ud);
  prefill_forward(tokens,n_tok);
  int n = 0;
  for (int g = 0; g < n_gen; g++) {
    if (pos_n + 1 >= g_ctx) break;
    int next = argmax_logits();
    emit(next, g, emit_ud);
    n++;
    /* forward after the last token is only needed for CWEN_DUMP logits */
    const char *d = dump_dir();
    if (g + 1 == n_gen && !(d && d[0])) break;
    pos_n++;
    forward_ex(next, 1);
  }
  warn_ctx_short(n,n_gen);
  return n;
}

/* ---- multi-sequence batched decode (-b B / CWEN_BATCH=B, B = 1..BATCH_MAX) ----
   Amortizes weight reads across B independent decode sequences via gemvb while
   keeping each sequence's GDN state (Srec/Cstate) and KV cache isolated. */
static void layer_linear_batch(int layer, int B) {
  size_t Zh=(size_t)LVH*LSD;
  for(int s=0;s<B;s++)
    rmsnorm(Bxbn+(size_t)s*H,BXres+(size_t)s*H,(const float*)W[layer].attn_norm.data,H);
  stream_evict(&W[layer].attn_norm);
  gemvb(&W[layer].qkv,Bxbn,H,Bqkvb,QKV_DIM,B); stream_evict(&W[layer].qkv);
  gemvb(&W[layer].gate_z,Bxbn,H,Bzb,(int)Zh,B); stream_evict(&W[layer].gate_z);
  gemvb(&W[layer].ssm_alpha,Bxbn,H,Sab,LVH,B); stream_evict(&W[layer].ssm_alpha);
  gemvb(&W[layer].ssm_beta,Bxbn,H,Sbb,LVH,B); stream_evict(&W[layer].ssm_beta);
  stream_prefetch(&W[layer].ssm_out);
  const float *dt=(const float*)W[layer].ssm_dt.data;
  const float *A=(const float*)W[layer].ssm_a.data;
  for(int s=0;s<B;s++)
    for(int i=0;i<LVH;i++){
      Sab[(size_t)s*LVH+i]=A[i]*softplus(Sab[(size_t)s*LVH+i]+dt[i]);
      Sbb[(size_t)s*LVH+i]=sigmoid(Sbb[(size_t)s*LVH+i]);
    }
  for(int s=0;s<B;s++){
    conv1d_update_state(layer,Bseq[s].Cstate,Bseq[s].Cpos,Bqkvb+(size_t)s*QKV_DIM);
    gdn_step_state(layer,Bseq[s].Srec,Bseq[s].Srec16,Bseq[s].SrecDamp,
                   Bqkvb+(size_t)s*QKV_DIM,Bzb+(size_t)s*Zh,
                   Sab+(size_t)s*LVH,Sbb+(size_t)s*LVH,Bgdno+(size_t)s*Zh);
  }
  gemvb(&W[layer].ssm_out,Bgdno,(int)Zh,Bxb2,H,B);
  if(g_streaming){
    stream_evict(&W[layer].ssm_out); stream_evict(&W[layer].ssm_a);
    stream_evict(&W[layer].ssm_dt); stream_evict(&W[layer].ssm_conv);
    stream_evict(&W[layer].ssm_norm);
  }
  for(int s=0;s<B;s++){
    residual_add(BXres+(size_t)s*H,Bxb2+(size_t)s*H,H);
    rmsnorm(Bxbn+(size_t)s*H,BXres+(size_t)s*H,(const float*)W[layer].post_norm.data,H);
  }
  stream_evict(&W[layer].post_norm);
  mlp_blk(layer,B);
}

static void layer_full_batch(int layer, int B, const int *positions) {
  size_t Qo=(size_t)NH*HD, Ko=(size_t)NKV*HD;
  int fi=full_idx(layer);
  for(int s=0;s<B;s++)
    rmsnorm(Bxbn+(size_t)s*H,BXres+(size_t)s*H,(const float*)W[layer].attn_norm.data,H);
  stream_evict(&W[layer].attn_norm);
  gemvb(&W[layer].wq,Bxbn,H,Bqfull,(int)(Qo*2),B); stream_evict(&W[layer].wq);
  const float *qn=(const float*)W[layer].q_norm.data;
  const float *kn=(const float*)W[layer].k_norm.data;
  for(int s=0;s<B;s++)
    for(int h=0;h<NH;h++){
      rmsnorm(Bqh+(size_t)s*Qo+h*HD, Bqfull+(size_t)s*Qo*2+h*HD*2, qn, HD);
      memcpy(Bgateq+(size_t)s*Qo+h*HD, Bqfull+(size_t)s*Qo*2+h*HD*2+HD, HD*sizeof(float));
    }
  if(dual_mat_ok(&W[layer].wk,&W[layer].wv))
    gemvb_dual_same_shape(&W[layer].wk,&W[layer].wv,Bxbn,H,Bkh,(int)Ko,Bvh,(int)Ko,B);
  else {
    gemvb(&W[layer].wk,Bxbn,H,Bkh,(int)Ko,B);
    gemvb(&W[layer].wv,Bxbn,H,Bvh,(int)Ko,B);
  }
  stream_evict(&W[layer].wk); stream_evict(&W[layer].wv);
  stream_prefetch(&W[layer].wo);
  for(int s=0;s<B;s++){
    float *qs=Bqh+(size_t)s*Qo, *ks=Bkh+(size_t)s*Ko;
    int pos=positions[s];
    for(int h=0;h<NKV;h++) rmsnorm(ks+h*HD,ks+h*HD,kn,HD);
    rope_apply(qs,NH,pos);
    rope_apply(ks,NKV,pos);
    kv_store_slot_arr(Bseq[s].Kchunk,Bseq[s].Vchunk,Bseq[s].Ksink,Bseq[s].Vsink,
                      layer,pos,ks,Bvh+(size_t)s*Ko);
    const uint16_t *ksink_l=Bseq[s].Ksink?(Bseq[s].Ksink+(size_t)fi*KV_SINK_TOKS*NKV*HD):NULL;
    const uint16_t *vsink_l=Bseq[s].Vsink?(Bseq[s].Vsink+(size_t)fi*KV_SINK_TOKS*NKV*HD):NULL;
    attention_heads_kv(Bseq[s].Kchunk[fi],Bseq[s].Vchunk[fi],KV_CHUNK,
                       kv_k_mode(),kv_v_mode(fi),
                       ksink_l,vsink_l,0,pos,qs,Bgateq+(size_t)s*Qo,Byatt+(size_t)s*Qo);
  }
  gemvb(&W[layer].wo,Byatt,(int)Qo,Bxb2,H,B);
  if(g_streaming){
    stream_evict(&W[layer].wo);
    stream_evict(&W[layer].q_norm); stream_evict(&W[layer].k_norm);
  }
  for(int s=0;s<B;s++){
    residual_add(BXres+(size_t)s*H,Bxb2+(size_t)s*H,H);
    rmsnorm(Bxbn+(size_t)s*H,BXres+(size_t)s*H,(const float*)W[layer].post_norm.data,H);
  }
  stream_evict(&W[layer].post_norm);
  mlp_blk(layer,B);
}

static void forward_batch(const int *toks, int *positions, int B) {
  assert(B>=1&&B<=g_blk_bmax);
  assert(Blogits!=NULL&&Bseq!=NULL);
  for(int s=0;s<B;s++){
    assert(positions[s]>=0&&positions[s]<g_ctx);
    if(toks[s]<0||toks[s]>=V){
      fprintf(stderr,"token id %d out of range [0,%d)\n",toks[s],V);exit(1);
    }
    embed_token_to(toks[s],BXres+(size_t)s*H);
  }
  if(g_streaming && Rfd>=0 && LayerR_hi[0]>LayerR_lo[0])
    (void)posix_fadvise(Rfd, (off_t)LayerR_lo[0], (off_t)(LayerR_hi[0]-LayerR_lo[0]), POSIX_FADV_WILLNEED);
  for(int l=0;l<L;l++){
    stream_layer_begin(l);
    if(W[l].is_linear) layer_linear_batch(l,B);
    else layer_full_batch(l,B,positions);
    stream_layer_end(l);
  }
  for(int s=0;s<B;s++){
    rmsnorm(Bxbn+(size_t)s*H,BXres+(size_t)s*H,(const float*)output_norm.data,H);
    Bseq[s].pos=positions[s];
  }
  gemvb_lm_head(Bxbn,Blogits,B);
}

/* Wire Bseq[0] to seq 0's prefilled state and clone the prefix into Bseq[1..B-1]. */
static void batch_init_from_seq0(int B) {
  Bseq[0].Srec=Srec;
  Bseq[0].Srec16=Srec16;
  Bseq[0].SrecDamp=SrecDamp;
  Bseq[0].Cstate=Cstate;
  memcpy(Bseq[0].Cpos,Cpos,sizeof Cpos);
  Bseq[0].Ksink=Ksink;
  Bseq[0].Vsink=Vsink;
  Bseq[0].pos=pos_n;
  for(int fi=0;fi<L_FULL;fi++)
    for(int ci=0;ci<KV_MAX_CHUNKS;ci++){
      Bseq[0].Kchunk[fi][ci]=Kchunk[fi][ci]; Kchunk[fi][ci]=NULL;
      Bseq[0].Vchunk[fi][ci]=Vchunk[fi][ci]; Vchunk[fi][ci]=NULL;
    }
  size_t cs_bytes=(size_t)L_LIN*QKV_DIM*(CONV_K-1)*sizeof(float);
  size_t kb_slot=kv_k_slot_bytes();
  for(int s=1;s<B;s++){
    Bseq[s].pos=Bseq[0].pos;
    if(g_srec_mode==SREC_DAMP)     snap_copy(Bseq[s].SrecDamp,Bseq[0].SrecDamp,srec_bytes());
    else if(g_srec_mode==SREC_F16) snap_copy(Bseq[s].Srec16,  Bseq[0].Srec16,  srec_bytes());
    else                           snap_copy(Bseq[s].Srec,    Bseq[0].Srec,    srec_bytes());
    memcpy(Bseq[s].Cstate,Bseq[0].Cstate,cs_bytes);
    memcpy(Bseq[s].Cpos,Bseq[0].Cpos,sizeof Cpos);
    if(kv_uses_sink()){
      memcpy(Bseq[s].Ksink,Bseq[0].Ksink,kv_sink_bytes());
      memcpy(Bseq[s].Vsink,Bseq[0].Vsink,kv_sink_bytes());
    }
    for(int fi=0;fi<L_FULL;fi++){
      size_t vb_slot=kv_v_slot_bytes(fi);
      for(int ci=0;ci<KV_MAX_CHUNKS;ci++){
        if(!Bseq[0].Kchunk[fi][ci]) continue;
        kv_ensure_chunk_arr(Bseq[s].Kchunk,Bseq[s].Vchunk,fi,ci);
        int ncopy=(Bseq[0].pos+1)-ci*KV_CHUNK;
        if(ncopy>KV_CHUNK) ncopy=KV_CHUNK;
        if(ncopy>0){
          memcpy(Bseq[s].Kchunk[fi][ci],Bseq[0].Kchunk[fi][ci],(size_t)ncopy*kb_slot);
          memcpy(Bseq[s].Vchunk[fi][ci],Bseq[0].Vchunk[fi][ci],(size_t)ncopy*vb_slot);
        }
      }
    }
  }
}

static void generate_tokens_batch(const int *tokens, int n_tok, int n_gen, int B) {
  prefill_forward(tokens,n_tok);
  batch_init_from_seq0(B);
  size_t stride=(size_t)(n_gen>0?n_gen:1);
  int *out=malloc((size_t)B*stride*sizeof(int));
  if(!out){fprintf(stderr,"oom (batch out)\n");exit(1);}
  int cur_toks[BATCH_MAX], positions[BATCH_MAX];
  int emitted=0;
  if(n_gen>0 && Bseq[0].pos+1<g_ctx){
    int first=argmax_logits();
    for(int s=0;s<B;s++){
      out[(size_t)s*stride]=first;
      cur_toks[s]=first;
    }
    emitted=1;
  }
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC,&t0);
  for(int g=1;g<n_gen;g++){
    if(Bseq[0].pos+1>=g_ctx) break;
    for(int s=0;s<B;s++) positions[s]=Bseq[s].pos+1;
    forward_batch(cur_toks,positions,B);
    for(int s=0;s<B;s++){
      int next=argmax_of(Blogits+(size_t)s*V);
      out[(size_t)s*stride+(size_t)g]=next;
      cur_toks[s]=next;
    }
    emitted++;
  }
  clock_gettime(CLOCK_MONOTONIC,&t1);
  for(int s=0;s<B;s++){
    printf("seq %d:",s);
    for(int g=0;g<emitted;g++) printf(" %d",out[(size_t)s*stride+(size_t)g]);
    putchar('\n');
  }
  warn_ctx_short(emitted,n_gen);
  double dt=(double)(t1.tv_sec-t0.tv_sec)+1e-9*(double)(t1.tv_nsec-t0.tv_nsec);
  int decode_steps=emitted>1?emitted-1:0;
  double agg=(decode_steps>0&&dt>0.0)?(double)(B*decode_steps)/dt:0.0;
  fprintf(stderr,"batch=%d steps=%d total_tok=%d agg_tok_s=%.3f per_seq_tok_s=%.3f\n",
          B,emitted,B*emitted,agg,agg/(double)B);
  free(out);
}

/* Reply frames are the server's only output. SIGPIPE covers a closed pipe;
   reaching a failed fwrite means real I/O trouble (redirected stdout on a
   full disk, closed fd), and continuing would drop tokens while reporting
   success to nobody. */
static void wr_reply_or_die(const void *p, size_t n4) {
  if(!n4) return;
  if(fwrite(p,4,n4,stdout)!=n4){
    fprintf(stderr,"cwen server: reply write failed\n");
    exit(1);
  }
}

static void wr_u32_stdout(uint32_t v) {
  wr_reply_or_die(&v,1);
}

static int server_loop(void) {
  int *tokens = malloc((size_t)g_ctx * sizeof(int));
  int *out    = malloc((size_t)g_ctx * sizeof(int));
  int *pc_toks = NULL;
  int pc_len = 0;
  float *pc_logits = NULL;
  if(!tokens || !out){ fprintf(stderr,"oom (server)\n"); exit(1); }
  if(g_prefix_cache && !spec_enabled && !g_kv_budget){
    pc_toks   = malloc((size_t)g_ctx * sizeof(int));
    pc_logits = aligned_alloc(64, ALIGN64((size_t)V * sizeof(float)));
    if(!pc_toks || !pc_logits){ fprintf(stderr,"oom (prefix cache)\n"); exit(1); }
  }
  for (;;) {
    uint32_t n_prompt,n_gen;
    int r=server_read_frame(stdin,tokens,&n_prompt,&n_gen);
    if(r<0){ free(pc_logits); free(pc_toks); free(out); free(tokens); return 0; } /* EOF: clean close between frames or mid-frame */
    if(r==0){ wr_u32_stdout(0); fflush(stdout); continue; }
    tok_sink sink = { .out = out, .n = 0 };
    int n_out = 0;
    if(pc_logits && (int)n_prompt > 0 && (int)n_prompt <= g_ctx){
      int np = (int)n_prompt;
      if(pc_len > 0 && np >= pc_len && memcmp(tokens, pc_toks, (size_t)pc_len * sizeof(int)) == 0){
        /* Prefix hit: restore GDN state checkpoint; KV slots [0..pc_len-1] are untouched. */
        int hit_len = pc_len;
        snap_load();
        pos_n = pc_len - 1;
        mtp_hpos = -1;
        if(np == pc_len){
          memcpy(logits, pc_logits, (size_t)V * sizeof(float));
        } else {
          int i = pc_len;
          while(i < np){
            int B = np - i;
            if(B > PF_CHUNK) B = PF_CHUNK;
            if(B > g_ctx - 1 - pos_n) B = g_ctx - 1 - pos_n;
            if(B <= 0) break;
            if(B == 1){
              pos_n++;
              forward_ex(tokens[i], i + 1 == np);
            } else {
              forward_block(tokens + i, B, 0);
              if(i + B == np){
                rmsnorm(xb, BXres + (size_t)(B - 1) * H, (const float*)output_norm.data, H);
                gemv_lm_head(xb, logits);
              }
            }
            i += B;
          }
          pc_len = np;
          memcpy(pc_toks, tokens, (size_t)np * sizeof(int));
          snap_save();
          memcpy(pc_logits, logits, (size_t)V * sizeof(float));
        }
        fprintf(stderr, "prefix_cache: hit %d/%d tokens\n", hit_len, np);
      } else {
        reset_state();
        prefill_forward(tokens, np);
        pc_len = np;
        memcpy(pc_toks, tokens, (size_t)np * sizeof(int));
        snap_save();
        memcpy(pc_logits, logits, (size_t)V * sizeof(float));
      }
      for(int g = 0; g < (int)n_gen; g++){
        if(pos_n + 1 >= g_ctx) break;
        int next = argmax_logits();
        sink_store(next, g, &sink);
        n_out++;
        if(g + 1 == (int)n_gen) break;
        pos_n++;
        forward_ex(next, 1);
      }
      warn_ctx_short(n_out, (int)n_gen);
    } else {
      reset_state();
      n_out = generate_tokens(tokens, (int)n_prompt, (int)n_gen, sink_store, &sink);
    }
    wr_u32_stdout((uint32_t)n_out);
    wr_reply_or_die(out,(size_t)n_out);
    if(fflush(stdout)){ fprintf(stderr,"cwen server: reply flush failed\n"); exit(1); }
  }
}

/* ---- self-update (update / upgrade) ---- */
static const char *cwen_isa_tag(void) {
#if defined(CWEN_AVX512)
  return "avx512";
#elif defined(__AVX2__)
  return "avx2";
#else
  return "scalar";
#endif
}

static int valid_repo_slug(const char *s) {
  if(!s || !s[0]) return 0;
  int slashes=0, seg=0;
  size_t n=0;
  for(const char *p=s; *p; p++, n++){
    if(n>=128) return 0;
    unsigned char c=(unsigned char)*p;
    if(c=='/'){
      if(seg==0 || slashes>0) return 0;
      slashes=1; seg=0; continue;
    }
    if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='.'||c=='_'||c=='-'))
      return 0;
    if(c=='.' && p[1]=='.') return 0;
    seg++;
  }
  return slashes==1 && seg>0;
}

static int valid_release_tag(const char *s) {
  if(!s || !s[0]) return 0;
  size_t n=0;
  for(const char *p=s; *p; p++, n++){
    if(n>=64) return 0;
    unsigned char c=(unsigned char)*p;
    if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='.'||c=='_'||c=='-'||c=='+'))
      return 0;
    if(c=='.' && p[1]=='.') return 0;
  }
  return 1;
}

static int parse_semver(const char *s, uint64_t out[3], int *prerelease) {
  if(!s) return 0;
  if(*s=='v') s++;
  out[0]=out[1]=out[2]=0;
  *prerelease=0;
  int part=0;
  if(!(*s>='0'&&*s<='9')) return 0;
  while(*s && *s!='-' && *s!='+'){
    if(*s=='.'){
      part++;
      if(part>=3) return 0;
      s++;
      if(!(*s>='0'&&*s<='9')) return 0;
      continue;
    }
    if(!(*s>='0'&&*s<='9')) return 0;
    uint64_t d=(uint64_t)(*s-'0');
    if(out[part]>(UINT64_MAX-d)/10u) return 0;
    out[part]=out[part]*10u+d;
    s++;
  }
  if(*s=='-') *prerelease=1;
  return 1;
}

static int semver_is_newer(const char *running, const char *latest) {
  uint64_t a[3], b[3];
  int ap=0, bp=0;
  if(!parse_semver(running,a,&ap) || !parse_semver(latest,b,&bp)){
    const char *r=(running[0]=='v')?running+1:running;
    const char *l=(latest[0]=='v')?latest+1:latest;
    return strcmp(r,l)!=0;
  }
  for(int i=0;i<3;i++){
    if(a[i]!=b[i]) return b[i]>a[i];
  }
  if(ap!=bp) return ap && !bp;
  return 0;
}

static int json_extract_str(const char *json, const char *key, char *out, size_t cap) {
  char pat[64];
  int pn=snprintf(pat,sizeof pat,"\"%s\"",key);
  if(pn<=0 || (size_t)pn>=sizeof pat) return 0;
  const char *p=json;
  while((p=strstr(p,pat))!=NULL){
    p+=(size_t)pn;
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    if(*p!=':') continue;
    p++;
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    if(*p!='"') continue;
    p++;
    size_t k=0;
    while(*p && *p!='"'){
      if(*p=='\\' && p[1]){
        p++;
        if(*p=='/'||*p=='"'||*p=='\\'){
          if(k+1<cap) out[k++]=*p;
        }
      } else {
        if(k+1<cap) out[k++]=*p;
      }
      p++;
    }
    if(*p!='"') return 0;
    out[k]='\0';
    return 1;
  }
  return 0;
}

static void json_print_escaped(FILE *out, const char *s) {
  fputc('"',out);
  for(const unsigned char *p=(const unsigned char*)s; *p; p++){
    if(*p=='"'||*p=='\\'){ fputc('\\',out); fputc((int)*p,out); }
    else if(*p=='\n') fputs("\\n",out);
    else if(*p=='\r') fputs("\\r",out);
    else if(*p=='\t') fputs("\\t",out);
    else if(*p>=0x20 && *p<0x7f) fputc((int)*p,out);
  }
  fputc('"',out);
}

static void print_update_json(const char *cur, const char *lat, int changed,
                              const char *url, const char *installed_to) {
  fputs("{\n  \"current\": ",stdout); json_print_escaped(stdout,cur);
  fputs(",\n  \"latest\": ",stdout); json_print_escaped(stdout,lat);
  fprintf(stdout,",\n  \"changed\": %s,\n  \"url\": ",changed?"true":"false");
  json_print_escaped(stdout,url);
  fputs(",\n  \"installed_to\": ",stdout); json_print_escaped(stdout,installed_to);
  fputs("\n}\n",stdout);
}

static int run_exec_capture(const char *const *cargv, char *buf, size_t cap, size_t *out_n) {
  int pfd[2];
  if(pipe(pfd)!=0) return -1;
  pid_t pid=fork();
  if(pid<0){ close(pfd[0]); close(pfd[1]); return -1; }
  if(pid==0){
    close(pfd[0]);
    if(dup2(pfd[1],STDOUT_FILENO)<0) _exit(127);
    close(pfd[1]);
    int n=0;
    while(cargv[n]) n++;
    char **av=malloc(((size_t)n+1u)*sizeof(char*));
    if(!av) _exit(127);
    for(int i=0;i<n;i++){
      av[i]=strdup(cargv[i]);
      if(!av[i]) _exit(127);
    }
    av[n]=NULL;
    execvp(av[0],av);
    _exit(127);
  }
  close(pfd[1]);
  size_t tot=0;
  while(tot+1<cap){
    ssize_t r=read(pfd[0],buf+tot,cap-1-tot);
    if(r<0){ if(errno==EINTR) continue; break; }
    if(r==0) break;
    tot+=(size_t)r;
  }
  buf[tot]='\0';
  close(pfd[0]);
  int st=0;
  while(waitpid(pid,&st,0)<0 && errno==EINTR){}
  if(out_n) *out_n=tot;
  return (WIFEXITED(st)) ? WEXITSTATUS(st) : -1;
}

static int run_exec_status(const char *const *cargv, int quiet_stdout) {
  pid_t pid=fork();
  if(pid<0) return -1;
  if(pid==0){
    if(quiet_stdout) (void)dup2(STDERR_FILENO,STDOUT_FILENO);
    int n=0;
    while(cargv[n]) n++;
    char **av=malloc(((size_t)n+1u)*sizeof(char*));
    if(!av) _exit(127);
    for(int i=0;i<n;i++){
      av[i]=strdup(cargv[i]);
      if(!av[i]) _exit(127);
    }
    av[n]=NULL;
    execvp(av[0],av);
    _exit(127);
  }
  int st=0;
  while(waitpid(pid,&st,0)<0 && errno==EINTR){}
  return (WIFEXITED(st)) ? WEXITSTATUS(st) : -1;
}

static int file_exists_mode(const char *path) {
  struct stat st;
  return stat(path,&st)==0;
}

static int copy_file_atomic(const char *src, const char *dst) {
  char tmp[PATH_MAX];
  int tn=snprintf(tmp,sizeof tmp,"%s.new.%ld",dst,(long)getpid());
  if(tn<=0 || (size_t)tn>=sizeof tmp) return -1;
  int in_fd=open(src,O_RDONLY);
  if(in_fd<0) return -1;
  int out_fd=open(tmp,O_WRONLY|O_CREAT|O_TRUNC,0755);
  if(out_fd<0){ close(in_fd); return -1; }
  char buf[65536];
  int ok=1;
  for(;;){
    ssize_t r=read(in_fd,buf,sizeof buf);
    if(r<0){ if(errno==EINTR) continue; ok=0; break; }
    if(r==0) break;
    ssize_t off=0;
    while(off<r){
      ssize_t w=write(out_fd,buf+off,(size_t)(r-off));
      if(w<0){ if(errno==EINTR) continue; ok=0; break; }
      off+=w;
    }
    if(!ok) break;
  }
  close(in_fd);
  if(close(out_fd)!=0) ok=0;
  if(!ok || chmod(tmp,0755)!=0 || rename(tmp,dst)!=0){
    unlink(tmp);
    return -1;
  }
  return 0;
}

static void update_usage(FILE *out) {
  fprintf(out,
    "usage: cwen update|upgrade [--check] [--json] [--repo OWNER/REPO]\n"
    "Check GitHub Releases for a newer cwen version and rebuild/replace this binary.\n"
    "\n"
    "Options:\n"
    "  --check             report the latest release without installing\n"
    "  --json              print status as JSON\n"
    "  --repo OWNER/REPO   GitHub repo to check (default: %s)\n"
    "  -h, --help          this help\n",
    CWEN_DEFAULT_REPO);
}

static int cmd_update(int argc, char **argv) {
  int check_only=0, want_json=0;
  const char *repo=CWEN_DEFAULT_REPO;
  for(int i=2;i<argc;i++){
    const char *a=argv[i];
    if(!strcmp(a,"-h")||!strcmp(a,"--help")){ update_usage(stdout); return 0; }
    if(!strcmp(a,"--check")){ check_only=1; continue; }
    if(!strcmp(a,"--json")){ want_json=1; continue; }
    if(!strcmp(a,"--repo")||!strcmp(a,"--update-repo")){
      if(i+1>=argc){ fprintf(stderr,"cwen update: %s requires a value\n",a); return 2; }
      repo=argv[++i];
      continue;
    }
    fprintf(stderr,"cwen update: unknown option '%s'\n",a);
    update_usage(stderr);
    return 2;
  }
  if(!valid_repo_slug(repo)){
    fprintf(stderr,"cwen update: invalid --repo '%s' (expected OWNER/REPO)\n",repo);
    return 2;
  }
  char api_url[256];
  int un=snprintf(api_url,sizeof api_url,"https://api.github.com/repos/%s/releases/latest",repo);
  if(un<=0 || (size_t)un>=sizeof api_url){
    fprintf(stderr,"cwen update: repo URL too long\n");
    return 1;
  }
  char ua[64];
  snprintf(ua,sizeof ua,"User-Agent: cwen/%s",CWEN_VERSION);
  const char *curl_av[]={
    "curl","-fsSL","-H","Accept: application/vnd.github+json","-H",ua,"--",api_url,NULL
  };
  size_t api_cap=256u*1024u;
  char *body=malloc(api_cap);
  if(!body){ fprintf(stderr,"cwen update: oom\n"); return 1; }
  size_t got=0;
  int rc=run_exec_capture(curl_av,body,api_cap,&got);
  if(rc!=0 || got==0){
    free(body);
    fprintf(stderr,"cwen update: failed to fetch %s (curl exit %d)\n",api_url,rc);
    return 1;
  }
  char tag[64], page[256];
  if(!json_extract_str(body,"tag_name",tag,sizeof tag) || !valid_release_tag(tag)){
    free(body);
    fprintf(stderr,"cwen update: could not parse release tag from GitHub API response\n");
    return 1;
  }
  if(!json_extract_str(body,"html_url",page,sizeof page))
    snprintf(page,sizeof page,"https://github.com/%s/releases/tag/%s",repo,tag);
  free(body);

  int newer=semver_is_newer(CWEN_VERSION,tag);
  if(!newer){
    if(want_json) print_update_json(CWEN_VERSION,tag,0,page,"");
    else printf("cwen %s is current (latest release: %s)\n",CWEN_VERSION,tag);
    return 0;
  }
  if(check_only){
    if(want_json) print_update_json(CWEN_VERSION,tag,0,page,"");
    else printf("New release: %s (running %s)\n%s\n",tag,CWEN_VERSION,page);
    return 0;
  }
  if(!want_json) printf("New release: %s (running %s)\nUpdating to %s...\n",tag,CWEN_VERSION,tag);

  char exe_path[PATH_MAX];
  ssize_t elen=readlink("/proc/self/exe",exe_path,sizeof exe_path-1);
  if(elen<=0 || (size_t)elen>=sizeof exe_path){
    fprintf(stderr,"cwen update: cannot resolve /proc/self/exe\n");
    return 1;
  }
  exe_path[elen]='\0';
  char exe_dir[PATH_MAX];
  snprintf(exe_dir,sizeof exe_dir,"%s",exe_path);
  char *slash=strrchr(exe_dir,'/');
  if(!slash){ fprintf(stderr,"cwen update: unexpected executable path %s\n",exe_path); return 1; }
  if(slash==exe_dir) exe_dir[1]='\0';
  else *slash='\0';

  char p_git[PATH_MAX], p_runc[PATH_MAX], p_mk[PATH_MAX];
  int is_checkout=0;
  if(snprintf(p_git,sizeof p_git,"%s/.git",exe_dir)<(int)sizeof p_git &&
     snprintf(p_runc,sizeof p_runc,"%s/cwen.c",exe_dir)<(int)sizeof p_runc &&
     snprintf(p_mk,sizeof p_mk,"%s/Makefile",exe_dir)<(int)sizeof p_mk){
    is_checkout=file_exists_mode(p_git) && file_exists_mode(p_runc) && file_exists_mode(p_mk);
  }

#if defined(CWEN_AVX512)
  const char *avx_arg="AVX512=1";
#else
  const char *avx_arg=NULL;
#endif

  if(is_checkout){
    const char *fetch_av[]={"git","-C",exe_dir,"fetch","--tags","--quiet","origin",NULL};
    if(run_exec_status(fetch_av,want_json)!=0){
      fprintf(stderr,"cwen update: git fetch failed in %s\n",exe_dir);
      return 1;
    }
    const char *ff_av[]={"git","-C",exe_dir,"merge","--ff-only","--quiet",tag,NULL};
    if(run_exec_status(ff_av,want_json)!=0){
      const char *co_av[]={"git","-C",exe_dir,"checkout","--detach","--quiet",tag,NULL};
      if(run_exec_status(co_av,want_json)!=0){
        fprintf(stderr,"cwen update: git checkout %s failed (working tree dirty?)\n",tag);
        return 1;
      }
    }
    const char *mk_av[]={"make","-C",exe_dir,"-B",avx_arg,NULL};
    if(run_exec_status(mk_av,want_json)!=0){
      fprintf(stderr,"cwen update: make rebuild failed in %s\n",exe_dir);
      return 1;
    }
  } else {
    char tmpdir[]="/tmp/cwen-update-XXXXXX";
    if(!mkdtemp(tmpdir)){
      perror("cwen update: mkdtemp");
      return 1;
    }
    char tgz[PATH_MAX], tar_url[320], built[PATH_MAX];
    snprintf(tgz,sizeof tgz,"%s/src.tar.gz",tmpdir);
    snprintf(tar_url,sizeof tar_url,"https://github.com/%s/archive/refs/tags/%s.tar.gz",repo,tag);
    snprintf(built,sizeof built,"%s/cwen",tmpdir);
    const char *dl_av[]={"curl","-fsSL","-o",tgz,"--",tar_url,NULL};
    const char *un_av[]={"tar","-xzf",tgz,"-C",tmpdir,"--strip-components=1",NULL};
    const char *mk_av[]={"make","-C",tmpdir,"-B",avx_arg,NULL};
    const char *rm_av[]={"rm","-rf","--",tmpdir,NULL};
    int ok=(run_exec_status(dl_av,want_json)==0 &&
            run_exec_status(un_av,want_json)==0 &&
            run_exec_status(mk_av,want_json)==0 &&
            copy_file_atomic(built,exe_path)==0);
    (void)run_exec_status(rm_av,1);
    if(!ok){
      fprintf(stderr,"cwen update: download/build/install of %s failed\n",tag);
      return 1;
    }
  }

  if(want_json) print_update_json(CWEN_VERSION,tag,1,page,exe_path);
  else printf("Installed %s to %s\n",tag,exe_path);
  return 0;
}

/* ---- main ---- */
static void run_usage(FILE *out) {
  fprintf(out,
    "usage: cwen [MODEL] [IDS_FILE] [N_PREDICT] [OPTIONS]\n"
    "       cwen update|upgrade [--check] [--json] [--repo OWNER/REPO]\n"
    "       cwen version\n"
    "Argmax-generate token ids from raw little-endian int32 prompt ids.\n"
    "Generated ids go to stdout; logs go to stderr.\n"
    "\n"
    "Subcommands:\n"
    "  update      check GitHub Releases and rebuild/replace this binary\n"
    "  upgrade     alias for update\n"
    "  version     print version and build ISA\n"
    "\n"
    "Arguments:\n"
    "  MODEL       GGUF model path (default: model/Qwen3.8-27B-Q4_0.gguf)\n"
    "  IDS_FILE    file of int32 token ids; omitted = single default token\n"
    "  N_PREDICT   tokens to generate, >=0 (default: 16; 0 = prefill/dump only)\n"
    "\n"
    "Options:\n"
    "  -h, --help              this help\n"
    "  -V, --version           print version and build ISA\n"
    "  -b, --batch B           batched decode across B sequences (1..8, default 1;\n"
    "                          overrides CWEN_BATCH)\n"
    "  -d, --draft-tokens N    speculate up to N drafted tokens per verify\n"
    "                          block (1..15); implies CWEN_SPEC=1 and\n"
    "                          overrides CWEN_SPEC_MAX_DRAFT. Alias:\n"
    "                          --spec-draft-n-max\n"
    "\n"
    "Environment:\n"
    "  CWEN_DUMP=DIR          dump per-layer activations for verification\n"
    "  CWEN_DUMP_LAYERS=N     limit dumped layers\n"
    "  CWEN_DUMP_LOGITS=1     also dump logits under a layer subset\n"
    "  CWEN_REPACK=FILE       CWENR sidecar (auto: MODEL with .cwenr)\n"
    "  CWEN_OMP_THREADS=N     OpenMP threads (OMP_NUM_THREADS wins)\n"
    "  CWEN_PIN_CORES=0|1     pin OMP threads to physical cores via sysfs\n"
    "  CWEN_FAST_INT8=1       on-the-fly Q8_0/Q8_K act + int8 dot\n"
    "  CWEN_DYNAMIC_INT8=1    sensitivity-aware INT8: Q8_0 on Q4_0/Q4_1, exact FP32 on Q5_K/Q6_K\n"
    "  CWEN_ACT_SPARSITY=F    skip Q8_0 32-elem blocks with amax <= F (default 0)\n"
    "  CWEN_SERVER=1          persistent binary-frame server on stdin/stdout\n"
    "  CWEN_PREFIX_CACHE=1    reuse prefilled prefix across CWEN_SERVER requests\n"
    "  CWEN_BATCH=B           batched decode sequences, 1..8 (default 1)\n"
    "  CWEN_CTX=N             context window, 64..1048576 (default 4096)\n"
    "  CWEN_KV_F32=1          store KV cache in FP32 instead of FP16\n"
    "  CWEN_KV_Q8=1           store KV cache in Q8_0 (int8) with FP16 sink4\n"
    "  CWEN_KV_PQ4=1          asymmetric KV: Q8_0 K + PlanarQuant 4-bit V (FP16 boundary+sink4)\n"
    "  CWEN_KV_BUDGET=N       DeltaS GDN-drift guided KV cache eviction cap (16..CWEN_CTX)\n"
    "  CWEN_SREC_F16=1        store GDN recurrent state in FP16 (-50%% RAM)\n"
    "  CWEN_SREC_DAMP=1       DAMP mixed-precision GDN state: 16 FP16 + 112 Q8_0 rows (-70.2%% RAM)\n"
    "  CWEN_STREAM=0|1        force resident (0) or streaming (1) weights\n"
    "                         (unset = auto when model > 75%% MemAvailable)\n"
    "  CWEN_ROPE_YARN=o,f     YaRN long-context scaling: original max,\n"
    "                         factor [,beta_fast,beta_slow]; e.g. 8192,4\n"
    "  CWEN_RESIDENCY=1       THP+hot-state-first mlock+next-layer NTA PF\n"
    "    CWEN_IDEA_PF_T0=1        prefetch weights to L1 (T0) instead of NTA\n"
    "    CWEN_PF_T0=1             alias for CWEN_IDEA_PF_T0\n"
    "    CWEN_NO_PF=1             disable weight prefetch entirely\n"
    "    CWEN_PIPE_PF=1           prefetch the next layer's first weights\n"
    "  CWEN_NGRAM_CACHE=FILE  persist n-gram map across runs (needs CWEN_SPEC)\n"
    "  CWEN_SPEC=1            block speculation (greedy-lossless). Drafter:\n"
    "                         CWEN_DFLASH, else the model's MTP nextn head\n"
    "                         when present, else the n-gram map\n"
    "  CWEN_MTP=0             do not use the MTP nextn head as the drafter\n"
    "  CWEN_DFLASH=FILE       trained DFlash2 drafter (.spec, see\n"
    "                         tools/pack_dflash.py); implies CWEN_SPEC=1\n"
    "    CWEN_SPEC_NGRAM_N=N      lookup key length (default 16)\n"
    "    CWEN_SPEC_MAX_DRAFT=N    max drafts per block, 1..15 (default 8)\n"
    "    CWEN_SPEC_MIN_DRAFT=N    skip blocks shorter than N drafts (default 2)\n"
    "    CWEN_SPEC_COOLDOWN=N     plain steps after repeated full rejects (8)\n"
    "    CWEN_DSPARK_MIN_SURV=F   DSpark min survival threshold (0.25; 0 off)\n"
    "    CWEN_SPEC_TOPV=N         FR-Spec draft lm_head top-V cap (0=full V)\n"
    "    CWEN_SPEC_DEBUG=1        per-cycle speculation trace on stderr\n");
}

int main(int argc, char **argv) {
  if(argc>=2){
    if(!strcmp(argv[1],"update")||!strcmp(argv[1],"upgrade"))
      return cmd_update(argc,argv);
    if(!strcmp(argv[1],"version")||!strcmp(argv[1],"--version")||!strcmp(argv[1],"-V")){
      printf("cwen %s (%s)\n",CWEN_VERSION,cwen_isa_tag());
      return 0;
    }
  }
  const char *model="model/Qwen3.8-27B-Q4_0.gguf";
  const char *ids_path=NULL;
  int n_predict=16;
  const char *pos[3]; int npos=0;
  int draft_tokens=-1; /* -1 = flag absent; env knobs stay in charge */
  int batch_arg=-1;    /* -1 = flag absent; CWEN_BATCH stays in charge */
  for(int i=1;i<argc;i++){
    const char *a=argv[i];
    if(!strcmp(a,"-h")||!strcmp(a,"--help")){run_usage(stdout);return 0;}
    if(!strcmp(a,"-V")||!strcmp(a,"--version")){
      printf("cwen %s (%s)\n",CWEN_VERSION,cwen_isa_tag());
      return 0;
    }
    if(a[0]=='-'&&a[1]){
      int is_draft=!strcmp(a,"-d")||!strcmp(a,"--draft-tokens")
                   ||!strcmp(a,"--spec-draft-n-max");
      int is_batch=!strcmp(a,"-b")||!strcmp(a,"--batch");
      if(!is_draft&&!is_batch){
        fprintf(stderr,"cwen: unknown option '%s'\n\n",a);
        run_usage(stderr); return 2;
      }
      if(i+1>=argc){
        fprintf(stderr,"cwen: %s requires a value\n\n",a);
        run_usage(stderr); return 2;
      }
      if(is_batch) batch_arg=arg_int_range(argv[++i],1,BATCH_MAX,"cwen: ",a);
      else         draft_tokens=arg_int_range(argv[++i],1,SPEC_BMAX-1,"cwen: ",a);
      continue;
    }
    if(npos>=3){
      fprintf(stderr,"cwen: too many arguments (got %d, max 3)\n\n",npos+1);
      run_usage(stderr); return 2;
    }
    pos[npos++]=a;
  }
  if(npos>=1) model=pos[0];
  if(npos>=2) ids_path=pos[1];
  if(npos>=3) n_predict=arg_int_range(pos[2],0,INT_MAX,"cwen: ","N_PREDICT");

  cwen_omp_init(argc,argv); /* before load_model: CWENR v2 split forks an OMP team */
  spec_config_init();
  { int v;
    if(env_int("CWEN_RESIDENCY",&v)&&v){
      g_residency=1; g_pipe_pf=1;
    }
    if(env_int("CWEN_IDEA_PF_T0",&v)) g_pf_t0=v;
    if(env_int("CWEN_PF_T0",&v)) g_pf_t0=v;
    if(env_int("CWEN_NO_PF",&v)) g_no_pf=v;
    if(env_int("CWEN_PIPE_PF",&v)) g_pipe_pf=v;
  }
  rope_env_init();
  if(batch_arg>0) g_batch=batch_arg;
  int server_mode=0;
  env_bool("CWEN_SERVER",&server_mode); /* fail fast before the model load */
  dump_dir_preflight();                 /* same: bad CWEN_DUMP dies here */
  const char *dfpath=getenv("CWEN_DFLASH");
  if(dfpath&&dfpath[0]){ dflash_on=1; spec_enabled=1; }
  /* Inert-knob note, also before the load: CWEN_NGRAM_CACHE only feeds the
     n-gram drafter; with spec off or the trained drafter active it would
     otherwise do nothing without saying anything. */
  { const char *ngc=getenv("CWEN_NGRAM_CACHE");
    if(ngc&&ngc[0]&&!(spec_enabled&&!dflash_on))
      fprintf(stderr,"ngram cache: %s: ignored, needs CWEN_SPEC=1 and no "
              "CWEN_DFLASH\n",ngc); }
  if(draft_tokens>0){
    /* CLI wins over env, like other engines' speculative flags */
    Scfg_max_draft=draft_tokens;
    spec_enabled=1;
    if(Scfg_min_draft>Scfg_max_draft) Scfg_min_draft=Scfg_max_draft;
  }
  if(g_batch>1){
    if(spec_enabled){
      fprintf(stderr,"cwen: -b / CWEN_BATCH > 1 is incompatible with speculation (-d / CWEN_SPEC / CWEN_DFLASH)\n");
      return 2;
    }
    if(server_mode){
      fprintf(stderr,"cwen: -b / CWEN_BATCH > 1 is incompatible with CWEN_SERVER=1\n");
      return 2;
    }
    if(dump_dir()&&dump_dir()[0]){
      fprintf(stderr,"cwen: -b / CWEN_BATCH > 1 is incompatible with CWEN_DUMP\n");
      return 2;
    }
  }
  load_model(model);
  if(dflash_on) load_dflash(dfpath);
  /* nextn only drafts when speculation is on and no trained drafter outranks
     it; CWEN_MTP=0 forces it off so the n-gram path can be A/B'd on a model
     that carries blk.64. */
  { int want=1; env_bool("CWEN_MTP",&want);
    mtp_use = mtp_on && want && spec_enabled && !dflash_on; }
  alloc_state();
  if(g_residency) residency_init();
  { const char *ngc=getenv("CWEN_NGRAM_CACHE");
    static char ngc_path[512];
    if(ngc&&ngc[0]&&spec_enabled&&!dflash_on){
      snprintf(ngc_path,sizeof ngc_path,"%s",ngc);
      NG_save_path=ngc_path;
      ng_load(ngc_path);
      atexit(ng_save_atexit);
    } }
  (void)dump_layers_lim(); /* fail fast on bad CWEN_DUMP_LAYERS, not mid-run */
  (void)dump_logits_flag(); /* same: reject a bad CWEN_DUMP_LOGITS up front */
  if (server_mode) {
    fprintf(stderr, "cwen server: model loaded, waiting on stdin\n");
    int rc = server_loop();
    free_state();
    return rc;
  }
  int *tokens=malloc((size_t)g_ctx*sizeof(int));
  if(!tokens){fprintf(stderr,"oom (tokens)\n");free_state();return 1;}
  int n_tok=0;
  if(ids_path){
    FILE *f=fopen(ids_path,"rb"); if(!f){perror(ids_path);free(tokens);free_state();return 1;}
    while(n_tok<g_ctx && fread(&tokens[n_tok],4,1,f)==1){
      if(tokens[n_tok]<0||tokens[n_tok]>=V){
        fprintf(stderr,"%s: token %d out of range [0,%d)\n",ids_path,tokens[n_tok],V);
        fclose(f); free(tokens); free_state(); return 1;
      }
      n_tok++;
    }
    int rderr=ferror(f);
    struct stat st;
    int stok=!fstat(fileno(f),&st);
    fclose(f);
    if(rderr){fprintf(stderr,"%s: read error\n",ids_path);free(tokens);free_state();return 1;}
    if(stok && st.st_size>0){
      if((unsigned long long)st.st_size%4u)
        fprintf(stderr,"%s: warning: size %lld is not a multiple of 4; ignoring trailing bytes\n",
                ids_path,(long long)st.st_size);
      if((long long)(st.st_size/4)>n_tok)
        fprintf(stderr,"%s: prompt exceeds CWEN_CTX=%d; generating from the first %d tokens\n",
                ids_path,g_ctx,n_tok);
    }
  } else {
    tokens[0]=248044; n_tok=1;
  }
  if(n_tok<1){fprintf(stderr,"cwen: %s: no tokens in prompt\n",ids_path);free(tokens);free_state();return 1;}

  fprintf(stderr,"prefill %d tokens...\n",n_tok);
  if(g_batch>1){
    generate_tokens_batch(tokens,n_tok,n_predict,g_batch);
  } else {
    int emitted=generate_tokens(tokens,n_tok,n_predict,sink_print,NULL);
    if(emitted>0) putchar('\n');
  }
  free(tokens);
  /* Same policy as wr_reply_or_die: tokens are the product. SIGPIPE covers a
     closed pipe, but a latched stdout error (redirected stdout on a full
     disk) must not exit 0 after dropping output. */
  if(fflush(stdout)||ferror(stdout)){
    fprintf(stderr,"cwen: stdout write failed\n");
    free_state();
    return 1;
  }
  free_state();
  return 0;
}
#endif /* !CWEN_FUZZ_LOADER */
#endif
