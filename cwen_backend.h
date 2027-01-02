#ifndef CWEN_BACKEND_CONTRACT_H
#define CWEN_BACKEND_CONTRACT_H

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
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
_Static_assert(sizeof(block_q8_0)==34, "q8_0 size");
typedef struct { uint16_t d[4]; int8_t qs[128]; } block_q8_0r4;
_Static_assert(sizeof(block_q8_0r4)==136, "q8_0r4 size");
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

/* pair_side: 0=A/solo, 1=B (second half of interleaved block) */
typedef struct { const void *data; const void *scales; int type; int ne0, ne1; int pair_side; } Tensor;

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

static float CWEN_HOT
dot_q4_0(const block_q4_0 *restrict x, const float *restrict y, int n);
static float CWEN_HOT
dot_q4_1(const block_q4_1 *restrict x, const float *restrict y, int n);
static float CWEN_HOT
dot_q8_0(const block_q8_0 *restrict w, const float *restrict y, int n);
static float dot_f32(const float *restrict w, const float *restrict x, int n);
static float CWEN_HOT
dot_q4_0rs(const uint8_t *restrict qs, const uint16_t *restrict sc, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_0rs_2row(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                const float *restrict y, int n, float *restrict o0, float *restrict o1);
static void CWEN_HOT
dot_q4_0rs_2mat(const uint8_t *restrict qsa, const uint16_t *restrict sca,
                const uint8_t *restrict qsb, const uint16_t *restrict scb,
                const float *restrict y, int n, float *restrict oa, float *restrict ob);
static void CWEN_HOT
dot_q4_0rsi_2mat(const uint8_t *restrict qsab, const uint16_t *restrict scab,
                 const float *restrict y, int n, float *restrict oa, float *restrict ob);
static float CWEN_HOT
dot_q4_0rsi(const uint8_t *restrict qsab, const uint16_t *restrict scab,
            int side, const float *restrict y, int n);
static float CWEN_HOT
dot_q4_0r(const block_q4_0r *restrict w, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_0_2row(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1);
static void CWEN_HOT
dot_q4_1_2row_sy(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1);
static void CWEN_HOT
dot_q4_1_2row(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1);
static float CWEN_HOT
dot_q5_K(const block_q5_K *restrict x, const float *restrict y, int n);
static float CWEN_HOT
dot_q6_K(const block_q6_K *restrict x, const float *restrict y, int n);
static void CWEN_HOT
dot_q6_K_2row(const block_q6_K *restrict x0, const block_q6_K *restrict x1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1);
static void CWEN_HOT
dot_q5_K_2row_sy(const block_q5_K *restrict x0, const block_q5_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1);
static float CWEN_HOT
dot_q4_0r4_row(const block_q4_0r4 *restrict w, int lane, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_0r4_4row(const block_q4_0r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3);
static float CWEN_HOT
dot_q4_1r4_row(const block_q4_1r4 *restrict w, int lane, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_1r4_4row(const block_q4_1r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3);
static void CWEN_HOT
dot_q4_1r4_4row_sy(const block_q4_1r4 *restrict w, const float *restrict y,
                   const float *restrict sy_buf, int n,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3);
static float CWEN_HOT
dot_q8_0r4_row(const block_q8_0r4 *restrict w, int lane, const float *restrict y, int n);
static void CWEN_HOT
dot_q8_0r4_4row(const block_q8_0r4 *restrict w, const float *restrict y, int n,
                float *restrict o0, float *restrict o1,
                float *restrict o2, float *restrict o3);
static float CWEN_HOT
dot_q6_krs(const uint8_t *restrict qs, const block_q6_krs_sc *restrict sc,
           const float *restrict y, int n);
static void CWEN_HOT
dot_q6_krs_2row(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                const float *restrict y, int n,
                float *restrict o0, float *restrict o1);
static float CWEN_HOT
dot_q4_K(const block_q4_K *restrict x, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_K_2row_sy(const block_q4_K *restrict x0, const block_q4_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1);
static float CWEN_HOT
dot_q4_kr2_row(const block_q4_kr2 *restrict w, int lane, const float *restrict y, int n);
static void CWEN_HOT
dot_q4_kr2_2row_sy(const block_q4_kr2 *restrict w, const float *restrict y,
                   const float *restrict sy, int n,
                   float *restrict o0, float *restrict o1);
static float CWEN_HOT
dot_q5_kr2_row(const block_q5_kr2 *restrict w, int lane, const float *restrict y, int n);
static void CWEN_HOT
dot_q5_kr2_2row_sy(const block_q5_kr2 *restrict w, const float *restrict y,
                   const float *restrict sy, int n,
                   float *restrict o0, float *restrict o1);
static inline float dot_q8s(const Tensor *restrict W, const float *restrict x,
                            int row);

static inline float cwen_backend_gemv_row(const Tensor *W, const float *x, int i);
static inline void cwen_backend_gemv(const Tensor *W, const float *restrict x, float *restrict y);
static inline void cwen_backend_gemv_add(const Tensor *W, const float *restrict x, float *restrict y);
static void CWEN_HOT cwen_backend_gemvb(const Tensor *Wt, const float *X, int xs,
                                        float *Y, int ys, int B);
static void CWEN_HOT cwen_backend_gemv_dual_same_shape(
  const Tensor *Wa, const Tensor *Wb, const float *restrict x,
  float *restrict ya, float *restrict yb);
static void CWEN_HOT cwen_backend_gemvb_dual_same_shape(
  const Tensor *Wa, const Tensor *Wb, const float *X, int xs,
  float *YA, int yas, float *YB, int ybs, int B);
static void cwen_backend_gemv_lm_head_n(const float *restrict xv, float *restrict yv, int M_lim);
static void cwen_backend_gemv_lm_head(const float *restrict xv, float *restrict yv);
static void cwen_backend_gemvb_lm_head_n(const float *X, float *Y, int B, int M_lim);
static void cwen_backend_gemvb_lm_head(const float *X, float *Y, int B);

#endif

#if defined(CWEN_BACKEND_IMPLEMENTATION) && !defined(CWEN_BACKEND_IMPLEMENTATION_H)
#define CWEN_BACKEND_IMPLEMENTATION_H

#if defined(__AVX2__)
#include "cwen_x86.h"
#define cwen_backend_rmsnorm cwen_x86_rmsnorm
#define cwen_backend_residual_add cwen_x86_residual_add
#define cwen_backend_silu_mul cwen_x86_silu_mul
#define cwen_backend_silu_vec cwen_x86_silu_vec
#else
#include "cwen_scalar.h"
#define cwen_backend_rmsnorm cwen_scalar_rmsnorm
#define cwen_backend_residual_add cwen_scalar_residual_add
#define cwen_backend_silu_mul cwen_scalar_silu_mul
#define cwen_backend_silu_vec cwen_scalar_silu_vec
#endif

#if defined(CWEN_AVX512)
#define CWEN_BACKEND_MLP_STRIP 16
#define CWEN_BACKEND_MLP_FUSE_PREP 0
#define CWEN_BACKEND_MLP_PACKED_PAIRS 1
#elif defined(__AVX2__)
#define CWEN_BACKEND_MLP_STRIP 8
#define CWEN_BACKEND_MLP_FUSE_PREP 1
#define CWEN_BACKEND_MLP_PACKED_PAIRS 1
#else
#define CWEN_BACKEND_MLP_STRIP 1
#define CWEN_BACKEND_MLP_FUSE_PREP 0
#define CWEN_BACKEND_MLP_PACKED_PAIRS 0
#endif

#define cwen_backend_argmax argmax_of
#define cwen_backend_compute_sy_buf compute_sy_buf
#define cwen_backend_gemv_row_q8 gemv_row_q8
#define cwen_backend_dot_f32 dot_f32
#define cwen_backend_dot_f32_f16 dot_f32_f16
#define cwen_backend_dot_q4_0 dot_q4_0
#define cwen_backend_dot_q4_0_2row dot_q4_0_2row
#define cwen_backend_dot_q4_0_2row_q8 dot_q4_0_2row_q8
#define cwen_backend_dot_q4_0_4row_q8 dot_q4_0_4row_q8
#define cwen_backend_dot_q4_0_q8 dot_q4_0_q8
#define cwen_backend_dot_q4_0r4_4row dot_q4_0r4_4row
#define cwen_backend_dot_q4_0r4_4row_q8 dot_q4_0r4_4row_q8
#define cwen_backend_dot_q4_0rs dot_q4_0rs
#define cwen_backend_dot_q4_0rs_2mat dot_q4_0rs_2mat
#define cwen_backend_dot_q4_0rs_2row dot_q4_0rs_2row
#define cwen_backend_dot_q4_0rs_2row_q8 dot_q4_0rs_2row_q8
#define cwen_backend_dot_q4_0rs_q8 dot_q4_0rs_q8
#define cwen_backend_dot_q4_0rsi_2mat dot_q4_0rsi_2mat
#define cwen_backend_dot_q4_0rsi_2mat_2row_q8 dot_q4_0rsi_2mat_2row_q8
#define cwen_backend_dot_q4_0rsi_2mat_q8 dot_q4_0rsi_2mat_q8
#define cwen_backend_dot_q4_1 dot_q4_1
#define cwen_backend_dot_q4_1_2row dot_q4_1_2row
#define cwen_backend_dot_q4_1_2row_sy dot_q4_1_2row_sy
#define cwen_backend_dot_q4_1_4row_q8 dot_q4_1_4row_q8
#define cwen_backend_dot_q4_1_q8 dot_q4_1_q8
#define cwen_backend_dot_q4_1r4_4row dot_q4_1r4_4row
#define cwen_backend_dot_q4_1r4_4row_q8 dot_q4_1r4_4row_q8
#define cwen_backend_dot_q4_1r4_4row_sy dot_q4_1r4_4row_sy
#define cwen_backend_dot_q4_K dot_q4_K
#define cwen_backend_dot_q4_K_2row_q8k dot_q4_K_2row_q8k
#define cwen_backend_dot_q4_K_q8k dot_q4_K_q8k
#define cwen_backend_dot_q4_kr2_2row_q8k dot_q4_kr2_2row_q8k
#define cwen_backend_dot_q4_kr2_2row_sy dot_q4_kr2_2row_sy
#define cwen_backend_dot_q4_kr2_row dot_q4_kr2_row
#define cwen_backend_dot_q5_kr2_2row_q8k dot_q5_kr2_2row_q8k
#define cwen_backend_dot_q5_kr2_2row_sy dot_q5_kr2_2row_sy
#define cwen_backend_dot_q5_kr2_row dot_q5_kr2_row

static inline float cwen_backend_gemv_row(const Tensor *W, const float *x, int i) {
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

static inline void cwen_pf_w(const void *p) {
  if(g_no_pf) return;
  if(g_pf_t0) __builtin_prefetch(p,0,3);
  else __builtin_prefetch(p,0,0); /* NTA */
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

static inline void cwen_backend_gemv(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 0);
}
static inline void cwen_backend_gemv_add(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 1);
}

/* Batched gemv: Y[b*ys+j] = row j of W dotted against activation column b.
   Strip-chunked 2-row x B-col unpack-once kernels keep weights L1-hot across
   strips and share activation loads across row pairs on both AVX2 and AVX-512. */
static void CWEN_HOT
cwen_backend_gemvb(const Tensor *Wt, const float *X, int xs, float *Y, int ys, int B) {
  if(B==1){ cwen_backend_gemv(Wt,X,Y); return; }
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
    for(int b=0;b<B;b++,xb+=xs) Y[(size_t)b*ys+i]=cwen_backend_gemv_row(Wt,xb,i);
  }
}

/* Two same-shape mats over one activation, row-locked: an interleaved CWENR v4
   pair (single data blob, A|B halves) or two split Q4_0RS streams. */
static inline int dual_mat_ok(const Tensor *Wa, const Tensor *Wb) {
  return (Wa->type==T_Q4_0RSI && Wb->type==T_Q4_0RSI && Wa->data==Wb->data) ||
         (Wa->type==T_Q4_0RS && Wb->type==T_Q4_0RS);
}

static void CWEN_HOT
cwen_backend_gemv_dual_same_shape(const Tensor *Wa, const Tensor *Wb,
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
cwen_backend_gemvb_dual_same_shape(const Tensor *Wa, const Tensor *Wb,
                      const float *X, int xs,
                      float *YA, int yas, float *YB, int ybs, int B) {
  if(B==1){ cwen_backend_gemv_dual_same_shape(Wa,Wb,X,YA,YB); return; }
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


static void cwen_backend_gemv_lm_head_n(const float *restrict xv, float *restrict yv, int M_lim) {
  Tensor out_w=output;
  int lim=out_w.ne1;
  if(M_lim>0 && M_lim<lim){ lim=(M_lim & ~3); if(lim<4) lim=4; out_w.ne1=lim; }
  if(!g_streaming){
    cwen_backend_gemv(&out_w, xv, yv);
    for(int r=lim;r<V;r++) yv[r]=-INFINITY;
    return;
  }
  const int strip=8192;
  size_t rb=row_bytes(out_w.type, out_w.ne0);
  if(!rb || out_w.type==T_Q4_0RS || out_w.type==T_Q4_0RSI){
    cwen_backend_gemv(&out_w, xv, yv);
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
      cwen_backend_gemv(&sub, xv, yv+r);
    }
    madvise_tensor(&sub, MADV_DONTNEED);
    fadvise_tensor(&sub, POSIX_FADV_DONTNEED);
  }
  for(int r=lim;r<V;r++) yv[r]=-INFINITY;
}

static void cwen_backend_gemv_lm_head(const float *restrict xv, float *restrict yv) {
  cwen_backend_gemv_lm_head_n(xv, yv, 0);
}

static void cwen_backend_gemvb_lm_head_n(const float *X, float *Y, int B, int M_lim) {
  Tensor out_w=output;
  int lim=out_w.ne1;
  if(M_lim>0 && M_lim<lim){ lim=(M_lim & ~3); if(lim<4) lim=4; out_w.ne1=lim; }
  if(!g_streaming){
    cwen_backend_gemvb(&out_w, X, H, Y, V, B);
    for(int b=0;b<B;b++) for(int r=lim;r<V;r++) Y[(size_t)b*V+r]=-INFINITY;
    return;
  }
  const int strip=8192;
  size_t rb=row_bytes(out_w.type, out_w.ne0);
  if(!rb || out_w.type==T_Q4_0RS || out_w.type==T_Q4_0RSI){
    cwen_backend_gemvb(&out_w, X, H, Y, V, B);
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
    cwen_backend_gemvb(&sub, X, H, Y+r, V, B);
    madvise_tensor(&sub, MADV_DONTNEED);
    fadvise_tensor(&sub, POSIX_FADV_DONTNEED);
  }
  for(int b=0;b<B;b++) for(int r=lim;r<V;r++) Y[(size_t)b*V+r]=-INFINITY;
}

static void cwen_backend_gemvb_lm_head(const float *X, float *Y, int B) {
  cwen_backend_gemvb_lm_head_n(X, Y, B, 0);
}

#endif
