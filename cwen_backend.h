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

static void CWEN_HOT
gemv_impl(const Tensor *W, const float *restrict x, float *restrict y, int accum);

static inline void cwen_backend_gemv(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 0);
}
static inline void cwen_backend_gemv_add(const Tensor *W, const float *restrict x, float *restrict y) {
  gemv_impl(W, x, y, 1);
}

#endif
