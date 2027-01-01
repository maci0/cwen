#ifndef CWEN_BACKEND_H
#define CWEN_BACKEND_H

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
