#ifndef CWEN_X86_H
#define CWEN_X86_H

#include "cwen_scalar.h"

/* Dual-acc FMA chains with scale factoring; NTA prefetch for streaming W. */
static inline __attribute__((unused)) float __attribute__((hot))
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
#endif

static float CWEN_HOT
dot_q4_0(const block_q4_0 *restrict x, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
#if defined(CWEN_AVX512)
  return dot_q4_0_avx512(x,y,nb);
#elif defined(__AVX2__)
  return dot_q4_0_avx(x,y,nb);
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
#endif
}

static void cwen_x86_rmsnorm(float *o, const float *x, const float *w, int n) {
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
#endif
}

/* residual: x += delta  (static inline, globals or pointers) */
static inline void cwen_x86_residual_add(float *dst, const float *delta, int n) {
#if defined(CWEN_AVX512)
  for(int i=0;i<n;i+=16)
    store_pad16(dst,n,i,_mm512_add_ps(load_pad16(dst,n,i),load_pad16(delta,n,i)));
#elif defined(__AVX2__)
  int i=0;
  for(;i+8<=n;i+=8)
    _mm256_storeu_ps(dst+i,_mm256_add_ps(_mm256_loadu_ps(dst+i),_mm256_loadu_ps(delta+i)));
  for(;i<n;i++) dst[i]+=delta[i];
#endif
}

/* silu(a)*b into a, serial by default (NO_SILU_OMP=1): GOMP fork > elementwise work. */
static inline void cwen_x86_silu_mul(float *a, const float *b, int n) {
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
#endif
}

static inline __attribute__((unused)) void cwen_x86_silu_vec(float *restrict x, int n) {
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
#endif
}

#endif
