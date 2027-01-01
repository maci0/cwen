#ifndef CWEN_X86_H
#define CWEN_X86_H

#include "cwen_scalar.h"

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
