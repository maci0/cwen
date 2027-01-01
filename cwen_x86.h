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

#if defined(CWEN_AVX512)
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
#endif
}

/* Two Q4_0 rows, one pass over activation y (halves y loads). */
static void CWEN_HOT
dot_q4_0_2row(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb __attribute__((unused))=n/QK4;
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

/* Two Q4_1 rows with precomputed per-block sum_y[nb]: eliminates vector m broadcasts
   and cuts 25% of vector FP ops on ffn_down. */
static void CWEN_HOT
dot_q4_1_2row_sy(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb __attribute__((unused))=n/QK4;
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
#endif
}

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
  int nb __attribute__((unused))=n/QK4;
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
  int nb __attribute__((unused))=n/QK4;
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
  int nb __attribute__((unused))=n/QK4;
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
#endif
}

/* Pre-unpacked CWENR v5 Q6_KRS 2-row exact FP32 dot (halves activation loads). */
static void CWEN_HOT
dot_q6_krs_2row(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                const float *restrict y, int n,
                float *restrict o0, float *restrict o1) {
  int nb __attribute__((unused))=n/QK_K;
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
