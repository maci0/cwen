#ifndef CWEN_X86_H
#define CWEN_X86_H

#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#include "cwen_scalar.h"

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
static inline __attribute__((unused)) __m256 sigmoid256(__m256 x) {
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

#if defined(__F16C__)
static inline float f16_fast(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
static inline uint16_t f32_to_f16(float x) {
  return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT));
}
#endif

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
#endif
  }
}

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
#endif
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

static inline void compute_sy_buf(const float *restrict x, float *restrict sy, int n32) {
  for(int b=0;b<n32;b++){
    const float *xx=x+(size_t)b*32;
#if defined(__AVX2__)
    __m256 s0=_mm256_add_ps(_mm256_loadu_ps(xx+0),_mm256_loadu_ps(xx+8));
    __m256 s1=_mm256_add_ps(_mm256_loadu_ps(xx+16),_mm256_loadu_ps(xx+24));
    sy[b]=hsum256(_mm256_add_ps(s0,s1));
#endif
  }
}

#if defined(__AVX2__)
static inline __attribute__((unused)) void i8x16_to_f32x16(__m128i a, __m256 *o0, __m256 *o1) {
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
static inline __attribute__((unused)) __m256 q4_1_nib_dot_y4_avx2(__m128i q, __m128i m4,
                                          __m256 y0, __m256 y1, __m256 y2, __m256 y3) {
  __m128i lo=_mm_and_si128(q,m4);
  __m128i hi=_mm_and_si128(_mm_srli_epi16(q,4),m4);
  __m256 t0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),y2,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),y0));
  __m256 t1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),y3,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),y1));
  return _mm256_add_ps(t0,t1);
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

#if defined(__AVX2__)
/* Assemble one 16-weight Q6_K scale group as signed int8 in [-32..31]:
   nibble of qv (hi=0 low, 1 high) joined with 2-bit field at shift sh of hv. */
static inline __m128i q6k_i8(__m128i qv, __m128i hv, int hi, int sh) {
  const __m128i lo=_mm_and_si128(hi?_mm_srli_epi16(qv,4):qv,_mm_set1_epi8(0x0F));
  const __m128i h2=_mm_and_si128(_mm_srli_epi16(hv,sh),_mm_set1_epi8(0x03));
  return _mm_sub_epi8(_mm_or_si128(lo,_mm_slli_epi16(h2,4)),_mm_set1_epi8(32));
}
static inline __attribute__((unused)) __m256 q6k_grp_dot_avx2(__m128i qv, __m128i hv, int hi, int sh,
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
static inline __attribute__((unused)) void quant_q8_0_blk32_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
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

#if defined(__AVX2__)
/* Exact signed int8 x int8 -> 8x int32 dot (handles -128 exactly via sign_epi8). */
static inline __m256i i8_i8_dot32_i32(__m256i a, __m256i b, __m256i ones16) {
  __m256i ax=_mm256_sign_epi8(a, a);
  __m256i bx=_mm256_sign_epi8(b, a);
  return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, bx), ones16);
}
#endif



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

/* ---- On-the-fly Q8_0 activation quantization + integer dot (CWEN_FAST_INT8=1) ----
   Unsigned weight nibbles/6-bit values (u in [0..15] or [0..63]) x signed int8
   activations (q in [-127..127]) via vpmaddubsw+vpmaddwd (AVX2) or vpdpbusd
   (AVX-512 VNNI). Max pairwise sum is 63*127*2 = 16002 < 32767: zero int16
   overflow, zero sign-flip overhead. Zero-point offset (-8 or -32) is folded
   via precomputed per-block activation sums dsum8 / dsum32_{lo,hi}. */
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
#endif
}

static void __attribute__((unused)) CWEN_HOT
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
#endif
}

/* ---- Native GGML Q4_K (type 12, Unsloth Dynamic 3.0/3.1 UD-Q4_K_XL) & CWENR v5 Q4_KR2 ---- */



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
#endif
}

/* ---- CWENR v5 Q5_KR2 (48 ssm_out layers + Unsloth Q5_K): 1 sequential stream, zero 6-bit scale unpack ---- */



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

/* Single-row GEMV using pre-quantized Q8_0 activations when available. */
static inline float
gemv_row_q8(const Tensor *W, const float *restrict x,
            const block_q8_act *restrict qx, int i) {
  if(!qx) return cwen_backend_gemv_row(W,x,i);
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
      return cwen_backend_gemv_row(W,x,i);
  }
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

static inline float vec_norm2_128(const float *a) {
#if defined(__AVX2__)
  __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
  for(int j=0;j<LSD;j+=16){
    __m256 v0=_mm256_loadu_ps(a+j), v1=_mm256_loadu_ps(a+j+8);
    s0=_mm256_fmadd_ps(v0,v0,s0);
    s1=_mm256_fmadd_ps(v1,v1,s1);
  }
  return hsum256(_mm256_add_ps(s0,s1));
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

static inline void gdn_head_f32(float *Sh, const float *q, const float *k,
                                const float *v, const float *wn, const float *z,
                                float g, float beta_h, float scale, float *oh,
                                float *drift_out) {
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
    if(drift_out!=NULL){
      __m512 dn=_mm512_fmadd_ps(d0,d0,_mm512_fmadd_ps(d1,d1,_mm512_fmadd_ps(d2,d2,_mm512_fmadd_ps(d3,d3,
                _mm512_fmadd_ps(d4,d4,_mm512_fmadd_ps(d5,d5,_mm512_fmadd_ps(d6,d6,_mm512_mul_ps(d7,d7))))))));
      *drift_out=_mm512_reduce_add_ps(dn);
    }
    /* Pass B: update Sh row-major + accumulate o in regs if out!=NULL. */
    if(oh){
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
    if(drift_out!=NULL) *drift_out=vec_norm2_128(delta);
    /* Pass B: row-major 2-row fused Sh update + o accumulation + gated RMSNorm. */
    if(oh){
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
#endif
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

static inline void conv1d_update_channels(const float *kw, float *s0,
    const float *s1, const float *s2, float *qkv_mixed) {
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
#endif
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

static inline double exp_sum_f32(float *restrict at, int n, float m_new) {
  double sum=0.0;
  int j=0;
#if defined(CWEN_AVX512)
  __m512 vmx=_mm512_set1_ps(m_new);
  __m512d vs0=_mm512_setzero_pd(), vs1=_mm512_setzero_pd();
  for(;j+16<=n;j+=16){
    __m512 ev=exp512(_mm512_sub_ps(_mm512_loadu_ps(at+j),vmx));
    _mm512_storeu_ps(at+j,ev);
    vs0=_mm512_add_pd(vs0,_mm512_cvtps_pd(_mm512_castps512_ps256(ev)));
    vs1=_mm512_add_pd(vs1,_mm512_cvtps_pd(_mm512_extractf32x8_ps(ev,1)));
  }
  sum=_mm512_reduce_add_pd(_mm512_add_pd(vs0,vs1));
#elif defined(__AVX2__)
  __m256 vmx=_mm256_set1_ps(m_new);
  __m256d vs0=_mm256_setzero_pd(), vs1=_mm256_setzero_pd();
  for(;j+8<=n;j+=8){
    __m256 ev=exp256(_mm256_sub_ps(_mm256_loadu_ps(at+j),vmx));
    _mm256_storeu_ps(at+j,ev);
    vs0=_mm256_add_pd(vs0,_mm256_cvtps_pd(_mm256_castps256_ps128(ev)));
    vs1=_mm256_add_pd(vs1,_mm256_cvtps_pd(_mm256_extractf128_ps(ev,1)));
  }
  sum=hsum256d(_mm256_add_pd(vs0,vs1));
#endif
  for(;j<n;j++){ float ev=expf(at[j]-m_new); at[j]=ev; sum+=(double)ev; }
  return sum;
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
#endif
}

static inline void cwen_backend_rope_rotate(float *q, int n_heads, const float *C, const float *S, int npairs) {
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
#endif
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

/* paired split-Q8 dual dot: physical rows [2r]=A, [2r+1]=B share x loads */
static inline void cwen_backend_q8si_row(const Tensor *restrict W, int r,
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
#endif
}


#if defined(__AVX2__) && !defined(CWEN_AVX512)
static inline void cwen_backend_quant_q8_0_blk32(const float *hbuf, block_q8_act *dst) {
  quant_q8_0_blk32_avx2(_mm256_load_ps(hbuf+ 0),_mm256_load_ps(hbuf+ 8),
                        _mm256_load_ps(hbuf+16),_mm256_load_ps(hbuf+24),dst);
}
#endif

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
