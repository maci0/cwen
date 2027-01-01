#ifndef CWEN_SCALAR_H
#define CWEN_SCALAR_H

/* Fast sigmoid: clipped rational approx (idea FAST_SILU). Quality-rejected
   (broke the argmax chain); reachable only via the flag. */
static inline __attribute__((unused)) float sigmoid_fast(float x) {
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
static float softplus(float x) { return x>20.f ? x : log1pf(expf(x)); }
static float sigmoid(float x) {
#if CWEN_IDEA_FAST_SILU
  return sigmoid_fast(x);
#else
  return 1.f/(1.f+expf(-x));
#endif
}

#if !defined(__AVX2__)
static float CWEN_HOT
dot_q4_0(const block_q4_0 *restrict x, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++) {
    float d=f16_to_f32(x[i].d); const float *yy=y+i*QK4;
    sum += dot_nib16(x[i].qs,d,yy);
  }
  return sum;
}

static float CWEN_HOT
dot_q4_1(const block_q4_1 *restrict x, const float *restrict y, int n) {
  assert(n%QK4==0); int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++) {
    float d=f16_to_f32(x[i].d), m=f16_to_f32(x[i].m); const float *yy=y+i*QK4;
    for(int j=0;j<QK4/2;j++) {
      int x0=x[i].qs[j]&0xF, x1=x[i].qs[j]>>4;
      sum += (x0*d+m)*yy[j] + (x1*d+m)*yy[j+QK4/2];
    }
  }
  return sum;
}

static float CWEN_HOT
dot_q8_0(const block_q8_0 *restrict w, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(w[i].d); const float *yy=y+i*QK4;
    for(int j=0;j<32;j++) sum += (float)w[i].qs[j]*d*yy[j];
  }
  return sum;
}
static float dot_f32(const float *restrict w, const float *restrict x, int n) {
  float s=0; for(int i=0;i<n;i++) s+=w[i]*x[i]; return s;
}

static void cwen_scalar_rmsnorm(float *o, const float *x, const float *w, int n) {
  double ss=0.0;
  for(int i=0;i<n;i++) ss+=(double)x[i]*(double)x[i];
  float s=(float)(1.0/sqrt(ss/(double)n+(double)RMS_EPS));
  for(int i=0;i<n;i++) o[i]=w[i]*x[i]*s;
}

static inline void cwen_scalar_residual_add(float *dst, const float *delta, int n) {
  for(int i=0;i<n;i++) dst[i]+=delta[i];
}

/* silu(a)*b into a, serial by default (NO_SILU_OMP=1): GOMP fork > elementwise work. */
static inline void cwen_scalar_silu_mul(float *a, const float *b, int n) {
#if !CWEN_IDEA_NO_SILU_OMP
  if(n>=1024){
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i=0;i<n;i++) a[i]=silu_one(a[i])*b[i];
    return;
  }
#endif
  for(int i=0;i<n;i++) a[i]=silu_one(a[i])*b[i];
}

static inline __attribute__((unused)) void cwen_scalar_silu_vec(float *restrict x, int n) {
  for(int i=0;i<n;i++) x[i]=silu_one(x[i]);
}
#endif

#endif
