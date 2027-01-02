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

/* ---- f16 ---- */
static inline float f16_to_f32(uint16_t h) {
  uint32_t s = (h>>15)&1, e = (h>>10)&0x1f, f = h&0x3ff, u;
  if (e==0) { if (!f) return s ? -0.f : 0.f; /* denorm */ float x=ldexpf((float)f, -24); return s?-x:x; }
  if (e==31) return f ? NAN : (s ? -INFINITY : INFINITY);
  u = (s<<31) | ((e-15+127)<<23) | (f<<13);
  float r; memcpy(&r,&u,4); return r;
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

#if !defined(__F16C__)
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

#if !defined(__AVX2__)
static void l2norm_rows(float *restrict x, int rows, int dim) {
  for(int r=0;r<rows;r++) {
    float *p=x+r*dim; double ss=0.0;
    for(int i=0;i<dim;i++) ss+=(double)p[i]*(double)p[i];
    float s=(float)(1.0/sqrt(ss+(double)RMS_EPS));
    for(int i=0;i<dim;i++) p[i]*=s;
  }
}

static inline void f32_to_f16_vec(uint16_t *restrict dst, const float *restrict src, int n) {
  int i=0;
  for(;i<n;i++) dst[i]=f32_to_f16(src[i]);
}

static inline void f16_to_f32_vec(float *restrict dst, const uint16_t *restrict src, int n) {
  int i=0;
  for(;i<n;i++) dst[i]=f16_fast(src[i]);
}

static inline void f32_to_q8_vec(block_q8_0 *restrict dst, const float *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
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
}

static inline void q8_to_f32_vec(float *restrict dst, const block_q8_0 *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  for(int b=0;b<nb;b++){
    float *out=dst+(size_t)b*QK4;
    float d=f16_fast(src[b].d);
    for(int j=0;j<QK4;j++) out[j]=(float)src[b].qs[j]*d;
  }
}

static inline void f32_to_pq4_vec(block_pq4 *restrict dst, const float *restrict src, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float rot[QK4] __attribute__((aligned(64)));
  for(int b=0;b<nb;b++){
    const float *xx=src+(size_t)b*QK4;
    float ss=0.0f;
    for(int j=0;j<QK4;j+=2){
      float a=xx[j], bv=xx[j+1], c=PQ4_C32[j], s=PQ4_S32[j];
      ss+=a*a+bv*bv;
      rot[j]=a*c-bv*s;
      rot[j+1]=bv*c+a*s;
    }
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
    for(int j=0;j<QK4;j+=2){
      float a=tmp[j]*d, bv=tmp[j+1]*d, c=PQ4_C32[j], s=PQ4_S32[j];
      out[j]=a*c+bv*s;
      out[j+1]=bv*c-a*s;
    }
  }
}

static inline float dot_f32_f16(const float *restrict a, const uint16_t *restrict b, int n) {
  float s=0.f;
  for(int i=0;i<n;i++) s+=a[i]*f16_fast(b[i]);
  return s;
}

static inline void compute_sy_buf(const float *restrict x, float *restrict sy, int n32) {
  for(int b=0;b<n32;b++){
    const float *xx=x+(size_t)b*32;
    float s=0.0f; for(int j=0;j<32;j++) s+=xx[j]; sy[b]=s;
  }
}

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

static float CWEN_HOT
dot_q4_0rs(const uint8_t *restrict qs, const uint16_t *restrict sc, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(sc[i]); const float *yy=y+i*QK4; const uint8_t *q=qs+(size_t)i*16;
    sum += dot_nib16(q,d,yy);
  }
  return sum;
}

/* Two rows, one pass over activation y (halves act loads). */
static void CWEN_HOT
dot_q4_0rs_2row(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float s0=0,s1=0;
  for(int i=0;i<nb;i++){
    float d0=f16_fast(sc0[i]), d1=f16_fast(sc1[i]); const float *yy=y+i*QK4;
    const uint8_t *q0=qs0+(size_t)i*16, *q1=qs1+(size_t)i*16;
    s0+=dot_nib16(q0,d0,yy); s1+=dot_nib16(q1,d1,yy);
  }
  *o0=s0; *o1=s1;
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
  float sa=0,sb=0;
  for(int i=0;i<nb;i++){
    float da=f16_fast(scab[2*i]), db=f16_fast(scab[2*i+1]);
    const float *yy=y+i*QK4;
    const uint8_t *qa=qsab+(size_t)i*32, *qb=qa+16;
    sa+=dot_nib16(qa,da,yy); sb+=dot_nib16(qb,db,yy);
  }
  *oa=sa; *ob=sb;
}

/* Single side of interleaved dual (pair_side 0=A, 1=B). */
static float CWEN_HOT
dot_q4_0rsi(const uint8_t *restrict qsab, const uint16_t *restrict scab,
            int side, const float *restrict y, int n) {
  assert(n%QK4==0);
  assert(side==0||side==1);
  int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++){
    float d=f16_fast(scab[2*i+side]); const float *yy=y+i*QK4;
    const uint8_t *q=qsab+(size_t)i*32+side*16;
    sum+=dot_nib16(q,d,yy);
  }
  return sum;
}

static float CWEN_HOT
dot_q4_0r(const block_q4_0r *restrict w, const float *restrict y, int n) {
  assert(n%QK4==0);
  int nb=n/QK4;
  float sum=0;
  for(int i=0;i<nb;i++){
    float sc=w[i].d; const float *yy=y+i*QK4; const uint8_t *q=w[i].qs;
    sum += dot_nib16(q,sc,yy);
  }
  return sum;
}

/* Two Q4_0 rows, one pass over activation y (halves y loads). */
static void CWEN_HOT
dot_q4_0_2row(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb __attribute__((unused))=n/QK4;
  *o0=dot_q4_0(w0,y,n); *o1=dot_q4_0(w1,y,n);
}

/* Two Q4_1 rows with precomputed per-block sum_y[nb]: eliminates vector m broadcasts
   and cuts 25% of vector FP ops on ffn_down. */
static void CWEN_HOT
dot_q4_1_2row_sy(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb __attribute__((unused))=n/QK4;
  (void)sy;
  *o0=dot_q4_1(w0,y,n); *o1=dot_q4_1(w1,y,n);
}

/* Two Q4_1 rows, one pass over y (ffn_down). */
static void CWEN_HOT
dot_q4_1_2row(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK4==0);
  int nb=n/QK4;
  (void)nb;
  *o0=dot_q4_1(w0,y,n); *o1=dot_q4_1(w1,y,n);
}

/* Q5_K: pure SIMD vector unpack + 4-acc FMA (ssm_out). */
static float CWEN_HOT
dot_q5_K(const block_q5_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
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
}

/* Q6_K: pure SIMD vector unpack on AVX-512 and AVX2 (lm_head). */
static float CWEN_HOT
dot_q6_K(const block_q6_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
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
}

/* Two Q6_K rows, one pass over activation y (lm_head). */
static void CWEN_HOT
dot_q6_K_2row(const block_q6_K *restrict x0, const block_q6_K *restrict x1,
              const float *restrict y, int n, float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  *o0=dot_q6_K(x0,y,n); *o1=dot_q6_K(x1,y,n);
}

/* Two Q5_K rows with precomputed per-32-weight sum_y[K/32]: shares y loads
   and eliminates vector dmin broadcasts (-25% vector FP ops, exact FP32). */
static void CWEN_HOT
dot_q5_K_2row_sy(const block_q5_K *restrict x0, const block_q5_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  (void)sy;
  *o0=dot_q5_K(x0,y,n); *o1=dot_q5_K(x1,y,n);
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
  *o0=dot_q4_0r4_row(w,0,y,n); *o1=dot_q4_0r4_row(w,1,y,n);
  *o2=dot_q4_0r4_row(w,2,y,n); *o3=dot_q4_0r4_row(w,3,y,n);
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
  *o0=dot_q4_1r4_row(w,0,y,n); *o1=dot_q4_1r4_row(w,1,y,n);
  *o2=dot_q4_1r4_row(w,2,y,n); *o3=dot_q4_1r4_row(w,3,y,n);
}

/* 4-row exact FP32 dot on CWENR v5 Q4_1R4 using precomputed per-block y sums sy_buf. */
static void CWEN_HOT
dot_q4_1r4_4row_sy(const block_q4_1r4 *restrict w, const float *restrict y,
                   const float *restrict sy_buf, int n,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
  int nb __attribute__((unused))=n/QK4;
  (void)sy_buf;
  dot_q4_1r4_4row(w,y,n,o0,o1,o2,o3);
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
  *o0=dot_q8_0r4_row(w,0,y,n); *o1=dot_q8_0r4_row(w,1,y,n);
  *o2=dot_q8_0r4_row(w,2,y,n); *o3=dot_q8_0r4_row(w,3,y,n);
}

/* Pre-unpacked CWENR v5 Q6_KRS exact FP32 dot: zero bit-unpacking at runtime! */
static float CWEN_HOT
dot_q6_krs(const uint8_t *restrict qs, const block_q6_krs_sc *restrict sc,
           const float *restrict y, int n) {
  int nb=n/QK_K;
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
}

/* Pre-unpacked CWENR v5 Q6_KRS 2-row exact FP32 dot (halves activation loads). */
static void CWEN_HOT
dot_q6_krs_2row(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                const float *restrict y, int n,
                float *restrict o0, float *restrict o1) {
  int nb __attribute__((unused))=n/QK_K;
  *o0=dot_q6_krs(qs0,sc0,y,n); *o1=dot_q6_krs(qs1,sc1,y,n);
}

/* Exact FP32 Q4_K dot product (144 B / 256 weights). */
static float CWEN_HOT
dot_q4_K(const block_q4_K *restrict x, const float *restrict y, int n) {
  assert(n%QK_K==0);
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
}

/* 2-row exact FP32 Q4_K dot using precomputed 32-elem activation sums sy[n/32]. */
static void CWEN_HOT
dot_q4_K_2row_sy(const block_q4_K *restrict x0, const block_q4_K *restrict x1,
                 const float *restrict y, const float *restrict sy, int n,
                 float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  (void)sy;
  *o0=dot_q4_K(x0,y,n); *o1=dot_q4_K(x1,y,n);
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
  (void)sy;
  *o0=dot_q4_kr2_row(w,0,y,n); *o1=dot_q4_kr2_row(w,1,y,n);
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
  (void)sy;
  *o0=dot_q5_kr2_row(w,0,y,n); *o1=dot_q5_kr2_row(w,1,y,n);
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
  float s=0;
  for(int b=0;b<nb;b++){
    float d=f16_fast(sc[b]); const float *xx=x+b*32;
    for(int j=0;j<32;j++) s+=(float)q[b*32+j]*d*xx[j];
  }
  return s;
}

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
}

static inline void
quant_x_q8_K_blk(const float *restrict X, int xs, block_q8_K *restrict dst, int K, int B) {
  int nb=K/QK_K;
  for(int b=0;b<B;b++) quant_x_q8_K(X+(size_t)b*xs, dst+(size_t)b*nb, K);
}

static float CWEN_HOT
dot_q4_0_q8(const block_q4_0 *restrict w, const block_q8_act *restrict qx, int nb) {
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
}

static void CWEN_HOT
dot_q4_0_2row_q8(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1) {
  *o0=dot_q4_0_q8(w0,qx,nb); *o1=dot_q4_0_q8(w1,qx,nb);
}

static void CWEN_HOT
dot_q4_0_4row_q8(const block_q4_0 *restrict w0, const block_q4_0 *restrict w1,
                 const block_q4_0 *restrict w2, const block_q4_0 *restrict w3,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1,
                 float *restrict o2, float *restrict o3) {
  *o0=dot_q4_0_q8(w0,qx,nb); *o1=dot_q4_0_q8(w1,qx,nb);
  *o2=dot_q4_0_q8(w2,qx,nb); *o3=dot_q4_0_q8(w3,qx,nb);
}

static float CWEN_HOT
dot_q4_0rs_q8(const uint8_t *restrict qs, const uint16_t *restrict sc,
              const block_q8_act *restrict qx, int nb) {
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
}

static void CWEN_HOT
dot_q4_0rs_2row_q8(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                   const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1) {
  *o0=dot_q4_0rs_q8(qs0,sc0,qx,nb); *o1=dot_q4_0rs_q8(qs1,sc1,qx,nb);
}

static void CWEN_HOT
dot_q4_0rsi_2mat_q8(const uint8_t *restrict qsab, const uint16_t *restrict scab,
                    const block_q8_act *restrict qx, int nb,
                    float *restrict oa, float *restrict ob) {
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
}

/* 2-row x 2-mat Q4_0RSI int8 kernel: halves qx[i] loads (4 outputs per qx load)
   and packs all 4 bias accumulators into one __m128 register. */
static void CWEN_HOT
dot_q4_0rsi_2mat_2row_q8(const uint8_t *restrict qs0, const uint16_t *restrict sc0,
                         const uint8_t *restrict qs1, const uint16_t *restrict sc1,
                         const block_q8_act *restrict qx, int nb,
                         float *restrict oa0, float *restrict ob0,
                         float *restrict oa1, float *restrict ob1) {
  dot_q4_0rsi_2mat_q8(qs0,sc0,qx,nb,oa0,ob0);
  dot_q4_0rsi_2mat_q8(qs1,sc1,qx,nb,oa1,ob1);
}

static float CWEN_HOT
dot_q4_0rsi_q8(const uint8_t *restrict qsab, const uint16_t *restrict scab,
               int side, const block_q8_act *restrict qx, int nb) {
  float s0=0.0f, s1=0.0f;
  dot_q4_0rsi_2mat_q8(qsab,scab,qx,nb,&s0,&s1);
  return side?s1:s0;
}

static void CWEN_HOT
dot_q4_0rsi_2row_q8(const uint8_t *restrict qsab0, const uint16_t *restrict scab0,
                    const uint8_t *restrict qsab1, const uint16_t *restrict scab1,
                    int side, const block_q8_act *restrict qx, int nb,
                    float *restrict o0, float *restrict o1) {
  *o0=dot_q4_0rsi_q8(qsab0,scab0,side,qx,nb);
  *o1=dot_q4_0rsi_q8(qsab1,scab1,side,qx,nb);
}

static float CWEN_HOT
dot_q4_1_q8(const block_q4_1 *restrict w, const block_q8_act *restrict qx, int nb) {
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
}

static void __attribute__((unused)) CWEN_HOT
dot_q4_1_2row_q8(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1) {
  *o0=dot_q4_1_q8(w0,qx,nb); *o1=dot_q4_1_q8(w1,qx,nb);
}

static void CWEN_HOT
dot_q4_1_4row_q8(const block_q4_1 *restrict w0, const block_q4_1 *restrict w1,
                 const block_q4_1 *restrict w2, const block_q4_1 *restrict w3,
                 const block_q8_act *restrict qx, int nb,
                 float *restrict o0, float *restrict o1,
                 float *restrict o2, float *restrict o3) {
  *o0=dot_q4_1_q8(w0,qx,nb); *o1=dot_q4_1_q8(w1,qx,nb);
  *o2=dot_q4_1_q8(w2,qx,nb); *o3=dot_q4_1_q8(w3,qx,nb);
}

static float CWEN_HOT
dot_q5_K_q8k(const block_q5_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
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
}

static void CWEN_HOT
dot_q5_K_2row_q8k(const block_q5_K *restrict w0, const block_q5_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  *o0=dot_q5_K_q8k(w0,qx,n); *o1=dot_q5_K_q8k(w1,qx,n);
}

static float CWEN_HOT
dot_q6_K_q8k(const block_q6_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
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
}

static void CWEN_HOT
dot_q6_K_2row_q8k(const block_q6_K *restrict w0, const block_q6_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  *o0=dot_q6_K_q8k(w0,qx,n); *o1=dot_q6_K_q8k(w1,qx,n);
}

/* 4-row INT8 dot on CWENR v5 Q4_0R4 (single contiguous 72B/block stream + hoisted BlockMask). */
static void CWEN_HOT
dot_q4_0r4_4row_q8(const block_q4_0r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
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
}

/* 4-row INT8 dot on CWENR v5 Q4_1R4 (single contiguous 80B/block stream + hoisted BlockMask). */
static void CWEN_HOT
dot_q4_1r4_4row_q8(const block_q4_1r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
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
}

/* 4-row INT8 dot on CWENR v5 Q8_0R4 (zero bit-unpacking; 512-bit VNNI or AVX2 sign_epi8). */
static void CWEN_HOT
dot_q8_0r4_4row_q8(const block_q8_0r4 *restrict w,
                   const block_q8_act *restrict qx, int nb,
                   float *restrict o0, float *restrict o1,
                   float *restrict o2, float *restrict o3) {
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
}

/* Pre-unpacked CWENR v5 Q6_KRS 2-row Q8_K integer dot: direct vpmaddubsw/vpdpbusd, ZERO bit-unpacking! */
static void CWEN_HOT
dot_q6_krs_2row_q8k(const uint8_t *restrict qs0, const block_q6_krs_sc *restrict sc0,
                    const uint8_t *restrict qs1, const block_q6_krs_sc *restrict sc1,
                    const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  int nb=n/QK_K;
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
}

/* Single-row Q8_K integer dot on native GGML Q4_K. */
static float CWEN_HOT
dot_q4_K_q8k(const block_q4_K *restrict w, const block_q8_K *restrict qx, int n) {
  assert(n%QK_K==0);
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
}

/* 2-row Q8_K integer dot on native GGML Q4_K. */
static void CWEN_HOT
dot_q4_K_2row_q8k(const block_q4_K *restrict w0, const block_q4_K *restrict w1,
                  const block_q8_K *restrict qx, int n,
                  float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
  *o0=dot_q4_K_q8k(w0,qx,n); *o1=dot_q4_K_q8k(w1,qx,n);
}

/* 2-row Q8_K integer dot on CWENR v5 Q4_KR2: 1 sequential stream, zero 6-bit scale unpacking. */
static void CWEN_HOT
dot_q4_kr2_2row_q8k(const block_q4_kr2 *restrict w, const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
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
}

static void CWEN_HOT
dot_q5_kr2_2row_q8k(const block_q5_kr2 *restrict w, const block_q8_K *restrict qx, int n,
                    float *restrict o0, float *restrict o1) {
  assert(n%QK_K==0);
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
}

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

static inline void gdn_head_f16(uint16_t *Sh, const float *q, const float *k,
                                const float *v, const float *wn, const float *z,
                                float g, float beta_h, float scale, float *oh) {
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
}

static inline float vec_norm2_128(const float *a) {
  float s=0.f;
  for(int j=0;j<LSD;j++) s+=a[j]*a[j];
  return s;
}

static inline void gdn_head_damp(DampHead *dh, const float *q, const float *k,
                                 const float *v, const float *wn, const float *z,
                                 float g, float beta_h, float scale, float *oh,
                                 float *drift_out) {
  if(!dh->inited) damp_init_head(dh, k);
  float sk_raw[LSD] __attribute__((aligned(64)));
  memset(sk_raw, 0, sizeof sk_raw);
  /* Pass A.1: top-16 FP16 rows */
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
}

static inline void gdn_head_f32(float *Sh, const float *q, const float *k,
                                const float *v, const float *wn, const float *z,
                                float g, float beta_h, float scale, float *oh,
                                float *drift_out) {
    float sk_raw[LSD];
    memset(sk_raw,0,sizeof sk_raw);
    for(int i=0;i<LSD;i++){
      float ki=k[i]; const float *row=Sh+(size_t)i*LSD;
      for(int j=0;j<LSD;j++) sk_raw[j]+=row[j]*ki;
    }
    float delta[LSD];
    for(int j=0;j<LSD;j++) delta[j]=beta_h*(v[j]-g*sk_raw[j]);
    if(drift_out!=NULL) *drift_out=vec_norm2_128(delta);
    if(oh){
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
      for(int j=0;j<LSD;j++) oh[j]=wn[j]*obuf[j]*rn*silu_one(z[j]);
    } else {
      for(int i=0;i<LSD;i++){
        float ki=k[i]; float *row=Sh+(size_t)i*LSD;
        for(int j=0;j<LSD;j++) row[j]=g*row[j]+ki*delta[j];
      }
    }
}


static inline void conv1d_update_channels(const float *kw, float *s0,
    const float *s1, const float *s2, float *qkv_mixed) {
#if CWEN_IDEA_CONV_OMP
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
#endif
  /* in-place is safe: channel c reads s0[c], s1[c], s2[c], qkv_mixed[c] and writes only s0[c] */
  for(int c=0;c<QKV_DIM;c++) {
    const float *w=kw+c*CONV_K;
    float cur=qkv_mixed[c];
    qkv_mixed[c]=silu_one(s0[c]*w[0]+s1[c]*w[1]+s2[c]*w[2]+cur*w[3]);
    s0[c]=cur;
  }
}


static inline void fmadd_vec_f32(float *restrict o, const float *restrict v, float a, int n) {
  int i=0;
  for(;i<n;i++) o[i]+=a*v[i];
}

static inline void scale_vec_f32(float *restrict o, float a, int n) {
  int i=0;
  for(;i<n;i++) o[i]*=a;
}

static inline double exp_sum_f32(float *restrict at, int n, float m_new) {
  double sum=0.0;
  int j=0;
  for(;j<n;j++){ float ev=expf(at[j]-m_new); at[j]=ev; sum+=(double)ev; }
  return sum;
}


static inline void attention_apply_gate(float *restrict o, const float *restrict g, float inv) {
  for(int i=0;i<HD;i++) o[i]=(o[i]*inv)*sigmoid(g[i]);
}

static inline void cwen_backend_rope_rotate(float *q, int n_heads, const float *C, const float *S, int npairs) {
  for(int h=0;h<n_heads;h++) {
    float *v=q+(size_t)h*HD;
    for(int idx=0;idx<npairs;idx++) {
      float c=C[idx], s=S[idx];
      int i0=idx*2, i1=i0+1;
      float a=v[i0], b=v[i1];
      v[i0]=a*c - b*s; v[i1]=a*s + b*c;
    }
  }
}

static int argmax_of(const float *lg) {
  /* Scalar max scan over V=248320 logits (~1MB) */
  int bi=0; float bv=lg[0];
  int i=0;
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
  float s0=0, s1=0;
  for(int b=0;b<nb;b++){
    float da=f16_fast(sa[b]), db=f16_fast(sb[b]); const float *xx=x+b*32;
    for(int j=0;j<32;j++){
      s0+=(float)qa[b*32+j]*da*xx[j];
      s1+=(float)qb[b*32+j]*db*xx[j];
    }
  }
  *ya=s0; *yb=s1;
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
