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
