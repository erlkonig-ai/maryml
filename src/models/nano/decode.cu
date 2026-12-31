// Single-token decode and batched prefill on GB10. All model arithmetic and
// persistent sequence state stay on device. Scalars follow RawArgs in order.
typedef unsigned char byte;
typedef unsigned short bf;
struct One { unsigned n; };
struct Pair { unsigned n, m; };
struct Triple { unsigned a, b, c; };
struct Quad { unsigned a, b, c, d; };
struct Quint { unsigned a, b, c, d, e; };
struct Hex { unsigned a, b, c, d, e, f; };
struct Linear { unsigned k, n, mode; };
#define KERNEL extern "C" __global__
#define INFO(T) const __grid_constant__ T p
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)
__device__ float f(bf x){ return __uint_as_float(unsigned(x)<<16); }
__device__ bf b(float x){ bf r; asm("cvt.rn.bf16.f32 %0,%1;":"=h"(r):"f"(x)); return r; }
__device__ float sig(float x){float e=expf(-fabsf(x));return (x<0?e:1.f)/(1.f+e);}
__device__ float warp_sum(float x){
    for(int i=16;i;i/=2) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ float scale(float amax){
    return __uint_as_float((__float_as_uint(amax/448.f)+0x7fffff)&0x7f800000);
}
__device__ bf fp8pair(float x,float y){
    bf r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(r):"f"(y),"f"(x));
    return r;
}
__device__ float unpack(byte x){
    unsigned pair;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pair):"h"((bf)x));
    float v; asm("cvt.f32.f16 %0,%1;":"=f"(v):"h"((bf)pair));return v;
}
__device__ unsigned pack4(const bf *x,float s){
    float r=s==0?0:1.f/s;
    return unsigned(fp8pair(f(x[0])*r,f(x[1])*r)) | (unsigned(fp8pair(f(x[2])*r,f(x[3])*r))<<16);
}
// One warp quantizes one 32-element activation or unscaled weight block.
KERNEL void quant(const bf *x, unsigned *out, byte *sc, INFO(One)){
    unsigned i=IDX;
    if(i>=p.n)return;
    float a=fabsf(f(x[i]));
    for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
    float s=scale(a);
    if(!(i%32))sc[i/32]=s==0?127:__float_as_uint(s)>>23;
    if(!(i%4))out[i/4]=pack4(x+i,s);
}
KERNEL void fixed_quant(const bf *x,const float *s,unsigned *out,byte *sc,INFO(One)){
    unsigned i=IDX*4;
    if(i>=p.n)return;
    out[i/4]=pack4(x+i,s[i/32]);
    if(!(i%32))sc[i/32]=__float_as_uint(s[i/32])>>23;
}
__device__ unsigned expand4(bf w){
    // .kind::mxf8f6f4 expects E2M1 in the middle four bits of each byte.
    return ((w&15)<<2)|((w&240)<<6)|((w&3840)<<10)|((w&61440)<<14);
}
struct Route { unsigned ids[10]; float coeff[10]; };

__device__ bf shared_act(float v){
    float c=16.f*tanhf(f(b(v))/16.f);
    v=fmaxf(0.f,c);
    return b(v*v);
}
template<typename Out, int Act>
__device__ inline void store_proj(Out *y, unsigned o, float v);
template<> __device__ inline void store_proj<float, 0>(float *y, unsigned o, float v){ y[o]=v; }
template<> __device__ inline void store_proj<bf, 0>(bf *y, unsigned o, float v){ y[o]=b(v); }
template<> __device__ inline void store_proj<bf, 1>(bf *y, unsigned o, float v){ y[o]=shared_act(v); }

// Batched MXFP8 x MXFP8 projection: x is [rows, k], w is [n, k], y is [rows, n].
// One warp computes a 16x8 output tile via m16n8k32 e4m3 x e4m3.
// For scale_vec::1X (bidA=0, tidA=0), lane l supplies row (l/4)+(l&1)*8 in byte 0.
template<typename Out, int Act>
__device__ void linear_mxfp8_impl(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                  Out *y,Linear p){
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4;
    unsigned m=blockIdx.y*16, col=IDX/32*8;
    if(col>=p.n)return;
    unsigned w_row=min(col+group,p.n-1);
    unsigned r0=min(m+group,p.mode-1);
    unsigned r1=min(m+group+8,p.mode-1);
    unsigned sa_row=min(m+group+(lane&1)*8,p.mode-1);
    float c0=0,c1=0,c2=0,c3=0;
    for(unsigned t=0;t<p.k;t+=32){
        unsigned l0=(r0*p.k+t)/4+j, l1=(r1*p.k+t)/4+j, r=(w_row*p.k+t)/4+j;
        unsigned a0=x[l0],a1=x[l1],a2=x[l0+4],a3=x[l1+4];
        unsigned b0=w[r],b1=w[r+4];
        unsigned sa=xs[(sa_row*p.k+t)/32], sb=ws[(w_row*p.k+t)/32];
        bf z=0;
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
            :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
            :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
    }
    unsigned c=col+2*j;
    if(c<p.n){
        if(m+group<p.mode){
            unsigned o=(m+group)*p.n+c;
            store_proj<Out, Act>(y,o,c0);
            if(c+1<p.n)store_proj<Out, Act>(y,o+1,c1);
        }
        if(m+group+8<p.mode){
            unsigned o=(m+group+8)*p.n+c;
            store_proj<Out, Act>(y,o,c2);
            if(c+1<p.n)store_proj<Out, Act>(y,o+1,c3);
        }
    }
}
KERNEL void linear_mxfp8(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                         float *y,INFO(Linear)){ linear_mxfp8_impl<float,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                            bf *y,INFO(Linear)){ linear_mxfp8_impl<bf,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                bf *y,INFO(Linear)){ linear_mxfp8_impl<bf,1>(x,xs,w,ws,y,p); }

__device__ inline float ue8m0_f(byte s){
    return s==255u ? __uint_as_float(0x7fc00000u)
         : (s ? __uint_as_float((unsigned)s<<23) : __uint_as_float(0x00400000u));
}
__device__ inline void unpack_e4m3x4(unsigned v,float &f0,float &f1,float &f2,float &f3){
    unsigned p0, p1;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p0):"h"((bf)(v&0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p1):"h"((bf)(v>>16)));
    asm("cvt.f32.f16 %0,%1;":"=f"(f0):"h"((bf)(p0&0xffffu)));
    asm("cvt.f32.f16 %0,%1;":"=f"(f1):"h"((bf)(p0>>16)));
    asm("cvt.f32.f16 %0,%1;":"=f"(f2):"h"((bf)(p1&0xffffu)));
    asm("cvt.f32.f16 %0,%1;":"=f"(f3):"h"((bf)(p1>>16)));
}
__device__ inline float e4m3x4_dot_f(unsigned x4,float w0,float w1,float w2,float w3){
    float f0, f1, f2, f3;
    unpack_e4m3x4(x4,f0,f1,f2,f3);
    return fmaf(w0,f0,fmaf(w1,f1,fmaf(w2,f2,w3*f3)));
}
__device__ inline unsigned e2m1x2_to_f16x2(unsigned two_nibs){
    unsigned r;
    asm("{\n\t"
        ".reg .b8 q;\n\t"
        ".reg .b8 unused;\n\t"
        "mov.b16 {q, unused}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q;\n\t"
        "}" : "=r"(r) : "h"((bf)(two_nibs & 0xffu)));
    return r;
}
__device__ inline float f16x2_mul_sum_f32(unsigned w_h2, unsigned x_h2){
    unsigned prod;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(w_h2), "r"(x_h2));
    float a, b;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"((bf)(prod & 0xffffu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"((bf)(prod >> 16)));
    return a + b;
}
__device__ inline float e2m1x4_e4m3x4_dot_f(unsigned w_h0, unsigned w_h1, unsigned x4){
    unsigned x0, x1;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(x0):"h"((bf)(x4&0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(x1):"h"((bf)(x4>>16)));
    return f16x2_mul_sum_f32(w_h0, x0) + f16x2_mul_sum_f32(w_h1, x1);
}

// Coalesced 128-bit K-vectorized MXFP8 x MXFP8 projection for small batches
// (1 <= rows <= 4, k % 32 == 0): 1 warp per output column (4 warps/block = 128 threads)
// reads 512 contiguous weight bytes per step via uint4 and reuses them across rows <= 4.
template<typename Out, int Act>
__device__ void linear_mxfp8_small_impl(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                        Out *y,Linear p){
    unsigned w_id=threadIdx.x>>5, lane=threadIdx.x&31u;
    unsigned col=blockIdx.x*4u+w_id;
    if(col>=p.n)return;
    unsigned steps=p.k>>4, nblk=p.k>>5;
    const uint4 *w_row=(const uint4*)(w+(size_t)col*(p.k>>2));
    const byte *ws_row=ws+(size_t)col*nblk;
    const uint4 *x0=(const uint4*)x;
    const uint4 *x1=x0+steps;
    const uint4 *x2=x1+steps;
    const uint4 *x3=x2+steps;
    const byte *xs0=xs;
    const byte *xs1=xs0+nblk;
    const byte *xs2=xs1+nblk;
    const byte *xs3=xs2+nblk;
    float acc0=0.f, acc1=0.f, acc2=0.f, acc3=0.f;
    for(unsigned i=lane;i<steps;i+=32u){
        uint4 wv=w_row[i];
        unsigned blk=i>>1;
        float wsf=ue8m0_f(ws_row[blk]);
        uint4 xv0=x0[i];
        uint4 xv1=(p.mode>1u)?x1[i]:uint4{0,0,0,0};
        uint4 xv2=(p.mode>2u)?x2[i]:uint4{0,0,0,0};
        uint4 xv3=(p.mode>3u)?x3[i]:uint4{0,0,0,0};
        float d0=0.f, d1=0.f, d2=0.f, d3=0.f;
        float w0,w1,w2,w3;
        unpack_e4m3x4(wv.x,w0,w1,w2,w3);
        d0+=e4m3x4_dot_f(xv0.x,w0,w1,w2,w3);
        if(p.mode>1u)d1+=e4m3x4_dot_f(xv1.x,w0,w1,w2,w3);
        if(p.mode>2u)d2+=e4m3x4_dot_f(xv2.x,w0,w1,w2,w3);
        if(p.mode>3u)d3+=e4m3x4_dot_f(xv3.x,w0,w1,w2,w3);
        unpack_e4m3x4(wv.y,w0,w1,w2,w3);
        d0+=e4m3x4_dot_f(xv0.y,w0,w1,w2,w3);
        if(p.mode>1u)d1+=e4m3x4_dot_f(xv1.y,w0,w1,w2,w3);
        if(p.mode>2u)d2+=e4m3x4_dot_f(xv2.y,w0,w1,w2,w3);
        if(p.mode>3u)d3+=e4m3x4_dot_f(xv3.y,w0,w1,w2,w3);
        unpack_e4m3x4(wv.z,w0,w1,w2,w3);
        d0+=e4m3x4_dot_f(xv0.z,w0,w1,w2,w3);
        if(p.mode>1u)d1+=e4m3x4_dot_f(xv1.z,w0,w1,w2,w3);
        if(p.mode>2u)d2+=e4m3x4_dot_f(xv2.z,w0,w1,w2,w3);
        if(p.mode>3u)d3+=e4m3x4_dot_f(xv3.z,w0,w1,w2,w3);
        unpack_e4m3x4(wv.w,w0,w1,w2,w3);
        d0+=e4m3x4_dot_f(xv0.w,w0,w1,w2,w3);
        if(p.mode>1u)d1+=e4m3x4_dot_f(xv1.w,w0,w1,w2,w3);
        if(p.mode>2u)d2+=e4m3x4_dot_f(xv2.w,w0,w1,w2,w3);
        if(p.mode>3u)d3+=e4m3x4_dot_f(xv3.w,w0,w1,w2,w3);
        acc0+=(d0*wsf)*ue8m0_f(xs0[blk]);
        if(p.mode>1u)acc1+=(d1*wsf)*ue8m0_f(xs1[blk]);
        if(p.mode>2u)acc2+=(d2*wsf)*ue8m0_f(xs2[blk]);
        if(p.mode>3u)acc3+=(d3*wsf)*ue8m0_f(xs3[blk]);
    }
    acc0=warp_sum(acc0);
    if(!lane)store_proj<Out, Act>(y,col,acc0);
    if(p.mode>1u){acc1=warp_sum(acc1); if(!lane)store_proj<Out, Act>(y,p.n+col,acc1);}
    if(p.mode>2u){acc2=warp_sum(acc2); if(!lane)store_proj<Out, Act>(y,2u*p.n+col,acc2);}
    if(p.mode>3u){acc3=warp_sum(acc3); if(!lane)store_proj<Out, Act>(y,3u*p.n+col,acc3);}
}
KERNEL void linear_mxfp8_small(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                               float *y,INFO(Linear)){ linear_mxfp8_small_impl<float,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_small_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                  bf *y,INFO(Linear)){ linear_mxfp8_small_impl<bf,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_small_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                      bf *y,INFO(Linear)){ linear_mxfp8_small_impl<bf,1>(x,xs,w,ws,y,p); }

// 4-M-tile (64-row) register-reusing MXFP8 x MXFP8 projection for prefill (rows > 16):
// loads each weight tile once per K-step and reuses it across 4 stacked 16x8 MMA tiles,
// cutting weight DRAM traffic 4x on PREFILL_BATCH = 128.
template<typename Out, int Act>
__device__ void linear_mxfp8_m64_impl(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                      Out *y,Linear p){
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4;
    unsigned m=blockIdx.y*64, col=IDX/32*8;
    if(col>=p.n)return;
    unsigned w_row=min(col+group,p.n-1);
    unsigned r0[4], r1[4], sa_row[4];
    float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
    #pragma unroll
    for(unsigned tm=0;tm<4;tm++){
        unsigned mb=m+tm*16;
        r0[tm]=min(mb+group,p.mode-1);
        r1[tm]=min(mb+group+8,p.mode-1);
        sa_row[tm]=min(mb+group+(lane&1)*8,p.mode-1);
    }
    for(unsigned t=0;t<p.k;t+=32){
        unsigned r=(w_row*p.k+t)/4+j;
        unsigned b0=w[r], b1=w[r+4];
        unsigned sb=ws[(w_row*p.k+t)/32];
        bf z=0;
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            unsigned l0=(r0[tm]*p.k+t)/4+j, l1=(r1[tm]*p.k+t)/4+j;
            unsigned a0=x[l0], a1=x[l1], a2=x[l0+4], a3=x[l1+4];
            unsigned sa=xs[(sa_row[tm]*p.k+t)/32];
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
        }
    }
    unsigned c=col+2*j;
    if(c<p.n){
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            unsigned mb=m+tm*16;
            if(mb+group<p.mode){
                unsigned o=(mb+group)*p.n+c;
                store_proj<Out, Act>(y,o,c0[tm]);
                if(c+1<p.n)store_proj<Out, Act>(y,o+1,c1[tm]);
            }
            if(mb+group+8<p.mode){
                unsigned o=(mb+group+8)*p.n+c;
                store_proj<Out, Act>(y,o,c2[tm]);
                if(c+1<p.n)store_proj<Out, Act>(y,o+1,c3[tm]);
            }
        }
    }
}
KERNEL void linear_mxfp8_m64(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                             float *y,INFO(Linear)){ linear_mxfp8_m64_impl<float,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m64_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                bf *y,INFO(Linear)){ linear_mxfp8_m64_impl<bf,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m64_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                    bf *y,INFO(Linear)){ linear_mxfp8_m64_impl<bf,1>(x,xs,w,ws,y,p); }

// Shared-memory coalesced uint4 MXFP8 MMA projection for medium batches & multi-resident
// grouped decode (5 <= rows <= 127, k % 128 == 0):
// K_STEP = 128 MXFP8 (128 B = 32 u32 = 8 uint4 per row -> 8 contiguous threads/row full cache line).
// M_TILES = 1 (16x64, 11.8 KiB SMEM) for rows 5..16; M_TILES = 4 (64x64, 18.8 KiB SMEM) for rows 17..127.
// 0-ULP bit-exact vs linear_mxfp8 / linear_mxfp8_m64 (identical m16n8k32 PTX & K order).
template<typename Out, int Act, int M_TILES>
__device__ void linear_mxfp8_smem_impl(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                       Out *y,Linear p){
    constexpr unsigned M_BLK = M_TILES * 16u;
    __shared__ unsigned sa[M_BLK][36];
    __shared__ unsigned sb[64][36];
    __shared__ byte ssa[M_BLK][4];
    __shared__ byte ssb[64][4];
    unsigned tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    unsigned group=lane>>2, j=lane&3u;
    unsigned m_block=blockIdx.y*M_BLK, n_block=blockIdx.x*64u;
    unsigned k_u32=p.k>>2, k_sc=p.k>>5;
    float c0[M_TILES], c1[M_TILES], c2[M_TILES], c3[M_TILES];
    #pragma unroll
    for(unsigned tm=0;tm<M_TILES;tm++){ c0[tm]=0; c1[tm]=0; c2[tm]=0; c3[tm]=0; }
    for(unsigned t=0;t<p.k;t+=128u){
        unsigned tu=t>>2, ts=t>>5;
        #pragma unroll
        for(unsigned step=0;step<2;step++){
            unsigned idx=tid+step*256u;
            unsigned r=idx>>3, c=(idx&7u)<<2;
            unsigned gn=n_block+r;
            uint4 bv={0,0,0,0};
            if(gn<p.n) bv=*(const uint4*)(w+gn*k_u32+tu+c);
            *(uint4*)(&sb[r][c])=bv;
        }
        if(tid<64u){
            unsigned gn=n_block+tid;
            unsigned sv=(gn<p.n)?*(const unsigned*)(ws+gn*k_sc+ts):0u;
            *(unsigned*)(&ssb[tid][0])=sv;
        }
        if constexpr (M_TILES == 1) {
            if(tid<128u){
                unsigned r=tid>>3, c=(tid&7u)<<2;
                unsigned gr=min(m_block+r, p.mode-1u);
                *(uint4*)(&sa[r][c])=*(const uint4*)(x+gr*k_u32+tu+c);
            }
            if(tid<16u){
                unsigned gr=min(m_block+tid, p.mode-1u);
                *(unsigned*)(&ssa[tid][0])=*(const unsigned*)(xs+gr*k_sc+ts);
            }
        } else {
            #pragma unroll
            for(unsigned step=0;step<2;step++){
                unsigned idx=tid+step*256u;
                unsigned r=idx>>3, c=(idx&7u)<<2;
                unsigned gr=min(m_block+r, p.mode-1u);
                *(uint4*)(&sa[r][c])=*(const uint4*)(x+gr*k_u32+tu+c);
            }
            if(tid<64u){
                unsigned gr=min(m_block+tid, p.mode-1u);
                *(unsigned*)(&ssa[tid][0])=*(const unsigned*)(xs+gr*k_sc+ts);
            }
        }
        __syncthreads();
        bf z=0;
        unsigned nr=wid*8u+group;
        #pragma unroll
        for(unsigned ks=0;ks<4;ks++){
            unsigned ku=ks*8u+j;
            unsigned b0=sb[nr][ku], b1=sb[nr][ku+4u];
            unsigned sb_s=ssb[nr][ks];
            #pragma unroll
            for(unsigned tm=0;tm<M_TILES;tm++){
                unsigned mr0=tm*16u+group;
                unsigned mr1=mr0+8u;
                unsigned a0=sa[mr0][ku];
                unsigned a1=sa[mr1][ku];
                unsigned a2=sa[mr0][ku+4u];
                unsigned a3=sa[mr1][ku+4u];
                unsigned sa_s=ssa[mr0+(lane&1u)*8u][ks];
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                    :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                    :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa_s),"r"(sb_s),"h"(z));
            }
        }
        __syncthreads();
    }
    unsigned col=n_block+wid*8u+2u*j;
    if(col<p.n){
        #pragma unroll
        for(unsigned tm=0;tm<M_TILES;tm++){
            unsigned mb=m_block+tm*16u;
            if(mb+group<p.mode){
                unsigned o=(mb+group)*p.n+col;
                store_proj<Out, Act>(y,o,c0[tm]);
                if(col+1u<p.n)store_proj<Out, Act>(y,o+1u,c1[tm]);
            }
            if(mb+group+8u<p.mode){
                unsigned o=(mb+group+8u)*p.n+col;
                store_proj<Out, Act>(y,o,c2[tm]);
                if(col+1u<p.n)store_proj<Out, Act>(y,o+1u,c3[tm]);
            }
        }
    }
}
KERNEL void linear_mxfp8_m16n64(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                float *y,INFO(Linear)){ linear_mxfp8_smem_impl<float,0,1>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m16n64_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                   bf *y,INFO(Linear)){ linear_mxfp8_smem_impl<bf,0,1>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m16n64_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                       bf *y,INFO(Linear)){ linear_mxfp8_smem_impl<bf,1,1>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m64n64(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                float *y,INFO(Linear)){ linear_mxfp8_smem_impl<float,0,4>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m64n64_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                   bf *y,INFO(Linear)){ linear_mxfp8_smem_impl<bf,0,4>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m64n64_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                       bf *y,INFO(Linear)){ linear_mxfp8_smem_impl<bf,1,4>(x,xs,w,ws,y,p); }

// Shared-memory A+B tiled 128x128x64 MXFP8 x MXFP8 projection (k % 64 == 0):
// 8 warps (2 M-warps x 4 N-warps), each warp computes 4x4 m16n8k32 tiles (64x32).
// Cooperative uint4 loads into conflict-free [128][20] u32 SMEM + [128][2] scales (21.0 KiB).
template<typename Out, int Act>
__device__ void linear_mxfp8_m128n128_impl(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                           Out *y,Linear p){
    __shared__ unsigned sa[128][20];
    __shared__ unsigned sb[128][20];
    __shared__ byte ssa[128][2];
    __shared__ byte ssb[128][2];
    unsigned tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    unsigned wm=wid>>2, wn=wid&3u;
    unsigned group=lane>>2, j=lane&3u;
    unsigned m_block=blockIdx.y*128u, n_block=blockIdx.x*128u;
    unsigned k_u32=p.k>>2, k_sc=p.k>>5;
    float c0[4][4]={}, c1[4][4]={}, c2[4][4]={}, c3[4][4]={};
    for(unsigned t=0;t<p.k;t+=64u){
        unsigned tu=t>>2, ts=t>>5;
        #pragma unroll
        for(unsigned step=0;step<2;step++){
            unsigned idx=tid+step*256u;
            unsigned r=idx>>2, c=(idx&3u)<<2;
            unsigned gr=m_block+r, gn=n_block+r;
            uint4 av={0,0,0,0}, bv={0,0,0,0};
            if(gr<p.mode) av=*(const uint4*)(x+gr*k_u32+tu+c);
            if(gn<p.n)    bv=*(const uint4*)(w+gn*k_u32+tu+c);
            *(uint4*)(&sa[r][c])=av;
            *(uint4*)(&sb[r][c])=bv;
        }
        {
            unsigned sr=tid>>1, sk=tid&1u;
            unsigned gr=m_block+sr, gn=n_block+sr;
            ssa[sr][sk]=(gr<p.mode)?xs[gr*k_sc+ts+sk]:0u;
            ssb[sr][sk]=(gn<p.n)?ws[gn*k_sc+ts+sk]:0u;
        }
        __syncthreads();
        bf z=0;
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            unsigned ku=ks*8u+j;
            unsigned b0[4], b1[4], sb_s[4];
            #pragma unroll
            for(unsigned tn=0;tn<4;tn++){
                unsigned nr=wn*32u+tn*8u+group;
                b0[tn]=sb[nr][ku];
                b1[tn]=sb[nr][ku+4u];
                sb_s[tn]=ssb[nr][ks];
            }
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                unsigned mr0=wm*64u+tm*16u+group;
                unsigned mr1=mr0+8u;
                unsigned a0=sa[mr0][ku];
                unsigned a1=sa[mr1][ku];
                unsigned a2=sa[mr0][ku+4u];
                unsigned a3=sa[mr1][ku+4u];
                unsigned sa_s=ssa[mr0+(lane&1u)*8u][ks];
                #pragma unroll
                for(unsigned tn=0;tn<4;tn++){
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                        :"+f"(c0[tm][tn]),"+f"(c1[tm][tn]),"+f"(c2[tm][tn]),"+f"(c3[tm][tn])
                        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0[tn]),"r"(b1[tn]),"r"(sa_s),"r"(sb_s[tn]),"h"(z));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(unsigned tn=0;tn<4;tn++){
        unsigned col=n_block+wn*32u+tn*8u+2u*j;
        if(col<p.n){
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                unsigned mb=m_block+wm*64u+tm*16u;
                if(mb+group<p.mode){
                    unsigned o=(mb+group)*p.n+col;
                    store_proj<Out, Act>(y,o,c0[tm][tn]);
                    if(col+1u<p.n)store_proj<Out, Act>(y,o+1u,c1[tm][tn]);
                }
                if(mb+group+8u<p.mode){
                    unsigned o=(mb+group+8u)*p.n+col;
                    store_proj<Out, Act>(y,o,c2[tm][tn]);
                    if(col+1u<p.n)store_proj<Out, Act>(y,o+1u,c3[tm][tn]);
                }
            }
        }
    }
}
KERNEL void linear_mxfp8_m128n128(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                  float *y,INFO(Linear)){ linear_mxfp8_m128n128_impl<float,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m128n128_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                     bf *y,INFO(Linear)){ linear_mxfp8_m128n128_impl<bf,0>(x,xs,w,ws,y,p); }
KERNEL void linear_mxfp8_m128n128_act_bf(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                                         bf *y,INFO(Linear)){ linear_mxfp8_m128n128_impl<bf,1>(x,xs,w,ws,y,p); }

// Single-token MXFP8 x MXFP4 MoE projection (mode=1 w1, mode=2 w2) and
// legacy mode=0 entry kept for single-row decode without bucket overhead.
KERNEL void linear(const unsigned *x,const byte *xs,const byte *w,const byte *ws,
                   const Route *route,float *y,INFO(Linear)){
    unsigned lane=threadIdx.x%32, j=lane%4, col=IDX/32*8;
    if(col>=p.n)return;
    unsigned e=blockIdx.y, row=(p.mode?route->ids[e]*p.n:0)+min(col+lane/4,p.n-1);
    unsigned a=p.mode==2?e*p.k:0;
    float c0=0,c1=0,c2=0,c3=0;
    for(unsigned t=0;t<p.k;t+=32){
        unsigned l=(a+t)/4+j, r=(row*p.k+t)/4+j;
        unsigned a0=x[l],a1=x[l+4],sa=xs[(a+t)/32],sb=ws[(row*p.k+t)/32];
        bf z=0;
#define MMA(T,B0,B1) asm volatile( \
 "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3." T ".f32.ue8m0 " \
 "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3},{%8},{%10,%10},{%9},{%10,%10};" \
 : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3) \
 : "r"(a0),"r"(a1),"r"(B0),"r"(B1),"r"(sa),"r"(sb),"h"(z))
        if(p.mode){
            const bf *q=(const bf*)w;
            MMA("e2m1",expand4(q[r]),expand4(q[r+4]));
        }else{
            const unsigned *q=(const unsigned*)w;
            MMA("e4m3",q[r],q[r+4]);
        }
#undef MMA
    }
    if(lane<4 && col+2*j<p.n){
        y[e*p.n+col+2*j]=c0;
        if(col+2*j+1<p.n)y[e*p.n+col+2*j+1]=c1;
    }
}

// Group token-slot assignments by expert ID [0..512) on device without host sync.
KERNEL void bucket_routes(const Route *routes,unsigned *offsets,unsigned *pairs,INFO(One)){
    __shared__ unsigned count[512];
    unsigned lane=threadIdx.x;
    count[lane]=0; count[lane+256]=0;
    __syncthreads();
    unsigned total=p.n*10;
    for(unsigned idx=lane;idx<total;idx+=256)
        atomicAdd(&count[routes[idx/10].ids[idx%10]],1u);
    __syncthreads();
    if(!lane){
        unsigned acc=0, active=0;
        for(unsigned e=0;e<512;e++){
            offsets[e]=acc;
            unsigned c=count[e];
            count[e]=acc;
            acc+=c;
        }
        offsets[512]=acc;
        // Schedule heavy multi-pass experts (>64 tokens) first so narrow-N w2 CTAs
        // overlap with the remaining experts instead of stranding idle SMs at the tail.
        for(unsigned e=0;e<512;e++){
            if(offsets[e+1]-offsets[e]>64u) offsets[514+active++]=e;
        }
        for(unsigned e=0;e<512;e++){
            unsigned c=offsets[e+1]-offsets[e];
            if(c && c<=64u) offsets[514+active++]=e;
        }
        offsets[513]=active;
    }
    __syncthreads();
    for(unsigned idx=lane;idx<total;idx+=256){
        unsigned tok=idx/10, slot=idx%10;
        unsigned e=routes[tok].ids[slot];
        unsigned dst=atomicAdd(&count[e],1u);
        pairs[dst]=(tok<<4)|slot;
    }
}

__device__ bf routed_act(float v){
    float c=16.f*tanhf(f(b(v))/16.f);
    // Routed experts round the clamp before squaring (moe.py clamped_relu2).
    v=fmaxf(0.f,f(b(c)));
    return b(v*v);
}

// Grouped batched MXFP8 x MXFP4 MoE w1 projection fused with clamped_relu2 and
// MXFP8 quantization (requires n % 32 == 0). Writes expert-sorted packed
// (mq, ms) directly, eliminating mid_fp32, mid_bf16, cast_row and quant.
KERNEL void linear_moe_w1_pack(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                               const unsigned *offsets,const unsigned *pairs,
                               unsigned *mq,byte *ms,INFO(Pair)){
    if(blockIdx.y>=offsets[513])return;
    unsigned e=offsets[514+blockIdx.y];
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    __shared__ union {
        struct {
            unsigned sa_u32[64][33];
            unsigned sb_u32[64][17];
            byte sas[64][4];
            byte sbs[64][4];
            unsigned s_rows[64];
        } st;
        bf smem[16][64];
    } sh;
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, lane=tid&31u, group=lane>>2, j=lane&3u;
    unsigned k=p.n, n=p.m;
    unsigned n_block=blockIdx.x*64u, col=n_block+warp*8u;
    unsigned w_row=e*n+min(col+group,n-1u);
    for(unsigned base=start;base<end;base+=64){
        unsigned rem=min(64u,end-base);
        unsigned tiles=(rem+15u)>>4;
        float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
        if((k&127u)==0u){
            unsigned lr0[4], lr1[4], lsa[4];
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned tb_l=tm*16u;
                    unsigned cnt=min(16u,rem-tb_l);
                    lr0[tm]=tb_l+min(group,cnt-1u);
                    lr1[tm]=tb_l+min(group+8u,cnt-1u);
                    lsa[tm]=tb_l+min(group+(lane&1u)*8u,cnt-1u);
                }
            }
            if(tid<rem) sh.st.s_rows[tid]=pairs[base+tid]>>4;
            __syncthreads();
            unsigned br=tid>>2, bc=tid&3u;
            unsigned g_brow=e*n+min(n_block+br,n-1u);
            unsigned g_srow=e*n+min(n_block+tid,n-1u);
            unsigned ar_base=tid>>3, ar_lane=tid&7u;
            unsigned br_w=warp*8u+group;
            unsigned j_word=j>>1, j_shift=(j&1u)*16u;
            for(unsigned t=0;t<k;t+=128u){
                uint4 wv=((const uint4*)w)[(g_brow*k+t)/32u+bc];
                sh.st.sb_u32[br][bc*4u+0u]=wv.x;
                sh.st.sb_u32[br][bc*4u+1u]=wv.y;
                sh.st.sb_u32[br][bc*4u+2u]=wv.z;
                sh.st.sb_u32[br][bc*4u+3u]=wv.w;
                if(tid<64u){
                    *(unsigned*)sh.st.sbs[tid]=*(const unsigned*)(ws+(g_srow*k+t)/32u);
                }
                for(unsigned r=ar_base;r<rem;r+=32u){
                    unsigned src_row=sh.st.s_rows[r];
                    uint4 av=((const uint4*)(x+(src_row*k+t)/4u))[ar_lane];
                    sh.st.sa_u32[r][ar_lane*4u+0u]=av.x;
                    sh.st.sa_u32[r][ar_lane*4u+1u]=av.y;
                    sh.st.sa_u32[r][ar_lane*4u+2u]=av.z;
                    sh.st.sa_u32[r][ar_lane*4u+3u]=av.w;
                }
                if(tid<rem){
                    unsigned src_row=sh.st.s_rows[tid];
                    *(unsigned*)sh.st.sas[tid]=*(const unsigned*)(xs+(src_row*k+t)/32u);
                }
                __syncthreads();
                #pragma unroll
                for(unsigned tk=0;tk<4u;tk++){
                    bf w_lo=(bf)(sh.st.sb_u32[br_w][tk*4u+j_word]>>j_shift);
                    bf w_hi=(bf)(sh.st.sb_u32[br_w][tk*4u+2u+j_word]>>j_shift);
                    unsigned b0=expand4(w_lo), b1=expand4(w_hi);
                    unsigned sb=sh.st.sbs[br_w][tk];
                    bf z=0;
                    #pragma unroll
                    for(unsigned tm=0;tm<4;tm++){
                        if(tm<tiles){
                            unsigned a0=sh.st.sa_u32[lr0[tm]][tk*8u+j];
                            unsigned a1=sh.st.sa_u32[lr1[tm]][tk*8u+j];
                            unsigned a2=sh.st.sa_u32[lr0[tm]][tk*8u+j+4u];
                            unsigned a3=sh.st.sa_u32[lr1[tm]][tk*8u+j+4u];
                            unsigned sa=sh.st.sas[lsa[tm]][tk];
                            asm volatile(
                                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                                :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                                :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            unsigned r0[4], r1[4], sa_row[4];
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned tb=base+tm*16u;
                    unsigned cnt=min(16u,end-tb);
                    unsigned p0=tb+min(group,cnt-1u);
                    unsigned p1=tb+min(group+8u,cnt-1u);
                    unsigned ps=tb+min(group+(lane&1u)*8u,cnt-1u);
                    r0[tm]=pairs[p0]>>4;
                    r1[tm]=pairs[p1]>>4;
                    sa_row[tm]=pairs[ps]>>4;
                }
            }
            for(unsigned t=0;t<k;t+=32){
                unsigned r=(w_row*k+t)/4+j;
                unsigned b0=expand4(w[r]), b1=expand4(w[r+4]);
                unsigned sb=ws[(w_row*k+t)/32];
                bf z=0;
                #pragma unroll
                for(unsigned tm=0;tm<4;tm++){
                    if(tm<tiles){
                        unsigned l0=(r0[tm]*k+t)/4+j, l1=(r1[tm]*k+t)/4+j;
                        unsigned a0=x[l0], a1=x[l1], a2=x[l0+4], a3=x[l1+4];
                        unsigned sa=xs[(sa_row[tm]*k+t)/32];
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                            :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                            :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                    }
                }
            }
        }
        unsigned c_local=warp*8u+2u*j;
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            if(tm<tiles){
                unsigned tb=base+tm*16u;
                unsigned cnt=min(16u,end-tb);
                if(group<cnt){
                    sh.smem[group][c_local]=routed_act(c0[tm]);
                    sh.smem[group][c_local+1u]=routed_act(c1[tm]);
                }
                if(group+8u<cnt){
                    sh.smem[group+8u][c_local]=routed_act(c2[tm]);
                    sh.smem[group+8u][c_local+1u]=routed_act(c3[tm]);
                }
                __syncthreads();
                for(unsigned b_idx=warp;b_idx<cnt*2u;b_idx+=8u){
                    unsigned rl=b_idx>>1, half=b_idx&1u;
                    unsigned gcol=n_block+half*32u;
                    if(gcol<n){
                        float a=fabsf(f(sh.smem[rl][half*32u+lane]));
                        for(int s_off=16;s_off;s_off/=2)
                            a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,s_off));
                        float s=scale(a);
                        unsigned dst=tb+rl;
                        if(!lane)ms[(dst*n+gcol)/32u]=s==0?127:(__float_as_uint(s)>>23);
                        if(!(lane&3u))mq[(dst*n+gcol+lane)/4u]=pack4(&sh.smem[rl][half*32u+lane],s);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Grouped batched MXFP8 x MXFP4 MoE w2 projection across all 512 experts.
// Reads expert-sorted packed (mq, ms) -> scatters y[tok*10+slot].
KERNEL void linear_moe_w2(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                          const unsigned *offsets,const unsigned *pairs,
                          float *y,INFO(Pair)){
    if(blockIdx.y>=offsets[513])return;
    unsigned e=offsets[514+blockIdx.y];
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    __shared__ unsigned sa_u32[64][33];
    __shared__ unsigned sb_u32[64][17];
    __shared__ byte sas[64][4];
    __shared__ byte sbs[64][4];
    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, lane=tid&31u, group=lane>>2, j=lane&3u;
    unsigned k=p.n, n=p.m;
    unsigned n_block=blockIdx.x*64u, col=n_block+warp*8u;
    unsigned w_row=e*n+min(col+group,n-1u);
    for(unsigned base=start;base<end;base+=64){
        unsigned rem=min(64u,end-base);
        unsigned tiles=(rem+15u)>>4;
        float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
        if((k&127u)==0u){
            unsigned lr0[4], lr1[4], lsa[4];
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned tb_l=tm*16u;
                    unsigned cnt=min(16u,rem-tb_l);
                    lr0[tm]=tb_l+min(group,cnt-1u);
                    lr1[tm]=tb_l+min(group+8u,cnt-1u);
                    lsa[tm]=tb_l+min(group+(lane&1u)*8u,cnt-1u);
                }
            }
            unsigned br=tid>>2, bc=tid&3u;
            unsigned g_brow=e*n+min(n_block+br,n-1u);
            unsigned g_srow=e*n+min(n_block+tid,n-1u);
            unsigned ar_base=tid>>3, ar_lane=tid&7u;
            unsigned br_w=warp*8u+group;
            unsigned j_word=j>>1, j_shift=(j&1u)*16u;
            for(unsigned t=0;t<k;t+=128u){
                uint4 wv=((const uint4*)w)[(g_brow*k+t)/32u+bc];
                sb_u32[br][bc*4u+0u]=wv.x;
                sb_u32[br][bc*4u+1u]=wv.y;
                sb_u32[br][bc*4u+2u]=wv.z;
                sb_u32[br][bc*4u+3u]=wv.w;
                if(tid<64u){
                    *(unsigned*)sbs[tid]=*(const unsigned*)(ws+(g_srow*k+t)/32u);
                }
                for(unsigned r=ar_base;r<rem;r+=32u){
                    unsigned src_row=base+r;
                    uint4 av=((const uint4*)(x+(src_row*k+t)/4u))[ar_lane];
                    sa_u32[r][ar_lane*4u+0u]=av.x;
                    sa_u32[r][ar_lane*4u+1u]=av.y;
                    sa_u32[r][ar_lane*4u+2u]=av.z;
                    sa_u32[r][ar_lane*4u+3u]=av.w;
                }
                if(tid<rem){
                    unsigned src_row=base+tid;
                    *(unsigned*)sas[tid]=*(const unsigned*)(xs+(src_row*k+t)/32u);
                }
                __syncthreads();
                #pragma unroll
                for(unsigned tk=0;tk<4u;tk++){
                    bf w_lo=(bf)(sb_u32[br_w][tk*4u+j_word]>>j_shift);
                    bf w_hi=(bf)(sb_u32[br_w][tk*4u+2u+j_word]>>j_shift);
                    unsigned b0=expand4(w_lo), b1=expand4(w_hi);
                    unsigned sb=sbs[br_w][tk];
                    bf z=0;
                    #pragma unroll
                    for(unsigned tm=0;tm<4;tm++){
                        if(tm<tiles){
                            unsigned a0=sa_u32[lr0[tm]][tk*8u+j];
                            unsigned a1=sa_u32[lr1[tm]][tk*8u+j];
                            unsigned a2=sa_u32[lr0[tm]][tk*8u+j+4u];
                            unsigned a3=sa_u32[lr1[tm]][tk*8u+j+4u];
                            unsigned sa=sas[lsa[tm]][tk];
                            asm volatile(
                                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                                :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                                :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            if(col<n){
                unsigned r0[4], r1[4], sa_row[4];
                #pragma unroll
                for(unsigned tm=0;tm<4;tm++){
                    if(tm<tiles){
                        unsigned tb=base+tm*16u;
                        unsigned cnt=min(16u,end-tb);
                        r0[tm]=tb+min(group,cnt-1u);
                        r1[tm]=tb+min(group+8u,cnt-1u);
                        sa_row[tm]=tb+min(group+(lane&1u)*8u,cnt-1u);
                    }
                }
                for(unsigned t=0;t<k;t+=32){
                    unsigned r=(w_row*k+t)/4+j;
                    unsigned b0=expand4(w[r]), b1=expand4(w[r+4]);
                    unsigned sb=ws[(w_row*k+t)/32];
                    bf z=0;
                    #pragma unroll
                    for(unsigned tm=0;tm<4;tm++){
                        if(tm<tiles){
                            unsigned l0=(r0[tm]*k+t)/4+j, l1=(r1[tm]*k+t)/4+j;
                            unsigned a0=x[l0], a1=x[l1], a2=x[l0+4], a3=x[l1+4];
                            unsigned sa=xs[(sa_row[tm]*k+t)/32];
                            asm volatile(
                                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                                :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                                :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                        }
                    }
                }
            }
        }
        unsigned c=col+2u*j;
        if(c<n){
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned tb=base+tm*16u;
                    unsigned cnt=min(16u,end-tb);
                    if(group<cnt){
                        unsigned pr=pairs[tb+group];
                        unsigned dst=(pr>>4)*10u+(pr&15u);
                        y[dst*n+c]=c0[tm]; if(c+1u<n)y[dst*n+c+1u]=c1[tm];
                    }
                    if(group+8u<cnt){
                        unsigned pr=pairs[tb+group+8u];
                        unsigned dst=(pr>>4)*10u+(pr&15u);
                        y[dst*n+c]=c2[tm]; if(c+1u<n)y[dst*n+c+1u]=c3[tm];
                    }
                }
            }
        }
    }
}


// Coalesced K-vectorized MXFP8 x MXFP4 MoE w1 + routed_act + MXFP8 pack for
// small decode batches (rows <= 4, k % 32 == 0, n % 32 == 0).
// Grid: (n / 32, max_active, 1), Block: 256 (8 warps x 4 sub-passes = 32 output cols).
KERNEL void linear_moe_w1_pack_small(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                                     const unsigned *offsets,const unsigned *pairs,
                                     unsigned *mq,byte *ms,INFO(Pair)){
    if(blockIdx.y>=offsets[513])return;
    unsigned e=offsets[514+blockIdx.y];
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    __shared__ bf smem[4][32];
    unsigned warp=threadIdx.x>>5, lane=threadIdx.x&31u;
    unsigned k=p.n, n=p.m;
    unsigned n_block=blockIdx.x*32u;
    unsigned steps=k>>4, nblk=k>>5;
    const uint4 *x_u4=(const uint4*)x;
    for(unsigned base=start;base<end;base+=4u){
        unsigned cnt=min(4u,end-base);
        unsigned r0=pairs[base]>>4;
        unsigned r1=(cnt>1u)?(pairs[base+1u]>>4):r0;
        unsigned r2=(cnt>2u)?(pairs[base+2u]>>4):r0;
        unsigned r3=(cnt>3u)?(pairs[base+3u]>>4):r0;
        #pragma unroll
        for(unsigned sub=0u;sub<4u;sub++){
            unsigned c_local=sub*8u+warp;
            unsigned w_row=e*n+n_block+c_local;
            const uint2 *w_ptr=(const uint2*)((const byte*)w+(size_t)w_row*(k>>1));
            const byte *ws_ptr=ws+(size_t)w_row*nblk;
            float acc0=0.f, acc1=0.f, acc2=0.f, acc3=0.f;
            for(unsigned h=lane;h<steps;h+=32u){
                uint2 wv=w_ptr[h];
                unsigned blk=h>>1;
                float wsf=ue8m0_f(ws_ptr[blk]);
                unsigned wh0=e2m1x2_to_f16x2(wv.x), wh1=e2m1x2_to_f16x2(wv.x>>8);
                unsigned wh2=e2m1x2_to_f16x2(wv.x>>16), wh3=e2m1x2_to_f16x2(wv.x>>24);
                unsigned wh4=e2m1x2_to_f16x2(wv.y), wh5=e2m1x2_to_f16x2(wv.y>>8);
                unsigned wh6=e2m1x2_to_f16x2(wv.y>>16), wh7=e2m1x2_to_f16x2(wv.y>>24);
                {
                    uint4 xv=x_u4[(size_t)r0*steps+h];
                    float d=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                           +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                    acc0+=(d*wsf)*ue8m0_f(xs[(size_t)r0*nblk+blk]);
                }
                if(cnt>1u){
                    uint4 xv=x_u4[(size_t)r1*steps+h];
                    float d=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                           +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                    acc1+=(d*wsf)*ue8m0_f(xs[(size_t)r1*nblk+blk]);
                }
                if(cnt>2u){
                    uint4 xv=x_u4[(size_t)r2*steps+h];
                    float d=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                           +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                    acc2+=(d*wsf)*ue8m0_f(xs[(size_t)r2*nblk+blk]);
                }
                if(cnt>3u){
                    uint4 xv=x_u4[(size_t)r3*steps+h];
                    float d=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                           +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                    acc3+=(d*wsf)*ue8m0_f(xs[(size_t)r3*nblk+blk]);
                }
            }
            acc0=warp_sum(acc0); if(!lane)smem[0][c_local]=routed_act(acc0);
            if(cnt>1u){acc1=warp_sum(acc1); if(!lane)smem[1][c_local]=routed_act(acc1);}
            if(cnt>2u){acc2=warp_sum(acc2); if(!lane)smem[2][c_local]=routed_act(acc2);}
            if(cnt>3u){acc3=warp_sum(acc3); if(!lane)smem[3][c_local]=routed_act(acc3);}
        }
        __syncthreads();
        if(warp<cnt){
            float a=fabsf(f(smem[warp][lane]));
            for(int s_off=16;s_off;s_off/=2)
                a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,s_off));
            float s=scale(a);
            unsigned dst=base+warp;
            if(!lane)ms[(dst*n+n_block)>>5]=s==0?127:(__float_as_uint(s)>>23);
            if(!(lane&3u))mq[(dst*n+n_block+lane)>>2]=pack4(&smem[warp][lane],s);
        }
        if(base+4u<end)__syncthreads();
    }
}

// Coalesced 128-bit K-vectorized MXFP8 x MXFP4 MoE w2 projection for small
// decode batches (rows <= 4, k % 32 == 0).
// Grid: (ceil(n / 8), max_active, 1), Block: 256 (8 warps/block, 1 warp/col, 512B/step).
KERNEL void linear_moe_w2_small(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                                const unsigned *offsets,const unsigned *pairs,
                                float *y,INFO(Pair)){
    if(blockIdx.y>=offsets[513])return;
    unsigned e=offsets[514+blockIdx.y];
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    unsigned warp=threadIdx.x>>5, lane=threadIdx.x&31u;
    unsigned k=p.n, n=p.m;
    unsigned col=blockIdx.x*8u+warp;
    if(col>=n)return;
    unsigned nblk=k>>5, x_u4_stride=k>>4;
    unsigned w_row=e*n+col;
    const uint4 *w_u4=(const uint4*)((const byte*)w+(size_t)w_row*(k>>1));
    const byte *ws_ptr=ws+(size_t)w_row*nblk;
    const uint4 *x_u4=(const uint4*)x;
    for(unsigned base=start;base<end;base+=4u){
        unsigned cnt=min(4u,end-base);
        float acc0=0.f, acc1=0.f, acc2=0.f, acc3=0.f;
        for(unsigned blk=lane;blk<nblk;blk+=32u){
            uint4 wv=w_u4[blk];
            float wsf=ue8m0_f(ws_ptr[blk]);
            float d0=0.f, d1=0.f, d2=0.f, d3=0.f;
            {
                unsigned wh0=e2m1x2_to_f16x2(wv.x), wh1=e2m1x2_to_f16x2(wv.x>>8);
                unsigned wh2=e2m1x2_to_f16x2(wv.x>>16), wh3=e2m1x2_to_f16x2(wv.x>>24);
                unsigned wh4=e2m1x2_to_f16x2(wv.y), wh5=e2m1x2_to_f16x2(wv.y>>8);
                unsigned wh6=e2m1x2_to_f16x2(wv.y>>16), wh7=e2m1x2_to_f16x2(wv.y>>24);
                unsigned h0=blk<<1;
                {
                    uint4 xv=x_u4[(size_t)base*x_u4_stride+h0];
                    d0=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                      +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>1u){
                    uint4 xv=x_u4[(size_t)(base+1u)*x_u4_stride+h0];
                    d1=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                      +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>2u){
                    uint4 xv=x_u4[(size_t)(base+2u)*x_u4_stride+h0];
                    d2=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                      +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>3u){
                    uint4 xv=x_u4[(size_t)(base+3u)*x_u4_stride+h0];
                    d3=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                      +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
            }
            {
                unsigned wh0=e2m1x2_to_f16x2(wv.z), wh1=e2m1x2_to_f16x2(wv.z>>8);
                unsigned wh2=e2m1x2_to_f16x2(wv.z>>16), wh3=e2m1x2_to_f16x2(wv.z>>24);
                unsigned wh4=e2m1x2_to_f16x2(wv.w), wh5=e2m1x2_to_f16x2(wv.w>>8);
                unsigned wh6=e2m1x2_to_f16x2(wv.w>>16), wh7=e2m1x2_to_f16x2(wv.w>>24);
                unsigned h1=(blk<<1)|1u;
                {
                    uint4 xv=x_u4[(size_t)base*x_u4_stride+h1];
                    d0+=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                       +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>1u){
                    uint4 xv=x_u4[(size_t)(base+1u)*x_u4_stride+h1];
                    d1+=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                       +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>2u){
                    uint4 xv=x_u4[(size_t)(base+2u)*x_u4_stride+h1];
                    d2+=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                       +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
                if(cnt>3u){
                    uint4 xv=x_u4[(size_t)(base+3u)*x_u4_stride+h1];
                    d3+=e2m1x4_e4m3x4_dot_f(wh0,wh1,xv.x)+e2m1x4_e4m3x4_dot_f(wh2,wh3,xv.y)
                       +e2m1x4_e4m3x4_dot_f(wh4,wh5,xv.z)+e2m1x4_e4m3x4_dot_f(wh6,wh7,xv.w);
                }
            }
            acc0+=(d0*wsf)*ue8m0_f(xs[(size_t)base*nblk+blk]);
            if(cnt>1u)acc1+=(d1*wsf)*ue8m0_f(xs[(size_t)(base+1u)*nblk+blk]);
            if(cnt>2u)acc2+=(d2*wsf)*ue8m0_f(xs[(size_t)(base+2u)*nblk+blk]);
            if(cnt>3u)acc3+=(d3*wsf)*ue8m0_f(xs[(size_t)(base+3u)*nblk+blk]);
        }
        acc0=warp_sum(acc0);
        if(!lane){unsigned pr=pairs[base]; y[(size_t)((pr>>4)*10u+(pr&15u))*n+col]=acc0;}
        if(cnt>1u){acc1=warp_sum(acc1); if(!lane){unsigned pr=pairs[base+1u]; y[(size_t)((pr>>4)*10u+(pr&15u))*n+col]=acc1;}}
        if(cnt>2u){acc2=warp_sum(acc2); if(!lane){unsigned pr=pairs[base+2u]; y[(size_t)((pr>>4)*10u+(pr&15u))*n+col]=acc2;}}
        if(cnt>3u){acc3=warp_sum(acc3); if(!lane){unsigned pr=pairs[base+3u]; y[(size_t)((pr>>4)*10u+(pr&15u))*n+col]=acc3;}}
    }
}

KERNEL void cast_row(const float *x,bf *out,INFO(Pair)){
    unsigned i=IDX;
    if(i>=p.n)return;
    float v=x[i];
    if(p.m){
        float c=16.f*tanhf(f(b(v))/16.f);
        // Routed experts round the clamp before squaring (moe.py clamped_relu2).
        v=fmaxf(0.f,p.m==2?f(b(c)):c); v*=v;
    }
    out[i]=b(v);
}
KERNEL void embed(const bf *w,bf *x,INFO(One)){x[IDX]=w[p.n*3072+IDX%3072];}
KERNEL void draft_embed(const bf *w,const unsigned *ids,bf *emb){
    emb[blockIdx.y*3072+IDX]=w[ids[blockIdx.y]*3072+IDX];
}
KERNEL void embed_rows(const bf *w,const unsigned *ids,bf *x,bf *emb){
    unsigned r=blockIdx.y, i=IDX, col=i%3072;
    bf v=w[ids[r]*3072+col];
    x[r*9216+i]=v;
    if(i<3072)emb[r*3072+i]=v;
}
// Build [chunk_rows, 3*3072] x and [chunk_rows, 3072] emb for slice
// [p.a .. p.a + gridDim.y) of an image stream of length p.c * (p.b + 1),
// where each merged row has p.b projected feature rows followed by IMG_BREAK
// (12) or, on the final row (gr + 1 == p.c), IMG_END (13).
KERNEL void image_grid_rows(const bf *features,const bf *tok_emb,bf *x,bf *emb,INFO(Triple)){
    unsigned r=blockIdx.y, i=IDX, col=i%3072;
    unsigned t=p.a+r;
    unsigned stride=p.b+1;
    unsigned gr=t/stride, gc=t%stride;
    bf v=(gc<p.b)
        ? features[(gr*p.b+gc)*3072+col]
        : tok_emb[((gr+1==p.c)?13u:12u)*3072+col];
    x[r*9216+i]=v;
    if(i<3072)emb[r*3072+i]=v;
}
// Fused 3-stream wide residual read + RMSNorm over 3072 elements.
// Grid: (1, rows, 1), Block: 256 (8 warps x 12 elements/thread in registers).
KERNEL void read_wide_norm(const bf *x,const bf *r,const bf *w,bf *out){
    __shared__ float s_warp[8];
    __shared__ float s_factor;
    unsigned row=blockIdx.y, tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    float r0=sig(f(r[0])), r1=sig(f(r[1])), r2=sig(f(r[2]));
    const bf *x0=x+row*9216u;
    const bf *x1=x0+3072u;
    const bf *x2=x0+6144u;
    float vals[12];
    float ss=0.f;
    #pragma unroll
    for(unsigned s=0;s<12;s++){
        unsigned col=tid+s*256u;
        bf yb=b(f(x0[col])*r0+f(x1[col])*r1+f(x2[col])*r2);
        float v=f(yb);
        vals[s]=v;
        ss+=v*v;
    }
    ss=warp_sum(ss);
    if(!lane)s_warp[wid]=ss;
    __syncthreads();
    if(!wid){
        float total=(lane<8u)?s_warp[lane]:0.f;
        total=warp_sum(total);
        if(!lane)s_factor=rsqrtf(total/3072.f+1e-5f);
    }
    __syncthreads();
    float factor=s_factor;
    bf *y=out+row*3072u;
    #pragma unroll
    for(unsigned s=0;s<12;s++){
        unsigned col=tid+s*256u;
        y[col]=b(vals[s]*factor*f(w[col]));
    }
}
KERNEL void write_wide(bf *x,const bf *w,const bf *r,const bf *update){
    unsigned row=blockIdx.y, i=IDX, j=i/3072;
    unsigned off=row*9216+i;
    x[off]=b(f(x[off])*(1.f-.1f*sig(-f(r[j])))+2.f*sig(f(w[j]))*f(update[row*3072+i%3072]));
}
KERNEL void plus_rows(const bf *x,const bf *y,bf *out){out[IDX]=b(f(x[IDX])+f(y[IDX]));}
KERNEL void copy_row(const bf *src,bf *dst,INFO(Pair)){
    unsigned i=IDX;
    if(i<p.n)dst[i]=src[p.m*p.n+i];
}
KERNEL void zero_u32(unsigned *dst,INFO(One)){
    unsigned i=IDX;
    if(i<p.n)dst[i]=0;
}
KERNEL void copy_u32(const unsigned *src,unsigned *dst,INFO(Pair)){
    unsigned i=IDX;
    if(i<p.n)dst[i]=src[p.m*p.n+i];
}
KERNEL void copy_u32_range(const unsigned *src,unsigned *dst,INFO(Triple)){
    size_t step=(size_t)gridDim.x*blockDim.x;
    for(size_t i=(size_t)IDX;i<(size_t)p.a;i+=step){
        dst[(size_t)p.c+i]=src[(size_t)p.b+i];
    }
}
// Block-parallel argmax over p.n floats (earliest index wins ties, NaNs ignored).
KERNEL void argmax_row(const float *logits,unsigned *out_id,INFO(One)){
    unsigned lane=threadIdx.x;
    logits+=blockIdx.y*p.n; out_id+=blockIdx.y;
    float best=-1.f/0.f; unsigned id=0;
    for(unsigned i=lane;i<p.n;i+=256){
        float v=logits[i];
        if(v>best){best=v;id=i;}
    }
    __shared__ float s_val[256];
    __shared__ unsigned s_id[256];
    s_val[lane]=best; s_id[lane]=id;
    __syncthreads();
    for(unsigned step=128;step;step/=2){
        if(lane<step){
            float ov=s_val[lane+step]; unsigned oid=s_id[lane+step];
            if(ov>s_val[lane] || (ov==s_val[lane] && oid<s_id[lane])){
                s_val[lane]=ov; s_id[lane]=oid;
            }
        }
        __syncthreads();
    }
    if(!lane)*out_id=s_id[0];
}
// Normalize `groups = gridDim.x` groups of `p.n` elements for `blockIdx.y` rows.
KERNEL void normalize(const bf *x,const bf *w,const bf *bias,bf *y,INFO(Pair)){
    unsigned i=threadIdx.x, g=blockIdx.x, row=blockIdx.y;
    unsigned xbase=(row*gridDim.x+g)*p.n, wbase=g*p.n;
    float mu=0,ss=0;
    if(p.m){
        for(unsigned j=i;j<p.n;j+=32)mu+=f(x[xbase+j]);
        mu=warp_sum(mu)/p.n;
    }
    for(unsigned j=i;j<p.n;j+=32){float v=f(x[xbase+j])-mu; ss+=v*v;}
    float factor=rsqrtf(warp_sum(ss)/p.n+(p.m?1e-6f:1e-5f));
    for(unsigned j=i;j<p.n;j+=32)
        y[xbase+j]=b((f(x[xbase+j])-mu)*factor*f(w[wbase+j])+(p.m?f(bias[j]):0.f));
}
// One warp per token selects top-10 experts (earliest index breaks ties).
KERNEL void select_route(const float *logits,const float *bias,Route *routes){
    unsigned tok=blockIdx.x, lane=threadIdx.x;
    const float *lg=logits+tok*512;
    Route *r=routes+tok;
    __shared__ unsigned used_ids[10];
    float total=0;
    for(int t=0;t<10;t++){
        float best=-1.f/0.f; unsigned id=0;
        for(unsigned i=lane;i<512;i+=32){
            bool used=false;
            for(int j=0;j<t;j++)used|=used_ids[j]==i;
            if(used)continue;
            float v=sig(lg[i])+bias[i];
            if(v>best){best=v;id=i;}
        }
        for(int off=16;off;off/=2){
            float ov=__shfl_xor_sync(0xffffffff,best,off);
            unsigned oid=__shfl_xor_sync(0xffffffff,id,off);
            if(ov>best || (ov==best && oid<id)){best=ov;id=oid;}
        }
        if(!lane){
            used_ids[t]=id;
            r->ids[t]=id;
            total+=(r->coeff[t]=sig(lg[id]));
        }
        __syncwarp();
    }
    if(!lane){
        // If all selected sigmoids underflow, their common small factor
        // cancels. In that tail 1+exp(x) rounds to 1 for every selected x.
        if(total<1.17549435e-38f){
            float mx=lg[r->ids[0]];
            for(int t=1;t<10;t++)mx=fmaxf(mx,lg[r->ids[t]]);
            total=0;
            for(int t=0;t<10;t++)total+=(r->coeff[t]=expf(lg[r->ids[t]]-mx));
        }
        for(int t=0;t<10;t++)r->coeff[t]=(r->coeff[t]/total)*3.16f;
    }
}
KERNEL void combine(const float *x,const Route *routes,bf *out){
    unsigned tok=blockIdx.y, col=IDX;
    const Route *r=routes+tok;
    float v=0;
    for(int i=0;i<10;i++)v+=r->coeff[i]*x[(tok*10+i)*768+col];
    out[tok*768+col]=b(v);
}
KERNEL void conv_batch(bf *x,const bf *w,bf *history,INFO(Pair)){
    unsigned c=IDX;
    bf *h=history+c*3;
    bf h0=h[0], h1=h[1], h2=h[2];
    float w0=f(w[4*c]), w1=f(w[4*c+1]), w2=f(w[4*c+2]), w3=f(w[4*c+3]);
    for(unsigned t=0;t<p.m;t++){
        bf cur=x[t*p.n+c];
        float v=f(cur)*w3+f(h0)*w0+f(h1)*w1+f(h2)*w2;
        h0=h1; h1=h2; h2=cur;
        x[t*p.n+c]=b(v*sig(v));
    }
    h[0]=h0; h[1]=h1; h[2]=h2;
}
KERNEL void conv_batch_ckpt(bf *x,const bf *w,bf *history,bf *ckpt,INFO(Pair)){
    unsigned c=IDX;
    bf *h=history+c*3;
    bf h0=h[0], h1=h[1], h2=h[2];
    float w0=f(w[4*c]), w1=f(w[4*c+1]), w2=f(w[4*c+2]), w3=f(w[4*c+3]);
    for(unsigned t=0;t<p.m;t++){
        bf cur=x[t*p.n+c];
        float v=f(cur)*w3+f(h0)*w0+f(h1)*w1+f(h2)*w2;
        h0=h1; h1=h2; h2=cur;
        x[t*p.n+c]=b(v*sig(v));
        bf *dst=ckpt+(t*p.n+c)*3;
        dst[0]=h0; dst[1]=h1; dst[2]=h2;
    }
    h[0]=h0; h[1]=h1; h[2]=h2;
}
// A warp owns a value coordinate and all 128 key coordinates of its state.
// Keeps state in registers across all p.n tokens in the batch.
KERNEL void product(const bf *q,const bf *k,const bf *v,const bf *decay,const bf *beta,
                    const bf *a_log,const bf *bias,const bf *gate,float *state,bf *out,INFO(One)){
    unsigned col=IDX/32, h=col/64, l=IDX%32;
    float s[4];
    for(int j=0;j<4;j++)s[j]=state[col*128+l+j*32];
    float exp_a=expf(f(a_log[h])), db=f(bias[h]);
    for(unsigned tok=0;tok<p.n;tok++){
        float d=f(decay[tok*24+h])+db;
        float g=expf(-exp_a*(fmaxf(d,0.f)+log1pf(expf(-fabsf(d)))));
        for(int j=0;j<4;j++)s[j]*=g;
        for(int t=0;t<3;t++){
            unsigned r=tok*72+h*3+t;
            float keys[4],norm=0,dot=0;
            for(int j=0;j<4;j++){
                float z=f(k[r*128+l+j*32]); keys[j]=z;norm+=z*z;dot+=z*s[j];
            }
            float inv=rsqrtf(warp_sum(norm)+1e-6f);
            float delta=(f(v[r*64+col%64])-warp_sum(dot)*inv)*sig(f(beta[r]));
            for(int j=0;j<4;j++)s[j]+=delta*keys[j]*inv;
        }
        float norm=0,dot=0;
        unsigned q_row=tok*24+h;
        for(int j=0;j<4;j++){
            float z=f(q[q_row*128+l+j*32]);norm+=z*z;dot+=z*s[j];
        }
        float y=warp_sum(dot)*rsqrtf((warp_sum(norm)+1e-6f)*128.f);
        float z=f(gate[tok*1536+col]);
        if(!l)out[tok*1536+col]=b(y*z*sig(z));
    }
    for(int j=0;j<4;j++)state[col*128+l+j*32]=s[j];
}
// Prefill Gated Delta Product (grid=48 = 2 CTAs/head = 1 CTA/SM on GB10, block=512 = 16 warps).
// Each warp owns 2 value columns (32 V-cols/CTA) and shares 16-token coalesced uint4 SMEM tiles
// of k, q, v, gate, decay, beta, and pre-normalized inv norms (0-ULP bit-exact with product()).
KERNEL void product_prefill(const bf *q,const bf *k,const bf *v,const bf *decay,const bf *beta,
                            const bf *a_log,const bf *bias,const bf *gate,float *state,bf *out,INFO(One)){
    __shared__ bf sk[16][3][128];
    __shared__ bf sq[16][128];
    __shared__ bf sv[16][3][32];
    __shared__ bf sgate[16][32];
    __shared__ float sk_inv[16][3];
    __shared__ float sq_inv[16];
    __shared__ float sg[16];
    __shared__ float sbeta[16][3];

    unsigned tid=threadIdx.x;
    unsigned warp=tid>>5, l=tid&31u;
    unsigned h=blockIdx.x>>1, half=blockIdx.x&1u;
    unsigned v_local=warp*2u;
    unsigned col_base=h*64u+half*32u+v_local;

    float s[2][4];
    #pragma unroll
    for(int m=0;m<2;m++){
        unsigned col=col_base+m;
        #pragma unroll
        for(int j=0;j<4;j++) s[m][j]=state[col*128u+l+j*32u];
    }
    float exp_a=expf(f(a_log[h])), db=f(bias[h]);

    for(unsigned tok0=0;tok0<p.n;tok0+=16u){
        unsigned tile_len=min(16u,p.n-tok0);
        // 1. Coalesced uint4 load of k (tile_len*3*16 <= 768 uint4s)
        for(unsigned idx=tid;idx<tile_len*48u;idx+=512u){
            unsigned row_idx=idx>>4, u4=idx&15u;
            unsigned dt=row_idx/3u, t=row_idx%3u;
            ((uint4*)sk[dt][t])[u4]=((const uint4*)(k+((tok0+dt)*72u+h*3u+t)*128u))[u4];
        }
        // 2. Coalesced uint4 load of q (tile_len*16 <= 256 uint4s)
        if(tid<tile_len*16u){
            unsigned dt=tid>>4, u4=tid&15u;
            ((uint4*)sq[dt])[u4]=((const uint4*)(q+((tok0+dt)*24u+h)*128u))[u4];
        }
        // 3. Coalesced uint4 load of v (tile_len*12 <= 192 uint4s) & gate (tile_len*4 <= 64 uint4s)
        if(tid<tile_len*12u){
            unsigned row_idx=tid>>2, u4=tid&3u;
            unsigned dt=row_idx/3u, t=row_idx%3u;
            ((uint4*)sv[dt][t])[u4]=((const uint4*)(v+((tok0+dt)*72u+h*3u+t)*64u+half*32u))[u4];
        }
        if(tid<tile_len*4u){
            unsigned dt=tid>>2, u4=tid&3u;
            ((uint4*)sgate[dt])[u4]=((const uint4*)(gate+(tok0+dt)*1536u+h*64u+half*32u))[u4];
        }
        if(tid<tile_len){
            float d=f(decay[(tok0+tid)*24u+h])+db;
            sg[tid]=expf(-exp_a*(fmaxf(d,0.f)+log1pf(expf(-fabsf(d)))));
        }
        if(tid<tile_len*3u){
            unsigned dt=tid/3u, t=tid%3u;
            sbeta[dt][t]=sig(f(beta[(tok0+dt)*72u+h*3u+t]));
        }
        __syncthreads();

        // 4. Pre-compute k and q inverse norms once per CTA using exact warp_sum order
        for(unsigned r_idx=warp;r_idx<tile_len*3u;r_idx+=16u){
            unsigned dt=r_idx/3u, t=r_idx%3u;
            float norm=0.f;
            #pragma unroll
            for(int j=0;j<4;j++){ float z=f(sk[dt][t][l+j*32u]); norm+=z*z; }
            float inv=rsqrtf(warp_sum(norm)+1e-6f);
            if(!l) sk_inv[dt][t]=inv;
        }
        if(warp<tile_len){
            float norm=0.f;
            #pragma unroll
            for(int j=0;j<4;j++){ float z=f(sq[warp][l+j*32u]); norm+=z*z; }
            float inv=rsqrtf((warp_sum(norm)+1e-6f)*128.f);
            if(!l) sq_inv[warp]=inv;
        }
        __syncthreads();

        // 5. Advance both V-columns per warp across the 16-token SMEM tile
        for(unsigned dt=0;dt<tile_len;dt++){
            float g_val=sg[dt];
            #pragma unroll
            for(int m=0;m<2;m++)
                #pragma unroll
                for(int j=0;j<4;j++) s[m][j]*=g_val;
            #pragma unroll
            for(int t=0;t<3;t++){
                float keys[4];
                #pragma unroll
                for(int j=0;j<4;j++) keys[j]=f(sk[dt][t][l+j*32u]);
                float inv=sk_inv[dt][t];
                float bt=sbeta[dt][t];
                #pragma unroll
                for(int m=0;m<2;m++){
                    float dot=0.f;
                    #pragma unroll
                    for(int j=0;j<4;j++) dot+=keys[j]*s[m][j];
                    float delta=(f(sv[dt][t][v_local+m])-warp_sum(dot)*inv)*bt;
                    #pragma unroll
                    for(int j=0;j<4;j++) s[m][j]+=delta*keys[j]*inv;
                }
            }
            float qs[4];
            #pragma unroll
            for(int j=0;j<4;j++) qs[j]=f(sq[dt][l+j*32u]);
            float q_inv=sq_inv[dt];
            #pragma unroll
            for(int m=0;m<2;m++){
                float dot=0.f;
                #pragma unroll
                for(int j=0;j<4;j++) dot+=qs[j]*s[m][j];
                float y=warp_sum(dot)*q_inv;
                float z=f(sgate[dt][v_local+m]);
                if(!l) out[(tok0+dt)*1536u+col_base+m]=b(y*z*sig(z));
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<2;m++){
        unsigned col=col_base+m;
        #pragma unroll
        for(int j=0;j<4;j++) state[col*128u+l+j*32u]=s[m][j];
    }
}
KERNEL void product_ckpt(const bf *q,const bf *k,const bf *v,const bf *decay,const bf *beta,
                         const bf *a_log,const bf *bias,const bf *gate,float *state,float *ckpt,
                         bf *out,INFO(One)){
    unsigned col=IDX/32, h=col/64, l=IDX%32;
    float s[4];
    for(int j=0;j<4;j++)s[j]=state[col*128+l+j*32];
    float exp_a=expf(f(a_log[h])), db=f(bias[h]);
    for(unsigned tok=0;tok<p.n;tok++){
        float d=f(decay[tok*24+h])+db;
        float g=expf(-exp_a*(fmaxf(d,0.f)+log1pf(expf(-fabsf(d)))));
        for(int j=0;j<4;j++)s[j]*=g;
        for(int t=0;t<3;t++){
            unsigned r=tok*72+h*3+t;
            float keys[4],norm=0,dot=0;
            for(int j=0;j<4;j++){
                float z=f(k[r*128+l+j*32]); keys[j]=z;norm+=z*z;dot+=z*s[j];
            }
            float inv=rsqrtf(warp_sum(norm)+1e-6f);
            float delta=(f(v[r*64+col%64])-warp_sum(dot)*inv)*sig(f(beta[r]));
            for(int j=0;j<4;j++)s[j]+=delta*keys[j]*inv;
        }
        float norm=0,dot=0;
        unsigned q_row=tok*24+h;
        for(int j=0;j<4;j++){
            float z=f(q[q_row*128+l+j*32]);norm+=z*z;dot+=z*s[j];
            ckpt[(tok*1536+col)*128+l+j*32]=s[j];
        }
        float y=warp_sum(dot)*rsqrtf((warp_sum(norm)+1e-6f)*128.f);
        float z=f(gate[tok*1536+col]);
        if(!l)out[tok*1536+col]=b(y*z*sig(z));
    }
    for(int j=0;j<4;j++)state[col*128+l+j*32]=s[j];
}

// NoPE sparse MQA. Split-IK layout:
//   - ik_code:  [capacity, 128] E4M3 index keys (128-byte aligned per row, uint4 coalesced)
//   - ik_scale: [capacity]      FP32 power-of-two index-key scales
//   - kv:       [capacity, 528] target (4 x 132B E4M3+scale groups: K0, K1, V0, V1)
//               [capacity, 1024] draft (512 x BF16: K[256], V[256])
struct Group {byte code[128];float s;};
__device__ byte *row_kv(byte *kv,unsigned i,unsigned draft){
    return kv+(size_t)i*(draft?1024u:528u);
}
__device__ byte *row_kv_split(byte *prefix_kv,byte *priv_kv,unsigned prefix_len,unsigned i,unsigned draft){
    return (i<prefix_len)?row_kv(prefix_kv,i,draft):row_kv(priv_kv,i-prefix_len,draft);
}
KERNEL void cache_row(const bf *k,const bf *v,const bf *idx,
                      byte *ik_code,float *ik_scale,byte *kv,INFO(Pair)){
    unsigned g=blockIdx.x, r_off=blockIdx.y, i=threadIdx.x;
    unsigned pos=p.n+r_off;
    if(g==4u){
        const bf *x=idx+r_off*128u;
        float a=1e-10f;
        for(int j=i;j<128;j+=32)a=fmaxf(a,fabsf(f(x[j])));
        for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
        float s=scale(a);
        if(!i)ik_scale[pos]=s;
        byte *dst=ik_code+(size_t)pos*128u;
        for(int j=i;j<128;j+=32)dst[j]=byte(fp8pair(s?f(x[j])/s:0,0));
        return;
    }
    const bf *x=(g<2u?k:v)+r_off*256u+128u*(g&1u);
    byte *row_ptr=row_kv(kv,pos,p.m);
    if(p.m){
        bf *dst=(bf*)row_ptr;
        for(int j=i;j<128;j+=32)dst[g*128u+j]=x[j];
        return;
    }
    Group *dst=((Group*)row_ptr)+g;
    float a=0;
    for(int j=i;j<128;j+=32)a=fmaxf(a,fabsf(f(x[j])));
    for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
    float s=scale(a);
    if(!i)dst->s=s;
    for(int j=i;j<128;j+=32)dst->code[j]=byte(fp8pair(s?f(x[j])/s:0,0));
}
__device__ unsigned ordered(float x){
    unsigned v=__float_as_uint(x);
    return v&0x80000000?~v:v^0x80000000;
}
__device__ unsigned block_scan(unsigned flag,unsigned lane,unsigned *warp_sums,unsigned &total){
    unsigned mask=__ballot_sync(0xffffffff,flag);
    unsigned w=lane/32, l=lane%32;
    unsigned in_warp=__popc(mask&((1u<<l)-1u));
    if(l==31)warp_sums[w]=in_warp+flag;
    __syncthreads();
    unsigned prefix=0, sum=0;
    for(unsigned k=0;k<8;k++){
        if(k<w)prefix+=warp_sums[k];
        sum+=warp_sums[k];
    }
    __syncthreads();
    total=sum;
    return prefix+in_warp;
}
// Pre-quantize all rows*4 indexer query heads once into E4M3 + scaled weights.
// One warp per (row, head) index rh < p.n (p.n = rows * 4).
KERNEL void pack_index_q(const bf *q,const bf *w,unsigned *q_code,float *qw,INFO(One)){
    unsigned rh=IDX/32, l=IDX%32;
    if(rh>=p.n)return;
    const bf *qr=q+rh*128;
    float a=1e-10f;
    for(int j=l;j<128;j+=32)a=fmaxf(a,fabsf(f(qr[j])));
    for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
    float s=scale(a);
    unsigned base=l*4;
    q_code[rh*32+l]=unsigned(fp8pair(f(qr[base])/s,f(qr[base+1])/s))
                   |(unsigned(fp8pair(f(qr[base+2])/s,f(qr[base+3])/s))<<16);
    if(!l)qw[rh]=f(w[rh])*s;
}
// Tensor-core batched indexer scoring over contiguous Split-IK buffers:
// hoists up to 64 queries (16 warps x 4 queries x 4 heads = 256 M-rows) into registers
// once per block and loads 8 contiguous 128-byte index keys via 64 coalesced uint4 reads
// (identical layout for target and draft, zero draft branch).
// Hex: a = causal_base, b = score_stride, c = s, d = q_off, e = key_offset, f = n_keys.
// SMEM-buffered uint4-flushed split-plane index scorer writing ordered(float)
// split into (scores_hi, scores_lo) u16 planes (same 4 B/score total slab).
// - index_scores_tc (prefill s > 8): 256 keys/CTA (4x64 chunks), 32-key SMEM step
//   (4x fewer barriers & q_code reloads), 20 KiB SMEM, 128-byte uint4 cacheline flush.
// - index_scores_tc_small (decode s <= 8): 64 keys/CTA, 8-key SMEM step, 3 KiB SMEM.
template<unsigned MaxRows, unsigned KeyStep, unsigned ChunksPerCta>
__device__ void index_scores_tc_impl(const unsigned *q_code,const float *qw,
                                     const uint4 *ik_code,const float *ik_scale,
                                     bf *scores_hi,bf *scores_lo,Hex p){
    unsigned s=p.c;
    unsigned tid=threadIdx.x, w=tid/32u, lane=tid%32u;
    unsigned group=lane/4u, j=lane%4u;
    __shared__ unsigned sk_code[KeyStep][32];
    __shared__ float sk_s[KeyStep];
    __shared__ bf out_hi[MaxRows][64];
    __shared__ bf out_lo[MaxRows][64];
    unsigned m0=min(w*16u+group,s*4u-1u);
    unsigned m1=min(w*16u+group+8u,s*4u-1u);
    unsigned rh0=p.d*4u+m0, rh1=p.d*4u+m1;
    unsigned a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for(unsigned tw=0;tw<4;tw++){
        unsigned base=tw*8u+j;
        a0[tw]=q_code[rh0*32u+base];
        a1[tw]=q_code[rh1*32u+base];
        a2[tw]=q_code[rh0*32u+base+4u];
        a3[tw]=q_code[rh1*32u+base+4u];
    }
    float w0=qw[rh0], w1=qw[rh1];
    unsigned sa=127u, sb=127u;
    bf z=0;
    constexpr unsigned STEPS = 64u / KeyStep;
    constexpr unsigned NTILES = KeyStep / 8u;
    unsigned cta_base=blockIdx.x*(64u*ChunksPerCta);
    for(unsigned ch=0;ch<ChunksPerCta;ch++){
        unsigned block_base=cta_base+ch*64u;
        if(block_base>=p.f)break;
        for(unsigned step=0;step<STEPS;step++){
            unsigned pos_base=block_base+step*KeyStep;
            if(pos_base>=p.f)break;
            for(unsigned idx=tid;idx<KeyStep*8u;idx+=blockDim.x){
                unsigned k=idx>>3, w4=idx&7u;
                unsigned pos=min(pos_base+k,p.f-1u);
                uint4 v=ik_code[(size_t)pos*8u+w4];
                sk_code[k][w4*4u+0u]=v.x;
                sk_code[k][w4*4u+1u]=v.y;
                sk_code[k][w4*4u+2u]=v.z;
                sk_code[k][w4*4u+3u]=v.w;
            }
            if(tid<KeyStep){
                unsigned pos=min(pos_base+tid,p.f-1u);
                sk_s[tid]=ik_scale[pos];
            }
            __syncthreads();
            #pragma unroll
            for(unsigned nt=0;nt<NTILES;nt++){
                unsigned krow=nt*8u+group;
                float c0=0,c1=0,c2=0,c3=0;
                #pragma unroll
                for(unsigned tw=0;tw<4;tw++){
                    unsigned base=tw*8u+j;
                    unsigned b0=sk_code[krow][base];
                    unsigned b1=sk_code[krow][base+4u];
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                        :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
                        :"r"(a0[tw]),"r"(a1[tw]),"r"(a2[tw]),"r"(a3[tw]),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                }
                c0=w0*fmaxf(0.f,c0); c1=w0*fmaxf(0.f,c1);
                c2=w1*fmaxf(0.f,c2); c3=w1*fmaxf(0.f,c3);
                c0+=__shfl_xor_sync(0xffffffff,c0,4); c1+=__shfl_xor_sync(0xffffffff,c1,4);
                c2+=__shfl_xor_sync(0xffffffff,c2,4); c3+=__shfl_xor_sync(0xffffffff,c3,4);
                c0+=__shfl_xor_sync(0xffffffff,c0,8); c1+=__shfl_xor_sync(0xffffffff,c1,8);
                c2+=__shfl_xor_sync(0xffffffff,c2,8); c3+=__shfl_xor_sync(0xffffffff,c3,8);
                if((group&3u)==0u){
                    unsigned r_lo=w*4u+(group>>2);
                    unsigned r_hi=r_lo+2u;
                    unsigned lc0=step*KeyStep+nt*8u+2u*j, lc1=lc0+1u;
                    float s0=sk_s[nt*8u+2u*j], s1=sk_s[nt*8u+2u*j+1u];
                    if(r_lo<s){
                        unsigned u0=ordered(c0*s0), u1=ordered(c1*s1);
                        out_hi[r_lo][lc0]=(bf)(u0>>16); out_hi[r_lo][lc1]=(bf)(u1>>16);
                        out_lo[r_lo][lc0]=(bf)(u0&0xffffu); out_lo[r_lo][lc1]=(bf)(u1&0xffffu);
                    }
                    if(r_hi<s){
                        unsigned u0=ordered(c2*s0), u1=ordered(c3*s1);
                        out_hi[r_hi][lc0]=(bf)(u0>>16); out_hi[r_hi][lc1]=(bf)(u1>>16);
                        out_lo[r_hi][lc0]=(bf)(u0&0xffffu); out_lo[r_hi][lc1]=(bf)(u1&0xffffu);
                    }
                }
            }
            __syncthreads();
        }
        unsigned valid_k=min(64u,p.f-block_base);
        unsigned g_base=p.e+block_base;
        bool aligned_u4=((g_base&7u)==0u) && ((p.b&7u)==0u);
        if(aligned_u4 && valid_k==64u && g_base+64u<=p.a+1u){
            for(unsigned idx=tid;idx<s*8u;idx+=blockDim.x){
                unsigned rr=idx>>3, u4=idx&7u;
                ((uint4*)(scores_hi+(size_t)rr*p.b+g_base))[u4]=((const uint4*)out_hi[rr])[u4];
            }
            for(unsigned idx=tid;idx<s*8u;idx+=blockDim.x){
                unsigned rr=idx>>3, u4=idx&7u;
                ((uint4*)(scores_lo+(size_t)rr*p.b+g_base))[u4]=((const uint4*)out_lo[rr])[u4];
            }
        } else {
            for(unsigned idx=tid;idx<s*valid_k;idx+=blockDim.x){
                unsigned rr=idx/valid_k, cc=idx%valid_k;
                unsigned gg=g_base+cc;
                if(gg<p.a+rr+1u){
                    scores_hi[(size_t)rr*p.b+gg]=out_hi[rr][cc];
                    scores_lo[(size_t)rr*p.b+gg]=out_lo[rr][cc];
                }
            }
        }
        if(ch+1u<ChunksPerCta)__syncthreads();
    }
}
KERNEL void index_scores_tc(const unsigned *q_code,const float *qw,
                            const uint4 *ik_code,const float *ik_scale,
                            bf *scores_hi,bf *scores_lo,INFO(Hex)){
    index_scores_tc_impl<64u, 32u, 4u>(q_code,qw,ik_code,ik_scale,scores_hi,scores_lo,p);
}
KERNEL void index_scores_tc_small(const unsigned *q_code,const float *qw,
                                  const uint4 *ik_code,const float *ik_scale,
                                  bf *scores_hi,bf *scores_lo,INFO(Hex)){
    index_scores_tc_impl<8u, 8u, 1u>(q_code,qw,ik_code,ik_scale,scores_hi,scores_lo,p);
}
__device__ void bitonic_sort_2048(unsigned *arr,unsigned lane){
    for(unsigned k=2u;k<=2048u;k<<=1){
        for(unsigned j=k>>1;j>0u;j>>=1){
            for(unsigned step=0u;step<4u;step++){
                unsigned idx=step*256u+lane;
                unsigned pos=((idx&~(j-1u))<<1)|(idx&(j-1u));
                unsigned ixj=pos^j;
                unsigned a=arr[pos], b=arr[ixj];
                bool asc=((pos&k)==0u);
                if((a>b)==asc){arr[pos]=b;arr[ixj]=a;}
            }
            __syncthreads();
        }
    }
}

__device__ unsigned ldcg(const unsigned *p){
    unsigned v;
    asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(v):"l"(p));
    return v;
}
__device__ void choose_finish_small(unsigned *sh,unsigned *s_gt,unsigned *s_ci,
                                    unsigned *id_out,unsigned *meta,
                                    unsigned b1,unsigned rem,unsigned bcnt,unsigned lane){
    // Find exact 32-bit key among the <= 2048 candidates in sh[0..bcnt] via 19-bit binary radix
    // (after 13-bit top Pass 1: ordered(x) >> 19).
    unsigned key=b1<<19;
    __shared__ unsigned counts[256];
    for(unsigned bit=1u<<18;bit;bit>>=1){
        unsigned n=0u;
        for(unsigned k=lane;k<bcnt;k+=256u)n+=(sh[k]>=(key|bit));
        counts[lane]=n;
        __syncthreads();
        for(unsigned step=128u;step;step>>=1){
            if(lane<step)counts[lane]+=counts[lane+step];
            __syncthreads();
        }
        if(counts[0]>=rem)key|=bit;
        __syncthreads();
    }
    // Split candidates into > key (appended to s_gt) and == key (packed into id_out scratch then sorted in sh).
    if(lane==0u){meta[0]=key; meta[5]=0u;}
    __syncthreads();
    for(unsigned k=lane;k<bcnt;k+=256u){
        unsigned u=sh[k], idx=s_ci[k];
        if(u>key){
            unsigned d=atomicAdd(&meta[4],1u);
            s_gt[d]=idx;
        }else if(u==key){
            unsigned d=atomicAdd(&meta[5],1u);
            id_out[d]=idx;
        }
    }
    __syncthreads();
    unsigned total_gt=meta[4], eq_cnt=meta[5];
    for(unsigned k=lane;k<2048u;k+=256u)sh[k]=(k<eq_cnt)?id_out[k]:0xffffffffu;
    __syncthreads();
    bitonic_sort_2048(s_gt,lane);
    bitonic_sort_2048(sh,lane);
    for(unsigned k=lane;k<2048u;k+=256u){
        id_out[k]=(k<total_gt)?s_gt[k]:sh[k-total_gt];
    }
}
__device__ void choose_fallback_large(const bf *s_hi,const bf *s_lo,unsigned *id_out,unsigned *sh,
                                      unsigned *meta,unsigned n_r,unsigned b1,unsigned rem,unsigned lane){
    unsigned prefix=b1<<19, mask=8191u<<19;
    const unsigned shifts[2]={9u,0u};
    const unsigned bcounts[2]={1024u,512u};
    for(unsigned pass=0u;pass<2u;pass++){
        unsigned shift=shifts[pass], bins=bcounts[pass], bmask=bins-1u;
        for(unsigned k=lane;k<bins;k+=256u)sh[k]=0u;
        __syncthreads();
        for(unsigned j=lane;j<n_r;j+=256u){
            unsigned hi=(unsigned)s_hi[j];
            if(((hi<<16)&mask)==prefix || pass==1u){
                unsigned u=(hi<<16)|(unsigned)s_lo[j];
                if((u&mask)==prefix)atomicAdd(&sh[(u>>shift)&bmask],1u);
            }
        }
        __syncthreads();
        if(lane==0u){
            unsigned gt=0u, sel=0u;
            for(int b=(int)bins-1;b>=0;b--){
                unsigned c=sh[b];
                if(gt+c>=rem){sel=(unsigned)b;break;}
                gt+=c;
            }
            meta[0]=sel; meta[2]=rem-gt;
        }
        __syncthreads();
        prefix|=meta[0]<<shift;
        mask|=bmask<<shift;
        rem=meta[2];
    }
    unsigned key=prefix;
    __shared__ unsigned ws[8];
    unsigned out_n=0u;
    for(unsigned base=0u;base<n_r;base+=256u){
        unsigned j=base+lane;
        unsigned flag=0u;
        if(j<n_r){
            unsigned hi=(unsigned)s_hi[j];
            if(hi>(key>>16))flag=1u;
            else if(hi==(key>>16) && (unsigned)s_lo[j]>(key&0xffffu))flag=1u;
        }
        unsigned tot=0u;
        unsigned rk=block_scan(flag,lane,ws,tot);
        if(flag && out_n+rk<2048u)id_out[out_n+rk]=j;
        out_n+=tot;
    }
    if(out_n<2048u){
        for(unsigned base=0u;base<n_r && out_n<2048u;base+=256u){
            unsigned j=base+lane;
            unsigned flag=0u;
            if(j<n_r){
                unsigned hi=(unsigned)s_hi[j];
                if(hi==(key>>16) && (unsigned)s_lo[j]==(key&0xffffu))flag=1u;
            }
            unsigned tot=0u;
            unsigned rk=block_scan(flag,lane,ws,tot);
            if(flag && out_n+rk<2048u)id_out[out_n+rk]=j;
            out_n+=tot;
        }
    }
}

// Single-launch per-row split-plane (hi16, lo16) top-2048 selector:
// Pass 1 & Pass 2 scan only the 16-bit high plane via uint4 (8 scores/load, 2x less read
// bandwidth) and touch s_lo only for the <=2048 cutoff-bin candidates to preserve exact
// 32-bit ordered(float) ties and ascending index order.
KERNEL void choose(const bf *scores_hi,const bf *scores_lo,unsigned *ids,INFO(Pair)){
    unsigned lane=threadIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1u;
    unsigned *id_out=ids+r*2048u;
    if(n_r<=2048u){
        for(unsigned j=lane;j<n_r;j+=256u)id_out[j]=j;
        return;
    }
    const bf *s_hi=scores_hi+(size_t)r*p.m;
    const bf *s_lo=scores_lo+(size_t)r*p.m;
    __shared__ unsigned buf[8192];
    __shared__ unsigned meta[6];
    unsigned mis=((unsigned)((unsigned long long)s_hi>>1))&7u;
    unsigned lead=(8u-mis)&7u;
    unsigned lo8=min(lead,n_r);
    unsigned hi8=lo8+((n_r-lo8)&~7u);

    for(unsigned k=lane;k<8192u;k+=256u)buf[k]=0u;
    __syncthreads();
    if(lane<lo8)atomicAdd(&buf[s_hi[lane]>>3],1u);
    for(unsigned base=lo8;base<hi8;base+=2048u){
        unsigned j=base+lane*8u;
        if(j<hi8){
            uint4 v=*(const uint4*)(s_hi+j);
            atomicAdd(&buf[(v.x&0xffffu)>>3],1u);
            atomicAdd(&buf[(v.x>>19)],1u);
            atomicAdd(&buf[(v.y&0xffffu)>>3],1u);
            atomicAdd(&buf[(v.y>>19)],1u);
            atomicAdd(&buf[(v.z&0xffffu)>>3],1u);
            atomicAdd(&buf[(v.z>>19)],1u);
            atomicAdd(&buf[(v.w&0xffffu)>>3],1u);
            atomicAdd(&buf[(v.w>>19)],1u);
        }
    }
    if(hi8+lane<n_r)atomicAdd(&buf[s_hi[hi8+lane]>>3],1u);
    __syncthreads();
    if(lane==0u){
        unsigned gt=0u, sel=0u, bcnt=0u;
        for(int b=8191;b>=0;b--){
            unsigned c=buf[b];
            if(gt+c>=2048u){sel=(unsigned)b;bcnt=c;break;}
            gt+=c;
        }
        meta[0]=sel; meta[1]=gt; meta[2]=2048u-gt; meta[3]=bcnt; meta[4]=0u; meta[5]=0u;
    }
    __syncthreads();
    unsigned b1=meta[0], bcnt=meta[3];

    if(bcnt<=2048u){
        unsigned *s_gt=buf;
        unsigned *sh=buf+2048u;
        unsigned *s_ci=buf+4096u;
        for(unsigned k=lane;k<2048u;k+=256u){s_gt[k]=0xffffffffu; sh[k]=0u; s_ci[k]=0xffffffffu;}
        __syncthreads();
        if(lane<lo8){
            unsigned h=s_hi[lane], bin=h>>3;
            if(bin>b1){unsigned d=atomicAdd(&meta[4],1u); s_gt[d]=lane;}
            else if(bin==b1){unsigned d=atomicAdd(&meta[5],1u); sh[d]=(h<<16)|(unsigned)s_lo[lane]; s_ci[d]=lane;}
        }
        for(unsigned base=lo8;base<hi8;base+=2048u){
            unsigned j=base+lane*8u;
            if(j<hi8){
                uint4 v=*(const uint4*)(s_hi+j);
                unsigned hs[8]={
                    v.x&0xffffu, v.x>>16,
                    v.y&0xffffu, v.y>>16,
                    v.z&0xffffu, v.z>>16,
                    v.w&0xffffu, v.w>>16,
                };
                #pragma unroll
                for(unsigned k=0u;k<8u;k++){
                    unsigned bin=hs[k]>>3;
                    if(bin>b1){unsigned d=atomicAdd(&meta[4],1u); s_gt[d]=j+k;}
                    else if(bin==b1){unsigned d=atomicAdd(&meta[5],1u); sh[d]=(hs[k]<<16)|(unsigned)s_lo[j+k]; s_ci[d]=j+k;}
                }
            }
        }
        if(hi8+lane<n_r){
            unsigned j=hi8+lane, h=s_hi[j], bin=h>>3;
            if(bin>b1){unsigned d=atomicAdd(&meta[4],1u); s_gt[d]=j;}
            else if(bin==b1){unsigned d=atomicAdd(&meta[5],1u); sh[d]=(h<<16)|(unsigned)s_lo[j]; s_ci[d]=j;}
        }
        __syncthreads();
        choose_finish_small(sh,s_gt,s_ci,id_out,meta,b1,meta[2],bcnt,lane);
        return;
    }

    choose_fallback_large(s_hi,s_lo,id_out,buf,meta,n_r,b1,meta[2],lane);
}

// Multi-block (48-SM) Pass 1 over scores_hi for small decode/verify batches (s <= 8).
KERNEL void choose_hist_par(const bf *scores_hi,unsigned *work,INFO(Pair)){
    unsigned lane=threadIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1u;
    if(n_r<=2048u)return;
    unsigned chunk=(n_r+gridDim.x-1u)/gridDim.x;
    unsigned start=min(blockIdx.x*chunk,n_r);
    unsigned end=min(start+chunk,n_r);
    unsigned len=end-start;
    if(!len)return;
    const bf *s_hi=scores_hi+(size_t)r*p.m+start;
    __shared__ unsigned hist[8192];
    for(unsigned k=lane;k<8192u;k+=256u)hist[k]=0u;
    __syncthreads();
    unsigned mis=((unsigned)((unsigned long long)s_hi>>1))&7u;
    unsigned lead=(8u-mis)&7u;
    unsigned lo8=min(lead,len);
    unsigned hi8=lo8+((len-lo8)&~7u);
    if(lane<lo8)atomicAdd(&hist[s_hi[lane]>>3],1u);
    for(unsigned base=lo8;base<hi8;base+=2048u){
        unsigned j=base+lane*8u;
        if(j<hi8){
            uint4 v=*(const uint4*)(s_hi+j);
            atomicAdd(&hist[(v.x&0xffffu)>>3],1u);
            atomicAdd(&hist[(v.x>>19)],1u);
            atomicAdd(&hist[(v.y&0xffffu)>>3],1u);
            atomicAdd(&hist[(v.y>>19)],1u);
            atomicAdd(&hist[(v.z&0xffffu)>>3],1u);
            atomicAdd(&hist[(v.z>>19)],1u);
            atomicAdd(&hist[(v.w&0xffffu)>>3],1u);
            atomicAdd(&hist[(v.w>>19)],1u);
        }
    }
    if(hi8+lane<len)atomicAdd(&hist[s_hi[hi8+lane]>>3],1u);
    __syncthreads();
    unsigned *ghist=work+r*14352u;
    for(unsigned k=lane;k<8192u;k+=256u){
        unsigned c=hist[k];
        if(c)atomicAdd(&ghist[k],c);
    }
}

KERNEL void choose_collect_par(const bf *scores_hi,const bf *scores_lo,unsigned *work,unsigned *ids,INFO(Pair)){
    unsigned lane=threadIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1u;
    unsigned *id_out=ids+r*2048u;
    if(n_r<=2048u){
        if(blockIdx.x==0u){
            for(unsigned j=lane;j<n_r;j+=256u)id_out[j]=j;
        }
        return;
    }
    unsigned *row_w=work+r*14352u;
    unsigned *ghist=row_w;
    unsigned *g_gt=row_w+8192u;
    unsigned *g_cu=row_w+10240u;
    unsigned *g_ci=row_w+12288u;
    unsigned *g_meta=row_w+14336u;

    __shared__ unsigned buf[8192];
    __shared__ unsigned meta[6];

    for(unsigned k=lane;k<8192u;k+=256u)buf[k]=ghist[k];
    __syncthreads();
    if(lane==0u){
        unsigned gt=0u, sel=0u, bcnt=0u;
        for(int b=8191;b>=0;b--){
            unsigned c=buf[b];
            if(gt+c>=2048u){sel=(unsigned)b;bcnt=c;break;}
            gt+=c;
        }
        meta[0]=sel; meta[1]=gt; meta[2]=2048u-gt; meta[3]=bcnt; meta[4]=0u; meta[5]=0u;
    }
    __syncthreads();
    unsigned b1=meta[0], rem=meta[2], bcnt=meta[3];

    if(bcnt<=2048u){
        unsigned chunk=(n_r+gridDim.x-1u)/gridDim.x;
        unsigned start=min(blockIdx.x*chunk,n_r);
        unsigned end=min(start+chunk,n_r);
        unsigned len=end-start;
        if(len){
            const bf *s_hi=scores_hi+(size_t)r*p.m+start;
            const bf *s_lo=scores_lo+(size_t)r*p.m+start;
            unsigned mis=((unsigned)((unsigned long long)s_hi>>1))&7u;
            unsigned lead=(8u-mis)&7u;
            unsigned lo8=min(lead,len);
            unsigned hi8=lo8+((len-lo8)&~7u);
            if(lane<lo8){
                unsigned h=s_hi[lane], bin=h>>3;
                if(bin>b1){unsigned d=atomicAdd(&g_meta[0],1u); g_gt[d]=start+lane;}
                else if(bin==b1){unsigned d=atomicAdd(&g_meta[1],1u); g_cu[d]=(h<<16)|(unsigned)s_lo[lane]; g_ci[d]=start+lane;}
            }
            for(unsigned base=lo8;base<hi8;base+=2048u){
                unsigned j=base+lane*8u;
                if(j<hi8){
                    uint4 v=*(const uint4*)(s_hi+j);
                    unsigned hs[8]={
                        v.x&0xffffu, v.x>>16,
                        v.y&0xffffu, v.y>>16,
                        v.z&0xffffu, v.z>>16,
                        v.w&0xffffu, v.w>>16,
                    };
                    #pragma unroll
                    for(unsigned k=0u;k<8u;k++){
                        unsigned bin=hs[k]>>3;
                        if(bin>b1){unsigned d=atomicAdd(&g_meta[0],1u); g_gt[d]=start+j+k;}
                        else if(bin==b1){unsigned d=atomicAdd(&g_meta[1],1u); g_cu[d]=(hs[k]<<16)|(unsigned)s_lo[j+k]; g_ci[d]=start+j+k;}
                    }
                }
            }
            if(hi8+lane<len){
                unsigned j=hi8+lane, h=s_hi[j], bin=h>>3;
                if(bin>b1){unsigned d=atomicAdd(&g_meta[0],1u); g_gt[d]=start+j;}
                else if(bin==b1){unsigned d=atomicAdd(&g_meta[1],1u); g_cu[d]=(h<<16)|(unsigned)s_lo[j]; g_ci[d]=start+j;}
            }
        }
        __syncthreads();
        __threadfence();
        if(lane==0u){
            unsigned done=atomicAdd(&g_meta[2],1u)+1u;
            meta[5]=(done==gridDim.x)?1u:0u;
        }
        __syncthreads();
        if(!meta[5])return;

        unsigned gt_cnt=ldcg(&g_meta[0]), c_cnt=ldcg(&g_meta[1]);
        unsigned *s_gt=buf;
        unsigned *sh=buf+2048u;
        unsigned *s_ci=buf+4096u;
        for(unsigned k=lane;k<2048u;k+=256u){
            s_gt[k]=(k<gt_cnt)?ldcg(&g_gt[k]):0xffffffffu;
            sh[k]=(k<c_cnt)?ldcg(&g_cu[k]):0u;
            s_ci[k]=(k<c_cnt)?ldcg(&g_ci[k]):0xffffffffu;
        }
        if(lane==0u){meta[4]=gt_cnt;}
        __syncthreads();
        choose_finish_small(sh,s_gt,s_ci,id_out,meta,b1,rem,c_cnt,lane);
        return;
    }

    if(blockIdx.x!=0u)return;
    const bf *s_hi=scores_hi+(size_t)r*p.m;
    const bf *s_lo=scores_lo+(size_t)r*p.m;
    choose_fallback_large(s_hi,s_lo,id_out,buf,meta,n_r,b1,rem,lane);
}

// Batched sparse MQA attention over Split-IK kv buffer: blockIdx.x = head [0..16), blockIdx.y = query row r.
// p.a = start_pos + off, p.b = draft, p.c = use_ids, p.d = off, p.e = prefix_len.
KERNEL void attend(const bf *q,byte *prefix_kv,byte *kv,const unsigned *ids,bf *out,INFO(Quint)){
    unsigned i=threadIdx.x, w=i/32, l=i%32, h=blockIdx.x, r=blockIdx.y;
    unsigned n_r=min(p.a+r+1,2048u);
    const bf *qr=q+((p.d+r)*16+h)*256;
    const unsigned *id_row=ids+r*2048;
    // Hoist each lane's 8 query coordinates into registers once across all n_r keys.
    float q0[4], q1[4];
    unsigned qoff=l*4;
    for(int t=0;t<4;t++){
        q0[t]=f(qr[qoff+t]);
        q1[t]=f(qr[128+qoff+t]);
    }
    __shared__ float scores[2048];
    __shared__ float wbuf[8];
    for(unsigned j=w;j<n_r;j+=8){
        unsigned key_id=p.c?id_row[j]:j;
        byte *row_ptr=row_kv_split(prefix_kv,kv,p.e,key_id,p.b);
        float dot=0;
        if(p.b){
            const bf *kb=(const bf*)row_ptr;
            for(int t=0;t<4;t++){
                dot+=q0[t]*f(kb[qoff+t])+q1[t]*f(kb[128+qoff+t]);
            }
        }else{
            Group *g0=(Group*)row_ptr, *g1=g0+1;
            unsigned w0=*(const unsigned*)(g0->code+qoff);
            unsigned w1=*(const unsigned*)(g1->code+qoff);
            unsigned p00,p01,p10,p11;
            asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p00):"h"((bf)(w0&0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p01):"h"((bf)(w0>>16)));
            asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p10):"h"((bf)(w1&0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(p11):"h"((bf)(w1>>16)));
            float f0,f1,f2,f3;
            asm("cvt.f32.f16 %0,%1;":"=f"(f0):"h"((bf)(p00&0xffffu)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f1):"h"((bf)(p00>>16)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f2):"h"((bf)(p01&0xffffu)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f3):"h"((bf)(p01>>16)));
            float d0=q0[0]*f0+q0[1]*f1+q0[2]*f2+q0[3]*f3;
            asm("cvt.f32.f16 %0,%1;":"=f"(f0):"h"((bf)(p10&0xffffu)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f1):"h"((bf)(p10>>16)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f2):"h"((bf)(p11&0xffffu)));
            asm("cvt.f32.f16 %0,%1;":"=f"(f3):"h"((bf)(p11>>16)));
            float d1=q1[0]*f0+q1[1]*f1+q1[2]*f2+q1[3]*f3;
            dot=d0*g0->s+d1*g1->s;
        }
        dot=warp_sum(dot);
        if(l==0)scores[j]=dot/16.f;
    }
    __syncthreads();
    // Block-parallel max reduction across n_r scores.
    float lmx=-1.f/0.f;
    for(unsigned j=i;j<n_r;j+=256)lmx=fmaxf(lmx,scores[j]);
    for(int off=16;off;off/=2)lmx=fmaxf(lmx,__shfl_xor_sync(0xffffffff,lmx,off));
    if(l==0)wbuf[w]=lmx;
    __syncthreads();
    float mx=wbuf[0];
    for(int k=1;k<8;k++)mx=fmaxf(mx,wbuf[k]);
    __syncthreads();
    // Block-parallel expf + denominator sum once per key (256x fewer expf calls).
    float lden=0;
    for(unsigned j=i;j<n_r;j+=256){
        float a=expf(scores[j]-mx);
        scores[j]=a;
        lden+=a;
    }
    lden=warp_sum(lden);
    if(l==0)wbuf[w]=lden;
    __syncthreads();
    float den=0;
    for(int k=0;k<8;k++)den+=wbuf[k];
    float inv_den=1.f/den;
    float v=0;
    unsigned vgrp=2u+(i>>7), voff=i&127u;
    if(p.b){
        for(unsigned j=0;j<n_r;j++){
            unsigned key_id=p.c?id_row[j]:j;
            const bf *vb=(const bf*)row_kv_split(prefix_kv,kv,p.e,key_id,1);
            v+=scores[j]*f(vb[256+i]);
        }
    }else{
        for(unsigned j=0;j<n_r;j++){
            unsigned key_id=p.c?id_row[j]:j;
            Group *vg=((Group*)row_kv_split(prefix_kv,kv,p.e,key_id,0))+vgrp;
            v+=scores[j]*(unpack(vg->code[voff])*vg->s);
        }
    }
    out[((p.d+r)*16+h)*256+i]=b(v*inv_den);
}

// MQA 8-head shared-KV single-pass online-softmax sparse attention (for s >= 8)
// over Split-IK kv buffer: blockIdx.x in [0..2) covers 8 heads, blockIdx.y = query row r.
// Loads each selected key's K and V once into 8 KiB shared memory (tiles of 4 keys)
// for all 8 heads, cutting kv global reads 8x vs per-head attend.
// Quint: a = start_pos + off, b = draft, c = use_ids, d = off, e = prefix_len.
KERNEL void attend_mqa8(const bf *q,byte *prefix_kv,byte *kv,const unsigned *ids,bf *out,INFO(Quint)){
    __shared__ float sk[4][256];
    __shared__ float sv[4][256];
    unsigned i=threadIdx.x, w=i>>5, l=i&31u;
    unsigned h=blockIdx.x*8u+w, r=blockIdx.y;
    unsigned n_r=min(p.a+r+1u,2048u);
    const bf *qr=q+((p.d+r)*16u+h)*256u;
    const unsigned *id_row=ids+r*2048u;
    float q0[4], q1[4];
    unsigned qoff=l*4u;
    #pragma unroll
    for(int t=0;t<4;t++){
        q0[t]=f(qr[qoff+t]);
        q1[t]=f(qr[128u+qoff+t]);
    }
    float mx=-1.f/0.f, den=0.f;
    float a0[4]={0,0,0,0}, a1[4]={0,0,0,0};
    unsigned tk_load=i>>6;
    unsigned lane64=i&63u;
    unsigned c_off=lane64*4u;
    for(unsigned base=0;base<n_r;base+=4u){
        unsigned cnt=min(4u,n_r-base);
        if(tk_load<cnt){
            unsigned key_id=p.c?id_row[base+tk_load]:(base+tk_load);
            byte *row_ptr=row_kv_split(prefix_kv,kv,p.e,key_id,p.b);
            if(p.b){
                const bf *kb=(const bf*)row_ptr;
                const bf *vb=kb+256u;
                #pragma unroll
                for(int t=0;t<4;t++){
                    sk[tk_load][c_off+t]=f(kb[c_off+t]);
                    sv[tk_load][c_off+t]=f(vb[c_off+t]);
                }
            }else{
                unsigned grp_idx=c_off>>7;
                unsigned in_grp=c_off&127u;
                Group *gr=(Group*)row_ptr;
                Group *gk=gr+grp_idx;
                Group *gv=gr+2u+grp_idx;
                unsigned wk=*(const unsigned*)(gk->code+in_grp);
                unsigned wv=*(const unsigned*)(gv->code+in_grp);
                float kscale=gk->s, vscale=gv->s;
                unsigned pk0,pk1,pv0,pv1;
                asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pk0):"h"((bf)(wk&0xffffu)));
                asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pk1):"h"((bf)(wk>>16)));
                asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pv0):"h"((bf)(wv&0xffffu)));
                asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pv1):"h"((bf)(wv>>16)));
                float f0,f1,f2,f3;
                asm("cvt.f32.f16 %0,%1;":"=f"(f0):"h"((bf)(pk0&0xffffu)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f1):"h"((bf)(pk0>>16)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f2):"h"((bf)(pk1&0xffffu)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f3):"h"((bf)(pk1>>16)));
                sk[tk_load][c_off+0]=f0*kscale; sk[tk_load][c_off+1]=f1*kscale;
                sk[tk_load][c_off+2]=f2*kscale; sk[tk_load][c_off+3]=f3*kscale;
                asm("cvt.f32.f16 %0,%1;":"=f"(f0):"h"((bf)(pv0&0xffffu)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f1):"h"((bf)(pv0>>16)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f2):"h"((bf)(pv1&0xffffu)));
                asm("cvt.f32.f16 %0,%1;":"=f"(f3):"h"((bf)(pv1>>16)));
                sv[tk_load][c_off+0]=f0*vscale; sv[tk_load][c_off+1]=f1*vscale;
                sv[tk_load][c_off+2]=f2*vscale; sv[tk_load][c_off+3]=f3*vscale;
            }
        }
        __syncthreads();
        for(unsigned tk=0;tk<cnt;tk++){
            float4 k0=*(const float4*)&sk[tk][qoff];
            float4 k1=*(const float4*)&sk[tk][128u+qoff];
            float dot=q0[0]*k0.x+q0[1]*k0.y+q0[2]*k0.z+q0[3]*k0.w
                     +q1[0]*k1.x+q1[1]*k1.y+q1[2]*k1.z+q1[3]*k1.w;
            float sc=warp_sum(dot)*(1.f/16.f);
            float nmx=fmaxf(mx,sc);
            float alpha=expf(mx-nmx);
            float beta=expf(sc-nmx);
            den=den*alpha+beta;
            float4 v0=*(const float4*)&sv[tk][qoff];
            float4 v1=*(const float4*)&sv[tk][128u+qoff];
            a0[0]=a0[0]*alpha+beta*v0.x; a0[1]=a0[1]*alpha+beta*v0.y;
            a0[2]=a0[2]*alpha+beta*v0.z; a0[3]=a0[3]*alpha+beta*v0.w;
            a1[0]=a1[0]*alpha+beta*v1.x; a1[1]=a1[1]*alpha+beta*v1.y;
            a1[2]=a1[2]*alpha+beta*v1.z; a1[3]=a1[3]*alpha+beta*v1.w;
            mx=nmx;
        }
        __syncthreads();
    }
    float inv_den=1.f/den;
    bf *orow=out+((p.d+r)*16u+h)*256u;
    #pragma unroll
    for(int t=0;t<4;t++){
        orow[qoff+t]=b(a0[t]*inv_den);
        orow[128u+qoff+t]=b(a1[t]*inv_den);
    }
}

// Unscaled GDP, latent, router, output and vision projections. One warp
// owns 16 input rows x 8 output channels. Patch projection has K=588.
template<typename Out, int Act>
__device__ void dense_impl(const bf *x,const bf *w,Out *out,Linear p){
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4;
    unsigned m=blockIdx.y*16, n=IDX/32*8;
    if(n>=p.n)return;
    float c0=0,c1=0,c2=0,c3=0;
    for(unsigned t=0;t<p.k;t+=16){
        unsigned i=t+2*j;
        unsigned a0=0,a1=0,a2=0,a3=0,w0=0,w1=0;
        if(i<p.k){
            if(m+group<p.mode)a0=*(const unsigned*)(x+(m+group)*p.k+i);
            if(m+group+8<p.mode)a1=*(const unsigned*)(x+(m+group+8)*p.k+i);
            if(n+group<p.n)w0=*(const unsigned*)(w+(n+group)*p.k+i);
        }
        if(i+8<p.k){
            if(m+group<p.mode)a2=*(const unsigned*)(x+(m+group)*p.k+i+8);
            if(m+group+8<p.mode)a3=*(const unsigned*)(x+(m+group+8)*p.k+i+8);
            if(n+group<p.n)w1=*(const unsigned*)(w+(n+group)*p.k+i+8);
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
                     :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(w0),"r"(w1));
    }
    unsigned col=n+2*j;
    if(col<p.n){
        if(m+group<p.mode){
            unsigned r=(m+group)*p.n+col;
            store_proj<Out, Act>(out,r,c0);
            if(col+1<p.n)store_proj<Out, Act>(out,r+1,c1);
        }
        if(m+group+8<p.mode){
            unsigned r=(m+group+8)*p.n+col;
            store_proj<Out, Act>(out,r,c2);
            if(col+1<p.n)store_proj<Out, Act>(out,r+1,c3);
        }
    }
}
KERNEL void dense(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_impl<float,0>(x,w,out,p); }
KERNEL void dense_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_impl<bf,0>(x,w,out,p); }
KERNEL void dense_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_impl<bf,1>(x,w,out,p); }

// 4-M-tile (64-row) register-reusing BF16 dense projection for prefill (rows > 16):
// loads each BF16 weight tile once per K-step and reuses it across 4 stacked 16x8 tiles.
template<typename Out, int Act>
__device__ void dense_m64_impl(const bf *x,const bf *w,Out *out,Linear p){
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4;
    unsigned m=blockIdx.y*64, n=IDX/32*8;
    if(n>=p.n)return;
    float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
    for(unsigned t=0;t<p.k;t+=16){
        unsigned i=t+2*j;
        unsigned w0=0, w1=0;
        if(i<p.k && n+group<p.n)w0=*(const unsigned*)(w+(n+group)*p.k+i);
        if(i+8<p.k && n+group<p.n)w1=*(const unsigned*)(w+(n+group)*p.k+i+8);
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            unsigned mb=m+tm*16;
            unsigned a0=0, a1=0, a2=0, a3=0;
            if(i<p.k){
                if(mb+group<p.mode)a0=*(const unsigned*)(x+(mb+group)*p.k+i);
                if(mb+group+8<p.mode)a1=*(const unsigned*)(x+(mb+group+8)*p.k+i);
            }
            if(i+8<p.k){
                if(mb+group<p.mode)a2=*(const unsigned*)(x+(mb+group)*p.k+i+8);
                if(mb+group+8<p.mode)a3=*(const unsigned*)(x+(mb+group+8)*p.k+i+8);
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                         :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(w0),"r"(w1));
        }
    }
    unsigned col=n+2*j;
    if(col<p.n){
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            unsigned mb=m+tm*16;
            if(mb+group<p.mode){
                unsigned r=(mb+group)*p.n+col;
                store_proj<Out, Act>(out,r,c0[tm]);
                if(col+1<p.n)store_proj<Out, Act>(out,r+1,c1[tm]);
            }
            if(mb+group+8<p.mode){
                unsigned r=(mb+group+8)*p.n+col;
                store_proj<Out, Act>(out,r,c2[tm]);
                if(col+1<p.n)store_proj<Out, Act>(out,r+1,c3[tm]);
            }
        }
    }
}
KERNEL void dense_m64(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_m64_impl<float,0>(x,w,out,p); }
KERNEL void dense_m64_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_m64_impl<bf,0>(x,w,out,p); }
KERNEL void dense_m64_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_m64_impl<bf,1>(x,w,out,p); }

// Shared-memory coalesced uint4 BF16 MMA projection for medium batches & multi-resident
// grouped decode (5 <= rows <= 127, k % 64 == 0):
// K_STEP = 64 BF16 (128 B = 8 uint4 per row -> 8 contiguous threads/row full cache line).
// Stride 72 BF16 = 144 B (16B aligned for uint4 writes, 36 u32 bank-conflict-free).
// M_TILES = 1 (16x64, 11.25 KiB SMEM) for rows 5..16; M_TILES = 4 (64x64, 18.0 KiB SMEM) for rows 17..127.
// 0-ULP bit-exact vs dense / dense_m64 (identical m16n8k16 PTX & K order).
template<typename Out, int Act, int M_TILES>
__device__ void dense_smem_impl(const bf *x,const bf *w,Out *out,Linear p){
    constexpr unsigned M_BLK = M_TILES * 16u;
    __shared__ bf sa[M_BLK][72];
    __shared__ bf sb[64][72];
    unsigned tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    unsigned group=lane>>2, j=lane&3u;
    unsigned m_block=blockIdx.y*M_BLK, n_block=blockIdx.x*64u;
    float c0[M_TILES], c1[M_TILES], c2[M_TILES], c3[M_TILES];
    #pragma unroll
    for(unsigned tm=0;tm<M_TILES;tm++){ c0[tm]=0; c1[tm]=0; c2[tm]=0; c3[tm]=0; }
    for(unsigned t=0;t<p.k;t+=64u){
        #pragma unroll
        for(unsigned step=0;step<2;step++){
            unsigned idx=tid+step*256u;
            unsigned r=idx>>3, c=(idx&7u)<<3;
            unsigned gn=n_block+r;
            uint4 bv={0,0,0,0};
            if(gn<p.n) bv=*(const uint4*)(w+gn*p.k+t+c);
            *(uint4*)(&sb[r][c])=bv;
        }
        if constexpr (M_TILES == 1) {
            if(tid<128u){
                unsigned r=tid>>3, c=(tid&7u)<<3;
                unsigned gr=m_block+r;
                uint4 av={0,0,0,0};
                if(gr<p.mode) av=*(const uint4*)(x+gr*p.k+t+c);
                *(uint4*)(&sa[r][c])=av;
            }
        } else {
            #pragma unroll
            for(unsigned step=0;step<2;step++){
                unsigned idx=tid+step*256u;
                unsigned r=idx>>3, c=(idx&7u)<<3;
                unsigned gr=m_block+r;
                uint4 av={0,0,0,0};
                if(gr<p.mode) av=*(const uint4*)(x+gr*p.k+t+c);
                *(uint4*)(&sa[r][c])=av;
            }
        }
        __syncthreads();
        unsigned nr=wid*8u+group;
        #pragma unroll
        for(unsigned ks=0;ks<4;ks++){
            unsigned ko0=ks*16u+2u*j, ko1=ko0+8u;
            unsigned b0=*(const unsigned*)(&sb[nr][ko0]);
            unsigned b1=*(const unsigned*)(&sb[nr][ko1]);
            #pragma unroll
            for(unsigned tm=0;tm<M_TILES;tm++){
                unsigned mr0=tm*16u+group;
                unsigned mr1=mr0+8u;
                unsigned a0=*(const unsigned*)(&sa[mr0][ko0]);
                unsigned a1=*(const unsigned*)(&sa[mr1][ko0]);
                unsigned a2=*(const unsigned*)(&sa[mr0][ko1]);
                unsigned a3=*(const unsigned*)(&sa[mr1][ko1]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            }
        }
        __syncthreads();
    }
    unsigned col=n_block+wid*8u+2u*j;
    if(col<p.n){
        #pragma unroll
        for(unsigned tm=0;tm<M_TILES;tm++){
            unsigned mb=m_block+tm*16u;
            if(mb+group<p.mode){
                unsigned r=(mb+group)*p.n+col;
                store_proj<Out, Act>(out,r,c0[tm]);
                if(col+1u<p.n)store_proj<Out, Act>(out,r+1u,c1[tm]);
            }
            if(mb+group+8u<p.mode){
                unsigned r=(mb+group+8u)*p.n+col;
                store_proj<Out, Act>(out,r,c2[tm]);
                if(col+1u<p.n)store_proj<Out, Act>(out,r+1u,c3[tm]);
            }
        }
    }
}
KERNEL void dense_m16n64(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_smem_impl<float,0,1>(x,w,out,p); }
KERNEL void dense_m16n64_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_smem_impl<bf,0,1>(x,w,out,p); }
KERNEL void dense_m16n64_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_smem_impl<bf,1,1>(x,w,out,p); }
KERNEL void dense_m64n64(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_smem_impl<float,0,4>(x,w,out,p); }
KERNEL void dense_m64n64_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_smem_impl<bf,0,4>(x,w,out,p); }
KERNEL void dense_m64n64_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_smem_impl<bf,1,4>(x,w,out,p); }

// Shared-memory A+B tiled 128x128x32 BF16 dense projection (k % 32 == 0):
// 8 warps (2 M-warps x 4 N-warps), each warp computes 4x4 m16n8k16 tiles (64x32).
// Cooperative uint4 loads into conflict-free [128][40] SMEM (20.5 KiB total).
template<typename Out, int Act>
__device__ void dense_m128n128_impl(const bf *x,const bf *w,Out *out,Linear p){
    __shared__ bf sa[128][40];
    __shared__ bf sb[128][40];
    unsigned tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    unsigned wm=wid>>2, wn=wid&3u;
    unsigned group=lane>>2, j=lane&3u;
    unsigned m_block=blockIdx.y*128u, n_block=blockIdx.x*128u;
    float c0[4][4]={}, c1[4][4]={}, c2[4][4]={}, c3[4][4]={};
    for(unsigned t=0;t<p.k;t+=32u){
        #pragma unroll
        for(unsigned step=0;step<2;step++){
            unsigned idx=tid+step*256u;
            unsigned r=idx>>2, c=(idx&3u)<<3;
            unsigned gr=m_block+r, gn=n_block+r;
            uint4 av={0,0,0,0}, bv={0,0,0,0};
            if(gr<p.mode) av=*(const uint4*)(x+gr*p.k+t+c);
            if(gn<p.n)    bv=*(const uint4*)(w+gn*p.k+t+c);
            *(uint4*)(&sa[r][c])=av;
            *(uint4*)(&sb[r][c])=bv;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned ks=0;ks<2;ks++){
            unsigned ko0=ks*16u+2u*j, ko1=ko0+8u;
            unsigned b0[4], b1[4];
            #pragma unroll
            for(unsigned tn=0;tn<4;tn++){
                unsigned nr=wn*32u+tn*8u+group;
                b0[tn]=*(const unsigned*)(&sb[nr][ko0]);
                b1[tn]=*(const unsigned*)(&sb[nr][ko1]);
            }
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                unsigned mr0=wm*64u+tm*16u+group;
                unsigned mr1=mr0+8u;
                unsigned a0=*(const unsigned*)(&sa[mr0][ko0]);
                unsigned a1=*(const unsigned*)(&sa[mr1][ko0]);
                unsigned a2=*(const unsigned*)(&sa[mr0][ko1]);
                unsigned a3=*(const unsigned*)(&sa[mr1][ko1]);
                #pragma unroll
                for(unsigned tn=0;tn<4;tn++){
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 :"+f"(c0[tm][tn]),"+f"(c1[tm][tn]),"+f"(c2[tm][tn]),"+f"(c3[tm][tn])
                                 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0[tn]),"r"(b1[tn]));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(unsigned tn=0;tn<4;tn++){
        unsigned col=n_block+wn*32u+tn*8u+2u*j;
        if(col<p.n){
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                unsigned mb=m_block+wm*64u+tm*16u;
                if(mb+group<p.mode){
                    unsigned r=(mb+group)*p.n+col;
                    store_proj<Out, Act>(out,r,c0[tm][tn]);
                    if(col+1u<p.n)store_proj<Out, Act>(out,r+1u,c1[tm][tn]);
                }
                if(mb+group+8u<p.mode){
                    unsigned r=(mb+group+8u)*p.n+col;
                    store_proj<Out, Act>(out,r,c2[tm][tn]);
                    if(col+1u<p.n)store_proj<Out, Act>(out,r+1u,c3[tm][tn]);
                }
            }
        }
    }
}
KERNEL void dense_m128n128(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_m128n128_impl<float,0>(x,w,out,p); }
KERNEL void dense_m128n128_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_m128n128_impl<bf,0>(x,w,out,p); }
KERNEL void dense_m128n128_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_m128n128_impl<bf,1>(x,w,out,p); }

__device__ float bf2_dot(unsigned w_pair,unsigned x_pair){
    return f((bf)(w_pair&0xffffu))*f((bf)(x_pair&0xffffu))
         + f((bf)(w_pair>>16))*f((bf)(x_pair>>16));
}

// Coalesced 128-bit K-vectorized BF16 projection for small batches (1 <= rows <= 4,
// k % 256 == 0): 1 warp per output column reads 512 contiguous bytes of weights per
// step via uint4 and reuses them across all rows <= 4.
template<typename Out, int Act>
__device__ void dense_small_impl(const bf *x,const bf *w,Out *out,Linear p){
    unsigned w_id=threadIdx.x/32, lane=threadIdx.x%32;
    unsigned col=blockIdx.x*8+w_id;
    if(col>=p.n)return;
    float acc0=0, acc1=0, acc2=0, acc3=0;
    const uint4 *w_row=(const uint4*)(w+col*p.k);
    const uint4 *x0=(const uint4*)x;
    const uint4 *x1=(const uint4*)(x+p.k);
    const uint4 *x2=(const uint4*)(x+2*p.k);
    const uint4 *x3=(const uint4*)(x+3*p.k);
    unsigned steps=p.k/8;
    for(unsigned i=lane;i<steps;i+=32){
        uint4 wv=w_row[i];
        {
            uint4 xv=x0[i];
            acc0+=bf2_dot(wv.x,xv.x)+bf2_dot(wv.y,xv.y)+bf2_dot(wv.z,xv.z)+bf2_dot(wv.w,xv.w);
        }
        if(p.mode>1){
            uint4 xv=x1[i];
            acc1+=bf2_dot(wv.x,xv.x)+bf2_dot(wv.y,xv.y)+bf2_dot(wv.z,xv.z)+bf2_dot(wv.w,xv.w);
        }
        if(p.mode>2){
            uint4 xv=x2[i];
            acc2+=bf2_dot(wv.x,xv.x)+bf2_dot(wv.y,xv.y)+bf2_dot(wv.z,xv.z)+bf2_dot(wv.w,xv.w);
        }
        if(p.mode>3){
            uint4 xv=x3[i];
            acc3+=bf2_dot(wv.x,xv.x)+bf2_dot(wv.y,xv.y)+bf2_dot(wv.z,xv.z)+bf2_dot(wv.w,xv.w);
        }
    }
    acc0=warp_sum(acc0);
    if(lane==0)store_proj<Out, Act>(out,col,acc0);
    if(p.mode>1){acc1=warp_sum(acc1); if(lane==0)store_proj<Out, Act>(out,p.n+col,acc1);}
    if(p.mode>2){acc2=warp_sum(acc2); if(lane==0)store_proj<Out, Act>(out,2*p.n+col,acc2);}
    if(p.mode>3){acc3=warp_sum(acc3); if(lane==0)store_proj<Out, Act>(out,3*p.n+col,acc3);}
}
KERNEL void dense_small(const bf *x,const bf *w,float *out,INFO(Linear)){ dense_small_impl<float,0>(x,w,out,p); }
KERNEL void dense_small_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_small_impl<bf,0>(x,w,out,p); }
KERNEL void dense_small_act_bf(const bf *x,const bf *w,bf *out,INFO(Linear)){ dense_small_impl<bf,1>(x,w,out,p); }

KERNEL void concat_rows(const bf *e,const bf *h,bf *out){
    unsigned i=blockIdx.y*3072+IDX, dst=blockIdx.y*6144+IDX;
    out[dst]=e[i]; out[3072+dst]=h[i];
}
// Build [draft_rows, 6144] pairs of (norm_e, norm_h) for batched MTP cache fill.
// p.n = has_prev (0 or 1); blockIdx.y = r in [0..draft_rows).
KERNEL void concat_draft_pairs(const bf *ne,const bf *nlast,const bf *nh,bf *out,INFO(One)){
    unsigned r=blockIdx.y, i=IDX;
    unsigned e_row=p.n?r:(r+1);
    const bf *h_ptr=(p.n && r==0)?nlast:(nh+(p.n?(r-1):r)*3072);
    out[r*6144+i]=ne[e_row*3072+i];
    out[r*6144+3072+i]=h_ptr[i];
}
KERNEL void patch_norm(const bf *x,const bf *w,bf *out){
    unsigned i=threadIdx.x,base=blockIdx.x*2048;
    float ss=0;
    for(int j=i;j<2048;j+=32){float v=f(x[base+j]);ss+=v*v;}
    float inv=rsqrtf(warp_sum(ss)/2048.f+1e-5f);
    for(int j=i;j<2048;j+=32)out[base+j]=b(f(x[base+j])*inv*f(w[j]));
}
KERNEL void rotate2d(bf *x,INFO(One)){
    unsigned i=IDX%64,pos=IDX/1024;
    float a=(i<32?pos/p.n:pos%p.n)*powf(10000.f,-float(2*(i%32)+i/32)/64.f);
    float c=cosf(a),s=sinf(a),u=f(x[2*IDX]),v=f(x[2*IDX+1]);
    x[2*IDX]=b(c*u-s*v);x[2*IDX+1]=b(c*v+s*u);
}
// Tiled m16n8k16 BF16 FlashAttention-2 over all p.n image patches (head_dim=128, 16 heads).
// Grid: (ceil(n / 64), 16, 1), Block: 128 threads (4 warps x 16 query patches).
// Shared memory: 16x136 BF16 for K + 16x136 BF16 for V (~8.7 KiB, 16B-aligned, conflict-free).
KERNEL void vision_attn(const bf *q,const bf *k,const bf *v,bf *out,INFO(One)){
    if(p.n==0)return;
    __shared__ bf sk[16][136];
    __shared__ bf sv[16][136];
    unsigned w_id=threadIdx.x/32, lane=threadIdx.x%32, group=lane/4, j=lane%4;
    unsigned head=blockIdx.y;
    unsigned q_base=blockIdx.x*64+w_id*16;
    unsigned q0=q_base+group, q1=q0+8;
    const bf *q_head=q+head*128;
    const bf *k_head=k+head*128;
    const bf *v_head=v+head*128;
    unsigned qa[8][4];
    #pragma unroll
    for(unsigned ks=0;ks<8;ks++){
        unsigned col0=ks*16+2*j, col1=col0+8;
        qa[ks][0]=(q0<p.n)?*(const unsigned*)(q_head+q0*2048+col0):0u;
        qa[ks][1]=(q1<p.n)?*(const unsigned*)(q_head+q1*2048+col0):0u;
        qa[ks][2]=(q0<p.n)?*(const unsigned*)(q_head+q0*2048+col1):0u;
        qa[ks][3]=(q1<p.n)?*(const unsigned*)(q_head+q1*2048+col1):0u;
    }
    float o[16][4];
    #pragma unroll
    for(unsigned nt=0;nt<16;nt++){o[nt][0]=0.f;o[nt][1]=0.f;o[nt][2]=0.f;o[nt][3]=0.f;}
    float mx0=-1.f/0.f, mx1=-1.f/0.f, den0=0.f, den1=0.f;
    const float inv_sqrt_d=0.08838834764831845f;
    const float neg_inf=-1.f/0.f;
    for(unsigned kv=0;kv<p.n;kv+=16){
        #pragma unroll
        for(unsigned step=0;step<2;step++){
            unsigned idx=threadIdx.x+step*128;
            unsigned r=idx/16, c=(idx%16)*8;
            unsigned row=kv+r;
            uint4 kv4={0,0,0,0}, vv4={0,0,0,0};
            if(row<p.n){
                kv4=*(const uint4*)(k_head+row*2048+c);
                vv4=*(const uint4*)(v_head+row*2048+c);
            }
            *(uint4*)(&sk[r][c])=kv4;
            *(uint4*)(&sv[r][c])=vv4;
        }
        __syncthreads();
        float s0=0.f,s1=0.f,s2=0.f,s3=0.f,s4=0.f,s5=0.f,s6=0.f,s7=0.f;
        #pragma unroll
        for(unsigned ks=0;ks<8;ks++){
            unsigned col0=ks*16+2*j, col1=col0+8;
            unsigned kb0=*(const unsigned*)(&sk[group][col0]);
            unsigned kb1=*(const unsigned*)(&sk[group][col1]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         :"+f"(s0),"+f"(s1),"+f"(s2),"+f"(s3)
                         :"r"(qa[ks][0]),"r"(qa[ks][1]),"r"(qa[ks][2]),"r"(qa[ks][3]),"r"(kb0),"r"(kb1));
            unsigned kb2=*(const unsigned*)(&sk[group+8][col0]);
            unsigned kb3=*(const unsigned*)(&sk[group+8][col1]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         :"+f"(s4),"+f"(s5),"+f"(s6),"+f"(s7)
                         :"r"(qa[ks][0]),"r"(qa[ks][1]),"r"(qa[ks][2]),"r"(qa[ks][3]),"r"(kb2),"r"(kb3));
        }
        unsigned cl0=kv+2*j, cl1=cl0+1, cr0=kv+8+2*j, cr1=cr0+1;
        s0=(cl0<p.n)?s0*inv_sqrt_d:neg_inf;
        s1=(cl1<p.n)?s1*inv_sqrt_d:neg_inf;
        s2=(cl0<p.n)?s2*inv_sqrt_d:neg_inf;
        s3=(cl1<p.n)?s3*inv_sqrt_d:neg_inf;
        s4=(cr0<p.n)?s4*inv_sqrt_d:neg_inf;
        s5=(cr1<p.n)?s5*inv_sqrt_d:neg_inf;
        s6=(cr0<p.n)?s6*inv_sqrt_d:neg_inf;
        s7=(cr1<p.n)?s7*inv_sqrt_d:neg_inf;
        float rm0=fmaxf(fmaxf(s0,s1),fmaxf(s4,s5));
        rm0=fmaxf(rm0,__shfl_xor_sync(0xffffffff,rm0,1));
        rm0=fmaxf(rm0,__shfl_xor_sync(0xffffffff,rm0,2));
        float rm1=fmaxf(fmaxf(s2,s3),fmaxf(s6,s7));
        rm1=fmaxf(rm1,__shfl_xor_sync(0xffffffff,rm1,1));
        rm1=fmaxf(rm1,__shfl_xor_sync(0xffffffff,rm1,2));
        float nm0=fmaxf(mx0,rm0), nm1=fmaxf(mx1,rm1);
        float a0=(kv==0)?0.f:expf(mx0-nm0);
        float a1=(kv==0)?0.f:expf(mx1-nm1);
        mx0=nm0; mx1=nm1;
        den0*=a0; den1*=a1;
        #pragma unroll
        for(unsigned nt=0;nt<16;nt++){
            o[nt][0]*=a0; o[nt][1]*=a0;
            o[nt][2]*=a1; o[nt][3]*=a1;
        }
        float p0=expf(s0-nm0), p1=expf(s1-nm0), p4=expf(s4-nm0), p5=expf(s5-nm0);
        float p2=expf(s2-nm1), p3=expf(s3-nm1), p6=expf(s6-nm1), p7=expf(s7-nm1);
        float rs0=(p0+p1)+(p4+p5);
        rs0+=__shfl_xor_sync(0xffffffff,rs0,1);
        rs0+=__shfl_xor_sync(0xffffffff,rs0,2);
        den0+=rs0;
        float rs1=(p2+p3)+(p6+p7);
        rs1+=__shfl_xor_sync(0xffffffff,rs1,1);
        rs1+=__shfl_xor_sync(0xffffffff,rs1,2);
        den1+=rs1;
        unsigned pa0=unsigned(b(p0))|(unsigned(b(p1))<<16);
        unsigned pa1=unsigned(b(p2))|(unsigned(b(p3))<<16);
        unsigned pa2=unsigned(b(p4))|(unsigned(b(p5))<<16);
        unsigned pa3=unsigned(b(p6))|(unsigned(b(p7))<<16);
        #pragma unroll
        for(unsigned nt=0;nt<16;nt++){
            unsigned vc=nt*8+group;
            unsigned vb0=unsigned(sv[2*j][vc])|(unsigned(sv[2*j+1][vc])<<16);
            unsigned vb1=unsigned(sv[8+2*j][vc])|(unsigned(sv[8+2*j+1][vc])<<16);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         :"+f"(o[nt][0]),"+f"(o[nt][1]),"+f"(o[nt][2]),"+f"(o[nt][3])
                         :"r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
        }
        __syncthreads();
    }
    bf *out_head=out+head*128;
    float inv_den0=1.f/den0, inv_den1=1.f/den1;
    #pragma unroll
    for(unsigned nt=0;nt<16;nt++){
        unsigned col=nt*8+2*j;
        if(q0<p.n){
            unsigned packed=unsigned(b(o[nt][0]*inv_den0))|(unsigned(b(o[nt][1]*inv_den0))<<16);
            *(unsigned*)(out_head+q0*2048+col)=packed;
        }
        if(q1<p.n){
            unsigned packed=unsigned(b(o[nt][2]*inv_den1))|(unsigned(b(o[nt][3]*inv_den1))<<16);
            *(unsigned*)(out_head+q1*2048+col)=packed;
        }
    }
}
KERNEL void swiglu(bf *gate,const bf *up){
    float z=f(gate[IDX]);gate[IDX]=b(z*sig(z)*f(up[IDX]));
}
KERNEL void merge_patches(const bf *x,bf *out,INFO(One)){
    unsigned group=IDX/8192,j=IDX%4;
    unsigned patch=(group/(p.n/2)*2+j/2)*p.n+group%(p.n/2)*2+j%2;
    out[IDX]=x[patch*2048+IDX%8192/4];
}
KERNEL void gelu(bf *x){
    float z=f(x[IDX]); x[IDX]=b(.5f*z*(1.f+tanhf(.7978845608f*(z+.044715f*z*z*z))));
}

// Per-session residual steering over x[row_start .. row_start + row_count, 9216].
// Touches strictly the addressed session's row slice; sibling sessions stay bit-identical.
KERNEL void add_steer_wide(bf *x,const float *delta,INFO(Triple)){
    unsigned idx=IDX;
    unsigned total=p.b*9216u;
    if(idx>=total)return;
    unsigned r=p.a+idx/9216u;
    unsigned c=idx%9216u;
    float alpha=__uint_as_float(p.c);
    x[r*9216u+c]=b(f(x[r*9216u+c])+alpha*delta[c]);
}
KERNEL void add_steer_gated_wide(bf *x,const float *delta,const float *gate_w,INFO(Quad)){
    unsigned r_local=blockIdx.x;
    if(r_local>=p.b)return;
    unsigned r=p.a+r_local;
    unsigned tid=threadIdx.x;
    bf *row=x+r*9216u;
    float sum=0.f;
    for(unsigned c=tid;c<9216u;c+=256u){
        sum+=f(row[c])*gate_w[c];
    }
    sum=warp_sum(sum);
    __shared__ float wsums[8];
    if((tid&31u)==0u)wsums[tid>>5]=sum;
    __syncthreads();
    __shared__ float scale_out;
    if(tid<8u){
        float v=wsums[tid];
        for(int s=4;s;s/=2)v+=__shfl_xor_sync(0xff,v,s);
        if(tid==0u){
            float alpha=__uint_as_float(p.c);
            float bias=__uint_as_float(p.d);
            scale_out=alpha*sig(v+bias);
        }
    }
    __syncthreads();
    float g=scale_out;
    for(unsigned c=tid;c<9216u;c+=256u){
        row[c]=b(f(row[c])+g*delta[c]);
    }
}
