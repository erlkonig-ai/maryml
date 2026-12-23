// Single-token decode and batched prefill on GB10. All model arithmetic and
// persistent sequence state stay on device. Scalars follow RawArgs in order.
typedef unsigned char byte;
typedef unsigned short bf;
struct One { unsigned n; };
struct Pair { unsigned n, m; };
struct Triple { unsigned a, b, c; };
struct Quad { unsigned a, b, c, d; };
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

// Batched MXFP8 x MXFP8 projection: x is [rows, k], w is [n, k], y is [rows, n].
// One warp computes a 16x8 output tile via m16n8k32 e4m3 x e4m3.
// For scale_vec::1X (bidA=0, tidA=0), lane l supplies row (l/4)+(l&1)*8 in byte 0.
KERNEL void linear_mxfp8(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                         float *y,INFO(Linear)){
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
        if(m+group<p.mode){unsigned o=(m+group)*p.n+c; y[o]=c0; if(c+1<p.n)y[o+1]=c1;}
        if(m+group+8<p.mode){unsigned o=(m+group+8)*p.n+c; y[o]=c2; if(c+1<p.n)y[o+1]=c3;}
    }
}

// 4-M-tile (64-row) register-reusing MXFP8 x MXFP8 projection for prefill (rows > 16):
// loads each weight tile once per K-step and reuses it across 4 stacked 16x8 MMA tiles,
// cutting weight DRAM traffic 4x on PREFILL_BATCH = 128.
KERNEL void linear_mxfp8_m64(const unsigned *x,const byte *xs,const unsigned *w,const byte *ws,
                             float *y,INFO(Linear)){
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
            if(mb+group<p.mode){unsigned o=(mb+group)*p.n+c; y[o]=c0[tm]; if(c+1<p.n)y[o+1]=c1[tm];}
            if(mb+group+8<p.mode){unsigned o=(mb+group+8)*p.n+c; y[o]=c2[tm]; if(c+1<p.n)y[o+1]=c3[tm];}
        }
    }
}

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
            if(c)offsets[514+active++]=e;
        }
        offsets[512]=acc;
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

// Grouped batched MXFP8 x MXFP4 MoE projection across all 512 experts.
// Steps up to 4 stacked 16-row MMA tiles (64 tokens) per weight load so hot
// experts and large PREFILL_BATCH chunks read each expert matrix once.
// mode=1 (w1): gathers x[tok] -> writes expert-sorted y[pos].
// mode=2 (w2): reads expert-sorted x[pos] -> scatters y[tok*10+slot].
KERNEL void linear_moe_grouped(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                               const unsigned *offsets,const unsigned *pairs,
                               float *y,INFO(Linear)){
    if(blockIdx.y>=offsets[513])return;
    unsigned e=offsets[514+blockIdx.y];
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4, col=IDX/32*8;
    if(col>=p.n)return;
    unsigned w_row=e*p.n+min(col+group,p.n-1);
    for(unsigned base=start;base<end;base+=64){
        unsigned rem=min(64u,end-base);
        unsigned tiles=(rem+15u)>>4;
        unsigned r0[4], r1[4], sa_row[4];
        float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            if(tm<tiles){
                unsigned tb=base+tm*16;
                unsigned cnt=min(16u,end-tb);
                unsigned p0=tb+min(group,cnt-1);
                unsigned p1=tb+min(group+8,cnt-1);
                unsigned ps=tb+min(group+(lane&1)*8,cnt-1);
                r0[tm]=p.mode==1?(pairs[p0]>>4):p0;
                r1[tm]=p.mode==1?(pairs[p1]>>4):p1;
                sa_row[tm]=p.mode==1?(pairs[ps]>>4):ps;
            }
        }
        for(unsigned t=0;t<p.k;t+=32){
            unsigned r=(w_row*p.k+t)/4+j;
            unsigned b0=expand4(w[r]), b1=expand4(w[r+4]);
            unsigned sb=ws[(w_row*p.k+t)/32];
            bf z=0;
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned l0=(r0[tm]*p.k+t)/4+j, l1=(r1[tm]*p.k+t)/4+j;
                    unsigned a0=x[l0], a1=x[l1], a2=x[l0+4], a3=x[l1+4];
                    unsigned sa=xs[(sa_row[tm]*p.k+t)/32];
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                        :"+f"(c0[tm]),"+f"(c1[tm]),"+f"(c2[tm]),"+f"(c3[tm])
                        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
                }
            }
        }
        unsigned c=col+2*j;
        if(c<p.n){
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                if(tm<tiles){
                    unsigned tb=base+tm*16;
                    unsigned cnt=min(16u,end-tb);
                    if(group<cnt){
                        unsigned dst=p.mode==1?(tb+group):((pairs[tb+group]>>4)*10+(pairs[tb+group]&15));
                        y[dst*p.n+c]=c0[tm]; if(c+1<p.n)y[dst*p.n+c+1]=c1[tm];
                    }
                    if(group+8<cnt){
                        unsigned dst=p.mode==1?(tb+group+8):((pairs[tb+group+8]>>4)*10+(pairs[tb+group+8]&15));
                        y[dst*p.n+c]=c2[tm]; if(c+1<p.n)y[dst*p.n+c+1]=c3[tm];
                    }
                }
            }
        }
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
KERNEL void image_rows(const bf *rows,bf *x,bf *emb,INFO(One)){
    unsigned r=blockIdx.y, i=IDX, col=i%3072;
    bf v=rows[(p.n+r)*3072+col];
    x[r*9216+i]=v;
    if(i<3072)emb[r*3072+i]=v;
}
KERNEL void read_wide(const bf *x,const bf *r,bf *out){
    unsigned row=blockIdx.y, i=IDX;
    float v=0;
    for(int j=0;j<3;j++)v+=f(x[row*9216+j*3072+i])*sig(f(r[j]));
    out[row*3072+i]=b(v);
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

// NoPE sparse MQA. Cache one 256-wide key/value pair and one index key
// per position. Five independent E4M3 groups, each with a power-of-two scale.
struct Group {byte code[128];float s;};
// Both caches start each row with the FP8 index key. MTP keeps BF16 K/V.
__device__ Group *row(byte *base,unsigned i,unsigned draft){
    return (Group*)(base+i*(draft?1156:660));
}
__device__ float cached(Group *r,unsigned j,unsigned draft){
    if(draft)return f(((bf*)(r+1))[j]);
    Group *g=r+1+j/128;return unpack(g->code[j%128])*g->s;
}
KERNEL void cache_row(const bf *k,const bf *v,const bf *idx,byte *cache,INFO(Pair)){
    unsigned g=blockIdx.x, r_off=blockIdx.y, i=threadIdx.x;
    const bf *x=g==4?(idx+r_off*128):((g<2?k:v)+r_off*256+128*(g%2));
    Group *r=row(cache,p.n+r_off,p.m);
    if(p.m && g<4){for(int j=i;j<128;j+=32)((bf*)(r+1))[g*128+j]=x[j];return;}
    Group *dst=r+(g+1)%5;
    float a=g==4?1e-10f:0;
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
// Tensor-core batched indexer scoring: hoists up to 16 queries (4 warps x 4 queries x 4 heads
// = 64 M-rows) into registers once per block and scores up to 64 keys (8 x 8-key cache tiles)
// via FP8 m16n8k32 MMA + 2-shuffle 4-head reduce.
// Quad: a = start_pos + off, b = stride, c = (s << 1) | draft, d = off.
KERNEL void index_scores_tc(const unsigned *q_code,const float *qw,byte *cache,float *scores,INFO(Quad)){
    unsigned block_base=blockIdx.x*64;
    unsigned s=p.c>>1, draft=p.c&1u;
    unsigned tid=threadIdx.x, w=tid/32, lane=tid%32;
    unsigned group=lane/4, j=lane%4;
    __shared__ unsigned sk_code[8][32];
    __shared__ float sk_s[8];
    unsigned m0=min(w*16+group,s*4-1);
    unsigned m1=min(w*16+group+8,s*4-1);
    unsigned rh0=p.d*4+m0, rh1=p.d*4+m1;
    unsigned a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for(unsigned tw=0;tw<4;tw++){
        unsigned base=tw*8+j;
        a0[tw]=q_code[rh0*32+base];
        a1[tw]=q_code[rh1*32+base];
        a2[tw]=q_code[rh0*32+base+4];
        a3[tw]=q_code[rh1*32+base+4];
    }
    float w0=qw[rh0], w1=qw[rh1];
    unsigned sa=127u, sb=127u;
    bf z=0;
    for(unsigned step=0;step<8;step++){
        unsigned pos_base=block_base+step*8;
        if(pos_base>=p.b)break;
        for(unsigned idx=tid;idx<256;idx+=blockDim.x){
            unsigned k=idx/32, word=idx%32;
            unsigned pos=min(pos_base+k,p.b-1);
            Group *gr=row(cache,pos,draft);
            sk_code[k][word]=((const unsigned*)gr->code)[word];
            if(word==0)sk_s[k]=gr->s;
        }
        __syncthreads();
        float c0=0,c1=0,c2=0,c3=0;
        #pragma unroll
        for(unsigned tw=0;tw<4;tw++){
            unsigned base=tw*8+j;
            unsigned b0=sk_code[group][base];
            unsigned b1=sk_code[group][base+4];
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
        if((group&3)==0){
            unsigned r_lo=w*4+(group>>2);
            unsigned r_hi=r_lo+2;
            unsigned pos0=pos_base+2*j, pos1=pos0+1;
            float s0=sk_s[2*j], s1=sk_s[2*j+1];
            if(r_lo<s){
                unsigned n_lo=p.a+r_lo+1;
                if(pos0<n_lo)scores[r_lo*p.b+pos0]=c0*s0;
                if(pos1<n_lo)scores[r_lo*p.b+pos1]=c1*s1;
            }
            if(r_hi<s){
                unsigned n_hi=p.a+r_hi+1;
                if(pos0<n_hi)scores[r_hi*p.b+pos0]=c2*s0;
                if(pos1<n_hi)scores[r_hi*p.b+pos1]=c3*s1;
            }
        }
        __syncthreads();
    }
}
// Multi-block (64 blocks/row) 3-pass 11+11+10-bit radix selection + 2-pass parallel collector.
// Bit-for-bit identical output to serial choose, saturating all SMs even at s = 1 and s = 4.
KERNEL void choose_init(unsigned *hist,unsigned *state,INFO(One)){
    unsigned idx=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    if(idx<p.n)hist[r*2048+idx]=0;
    if(idx==0){state[r*4]=0;state[r*4+1]=0;state[r*4+2]=2048;state[r*4+3]=0;}
}
KERNEL void choose_hist(const float *scores,const unsigned *state,unsigned *hist,INFO(Quad)){
    unsigned lane=threadIdx.x, blk=blockIdx.x, r=blockIdx.y;
    unsigned n_r=p.a+r+1;
    if(n_r<=2048)return;
    unsigned stride=p.b, shift=p.c, bins=p.d;
    unsigned prefix=state[r*4], mask=state[r*4+1];
    unsigned chunk=(n_r+63u)/64u;
    unsigned lo=min(blk*chunk,n_r), hi=min(lo+chunk,n_r);
    __shared__ unsigned sh[2048];
    for(unsigned k=lane;k<bins;k+=256)sh[k]=0;
    __syncthreads();
    const float *s=scores+r*stride;
    unsigned bmask=bins-1u;
    for(unsigned base=lo;base<hi;base+=256){
        unsigned j=base+lane;
        unsigned u=(j<hi)?ordered(s[j]):0u;
        bool active=(j<hi)&&((u&mask)==prefix);
        unsigned active_mask=__ballot_sync(0xffffffff,active);
        if(active){
            unsigned bin=(u>>shift)&bmask;
            unsigned eq_mask=__match_any_sync(active_mask,bin);
            unsigned leader=__ffs(eq_mask)-1;
            if((lane&31)==leader)atomicAdd(&sh[bin],__popc(eq_mask));
        }
    }
    __syncthreads();
    unsigned *h=hist+r*2048;
    for(unsigned k=lane;k<bins;k+=256){
        unsigned c=sh[k];
        if(c)atomicAdd(&h[k],c);
    }
}
KERNEL void choose_pick(unsigned *hist,unsigned *state,INFO(Triple)){
    unsigned lane=threadIdx.x, r=blockIdx.y;
    unsigned n_r=p.a+r+1;
    if(n_r<=2048)return;
    unsigned shift=p.b, bins=p.c;
    unsigned *h=hist+r*2048, *st=state+r*4;
    if(lane==0){
        unsigned rem=st[2], gt=0, sel=0;
        for(int b=(int)bins-1;b>=0;b--){
            unsigned c=h[b];
            if(gt+c>=rem){sel=(unsigned)b;break;}
            gt+=c;
        }
        st[0]|=(sel<<shift);
        st[1]|=((bins-1u)<<shift);
        st[2]=rem-gt;
    }
    __syncthreads();
    for(unsigned k=lane;k<bins;k+=256)h[k]=0;
}
KERNEL void choose_count(const float *scores,const unsigned *state,unsigned *blk_cnt,INFO(Pair)){
    unsigned lane=threadIdx.x, blk=blockIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1;
    if(n_r<=2048)return;
    unsigned key=state[r*4];
    unsigned chunk=(n_r+63u)/64u;
    unsigned lo=min(blk*chunk,n_r), hi=min(lo+chunk,n_r);
    const float *s=scores+r*p.m;
    unsigned gt=0, eq=0;
    for(unsigned j=lo+lane;j<hi;j+=256){
        unsigned u=ordered(s[j]);
        gt+=(u>key);
        eq+=(u==key);
    }
    __shared__ unsigned sg[256], se[256];
    sg[lane]=gt; se[lane]=eq;
    __syncthreads();
    for(unsigned step=128;step;step/=2){
        if(lane<step){sg[lane]+=sg[lane+step];se[lane]+=se[lane+step];}
        __syncthreads();
    }
    if(lane==0){
        blk_cnt[(r*64+blk)*2]=sg[0];
        blk_cnt[(r*64+blk)*2+1]=se[0];
    }
}
KERNEL void choose_write(const float *scores,const unsigned *state,const unsigned *blk_cnt,
                         unsigned *ids,INFO(Pair)){
    unsigned lane=threadIdx.x, blk=blockIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1;
    unsigned *out=ids+r*2048;
    if(n_r<=2048){
        if(blk==0){for(unsigned j=lane;j<n_r;j+=256)out[j]=j;}
        return;
    }
    __shared__ unsigned meta[5];
    if(lane==0){
        unsigned gt_off=0, total_gt=0, eq_off=0, my_gt=0, my_eq=0;
        for(unsigned b=0;b<64;b++){
            unsigned g=blk_cnt[(r*64+b)*2], e=blk_cnt[(r*64+b)*2+1];
            if(b<blk){gt_off+=g;eq_off+=e;}
            if(b==blk){my_gt=g;my_eq=e;}
            total_gt+=g;
        }
        meta[0]=gt_off; meta[1]=total_gt; meta[2]=eq_off; meta[3]=my_gt; meta[4]=my_eq;
    }
    __syncthreads();
    unsigned gt_off=meta[0], total_gt=meta[1], eq_off=meta[2], my_gt=meta[3], my_eq=meta[4];
    if(my_gt==0 && (my_eq==0 || total_gt+eq_off>=2048))return;
    unsigned key=state[r*4];
    unsigned chunk=(n_r+63u)/64u;
    unsigned lo=min(blk*chunk,n_r), hi=min(lo+chunk,n_r);
    const float *s=scores+r*p.m;
    __shared__ unsigned ws[8];
    if(my_gt>0){
        unsigned pos=gt_off;
        for(unsigned base=lo;base<hi;base+=256){
            unsigned j=base+lane;
            unsigned flag=(j<hi)&&(ordered(s[j])>key);
            if(__syncthreads_or(flag)){
                unsigned tot=0;
                unsigned rk=block_scan(flag,lane,ws,tot);
                if(flag)out[pos+rk]=j;
                pos+=tot;
            }
        }
    }
    if(my_eq>0 && total_gt+eq_off<2048){
        unsigned pos=total_gt+eq_off;
        for(unsigned base=lo;base<hi && pos<2048;base+=256){
            unsigned j=base+lane;
            unsigned flag=(j<hi)&&(ordered(s[j])==key);
            if(__syncthreads_or(flag)){
                unsigned tot=0;
                unsigned rk=block_scan(flag,lane,ws,tot);
                if(flag && pos+rk<2048)out[pos+rk]=j;
                pos+=tot;
            }
        }
    }
}
// Find the 2048th score by radix selection and compact in parallel across 256 threads.
// Keeps earliest ties in ascending index order. blockIdx.y = query row r.
// p.n = start_pos (n_r = start_pos + r + 1), p.m = score stride per query row.
KERNEL void choose(const float *scores,unsigned *ids,INFO(Pair)){
    unsigned lane=threadIdx.x, r=blockIdx.y;
    unsigned n_r=p.n+r+1;
    const float *s=scores+r*p.m;
    unsigned *out=ids+r*2048;
    if(n_r<=2048){for(unsigned j=lane;j<n_r;j+=256)out[j]=j;return;}
    unsigned key=0,rank=2048;
    __shared__ unsigned counts[256];
    for(unsigned bit=1u<<31;bit;bit>>=1){
        unsigned n=0;
        for(unsigned j=lane;j<n_r;j+=256)n+=ordered(s[j])>=(key|bit);
        counts[lane]=n;__syncthreads();
        for(unsigned step=128;step;step/=2){
            if(lane<step)counts[lane]+=counts[lane+step];
            __syncthreads();
        }
        if(counts[0]>=rank)key|=bit;
        __syncthreads();
    }
    __shared__ unsigned ws[8];
    unsigned out_n=0;
    for(unsigned base=0;base<n_r;base+=256){
        unsigned j=base+lane;
        unsigned flag=(j<n_r)&&(ordered(s[j])>key);
        unsigned tot=0;
        unsigned rk=block_scan(flag,lane,ws,tot);
        if(flag)out[out_n+rk]=j;
        out_n+=tot;
    }
    for(unsigned base=0;base<n_r && out_n<2048;base+=256){
        unsigned j=base+lane;
        unsigned flag=(j<n_r)&&(ordered(s[j])==key);
        unsigned tot=0;
        unsigned rk=block_scan(flag,lane,ws,tot);
        if(flag && out_n+rk<2048)out[out_n+rk]=j;
        out_n+=tot;
    }
}
// Batched sparse MQA attention: blockIdx.x = head [0..16), blockIdx.y = query row r.
// p.a = start_pos + off, p.b = draft, p.c = use_ids, p.d = off.
KERNEL void attend(const bf *q,byte *cache,const unsigned *ids,bf *out,INFO(Quad)){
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
        Group *gr=row(cache,key_id,p.b);
        float dot=0;
        if(p.b){
            const bf *kb=(const bf*)(gr+1);
            for(int t=0;t<4;t++){
                dot+=q0[t]*f(kb[qoff+t])+q1[t]*f(kb[128+qoff+t]);
            }
        }else{
            Group *g0=gr+1, *g1=gr+2;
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
    unsigned vgrp=3+(i>>7), voff=i&127;
    if(p.b){
        for(unsigned j=0;j<n_r;j++){
            unsigned key_id=p.c?id_row[j]:j;
            const bf *vb=(const bf*)(row(cache,key_id,1)+1);
            v+=scores[j]*f(vb[256+i]);
        }
    }else{
        for(unsigned j=0;j<n_r;j++){
            unsigned key_id=p.c?id_row[j]:j;
            Group *vg=row(cache,key_id,0)+vgrp;
            v+=scores[j]*(unpack(vg->code[voff])*vg->s);
        }
    }
    out[((p.d+r)*16+h)*256+i]=b(v*inv_den);
}

// Unscaled GDP, latent, router, output and vision projections. One warp
// owns 16 input rows x 8 output channels. Patch projection has K=588.
KERNEL void dense(const bf *x,const bf *w,float *out,INFO(Linear)){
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
        if(m+group<p.mode){unsigned r=(m+group)*p.n+col;out[r]=c0;if(col+1<p.n)out[r+1]=c1;}
        if(m+group+8<p.mode){unsigned r=(m+group+8)*p.n+col;out[r]=c2;if(col+1<p.n)out[r+1]=c3;}
    }
}

// 4-M-tile (64-row) register-reusing BF16 dense projection for prefill (rows > 16):
// loads each BF16 weight tile once per K-step and reuses it across 4 stacked 16x8 tiles.
KERNEL void dense_m64(const bf *x,const bf *w,float *out,INFO(Linear)){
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
            if(mb+group<p.mode){unsigned r=(mb+group)*p.n+col;out[r]=c0[tm];if(col+1<p.n)out[r+1]=c1[tm];}
            if(mb+group+8<p.mode){unsigned r=(mb+group+8)*p.n+col;out[r]=c2[tm];if(col+1<p.n)out[r+1]=c3[tm];}
        }
    }
}

// Shared-memory B-tiled 256x32 BF16 dense projection for large prefill batches
// (rows >= 128, n >= 256, k % 16 == 0): 8 warps (4 M-warps x 2 N-warps) load
// each 32x16 weight tile once into 1 KiB shared memory and reuse it across 256
// rows (4x less weight DRAM traffic than dense_m64, 2x less activation reads).
KERNEL void dense_m256(const bf *x,const bf *w,float *out,INFO(Linear)){
    __shared__ unsigned sw[32][8];
    unsigned tid=threadIdx.x, wid=tid>>5, lane=tid&31u;
    unsigned wm=wid>>1, wn=wid&1u;
    unsigned group=lane>>2, j=lane&3u;
    unsigned m_base=blockIdx.y*256u+wm*64u;
    unsigned n_block=blockIdx.x*32u;
    unsigned load_col=tid>>3, load_u=tid&7u;
    unsigned g_col=n_block+load_col;
    float c0[4][2]={}, c1[4][2]={}, c2[4][2]={}, c3[4][2]={};
    for(unsigned t=0;t<p.k;t+=16){
        sw[load_col][load_u]=(g_col<p.n)?*(const unsigned*)(w+g_col*p.k+t+2u*load_u):0u;
        __syncthreads();
        unsigned w0[2], w1[2];
        #pragma unroll
        for(unsigned tn=0;tn<2;tn++){
            unsigned nc=wn*16u+tn*8u+group;
            w0[tn]=sw[nc][j];
            w1[tn]=sw[nc][j+4u];
        }
        unsigned i=t+2u*j;
        #pragma unroll
        for(unsigned tm=0;tm<4;tm++){
            unsigned mb=m_base+tm*16u;
            unsigned a0=0, a1=0, a2=0, a3=0;
            if(mb+group<p.mode){
                a0=*(const unsigned*)(x+(mb+group)*p.k+i);
                a2=*(const unsigned*)(x+(mb+group)*p.k+i+8u);
            }
            if(mb+group+8u<p.mode){
                a1=*(const unsigned*)(x+(mb+group+8u)*p.k+i);
                a3=*(const unsigned*)(x+(mb+group+8u)*p.k+i+8u);
            }
            #pragma unroll
            for(unsigned tn=0;tn<2;tn++){
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             :"+f"(c0[tm][tn]),"+f"(c1[tm][tn]),"+f"(c2[tm][tn]),"+f"(c3[tm][tn])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(w0[tn]),"r"(w1[tn]));
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(unsigned tn=0;tn<2;tn++){
        unsigned col=n_block+wn*16u+tn*8u+2u*j;
        if(col<p.n){
            #pragma unroll
            for(unsigned tm=0;tm<4;tm++){
                unsigned mb=m_base+tm*16u;
                if(mb+group<p.mode){
                    unsigned r=(mb+group)*p.n+col;
                    out[r]=c0[tm][tn];
                    if(col+1u<p.n)out[r+1u]=c1[tm][tn];
                }
                if(mb+group+8u<p.mode){
                    unsigned r=(mb+group+8u)*p.n+col;
                    out[r]=c2[tm][tn];
                    if(col+1u<p.n)out[r+1u]=c3[tm][tn];
                }
            }
        }
    }
}

__device__ float bf2_dot(unsigned w_pair,unsigned x_pair){
    return f((bf)(w_pair&0xffffu))*f((bf)(x_pair&0xffffu))
         + f((bf)(w_pair>>16))*f((bf)(x_pair>>16));
}

// Coalesced 128-bit K-vectorized BF16 projection for small batches (1 <= rows <= 4,
// k % 256 == 0): 1 warp per output column reads 512 contiguous bytes of weights per
// step via uint4 and reuses them across all rows <= 4.
KERNEL void dense_small(const bf *x,const bf *w,float *out,INFO(Linear)){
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
    if(lane==0)out[col]=acc0;
    if(p.mode>1){acc1=warp_sum(acc1); if(lane==0)out[p.n+col]=acc1;}
    if(p.mode>2){acc2=warp_sum(acc2); if(lane==0)out[2*p.n+col]=acc2;}
    if(p.mode>3){acc3=warp_sum(acc3); if(lane==0)out[3*p.n+col]=acc3;}
}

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
KERNEL void image_row(const bf *rows,bf *out,INFO(One)){
    out[IDX]=rows[p.n*3072+IDX%3072];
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
// One warp per patch and head, online softmax across the full image.
KERNEL void vision_attn(const bf *q,const bf *k,const bf *v,bf *out,INFO(One)){
    unsigned lane=IDX%32,base=(IDX/32)*128,head=(IDX/32)%16;
    float mx=-1.f/0.f,den=0,y[4]={};
    for(unsigned t=0;t<p.n;t++){
        float dot=0;
        unsigned r=t*2048+head*128;
        for(int j=lane;j<128;j+=32)dot+=f(q[base+j])*f(k[r+j]);
        float score=warp_sum(dot)*rsqrtf(128.f),m=fmaxf(mx,score);
        float a=expf(mx-m),d=expf(score-m);
        for(int j=0;j<4;j++)y[j]=a*y[j]+d*f(v[r+lane+j*32]);
        den=a*den+d;mx=m;
    }
    for(int j=0;j<4;j++)out[base+lane+j*32]=b(y[j]/den);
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
