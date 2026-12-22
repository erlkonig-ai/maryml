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
        if(m+group<p.mode){unsigned o=(m+group)*p.n+c; y[o]=c0; y[o+1]=c1;}
        if(m+group+8<p.mode){unsigned o=(m+group+8)*p.n+c; y[o]=c2; y[o+1]=c3;}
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
        y[e*p.n+col+2*j+1]=c1;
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
        unsigned acc=0;
        for(unsigned e=0;e<512;e++){
            offsets[e]=acc;
            unsigned c=count[e];
            count[e]=acc;
            acc+=c;
        }
        offsets[512]=acc;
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
// mode=1 (w1): gathers x[tok] -> writes expert-sorted y[pos].
// mode=2 (w2): reads expert-sorted x[pos] -> scatters y[tok*10+slot].
KERNEL void linear_moe_grouped(const unsigned *x,const byte *xs,const bf *w,const byte *ws,
                               const unsigned *offsets,const unsigned *pairs,
                               float *y,INFO(Linear)){
    unsigned e=blockIdx.y;
    unsigned start=offsets[e], end=offsets[e+1];
    if(start==end)return;
    unsigned lane=threadIdx.x%32, group=lane/4, j=lane%4, col=IDX/32*8;
    if(col>=p.n)return;
    unsigned w_row=e*p.n+min(col+group,p.n-1);
    for(unsigned base=start;base<end;base+=16){
        unsigned cnt=min(16u,end-base);
        unsigned p0=base+min(group,cnt-1);
        unsigned p1=base+min(group+8,cnt-1);
        unsigned ps=base+min(group+(lane&1)*8,cnt-1);
        unsigned r0=p.mode==1?(pairs[p0]>>4):p0;
        unsigned r1=p.mode==1?(pairs[p1]>>4):p1;
        unsigned sa_row=p.mode==1?(pairs[ps]>>4):ps;
        float c0=0,c1=0,c2=0,c3=0;
        for(unsigned t=0;t<p.k;t+=32){
            unsigned l0=(r0*p.k+t)/4+j, l1=(r1*p.k+t)/4+j, r=(w_row*p.k+t)/4+j;
            unsigned a0=x[l0],a1=x[l1],a2=x[l0+4],a3=x[l1+4];
            unsigned b0=expand4(w[r]), b1=expand4(w[r+4]);
            unsigned sa=xs[(sa_row*p.k+t)/32], sb=ws[(w_row*p.k+t)/32];
            bf z=0;
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
                :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb),"h"(z));
        }
        unsigned c=col+2*j;
        if(c<p.n){
            if(group<cnt){
                unsigned dst=p.mode==1?(base+group):((pairs[base+group]>>4)*10+(pairs[base+group]&15));
                y[dst*p.n+c]=c0; y[dst*p.n+c+1]=c1;
            }
            if(group+8<cnt){
                unsigned dst=p.mode==1?(base+group+8):((pairs[base+group+8]>>4)*10+(pairs[base+group+8]&15));
                y[dst*p.n+c]=c2; y[dst*p.n+c+1]=c3;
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
// Batched indexer scoring: blockIdx.y = query row r in [0..S),
// scores query (p.d + r) against causal keys [0 .. p.a + r].
KERNEL void index_scores(const bf *q,const bf *w,byte *cache,float *scores,INFO(Quad)){
    unsigned r=blockIdx.y, pos=IDX/32, l=IDX%32;
    unsigned n_r=p.a+r+1;
    if(pos>=n_r)return;
    const bf *qr=q+(p.d+r)*512, *wr=w+(p.d+r)*4;
    float score=0;
    for(int h=0;h<4;h++){
        float a=1e-10f,dot=0;
        for(int j=l;j<128;j+=32)a=fmaxf(a,fabsf(f(qr[h*128+j])));
        for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
        float s=scale(a);
        for(int j=l;j<128;j+=32)
            dot+=unpack(byte(fp8pair(f(qr[h*128+j])/s,0)))*s*unpack(row(cache,pos,p.c)->code[j])*row(cache,pos,p.c)->s;
        score+=f(wr[h])*fmaxf(0.f,warp_sum(dot));
    }
    if(!l)scores[r*p.b+pos]=score;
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
    unsigned i=threadIdx.x, h=blockIdx.x, r=blockIdx.y;
    unsigned n_r=min(p.a+r+1,2048u);
    const bf *qr=q+((p.d+r)*16+h)*256;
    const unsigned *id_row=ids+r*2048;
    __shared__ float scores[2048];
    for(unsigned j=i/32;j<n_r;j+=8){
        unsigned key_id=p.c?id_row[j]:j;
        float dot=0;
        for(unsigned k=i%32;k<256;k+=32)dot+=f(qr[k])*cached(row(cache,key_id,p.b),k,p.b);
        dot=warp_sum(dot);
        if(i%32==0)scores[j]=dot/16.f;
    }
    __syncthreads();
    float mx=-1.f/0.f;
    for(unsigned j=0;j<n_r;j++)mx=fmaxf(mx,scores[j]);
    float den=0,v=0;
    for(unsigned j=0;j<n_r;j++){
        unsigned key_id=p.c?id_row[j]:j;
        float a=expf(scores[j]-mx);den+=a;v+=a*cached(row(cache,key_id,p.b),256+i,p.b);
    }
    out[((p.d+r)*16+h)*256+i]=b(v/den);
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
        if(m+group<p.mode){unsigned r=(m+group)*p.n+col;out[r]=c0;out[r+1]=c1;}
        if(m+group+8<p.mode){unsigned r=(m+group+8)*p.n+col;out[r]=c2;out[r+1]=c3;}
    }
}

KERNEL void concat_rows(const bf *e,const bf *h,bf *out){
    out[IDX]=e[IDX]; out[3072+IDX]=h[IDX];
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
