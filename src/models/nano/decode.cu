// One token at a time. All model arithmetic and persistent sequence state are
// on device. Scalars follow RawArgs in declaration order.
typedef unsigned char byte;
typedef unsigned short bf;
struct One { unsigned n; };
struct Pair { unsigned n,m; };
struct Linear { unsigned k,n,mode; };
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
// One warp quantizes one activation or unscaled weight block.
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
// Each warp owns 8 output channels. Replicate the activation over M,
// keep row zero. B reads four adjacent K elements per lane and half.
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
KERNEL void read_wide(const bf *x,const bf *r,bf *out){
    unsigned i=IDX;
    float v=0;
    for(int j=0;j<3;j++)v+=f(x[j*3072+i])*sig(f(r[j]));
    out[i]=b(v);
}
KERNEL void write_wide(bf *x,const bf *w,const bf *r,const bf *update){
    unsigned i=IDX,j=i/3072;
    x[i]=b(f(x[i])*(1.f-.1f*sig(-f(r[j])))+2.f*sig(f(w[j]))*f(update[i%3072]));
}
KERNEL void plus_rows(const bf *x,const bf *y,bf *out){out[IDX]=b(f(x[IDX])+f(y[IDX]));}
KERNEL void normalize(const bf *x,const bf *w,const bf *bias,bf *y,INFO(Pair)){
    unsigned i=threadIdx.x,base=blockIdx.x*p.n;
    float mu=0,ss=0;
    if(p.m){
        for(unsigned j=i;j<p.n;j+=32)mu+=f(x[base+j]);
        mu=warp_sum(mu)/p.n;
    }
    for(unsigned j=i;j<p.n;j+=32){float v=f(x[base+j])-mu; ss+=v*v;}
    float factor=rsqrtf(warp_sum(ss)/p.n+(p.m?1e-6f:1e-5f));
    for(unsigned j=i;j<p.n;j+=32)
        y[base+j]=b((f(x[base+j])-mu)*factor*f(w[base+j])+(p.m?f(bias[j]):0.f));
}
KERNEL void select_route(const float *logits,const float *bias,Route *r){
    float total=0;
    for(int t=0;t<10;t++){
        float best=-1.f/0.f; int id=0;
        for(int i=0;i<512;i++){
            float v=sig(logits[i])+bias[i];
            if(v<=best)continue;
            bool used=false;
            for(int j=0;j<t;j++)used|=r->ids[j]==i;
            if(!used){best=v;id=i;}
        }
        r->ids[t]=id; total+=(r->coeff[t]=sig(logits[id]));
    }
    // If all selected sigmoids underflow, their common small factor
    // cancels. In that tail 1+exp(x) rounds to 1 for every selected x.
    if(total<1.17549435e-38f){
        float mx=logits[r->ids[0]];
        for(int t=1;t<10;t++)mx=fmaxf(mx,logits[r->ids[t]]);
        total=0;
        for(int t=0;t<10;t++)total+=(r->coeff[t]=expf(logits[r->ids[t]]-mx));
    }
    for(int t=0;t<10;t++)r->coeff[t]=(r->coeff[t]/total)*3.16f;
}
KERNEL void combine(const float *x,const Route *r,bf *out){
    float v=0;
    for(int i=0;i<10;i++)v+=r->coeff[i]*x[i*768+IDX];
    out[IDX]=b(v);
}
KERNEL void conv(bf *x,const bf *w,bf *history){
    unsigned i=IDX;
    bf *h=history+i*3;
    float v=f(x[i])*f(w[4*i+3]);
    for(int j=0;j<3;j++)v+=f(h[j])*f(w[4*i+j]);
    h[0]=h[1];h[1]=h[2];h[2]=x[i]; x[i]=b(v*sig(v));
}
// A warp owns a value coordinate and all 128 key coordinates of its state.
KERNEL void product(const bf *q,const bf *k,const bf *v,const bf *decay,const bf *beta,
                    const bf *a_log,const bf *bias,const bf *gate,float *state,bf *out){
    unsigned col=IDX/32,h=col/64,l=IDX%32;
    float d=f(decay[h])+f(bias[h]);
    float g=expf(-expf(f(a_log[h]))*(fmaxf(d,0.f)+log1pf(expf(-fabsf(d)))));
    float s[4];
    for(int j=0;j<4;j++)s[j]=state[col*128+l+j*32]*g;
    for(int t=0;t<3;t++){
        int r=h*3+t;
        float keys[4],norm=0,dot=0;
        for(int j=0;j<4;j++){
            float z=f(k[r*128+l+j*32]); keys[j]=z;norm+=z*z;dot+=z*s[j];
        }
        float inv=rsqrtf(warp_sum(norm)+1e-6f);
        float delta=(f(v[r*64+col%64])-warp_sum(dot)*inv)*sig(f(beta[r]));
        for(int j=0;j<4;j++)s[j]+=delta*keys[j]*inv;
    }
    float norm=0,dot=0;
    for(int j=0;j<4;j++){
        state[col*128+l+j*32]=s[j];
        float z=f(q[h*128+l+j*32]);norm+=z*z;dot+=z*s[j];
    }
    float y=warp_sum(dot)*rsqrtf((warp_sum(norm)+1e-6f)*128.f);
    float z=f(gate[col]);
    if(!l)out[col]=b(y*z*sig(z));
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
    unsigned g=blockIdx.x,i=threadIdx.x;
    const bf *x=g==4?idx:(g<2?k:v)+128*(g%2);
    Group *r=row(cache,p.n,p.m);
    if(p.m && g<4){for(int j=i;j<128;j+=32)((bf*)(r+1))[g*128+j]=x[j];return;}
    Group *dst=r+(g+1)%5;
    float a=g==4?1e-10f:0;
    for(int j=i;j<128;j+=32)a=fmaxf(a,fabsf(f(x[j])));
    for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
    float s=scale(a);
    if(!i)dst->s=s;
    for(int j=i;j<128;j+=32)dst->code[j]=byte(fp8pair(s?f(x[j])/s:0,0));
}
KERNEL void index_scores(const bf *q,const bf *w,byte *cache,float *scores,INFO(Pair)){
    unsigned pos=IDX/32,l=IDX%32;
    if(pos>=p.n)return;
    float score=0;
    for(int h=0;h<4;h++){
        float a=1e-10f,dot=0;
        for(int j=l;j<128;j+=32)a=fmaxf(a,fabsf(f(q[h*128+j])));
        for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
        float s=scale(a);
        for(int j=l;j<128;j+=32)
            dot+=unpack(byte(fp8pair(f(q[h*128+j])/s,0)))*s*unpack(row(cache,pos,p.m)->code[j])*row(cache,pos,p.m)->s;
        score+=f(w[h])*fmaxf(0.f,warp_sum(dot));
    }
    if(!l)scores[pos]=score;
}
__device__ unsigned ordered(float x){
    unsigned v=__float_as_uint(x);
    return v&0x80000000?~v:v^0x80000000;
}
// Find the 2048th score by radix selection. Keep the earliest ties.
KERNEL void choose(const float *scores,unsigned *ids,INFO(One)){
    unsigned lane=threadIdx.x;
    if(p.n<=2048){for(unsigned j=lane;j<p.n;j+=256)ids[j]=j;return;}
    unsigned key=0,rank=2048;
    for(unsigned bit=1u<<31;bit;bit>>=1){
        unsigned n=0;
        for(unsigned j=lane;j<p.n;j+=256)n+=ordered(scores[j])>=(key|bit);
        __shared__ unsigned counts[256];
        counts[lane]=n;__syncthreads();
        for(unsigned step=128;step;step/=2){
            if(lane<step)counts[lane]+=counts[lane+step];
            __syncthreads();
        }
        if(counts[0]>=rank)key|=bit;
        __syncthreads();
    }
    if(!lane){
        unsigned n=0;
        for(unsigned j=0;j<p.n;j++)if(ordered(scores[j])>key)ids[n++]=j;
        for(unsigned j=0;j<p.n&&n<2048;j++)if(ordered(scores[j])==key)ids[n++]=j;
    }
}
KERNEL void attend(const bf *q,byte *cache,const unsigned *ids,bf *out,INFO(Pair)){
    unsigned i=threadIdx.x,h=blockIdx.x;
    __shared__ float scores[2048];
    for(unsigned j=i/32;j<p.n;j+=8){
        float dot=0;
        for(unsigned k=i%32;k<256;k+=32)dot+=f(q[h*256+k])*cached(row(cache,ids[j],p.m),k,p.m);
        dot=warp_sum(dot);
        if(i%32==0)scores[j]=dot/16.f;
    }
    __syncthreads();
    float mx=-1.f/0.f;
    for(unsigned j=0;j<p.n;j++)mx=fmaxf(mx,scores[j]);
    float den=0,v=0;
    for(unsigned j=0;j<p.n;j++){
        float a=expf(scores[j]-mx);den+=a;v+=a*cached(row(cache,ids[j],p.m),256+i,p.m);
    }
    out[h*256+i]=b(v/den);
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
