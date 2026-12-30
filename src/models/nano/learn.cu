// Exact analytical tail backward and register-only in-place MXFP4 (E2M1 + UE8M0)
// unbiased stochastic-rounding update kernels for Mistral 5 Nano E67
// (layers.66.experts -> M68 -> -69 -> M70 -> -71 -> readout -> output).
typedef unsigned char byte;
typedef unsigned short bf;
struct One { unsigned n; };
struct Pair { unsigned n, m; };
struct Quad { unsigned a, b, c, d; };
struct Hex { unsigned a, b, c, d, e, f; };
struct Route { unsigned ids[10]; float coeff[10]; };
#define KERNEL extern "C" __global__
#define INFO(T) const __grid_constant__ T p
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

__device__ inline float f(bf x){ return __uint_as_float(unsigned(x)<<16); }
__device__ inline bf b(float x){ bf r; asm("cvt.rn.bf16.f32 %0,%1;":"=h"(r):"f"(x)); return r; }
__device__ inline float sig(float x){ float e=expf(-fabsf(x)); return (x<0?e:1.f)/(1.f+e); }
__device__ inline float warp_sum(float x){
    for(int i=16;i;i/=2) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ inline float warp_max(float x){
    for(int i=16;i;i/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
__device__ inline float ue8m0_f(byte s){
    return s==255u ? __uint_as_float(0x7fc00000u)
         : (s ? __uint_as_float((unsigned)s<<23) : __uint_as_float(0x00400000u));
}
__device__ inline float unpack_e4m3(byte x){
    unsigned pair;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(pair):"h"((bf)x));
    float v; asm("cvt.f32.f16 %0,%1;":"=f"(v):"h"((bf)(pair&0xffffu)));
    return v;
}
__device__ inline float hash_u01(unsigned seed, unsigned a, unsigned b_idx, unsigned c_idx){
    unsigned x = seed ^ (a * 0x9e3779b1u) ^ (b_idx * 0x85ebca77u) ^ (c_idx * 0xc2b2ae3du);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x >> 8) * (1.f / 16777216.f);
}
__device__ inline float e2m1_nib_to_f32(unsigned nib){
    const float LUT[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}
__device__ inline unsigned e2m1_round(float q, float u_rand, unsigned stochastic){
    if(!isfinite(q) || q == 0.f) return 0u;
    unsigned sign = (q < 0.f) ? 8u : 0u;
    float v = fminf(fabsf(q), 6.f);
    const float LUT[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    unsigned lo = 0u;
    if(v >= 4.f) lo = 6u;
    else if(v >= 3.f) lo = 5u;
    else if(v >= 2.f) lo = 4u;
    else if(v >= 1.5f) lo = 3u;
    else if(v >= 1.f) lo = 2u;
    else if(v >= 0.5f) lo = 1u;
    unsigned mag;
    if(lo >= 7u || v >= 6.f){
        mag = 7u;
    } else {
        float v_lo = LUT[lo];
        float v_hi = LUT[lo + 1u];
        float p_hi = (v - v_lo) / (v_hi - v_lo);
        if(stochastic){
            mag = (u_rand < p_hi) ? (lo + 1u) : lo;
        } else {
            mag = (p_hi > 0.5f || (p_hi == 0.5f && (lo & 1u))) ? (lo + 1u) : lo;
        }
    }
    return (mag == 0u) ? 0u : (sign | mag);
}

// In-place exact cross-entropy loss + softmax gradient over [rows, vocab].
KERNEL void ce_bwd_inplace(float *logits, const unsigned *targets, const float *row_weights,
                           float *row_losses, INFO(Pair)){
    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_lse;
    unsigned row = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    unsigned vocab = p.n;
    float *lg = logits + (size_t)row * vocab;
    float w = row_weights[row];
    if(w == 0.f){
        if(!tid) row_losses[row] = 0.f;
        for(unsigned i = tid; i < vocab; i += 256u) lg[i] = 0.f;
        return;
    }
    float mx = -1e38f;
    for(unsigned i = tid; i < vocab; i += 256u) mx = fmaxf(mx, lg[i]);
    mx = warp_max(mx);
    if(!lane) s_warp[wid] = mx;
    __syncthreads();
    if(!wid){
        float v = (lane < 8u) ? s_warp[lane] : -1e38f;
        v = warp_max(v);
        if(!lane) s_max = v;
    }
    __syncthreads();
    float mval = s_max;
    float sum = 0.f;
    for(unsigned i = tid; i < vocab; i += 256u) sum += expf(lg[i] - mval);
    sum = warp_sum(sum);
    if(!lane) s_warp[wid] = sum;
    __syncthreads();
    if(!wid){
        float v = (lane < 8u) ? s_warp[lane] : 0.f;
        v = warp_sum(v);
        if(!lane) s_lse = mval + logf(v);
    }
    __syncthreads();
    float lse = s_lse;
    unsigned tgt = targets[row];
    if(!tid) row_losses[row] = lse - lg[tgt];
    for(unsigned i = tid; i < vocab; i += 256u){
        float prob = expf(lg[i] - lse);
        lg[i] = (prob - (i == tgt ? 1.f : 0.f)) * w;
    }
}

// In-place forward KL(P_ref || P_cur) + gradient (P_cur - P_ref) * row_weights[row].
KERNEL void kl_bwd_inplace(float *logits, const float *ref_logits, const float *row_weights,
                           float *row_kls, INFO(Pair)){
    __shared__ float s_warp[8];
    __shared__ float s_mcur, s_lcur, s_mref, s_lref;
    unsigned row = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    unsigned vocab = p.n;
    float *lg = logits + (size_t)row * vocab;
    const float *rl = ref_logits + (size_t)row * vocab;
    float w = row_weights[row];
    if(w == 0.f){
        if(!tid) row_kls[row] = 0.f;
        for(unsigned i = tid; i < vocab; i += 256u) lg[i] = 0.f;
        return;
    }
    float mc = -1e38f, mr = -1e38f;
    for(unsigned i = tid; i < vocab; i += 256u){ mc = fmaxf(mc, lg[i]); mr = fmaxf(mr, rl[i]); }
    mc = warp_max(mc); mr = warp_max(mr);
    if(!lane) s_warp[wid] = mc;
    __syncthreads();
    if(!wid){ float v = (lane<8u)?s_warp[lane]:-1e38f; v=warp_max(v); if(!lane) s_mcur = v; }
    __syncthreads();
    if(!lane) s_warp[wid] = mr;
    __syncthreads();
    if(!wid){ float v = (lane<8u)?s_warp[lane]:-1e38f; v=warp_max(v); if(!lane) s_mref = v; }
    __syncthreads();
    float sc = 0.f, sr = 0.f;
    for(unsigned i = tid; i < vocab; i += 256u){
        sc += expf(lg[i] - s_mcur);
        sr += expf(rl[i] - s_mref);
    }
    sc = warp_sum(sc); sr = warp_sum(sr);
    if(!lane) s_warp[wid] = sc;
    __syncthreads();
    if(!wid){ float v = (lane<8u)?s_warp[lane]:0.f; v=warp_sum(v); if(!lane) s_lcur = s_mcur + logf(v); }
    __syncthreads();
    if(!lane) s_warp[wid] = sr;
    __syncthreads();
    if(!wid){ float v = (lane<8u)?s_warp[lane]:0.f; v=warp_sum(v); if(!lane) s_lref = s_mref + logf(v); }
    __syncthreads();
    float lcur = s_lcur, lref = s_lref;
    float kl = 0.f;
    for(unsigned i = tid; i < vocab; i += 256u){
        float lp_cur = lg[i] - lcur;
        float lp_ref = rl[i] - lref;
        float p_cur = expf(lp_cur);
        float p_ref = expf(lp_ref);
        kl += p_ref * (lp_ref - lp_cur);
        lg[i] = (p_cur - p_ref) * w;
    }
    kl = warp_sum(kl);
    if(!lane) s_warp[wid] = kl;
    __syncthreads();
    if(!wid){
        float v = (lane < 8u) ? s_warp[lane] : 0.f;
        v = warp_sum(v);
        if(!lane) row_kls[row] = v;
    }
}

// Coalesced BF16 transpose matmul: dx[row, col] (+)= sum_i dy[row, i] * W[i, col].
KERNEL void bf16_gin_f32(const float *dy, const bf *w, float *dx, INFO(Quad)){
    __shared__ float smem[8][32];
    unsigned row = blockIdx.y;
    unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned col = blockIdx.x * 32u + lane;
    unsigned out_dim = p.a, in_dim = p.b;
    const float *dyr = dy + (size_t)row * out_dim;
    float acc = 0.f;
    if(col < in_dim){
        for(unsigned i = wid; i < out_dim; i += 8u){
            acc = fmaf(dyr[i], f(w[(size_t)i * in_dim + col]), acc);
        }
    }
    smem[wid][lane] = acc;
    __syncthreads();
    if(!wid && col < in_dim){
        float s = 0.f;
        #pragma unroll
        for(unsigned k = 0; k < 8u; k++) s += smem[k][lane];
        size_t off = (size_t)row * in_dim + col;
        dx[off] = p.d ? (dx[off] + s) : s;
    }
}

// Coalesced MXFP8 transpose matmul: dx[row, col] (+)= sum_i dy[row, i] * W_mxfp8[i, col].
KERNEL void mxfp8_gin_f32(const float *dy, const byte *w, const byte *ws, float *dx, INFO(Quad)){
    __shared__ float smem[8][32];
    unsigned row = blockIdx.y;
    unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned bk = blockIdx.x;
    unsigned col = bk * 32u + lane;
    unsigned out_dim = p.a, in_dim = p.b, n_blocks = in_dim >> 5;
    const float *dyr = dy + (size_t)row * out_dim;
    float acc = 0.f;
    for(unsigned i = wid; i < out_dim; i += 8u){
        float gs = dyr[i] * ue8m0_f(ws[(size_t)i * n_blocks + bk]);
        acc = fmaf(gs, unpack_e4m3(w[(size_t)i * in_dim + col]), acc);
    }
    smem[wid][lane] = acc;
    __syncthreads();
    if(!wid){
        float s = 0.f;
        #pragma unroll
        for(unsigned k = 0; k < 8u; k++) s += smem[k][lane];
        size_t off = (size_t)row * in_dim + col;
        dx[off] = p.d ? (dx[off] + s) : s;
    }
}

// Backward through read_wide_norm (3-stream wide residual + RMSNorm, 3072 cols).
KERNEL void read_wide_norm_bwd(const float *dy, const bf *x, const bf *r, const bf *w,
                               float *dx, INFO(Pair)){
    __shared__ float s_warp[8];
    __shared__ float s_factor;
    __shared__ float s_dot;
    unsigned row = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    float r0 = sig(f(r[0])), r1 = sig(f(r[1])), r2 = sig(f(r[2]));
    const bf *x0 = x + (size_t)row * 9216u;
    const bf *x1 = x0 + 3072u;
    const bf *x2 = x0 + 6144u;
    const float *dyr = dy + (size_t)row * 3072u;
    float vals[12], uvals[12];
    float ss = 0.f, dot = 0.f;
    #pragma unroll
    for(unsigned s = 0; s < 12u; s++){
        unsigned col = tid + s * 256u;
        float v = f(b(f(x0[col]) * r0 + f(x1[col]) * r1 + f(x2[col]) * r2));
        float u = dyr[col] * f(w[col]);
        vals[s] = v;
        uvals[s] = u;
        ss += v * v;
        dot += u * v;
    }
    ss = warp_sum(ss);
    if(!lane) s_warp[wid] = ss;
    __syncthreads();
    if(!wid){
        float total = (lane < 8u) ? s_warp[lane] : 0.f;
        total = warp_sum(total);
        if(!lane) s_factor = rsqrtf(total / 3072.f + 1e-5f);
    }
    __syncthreads();
    dot = warp_sum(dot);
    if(!lane) s_warp[wid] = dot;
    __syncthreads();
    if(!wid){
        float total = (lane < 8u) ? s_warp[lane] : 0.f;
        total = warp_sum(total);
        if(!lane) s_dot = total;
    }
    __syncthreads();
    float factor = s_factor;
    float coeff = s_dot * factor * factor / 3072.f;
    float *dx0 = dx + (size_t)row * 9216u;
    float *dx1 = dx0 + 3072u;
    float *dx2 = dx0 + 6144u;
    #pragma unroll
    for(unsigned s = 0; s < 12u; s++){
        unsigned col = tid + s * 256u;
        float dyraw = factor * (uvals[s] - vals[s] * coeff);
        if(p.m){
            dx0[col] += dyraw * r0;
            dx1[col] += dyraw * r1;
            dx2[col] += dyraw * r2;
        } else {
            dx0[col] = dyraw * r0;
            dx1[col] = dyraw * r1;
            dx2[col] = dyraw * r2;
        }
    }
}

// Backward through write_wide: x_new[j] = x_old[j] * ret_j + w_j * update.
KERNEL void write_wide_bwd(const float *dx_out, const bf *w, const bf *r,
                           float *dx_in, float *d_update){
    unsigned row = blockIdx.y, col = IDX;
    float w0 = 2.f * sig(f(w[0])), w1 = 2.f * sig(f(w[1])), w2 = 2.f * sig(f(w[2]));
    float ret0 = 1.f - 0.1f * sig(-f(r[0]));
    float ret1 = 1.f - 0.1f * sig(-f(r[1]));
    float ret2 = 1.f - 0.1f * sig(-f(r[2]));
    size_t base = (size_t)row * 9216u + col;
    float g0 = dx_out[base], g1 = dx_out[base + 3072u], g2 = dx_out[base + 6144u];
    dx_in[base]         = g0 * ret0;
    dx_in[base + 3072u] = g1 * ret1;
    dx_in[base + 6144u] = g2 * ret2;
    d_update[(size_t)row * 3072u + col] = g0 * w0 + g1 * w1 + g2 * w2;
}

// Backward through shared_act: c = 16*tanh(v/16), a = max(0, c), out = a*a.
KERNEL void shared_act_bwd(const float *da, const float *z, float *dz, INFO(One)){
    unsigned i = IDX;
    if(i >= p.n) return;
    float v = f(b(z[i]));
    if(v <= 0.f){
        dz[i] = 0.f;
    } else {
        float t = tanhf(v * (1.f / 16.f));
        float c = 16.f * t;
        dz[i] = da[i] * (2.f * c * (1.f - t * t));
    }
}

// Backward through group RMSNorm (o_norm 24x64 or routed_expert_norm 1x768, eps=1e-5).
KERNEL void normalize_bwd(const float *dy, const bf *x, const bf *w, float *dx, INFO(One)){
    unsigned i = threadIdx.x, g = blockIdx.x, row = blockIdx.y;
    unsigned n = p.n;
    size_t xbase = ((size_t)row * gridDim.x + g) * n;
    unsigned wbase = g * n;
    float ss = 0.f, dot = 0.f;
    for(unsigned j = i; j < n; j += 32u){
        float xv = f(x[xbase + j]);
        float uv = dy[xbase + j] * f(w[wbase + j]);
        ss += xv * xv;
        dot += uv * xv;
    }
    float factor = rsqrtf(warp_sum(ss) / (float)n + 1e-5f);
    float coeff = warp_sum(dot) * factor * factor / (float)n;
    for(unsigned j = i; j < n; j += 32u){
        float xv = f(x[xbase + j]);
        float uv = dy[xbase + j] * f(w[wbase + j]);
        dx[xbase + j] = factor * (uv - xv * coeff);
    }
}

// Backward through depthwise 4-tap conv1d + SiLU (matches conv_batch in decode.cu).
KERNEL void conv_batch_bwd(const float *dy, const bf *x_pre, const bf *w, const bf *hist_in,
                           float *dx, INFO(Pair)){
    unsigned c = IDX;
    unsigned n = p.n, T = p.m;
    if(c >= n) return;
    float w0 = f(w[4u * c]), w1 = f(w[4u * c + 1u]), w2 = f(w[4u * c + 2u]), w3 = f(w[4u * c + 3u]);
    const bf *h = hist_in + (size_t)c * 3u;
    float h0 = f(h[0]), h1 = f(h[1]), h2 = f(h[2]);
    float dv1 = 0.f, dv2 = 0.f, dv3 = 0.f;
    for(int t = (int)T - 1; t >= 0; t--){
        float x0 = (t >= 3) ? f(x_pre[(size_t)(t - 3) * n + c]) : ((t == 0) ? h0 : (t == 1 ? h1 : h2));
        float x1 = (t >= 2) ? f(x_pre[(size_t)(t - 2) * n + c]) : ((t == 0) ? h1 : h2);
        float x2 = (t >= 1) ? f(x_pre[(size_t)(t - 1) * n + c]) : h2;
        float x3 = f(x_pre[(size_t)t * n + c]);
        float v = x3 * w3 + x2 * w2 + x1 * w1 + x0 * w0;
        float sv = sig(v);
        float dsilu = sv * (1.f + v * (1.f - sv));
        float dv = dy[(size_t)t * n + c] * dsilu;
        dx[(size_t)t * n + c] = dv * w3 + dv1 * w2 + dv2 * w1 + dv3 * w0;
        dv3 = dv2; dv2 = dv1; dv1 = dv;
    }
}

KERNEL void zero_f32(float *dst, INFO(One)){
    unsigned i = IDX;
    if(i < p.n) dst[i] = 0.f;
}

// Exact reverse-time analytical backward through GatedDeltaNet (matches product_ckpt in decode.cu).
KERNEL void product_bwd(
    const float *d_out,
    const bf *q, const bf *k, const bf *v, const bf *decay, const bf *beta,
    const bf *a_log, const bf *bias, const bf *gate,
    const float *state_in, const float *ckpt,
    float *d_q, float *d_k, float *d_v, float *d_decay, float *d_beta, float *d_gate,
    INFO(One)
){
    unsigned col = IDX / 32u, h = col / 64u, c = col % 64u, l = IDX % 32u;
    unsigned T = p.n;
    float exp_a = expf(f(a_log[h])), db = f(bias[h]);
    float dS[4] = {0.f, 0.f, 0.f, 0.f};

    for(int tok = (int)T - 1; tok >= 0; tok--){
        float s_prev[4];
        if(tok == 0){
            for(int j = 0; j < 4; j++) s_prev[j] = state_in[col * 128u + l + j * 32u];
        } else {
            for(int j = 0; j < 4; j++) s_prev[j] = ckpt[((size_t)(tok - 1) * 1536u + col) * 128u + l + j * 32u];
        }
        float d_in = f(decay[(size_t)tok * 24u + h]) + db;
        float sp_d = fmaxf(d_in, 0.f) + log1pf(expf(-fabsf(d_in)));
        float g = expf(-exp_a * sp_d);

        float s_step[4][4];
        for(int j = 0; j < 4; j++) s_step[0][j] = s_prev[j] * g;

        float k_raw[3][4], k_inv[3], sb_val[3], err_val[3], delta_val[3];
        for(int t = 0; t < 3; t++){
            unsigned r = (unsigned)tok * 72u + h * 3u + (unsigned)t;
            float norm = 0.f, dot = 0.f;
            for(int j = 0; j < 4; j++){
                float z = f(k[(size_t)r * 128u + l + j * 32u]);
                k_raw[t][j] = z;
                norm += z * z;
                dot += z * s_step[t][j];
            }
            float inv = rsqrtf(warp_sum(norm) + 1e-6f);
            float proj = warp_sum(dot) * inv;
            float err = f(v[(size_t)r * 64u + c]) - proj;
            float sb = sig(f(beta[r]));
            float del = err * sb;
            k_inv[t] = inv;
            sb_val[t] = sb;
            err_val[t] = err;
            delta_val[t] = del;
            for(int j = 0; j < 4; j++) s_step[t + 1][j] = s_step[t][j] + del * k_raw[t][j] * inv;
        }

        unsigned q_row = (unsigned)tok * 24u + h;
        float q_raw[4], q_norm = 0.f, q_dot = 0.f;
        for(int j = 0; j < 4; j++){
            float z = f(q[(size_t)q_row * 128u + l + j * 32u]);
            q_raw[j] = z;
            q_norm += z * z;
            q_dot += z * s_step[3][j];
        }
        float q_sum = warp_sum(q_norm) + 1e-6f;
        float q_inv = rsqrtf(q_sum * 128.f);
        float y_val = warp_sum(q_dot) * q_inv;
        float z_gate = f(gate[(size_t)tok * 1536u + col]);
        float sz = sig(z_gate);
        float silu_z = z_gate * sz;
        float dsilu_z = sz * (1.f + z_gate * (1.f - sz));
        float dout = d_out[(size_t)tok * 1536u + col];
        if(!l) d_gate[(size_t)tok * 1536u + col] = dout * y_val * dsilu_z;
        float dy = dout * silu_z;

        float q_dqhat = 0.f;
        for(int j = 0; j < 4; j++) q_dqhat += q_raw[j] * (dy * s_step[3][j]);
        float q_dot_scaled = warp_sum(q_dqhat) * (q_inv * q_inv * q_inv * 128.f);
        for(int j = 0; j < 4; j++){
            float dq_j = q_inv * (dy * s_step[3][j]) - q_dot_scaled * q_raw[j];
            atomicAdd(&d_q[(size_t)q_row * 128u + l + j * 32u], dq_j);
            dS[j] += dy * (q_raw[j] * q_inv);
        }

        for(int t = 2; t >= 0; t--){
            unsigned r = (unsigned)tok * 72u + h * 3u + (unsigned)t;
            float inv = k_inv[t];
            float sb = sb_val[t];
            float err = err_val[t];
            float del = delta_val[t];

            float d_del = 0.f;
            for(int j = 0; j < 4; j++) d_del += dS[j] * (k_raw[t][j] * inv);
            d_del = warp_sum(d_del);

            if(!l){
                d_v[(size_t)r * 64u + c] = d_del * sb;
                atomicAdd(&d_beta[r], d_del * err * sb * (1.f - sb));
            }
            float d_proj = -d_del * sb;

            float k_dkhat = 0.f;
            float dkhat[4];
            for(int j = 0; j < 4; j++){
                dkhat[j] = dS[j] * del + d_proj * s_step[t][j];
                k_dkhat += k_raw[t][j] * dkhat[j];
            }
            float k_dot_scaled = warp_sum(k_dkhat) * (inv * inv * inv);
            for(int j = 0; j < 4; j++){
                float dk_j = inv * dkhat[j] - k_dot_scaled * k_raw[t][j];
                atomicAdd(&d_k[(size_t)r * 128u + l + j * 32u], dk_j);
                dS[j] += d_proj * (k_raw[t][j] * inv);
            }
        }

        float dg_dot = 0.f;
        for(int j = 0; j < 4; j++) dg_dot += dS[j] * s_prev[j];
        dg_dot = warp_sum(dg_dot);
        if(!l){
            float dd = dg_dot * (-g * exp_a * sig(d_in));
            atomicAdd(&d_decay[(size_t)tok * 24u + h], dd);
        }
        for(int j = 0; j < 4; j++) dS[j] *= g;
    }
}

// Backward through MoE combine into expert-sorted d_routed_sorted[dst, 0..768].
KERNEL void combine_bwd(const float *d_sum, const Route *routes, const unsigned *pairs,
                        float *d_routed_sorted){
    unsigned dst = blockIdx.y;
    unsigned col = IDX;
    unsigned pr = pairs[dst];
    unsigned tok = pr >> 4;
    unsigned slot = pr & 15u;
    d_routed_sorted[(size_t)dst * 768u + col] =
        routes[tok].coeff[slot] * d_sum[(size_t)tok * 768u + col];
}

// Exact MXFP4 w2 transpose matmul + routed_act (clamped_relu2) backward in expert-sorted order.
KERNEL void mxfp4_moe_w2_gin_act_bwd(
    const float *d_routed_sorted,
    const byte *w2, const byte *ws2,
    const byte *mq, const byte *ms,
    const unsigned *offsets,
    float *d_z_sorted,
    INFO(Pair)
){
    if(blockIdx.y >= offsets[513]) return;
    unsigned e = offsets[514 + blockIdx.y];
    unsigned start = offsets[e], end = offsets[e + 1];
    if(start == end) return;
    __shared__ float smem[8][32];
    unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned bk = blockIdx.x;
    unsigned col = bk * 32u + lane;
    unsigned n_mid = p.n, out_dim = p.m, nblk = n_mid >> 5, half_mid = n_mid >> 1;
    unsigned col_byte = col >> 1, col_odd = col & 1u;

    for(unsigned dst = start; dst < end; dst++){
        const float *dyr = d_routed_sorted + (size_t)dst * out_dim;
        float acc = 0.f;
        for(unsigned o = wid; o < out_dim; o += 8u){
            size_t wrow = (size_t)e * out_dim + o;
            float sc = ue8m0_f(ws2[wrow * nblk + bk]);
            byte packed = w2[wrow * half_mid + col_byte];
            unsigned nib = col_odd ? (packed >> 4) : (packed & 15u);
            acc = fmaf(dyr[o] * sc, e2m1_nib_to_f32(nib), acc);
        }
        smem[wid][lane] = acc;
        __syncthreads();
        if(!wid){
            float da = 0.f;
            #pragma unroll
            for(unsigned k = 0; k < 8u; k++) da += smem[k][lane];
            float a = unpack_e4m3(mq[(size_t)dst * n_mid + col]) * ue8m0_f(ms[(size_t)dst * nblk + bk]);
            float dz = 0.f;
            if(a > 0.f){
                float c = fminf(sqrtf(a), 15.9999f);
                float t = c * (1.f / 16.f);
                dz = da * (2.f * c * (1.f - t * t));
            }
            d_z_sorted[(size_t)dst * n_mid + col] = dz;
        }
        __syncthreads();
    }
}

// Register-only in-place unbiased E2M1 stochastic-rounding MXFP4 update for active MoE w2 experts.
// Preserves -0.0 (0x8) when gradient is zero or rounded value remains zero.
KERNEL void mxfp4_moe_w2_update_sr(
    byte *w2, const byte *ws2,
    const float *d_routed_sorted,
    const byte *mq, const byte *ms,
    const unsigned *offsets,
    unsigned *moved_nibbles,
    INFO(Hex)
){
    if(blockIdx.z >= offsets[513]) return;
    unsigned e = offsets[514 + blockIdx.z];
    unsigned start = offsets[e], end = offsets[e + 1];
    if(start == end) return;
    unsigned out_dim = p.a, in_dim = p.b, nblk = in_dim >> 5, half_in = in_dim >> 1;
    unsigned row = blockIdx.y * 8u + (threadIdx.x >> 4);
    unsigned j = threadIdx.x & 15u;
    unsigned bk = blockIdx.x;
    unsigned c0 = bk * 32u + 2u * j;
    unsigned c1 = c0 + 1u;
    if(row >= out_dim) return;
    float lr = __uint_as_float(p.d);
    if(lr == 0.f) return;

    float g0 = 0.f, g1 = 0.f;
    for(unsigned dst = start; dst < end; dst++){
        float dy = d_routed_sorted[(size_t)dst * out_dim + row];
        float asc = ue8m0_f(ms[(size_t)dst * nblk + bk]);
        g0 = fmaf(dy, unpack_e4m3(mq[(size_t)dst * in_dim + c0]) * asc, g0);
        g1 = fmaf(dy, unpack_e4m3(mq[(size_t)dst * in_dim + c1]) * asc, g1);
    }
    if(g0 == 0.f && g1 == 0.f) return;

    size_t wrow = (size_t)e * out_dim + row;
    float sc = ue8m0_f(ws2[wrow * nblk + bk]);
    if(sc <= 0.f || !isfinite(sc)) return;
    size_t byte_off = wrow * half_in + (bk * 16u + j);
    byte old_byte = w2[byte_off];
    unsigned n0 = old_byte & 15u;
    unsigned n1 = old_byte >> 4;
    unsigned nn0 = n0;
    unsigned nn1 = n1;
    if(g0 != 0.f){
        float w0_new = e2m1_nib_to_f32(n0) * sc - lr * g0;
        float u0 = p.f ? hash_u01(p.e ^ (e * 0x9e3779b1u), row, c0, 0x27d4eb2du) : 0.5f;
        nn0 = e2m1_round(w0_new / sc, u0, p.f);
        if((nn0 & 7u) == 0u && (n0 & 7u) == 0u) nn0 = n0;
    }
    if(g1 != 0.f){
        float w1_new = e2m1_nib_to_f32(n1) * sc - lr * g1;
        float u1 = p.f ? hash_u01(p.e ^ (e * 0x9e3779b1u), row, c1, 0x27d4eb2du) : 0.5f;
        nn1 = e2m1_round(w1_new / sc, u1, p.f);
        if((nn1 & 7u) == 0u && (n1 & 7u) == 0u) nn1 = n1;
    }
    byte new_byte = (byte)((nn1 << 4) | nn0);
    if(new_byte != old_byte){
        w2[byte_off] = new_byte;
        unsigned delta = (nn0 != n0 ? 1u : 0u) + (nn1 != n1 ? 1u : 0u);
        atomicAdd(moved_nibbles, delta);
    }
}

// Register-only in-place unbiased E2M1 stochastic-rounding MXFP4 update for active MoE w1 experts.
// Preserves -0.0 (0x8) when gradient is zero or rounded value remains zero.
KERNEL void mxfp4_moe_w1_update_sr(
    byte *w1, const byte *ws1,
    const float *d_z_sorted,
    const bf *x_down,
    const unsigned *offsets,
    const unsigned *pairs,
    unsigned *moved_nibbles,
    INFO(Hex)
){
    if(blockIdx.z >= offsets[513]) return;
    unsigned e = offsets[514 + blockIdx.z];
    unsigned start = offsets[e], end = offsets[e + 1];
    if(start == end) return;
    unsigned out_dim = p.a, in_dim = p.b, nblk = in_dim >> 5, half_in = in_dim >> 1;
    unsigned row = blockIdx.y * 8u + (threadIdx.x >> 4);
    unsigned j = threadIdx.x & 15u;
    unsigned bk = blockIdx.x;
    unsigned c0 = bk * 32u + 2u * j;
    unsigned c1 = c0 + 1u;
    if(row >= out_dim) return;
    float lr = __uint_as_float(p.d);
    if(lr == 0.f) return;

    float g0 = 0.f, g1 = 0.f;
    for(unsigned dst = start; dst < end; dst++){
        float dy = d_z_sorted[(size_t)dst * out_dim + row];
        unsigned tok = pairs[dst] >> 4;
        g0 = fmaf(dy, f(x_down[(size_t)tok * in_dim + c0]), g0);
        g1 = fmaf(dy, f(x_down[(size_t)tok * in_dim + c1]), g1);
    }
    if(g0 == 0.f && g1 == 0.f) return;

    size_t wrow = (size_t)e * out_dim + row;
    float sc = ue8m0_f(ws1[wrow * nblk + bk]);
    if(sc <= 0.f || !isfinite(sc)) return;
    size_t byte_off = wrow * half_in + (bk * 16u + j);
    byte old_byte = w1[byte_off];
    unsigned n0 = old_byte & 15u;
    unsigned n1 = old_byte >> 4;
    unsigned nn0 = n0;
    unsigned nn1 = n1;
    if(g0 != 0.f){
        float w0_new = e2m1_nib_to_f32(n0) * sc - lr * g0;
        float u0 = p.f ? hash_u01(p.e ^ (e * 0x85ebca77u), row, c0, 0x165667b1u) : 0.5f;
        nn0 = e2m1_round(w0_new / sc, u0, p.f);
        if((nn0 & 7u) == 0u && (n0 & 7u) == 0u) nn0 = n0;
    }
    if(g1 != 0.f){
        float w1_new = e2m1_nib_to_f32(n1) * sc - lr * g1;
        float u1 = p.f ? hash_u01(p.e ^ (e * 0x85ebca77u), row, c1, 0x165667b1u) : 0.5f;
        nn1 = e2m1_round(w1_new / sc, u1, p.f);
        if((nn1 & 7u) == 0u && (n1 & 7u) == 0u) nn1 = n1;
    }
    byte new_byte = (byte)((nn1 << 4) | nn0);
    if(new_byte != old_byte){
        w1[byte_off] = new_byte;
        unsigned delta = (nn0 != n0 ? 1u : 0u) + (nn1 != n1 ? 1u : 0u);
        atomicAdd(moved_nibbles, delta);
    }
}
