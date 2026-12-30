#include "idle_tail7.h"
#include <array>
// engine-mg (20 Dec 2026): Meta's Muse Glimmer 1.5 30B (dense, Q4_K) on three Tesla P100 16 GB, written from scratch.
// The model's math follows llama.cpp's src/models/muse-glimmer.cpp (b8cf501a3), written from its description:
//   x = rms(embd) (no weight); a layer: xa = rms(x) attn_norm; q, k, v, g = Wq, Wk, Wv, Wg . xa; q, k = rms per head (q_norm, k_norm);
//   RoPE (llama.cpp's NORM: pairs 2i, 2i + 1, base 500000) on the sliding-window layers only (pattern from the GGUF: window 2048,
//   the 13 others global and without RoPE); attention (GQA 32 / 2, scale 1/sqrt(128)); o *= sigmoid(g); y = Wo . o;
//   x += rms(y, 1e-8) post_attention_norm; xf = rms(x) ffn_norm; h = silu(Wgate . xf) * (Wup . xf); y = Wdown . h;
//   x += rms(y, 1e-8) post_ffw_norm; logits = 20 tanh((Wout . rms(x) output_norm) * 0.196 / 20).
// TP3 serving shards each FFN equally and stripes the vocabulary in IL32 groups.
// Query heads are 12/12/8 by default. Each rank stores its required KV heads.
// The layer comparator alone can load the original two-way reference layout.
#include "gguf_min.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <thread>
#include <vector>

#include "mg_pf.cuh"
#include "mg_fa2.cuh"
#include "mg_lr.cuh"
#include "mg_df2.cuh"
#include "mg_wattn.cuh"
#include "q4e_serve.hpp"
#include "mg_power.hpp"

namespace mg {
static int optflow(const char* k){return std::getenv(k)?std::atoi(std::getenv(k)):0;}
static int flow_ffn=optflow("FLOW_FFN"),flow_sync=optflow("FLOW_SYNC"),flow_d=0;
static bool flow_prof=false;
static int flow_mask=7;
struct FlowModes{
    int sync[9]={},ffn[9]={};
    FlowModes(){
        for(int t=1;t<=8;t++){
            sync[t]=optflow(("FLOW_S"+std::to_string(t)).c_str());
            ffn[t]=optflow(("FLOW_F"+std::to_string(t)).c_str());
            if(sync[t]<0 || sync[t]>10 || ffn[t]<0 || ffn[t]>99)throw std::runtime_error("flow mode");
        }
    }
};
static FlowModes flow_modes;
#include "tp_kernels.cuh"
__global__ void __launch_bounds__(128) tp_qk_pair(float* __restrict__ qkvg, int stride, const float* __restrict__ qw, const float* __restrict__ kw,
                                             int pos0, int rope, float base, __half* __restrict__ Kc, __half* __restrict__ Vc, int cap,
                                             size_t ss,int qh,int nk) {
    __shared__ float red[32], sv[HD];
    const int h = blockIdx.x, t = threadIdx.x, pos = pos0 + blockIdx.y;
    float* row = qkvg + (size_t) blockIdx.y * stride;
    auto pt = [&](int i) {
        if(!ss) return row[i];
        float a[SG_QKV];
#pragma unroll
        for (int s = 0; s < SG_QKV; ++s) a[s] = row[(size_t) s * ss + i];
#pragma unroll
        for (int s = 1; s < SG_QKV; ++s) a[0] += a[s];
        return a[0];
    };
    const int gate=(qh+2*nk)*HD;
    const float own2=pt(h<qh ? gate+h*HD+t : (h+nk)*HD+t);
    const int o=h*HD;
    const float* w=h<qh ? qw : kw;
    float val = pt(o + t);
    const float sc = rsqrtf(block_sum(val * val, red) / HD + EPS);
    val = val * sc * w[t];
    if (rope) {
        sv[t] = val;
        __syncthreads();
        const float theta_scale = powf(base, -2.0f / HD);
        float theta = (float)(pos0 + int(blockIdx.y)-int(blockIdx.y+1==gridDim.y));
        for (int i = 0; i < (t >> 1); ++i) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sv[t & ~1], x1 = sv[t | 1];
        val = (t & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    if (h >= qh) {
        const size_t r = (size_t(h-qh)*cap + pos%cap)*HD+t;
        Kc[r] = __float2half(val);
        Vc[r] = __float2half(own2);
    } else {
        row[o + t] = val;
        row[gate + h * HD + t] = own2;
    }
}
// Copy only the accepted sibling. Physical row P+2 is uncommitted scratch.
struct PairBanks {
    __half *key[NL], *value[NL]; int cap[NL], nk[NL];
};
__global__ void accept_sibling(PairBanks b,int pos,float* feats){
    int l=blockIdx.x, t=threadIdx.x;
    if(l<NL){
        if(t<b.nk[l]*HD){
            size_t i=(size_t(t/HD)*b.cap[l]+pos+1)*HD+(t%HD);
            b.key[l][i]=b.key[l][i+HD];b.value[l][i]=b.value[l][i+HD];
        }
    }else{
        int i=(l-NL)*256+t;
        if(i<D2FC)feats[i+D2FC]=feats[i+2*D2FC];
    }
}

// Short, non-wrapping target prefix. Exactly one 128-position tile per
// split. Preserve k_wattn's half2 products, reduction order and APART layout.
// Each CTA covers one tile, H heads of one KV bank and R token rows.
template<int R, int H, bool PRE, bool PAIR=false>
__global__ void __launch_bounds__(WT) k_narrow(
        const float* __restrict__ q, int stride, int T,
        const __half* __restrict__ K, const __half* __restrict__ V, int cap,
        int pos, int S, float scale, float* __restrict__ part, int split) {
    constexpr int B=R*H;
    static_assert(WT==128 && HD==128 && QHC==16 && APART==130);
    static_assert(B==1 || B==2 || B==4 || B==8);
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int z=blockIdx.x, tb=z*WT, h0=H*int(blockIdx.y), t0=R*int(blockIdx.z);
    const int p=tb+tid, d=2*(tid&63), i0=(tid>>6)*64;
    // The final row has its own CTA. Both leaves see only their own KV.
    static_assert(!PAIR||R<=2);
    const bool alt=PAIR && t0==T-1;
    const int last=alt?pos+T-2:pos+min(T,t0+R)-1;
    // A final tile may be empty for a whole stripe. Its APART slots still
    // get (-inf,0,0). K uses row 0 for inactive lanes, V is predicated.
    const size_t bank=h0>=split ? size_t(cap)*HD : 0;
    K+=bank;
    V+=bank;
    __shared__ uint4 qs[16*B];
    __shared__ float maxima[4*B], sums[4*B];
    __shared__ half2 weights[WT*B];
    __shared__ float2 upper[64*B];
    for(int i=tid;i<16*B;i+=WT) {
        const int j=i%B, t=t0+j/H, h=h0+j%H;
        uint4 v=make_uint4(0u,0u,0u,0u);
        if(t<T) {
            const float* src=q+size_t(t)*stride+h*HD+8*(i/B);
            const float4 a=*(const float4*)src,b=*(const float4*)(src+4);
            v=make_uint4(pk_h2(a.x*scale,a.y*scale),pk_h2(a.z*scale,a.w*scale),
                         pk_h2(b.x*scale,b.y*scale),pk_h2(b.z*scale,b.w*scale));
        }
        qs[i]=make_uint4(v.y,v.z,v.w,v.x);
    }
    const uint4* kr=(const uint4*)(K+(p<=last?p+int(alt && p==last):0)*HD);
    uint4 kp[16];
#pragma unroll
    for(int c=0;c<16;++c)kp[c]=__ldg(kr+c);
    half2 vp[PRE?64:1];
    if constexpr(PRE) {
#pragma unroll
        for(int i=0;i<64;++i) {
            int pp=tb+i0+i;
            vp[i]=pp<=last?as_h2(__ldg((const unsigned*)(V+(pp+int(alt && pp==last))*HD+d))):as_h2(0u);
        }
    }
    __syncthreads();
    float s[B];
#pragma unroll
    for(int j=0;j<B;++j)s[j]=0.f;
#pragma unroll
    for(int u=0;u<2;++u) {
        half2 a[B];
#pragma unroll
        for(int j=0;j<B;++j)a[j]=as_h2(0u);
#pragma unroll
        for(int c=0;c<8;++c) {
            const uint4 k=kp[8*u+c];
#pragma unroll
            for(int j=0;j<B;++j) {
                const uint4 x=qs[(8*u+c)*B+j];
                a[j]=__hfma2(as_h2(x.w),as_h2(k.x),a[j]);
                a[j]=__hfma2(as_h2(x.x),as_h2(k.y),a[j]);
                a[j]=__hfma2(as_h2(x.y),as_h2(k.z),a[j]);
                a[j]=__hfma2(as_h2(x.z),as_h2(k.w),a[j]);
            }
        }
#pragma unroll
        for(int j=0;j<B;++j) {
            const float2 f=__half22float2(a[j]);
            s[j]+=f.x+f.y;
        }
    }
#pragma unroll
    for(int j=0;j<B;++j) {
        int t=t0+j/H;
        if(t>=T || p>pos+t-int(alt))s[j]=-INFINITY;
    }
    const float wm=warp_max_many<B>(s,lane);
    const int slot=warp*B+many_index<B>(lane);
    if(!(lane&(32/B-1)))maxima[slot]=wm;
    __syncthreads();
    float m[B];
#pragma unroll
    for(int j=0;j<B;++j) {
        float a=maxima[j];
#pragma unroll
        for(int w=1;w<4;++w)a=fmaxf(a,maxima[w*B+j]);
        m[j]=fmaxf(-INFINITY,a);
        s[j]=s[j]==-INFINITY?0.f:expf(s[j]-m[j]);
        weights[tid*B+j]=as_h2(pk_h2(s[j],s[j]));
    }
    const float ws=warp_sum_many<B>(s,lane);
    if(!(lane&(32/B-1)))sums[slot]=ws;
    __syncthreads();
    float2 acc[B];
#pragma unroll
    for(int j=0;j<B;++j)acc[j]=make_float2(0.f,0.f);
#pragma unroll
    for(int u=0;u<2;++u) {
        half2 a[B];
#pragma unroll
        for(int j=0;j<B;++j)a[j]=as_h2(0u);
#pragma unroll 16
        for(int i=0;i<32;++i) {
            const int ip=i0+32*u+i, pp=tb+ip;
            half2 v;
            if constexpr(PRE)v=vp[32*u+i];
            else v=pp<=last?as_h2(__ldg((const unsigned*)(V+(pp+int(alt && pp==last))*HD+d))):as_h2(0u);
#pragma unroll
            for(int j=0;j<B;++j)a[j]=__hfma2(weights[ip*B+j],v,a[j]);
        }
#pragma unroll
        for(int j=0;j<B;++j) {
            const float2 f=__half22float2(a[j]);
            acc[j].x+=f.x;
            acc[j].y+=f.y;
        }
    }
    if(tid>=64) {
#pragma unroll
        for(int j=0;j<B;++j)upper[j*64+tid-64]=acc[j];
    }
    __syncthreads();
    if(tid<64) {
#pragma unroll
        for(int j=0;j<B;++j) {
            int t=t0+j/H;
            if(t<T) {
                float* o=part+((size_t(t)*S+z)*QHC+h0+j%H)*APART;
                if(!tid) {
                    float l=sums[j];
#pragma unroll
                    for(int w=1;w<4;++w)l+=sums[w*B+j];
                    *(float2*)o=make_float2(m[j],l);
                }
                float2 b=upper[j*64+tid];
                *(float2*)(o+2+d)=make_float2(acc[j].x+b.x,acc[j].y+b.y);
            }
        }
    }
}

#include "ffn.cuh"
#include "gup.cuh"

// ------------------------------------------------------------------ host
static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else {
            int ee = -1;
            uint32_t mm = m;
            do ++ee, mm <<= 1; while (!(mm & 1024));
            f = (s << 31) | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
// one Q4_K row (nb blocks) to floats, as ggml's dequantize_row_q4_K
static void deq_q4k_row(const uint8_t* row, int nb, float* y) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * QB;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2), std::memcpy(&mh, blk + 2, 2);
        const float d = h2f(dh), dm = h2f(mh);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        for (int j = 0; j < 4; ++j) {
            int s1, m1, s2, m2;
            auto smk = [&](int jj, int& dd, int& mm) {
                if (jj < 4) dd = sc[jj] & 63, mm = sc[jj + 4] & 63;
                else dd = (sc[jj + 4] & 0xF) | ((sc[jj - 4] >> 6) << 4), mm = (sc[jj + 4] >> 4) | ((sc[jj] >> 6) << 4);
            };
            smk(2 * j, s1, m1), smk(2 * j + 1, s2, m2);
            const float d1 = d * s1, mm1 = dm * m1, d2 = d * s2, mm2 = dm * m2;
            for (int l = 0; l < 32; ++l) y[b * QK + 64 * j + l] = d1 * (q[32 * j + l] & 0xF) - mm1;
            for (int l = 0; l < 32; ++l) y[b * QK + 64 * j + 32 + l] = d2 * (q[32 * j + l] >> 4) - mm2;
        }
    }
}

// TP3D: IL32 vocabulary boundaries. Token ids stay in ascending global order.
constexpr int VR=TP_RANKS, VSTEP=((VOCAB/32+VR-1)/VR)*32;
constexpr int vbase(int c){return c*VSTEP;}
constexpr int vrows(int c){return c<2 ? VSTEP : VOCAB-2*VSTEP;}
static_assert(vrows(2)>0 && vrows(2)%32==0 && vrows(2)<=VSTEP);
struct Mat {   // Q4_K rows on a card
    uint8_t* d = nullptr;
    int rows = 0, nb = 0;
};
struct Layer {
    int qh=QHC, nk=1, split=QHC;
    Mat qkvg, o, gu, fd;   // the card's rows of Wq | Wk | Wv | Wgate (4352), Wo's columns, its rows of ffn gate | up (19968), Wdown's columns
    float *an, *fn, *pa, *pf, *qn, *kn;   // attn_norm, ffn_norm, post_attention_norm, post_ffw_norm, q_norm, k_norm
    __half *K = nullptr, *V = nullptr;    // the card's KV head, [cap][128] (row pos % cap)
    int cap = 0;
    bool swa = true;
};
constexpr int QKVG = 2 * QC + 2 * HD;   // a token's q | k | v | gate on a card
constexpr int WMAX = WMAXB;                // the most tokens a window takes (a token and 7 drafts)
struct Card {
    XchF peers[TP_RANKS-1]{};
    float* dinbox2=nullptr;
    unsigned tk=0;
    int c = 0;
    cudaStream_t st{};
    std::vector<Layer> L;
    Mat out;
    float* onorm = nullptr;
    // a chunk's rows (TMAX of each): x the residual, xa the normed input (f32; xa16 f16 for the products), qkvg, o (o16), part (the
    // partials of Wo / Wdown), gu (h16: silu(gate) up), apart the attention splits
    float *x, *xa, *qkvg, *o, *part, *gu, *apart, *logits, *am;
    __half *xa16, *o16, *h16;
    Xch X{};
    XchF XF{};         // the windows' exchange (floats)
    unsigned jk = 0;   // exchanges so far (both cards alike)
    int* dtok = nullptr;    // on the card: a token's position and first exchange count (graphs)
    int* htok = nullptr;    // page-locked: the same, copied to dtok at the start of every token
    cudaGraphExec_t g1 = nullptr;   // one token, captured at the first
    float* dinbox = nullptr;        // reading's exchange: the other card's partials, XSLOTS x the largest chunk x N (f32)
    cudaEvent_t evx[XSLOTS] = {};   // this card's copy of exchange k done (slot k % XSLOTS)
    cudaStream_t st2{};             // reading's copies of a split product
    cudaEvent_t evg[4] = {};        // a split product's part done
    // reading in two halves (MG_HALVES): the second half's stream, a copy stream and events a half
    cudaStream_t hs[2] = {}, hc[2] = {};
    cudaEvent_t hx[2][XSLOTS] = {}, hp[2] = {}, hk[2] = {};
    unsigned hj[2] = {};
    LrX lx{};                       // k_lr's prepared vectors, WMAX tokens (MG_LR)
    float* wfeat = nullptr;         // with a drafter: the last window's features [T][5][N] (f32)
    __half* rfeat = nullptr;        // the last read chunk's [T][5][N] (f16)
    size_t vram = 0;
};
struct Model {
    q4e::GgufMin g;
    int ctx = 8192, tmax = 512;
    float rope_base = 500000.f, logit_scale = 0.196f, softcap = 20.f;
    int swa_window = 2048;
    Card cards[TP_RANKS]{};
    bool tp=true;
    bool compact=env("MG_TP_COMPACT") && std::atoi(env("MG_TP_COMPACT"));
    const uint8_t* embd = nullptr;   // token_embd rows in the mapping
    std::atomic<unsigned> loaded7[NL]{};
    const bool reclaim7=optflow("MG_RECLAIM7")==1 && optflow("MG_OWNER_RECLAIM")==1;
    explicit Model(const std::string& p) : g(p) {
        for(auto& n:loaded7)n.store(0,std::memory_order_relaxed);
    }
    size_t apart_floats() const { // A verification window needs one APART per (token, split, head).
        // tiles_of caps global attention at 112 splits, independent of prefill chunk.
        return size_t(std::max(tmax + 256, WMAX * 112)) * QHC * APART; }
};

static void* dalloc(Card& K, size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n));
    K.vram += n;
    return p;
}
static float* falloc(Card& K, size_t n) {
    float* p = (float*) dalloc(K, n * 4);
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
static __half* halloc(Card& K, size_t n) {
    __half* p = (__half*) dalloc(K, n * 2);
    CK(cudaMemset(p, 0, n * 2));
    return p;
}
static float* up_f32(Card& K, const q4e::GTensor& t) {
    if (t.type != q4e::G_F32) throw std::runtime_error("mg: " + t.name + " is not F32");
    float* p = (float*) dalloc(K, t.nbytes);
    CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return p;
}
// a matrix's rows (ggml's order, gathered on the host) to the card; MG_LR=1 (default, 21 Dec): interleaved by 32 rows (IL32, mg_lr.cuh)
static void up_mat(Card& K, Mat& m, const uint8_t* h) {
    const size_t bytes = (size_t) m.nb * QB * m.rows;
    m.d = (uint8_t*) dalloc(K, bytes);
    if (!g_il) {
        CK(cudaMemcpy(m.d, h, bytes, cudaMemcpyHostToDevice));
        return;
    }
    if (m.rows % 32) throw std::runtime_error("mg: a matrix's rows are not whole groups of 32");
    std::vector<uint8_t> t(bytes);
    constexpr int nt = 4;
    const int ng = m.rows / 32;
    const size_t gb = (size_t) 32 * m.nb * QB;
    std::vector<std::thread> th;
    float sm[nt];
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i]() {
            const int a = (int) ((int64_t) ng * i / nt), b = (int) ((int64_t) ng * (i + 1) / nt);
            to_il32(h + gb * a, 32 * (b - a), m.nb, t.data() + gb * a);
            sm[i] = q4k_scmax(h + gb * a, (size_t) 32 * (b - a) * m.nb);
        });
    for (auto& x : th) x.join();
    wide_add(m.d, bytes, *std::max_element(sm, sm + nt));
    CK(cudaMemcpy(m.d, t.data(), bytes, cudaMemcpyHostToDevice));
}
// rows [r0, r0 + nr) of a Q4_K matrix
static Mat up_rows(Card& K, const q4e::GTensor& t, int64_t r0, int64_t nr) {
    if (t.type != q4e::G_Q4_K) throw std::runtime_error("mg: " + t.name + " is not Q4_K");
    Mat m;
    m.rows = (int) nr, m.nb = (int) (t.ne[0] / QK);
    const size_t rb = (size_t) m.nb * QB;
    up_mat(K, m, t.data + rb * r0);
    return m;
}
// rows of several Q4_K matrices of the same width, one after another
struct RowPart {
    const q4e::GTensor* t;
    int64_t r0, nr;
};
static Mat up_cat(Card& K, std::initializer_list<RowPart> parts) {
    Mat m;
    const int64_t ne0 = parts.begin()->t->ne[0];
    m.nb = (int) (ne0 / QK);
    const size_t rb = (size_t) m.nb * QB;
    for (auto& p : parts) {
        if (p.t->type != q4e::G_Q4_K || p.t->ne[0] != ne0) throw std::runtime_error("mg: " + p.t->name + " cannot join the others");
        m.rows += (int) p.nr;
    }
    std::vector<uint8_t> h(rb * m.rows);
    size_t off = 0;
    for (auto& p : parts) {
        std::memcpy(h.data() + off, p.t->data + rb * p.r0, rb * p.nr);
        off += rb * p.nr;
    }
    up_mat(K, m, h.data());
    return m;
}
// every row's blocks [b0, b0 + nbk) of a Q4_K matrix (its input columns 256 b0 ..)
static Mat up_cols(Card& K, const q4e::GTensor& t, int b0, int nbk) {
    if (t.type != q4e::G_Q4_K) throw std::runtime_error("mg: " + t.name + " is not Q4_K");
    Mat m;
    m.rows = (int) t.ne[1], m.nb = nbk;
    const size_t rb = (size_t) (t.ne[0] / QK) * QB, cb = (size_t) nbk * QB;
    std::vector<uint8_t> h(cb * m.rows);
    for (int r = 0; r < m.rows; ++r) std::memcpy(h.data() + cb * r, t.data + rb * r + (size_t) b0 * QB, cb);
    up_mat(K, m, h.data());
    return m;
}

static void load_card(Model& M, int c, int probe=-1) {
    Card& K = M.cards[c];
    K.c = c;
    CK(cudaSetDevice(c));
    CK(cudaStreamCreateWithFlags(&K.st, cudaStreamNonBlocking));
    auto& g = M.g;
    std::vector<int64_t> pat;
    if (g.has("muse-glimmer.attention.sliding_window_pattern")) pat = g.ia("muse-glimmer.attention.sliding_window_pattern");
    K.L.resize(probe<0 ? NL : 1);
    for(int index=0;index<(int)K.L.size();++index) {
        const int il=probe<0 ? index : probe;
        Layer& L=K.L[index];
        auto t = [&](const char* n) -> const q4e::GTensor& { return g.t("blk." + std::to_string(il) + "." + n); };
        if(M.tp) {
            // The rank's widths never change. The exact source rows are chosen
            // once on upload so the 13 extra global KV banks fit in 16 GiB.
            static_assert(2*FFC==3*N && NBN==26 && QHC==16 && HD==128);
            auto heads=[&](int r){return M.compact ? (r==2?16:8) : (r==2?8:12);};
            int cross=(il%4==3 ? (il/4)%3 : 2);
            int first=(cross+1)%3, last=(cross+2)%3;
            L.qh=heads(c);
            int begin=M.compact ? 8*c : c==first ? 0 : c==cross ? heads(first) : 32-heads(last);
            int kv=begin/16, w=L.qh*HD;
            L.nk=(begin+L.qh-1)/16-kv+1;
            L.split=L.nk==1 ? L.qh : 16-begin;
            L.qkvg=up_cat(K,{{&t("attn_q.weight"),begin*HD,w},{&t("attn_k.weight"),kv*HD,L.nk*HD},
                              {&t("attn_v.weight"),kv*HD,L.nk*HD},{&t("attn_gate.weight"),begin*HD,w}});
            L.o=up_cols(K,t("attn_output.weight"),begin/2,L.qh/2);
            L.gu=up_cat(K,{{&t("ffn_gate.weight"),c*N,N},{&t("ffn_up.weight"),c*N,N}});
            L.fd=up_cols(K,t("ffn_down.weight"),c*NBN,NBN);
        } else {
        L.qkvg = up_cat(K, {{&t("attn_q.weight"), (int64_t) QC * c, QC}, {&t("attn_k.weight"), (int64_t) HD * c, HD},
                            {&t("attn_v.weight"), (int64_t) HD * c, HD}, {&t("attn_gate.weight"), (int64_t) QC * c, QC}});
        L.o = up_cols(K, t("attn_output.weight"), NBO * c, NBO);
        L.gu = up_cat(K, {{&t("ffn_gate.weight"), (int64_t) FFC * c, FFC}, {&t("ffn_up.weight"), (int64_t) FFC * c, FFC}});
        L.fd = up_cols(K, t("ffn_down.weight"), NBD * c, NBD);
        }
        L.an = up_f32(K, t("attn_norm.weight"));
        L.fn = up_f32(K, t("ffn_norm.weight"));
        L.pa = up_f32(K, t("post_attention_norm.weight"));
        L.pf = up_f32(K, t("post_ffw_norm.weight"));
        L.qn = up_f32(K, t("attn_q_norm.weight"));
        L.kn = up_f32(K, t("attn_k_norm.weight"));
        if(M.reclaim7 && M.tp && probe<0 &&
           M.loaded7[il].fetch_add(1,std::memory_order_acq_rel)+1==TP_RANKS){
            // All three ranks have consumed the layer. The synchronous
            // uploads no longer reference these source weight pages.
            for(const char* key:{"ffn_down.weight","ffn_gate.weight","ffn_up.weight",
                                 "attn_q.weight","attn_gate.weight","attn_output.weight",
                                 "attn_k.weight","attn_v.weight"})
                g.release_upload7(t(key));
        }
        L.swa = pat.empty() ? (il % 4 != 3) : pat[(size_t) il] != 0;
        L.cap = L.swa ? std::min(M.ctx, M.swa_window + M.tmax) : M.ctx;   // a ring on the window layers
        L.K = (__half*) dalloc(K, (size_t) L.cap * HD * 2 * L.nk);
        L.V = (__half*) dalloc(K, (size_t) L.cap * HD * 2 * L.nk);
    }
    if(probe<0) K.out = up_rows(K, g.t("output.weight"), vbase(c), vrows(c));
    K.onorm = up_f32(K, g.t("output_norm.weight"));
    const size_t T = std::max((size_t) M.tmax, (size_t) WMAX * 6);   // (a window's column parts lie in the chunk's buffers)
    K.x = falloc(K, T * N), K.xa = falloc(K, T * N), K.qkvg = falloc(K, T * QKVG), K.o = falloc(K, T * QC), K.part = falloc(K, T * N);
    const size_t ff_width=M.tp ? TP_FF : FFC;
    K.gu = falloc(K, T * 2 * ff_width), K.apart = falloc(K, M.apart_floats()), K.logits = falloc(K, (size_t) (g_il ? WMAX : 1) * vrows(c)), K.am = falloc(K, 4 * WMAX);
    if (g_il) {
        K.lx.xh = (uint4*) dalloc(K, (size_t) WMAX * NBD * 32 * 16);
        K.lx.ssn = falloc(K, (size_t) WMAX * NBD * 8), K.lx.un = falloc(K, WMAX);
    }
    K.xa16 = halloc(K, (T + 128) * N), K.o16 = halloc(K, (T + 128) * QC), K.h16 = halloc(K, (T + 128) * ff_width);   // + 128: k_gemm3 reads whole tiles
    K.dtok = (int*) dalloc(K, 64);
    K.dinbox = falloc(K, (size_t) XSLOTS * T * N);
    for (auto& e : K.evx) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : K.evg) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&K.st2, cudaStreamNonBlocking));
    K.hs[0] = K.st, K.hc[0] = K.st2;
    CK(cudaStreamCreateWithFlags(&K.hs[1], cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&K.hc[1], cudaStreamNonBlocking));
    for (int s = 0; s < 2; ++s) {
        for (auto& e : K.hx[s]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&K.hp[s], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&K.hk[s], cudaEventDisableTiming));
    }
    CK(cudaHostAlloc((void**) &K.htok, 64, cudaHostAllocPortable));
}
static void setup_xch(Model& M) {
    if(M.tp) throw std::runtime_error("two-way exchange is reference-only");
    const size_t slot = (size_t) M.tmax * N, words = XSLOTS * slot, bytes = words * 8;
    bool p2p = !(env("MG_XCHG") && std::string(env("MG_XCHG")) == "host");
    int a = 0, b = 0;
    CK(cudaDeviceCanAccessPeer(&a, 0, 1));
    CK(cudaDeviceCanAccessPeer(&b, 1, 0));
    if (!a || !b) p2p = false;
    for (int c = 0; c < REF_RANKS && p2p; ++c) {
        CK(cudaSetDevice(c));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - c, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(), p2p = false;
    }
    unsigned long long* inbox[REF_RANKS] = {};
    if (p2p) {
        for (int c = 0; c < REF_RANKS; ++c) {
            CK(cudaSetDevice(c));
            inbox[c] = (unsigned long long*) dalloc(M.cards[c], bytes);
        }
        const size_t pw = std::min(words, (size_t) XSLOTS * N);   // the probe: the first rows of both slots
        std::vector<unsigned long long> got(pw);
        for (int c = 0; c < REF_RANKS && p2p; ++c) {   // card c's stores into the other card's inbox
            CK(cudaSetDevice(c));
            k_probe<<<16, 256>>>(inbox[1 - c], (int) pw, 0x9e3779b97f4a7c15ull * (c + 1));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(1 - c));
            CK(cudaMemcpy(got.data(), inbox[1 - c], pw * 8, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < pw; ++i)
                if (got[i] != 0x9e3779b97f4a7c15ull * (c + 1) + (unsigned long long) i * 2654435761ull) {
                    p2p = false;
                    break;
                }
        }
        for (int c = 0; c < REF_RANKS; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemset(inbox[c], 0, bytes));
            CK(cudaDeviceSynchronize());
        }
    }
    if (!p2p) {
        unsigned long long* h;
        CK(cudaHostAlloc((void**) &h, REF_RANKS * bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h, 0, REF_RANKS * bytes);
        for (int c = 0; c < REF_RANKS; ++c) CK(cudaHostGetDevicePointer((void**) &inbox[c], h + c * words, 0));
    }
    for (int c = 0; c < REF_RANKS; ++c) {
        Card& K = M.cards[c];
        K.X.send = inbox[1 - c];
        K.X.recv = inbox[c];
        K.X.slot = slot;
    }
    if (g_il) {   // the windows' inboxes, all XNIL
        const size_t nf = (size_t) XSLOTS * WMAX * N;
        float* in[REF_RANKS] = {};
        float* h = nullptr;
        if (!p2p) {
            CK(cudaHostAlloc((void**) &h, REF_RANKS * nf * 4, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(h, 0xFF, REF_RANKS * nf * 4);
        }
        for (int c = 0; c < REF_RANKS; ++c) {
            CK(cudaSetDevice(c));
            if (p2p) {
                in[c] = (float*) dalloc(M.cards[c], nf * 4);
                CK(cudaMemset(in[c], 0xFF, nf * 4));
                CK(cudaDeviceSynchronize());
            } else {
                CK(cudaHostGetDevicePointer((void**) &in[c], h + c * nf, 0));
            }
        }
        for (int c = 0; c < REF_RANKS; ++c) M.cards[c].XF = XchF{in[1 - c], in[c]};
    }
    std::fprintf(stderr, "mg: exchange %s\n", p2p ? "card to card (P2P)" : "through mapped host memory");
}

// 20 Dec (evening, from engine-m5n): card 1's work on one thread that lives as long as the program instead of a new thread a
// token. The caller runs card 0. The worker spins ~20 ms for the next job, then sleeps. MG_POOL=0: a new thread a call.
struct CardPool {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> state{0};   // 0 idle, 1 a job posted, 2 done
    const std::function<void(int)>* job = nullptr;
    bool quit = false, on = true, started = false;
    CardPool() { on = !(std::getenv("MG_POOL") && std::atoi(std::getenv("MG_POOL")) == 0); }
    void loop() {
        for (;;) {
            for (int spins = 0; state.load(std::memory_order_acquire) != 1;) {
                if (++spins < 150000) {
                    __builtin_ia32_pause();
                    continue;
                }
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return state.load(std::memory_order_acquire) == 1 || quit; });
                if (quit) return;
            }
            (*job)(1);
            state.store(2, std::memory_order_release);
        }
    }
    // f(1) on the worker and f(0) here; back when both are done
    void both(const std::function<void(int)>& f) {
        if (!on) {
            std::thread t1([&]() { f(1); });
            f(0);
            t1.join();
            return;
        }
        if (!started) th = std::thread([this]() { loop(); }), started = true;
        {
            std::lock_guard<std::mutex> l(mu);
            job = &f;
            state.store(1, std::memory_order_release);
        }
        cv.notify_one();
        f(0);
        while (state.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
        state.store(0, std::memory_order_relaxed);
    }
    ~CardPool() {
        if (!started) return;
        {
            std::lock_guard<std::mutex> l(mu);
            quit = true;
        }
        cv.notify_one();
        th.join();
    }
};
static CardPool g_pool,extra_pool;
template<class F> static void all3(F f) {
    extra_pool.both([&](int b){if(b) f(2); else g_pool.both(f);});
}
static int lane_for(int self,int src){return src-(src>self);}
static void tp_setup(Model& M) {
    const size_t nf=size_t(XSLOTS)*WMAX*N;
    for(int c=0;c<3;++c){
        CK(cudaSetDevice(c));
        Card& K=M.cards[c];
        K.dinbox2=falloc(K,size_t(XSLOTS)*M.tmax*N);
        for(int p=0;p<3;++p) if(p!=c){
            auto e=cudaDeviceEnablePeerAccess(p,0);
            if(e==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); else CK(e);
            auto& X=K.peers[lane_for(c,p)];
            X.recv=falloc(K,nf);
            CK(cudaMemset(X.recv,0xff,nf*4));
            M.cards[p].peers[lane_for(p,c)].send=X.recv;
        }
        CK(cudaDeviceSynchronize());
    }
}

#define MG_LR_ALL 1
struct Engine {
    Model& M;
    std::vector<q4e::Image> imgs;   // the current request's pictures (GENI): a token >= q4e::IMAGE_TOK takes its row from here (22 Dec)
    float* hemb = nullptr;   // page-locked: the chunk's embeddings
    float* hlog = nullptr;   // page-locked: all shards of the logits
    float* hfeat = nullptr;  // page-locked, --feat only: [5 taps][T][N] of the last chunk
    static constexpr int FEAT_L[5] = {2, 14, 26, 38, 50};
    float* am[VR] = {};
    explicit Engine(Model& m) : M(m) {
        CK(cudaHostAlloc((void**) &hemb, (size_t) M.tmax * N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hlog, (size_t) VOCAB * 4, cudaHostAllocPortable));
        for (int c = 0; c < VR; ++c) CK(cudaHostAlloc((void**) &am[c], 8 * WMAX, cudaHostAllocPortable));
        setup_cfg();
        for(int t=1;t<=WMAX;t++){
            auto v=env((std::string("MG_ROUTE_")+std::to_string(t)).c_str());
            if(v)route[t]=std::atoi(v);
            if(t<=4)if(auto p=env((std::string("MG_SW_REDUCE_")+std::to_string(t)).c_str())){
                sw_reduce[t]=std::atoi(p);
                if(sw_reduce[t]<0||sw_reduce[t]>7)throw std::runtime_error("invalid short reduction mode");
            }
            if(auto p=env((std::string("MG_FFN_WIDE_")+std::to_string(t)).c_str()))wide[t]=atoi(p);
            if(t>=5) if(auto spec=env((std::string("MG_TILES_")+std::to_string(t)).c_str())){
                auto a=tile[t];
                if(std::sscanf(spec,"%d,%d,%d,%d",a,a+1,a+2,a+3)!=4)throw std::runtime_error("invalid tile selection");
                for(int i=0;i<4;i++)if(!valid_tile(a[i]))throw std::runtime_error("invalid tile");
            }

            if(wide[t]<-20||wide[t]>20)throw std::runtime_error("invalid wide setting");
            for(int j=0;j<3;j++){
                std::string key=std::string("MG_FFN_")+(j==0?"GU_":j==1?"ACT_":"D_")+std::to_string(t);
                if(auto p=env(key.c_str()))fopt[j][t]=std::atoi(p);
                int val=fopt[j][t];
                if(val < (j==1?0:-15) || val>(j==1?1:15))throw std::runtime_error("bad FFN setting");
            }
            if(auto g=env((std::string("MG_GUP_")+std::to_string(t)).c_str()))guopt[t]=atoi(g);
            if(t<=4) if(auto g=env((std::string("MG_SW_KIND_")+std::to_string(t)).c_str())){
                auto b=sw_kind[t];
                if(sscanf(g,"%d,%d,%d,%d",b,b+1,b+2,b+3)!=4)throw std::runtime_error("invalid matrix configuration");
                for(int i=0;i<4;i++)if(b[i]<0||(b[i]>4&&b[i]<30000))throw std::runtime_error("invalid matrix parameter");
            }
            if(t<=4) if(auto g=env((std::string("MG_SW_FOLD_")+std::to_string(t)).c_str())){
                sw_fold[t]=std::atoi(g);
                if(sw_fold[t]<0||sw_fold[t]>4) throw std::runtime_error("invalid MG_SW_FOLD");
            }

            if(t<8) {
                const auto key=std::string("MG_NARROW_")+std::to_string(t);
                if(const char* val=env(key.c_str())) {
                    char* end=nullptr;
                    long mode=std::strtol(val,&end,10);
                    if(*end || mode<0 || mode>15)throw std::runtime_error("invalid "+key);
                    narrow[t]=int(mode);
                }
            }
            if(t==8 && env("MG_EIGHT"))config8(parse8(env("MG_EIGHT")));
            for(int bucket=0;bucket<5;bucket++){
                auto s=env((std::string("MG_AT_")+std::to_string(bucket)+"_"+std::to_string(t)).c_str());
                if(s)atmode[bucket][t]=std::atoi(s);
                if(atmode[bucket][t]<0||atmode[bucket][t]>3)throw std::runtime_error("bad attention tile");
            }
        }
    }
    void set_emb(const int* toks, int T, int pos0 = 0) {
        for (int t = 0; t < T; ++t) {
            float* d = hemb + (size_t) t * N;
            if (toks[t] >= q4e::IMAGE_TOK) {   // a picture cell: the encoder's row for this absolute position
                const int pos = pos0 + t;
                bool hit = false;
                for (const q4e::Image& im : imgs)
                    if (pos >= im.cell && pos < im.cell + im.n && im.rows) {
                        std::memcpy(d, im.rows + (size_t) (pos - im.cell) * N, (size_t) N * 4);
                        hit = true; break;
                    }
                if (!hit) throw std::runtime_error("mg: picture cell at " + std::to_string(pos) + " without its row");
                continue;
            }
            if (toks[t] < 0 || toks[t] >= VOCAB) throw std::runtime_error("mg: token " + std::to_string(toks[t]) + " outside the vocabulary");
            deq_q4k_row(M.embd + (size_t) toks[t] * NBN * QB, NBN, d);
        }
    }
    struct MvCfg {
        int wpb, rpw, dt;   // warps a block, rows a warp, the dot (0: u8x4, 1: 128 + q, 2: f16 products)
    };
    // per matrix kind (MG_MV_QKVG=16,2,1 etc. to try others). mvbench + the engine, 20 Dec round 2 (125 W): the 128 + q dot wins on
    // all five; then the tiles swept in the engine itself (mvbench alone favoured smaller blocks): 33.9 -> 42.5 tok/s, the same 128 tokens
    // round 3: DT 2, f16 products, on all five: 42.7 -> ~47 tok/s at 125 W (49.3 at 185 W); KL against
    // llama.cpp as f32 (0.00092 / 0.00090 on 18 tokens, 0.00305 / 0.00304 on 24, 0.00133 / 0.0013 3.6k deep), the same 128 + 128 + 64 tokens.
    // MG_DOT=1: the f32 dots (DT 1) with these tiles; the f32 tiles were 16,2 / 8,4 / 32,4 / 32,4 / 32,8
    MvCfg cq{8, 4, 2}, co{16, 4, 2}, cg{32, 4, 2}, cd{16, 4, 2}, ch{8, 4, 2};
    static void cfg_env(const char* k, MvCfg& c) {
        if (const char* v = env(k)) std::sscanf(v, "%d,%d,%d", &c.wpb, &c.rpw, &c.dt);
    }
    void setup_cfg() {
        // rows a lane, warps a block, superblocks staged (tools/lrbench.cu, 21 Dec, 125 W); MG_LR_GU_4=2,4,4 (kind, tokens) to try others
        static const char* kn[KINDS] = {"QKV", "O", "GU", "D", "HEAD", "D2KV", "D2FC"};
        for (int t = 1; t <= WMAX; ++t) {
            static const LrCfg a = {1, 8, 8}, b = {1, 4, 8}, d = {2, 8, 8}, e = {2, 4, 4}, f = {1, 2, 4};
            static const LrCfg best[5][WMAX] = {{a, b, a, a, d, d, d, d}, {b, e, a, a, a, d, a, d}, {d, d, b, f, a, d, d, d}, {a, b, b, d, a, d, d, d}, {a, b, d, d, d, d, d, d}};
            for (int k = 0; k < 5; ++k) lcfg[k][t] = best[k][t - 1];
            lcfg[D2KVK][t] = LrCfg{1, 2, 4}, lcfg[D2FCK][t] = LrCfg{1, 4, 4};
            for (int k = 0; k < KINDS; ++k)
                if (const char* v = env((std::string("MG_LR_") + kn[k] + "_" + std::to_string(t)).c_str())) std::sscanf(v, "%d,%d,%d", &lcfg[k][t].rl, &lcfg[k][t].wpb, &lcfg[k][t].ts);
        }
        cfg_env("MG_MV_QKVG", cq), cfg_env("MG_MV_O", co), cfg_env("MG_MV_GU", cg), cfg_env("MG_MV_D", cd), cfg_env("MG_MV_HEAD", ch);
        if (const char* v = env("MG_DOT")) {   // one dot for all
            const int d = std::atoi(v);
            cq.dt = co.dt = cg.dt = cd.dt = ch.dt = d;
        }
    }   // (shared memory: nb x (4 x 65 or 68 + 8) x 4 bytes, at most 43.7 KB for Wdown: under the 48 KB a block may take without opting in)
    int send = env("MG_SEND") ? std::atoi(env("MG_SEND")) : 0;   // 1: Wo / Wdown send their rows to the other card themselves (slower, 20 Dec)
    template <int STG, int DT>
    void mv2d(Card& K, const Mat& m, const float* x, float* y, MvCfg c, unsigned long long* snd, unsigned kk) {
        const int rows_b = c.wpb * c.rpw, grid = (m.rows + rows_b - 1) / rows_b;
        const size_t sm = mv_smem(m.nb, DT);
        switch (c.wpb) {
            case 8: k_mv2<8, STG, DT><<<grid, 256, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
            case 16: k_mv2<16, STG, DT><<<grid, 512, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
            default: k_mv2<32, STG, DT><<<grid, 1024, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw, snd, kk); break;
        }
    }
    template <int STG>
    void mv16(Card& K, const Mat& m, const float* x, float* y, MvCfg c) {
        const int rows_b = c.wpb * c.rpw, grid = (m.rows + rows_b - 1) / rows_b;
        const size_t sm = mv16_smem(m.nb);
        switch (c.wpb) {
            case 8: k_mv16<8, STG><<<grid, 256, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
            case 16: k_mv16<16, STG><<<grid, 512, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
            default: k_mv16<32, STG><<<grid, 1024, sm, K.st>>>(m.d, m.rows, m.nb, x, y, c.rpw); break;
        }
    }
    // xchg: the rows are the partials of exchange K.jk (sent from here when MG_SEND=1; k_join then only waits)
    template <int STG>
    void mv2(Card& K, const Mat& m, const float* x, float* y, MvCfg c, bool xchg = false) {
        unsigned long long* snd = xchg && send ? K.X.send + (size_t) (K.jk % XSLOTS) * K.X.slot : nullptr;
        if (c.dt == 2) mv16<STG>(K, m, x, y, c);   // f16 products (round 3)
        else if (c.dt) mv2d<STG, 1>(K, m, x, y, c, snd, K.jk);
        else mv2d<STG, 0>(K, m, x, y, c, snd, K.jk);
    }
    // ---- MG_LR (21 Dec): one token and windows of up to WMAX through k_lr: a token's bits do not depend on the window it is in
    struct LrCfg {
        int rl, wpb, ts;
    };
    // the matrix kinds: their column parts are the same for every T (the parts' sums decide the bits), the tiles are free
    enum Kind { QKV, WO, GU, WD, HEAD, D2KVK, D2FCK, KINDS };
    static constexpr int seg[KINDS] = {SG_QKV, SG_O, SG_GU, SG_D, SG_HEAD, SG_D2KV, SG_D2FC};
    // the tiles the table below uses, by window size (building all of them: -DMG_LR_ALL, for tile searches in the engine)
    static constexpr bool lr_used(int T, int key) {
#ifdef MG_LR_ALL
        return true;
#else
        if(T==8)return true;
        if (key == 1204 || key == 1404 || key == 2808) return true;   // f, the drafter's fc, d
        if (key == 1808) return T != 2 && T != 6 && T != 8;           // a
        if (key == 1408) return T <= 3;                               // b
        return key == 2404 && T == 2;                                 // e
#endif
    }
    template <int TT>
    void lr_go(Card& K, const Mat& m, const LrX& lx, float* y, int ldy, LrCfg f, int sg) {
        const int gr = m.rows / 32, bl = cdiv(gr, f.rl * f.wpb), nt = f.wpb * 32;
        const uint4* W = (const uint4*) m.d;
        const dim3 g(bl, sg);
        const size_t segs = (size_t) TT * ldy;
        const int key = f.rl * 1000 + f.wpb * 100 + f.ts;
        if(f.ts==7){
            if(cdiv(m.nb,sg)>7) throw std::runtime_error("oversize single-stage K segment");
#define VL(R,B) case R*1000+B*100+7: k_vlr<TT,R,B,7><<<g,nt,0,K.st>>>(W,m.rows,m.nb,lx.xh,lx.ssn,lx.un,y,ldy,segs);return;
            switch(key){
                VL(1,2) VL(1,4) VL(1,8) VL(2,4)
                default:throw std::runtime_error("unknown verification tile");
            }
#undef VL
        }
        switch (key) {
#define MG_LR_CASE(R, B, S)                                                                                                                  \
    case R * 1000 + B * 100 + S:                                                                                                             \
        if constexpr (lr_used(TT, R * 1000 + B * 100 + S)) k_lr<TT, R, B, S><<<g, nt, 0, K.st>>>(W, m.rows, m.nb, lx.xh, lx.ssn, lx.un, y, ldy, segs); \
        else throw std::runtime_error("mg: this k_lr is not built (MG_LR_ALL)");                                                              \
        break;
            MG_LR_CASE(1, 2, 4) MG_LR_CASE(1, 4, 4) MG_LR_CASE(2, 4, 4) MG_LR_CASE(1, 4, 8) MG_LR_CASE(1, 8, 8) MG_LR_CASE(2, 8, 8)
#undef MG_LR_CASE
            default: throw std::runtime_error("mg: no k_lr<" + std::to_string(f.rl) + ", " + std::to_string(f.wpb) + ", " + std::to_string(f.ts) + ">");
        }
    }
    LrCfg lcfg[KINDS][WMAX + 1];
    void lr_T(Card& K, Kind kd, const Mat& m, const LrX& lx, int T, float* y, int ldy) {
        const LrCfg f = lcfg[kd][T];
        switch (T) {
            case 1: lr_go<1>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 2: lr_go<2>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 3: lr_go<3>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 4: lr_go<4>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 5: lr_go<5>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 6: lr_go<6>(K, m, lx, y, ldy, f, seg[kd]); break;
            case 7: lr_go<7>(K, m, lx, y, ldy, f, seg[kd]); break;
            default: lr_go<8>(K, m, lx, y, ldy, f, seg[kd]); break;
        }
    }
    // y: seg[kd] parts of T rows, T ldy floats apart; x may come in xseg parts itself (T stride apart)
    template <int STG>
    void lr(Card& K, Kind kd, const Mat& m, const float* x, int stride, int T, float* y, int ldy) {
        k_lrprep<STG, NBD, STG ? SG_GU : 1><<<T, 1024, 0, K.st>>>(x, stride, m.nb, K.lx, (size_t) T * stride);
        lr_T(K, kd, m, K.lx, T, y, ldy);
    }
    // a window: T tokens at pos0 .. (embeddings in hemb), every row's logits and argmax. Each token's operations are its own whatever T
    // MG_WATTN=1 (default, 21 Dec): the window's attention by k_wattn. Splits of G tiles of 128 positions: G doubles with the depth of the
    // token itself (at most 112 splits), so tokens on both sides of such a depth go in two launches and keep their own bits
    int wattn = env("MG_WATTN") ? std::atoi(env("MG_WATTN")) : 1;
    static int tiles_of(int pos, int win) {
        const int lo = win > 0 ? std::max(0, pos - win + 1) : 0;
        int G = 1;
        while ((win > 0 ? win / WT + 2 : pos / WT + 1) > 112 * G) G *= 2;
        (void) lo;
        return G;
    }
    void window_attn(Card& K, const Layer& L, int pos0, int T, int win, float scale) {
        for (int a = 0; a < T;) {
            const int G = tiles_of(pos0 + a, win);
            int b = a + 1;
            while (b < T && tiles_of(pos0 + b, win) == G) ++b;
            const int n = b - a, first = pos0 + a, last = pos0 + b - 1, lo = win > 0 ? std::max(0, first - win + 1) : 0;
            const int zb = lo / (G * WT), S = last / (G * WT) - zb + 1;
            const dim3 g4(S, 4), g8(S, 8);
            float* part = K.apart;
            const float* q = K.qkvg + (size_t) a * QKVG;
            if (n == 1) k_wattn<1, 4><<<g4, WT, 0, K.st>>>(q, QKVG, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part);
            else if (n == 2) k_wattn<2, 4><<<g4, WT, 0, K.st>>>(q, QKVG, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part);
            else if (n <= 4) k_wattn<4, 2><<<g8, WT, 0, K.st>>>(q, QKVG, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part);
            else k_wattn<8, 2><<<g8, WT, 0, K.st>>>(q, QKVG, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part);
            k_attn_comb<<<dim3(n, QHC), HD, 0, K.st>>>(part, S, q, QKVG, K.o + (size_t) a * QC, nullptr);
            a = b;
        }
    }
    int xw = env("MG_XW") ? std::atoi(env("MG_XW")) : 2;   // floats a store of the windows' exchange (1: k_join's words)
    void joinp(Card& K, int T, const float* pw, const float* wn) {
        const size_t ss = (size_t) T * N;
        const unsigned k = K.jk++;
        if (xw == 4) k_joinp<4, SG_O><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, K.x, pw, wn, K.lx);
        else if (xw == 2) k_joinp<2, SG_O><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, K.x, pw, wn, K.lx);
        else k_joinp<1, SG_O><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, K.x, pw, wn, K.lx);
    }
    std::function<void(int)> before_window;   // the drafter: the committed rows still waiting into its context before they are overwritten
    int wfrow = 0;                            // the window's features go to rows wfrow .. of Card::wfeat (behind the waiting ones)
    void window(int c, int pos0, int T) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        if (before_window) before_window(c);
        const float scale = 1.f / sqrtf((float) HD);
        CK(cudaMemcpyAsync(K.xa, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_rms_t<<<T, 1024, 0, K.st>>>(K.xa, nullptr, K.x, nullptr, N, EPS);
        k_rms_t<<<T, 1024, 0, K.st>>>(K.x, K.L[0].an, K.xa, nullptr, N, EPS);
        k_lrprep<0><<<T, 1024, 0, K.st>>>(K.xa, N, NBN, K.lx);
        for (int il = 0; il < int(K.L.size()); ++il) {
            Layer& L = K.L[(size_t) il];
            if (K.wfeat)   // the drafter's features (mg_draft.cuh)
                for (int k = 0; k < 5; ++k)
                    if (FEAT_L[k] == il) k_d2_feat<<<cdiv(T * N, 256), 256, 0, K.st>>>(K.x, T, k, K.wfeat + (size_t) wfrow * D2FC, nullptr);
            lr_T(K, QKV, L.qkvg, K.lx, T, K.qkvg, QKVG);   // (its vector: made by the join before)
            k_qkw<<<dim3(QHC + 1, T), HD, 0, K.st>>>(K.qkvg, QKVG, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, (size_t) T * QKVG);
            const int win = L.swa ? M.swa_window : 0, last = pos0 + T - 1;
            if (wattn) {
                window_attn(K, L, pos0, T, win, scale);
            } else {
                const int S = std::max(1, std::min(112, cdiv(last - (win > 0 ? std::max(0, last - win + 1) : 0) + 1, AT)));
                k_attn_part<1, 4><<<dim3(S, T, 4), AT, 0, K.st>>>(K.qkvg, QKVG, T, L.K, L.V, L.cap, pos0, win, S, scale, K.apart, nullptr);
                k_attn_comb<<<dim3(T, QHC), HD, 0, K.st>>>(K.apart, S, K.qkvg, QKVG, K.o, nullptr);
            }
            lr<0>(K, WO, L.o, K.o, QC, T, K.part, N);
            joinp(K, T, L.pa, L.fn);
            lr_T(K, GU, L.gu, K.lx, T, K.gu, 2 * FFC);
            lr<1>(K, WD, L.fd, K.gu, 2 * FFC, T, K.part, N);
            joinp(K, T, L.pf, il + 1 == int(K.L.size()) ? K.onorm : K.L[(size_t) il + 1].an);
        }
        if(!K.out.d){ CK(cudaStreamSynchronize(K.st)); return; }
        lr_T(K, HEAD, K.out, K.lx, T, K.logits, vrows(c));
        k_softcap<<<cdiv(T * vrows(c), 256), 256, 0, K.st>>>(K.logits, T * vrows(c), M.logit_scale, M.softcap);
        k_argmax_t<<<T, 1024, 0, K.st>>>(K.logits, vrows(c), vbase(c), K.am);
        CK(cudaMemcpyAsync(am[c], K.am, 8 * T, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
    }
    int atmode[5][WMAX+1]={};
    static int atbucket(int S){return S<=5?0:S<=9?1:S<=12?2:S<=24?3:4;}

    bool pair_on=false;
    int narrow[8]={};
    void short_test(const int* ids,int pos,const char* file){
        if(!M.tp||!g_il||M.cards[0].L.size()!=NL||pos+8>M.ctx||pos+8>M.swa_window)throw std::runtime_error("bad geometry");
        struct Config{int idx,r,b[4];};
        std::vector<Config> cfg[9];
        int t,rc; Config x;
        FILE* f=fopen(file,"r");
        if(!f)throw std::runtime_error("missing configurations");
        while((rc=fscanf(f,"%d%d%d%d%d%d%d",&t,&x.idx,&x.r,x.b,x.b+1,x.b+2,x.b+3))==7){
            if(t<1||t>8||x.r<0||x.r>7||cfg[t].size()>300)throw std::runtime_error("invalid configuration");
            cfg[t].push_back(x);
        }
        fclose(f);
        int nr=env("MG_ROUNDS")?atoi(env("MG_ROUNDS")):3;
        if(rc!=EOF||nr<1||nr>20)throw std::runtime_error("bad input");
        for(int T:{3,2,4,1,6,7,5,8}){
            auto& opt=cfg[T];const int count=opt.size();
            if(!count)continue;
            auto set=[&](const Config& q){
                flow_ffn=q.b[0];flow_sync=q.b[1];
            };
            const Config base={};
            set(base);
            int ref[8],id[8];
            for(int i=0;i<4;i++)runw(ids,T,pos,ref);
            std::vector<float> ctl[3],tmp;
            auto grab=[&](int c,std::vector<float>& d){
                CK(cudaSetDevice(c));d.resize(size_t(T)*vrows(c));
                CK(cudaMemcpy(d.data(),M.cards[c].logits,d.size()*sizeof(float),cudaMemcpyDeviceToHost));
            };
            for(int c=0;c<3;c++){
                grab(c,ctl[c]);
                for(float v:ctl[c])if(!std::isfinite(v))throw std::runtime_error("nonfinite");
            }
            for(int r=0;r<nr;r++)for(int j=0;j<count;j++){
                auto &v=opt[((r%2?count-1-j:j)+r*17+pos/8)%count];set(v);
                double st=now_s();runw(ids,T,pos,id);double us=(now_s()-st)*1e6;
                bool ok=true;
                for(int c=0;c<3;c++){
                    grab(c,tmp);
                    if(memcmp(ref,id,T*sizeof(int))||memcmp(ctl[c].data(),tmp.data(),tmp.size()*sizeof(float)))ok=false;
                }
                fprintf(stderr,"sw_trial %d %d %d %d %d %.3f\n",pos,T,r,v.idx,int(ok),us);
            }
            set(base);
        }
    }
    void replay_narrow(const int* ids,int pos,const char* file) {
        if(!M.tp || !g_il || M.cards[0].L.size()!=NL || pos+8>M.swa_window ||
           pos+8>M.ctx || pos+8>9*WT)throw std::runtime_error("bad narrow replay geometry");
        std::vector<int> opt[8];
        FILE* fp=std::fopen(file,"r");
        if(!fp)throw std::runtime_error("missing narrow replay file");
        int w,m,rc,entries=0;
        while((rc=std::fscanf(fp,"%d%d",&w,&m))==2) {
            if(w<1 || w>7 || m<0 || m>15 || opt[w].size()>=32) {
                std::fclose(fp);
                throw std::runtime_error("invalid narrow trial");
            }
            opt[w].push_back(m);
            ++entries;
        }
        bool bad=rc!=EOF || std::ferror(fp) || !entries;
        std::fclose(fp);
        int nr=env("MG_NARROW_N")?std::atoi(env("MG_NARROW_N")):5;
        if(bad || nr<1 || nr>20)throw std::runtime_error("invalid narrow sweep");
        for(int T:{4,6,2,7,3,5,1}) {
            const int count=int(opt[T].size()), saved=narrow[T];
            if(!count)continue;
            narrow[T]=0;
            int ref[8],id[8];
            for(int j=0;j<3;++j)runw(ids,T,pos,ref);
            std::vector<float> base[3],tmp;
            auto read=[&](int c,std::vector<float>& data) {
                CK(cudaSetDevice(c));
                data.resize(size_t(T)*vrows(c));
                CK(cudaMemcpy(data.data(),M.cards[c].logits,data.size()*sizeof(float),cudaMemcpyDeviceToHost));
            };
            for(int c=0;c<3;++c) {
                read(c,base[c]);
                for(float x:base[c])if(!std::isfinite(x))throw std::runtime_error("invalid narrow control");
            }
            for(int r=0;r<nr;++r)for(int i=0;i<count;++i) {
                int j=((r%2?count-1-i:i)+r/2)%count;
                narrow[T]=opt[T][j];
                const double start=now_s();
                runw(ids,T,pos,id);
                const double us=(now_s()-start)*1e6;
                for(int c=0;c<3;++c) {
                    read(c,tmp);
                    if(std::memcmp(ref,id,T*sizeof(int)) ||
                       std::memcmp(base[c].data(),tmp.data(),tmp.size()*sizeof(float))) {
                        std::fprintf(stderr,"n_fail pos=%d T=%d mode=%d c=%d\n",pos,T,narrow[T],c);
                        throw std::runtime_error("narrow replay differs");
                    }
                }
                std::fprintf(stderr,"n_pass %d %d %d %d %.3f\n",pos,T,r,narrow[T],us);
            }
            narrow[T]=saved;
        }
    }
    bool short8=false;
    void tp_attn(Card& K, const Layer& L, int pos0, int T, int win, float scale) {
        for (int a = 0; a < T;) {
            const int G = tiles_of(pos0 + a, win);
            int b = a + 1;
            while (b < T && tiles_of(pos0 + b, win) == G) ++b;
            const int n = b - a, first = pos0 + a, last = pos0 + b - 1, lo = win > 0 ? std::max(0, first - win + 1) : 0;
            const int zb = lo / (G * WT), S = last / (G * WT) - zb + 1;
            if(size_t(n)*S*QHC*APART>M.apart_floats()) throw std::runtime_error("attention scratch too small");
            const dim3 g4(S, L.qh/4), g8(S, L.qh/2);
            float* part = K.apart;
            const float* q = K.qkvg + (size_t) a * L.qkvg.rows;
            // No tile crosses a KV group. Each query uses the same
            // 128-position tile boundaries, mask and reduction tree.
            int mode=atmode[atbucket(S)][n];
#define AT(TT,H,PRE) k_wattn<TT,H,false,PRE><<<dim3(S,L.qh/H),WT,0,K.st>>>(q,L.qkvg.rows,0,n,L.K,L.V,L.cap,first,win,zb,G,S,scale,part,0,L.split)
            int stripe=(T==8 && n==8 && G==1 && S<=9 && pos0+T<=M.swa_window)?cfg8.att:0;
#define BAND(TT,H,PRE) k_wattn<TT,H,false,PRE,true><<<dim3(S,L.qh/H,8/TT),WT,0,K.st>>>(q,L.qkvg.rows,0,TT,L.K,L.V,L.cap,first,win,zb,G,S,scale,part,0,L.split)
            // No modulo addressing or left-edge mask in the short-prefix specialization.
            const int nm=(T>=1 && T<=7 && T==n && first>=0 && last<L.cap &&
                          G==1 && zb==0 && S<=9 && (win<=0 || last<win) &&
                          L.qh%4==0 && L.split%4==0)?narrow[T]:0;
            if(short8 && T==8 && n==8 && first>=0 && last<L.cap && G==1 && zb==0 &&
               S<=9 && (win<=0 || last<win) && L.qh%4==0 && L.split%4==0 && !pair_on){
                k_narrow<2,2,false><<<dim3(S,L.qh/2,4),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split);
            }else if(pair_on){
                if(nm<2 || n!=T || n<3 || n>7)throw std::runtime_error("bad pair geometry");
                if(!(n&1))k_narrow<1,2,false,true><<<dim3(S,L.qh/2,n),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split);
                else k_narrow<2,2,false,true><<<dim3(S,L.qh/2,(n+1)/2),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split);
            }else if(nm>=2) {
                switch(nm) {
                    case 2: k_narrow<1,1,false><<<dim3(S,L.qh/1,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 3: k_narrow<1,1,true><<<dim3(S,L.qh/1,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 4: k_narrow<1,2,false><<<dim3(S,L.qh/2,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 5: k_narrow<1,2,true><<<dim3(S,L.qh/2,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 6: k_narrow<2,1,false><<<dim3(S,L.qh/1,(n+1)/2),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 7: k_narrow<2,1,true><<<dim3(S,L.qh/1,(n+1)/2),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 8: k_narrow<1,4,false><<<dim3(S,L.qh/4,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 9: k_narrow<1,4,true><<<dim3(S,L.qh/4,(n+0)/1),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 10: k_narrow<2,2,false><<<dim3(S,L.qh/2,(n+1)/2),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 11: k_narrow<2,2,true><<<dim3(S,L.qh/2,(n+1)/2),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 12: k_narrow<4,1,false><<<dim3(S,L.qh/1,(n+3)/4),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 13: k_narrow<4,1,true><<<dim3(S,L.qh/1,(n+3)/4),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 14: k_narrow<4,2,false><<<dim3(S,L.qh/2,(n+3)/4),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                    case 15: k_narrow<4,2,true><<<dim3(S,L.qh/2,(n+3)/4),WT,0,K.st>>>(q,L.qkvg.rows,n,L.K,L.V,L.cap,first,S,scale,part,L.split); break;
                }
            } else if(stripe==1)BAND(4,1,false);
            else if(stripe==2)BAND(4,1,true);
            else if(stripe==3)BAND(4,2,false);
            else if(stripe==4)BAND(4,2,true);
            else if(stripe==5)BAND(2,2,false);
            else if(stripe==6)BAND(2,2,true);
            else if(stripe==7)BAND(2,4,false);
            else if(stripe==8)BAND(2,4,true);
            else if(stripe==9)AT(8,1,false);
            else if(stripe==10)AT(8,2,false);
            else if(stripe==11)AT(8,2,true);
            else
#undef BAND
            if(mode==1){
                if(n==1)AT(1,4,true);
                else if(n==2)AT(2,2,true);
                else if(n<=4)AT(4,1,false);
                else AT(8,1,false);
            }else if(mode==2){
                if(n==1)AT(1,4,false);
                else if(n==2)AT(2,2,false);
                else if(n<=4)AT(4,1,true);
                else AT(8,1,true);
            }else if(mode==3){
                if(n==1)AT(1,4,true);
                else if(n==2)AT(2,4,false);
                else if(n<=4)AT(4,2,true);
                else AT(8,2,true);
            }else{
            if (n == 1) k_wattn<1, 4><<<g4, WT, 0, K.st>>>(q, L.qkvg.rows, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part,0,L.split);
            else if (n == 2) k_wattn<2, 4><<<g4, WT, 0, K.st>>>(q, L.qkvg.rows, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part,0,L.split);
            else if (n <= 4) k_wattn<4, 2><<<g8, WT, 0, K.st>>>(q, L.qkvg.rows, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part,0,L.split);
            else k_wattn<8, 2><<<g8, WT, 0, K.st>>>(q, L.qkvg.rows, 0, n, L.K, L.V, L.cap, first, win, zb, G, S, scale, part,0,L.split);
            }
#undef AT
            if(nm || (T==8 && cfg8.combine && S<=9))
                tp_comb8<<<dim3(n, L.qh), HD, 0, K.st>>>(part,S,q,L.qkvg.rows,K.o+(size_t)a*L.qh*HD,L.qh*HD,(L.qh+2*L.nk)*HD);
            else tp_comb<<<dim3(n, L.qh), HD, 0, K.st>>>(part, S, q, L.qkvg.rows, K.o + (size_t) a * L.qh*HD, nullptr,L.qh*HD,(L.qh+2*L.nk)*HD);
            a = b;
        }
    }
#include "trace8.cuh"
#include "ffn_run.cuh"
#include "gu_run.cuh"
    void tp_window(int c, int pos0, int T) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        auto& log8=events8[c];
        const bool trace=instrument && T==8 && K.L.size()==NL;
        if(trace)log8.init();
        auto stamp=[&](int i){if(trace)CK(cudaEventRecord(log8.marks[i],K.st));};
        if (before_window) before_window(c);
        const float scale = 1.f / sqrtf((float) HD);
        CK(cudaMemcpyAsync(K.xa, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_rms_t<<<T, 1024, 0, K.st>>>(K.xa, nullptr, K.x, nullptr, N, EPS);
        k_rms_t<<<T, 1024, 0, K.st>>>(K.x, K.L[0].an, K.xa, nullptr, N, EPS);
        k_lrprep<0><<<T, 1024, 0, K.st>>>(K.xa, N, NBN, K.lx);
        for (int il = 0; il < int(K.L.size()); ++il) {
            Layer& L = K.L[(size_t) il];
            if (K.wfeat)   // the drafter's features (mg_draft.cuh)
                for (int k = 0; k < 5; ++k)
                    if (FEAT_L[k] == il) k_d2_feat<<<cdiv(T * N, 256), 256, 0, K.st>>>(K.x, T, k, K.wfeat + (size_t) wfrow * D2FC, nullptr);
            stamp(il*NS+0);
            project_w(K,QKV,L.qkvg,T,K.qkvg,L.swa);   // (its vector: made by the join before)
            stamp(il*NS+1);
            if(pair_on) tp_qk_pair<<<dim3(L.qh + L.nk, T), HD, 0, K.st>>>(K.qkvg, L.qkvg.rows, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, (size_t) T * L.qkvg.rows,L.qh,L.nk);
            else tp_qk<<<dim3(L.qh + L.nk, T), HD, 0, K.st>>>(K.qkvg, L.qkvg.rows, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, (size_t) T * L.qkvg.rows,L.qh,L.nk);
            const int win = L.swa ? M.swa_window : 0;
            stamp(il*NS+2);
            tp_attn(K,L,pos0,T,win,scale);
            stamp(il*NS+3);
            if(T<=4 && (sw_reduce[T]&2) && L.o.nb<=8)
                k_swprep<0,8,1,256><<<T,256,0,K.st>>>(K.o,L.qh*HD,L.o.nb,K.lx,size_t(T)*L.qh*HD);
            else
                k_lrprep<0,NBD,1><<<T,1024,0,K.st>>>(K.o,L.qh*HD,L.o.nb,K.lx,size_t(T)*L.qh*HD);
            stamp(il*NS+4);
            project_w(K,WO,L.o,T,K.part,L.swa);
            stamp(il*NS+5);
            tp_sum(K, T, L.pa, L.fn);
            stamp(il*NS+6);
            gate(K,L,T);
            stamp(il*NS+7);
            ff_act(K,T);
            stamp(il*NS+8);
            project_w(K,WD,L.fd,T,K.part,L.swa);
            stamp(il*NS+9);
            tp_sum(K, T, L.pf, il + 1 == int(K.L.size()) ? K.onorm : K.L[(size_t) il + 1].an);
        }
        if(!K.out.d){ CK(cudaStreamSynchronize(K.st)); return; }
        stamp(NS*NL);
        lr_T(K, HEAD, K.out, K.lx, T, K.logits, vrows(c));
        stamp(NS*NL+1);
        k_softcap<<<cdiv(T * vrows(c), 256), 256, 0, K.st>>>(K.logits, T * vrows(c), M.logit_scale, M.softcap);
        k_argmax_t<<<T, 1024, 0, K.st>>>(K.logits, vrows(c), vbase(c), K.am);
        stamp(NS*NL+2);
        CK(cudaMemcpyAsync(am[c], K.am, 8 * T, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
    }
#include "tp_run.cuh"
    // next[i]: the greedy token after toks[i]
    void runw(const int* toks, int T, int pos0, int* next, std::FILE* flog = nullptr) {
        if (T < 1 || T > WMAX) throw std::runtime_error("mg: a window of " + std::to_string(T) + " tokens");
        if (pos0 + T > M.ctx) throw std::runtime_error("mg: the context (" + std::to_string(M.ctx) + ") is full");
        set_emb(toks, T, pos0);
        const bool track=T==8 && trace_limit>0 && probes<trace_limit && M.cards[0].L.size()==NL;
        if(track)instrument=(probes%2==1);
        double started=track?now_s():0;
        if(!env("MG_SWEEP")){
            flow_ffn=(flow_mask&2)?flow_modes.ffn[T]:0;
            flow_sync=(flow_mask&4)?flow_modes.sync[T]:0;
        }
        all3([&](int c){tp_window(c,pos0,T);});
        if(track){
            double us=(now_s()-started)*1e6;
            fprintf(stderr,"wall8 %d %d %d %d %.3f\n",probes,pos0,current8,int(instrument),us);
            if(instrument)report8(probes,pos0,us);
            instrument=false;++probes;
        }
        for (int t = 0; t < T; ++t) {
            next[t]=argmax(t);
        }
        for (int t = 0; flog && t < T; ++t) {
            for (int c = 0; c < VR; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(hlog + (size_t) vbase(c), M.cards[c].logits + (size_t) vrows(c) * t, (size_t) vrows(c) * 4, cudaMemcpyDeviceToHost));
            }
            std::fwrite(hlog, 4, VOCAB, flog);
        }
    }
    // attention of T tokens at pos0 .. (their q | k | v | gate in K.qkvg) on layer L -> K.o (T == 1) or K.o16. One token: splits of 128
    // positions (up to 112 splits); with graphs (MG_GRAPH=1) always 112
    // splits (graphs: the grid cannot follow the position); a split takes 128 positions up to 14,336 (the 128-position splits of
    // before, the rest empty: they leave at once and the join skips them, so the same bits), then span / 112
    void attention(Card& K, const Layer& L, int pos0, int T, const int* dtok) {
        const float scale = 1.f / sqrtf((float) HD);
        const int window = L.swa ? M.swa_window : 0;
        const int lo = window > 0 ? std::max(0, pos0 - window + 1) : 0, span = pos0 + T - lo;
        if (T == 1) {
            const int S = graphs ? 112 : std::max(1, std::min(112, cdiv(span, AT)));
            if (ahg == 4) k_attn_part<1, 4><<<dim3(S, 1, 4), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            else if (ahg == 2) k_attn_part<1, 2><<<dim3(S, 1, 2), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            else k_attn_part<1><<<dim3(S, 1), AT, 0, K.st>>>(K.qkvg, QKVG, 1, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, dtok);
            k_attn_comb<<<dim3(1, QHC), HD, 0, K.st>>>(K.apart, S, K.qkvg, QKVG, K.o, nullptr);
        } else {
            if (fa) {   // MG_FA (default 3): the FlashAttention-style f16 kernels, gate included
                fa_launch(fa, K.qkvg, QKVG, T, L.K, L.V, L.cap, pos0, window, scale, K.o16, K.st);
                return;
            }
            const int G = cdiv(T, 2);
            int S = std::max(1, std::min(cdiv(112, G), cdiv(span, 256)));
            while ((size_t) T * S * QHC * APART > M.apart_floats()) --S;
            k_attn_part<2><<<dim3(S, G), AT, 0, K.st>>>(K.qkvg, QKVG, T, L.K, L.V, L.cap, pos0, window, S, scale, K.apart, nullptr);
            k_attn_comb<<<dim3(T, QHC), HD, 0, K.st>>>(K.apart, S, K.qkvg, QKVG, nullptr, K.o16);
        }
    }
    // reading's exchange (MG_XDMA=1, default, 20 Dec): the partials (f32) go to the other card's dinbox by a copy engine, the stream
    // waits on the other card's event, k_join_dma adds them as k_join does (the same bits). The host threads meet once an exchange
    // (rec) so that each waits on the other's event of this exchange, not an older one. Two slots, as k_join's inbox.
    // W (the product making the partials) with MG_XSPLIT=H > 1 (default 2): the product runs in H parts of the chunk's tokens and each
    // part's copy (second stream st2) overlaps the next part's product; the same products, the same bits (default 4)
    int xdma = env("MG_XDMA") ? std::atoi(env("MG_XDMA")) : 1;
    int xsplit = env("MG_XSPLIT") ? std::max(1, std::min(4, std::atoi(env("MG_XSPLIT")))) : 4;   // 20 Dec: 1 314, 2 322, 4 326 tok/s
    std::atomic<unsigned> rec[REF_RANKS] = {};
    void xjoin_dma(Card& K, int c, int T, const float* pw, const float* wn, float* xa, __half* xa16, const Mat* W = nullptr,
                   const __half* X = nullptr, float* xres = nullptr) {   // xres: the residual rows (K.x)
        if (!xres) xres = K.x;
        Card& O = M.cards[1 - c];
        const unsigned k = K.jk++;
        const size_t off = (size_t) (k % XSLOTS) * M.tmax * N;
        const int H = W ? std::min(xsplit, cdiv(T, 64)) : 1;
        if (H > 1) {
            const int part = cdiv(cdiv(T, 64), H) * 64, ldx = W->nb * QK;
            int h = 0;
            for (int a = 0; a < T; a += part, ++h) {
                const int b = std::min(T, a + part);
                gemm_q4k(W->d, W->rows, W->nb, X + (size_t) a * ldx, b - a, K.part + (size_t) a * N, N, K.st);
                CK(cudaEventRecord(K.evg[h], K.st));
                CK(cudaStreamWaitEvent(K.st2, K.evg[h], 0));
                CK(cudaMemcpyPeerAsync(O.dinbox + off + (size_t) a * N, 1 - c, K.part + (size_t) a * N, c, (size_t) (b - a) * N * 4, K.st2));
            }
            CK(cudaEventRecord(K.evx[k % XSLOTS], K.st2));
            CK(cudaStreamWaitEvent(K.st, K.evx[k % XSLOTS], 0));   // this card's copies done before part is written again
        } else {
            if (W) gemm_q4k(W->d, W->rows, W->nb, X, T, K.part, N, K.st);
            CK(cudaMemcpyPeerAsync(O.dinbox + off, 1 - c, K.part, c, (size_t) T * N * 4, K.st));
            CK(cudaEventRecord(K.evx[k % XSLOTS], K.st));
        }
        rec[c].store(k + 1, std::memory_order_release);
        while (rec[1 - c].load(std::memory_order_acquire) < k + 1) std::this_thread::yield();
        CK(cudaStreamWaitEvent(K.st, O.evx[k % XSLOTS], 0));
        k_join_dma<<<T, 1024, 0, K.st>>>(K.part, K.dinbox + off, c, xres, pw, wn, xa, xa16);
    }
    // the chunk's T tokens at pos0 .. on card c (embeddings in hemb) into the card's stream: T == 1 the mat-vec path, else the products
    // (f16 tokens). Leaves xa (f32) = rms(x) output_norm of every token, and the last token's logits and argmax. dtok (one token): the
    // position and the first exchange's count come from the card (K.dtok), so the same launches serve every token (graphs)
    // need (22 Dec): the first token of the chunk whose output anybody looks at (T: none, a chunk before the last). The last layer then makes K
    // and V for all of them and the rest (query, gate, Wo, the FFN: 98 % of the layer) only for those
    bool lastkv = !(env("MG_LASTKV") && std::atoi(env("MG_LASTKV")) == 0);
    void last_layer(Card& K, int c, Layer& L, int pos0, int T, int need) {
        const int win = L.swa ? M.swa_window : 0, il = NL - 1;
        gemm_q4k(L.qkvg.d + (size_t) QC * L.qkvg.nb * QB, 2 * HD, L.qkvg.nb, K.xa16, T, K.qkvg + QC, QKVG, K.st);   // (IL32: whole groups of 32 rows)
        k_qk<<<dim3(1, T), HD, 0, K.st>>>(K.qkvg, QKVG, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, nullptr, QHC);
        const int n = T - need;
        if (n <= 0) return;
        const __half* X = K.xa16 + (size_t) need * N;
        float* x = K.x + (size_t) need * N;
        gemm_q4k(L.qkvg.d, L.qkvg.rows, L.qkvg.nb, X, n, K.qkvg, QKVG, K.st);
        k_qk<<<dim3(QHC + 1, n), HD, 0, K.st>>>(K.qkvg, QKVG, L.qn, L.kn, pos0 + need, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, nullptr);
        fa_launch(fa, K.qkvg, QKVG, n, L.K, L.V, L.cap, pos0 + need, win, 1.f / sqrtf((float) HD), K.o16, K.st);
        xjoin_dma(K, c, n, L.pa, L.fn, nullptr, K.xa16, &L.o, K.o16, x);
        gemm_q4k(L.gu.d, L.gu.rows, L.gu.nb, K.xa16, n, K.gu, 2 * FFC, K.st);
        k_swiglu16<<<cdiv(n * FFC, 256), 256, 0, K.st>>>(K.gu, K.h16, n);
        xjoin_dma(K, c, n, L.pf, K.onorm, K.xa + (size_t) need * N, nullptr, &L.fd, K.h16, x);
        (void) il;
    }
    // reading in two halves (22 Dec, MG_HALVES=1): tokens [0, h) and [h, T) on two streams, a layer each in turn. While one half's partials
    // travel to the other card, the other half computes, and two halves' products fill the card together (a product of 128-token tiles
    // seldom ends on all 56 SMs at once). The second half's attention waits for the first's K and V of the layer. The same operations a
    // token as in one piece, so the same bits
    int halves = env("MG_HALVES") ? std::atoi(env("MG_HALVES")) : 1;
    std::atomic<unsigned> hrec[REF_RANKS][2] = {};
    void half_join(Card& K, int c, int s, int t0, int n, const Mat& W, const __half* X, const float* pw, const float* wn) {
        Card& O = M.cards[1 - c];
        const unsigned k = K.hj[s]++;
        const size_t row = (size_t) t0 * N, off = (size_t) (k % XSLOTS) * M.tmax * N + row;
        cudaStream_t st = K.hs[s], cp = K.hc[s];
        gemm_q4k(W.d, W.rows, W.nb, X, n, K.part + row, N, st);
        CK(cudaEventRecord(K.hp[s], st));
        CK(cudaStreamWaitEvent(cp, K.hp[s], 0));
        CK(cudaMemcpyPeerAsync(O.dinbox + off, 1 - c, K.part + row, c, (size_t) n * N * 4, cp));
        CK(cudaEventRecord(K.hx[s][k % XSLOTS], cp));
        CK(cudaStreamWaitEvent(st, K.hx[s][k % XSLOTS], 0));   // this card's copy is done before part is written again
        hrec[c][s].store(k + 1, std::memory_order_release);
        while (hrec[1 - c][s].load(std::memory_order_acquire) < k + 1) std::this_thread::yield();
        CK(cudaStreamWaitEvent(st, O.hx[s][k % XSLOTS], 0));
        k_join_dma<<<n, 1024, 0, st>>>(K.part + row, K.dinbox + off, c, K.x + row, pw, wn, nullptr, K.xa16 + row);
    }
    void enqueue_halves(int c, int pos0, int T, int need) {
        Card& K = M.cards[c];
        const int h = cdiv(T, 256) * 128, at[2] = {0, h}, cnt[2] = {h, T - h};
        const float scale = 1.f / sqrtf((float) HD);
        CK(cudaMemcpyAsync(K.xa, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_rms_t<<<T, 1024, 0, K.st>>>(K.xa, nullptr, K.x, nullptr, N, EPS);
        k_rms_t<<<T, 1024, 0, K.st>>>(K.x, K.L[0].an, nullptr, K.xa16, N, EPS);
        CK(cudaEventRecord(K.hk[1], K.st));
        CK(cudaStreamWaitEvent(K.hs[1], K.hk[1], 0));
        for (int il = 0; il + 1 < NL; ++il) {
            Layer& L = K.L[(size_t) il];
            const int win = L.swa ? M.swa_window : 0;
            for (int s = 0; s < 2; ++s) {
                const int t0 = at[s], n = cnt[s];
                cudaStream_t st = K.hs[s];
                float *x = K.x + (size_t) t0 * N, *qk = K.qkvg + (size_t) t0 * QKVG;
                __half *xh = K.xa16 + (size_t) t0 * N, *o = K.o16 + (size_t) t0 * QC;
                if (K.rfeat)
                    for (int k = 0; k < 5; ++k)
                        if (FEAT_L[k] == il) k_d2_feat<<<cdiv(n * N, 256), 256, 0, st>>>(x, n, k, nullptr, K.rfeat + (size_t) t0 * 5 * N);
                gemm_q4k(L.qkvg.d, L.qkvg.rows, L.qkvg.nb, xh, n, qk, QKVG, st);
                k_qk<<<dim3(QHC + 1, n), HD, 0, st>>>(qk, QKVG, L.qn, L.kn, pos0 + t0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, nullptr);
                if (s == 0) CK(cudaEventRecord(K.hk[0], st));
                else CK(cudaStreamWaitEvent(st, K.hk[0], 0));
                fa_launch(fa, qk, QKVG, n, L.K, L.V, L.cap, pos0 + t0, win, scale, o, st);
                half_join(K, c, s, t0, n, L.o, o, L.pa, L.fn);
            }
            for (int s = 0; s < 2; ++s) {
                const int t0 = at[s], n = cnt[s];
                float* gu = K.gu + (size_t) t0 * 2 * FFC;
                __half* h16 = K.h16 + (size_t) t0 * FFC;
                gemm_q4k(L.gu.d, L.gu.rows, L.gu.nb, K.xa16 + (size_t) t0 * N, n, gu, 2 * FFC, K.hs[s]);
                k_swiglu16<<<cdiv(n * FFC, 256), 256, 0, K.hs[s]>>>(gu, h16, n);
                half_join(K, c, s, t0, n, L.fd, h16, L.pf, K.L[(size_t) il + 1].an);
            }
        }
        CK(cudaEventRecord(K.hk[1], K.hs[1]));
        CK(cudaStreamWaitEvent(K.st, K.hk[1], 0));
        last_layer(K, c, K.L[NL - 1], pos0, T, need);
        if (need < T) head(K, T - 1, false);
    }
    void enqueue(int c, int pos0, int T, const int* dtok, int need = -1) {
        if (M.cards[c].out.d && halves && T >= 512 && g_il && xdma && fa && lastkv && !hfeat) {
            enqueue_halves(c, pos0, T, need < 0 ? T - 1 : need);
            return;
        }
        Card& K = M.cards[c];
        const bool one = T == 1;
        CK(cudaMemcpyAsync(K.xa, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_rms_t<<<T, 1024, 0, K.st>>>(K.xa, nullptr, K.x, nullptr, N, EPS);
        k_rms_t<<<T, 1024, 0, K.st>>>(K.x, K.L[0].an, one ? K.xa : nullptr, one ? nullptr : K.xa16, N, EPS);
        for (int il = 0; il < int(K.L.size()); ++il) {
            Layer& L = K.L[(size_t) il];
            const bool lastl = il + 1 == int(K.L.size());
            if (K.rfeat)
                for (int k = 0; k < 5; ++k)
                    if (FEAT_L[k] == il) k_d2_feat<<<cdiv(T * N, 256), 256, 0, K.st>>>(K.x, T, k, nullptr, K.rfeat);
            if (hfeat && c == 0)   // --feat (21 Dec): the inputs of layers 2, 14, 26, 38, 50 (the DFlash 2 drafter's features)
                for (int k = 0; k < 5; ++k)
                    if (FEAT_L[k] == il) CK(cudaMemcpyAsync(hfeat + (size_t) k * T * N, K.x, (size_t) T * N * 4, cudaMemcpyDeviceToHost, K.st));
            if (K.out.d && lastl && !one && xdma && g_il && fa && lastkv) {
                last_layer(K, c, L, pos0, T, need < 0 ? T - 1 : need);
                break;
            }
            if (one) mv2<0>(K, L.qkvg, K.xa, K.qkvg, cq);
            else gemm_q4k(L.qkvg.d, L.qkvg.rows, L.qkvg.nb, K.xa16, T, K.qkvg, QKVG, K.st);
            k_qk<<<dim3(QHC + 1, T), HD, 0, K.st>>>(K.qkvg, QKVG, L.qn, L.kn, pos0, L.swa ? 1 : 0, M.rope_base, L.K, L.V, L.cap, dtok);
            attention(K, L, pos0, T, dtok);
            if (!one && xdma) {
                xjoin_dma(K, c, T, L.pa, L.fn, nullptr, K.xa16, &L.o, K.o16);
            } else {
                if (one) mv2<0>(K, L.o, K.o, K.part, co, true);
                else gemm_q4k(L.o.d, L.o.rows, L.o.nb, K.o16, T, K.part, N, K.st);
                k_join<<<T, 1024, 0, K.st>>>(K.part, K.X, dtok ? 0u : K.jk++, c, K.x, L.pa, L.fn, one ? K.xa : nullptr, one ? nullptr : K.xa16,
                                             one && send, dtok, 2u * il);
            }
            if (one) {
                mv2<0>(K, L.gu, K.xa, K.gu, cg);
                mv2<1>(K, L.fd, K.gu, K.part, cd, true);
            } else {
                gemm_q4k(L.gu.d, L.gu.rows, L.gu.nb, K.xa16, T, K.gu, 2 * FFC, K.st);
                k_swiglu16<<<cdiv(T * FFC, 256), 256, 0, K.st>>>(K.gu, K.h16, T);
                if (!xdma) gemm_q4k(L.fd.d, L.fd.rows, L.fd.nb, K.h16, T, K.part, N, K.st);
            }
            const float* wn = lastl ? K.onorm : K.L[(size_t) il + 1].an;
            if (!one && xdma) xjoin_dma(K, c, T, L.pf, wn, lastl ? K.xa : nullptr, lastl ? nullptr : K.xa16, &L.fd, K.h16);
            else k_join<<<T, 1024, 0, K.st>>>(K.part, K.X, dtok ? 0u : K.jk++, c, K.x, L.pf, wn, (one || lastl) ? K.xa : nullptr,
                                              (one || lastl) ? nullptr : K.xa16, one && send, dtok, 2u * il + 1);
        }
        if (need < T) head(K, T - 1, false);
    }
    // MG_GRAPH=1: one token = one CUDA graph a card (captured at the first); off: no gain measured (20 Dec: 44.79 vs 44.74 tok/s)
    int graphs = env("MG_GRAPH") ? std::atoi(env("MG_GRAPH")) : 0;
    int ahg = env("MG_AHG") ? std::atoi(env("MG_AHG")) : 4;   // writing's attention: the 16 heads in 1, 2 or 4 groups of blocks (20 Dec evening, the same bits)
    int fa = env("MG_FA") ? std::atoi(env("MG_FA")) : 3;   // reading's attention: 3 k_fa2 (fa_launch, 22 Dec), 1 k_fa (f16, 20 Dec), 0 k_attn_part<2> + k_attn_comb (f32)
    void forward(int c, int pos0, int T, int need = -1) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        if (T == 1 && !send) {
            K.htok[0] = pos0, K.htok[1] = (int) K.jk;
            if (graphs && K.g1) {
                CK(cudaGraphLaunch(K.g1, K.st));
            } else {
                if (graphs) CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
                CK(cudaMemcpyAsync(K.dtok, K.htok, 8, cudaMemcpyHostToDevice, K.st));
                enqueue(c, pos0, 1, K.dtok);
                if (graphs) {
                    cudaGraph_t g;
                    CK(cudaStreamEndCapture(K.st, &g));
                    CK(cudaGraphInstantiate(&K.g1, g, 0));
                    CK(cudaGraphDestroy(g));
                    CK(cudaGraphLaunch(K.g1, K.st));
                }
            }
            K.jk += 2 * NL;
        } else {
            enqueue(c, pos0, T, nullptr, need);
        }
        CK(cudaStreamSynchronize(K.st));
    }
    // the logits of token t of the chunk (its xa row): softcap, argmax; dump: all shards into hlog
    void head(Card& K, int t, bool dump) {
        const int c=K.c;
        if (g_il) lr<0>(K, HEAD, K.out, K.xa + (size_t) t * N, N, 1, K.logits, vrows(c));
        else mv2<0>(K, K.out, K.xa + (size_t) t * N, K.logits, ch);
        k_softcap<<<(vrows(c) + 255) / 256, 256, 0, K.st>>>(K.logits, vrows(c), M.logit_scale, M.softcap);
        k_argmax<<<1, 1024, 0, K.st>>>(K.logits, vrows(c), vbase(c), K.am);
        CK(cudaMemcpyAsync(am[K.c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
        if (dump) CK(cudaMemcpyAsync(hlog + (size_t) vbase(c), K.logits, (size_t) vrows(c) * 4, cudaMemcpyDeviceToHost, K.st));
    }
    // --nll: the chunk's T tokens (their outputs in xa, from run with dump_lo 0): how well each predicts the text's own next one. 3 floats a
    // token: -log p of it, the top token, itself (as engine-m5n's M5N_NLL; ../engine-m5n/tools/nll.py reads both)
    void nll(const int* next, int T, std::FILE* f) {
        std::vector<float> r[VR];
        for (int c = 0; c < VR; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            r[c].resize((size_t) T * 4);
            for (int t = 0; t < T; t += WMAX) {
                const int n = std::min(WMAX, T - t);
                lr<0>(K, HEAD, K.out, K.xa + (size_t) t * N, N, n, K.logits, vrows(c));
                k_softcap<<<cdiv(n * vrows(c), 256), 256, 0, K.st>>>(K.logits, n * vrows(c), M.logit_scale, M.softcap);
                CK(cudaMemcpyAsync(K.dtok, next + t, (size_t) n * 4, cudaMemcpyHostToDevice, K.st));
                k_nll<<<n, 256, 0, K.st>>>(K.logits, vrows(c), vbase(c), K.dtok, K.am);
                CK(cudaMemcpyAsync(r[c].data() + (size_t) t * 4, K.am, (size_t) n * 16, cudaMemcpyDeviceToHost, K.st));
            }
        }
        for (int c = 0; c < VR; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
        for (int t = 0; t < T; ++t) {
            const float *a = &r[0][(size_t) t * 4], *b = &r[1][(size_t) t * 4];
            const float* d=&r[2][size_t(t)*4];
            const float* top=a[1]>=b[1]?a:b;
            if(d[1]>top[1]) top=d;
            const float o[3] = {float(std::log(double(a[0])+b[0]+d[0])+20.-std::max({a[3],b[3],d[3]})), top[2],float(next[t])};
            std::fwrite(o, 4, 3, f);
        }
    }
    int argmax(int t=0) const {
        int r=0, id;
        for(int c=1;c<VR;c++) if(am[c][2*t]>am[r][2*t]) r=c;
        std::memcpy(&id,&am[r][2*t+1],4);
        return id;
    }
    // T tokens at pos0 .. through all ranks; returns the argmax after the last. flog: the logits of tokens dump_lo .. T - 1 appended
    int run(const int* toks, int T, int pos0, int dump_lo = -1, std::FILE* flog = nullptr, bool final = true) {   // final false: a chunk before the last, returns -1
        if (T < 1 || T > M.tmax) throw std::runtime_error("mg: a chunk of " + std::to_string(T) + " tokens");
        if (pos0 + T > M.ctx) throw std::runtime_error("mg: the context (" + std::to_string(M.ctx) + ") is full");
        if (g_il && T == 1) {
            int nx;
            runw(toks, 1, pos0, &nx, dump_lo >= 0 ? flog : nullptr);
            return nx;
        }
        set_emb(toks, T, pos0);
        const int need = dump_lo >= 0 ? std::max(0, dump_lo) : final ? T - 1 : T;
        all3([&](int c){tp_prefill(c,pos0,T,need);});
        if (need >= T) return -1;
        if (!flog && dump_lo >= 0) return -1;   // (--nll)
        const int next = argmax();
        if (flog && dump_lo >= 0)
            for (int t = std::max(0, dump_lo); t < T; ++t) {
                for (int c = 0; c < VR; ++c) {
                    CK(cudaSetDevice(c));
                    head(M.cards[c], t, true);
                }
                for (int c = 0; c < VR; ++c) {
                    CK(cudaSetDevice(c));
                    CK(cudaStreamSynchronize(M.cards[c].st));
                }
                std::fwrite(hlog, 4, VOCAB, flog);
            }
        return next;
    }
};

// the model's numbers from the GGUF, all ranks loaded, the exchange set up
static void load_all(Model& M) {
    if(!M.tp || !g_il) throw std::runtime_error("TP3 requires three ranks and IL32");
    const double t0 = now_s();
    if (M.g.has("muse-glimmer.rope.freq_base")) M.rope_base = (float) M.g.f("muse-glimmer.rope.freq_base");
    if (M.g.has("muse-glimmer.logit_scale")) M.logit_scale = (float) M.g.f("muse-glimmer.logit_scale");
    if (M.g.has("muse-glimmer.final_logit_softcapping")) M.softcap = (float) M.g.f("muse-glimmer.final_logit_softcapping");
    if (M.g.has("muse-glimmer.attention.sliding_window")) M.swa_window = (int) M.g.i("muse-glimmer.attention.sliding_window");
    M.embd = M.g.t("token_embd.weight").data;
    if (!std::getenv("MG_EMB_RAM") || std::atoi(std::getenv("MG_EMB_RAM")) != 0) {   // 20 Dec evening: the token table (Q4_K, ~0.58 GB) out of the
        // mapping once, so a new token's row is no page fault on the model file between two tokens; MG_EMB_RAM=0: the mapping
        static std::vector<uint8_t> emb_ram;
        const size_t nb = (size_t) VOCAB * NBN * QB;
        emb_ram.assign(M.embd, M.embd + nb);
        M.embd = emb_ram.data();
    }
    std::vector<std::thread> th;
    for (int c = 0; c < TP_RANKS; ++c) th.emplace_back([&, c]() { load_card(M, c); });
    for (auto& t : th) t.join();
    // TP3 target and drafter have an ordered, shared three-rank exchange.
    tp_setup(M);
    for (int c = 0; c < TP_RANKS; ++c) std::fprintf(stderr, "mg: card %d: %.2f GiB\n", c, M.cards[c].vram / 1073741824.0);
    std::fprintf(stderr, "mg: loaded in %.1f s (context %d, chunk %d, window %d, rope base %.0f, logit scale %.4f, softcap %.1f)\n",
                 now_s() - t0, M.ctx, M.tmax, M.swa_window, M.rope_base, M.logit_scale, M.softcap);
}

// The first pass has one exact top-16 per 2048 logit tile. Preserve the
// lower-id tie rule including signed zero. Fetch values from raw logits.
using DK=unsigned long long;
constexpr int DMAX=64;
__global__ void __launch_bounds__(1024) dtop(const float* x,int cols,int base,DK* scratch,float* scores,int* ids,int count){
    __shared__ DK buf[768];
    int tid=threadIdx.x,l=tid&31,w=tid>>5,row=blockIdx.y;
    bool final=scores!=nullptr;
    auto read=[&](int i)->DK{
        if(final)return i<count*16?scratch[row*count*16+i]:0ull;
        if(i>=cols)return 0ull;
        float v=x[size_t(row)*cols+i];
        return isnan(v)?0ull:(DK(ord_key(v==0.f?0.f:v))<<32)|DK(~unsigned(i+base));
    };
    int first=blockIdx.x*2048+tid;
    DK a=read(first),b=read(first+1024);
#pragma unroll
    for(int sz=2;sz<=32;sz*=2){
#pragma unroll
        for(int j=sz/2;j;j/=2){
            bool high=(!(l&sz))!=bool(l&j);
            DK p=__shfl_xor_sync(~0u,a,j),q=__shfl_xor_sync(~0u,b,j);
            a=high?tk64max(a,p):tk64min(a,p); b=high?tk64min(b,q):tk64max(b,q);
        }
    }
    tk64_merge(a,b,l);
    if(l<16)buf[w*16+l]=a;
#pragma unroll 1
    for(int level=0;level<5;level++){
        __syncthreads();
        if(tid<(256>>level)){
            int lane=tid&15, i=(tid>>4)*32+((level&1)?512:0);
            DK v=tk64max(buf[i+lane],buf[i+31-lane]);
#pragma unroll
            for(int j=8;j;j/=2){
                DK z=__shfl_xor_sync(level==4?65535u:~0u,v,j,16);
                v=(lane&j)?tk64min(v,z):tk64max(v,z);
            }
            if(level<4)buf[((level&1)?0:512)+tid]=v;
            else if(!final)scratch[(row*count+blockIdx.x)*16+tid]=v;
            else {
                int id=int(~unsigned(v));
                ids[row*16+tid]=id;
                scores[row*16+tid]=v?x[size_t(row)*cols+id-base]:-INFINITY;
            }
        }
    }
}

#include "mg_draft.cuh"
#include "mg_park.cuh"

// ------------------------------------------------------------------ serving (20 Dec): q4e's line protocol (q4e_serve.hpp)
// A new prompt goes on from the longest prefix it shares with the conversation: the global layers keep every
// position, and the window layers' ring (window + chunk rows) still holds positions p - window .. p - 1 when nothing was
// written more than chunk rows past p (a chat's next turn); further, from a snapshot (mg_park.cuh), or read again from 0.
struct MgServe : q4e::ServeEngine {
    Model& M;
    Engine& E;
    std::vector<int> toks;
    std::vector<float> hl;
    Drafter* dr = nullptr;
    Parker pk;
    std::vector<Snap> snaps;   // the rings at the ends of this conversation's last prompts
    int hi = 0;                // one past the last position written to the window layers' rings (22 Dec): going back to p keeps toks up to p, but
                               // the rows written past it stay written, so what the rings still hold follows from hi, not from toks.size()
    static int common(const std::vector<int>& a, const int* b, int n) {
        int k = 0;
        while (k < (int) a.size() && k < n && a[(size_t) k] == b[k]) ++k;
        return k;
    }
    // a request's ids: the conversation in RAM that shares more with them comes onto the cards; one that the request would write over goes
    // to RAM first (mg_park.cuh)
    void batch_adopt(const int* ids, int n) override {
        if (pk.budget == 0 || !g_il) return;
        const int here = snaps.empty() ? 0 : snaps.back().pos;   // what can go to RAM (a read that was cancelled leaves toks short of its prompt)
        const int same = common(toks, ids, n - 1);
        int b = -1, bs = same + 255;
        for (int i = 0; i < (int) pk.parked.size(); ++i) {
            const int s = common(pk.parked[(size_t) i].toks, ids, n - 1);
            if (s > bs) b = i, bs = s;
        }
        if (here >= 1024 && same < here / 2) {
            if (b >= 0) pk.parked[(size_t) b].used = ++pk.clock_;
            const std::vector<int> want = b >= 0 ? pk.parked[(size_t) b].toks : std::vector<int>();
            pk.park(toks, here, snaps);
            if (b >= 0) {   // (parking may have dropped or moved it)
                b = -1;
                for (int i = 0; i < (int) pk.parked.size(); ++i)
                    if (pk.parked[(size_t) i].toks == want) b = i;
            }
        }
        if (b < 0) return;
        const double t0 = now_s();
        Conv v = std::move(pk.parked[(size_t) b]);
        pk.parked.erase(pk.parked.begin() + b);
        for (auto& s : snaps) pk.drop(s);
        pk.global_kv(v, v.nprompt, false);
        toks = std::move(v.toks), snaps = std::move(v.snaps), nprompt = 0;
        for (int c = 0; c < TP_RANKS; ++c) pk.pool.put(v.kv[c]);
        pk.restore(snaps.back()), hi = snaps.back().hi;
        std::fprintf(stderr, "mg serve: a conversation of %d tokens back from RAM in %.0f ms (%d shared)\n", (int) toks.size(), (now_s() - t0) * 1e3, bs);
    }
    MgServe(Model& m, Engine& e, Drafter* d = nullptr) : M(m), E(e), hl((size_t) VOCAB), dr(d), pk(m, d) {}
    int vocab() const override { return VOCAB; }
    int image_pad() const override { return 202047; }   // < |reserved_special_token_2047|>: never emitted for text; GENI runs of it are picture cells
    int image_width() const override { return N; }
    void set_images(const std::vector<q4e::Image>& images) override { E.imgs = images; }
    int max_context() const override { return M.ctx; }
    bool is_eos(int t) const override { return t == 200001 || t == 200008; }   // <|end_of_text|>, <|eot|> (not <|eom|>: a message's end)
    int max_window() const override { return g_il ? WMAX : 1; }
    const std::vector<int>& tokens() const override { return toks; }
    std::string info() const override { return "model=muse-glimmer-1.5 engine_build=mg"; }
    int nprompt = 0;
    // MG_LOG_TOKS=FILE (21 Dec, for the drafter's offline judge): every conversation as int32 n_prompt, n, ids
    void log_toks() {
        static const char* f = env("MG_LOG_TOKS");
        if (!f || toks.empty() || nprompt <= 0) return;
        if (std::FILE* o = std::fopen(f, "ab")) {
            const int h[2] = {nprompt, (int) toks.size()};
            std::fwrite(h, 4, 2, o), std::fwrite(toks.data(), 4, toks.size(), o), std::fclose(o);
        }
        nprompt = 0;
    }
#include "boundary.inc"
#include "idle7.inc"
    int rewind(int p) override {
        log_toks();
        const int L = (int) toks.size();
        if (p >= L) return L;
        const int cap = std::min(M.ctx, M.swa_window + M.tmax);
        const int slack = cap - M.swa_window;
        int kept = (cap >= M.ctx || hi - p <= slack) ? p : 0;
        if (kept < p || (kept == 0 && p > 0)) {   // the rings have moved on: a prompt's snapshot
            int b = -1;
            for (int i = 0; i < (int) snaps.size(); ++i) {
                const int s = snaps[(size_t) i].pos, k = s >= p ? (snaps[(size_t) i].hi - p <= slack ? p : 0) : s;
                if (k > kept) b = i, kept = k;
            }
            if (b >= 0) pk.restore(snaps[(size_t) b]), hi = snaps[(size_t) b].hi;
        }
        if (kept == 0) hi = 0;
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos > kept) pk.drop(snaps[i]), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        toks.resize((size_t) kept);
        if (dr) dr->rewound(kept);
        std::fprintf(stderr, "mg serve: back to position %d (asked %d of %d)\n", kept, p, L);
        return kept;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        ReadPower::Hold power_hold(n);   // MG_READ_POWER: the higher limit while a long read runs (q4e's)
        int next = -1;
        for (int i = 0; i < n;) {
            const int pos = (int) toks.size(), T = g_il && n - i <= short_read ? std::min(WMAX, n - i) : std::min(M.tmax, n - i);
            if (pos + T > M.ctx) throw std::runtime_error("the prompt is longer than the context");
            const int end = pos + n - i;
            row0 = 0;
            hi = std::max(hi, pos + T);
            if (g_il && n - i <= short_read) {   // a short rest (a chat's next turn): windows, 40 ms for 8 tokens; the chunk path takes 100 and more
                int nx[WMAX];
                if (dr) dr->before(pos, T);
                E.runw(ids + i, T, pos, nx);
                next = nx[T - 1], row0 = T - 1;
                if (dr) dr->after(), dr->wrote(pos, T);
            } else {
                next = E.run(ids + i, T, pos, -1, nullptr, i + T >= n);
                if (dr) dr->after_chunk(pos, T, end);
            }
            toks.insert(toks.end(), ids + i, ids + i + T);
            i += T;
            if (!chunk_done(i)) return -1;
            if(planned)on_boundary(pos,T);
            if(idle7 && !planned && (pending_slot || i==n))return -1;
        }
        nprompt = (int) toks.size();
        if (dr) dr->new_reply(nprompt);
        if (g_il) pk.take(snaps, nprompt, hi);
        return next;
    }
    int row0 = 0;   // the logits row of the prompt's last token (a read through windows)
    int short_read = env("MG_SHORT") ? std::atoi(env("MG_SHORT")) : 2 * WMAX;
    std::vector<int> wtok;   // the last verify's window, nothing kept until commit
    bool verify_pair(int* win,int* next,int& offered,int room) override {
        const int pos=int(toks.size());
        if(!dr||!dr->pair||dr->pos_at!=pos||dr->pend||dr->inj||M.compact||
           offered<2||offered>7||pos+offered>WT*9)return false;
        const int v=dr->variant;
        int n=offered;
        const bool trim=v && n>=3 && int(dr->lastq.size())>=n-1 &&
             dr->sibling19[n-3]>=0 && dr->delta19[n-3]<=.65f &&
             dr->lastq[n-2]<(v==4?.88f:.65f);
        if(trim)--n;
        if(n>6 || n>room || (v==2 && !trim && n>2) || (v==3 && !trim && n>3))return false;
        const int e=n-2;
        if(n!=2 && (!v||dr->sibling19[e]<0||dr->proposed19[e]!=win[n-1]))return false;
        if(n==2 && dr->first_pick!=win[1])return false;
        const int alt=n==2?dr->alternate:dr->sibling19[e];
        const float gap=n==2?dr->gap:dr->delta19[e];
        const float limit=n==2?.5f:(!trim&&v==5?.3f:.65f);
        if(alt<0||alt>=VOCAB||gap>limit||!std::isfinite(gap)||is_eos(alt)||
           pos+n+1>M.ctx||pos+n+1>M.swa_window||pos+n+1>WT*9||
           E.narrow[n+1]<2||(pos+n)%WT==0||Engine::tiles_of(pos+n,M.swa_window)!=1)return false;
        for(int j=1;j<n;j++)if(is_eos(win[j]))return false;
        // Only a verified alternate replaces the budget of a weak trailing row.
        offered=n;
        if(trim)dr->last_nd=n-1;
        int tri[WMAX],nx[WMAX];
        std::copy_n(win,n,tri); tri[n]=alt;
        E.pair_on=true;
        verify(tri,n+1,nx);
        E.pair_on=false;
        bool live=true;
        for(int j=1;j<n-1;j++)live=live && nx[j-1]==tri[j];
        const bool rescue=live && nx[n-2]==alt;
        if(rescue){
            all3([&](int c){
                Card& K=M.cards[c];
                CK(cudaSetDevice(c));PairBanks b{};
                for(int l=0;l<NL;l++){
                    auto& L=K.L[l];b.key[l]=L.K;b.value[l]=L.V;
                    b.cap[l]=L.cap;b.nk[l]=L.nk;
                }
                accept_sibling<<<NL+cdiv(D2FC,256),256,0,K.st>>>(b,pos+n-2,K.wfeat+size_t(E.wfrow+n-2)*D2FC);
                CK(cudaStreamSynchronize(K.st));
            });
        }
        if(env("MG_TRACE19"))std::fprintf(stderr,"LEAF %d %d %d %d %.4f\n",v,n,int(live),int(rescue),gap);
        if(env("MG_TREE_CHECK")){
            std::vector<float> saved[WMAX],check;
            auto readrow=[&](int i,std::vector<float>& dst){
                dst.resize(VOCAB);
                for(int c=0;c<VR;c++){
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(dst.data()+vbase(c),M.cards[c].logits+size_t(i)*vrows(c),size_t(vrows(c))*4,cudaMemcpyDeviceToHost));
                }
            };
            for(int i=0;i<=n;i++)readrow(i,saved[i]);
            for(int j=0;j<2;j++){
                int leaf=n-1+int(rescue==(j==1)),seq[WMAX],test[WMAX];
                std::copy_n(win,n,seq);seq[n-1]=tri[leaf];
                E.runw(seq,n,pos,test);
                for(int t=0;t<n;t++){
                    int idx=t==n-1?leaf:t;
                    readrow(t,check);
                    if(test[t]!=nx[idx] || std::memcmp(saved[idx].data(),check.data(),VOCAB*4))
                        throw std::runtime_error("branch logits differ at width "+std::to_string(n)+" row "+std::to_string(t));
                }
            }
            std::fprintf(stderr,"tree_exact %d %d %d\n",pos,n,int(rescue));
        }
        std::copy_n(nx,n,next);
        next[n-1]=nx[n-1+rescue]; win[n-1]=tri[n-1+rescue];
        wtok.assign(win,win+n);
        return true;
    }
    void verify(const int* win, int n, int* next) override {
        if (n < 1 || n > max_window()) throw std::runtime_error("mg: a window of " + std::to_string(n) + " tokens");
        if ((int) toks.size() + n > M.ctx) throw std::runtime_error("the context is full");
        row0 = 0;
        hi = std::max(hi, (int) toks.size() + n);
        if (g_il) {
            const double t0 = now_s();
            if (dr) dr->before((int) toks.size(), n);
            const int pos=int(toks.size());
            const bool use=n==8 && pos+n<=1152 && !env("MG_NO_SHORT8");
            const bool check=use && env("MG_TREE_CHECK");
            std::vector<float> expected[VR],actual;
            int ids[WMAX];
            auto read=[&](int c,std::vector<float>& v){
                v.resize(size_t(n)*vrows(c));
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(v.data(),M.cards[c].logits,v.size()*sizeof(float),cudaMemcpyDeviceToHost));
            };
            if(check){
                E.runw(win,n,pos,ids);
                for(int c=0;c<VR;c++)read(c,expected[c]);
            }
            E.short8=use;
            E.runw(win,n,pos,next);
            E.short8=false;
            if(check){
                if(std::memcmp(next,ids,n*sizeof(int)))throw std::runtime_error("different short8 argmax");
                for(int c=0;c<VR;c++){
                    read(c,actual);
                    if(std::memcmp(actual.data(),expected[c].data(),actual.size()*sizeof(float)))
                        throw std::runtime_error("different short8 logits");
                    for(float v:actual)if(!std::isfinite(v))throw std::runtime_error("nonfinite short8 logits");
                }
                std::fprintf(stderr,"short8_exact %d %d %d\n",pos,n,VOCAB);
            }
            if (dr) dr->window_time(n, now_s() - t0), dr->after();
            if (dr && dr->shadow && dr->pos_at==(int)toks.size() && n>=2 && n<8 &&
                dr->allowed>=n && dr->alternate>=0 && dr->first_pick==win[1]){
                std::fprintf(stderr,"alt_probe %d %d %.6f %d %d\n",int(toks.size()),n,
                    dr->gap,int(next[0]==win[1]),int(next[0]==dr->alternate));
                dr->pos_at=-1;
            }
        }
        else next[0] = E.run(win, 1, (int) toks.size());
        wtok.assign(win, win + n);
    }
    void commit(int a) override {
        if (a < 0 || a >= (int) wtok.size()) throw std::runtime_error("mg: commit without its verify");
        if (dr) dr->committed((int) toks.size(), a + 1);
        toks.insert(toks.end(), wtok.begin(), wtok.begin() + a + 1);
        wtok.clear();
    }
    // a sampled pick's candidates on the cards (from engine-m5n, 21 Dec): row r's k highest logits, and single ones by id
    static constexpr int TK_MAX = 1024;
    unsigned long long *tk_d[VR][2] = {}, *tk_h[VR] = {};
    int *tg_id[VR] = {}, *tg_hid = nullptr;
    float *tg_out[VR] = {}, *tg_hout[VR] = {};
    const float* row_dev(int c, int r) { return r < 0 || r + row0 >= (g_il ? WMAX : 1) ? nullptr : M.cards[c].logits + (size_t) vrows(c) * (r + row0); }
    void tk_alloc() {
        if (tk_h[0]) return;
        for (int c = 0; c < VR; ++c) {
            CK(cudaSetDevice(c));
            for (int i = 0; i < 2; ++i) CK(cudaMalloc((void**) &tk_d[c][i], (size_t) ((vrows(c) + 2047) / 2048) * TK_MAX * 8));
            CK(cudaHostAlloc((void**) &tk_h[c], TK_MAX * 8, cudaHostAllocPortable));
            CK(cudaMalloc((void**) &tg_id[c], TK_MAX * 4));
            CK(cudaMalloc((void**) &tg_out[c], TK_MAX * 4));
            CK(cudaHostAlloc((void**) &tg_hout[c], TK_MAX * 4, cudaHostAllocPortable));
        }
        CK(cudaHostAlloc((void**) &tg_hid, TK_MAX * 4, cudaHostAllocPortable));
    }
    int top_logits(int r, int k, float* vals, int* ids) override {
        if (k < 1 || k > TK_MAX || !row_dev(0, r)) return -1;
        tk_alloc();
        for (int c = 0; c < VR; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            static const int tk64_mode=env("MG_TOP64") ? std::atoi(env("MG_TOP64")) : 0;
            if(k==64 && (tk64_mode==1 || tk64_mode==2)){
                int n=vrows(c),blocks=(n+2047)/2048,cur=0;
                k_top64_exact<<<blocks,1024,0,K.st>>>(row_dev(c,r),nullptr,n,vbase(c),tk_d[c][cur]);
                while(blocks>1){
                    n=blocks*64;blocks=(n+2047)/2048;
                    k_top64_exact<<<blocks,1024,0,K.st>>>(nullptr,tk_d[c][cur],n,0,tk_d[c][1-cur]);
                    cur=1-cur;
                }
                CK(cudaMemcpyAsync(tk_h[c],tk_d[c][cur],64*8,cudaMemcpyDeviceToHost,K.st));
                if(tk64_mode==1) continue;
            }
            int n = vrows(c), blocks = (n + 2047) / 2048, cur = 0;
            k_top_keys<<<blocks, 1024, 0, K.st>>>(row_dev(c, r), nullptr, n, vbase(c), k, tk_d[c][cur]);
            while (blocks > 1) {
                n = blocks * k, blocks = (n + 2047) / 2048;
                k_top_keys<<<blocks, 1024, 0, K.st>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                cur = 1 - cur;
            }
            if(k==64 && tk64_mode==2){
                Top64Key ref[64];
                CK(cudaStreamSynchronize(K.st));
                CK(cudaMemcpy(ref,tk_d[c][cur],sizeof ref,cudaMemcpyDeviceToHost));
                if(std::memcmp(ref,tk_h[c],sizeof ref)!=0) throw std::runtime_error("MG_TOP64 exact key mismatch");
                if(c==VR-1) std::fprintf(stderr,"top64_exact %d\n",r);
            } else CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, K.st));
        }
        for (int c = 0; c < VR; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
        int at[VR]={};
        for (int i = 0; i < k; ++i) {
            int r=0;
            for(int c=1;c<VR;c++) if(tk_h[c][at[c]]>tk_h[r][at[r]]) r=c;
            const unsigned long long key=tk_h[r][at[r]++];
            const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
            std::memcpy(&vals[i], &u, 4);
            ids[i] = (int) ~(uint32_t) key;
        }
        return k;
    }
    bool logits_at(int r, const int* ids, int n, float* out) override {
        if (n < 0 || n > TK_MAX || !row_dev(0, r)) return false;
        if (n == 0) return true;
        tk_alloc();
        std::memcpy(tg_hid, ids, (size_t) n * 4);
        for (int c = 0; c < VR; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            CK(cudaMemcpyAsync(tg_id[c], tg_hid, (size_t) n * 4, cudaMemcpyHostToDevice, K.st));
            k_gather_row<<<(n + 255) / 256, 256, 0, K.st>>>(row_dev(c, r), vbase(c), vrows(c), tg_id[c], n, tg_out[c]);
            CK(cudaMemcpyAsync(tg_hout[c], tg_out[c], (size_t) n * 4, cudaMemcpyDeviceToHost, K.st));
        }
        for (int c = 0; c < VR; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= VOCAB) return false;
            out[i] = tg_hout[ids[i] / VSTEP][i];
        }
        return true;
    }
    bool plans_drafts() const override { return dr != nullptr; }
    int draft(int last, int k, int* out) override { return dr ? dr->draft(last, (int) toks.size(), k, out, toks) : 0; }
    const float* logits(int r) override {   // the last head's logits (the prompt's last token or the last verify), all shards
        if (r < 0 || r + row0 >= (g_il ? WMAX : 1)) return nullptr;
        for (int c = 0; c < VR; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(hl.data() + (size_t) vbase(c), M.cards[c].logits + (size_t) vrows(c) * (r + row0), (size_t) vrows(c) * 4, cudaMemcpyDeviceToHost));
        }
        return hl.data();
    }
};

// --seqs FILE --feat DIR (21 Dec): reads every record of MG_LOG_TOKS and writes the drafter's features, f16 [n][5][N]
static int feat_main(Model& M, const std::string& seqs, const std::string& dir) {
    Engine E(M);
    CK(cudaHostAlloc((void**) &E.hfeat, (size_t) 5 * M.tmax * N * 4, cudaHostAllocPortable));
    std::FILE* f = std::fopen(seqs.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + seqs);
    int h[2], id = 0;
    while (std::fread(h, 4, 2, f) == 2) {
        std::vector<int> t((size_t) h[1]);
        if (std::fread(t.data(), 4, t.size(), f) != t.size()) break;
        char nm[32];
        std::snprintf(nm, sizeof nm, "/%03d.f16", id);
        std::FILE* o = std::fopen((dir + nm).c_str(), "wb");
        if (!o) throw std::runtime_error("cannot write into " + dir);
        const int n = std::min(h[1], M.ctx);
        for (int p = 0; p < n;) {
            const int T = std::min(M.tmax, n - p);
            E.run(t.data() + p, T, p);
            std::vector<__half> r((size_t) T * 5 * N);
            for (int i = 0; i < T; ++i)
                for (int k = 0; k < 5; ++k)
                    for (int j = 0; j < N; ++j) r[((size_t) i * 5 + k) * N + j] = __float2half(E.hfeat[((size_t) k * T + i) * N + j]);
            std::fwrite(r.data(), 2, r.size(), o);
            p += T;
        }
        std::fclose(o);
        std::fprintf(stderr, "mg: features of record %d: %d tokens (prompt %d)\n", id, n, h[0]);
        ++id;
    }
    std::fclose(f);
    return 0;
}

// --drafter: greedy writing in windows with drafts (through MgServe, as the server does). Numbers of a run:
struct DraftRun {
    std::vector<int> out;
    double tp = 0, tw = 0, td = 0, tv = 0;
    long rounds = 0, off = 0, acc = 0, hist[WMAX + 1] = {}, ah[WMAX + 1] = {};
    double tvh[WMAX + 1] = {};
    void add(const DraftRun& r) {
        out.insert(out.end(), r.out.begin(), r.out.end());
        tp += r.tp, tw += r.tw, td += r.td, tv += r.tv, rounds += r.rounds, off += r.off, acc += r.acc;
        for (int i = 0; i <= WMAX; ++i) hist[i] += r.hist[i], ah[i] += r.ah[i], tvh[i] += r.tvh[i];
    }
    void print(const char* name, int runs) const {
        const double n = (double) out.size() - runs;
        std::fprintf(stderr, "mg: %s: %.0f tokens, %.2f tok/s; %ld rounds, %.2f tokens a round, drafts %.2f offered, %.2f accepted; draft %.2f ms, window %.2f ms, rest %.2f ms a round\n",
                     name, n, n / tw, rounds, n / rounds, (double) off / rounds, (double) acc / rounds, td / rounds * 1e3, tv / rounds * 1e3, (tw - td - tv) / rounds * 1e3);
        std::fprintf(stderr, "mg:   windows of 1..8 (ms):");
        for (int i = 1; i <= WMAX; ++i) std::fprintf(stderr, " %ld (%.1f)", hist[i], hist[i] ? tvh[i] / hist[i] * 1e3 : 0.0);
        std::fprintf(stderr, "; accepted 0..7:");
        for (int i = 0; i < WMAX; ++i) std::fprintf(stderr, " %ld", ah[i]);
        std::fprintf(stderr, "\n");
    }
};
static DraftRun draft_run(MgServe& S, const std::vector<int>& ids, int gen, int maxd) {
    DraftRun r;
    S.rewind(0);
    const double t0 = now_s();
    int cur = S.prefill(ids.data(), (int) ids.size(), [](int) { return true; });
    const double t1 = now_s();
    r.tp = t1 - t0;
    r.out.push_back(cur);
    while ((int) r.out.size() < gen && !S.is_eos(cur)) {
        int win[WMAX], nx[WMAX];
        win[0] = cur;
        const double a0 = now_s();
        const int nd = maxd > 0 ? S.draft(cur, std::min(maxd, gen - (int) r.out.size() - 1), win + 1) : 0;
        const double a1 = now_s();
        S.verify(win, 1 + nd, nx);
        const double a2 = now_s();
        r.td += a1 - a0, r.tv += a2 - a1, r.tvh[nd + 1] += a2 - a1;
        int a = 0;
        while (a < nd && nx[a] == win[a + 1] && !S.is_eos(win[a + 1])) ++a;
        S.commit(a);
        for (int i = 0; i < a; ++i) r.out.push_back(win[i + 1]);
        cur = nx[a], r.out.push_back(cur);
        ++r.rounds, r.off += nd, r.acc += a, ++r.hist[nd + 1], ++r.ah[a];
    }
    r.tw = now_s() - t1;
    return r;
}
// --judge STRIDE: the drafter alone on MG_LOG_TOKS records, teacher-forced, as tools/df2/df2_mg_torch.py does it (the same numbers: the port is right)
static int judge_main(Model& M, Engine& E, const std::string& path, const std::string& seqs, int stride) {
    Drafter dr(M, E, path);
    dr.all = true;
    MgServe S(M, E, &dr);
    std::FILE* f = std::fopen(seqs.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + seqs);
    double hit[WMAX] = {}, acc = 0;
    long n = 0;
    std::vector<int> rows;   // MG_JUDGE_ROWS=8,4,3: blocks of these sizes at every anchor
    for (const char* s = env("MG_JUDGE_ROWS"); s && *s; s = std::strchr(s, ',') ? std::strchr(s, ',') + 1 : nullptr) rows.push_back(std::max(2, std::min(WMAX, std::atoi(s))));
    if (rows.empty()) rows.push_back(dr.own_rows ? WMAX : dr.R);
    std::vector<double> rms(rows.size()), racc(rows.size());
    std::FILE* lg = env("MG_JUDGE_LOG") ? std::fopen(env("MG_JUDGE_LOG"), "wb") : nullptr;   // per anchor: record, position, drafts, good (bits), q[7]: tools/df2/plan_sim.py
    static const int step = env("MG_JUDGE_STEP") ? std::max(1, std::atoi(env("MG_JUDGE_STEP"))) : 1;   // every step-th record
    for (int h[2], id = 0; std::fread(h, 4, 2, f) == 2; ++id) {
        std::vector<int> t((size_t) h[1]);
        if (std::fread(t.data(), 4, t.size(), f) != t.size()) break;
        if (id % step) continue;
        S.rewind(0);
        const int T = h[1];
        for (int P = h[0] + 1; P < T - 1; P += stride) {
            const int at = (int) S.toks.size();
            S.prefill(t.data() + at, P - at, [](int) { return true; });
            for (size_t ri = 0; ri < rows.size(); ++ri) {
                int d[WMAX];
                dr.R = rows[ri];
                const double t0 = now_s();
                const int k = S.draft(t[(size_t) P], WMAX - 1, d);
                rms[ri] += (now_s() - t0) * 1e3;
                bool ok = true;
                int good_bits = 0;
                for (int i = 0; i < k; ++i) {
                    const bool good = P + 1 + i < T && d[i] == t[(size_t) (P + 1 + i)];
                    ok = ok && good, racc[ri] += ok, good_bits |= good << i;
                    if (ri == 0) hit[i] += good, acc += ok;
                }
                if (lg) {
                    const int r[4] = {id, P, k | rows[ri] << 8, good_bits};
                    float q[WMAX - 1] = {};
                    std::copy(dr.lastq.begin(), dr.lastq.end(), q);
                    std::fwrite(r, 4, 4, lg), std::fwrite(q, 4, WMAX - 1, lg);
                }
            }
            ++n;
        }
    }
    std::fclose(f);
    if (lg) std::fclose(lg);
    for (size_t ri = 0; ri < rows.size(); ++ri) std::fprintf(stderr, "mg: judge: blocks of %d: %.2f ms, accepted %.3f\n", rows[ri], rms[ri] / n, racc[ri] / n);
    std::fprintf(stderr, "mg: judge: %ld anchors, accepted %.3f; by place", n, acc / n);
    for (int i = 0; i < WMAX - 1; ++i) std::fprintf(stderr, " %.3f", hit[i] / n);
    std::fprintf(stderr, "\n");
    return 0;
}
// one prompt (--tokens), or the prompts of --seqs (MG_LOG_TOKS records): each written without and with drafts, the tokens compared
static int draft_main(Model& M, Engine& E, const std::string& path, const std::vector<std::vector<int>>& prompts, int gen, const std::string& dump) {
    Drafter dr(M, E, path);
    MgServe S(M, E, &dr);
    DraftRun a, b;
    int same = 0;
    for (size_t i = 0; i < prompts.size(); ++i) {
        static const bool ref = !(env("MG_GEN_REF") && std::atoi(env("MG_GEN_REF")) == 0);   // MG_GEN_REF=0: with drafts only
        const DraftRun y = draft_run(S, prompts[i], gen, WMAX - 1), x = ref ? draft_run(S, prompts[i], gen, 0) : y;
        size_t k = 0;
        while (k < std::min(x.out.size(), y.out.size()) && x.out[k] == y.out[k]) ++k;
        const bool eq = x.out == y.out;
        same += eq;
        std::fprintf(stderr, "mg: prompt %zu (%zu tokens, read %.2f / %.2f s): %zu tokens, %.1f -> %.1f tok/s, %.2f a round, %s\n", i, prompts[i].size(), x.tp, y.tp, x.out.size(),
                     (x.out.size() - 1) / x.tw, (y.out.size() - 1) / y.tw, (double) (y.out.size() - 1) / std::max(1L, y.rounds), eq ? "SAME" : ("DIFFERENT from " + std::to_string(k)).c_str());
        a.add(x), b.add(y);
        if (!dump.empty())
            for (int k = 0; k < 2; ++k)   // OUT/NNN.plain, OUT/NNN.drafts
                if (std::FILE* f = std::fopen((dump + "/" + std::to_string(i) + (k ? ".drafts" : ".plain")).c_str(), "wb")) std::fwrite((k ? y : x).out.data(), 4, (k ? y : x).out.size(), f), std::fclose(f);
    }
    a.print("no drafts", (int) prompts.size()), b.print("drafts", (int) prompts.size());
    std::fprintf(stderr, "mg: the same tokens on %d of %zu prompts\n", same, prompts.size());
    return 0;
}


#include "tp_test.cuh"
#include "d3_test.cuh"
#include "verify_test.cuh"
#include "ffn_test.cuh"
static int serve_main(int argc, char** argv) {
    const q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
    ReadPower::get().at_start();   // a limit left raised by an engine killed mid-read goes back
    Model* M = new Model(a.model);
    M->ctx = a.max_ctx;
    M->tmax = env("MG_CHUNK") ? std::max(1, std::atoi(env("MG_CHUNK"))) : 1024;
    load_all(*M);
    Engine* E = new Engine(*M);
    Drafter* dr = !a.mtp.empty() && a.mtp != "none" ? new Drafter(*M, *E, a.mtp) : nullptr;   // --mtp DFLASH.gguf --spec 7
    MgServe S(*M, *E, dr);
    if (S.enabled() && env("MG_OWNER_RECLAIM") && std::atoi(env("MG_OWNER_RECLAIM"))==1 && env("MG_EMB_RAM") && std::atoi(env("MG_EMB_RAM"))==1)
        M->g.release_cold_weights();
    return q4e::serve(S, a);
}

}  // namespace mg

using namespace mg;

int main(int argc, char** argv) {
    if(argc==3 && std::string(argv[1])=="--ffn-test")return ffn_test(argv[2]);
    if(argc==3 && std::string(argv[1])=="--attention-test") return verify_test(argv[2]);
    if(argc==4 && std::string(argv[1])=="--d3-test")return d3_test(argv[2],argv[3]);
    if(argc==3 && std::string(argv[1])=="--layer-test") return layer_test(argv[2]);
    if (q4e::wants_serve(argc, argv)) {
        try {
            return serve_main(argc, argv);
        } catch (const std::exception& ex) {
            std::printf("ERR %s\n", ex.what());
            std::fflush(stdout);
            std::fprintf(stderr, "mg: %s\n", ex.what());
            return 1;
        }
    }
    std::string model, tokf, dump, seqs, featd, modes, nlld;
    int rounds = 1;
    std::string drf;   // --drafter GGUF: greedy writing with drafts (through MgServe)
    int judge = 0, winw = 0, wfrom = 0;   // --wfrom P: the first P tokens in chunks, the windows after them   // --win W: the prompt in windows of W (all through k_lr), logits dumped; the bits must not depend on W
    int gen = 0, ctx = 8192, last = 0, chunk = env("MG_CHUNK") ? std::atoi(env("MG_CHUNK")) : 1024;   // 20 Dec: 1024 +2 % (the same bits)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value after " + a); return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--tokens") tokf = nx();
        else if (a == "--dump") dump = nx();
        else if (a == "--gen") gen = std::stoi(nx());
        else if (a == "--ctx") ctx = std::stoi(nx());
        else if (a == "--last") last = std::stoi(nx());
        else if (a == "--chunk") chunk = std::stoi(nx());
        else if (a == "--modes") modes = nx();
        else if (a == "--nll") nlld = nx();
        else if (a == "--rounds") rounds = std::stoi(nx());
        else if (a == "--drafter") drf = nx();
        else if (a == "--judge") judge = std::stoi(nx());
        else if (a == "--win") winw = std::stoi(nx());
        else if (a == "--wfrom") wfrom = std::stoi(nx());
        else if (a == "--seqs") seqs = nx();   // MG_LOG_TOKS records
        else if (a == "--feat") featd = nx();  // DIR: NNN.f16 = [n][5][N] features of record NNN
    }
    if (model.empty() || (tokf.empty() && seqs.empty())) {
        std::fprintf(stderr, "mg --model GLIMMER.gguf --tokens prompt.bin [--gen N] [--dump DIR] [--last N] [--ctx N] [--chunk N (1: a token at a time)]\n"
                             "mg --serve --native GLIMMER.gguf [--max-context N]   (q4e's line protocol on stdin / stdout)\n");
        return 2;
    }
    try {
        Model M(model);
        M.ctx = ctx;
        M.tmax = std::max(1, chunk);
        load_all(M);
        if (!seqs.empty() && !drf.empty()) {
            std::vector<std::vector<int>> pr;
            std::FILE* f = std::fopen(seqs.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open " + seqs);
            for (int h[2], i = 0; std::fread(h, 4, 2, f) == 2; ++i) {
                std::vector<int> t((size_t) h[1]);
                if (std::fread(t.data(), 4, t.size(), f) != t.size()) break;
                if (i % 2 == 1) t.resize((size_t) h[0]), pr.push_back(t);   // (collect_replies.py: every prompt twice)
            }
            std::fclose(f);
            Engine E(M);
            if (judge > 0) return judge_main(M, E, drf, seqs, judge);
            return draft_main(M, E, drf, pr, gen, dump);
        }
        if (!seqs.empty()) return feat_main(M, seqs, featd);
        std::vector<int> toks;
        if (modes.empty()) {
            std::FILE* f = std::fopen(tokf.c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open " + tokf);
            int v;
            while (std::fread(&v, 4, 1, f) == 1) toks.push_back(v);
            std::fclose(f);
        }
        Engine E(M);
        if (!drf.empty()) return draft_main(M, E, drf, {toks}, gen, dump);
        if (!modes.empty()) {
            // --modes "PF3:FA PF3:FA ..." (reading's product and attention, MG_PF3 and MG_FA) on every file of --tokens A,B,... in one run: the time, the
            // last token's argmax and a check sum of its logits; with --nll DIR also DIR/<file>.<mode number>.nll. --rounds R: all modes R times
            std::vector<std::pair<int, int>> md;
            for (size_t i = 0; i < modes.size();) {
                size_t e = modes.find(' ', i);
                if (e == std::string::npos) e = modes.size();
                int a = 0, b = 1;
                if (std::sscanf(modes.substr(i, e - i).c_str(), "%d:%d", &a, &b) >= 1) md.push_back({a, b});
                i = e + 1;
            }
            std::vector<float> lg((size_t) VOCAB);
            for (size_t i = 0; i < tokf.size();) {
                size_t e = tokf.find(',', i);
                if (e == std::string::npos) e = tokf.size();
                const std::string fn = tokf.substr(i, e - i), nm = fn.substr(fn.find_last_of('/') + 1);
                i = e + 1;
                std::FILE* f = std::fopen(fn.c_str(), "rb");
                if (!f) throw std::runtime_error("cannot open " + fn);
                std::vector<int> t;
                for (int v; std::fread(&v, 4, 1, f) == 1;) t.push_back(v);
                std::fclose(f);
                for (int rd = 0; rd < rounds; ++rd)
                    for (size_t k = 0; k < md.size(); ++k) {
                        g_pf3 = md[k].first, E.fa = md[k].second;
                        std::FILE* fo = nlld.empty() ? nullptr : std::fopen((nlld + "/" + nm + "." + std::to_string(k) + ".nll").c_str(), "wb");
                        const int n = (int) t.size() - (fo ? 1 : 0);
                        double s = 0;
                        int next = -1;
                        for (int p = 0; p < n;) {
                            const int T = std::min(M.tmax, n - p);
                            const double t0 = now_s();
                            next = E.run(t.data() + p, T, p, fo ? 0 : -1, nullptr, p + T >= n);
                            s += now_s() - t0;
                            if (fo) E.nll(t.data() + p + 1, T, fo);
                            p += T;
                        }
                        unsigned long long h = 1469598103934665603ull;
                        if (fo) std::fclose(fo);
                        else {
                            for (int c = 0; c < VR; ++c) {
                                CK(cudaSetDevice(c));
                                CK(cudaMemcpy(lg.data() + (size_t) vbase(c), M.cards[c].logits, (size_t) vrows(c) * 4, cudaMemcpyDeviceToHost));
                            }
                            const unsigned* u = (const unsigned*) lg.data();
                            for (int q = 0; q < VOCAB; ++q) h = (h ^ u[q]) * 1099511628211ull;
                        }
                        std::fprintf(stderr, "mode %d:%d %s: %d tokens in %.2f s = %.1f tok/s, next %d, logits %016llx\n", md[k].first, md[k].second, nm.c_str(), n, s, n / s, next, fo ? 0ull : h);
                        fa_report();
                    }
            }
            return 0;
        }
        std::FILE* flog = dump.empty() ? nullptr : std::fopen((dump + "/logits.bin").c_str(), "wb");
        const int n = (int) toks.size();
        const int dfrom = flog ? (last > 0 ? std::max(0, n - last) : 0) : n;   // the first position whose logits are dumped
        double tp = now_s();
        int next = -1;
        for (int p = 0; p < std::min(n, wfrom) && winw > 0;) {
            const int T = std::min(M.tmax, std::min(n, wfrom) - p);
            E.run(toks.data() + p, T, p, -1, nullptr, false);
            p += T;
        }
        int probe_index=0;
        const bool cycle = winw==8 && env("MG_TEST_CYCLE") && atoi(env("MG_TEST_CYCLE"));
        for (int p = std::min(n, wfrom); p < n && winw > 0;) {
            int nx[WMAX];
            const int T = std::min(cycle ? 8-(probe_index++%4) : winw, n - p);
            if(T==8 && (p==336||p==600||p==792)) if(auto file=env("MG_SWEEP"))E.short_test(toks.data()+p,p,file);
            if(T==8 && env("MG_GU_REPLAY") && (p==336||p==600||p==792))E.replay_gu(toks.data()+p,p,env("MG_GU_REPLAY"));
            if(T==8 && env("MG_REPLAY8") && (p==336||p==600||p==792))E.replay8(toks.data()+p,p,env("MG_REPLAY8"));
            if(T==8 && (p==336 || p==600 || p==792))
                if(const char* path=env("MG_NARROW_REPLAY"))E.replay_narrow(toks.data()+p,p,path);
            E.runw(toks.data() + p, T, p, nx, p >= dfrom ? flog : nullptr);
            next = nx[T - 1], p += T;
        }
        for (int p = winw > 0 ? n : 0; p < n;) {
            const int T = std::min(M.tmax, n - p);
            next = E.run(toks.data() + p, T, p, dfrom < p + T ? std::max(0, dfrom - p) : -1, flog, p + T >= n);
            p += T;
        }
        const double tg = now_s();
        std::fprintf(stderr, "mg: prompt of %d tokens in %.2f s (%.1f tok/s)\n", n, tg - tp, n / (tg - tp));
        fa_report();
        if (flog) std::fclose(flog);
        pf_half_report();
        std::vector<int> out;
        for (int i = 0; i < gen; ++i) {
            out.push_back(next);
            next = E.run(&out.back(), 1, n + i);
        }
        if (gen > 0) {
            std::fprintf(stderr, "mg: %d tokens written in %.2f s = %.2f tok/s\n", gen, now_s() - tg, gen / (now_s() - tg));
            if (!dump.empty()) {
                std::FILE* f = std::fopen((dump + "/out_tokens.bin").c_str(), "wb");
                std::fwrite(out.data(), 4, out.size(), f);
                std::fclose(f);
            }
            std::fprintf(stderr, "tokens:");
            for (int t : out) std::fprintf(stderr, " %d", t);
            std::fprintf(stderr, "\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mg: %s\n", e.what());
        return 1;
    }
    return 0;
}
