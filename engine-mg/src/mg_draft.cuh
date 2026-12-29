// mg_draft.cuh (21 Dec 2026): the host side of Glimmer's DFlash 2 drafter (kernels: mg_df2.cuh), included by mg.cu inside namespace mg after
// Engine. A round: the target's window leaves its features (Card::wfeat); the committed rows go into the drafter's context at the next
// draft (or before a window that has no room behind them: without drafts, eight tokens at a time); the block of R rows; the cards' top-16; the walk
// over the selector's lattice here.
#pragma once

// DFlash short KV pipeline. The layer table is a kernel argument. No copy of
// weights or device allocations. Each z plane owns its own output and ring.
struct D2KvBatch {
    const uint4* W[D2L];
    const float* kn[D2L];
    __half *K[D2L], *V[D2L];
};

// k_vlr with one row per lane. Grid (row blocks, SG_D2KV, D2L).
template<int TT>
__global__ void __launch_bounds__(256) k_d2_kv_product(const D2KvBatch table,
    const uint4* __restrict__ xh, const float* __restrict__ ssn, const float* __restrict__ un,
    float* __restrict__ out, int ldy) {
    constexpr int TS = 7, RL = 1;
    static_assert((NBN + SG_D2KV - 1) / SG_D2KV <= TS);
    const int NT = blockDim.x, WPB = NT >> 5;
    const uint4* __restrict__ W = table.W[blockIdx.z];
    constexpr int nb = NBN;
    const int nrows = ldy;
    const size_t segstride = size_t(TT) * ldy;
    float* __restrict__ y = out + size_t(blockIdx.z) * SG_D2KV * segstride;
    __shared__ __align__(16) uint4 xs[TS * TT * 32];   // [superblock][quarter word 8 q + wi][token]
    __shared__ __align__(16) float2 s2[TS * TT * 4];   // [superblock][quarter][token]
    const int tid = threadIdx.x, lane = tid & 31, g0 = (blockIdx.x * WPB + (tid >> 5)) * RL, ng = nrows >> 5;
    const int seg = blockIdx.y, SEG = gridDim.y, bb = (nb * seg) / SEG, be = (nb * (seg + 1)) / SEG;
    float s[RL][TT];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.f;
    {
        const int bt=bb,nt=be-bb;
        for(int i=tid;i<nt*TT*32;i+=NT){
            const int t=(i>>5)%TT, j=(i>>5)/TT, a=i&31;
            xs[(j*32+a)*TT+t]=__ldg(xh+((size_t)t*nb+bt+j)*32+a);
        }
        for(int i=tid;i<nt*TT*4;i+=NT){
            const int t=i%TT,j=i/TT;
            s2[i]=__ldg((const float2*)ssn+((size_t)t*nb+bt)*4+j);
        }
        __syncthreads();
        if(g0>=ng)return;
        for (int ib = 0; ib < nt; ++ib) {
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, min(g0 + r, ng - 1), bt + ib, 0, lane));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, min(g0 + r, ng - 1), bt + ib, 1 + 2 * q, lane);
                    *(uint4*) &w[r][0] = __ldg(p);
                    *(uint4*) &w[r][4] = __ldg(p + 32);
                }
                half2 h[RL][TT][4];
#pragma unroll
                for (int r = 0; r < RL; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int k = 0; k < 4; ++k) h[r][t][k] = as_h2(0u);
                const uint4* xq = xs + (ib * 32 + 8 * q) * TT;
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xq[wi * TT + t];
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        // the low nibbles are q 2^-24 as they lie, the high ones q 2^-20 (undone with their scale): one shift a word
                        const uint32_t v = w[r][wi], u = v >> 8;
                        const half2 v0 = as_h2(v & 0x000F000Fu), v1 = as_h2(u & 0x000F000Fu), v2 = as_h2(v & 0x00F000F0u), v3 = as_h2(u & 0x00F000F0u);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            h[r][t][0] = __hfma2(v0, as_h2(xv[t].x), h[r][t][0]);
                            h[r][t][1] = __hfma2(v1, as_h2(xv[t].y), h[r][t][1]);
                            h[r][t][2] = __hfma2(v2, as_h2(xv[t].z), h[r][t][2]);
                            h[r][t][3] = __hfma2(v3, as_h2(xv[t].w), h[r][t][3]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    int sc0, m0, sc1, m1;
                    q4k_scales(hd[r], q, sc0, m0, sc1, m1);
                    const half2 dd = as_h2(hd[r].x);
                    const float2 df = __half22float2(dd);
                    const float D0 = df.x * (float) sc0, D1 = df.x * 0.0625f * (float) sc1, E0 = -df.y * (float) m0, E1 = -df.y * (float) m1;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float2 f0 = __half22float2(__hadd2(h[r][t][0], h[r][t][1])), f1 = __half22float2(__hadd2(h[r][t][2], h[r][t][3]));
                        const float2 sv = s2[(ib * 4 + q) * TT + t];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RL; ++r) {
        const int row = (g0 + r) * 32 + lane;
        if (g0 + r < ng)
#pragma unroll
            for (int t = 0; t < TT; ++t) y[seg * segstride + (size_t) t * ldy + row] = s[r][t] * un[t];
    }
}

// The exact body of k_d2_heads with nq=0 and grid (local K heads, n, D2L).
template<int NSEG>
__global__ void __launch_bounds__(HD) k_d2_kv_heads(const D2KvBatch table,
    float* __restrict__ in, int stride, int pos0, float base, size_t ss) {
    constexpr int nq = 0;
    const float* qw = nullptr;
    const float* kw = table.kn[blockIdx.z];
    __half *Kc = table.K[blockIdx.z], *Vc = table.V[blockIdx.z];
    float* qkv = in + size_t(blockIdx.z) * NSEG * ss;
    __shared__ float red[32], sv[HD];
    const int h = blockIdx.x, t = threadIdx.x, pos = pos0 + blockIdx.y;
    float* row = qkv + (size_t) blockIdx.y * stride;
    auto pt = [&](int i) {
        float a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = row[(size_t) s * ss + i];
#pragma unroll
        for (int s = 1; s < NSEG; ++s) a[0] += a[s];
        return a[0];
    };
    float* x = row + h * HD;
    const float* w = h < nq ? qw : kw;
    float val = pt(h * HD + t);
    val = val * rsqrtf(block_sum(val * val, red) / HD + EPS) * w[t];
    sv[t] = val;
    __syncthreads();
    const int j = t & 63;
    const float th = (float) pos * powf(base, -2.0f * j / HD), cs = cosf(th), sn = sinf(th);
    const float a = sv[j], b = sv[j + 64];
    val = t < 64 ? a * cs - b * sn : a * sn + b * cs;
    if (h < nq) {
        x[t] = val;
    } else {
        const int g = h - nq;
        const size_t r = ((size_t) (pos % D2RING) * (gridDim.x - nq) + g) * HD + t;
        Kc[r] = __float2half(val);
        Vc[r] = __float2half(pt((gridDim.x + g) * HD + t));
    }
}

struct Drafter {
    int choose4=optflow("FLOW_D4"),choose8=optflow("FLOW_D8");
    cudaEvent_t marks[3][14]={};
    double wait_host[3]={};
    void mark(int c,int i){
        if(!flow_prof)return;
        if(!marks[c][i])CK(cudaEventCreate(&marks[c][i]));
        CK(cudaEventRecord(marks[c][i],M.cards[c].st));
    }
    void report(int P,double total,double host){
        for(int c=0;c<3;c++){
            CK(cudaSetDevice(c));
            printf("dprof %d %d %d %d %.1f %.1f %.1f",P,R,flow_d,c,total,host,wait_host[c]);
            for(int i=1;i<=12;i++){
                float dt; CK(cudaEventElapsedTime(&dt,marks[c][i-1],marks[c][i]));
                printf(" %.2f",dt*1000);
            }
            puts("");
        }
    }
    Model& M;
    Engine& E;
    q4e::GgufMin g;
    struct Lay {
        Mat qkv, kv, o, gu, fd;
        uint4 *pa = nullptr, *pf = nullptr;                          // the convolutions' projections (f16, 1664 x N, IL32)
        float *an, *fn, *qn, *kn, *ab, *fb;
        __half *K, *V;                                               // [D2RING][nk][HD]
    };
    struct Dev {
        DK* tmp;
        Lay L[D2L];
        D2KvBatch batch{};
        int nq=0,nk=0;
        Mat fc;
        uint4* sel = nullptr;                                        // selector_hidden, card 0
        float *encn, *outn, *maskrow;
        LrX lx{};                                                    // fc's prepared vectors
        float *x, *xn, *cx, *dyn, *dynp, *qkv, *ap, *o, *gu, *logits, *half, *kvb, *tv1, *tv, *gate, *gatep;
        int *ti1, *ti;
        __half* ff;                                                  // a read chunk's piece
    } D[VR];
    int R = env("MG_D2_ROWS") ? std::atoi(env("MG_D2_ROWS")) : 0;     // the block's rows (a guess less); 0: 4 or 8 as the text goes (rows())
    bool own_rows = false;
    float qmin = env("MG_D2_QMIN") ? (float) std::atof(env("MG_D2_QMIN")) : 0.f;   // > 0: drafts up to the first with q under it (no plan)
    bool all = false;                                                 // every draft (the judge)
    // the plan: n drafts so that (tokens expected) x (what a token costs) - (the window's time) is largest. The chance of a draft from
    // its q (measured on 7,719 places of 20 replies, 22 Dec), a window's time per size and a token's time as running means of this process
    double tw[WMAX + 1] = {0, 19.3, 21.1, 23.5, 27.1, 30.7, 33.5, 36, 38.5}, tok_ms = 11.0;
    void window_time(int n, double s) {
        const double ms = s * 1e3;
        if (ms < 4 * tw[n]) {   // the sizes not seen move along a little (a deeper conversation: all of them take longer)
            const double d = ms - tw[n];
            for (int i = 1; i <= WMAX; ++i) tw[i] += (i == n ? 0.05 : 0.02) * d;
        }
        last_w = ms, last_n = n;
    }
    double last_w = 0, last_d = 0;
    int last_n = 1;
    void round_done(int produced) {   // tokens a round gave
        const double a = 0.02;
        r_ms += a * (last_w + last_d - r_ms), r_tok += a * (produced - r_tok);
        tok_ms = r_ms / r_tok;
        learn(produced - 1), rows(produced), pays(produced);
        last_d = 0;
    }
    // drafts only where they pay (22 Dec): where few of them stand (free prose), a token a window is quicker than the drafter's block and a wider
    // window. A reply's decaying sums (32 rounds) of time and tokens against a one-token window's time: when drafts are 4 % slower, none for
    // `hold` tokens, then another try, each next pause twice as long. The replies are the same either way. MG_D2_HOLD=0: drafts always
    int off_hold = env("MG_D2_HOLD") ? std::atoi(env("MG_D2_HOLD")) : 48, off = 0, hold = 0, tried = 0;
    double p_ms = 0, p_tok = 0;
    void try_drafts() { tried = 0, p_ms = 4 * tw[1], p_tok = 5; }
    // Cost profiles only decide how many proposals to make and verify.
    // Never allow a draft to bypass the target. Retain the old policy at depth.
    int mode=0, steps=0;
    double recent=0;
    int policy=env("MG_LOCAL_PLAN")?atoi(env("MG_LOCAL_PLAN")):0;
    const char* schedule=env("MG_SWEEP_ONLY");
    int trial=0;
    // Proposal controls only. No persistence of tokens across requests.
    struct Plan {int suffix; float bias,selector,price,conf; int rows;};
    Plan plan={0,0,1,1,1,0};
    int smart_trial=0;
    int flow_index=0;
    unsigned index19=0;
    int variant=0, sibling19[WMAX]={}, proposed19[WMAX]={};
    float delta19[WMAX]={};
    void new_reply(int length) {
        const char* opts=env("MG_EXPERIMENT19");
        variant=0;
        if(opts&&*opts){
            variant=opts[index19++%std::strlen(opts)]-'0';
            if(variant<0||variant>9)throw std::runtime_error("invalid trial");
            std::fprintf(stderr,"POLICY19 %d %d\n",variant,length);
        }
        if(const char* choices=env("FLOW_SCHEDULE");choices && *choices){
            flow_mask=choices[flow_index++%strlen(choices)]-'0';
            if(flow_mask<0||flow_mask>7)throw std::runtime_error("bad schedule");
            std::fprintf(stderr,"flow_reply %d %d %d\n",flow_index,flow_mask,length);
        }
        int requested=policy;
        if(schedule && *schedule){
            requested=schedule[trial%std::strlen(schedule)]-'0';
            fprintf(stderr,"chooser trial=%d policy=%d length=%d\n",trial++,requested,length);
        }
        if(requested<0 || requested>7)throw std::runtime_error("invalid proposal plan");
        mode=own_rows && !all && qmin<=0 && length<=4096 ? requested : 0;
        static constexpr Plan options[]={
            {0,0,1,1,1,0}, {10,0,1,1,1,0}, {5,0,1,1,1,0},
            {0,.8f,1,1,1,0}, {9,1.5f,1,1,1,0},
            {0,0,.8f,1,1,0}, {0,0,1.2f,1,1,0},
            {0,0,1,.84f,1,0}, {0,0,1,1.19f,1,0},
            {0,0,1,1,.82f,0}, {0,0,1,1,1.16f,0},
            {0,0,1,1,1,1}, {0,0,1,1,1,2},
            {9,.7f,1,.93f,.9f,1}, {9,.5f,1,1.1f,1,2},
            {0,0,1,1,1,3}};
        const char* sw=env("MG_SMART_SWEEP");
        int choice=env("MG_SMART")?atoi(env("MG_SMART")):0;
        if(sw && *sw){
            char ch=sw[smart_trial%std::strlen(sw)];
            choice=ch>='a'?ch-'a'+10:ch-'0';
            fprintf(stderr,"smart trial=%d plan=%d length=%d\n",smart_trial++,choice,length);
        }
        if(choice<0||choice>=16)throw std::runtime_error("invalid smart plan");
        plan=options[mode==5?choice:0];
        if(mode==5 && !sw){
            auto param=[](const char* key,float fallback,float lo,float hi){
                if(!env(key))return fallback;
                float v=std::atof(env(key));
                if(!std::isfinite(v)||v<lo||v>hi)throw std::runtime_error("bad smart setting");
                return v;
            };
            plan.suffix=(int)param("MG_LOOK",plan.suffix,0,64);
            plan.bias=param("MG_BIAS",plan.bias,0,4);
            plan.selector=param("MG_SELECTOR",plan.selector,.5,2);
            plan.price=param("MG_PRICE",plan.price,.5,2);
            plan.conf=param("MG_CONF",plan.conf,.5,2);
            plan.rows=(int)param("MG_ROWS",plan.rows,0,3);
        }
        if(mode!=5)variant=0;
        recent=0;steps=0;
        if(mode)R=plan.rows==3?8:4;
        off = 0, hold = off_hold, f_exp = f_got = 0;
        try_drafts();
    }
    void pays(int produced) {
        if (off_hold <= 0) return;
        if (off > 0) {
            off = std::max(0, off - produced);
            return;
        }
        if (last_d <= 0) return;   // (no room for drafts this round)
        p_ms += last_w + last_d - p_ms / 32, p_tok += produced - p_tok / 32;
        if (p_ms > 1.04 * p_tok * tw[1]) {
            off = hold, hold = std::min(2 * hold, 256);
            try_drafts();
        } else if (++tried >= 64) hold = off_hold;
    }
    // the next block's rows (22 Dec): the first guesses of a block of 4 are as good as those of 8 (accepted 1.23 of 3 against 1.24 on 5,004 places)
    // and it takes 4.0 ms, not 5.9. 8 after a block of 4 whose guesses were all offered and all stood, as long as 4 or more pay
    int last_nd = 0;
    double last_cum = 0;   // the chance that the whole block stood
    void rows(int produced) {
        if (!own_rows || last_d <= 0) return;
        const bool normal = (R == 4 && last_nd == 3 && (produced == 4 || last_cum > 0.5)) || (R == WMAX && last_nd >= 4);
        if(!mode){R=normal?8:4;return;}
        ++steps;
        recent=.77*recent+.23*(produced-1);
        const bool full=last_nd==R-1 && (produced==R||last_cum>.55);
        const bool streak=recent>2.65 || (recent>1.85 && produced>=3);
        const bool recover=produced>=3 && last_nd>=3;
        switch(mode){
            case 1:R=normal?8:4;break;
            case 2:R=(normal||recover||streak)?8:4;break;
            case 3:R=(normal||streak||produced>=3)?8:4;break;
            case 4:R=(full||last_nd>=5||recent>2.5)?8:((recover||last_nd>=4)?6:4);break;
            case 5:
                if(plan.rows==1)R=(normal||recent>2.1||produced>=2)?8:4;
                else if(plan.rows==2)R=(full||recent>3.2||produced>=4)?8:4;
                else if(plan.rows==3)R=(normal||recent>1.5||produced>=3)?8:4;
                else R=(normal||streak||produced>=3)?8:4;
                break;
            case 6:R=(normal||recent>2.35)?8:4;break;
            case 7:R=(normal||full||streak)?8:4;break;
        }
    }
    double offer_value(double gain,int width)const{
        if(!mode || mode==2 || mode==6)return gain*tok_ms-tw[width];
        // 52 measured layer times plus the width-dependent head and attention.
        // Only differences in window cost affect the argmax.
        static constexpr double est[]={0,16.22,17.34,18.29,19.95,22.67,25.24,27.98,30.44};
        double local=(steps<3?7.1:std::clamp(26.0/(1.0+recent),4.6,11.0));
        double value=mode==1?tok_ms:mode==5?local:mode==7?.84*tok_ms:.60*tok_ms+.40*local;
        return gain*value*plan.price-est[width];
    }
    // this reply's own rate (22 Dec): the table's chances of failing, times failures seen / expected in this reply (decaying sums, 6 expected ones
    // to begin with). Code the drafter knows by heart gets more drafts than the table alone would give it, free prose fewer
    double f_exp = 0, f_got = 0;
    double stands(float q) const { return 1 - std::min(1.0, (1 - chance(q)) * std::max(0.625, std::min(1.6, (f_got + 6) / (f_exp + 6)))); }
    void learn(int stood) {
        if (last_d <= 0) return;
        f_exp *= 0.99, f_got *= 0.99;
        for (int i = 0; i < std::min(last_nd, stood + 1); ++i) f_exp += 1 - chance(lastq[(size_t) i]), f_got += i >= stood;
    }
    double r_ms = 33, r_tok = 3;
    static float chance(float q) {   // how often a draft of confidence q stood when all before it did
        static const float x[] = {0.f, 0.17f, 0.256f, 0.352f, 0.451f, 0.549f, 0.649f, 0.752f, 0.842f, 0.912f, 0.956f, 0.982f, 0.995f, 1.f};
        static const float y[] = {0.f, 0.055f, 0.10f, 0.21f, 0.315f, 0.393f, 0.463f, 0.549f, 0.656f, 0.736f, 0.798f, 0.866f, 0.936f, 0.995f};
        int i = 1;
        while (i < 13 && q > x[i]) ++i;
        return y[i - 1] + (y[i] - y[i - 1]) * std::min(1.f, (q - x[i - 1]) / (x[i] - x[i - 1]));
    }
    int inj_lo = 0, inj_hi = 0, top = 0;                             // the context's rows [inj_lo, inj_hi); top: one past the last ring row written
    int pend = 0;                                                    // committed rows (at inj_hi .., features in wfeat[0, pend)) not in the context yet
    int inj = 0;                                                     // of them, what the running window puts into the context first
    float *hx = nullptr, *htv[VR] = {}, *hgate = nullptr;
    int* hti[VR] = {};
    std::vector<uint16_t> A, B;                                      // the selector's codebooks (BF16), in RAM
    double t_draft = 0;
    long rounds = 0, offered = 0;
    bool warned = false;
    std::vector<float> lastq;

    static float bf(uint16_t b) {
        const uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    // rows x N BF16 (a multiple of 32 rows) as f16 in IL32 (8 weights a lane)
    uint4* up_h(Card& K, const q4e::GTensor& t) {
        const int rows = (int) t.ne[1], cols = (int) t.ne[0];
        if (t.type != q4e::G_BF16 || cols != N || rows % 32) throw std::runtime_error("mg: drafter: " + t.name);
        const uint16_t* s = (const uint16_t*) t.data;
        std::vector<__half> h((size_t) rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) h[((size_t) (r / 32) * cols * 32) + (size_t) (c / 8) * 256 + (r % 32) * 8 + c % 8] = __float2half(bf(s[(size_t) r * cols + c]));
        uint4* p = (uint4*) dalloc(K, h.size() * 2);
        CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        return p;
    }
    void load(int c) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        const size_t v0 = K.vram;
        // 8 DFlash KV groups, four queries per group. Ring pitch is local
        // to this rank. Attention and snapshot copies use the matching pitch.
        d.nk=c==2?2:3;
        d.nq=4*d.nk;
        const int kv=d.nk*HD, w=d.nq*HD;
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            auto t = [&](const char* n) -> const q4e::GTensor& { return g.t("blk." + std::to_string(il) + "." + n); };
            L.qkv = up_cat(K, {{&t("attn_q.weight"), 12*HD*c,w}, {&t("attn_k.weight"), 3*HD*c,kv}, {&t("attn_v.weight"), 3*HD*c,kv}});
            L.kv = L.qkv, L.kv.rows = 2 * kv, L.kv.d = L.qkv.d + (size_t) w * L.qkv.nb * QB;   // IL32: whole groups of 32 rows follow each other
            L.o = up_cols(K, t("attn_output.weight"), 6*c,d.nq/2);
            L.gu = up_cat(K, {{&t("ffn_gate.weight"), N*c,N}, {&t("ffn_up.weight"), N*c,N}});
            L.fd = up_cols(K, t("ffn_down.weight"), NBN*c,NBN);
            L.pa = up_h(K, t("attn_conv_proj.weight")), L.pf = up_h(K, t("ffn_conv_proj.weight"));
            L.an = up_f32(K, t("attn_norm.weight")), L.fn = up_f32(K, t("ffn_norm.weight"));
            L.qn = up_f32(K, t("attn_q_norm.weight")), L.kn = up_f32(K, t("attn_k_norm.weight"));
            L.ab = up_f32(K, t("attn_conv_base")), L.fb = up_f32(K, t("ffn_conv_base"));
            L.K = halloc(K, (size_t) D2RING * d.nk * HD), L.V = halloc(K, (size_t) D2RING * d.nk * HD);
        }
        for (int l=0; l<D2L; ++l) {
            const auto& L = d.L[l];
            if (L.kv.nb != NBN || L.kv.rows != 2*d.nk*HD)
                throw std::runtime_error("invalid DFlash KV shape");
            d.batch.W[l] = reinterpret_cast<const uint4*>(L.kv.d);
            d.batch.kn[l] = L.kn;
            d.batch.K[l] = L.K;
            d.batch.V[l] = L.V;
        }
        d.fc = up_rows(K, g.t("fc.weight"), D3FC*c,c==2?N-2*D3FC:D3FC);
        if (c == 0) d.sel = up_h(K, g.t("selector_hidden.weight"));
        d.encn = up_f32(K, g.t("enc.output_norm.weight")), d.outn = up_f32(K, g.t("output_norm.weight"));
        d.maskrow = falloc(K, N);
        std::vector<float> m(N);
        deq_q4k_row(M.embd + (size_t) D2MASK * NBN * QB, NBN, m.data());
        CK(cudaMemcpy(d.maskrow, m.data(), N * 4, cudaMemcpyHostToDevice));
        d.lx.xh = (uint4*) dalloc(K, (size_t) WMAX * d.fc.nb * 32 * 16), d.lx.ssn = falloc(K, (size_t) WMAX * d.fc.nb * 8), d.lx.un = falloc(K, WMAX);
        const size_t P = PIECE, W = WMAX;
        d.x = falloc(K, P * N), d.xn = falloc(K, P * N), d.cx = falloc(K, W * N), d.dyn = falloc(K, W * D2DYN), d.dynp = falloc(K, W * D2DYN * D2SEG);
        d.qkv = falloc(K, 6 * W * D2QKV), d.o = falloc(K, W * QC), d.gu = falloc(K, 6 * W * 2 * TP_FF), d.logits = falloc(K, W * vrows(c));
        d.ap = falloc(K, W * D2H * (D2WIN / WT + 3) * APART), d.half = falloc(K, P * N / 2), d.kvb = falloc(K, P * 2 * kv);
        d.tmp=(DK*)dalloc(K,W*DMAX*16*8);
        d.tv1 = falloc(K, W * D2TS * D2K), d.tv = falloc(K, 2 * W * D2K), d.gate = falloc(K, W * D2R), d.gatep = falloc(K, W * D2R * D2SEG);
        d.ti1 = (int*) falloc(K, W * D2TS * D2K), d.ti = (int*)(d.tv+W*D2K);
        K.wfeat = falloc(K, W * D2FC), K.rfeat = halloc(K, (size_t) M.tmax * D2FC);
        CK(cudaHostAlloc((void**) &htv[c], 2 * W * D2K * 4, cudaHostAllocPortable));
        hti[c]=reinterpret_cast<int*>(htv[c]+W*D2K);
        std::fprintf(stderr, "mg: drafter: card %d: %.2f GiB\n", c, (K.vram - v0) / 1073741824.0);
    }
    static constexpr int PIECE = 256;   // rows of a read chunk's features at a time
    Drafter(Model& m, Engine& e, const std::string& path) : M(m), E(e), g(path) {
        if (!g_il) throw std::runtime_error("mg: the drafter needs MG_LR=1");
        if (g.i("dflash.embedding_length") != N || g.i("dflash.block_count") != D2L || g.i("dflash.selector_rank") != D2R)
            throw std::runtime_error("mg: " + path + " is not Muse Glimmer 1.5's DFlash 2 drafter");
        auto book = [&](const char* n) {
            const auto& t = g.t(n);
            if (t.type != q4e::G_BF16 || t.ne[0] != D2R || t.ne[1] != VOCAB) throw std::runtime_error(std::string("mg: drafter: ") + n);
            const uint16_t* p = (const uint16_t*) t.data;
            return std::vector<uint16_t>(p, p + (size_t) D2R * VOCAB);
        };
        A = book("selector_predecessor.weight"), B = book("selector_successor.weight");
        CK(cudaHostAlloc((void**) &hx, N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hgate, (size_t) WMAX * D2R * 4, cudaHostAllocPortable));
        configure_draft_pipeline();
        all3([&](int c){load(c);});
        if (d2_setting("MG_DRAFT_KV_CHECK", 0, 0, 1)) {
            int saved;
            CK(cudaGetDevice(&saved));
            for (int c=0; c<VR; ++c) check_kv_pipeline(c);
            CK(cudaSetDevice(saved));
        }
        own_rows = R <= 0;
        R = own_rows ? 4 : std::max(2, std::min(R, WMAX));
        E.before_window = [this](int c) {
            if (inj > 0) inject_window(c, inj_hi, inj);
        };
    }
    int kv_mode = 0, kv_warps[WMAX + 1] = {};
    int draft_tiles[WMAX + 1][4] = {};
    static int d2_setting(const std::string& key, int fallback, int lo, int hi) {
        const char* s = env(key.c_str());
        if (!s) return fallback;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end || v < lo || v > hi)
            throw std::runtime_error("bad " + key);
        return int(v);
    }
    void configure_draft_pipeline() {
        static_assert(WMAX == 8 && D2L == 5 && SG_D2KV * WMAX * D2L <= PIECE);
        static_assert(Engine::QKV == 0 && Engine::WO == 1 && Engine::GU == 2 && Engine::WD == 3);
        kv_mode = d2_setting("MG_DRAFT_KV", 0, 0, 3);
        const int wpb = d2_setting("MG_DRAFT_KV_WARPS", 0, 1, 8);
        const char* const names[] = {"QKV", "O", "GU", "D"};
        for (int n = 1; n <= WMAX; ++n) {
            const auto width = std::to_string(n);
            kv_warps[n] = d2_setting("MG_DRAFT_KV_WARPS_" + width,
                                     wpb ? wpb : (n <= 2 ? 2 : 4), 1, 8);
            for (int k = 0; k < 4; ++k) {
                draft_tiles[n][k] = -21; // inherit fast4 / fast8, including benchmark overrides
                if (n != 4 && n != 6 && n != 8) continue;
                const std::string key = "MG_DRAFT_" + width + "_" + names[k];
                const int p = d2_setting(key, -21, -20, 39006);
                if (p > 20 && (p < 30000 || p % 100 > 6 || (p/100)%10 > 6 ||
                               (p >= 36000 && (p/100)%10 != 0)))
                    throw std::runtime_error("bad fold setting " + key);
                draft_tiles[n][k] = p;
            }
        }
    }
    void draft_product(Card& K, Engine::Kind kind, const Mat& m, float* y, int p) {
        if (p < 30000) { E.shared_product(K, kind, m, R, y, p); return; }
        switch (R) {
            case 4: E.fold<4>(K, kind, m, y, p); return;
            case 6: E.fold<6>(K, kind, m, y, p); return;
            case 8: E.fold<8>(K, kind, m, y, p); return;
            default: throw std::runtime_error("invalid DFlash fold width");
        }
    }
    // Short updates only. The five layers consume the same d.xn. K.st orders
    // the shared prep before all reads of K.lx and before its next overwrite.
    void pipeline_kv(Card& K, Dev& d, int pos0, int n, int method) {
        const int stride = 2 * d.nk * HD;
        const size_t ss = size_t(n) * stride;
        k_lrprep<0,NBD,1><<<n,1024,0,K.st>>>(d.xn, N, NBN, K.lx, size_t(n)*N);
        if (method >= 2) {
            const int b = kv_warps[n];
            const dim3 grid(cdiv(stride, 32*b), SG_D2KV, D2L);
            hmvT(n, [&](auto width) {
                k_d2_kv_product<decltype(width)::value><<<grid,32*b,0,K.st>>>(
                    d.batch, K.lx.xh, K.lx.ssn, K.lx.un, d.kvb, stride);
            });
        }
        if (method == 3) {
            k_d2_kv_heads<SG_D2KV><<<dim3(d.nk,n,D2L),HD,0,K.st>>>(
                d.batch, d.kvb, stride, pos0, THETA, ss);
            return;
        }
        for (int il = 0; il < D2L; ++il) {
            auto& L = d.L[il];
            float* dst = d.kvb + il * SG_D2KV * ss;
            if (method == 1) E.lr_T(K, Engine::D2KVK, L.kv, K.lx, n, dst, stride);
            k_d2_heads<SG_D2KV><<<dim3(d.nk,n),HD,0,K.st>>>(
                dst, stride, 0, L.qn, L.kn, pos0, THETA, L.K, L.V, ss);
        }
    }
    // Test only, run serially after loading and before the first request.
    // Compare every raw float part and every written half, with one guard row
    // on either side. Poison the destinations before each candidate so a
    // missing write cannot pass by reusing the reference.
    void check_kv_pipeline(int c) {
        CK(cudaSetDevice(c));
        auto& K = M.cards[c];
        auto& d = D[c];
        const int pitch = d.nk * HD, stride = 2*pitch;
        std::vector<float> x(size_t(WMAX)*N);
        for (size_t i=0; i<x.size(); ++i)
            x[i] = float(int((i*7919 + i/37*53) % 2047)-1023) / 1024.f;
        CK(cudaMemcpyAsync(d.xn, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice, K.st));
        for (int n=1; n<=WMAX; ++n) for (int pos : {37, 255*D2RING-1}) {
            const size_t ss = size_t(n)*stride, parts = ss*SG_D2KV;
            std::vector<float> floats(parts*D2L), ref_floats(floats.size());
            std::vector<uint16_t> ring(size_t(D2L)*stride*(n+2)), ref_ring(ring.size());
            for (int method=0; method<=3; ++method) {
                CK(cudaMemsetAsync(d.kvb, method ? 0xff : 0, floats.size()*sizeof(float), K.st));
                // Split the transfers at wrap to keep each copy in a single ring.
                auto transfer = [&](bool read) {
                    size_t off = 0;
                    for (auto& L : d.L) for (auto p : {L.K,L.V}) {
                        for (int j=-1; j<=n; ) {
                            const int row = (pos+j)%D2RING;
                            const int cnt = j<0 || j==n ? 1 : std::min(n-j,D2RING-row);
                            const size_t words = size_t(cnt)*pitch;
                            if (read) {
                                CK(cudaMemcpyAsync(ring.data()+off, p+size_t(row)*pitch,
                                    words*2, cudaMemcpyDeviceToHost, K.st));
                            } else {
                                const int byte = (j<0 || j==n) ? 0x55 : method ? 0xff : 0;
                                CK(cudaMemsetAsync(p+size_t(row)*pitch, byte, words*2, K.st));
                            }
                            off += words;
                            j += cnt;
                        }
                    }
                };
                transfer(false);
                if (method) pipeline_kv(K,d,pos,n,method);
                else for (int l=0; l<D2L; ++l) {
                    const auto& L = d.L[l];
                    float* dst = d.kvb + l*parts;
                    E.lr<0>(K,Engine::D2KVK,L.kv,d.xn,N,n,dst,stride);
                    k_d2_heads<SG_D2KV><<<dim3(d.nk,n),HD,0,K.st>>>(
                        dst,stride,0,L.qn,L.kn,pos,THETA,L.K,L.V,ss);
                }
                CK(cudaGetLastError());
                CK(cudaMemcpyAsync(floats.data(),d.kvb,floats.size()*sizeof(float),cudaMemcpyDeviceToHost,K.st));
                transfer(true);
                CK(cudaStreamSynchronize(K.st));
                if (!method) {
                    for (float v : floats) if (!std::isfinite(v)) throw std::runtime_error("invalid KV reference");
                    for (uint16_t v : ring) if ((v&0x7c00)==0x7c00) throw std::runtime_error("invalid ring reference");
                    ref_floats=floats;
                    ref_ring=ring;
                } else {
                    const bool bad = std::memcmp(floats.data(),ref_floats.data(),floats.size()*sizeof(float)) != 0;
                    if (bad || ref_ring!=ring) {
                        std::fprintf(stderr,"DFlash KV mismatch rank=%d n=%d pos=%d mode=%d %s\n",
                                     c,n,pos,method,bad?"projection":"ring");
                        throw std::runtime_error("DFlash KV parity");
                    }
                }
            }
        }
        for (auto& L : d.L) for (auto p : {L.K,L.V})
            CK(cudaMemsetAsync(p,0,size_t(D2RING)*pitch*sizeof(__half),K.st));
        CK(cudaMemsetAsync(d.xn,0,x.size()*sizeof(float),K.st));
        CK(cudaMemsetAsync(d.kvb,0,size_t(PIECE)*stride*sizeof(float),K.st));
        CK(cudaStreamSynchronize(K.st));
        std::fprintf(stderr,"DFlash KV rank=%d modes=1..3 n=1..%d normal+wrap projection/ring exact\n",c,WMAX);
    }
    // ---- the context
    void kv_of(Card& K, Dev& d, int pos0, int n) {   // d.xn: n rows (window: k_lr; a read's piece: the f16 products from K.xa16)
        const bool win = n <= WMAX;
        if (win && kv_mode && n > 0) {
            pipeline_kv(K,d,pos0,n,kv_mode);
            return;
        }
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            if (win) E.lr<0>(K, Engine::D2KVK, L.kv, d.xn, N, n, d.kvb, 2 * d.nk * HD);
            else gemm_q4k(L.kv.d, L.kv.rows, L.kv.nb, K.xa16, n, d.kvb, 2 * d.nk * HD, K.st);
            if (win) k_d2_heads<SG_D2KV><<<dim3(d.nk, n), HD, 0, K.st>>>(d.kvb, 2 * d.nk * HD, 0, L.qn, L.kn, pos0, THETA, L.K, L.V, (size_t) n * 2 * d.nk * HD);
            else k_d2_heads<1><<<dim3(d.nk, n), HD, 0, K.st>>>(d.kvb, 2 * d.nk * HD, 0, L.qn, L.kn, pos0, THETA, L.K, L.V);
        }
    }
    static constexpr float THETA = 500000.f;
    // Offline, synthetic greedy chat benchmarks only. No token text or IDs in logs.
    bool pair=env("MG_PAIR") && atoi(env("MG_PAIR"))!=0;
    bool shadow=env("MG_CHAT_SHADOW") && atoi(env("MG_CHAT_SHADOW"))!=0;
    int alternate=-1,first_pick=-1,pos_at=-1,allowed=0;
    float gap=0;
    int draft_route=env("MG_DRAFT_ROUTE")?std::atoi(env("MG_DRAFT_ROUTE")):0;
    int draft_route4=env("MG_DRAFT_ROUTE4")?std::atoi(env("MG_DRAFT_ROUTE4")):draft_route;
    template <int NSEG>
    void joinp(Card& K, int T, const float* dy, const float* b, float* x, const float* wn, float* xn) {
        const size_t ss = (size_t) T * N;
        const unsigned k=K.tk++;
#define DRAFT_REDUCE(R) k_d2_joinp<2,NSEG,R><<<T,1024,0,K.st>>>(K.part,ss,K.peers[0],K.peers[1],Xch{},k,K.c,dy,b,x,wn,xn)
        switch(T<=4 ? draft_route4 : draft_route){
            case 0: DRAFT_REDUCE(0);break;
            case 1: DRAFT_REDUCE(1);break;
            case 11: DRAFT_REDUCE(11);break;
            default: throw std::runtime_error("Unsupported MG_DRAFT_ROUTE");
        }
#undef DRAFT_REDUCE
    }
    void gather_fc(Card& K,Dev& d,int n,int seg){
        for(int t=0;t<n;t+=WMAX) {
            const int b=std::min(WMAX,n-t), nr=d.fc.rows;
            d3_gather_fc<<<b,1024,0,K.st>>>(d.half+t*nr,nr,K.c,seg,size_t(n)*nr,K.peers[0],K.peers[1],K.tk++,d.x+t*N);
        }
        k_rms_t<<<n,1024,0,K.st>>>(d.x,d.encn,d.xn,n>WMAX?K.xa16:nullptr,N,EPS);
    }
    void inject_window(int c, int pos0, int n) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        k_lrprep<0, D2FC / QK><<<n, 1024, 0, K.st>>>(K.wfeat, D2FC, d.fc.nb, d.lx);
        E.lr_T(K,Engine::D2FCK,d.fc,d.lx,n,d.half,d.fc.rows);
        gather_fc(K,d,n,E.seg[Engine::D2FCK]);
        kv_of(K, d, pos0, n);
    }
    // the last read chunk's rows [r0, T) (features in K.rfeat), the chunk at pos0
    void inject_chunk(int c, int pos0, int r0, int T) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        for (int a = r0; a < T; a += PIECE) {
            const int n = std::min(PIECE, T - a);
            gemm_q4k(d.fc.d,d.fc.rows,d.fc.nb,K.rfeat+size_t(a)*D2FC,n,d.half,d.fc.rows,K.st);
            gather_fc(K,d,n,1);
            kv_of(K, d, pos0 + a, n);
        }
        CK(cudaStreamSynchronize(K.st));
    }
    void injected(int a, int b) {   // rows [a, b) are now in the context
        if (a != inj_hi) inj_lo = a;
        inj_hi = b, top = std::max(top, b);
        inj_lo = std::max(inj_lo, top - D2RING);
    }
    // a read chunk of T tokens at pos0, the read ends at end: only what a later draft can see
    void after_chunk(int pos0, int T, int end) {
        flush();
        const int from = std::max(pos0, end - D2RING + 2 * WMAX), r0 = from - pos0;
        if (r0 >= T) return;
        all3([&](int c) { inject_chunk(c, pos0, r0, T); });
        injected(from, pos0 + T);
    }
    void before(int pos0, int T) {   // a window of T tokens at pos0: its features go behind the waiting rows; when they do not fit, those go into the context first
        inj = pend + T > WMAX || inj_hi + pend != pos0 ? pend : 0;
        E.wfrow = pend - inj;
    }
    void after() {   // the window is through
        if (inj > 0) done_pend();
        inj = 0;
    }
    void wrote(int pos0, int n) {   // the first n rows of the window at pos0 stay
        if (inj_hi + pend != pos0) inj_lo = inj_hi = pos0;   // (then none waits)
        pend += n;
    }
    void committed(int pos0, int n) {
        round_done(n);
        wrote(pos0, n);
    }
    void rewound(int p) {
        flush();
        if (p < inj_hi) inj_hi = p;
        if (inj_lo > inj_hi) inj_lo = inj_hi;
        if (p == 0) inj_lo = inj_hi = top = 0;
    }
    void flush() {
        if (pend <= 0) return;
        all3([&](int c) {
            CK(cudaSetDevice(c));
            inject_window(c, inj_hi, pend);
            CK(cudaStreamSynchronize(M.cards[c].st));
        });
        done_pend();
    }
    void done_pend() {
        if (pend > 0) injected(inj_hi, inj_hi + pend);
        pend = 0;
    }
    // ---- the block of R rows at P (the anchor's embedding in hx)
    template <class F> static void hmvT(int T, F f) {
        switch (T) {
            case 1: f(std::integral_constant<int, 1>()); break;
            case 2: f(std::integral_constant<int, 2>()); break;
            case 3: f(std::integral_constant<int, 3>()); break;
            case 4: f(std::integral_constant<int, 4>()); break;
            case 5: f(std::integral_constant<int, 5>()); break;
            case 6: f(std::integral_constant<int, 6>()); break;
            case 7: f(std::integral_constant<int, 7>()); break;
            default: f(std::integral_constant<int, 8>()); break;
        }
    }
    void hmvp(Card& K, const uint4* W, int rows, const float* x, int T, float* p) {   // p: D2SEG column parts
        hmvT(T, [&](auto n) { k_d2_hmv<decltype(n)::value><<<dim3(rows / 32, D2SEG), 32, 0, K.st>>>(W, rows, x, p); });
    }
    void hmv(Card& K, const uint4* W, int rows, const float* x, int T, float* p, float* y) {
        hmvp(K, W, rows, x, T, p);
        k_d2_seg<<<cdiv(rows * T, 256), 256, 0, K.st>>>(p, rows, T, y);
    }
    int fast4=env("MG_DRAFT_4")?atoi(env("MG_DRAFT_4")):0;
    int fast8=env("MG_DRAFT_8")?atoi(env("MG_DRAFT_8")):0;
    void block(int c, int P) {
        int opt=R==4?fast4:R==8?fast8:R==6&&mode==4?-20:0;
        if(opt < -20 || opt > 20)throw std::runtime_error("draft tile");
        auto choice = [&](Engine::Kind kind) {
            const int p = draft_tiles[R][kind];
            return p == -21 ? opt : p;
        };
        const int qtile = choice(Engine::QKV), otile = choice(Engine::WO);
        const int gtile = choice(Engine::GU), dtile = choice(Engine::WD);
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaMemcpyAsync(d.x, hx, N * 4, cudaMemcpyHostToDevice, K.st));
        k_d2_mask<<<cdiv((R - 1) * N, 256), 256, 0, K.st>>>(d.maskrow, R, d.x);
        const int lo = std::max({P - (D2WIN - 1), inj_lo, 0}), zb = lo / WT, S = (P + R - 1) / WT - zb + 1;
        const dim3 ag(S,d.nq/2);
        const int stride=(d.nq+2*d.nk)*HD;
        const float scale = 1.f / sqrtf((float) HD);
        mark(c,2);
        k_rms_t<<<R, 1024, 0, K.st>>>(d.x, d.L[0].an, d.xn, nullptr, N, EPS);
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            hmvp(K, L.pa, D2DYN, d.xn, R, d.dynp);
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.ab, d.dyn, K.lx);
            if(qtile)draft_product(K,Engine::QKV,L.qkv,d.qkv,qtile);else E.lr_T(K, Engine::QKV, L.qkv, K.lx, R, d.qkv, stride);
            k_d2_heads<SG_QKV><<<dim3(d.nq + d.nk, R), HD, 0, K.st>>>(d.qkv, stride, d.nq, L.qn, L.kn, P, THETA, L.K, L.V, (size_t) R * stride);
            if (R > 4) k_wattn<8, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, stride, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            else k_wattn<4, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, stride, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            tp_comb<<<dim3(R, d.nq), HD, 0, K.st>>>(d.ap, S, nullptr, 0, d.o, nullptr,d.nq*HD,0);
            if(otile){
                k_lrprep<0,26,1><<<R,1024,0,K.st>>>(d.o,d.nq*HD,L.o.nb,K.lx,size_t(R)*d.nq*HD);
                draft_product(K,Engine::WO,L.o,K.part,otile);
            }else E.lr<0>(K, Engine::WO, L.o, d.o, d.nq*HD, R, K.part, N);
            joinp<SG_O>(K, R, d.dyn, L.ab + 2 * N, d.x, L.fn, d.xn);
            hmvp(K, L.pf, D2DYN, d.xn, R, d.dynp);
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.fb, d.dyn, K.lx);
            if(gtile)draft_product(K,Engine::GU,L.gu,d.gu,gtile);else E.lr_T(K, Engine::GU, L.gu, K.lx, R, d.gu, 2*N);
            if(dtile){
                k_lrprep<1,26,4><<<R,1024,0,K.st>>>(d.gu,2*N,L.fd.nb,K.lx,size_t(R)*2*N);
                draft_product(K,Engine::WD,L.fd,K.part,dtile);
            }else E.lr<1>(K, Engine::WD, L.fd, d.gu, 2*N, R, K.part, N);
            joinp<SG_D>(K, R, d.dyn, L.fb + 2 * N, d.x, il + 1 < D2L ? d.L[il + 1].an : d.outn, d.xn);
            mark(c,il+3);
        }
        const float* hid = d.xn + N;
        const int n = R - 1, span = cdiv(vrows(c), D2TS);
        const int h=flow_d>>3;
        if(h>=1 && h<=4 && (n==3||n==7)){
            Engine::LrCfg f[]={ {1,4,4},{1,2,4},{1,4,4},{1,8,8},{2,8,8},{1,2,4},{1,4,4},{1,8,8} };
            k_lrprep<0,NBD,1><<<n,1024,0,K.st>>>(hid,N,K.out.nb,K.lx,size_t(n)*N);
            if(n==3)E.lr_go<3>(K,K.out,K.lx,d.logits,vrows(c),f[h&7],1);
            else E.lr_go<7>(K,K.out,K.lx,d.logits,vrows(c),f[h&7],1);
        }else E.lr<0>(K, Engine::HEAD, K.out, hid, N, n, d.logits, vrows(c));
        mark(c,8);
        bool early=flow_d&2;
        if(c==0&&early)hmv(K,d.sel,D2R,hid,n,d.gatep,d.gate);
        mark(c,9);
        if(flow_d&1){
            int parts=cdiv(vrows(c),2048);
            if(parts>DMAX)throw std::runtime_error("DFlash top scratch overflow");
            dtop<<<dim3(parts,n),1024,0,K.st>>>(d.logits,vrows(c),vbase(c),d.tmp,nullptr,nullptr,parts);
            dtop<<<dim3(1,n),1024,0,K.st>>>(d.logits,vrows(c),vbase(c),d.tmp,d.tv,d.ti,parts);
        }else{
        k_d2_top16<<<dim3(n, D2TS), 128, 0, K.st>>>(d.logits, nullptr, vrows(c), vrows(c), span, vbase(c), d.tv1, d.ti1);
        k_d2_top16<<<dim3(n, 1), 128, 0, K.st>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, 0, d.tv, d.ti);
        }
        mark(c,10);
        if(early) CK(cudaMemcpyAsync(htv[c],d.tv,size_t(WMAX+n)*D2K*4,cudaMemcpyDeviceToHost,K.st));
        else{
        CK(cudaMemcpyAsync(htv[c], d.tv, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaMemcpyAsync(hti[c], d.ti, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        }
        mark(c,11);
        if (c == 0) {
            if(!early)hmv(K, d.sel, D2R, hid, n, d.gatep, d.gate);
            CK(cudaMemcpyAsync(hgate, d.gate, (size_t) n * D2R * 4, cudaMemcpyDeviceToHost, K.st));
        }
    }
    // up to k drafts after the anchor (the pending token at P)
    int draft(int anchor, int P, int k, int* out, const std::vector<int>& hist = {}) {
        if(!env("FLOW_TEST"))flow_d=(flow_mask&1)?(R==4?choose4:R==8?choose8:0):0;
        if(variant)std::fill_n(sibling19,WMAX,-1);
        if(shadow||pair){alternate=-1;first_pick=-1;pos_at=P;allowed=k;}
        if (k <= 0 || P + R > M.ctx || inj_hi + pend != P || (off > 0 && !all)) return 0;
        const double t0 = now_s();
        // Only scan current committed text, excluding the anchor. No speculative
        // cache reads. Keep the same verification and context limits as serve.
        int at_copy=-1, matched=0;
        if ((plan.suffix || plan.bias>0) && !all && P==(int)hist.size()){
            for(int i=P-2;i>=std::max(0,P-4096);--i){
                if(hist[i]!=anchor)continue;
                int m=1;
                while(m<64 && m<=i && hist[i-m]==hist[P-m])++m;
                if(m>matched){matched=m;at_copy=i+1;}
            }
            if(matched<3)at_copy=-1;
            if(plan.suffix && matched>=plan.suffix && at_copy>=0){
                const int take=std::min({k,WMAX-1,P-at_copy,M.ctx-P-1});
                if(take>=4 && std::all_of(hist.begin()+at_copy,hist.begin()+at_copy+take,
                    [](int id){return id>=0 && id<VOCAB;})){
                    std::copy_n(hist.data()+at_copy,take,out);
                    last_d=0;last_nd=0;lastq.clear();last_cum=0;
                    ++rounds;offered+=take;
                    return take;
                }
            }
        }
        k = std::min(k, R - 1);
        deq_q4k_row(M.embd + (size_t) anchor * NBN * QB, NBN, hx);
        const int p0 = inj_hi, n = pend;
        if (n > 0) done_pend();
        all3([&](int c) {
            CK(cudaSetDevice(c));
            mark(c,0);
            if (n > 0) inject_window(c, p0, n);
            mark(c,1);
            block(c, P);
            mark(c,12);
            const double ts=flow_prof?now_s():0;
            CK(cudaStreamSynchronize(M.cards[c].st));
            if(flow_prof)wait_host[c]=(now_s()-ts)*1e6;
        });
        const double hoststart=flow_prof?now_s():0;
        top = std::max(top, P + R);
        int prev = anchor, nd = 0;
        lastq.clear();
        for (int e = 0; e < k; ++e) {
            float u[D2K], s[D2K], ag[D2R];
            int id[D2K];
            int at[VR]={};
            for(int j=0;j<D2K;++j) {
                int r=0;
                for(int c=1;c<VR;c++)
                    if(htv[c][e*D2K+at[c]]>htv[r][e*D2K+at[r]]) r=c;
                const int pos=e*D2K+at[r]++;
                u[j]=htv[r][pos]; id[j]=hti[r][pos];
            }
            const uint16_t* ar = A.data() + (size_t) prev * D2R;
            for (int r = 0; r < D2R; ++r) ag[r] = bf(ar[r]) * hgate[(size_t) e * D2R + r];
            int best = 0;
            if (id[0] < 0 || id[D2K - 1] < 0 || !std::isfinite(u[0]) || std::any_of(id,id+D2K,[](int i){return i<0||i>=VOCAB;})) {   // logits that are no numbers: no drafts, the window goes on alone
                if (!warned) std::fprintf(stderr, "mg: the drafter gave no valid logits at position %d\n", P), warned = true;
                break;
            }
            float sums[D2K]={};
            if(flow_d&4){
                // Interleave four candidates. Each dot still accumulates its 256 terms in order.
                for(int j=0;j<D2K;j+=4){
                    const uint16_t *b0=B.data()+size_t(id[j])*D2R,*b1=B.data()+size_t(id[j+1])*D2R,
                       *b2=B.data()+size_t(id[j+2])*D2R,*b3=B.data()+size_t(id[j+3])*D2R;
                    float t0=0,t1=0,t2=0,t3=0;
                    for(int r=0;r<D2R;r++){
                        t0+=ag[r]*bf(b0[r]);t1+=ag[r]*bf(b1[r]);t2+=ag[r]*bf(b2[r]);t3+=ag[r]*bf(b3[r]);
                    }
                    sums[j]=t0;sums[j+1]=t1;sums[j+2]=t2;sums[j+3]=t3;
                }
            }
            for (int j = 0; j < D2K; ++j) {
                const uint16_t* br = B.data() + (size_t) id[j] * D2R;
                float a = sums[j];
                if(!(flow_d&4))for (int r = 0; r < D2R; ++r) a += ag[r] * bf(br[r]);
                s[j] = u[j] + plan.selector*a;
                if(plan.bias>0 && at_copy>=0 && at_copy+e<P && id[j]==hist[at_copy+e])
                    s[j]+=plan.bias*std::min(1.f,(matched+e-2)*.25f);
                if (s[j] > s[best]) best = j;
            }
            if((shadow||pair) && (e==0 || variant)){
                int second=-1;
                for(int j=0;j<D2K;++j)if(id[j]!=id[best] && (second<0||s[j]>s[second]))second=j;
                if(second>=0){
                    if(!e){first_pick=id[best];alternate=id[second];gap=s[best]-s[second];}
                    if(variant){sibling19[e]=id[second];proposed19[e]=id[best];delta19[e]=s[best]-s[second];}
                }
            }
            float tot = 0.f;
            for (int j = 0; j < D2K; ++j) tot += expf(s[j] - s[best]);
            const float q = 1.f / tot;
            if (!all && q < qmin) break;
            lastq.push_back(q);
            prev = id[best];
            if(at_copy>=0 && (at_copy+e>=P || prev!=hist[at_copy+e]))at_copy=-1;
            out[nd++] = prev;
        }
        if (!all && qmin <= 0.f) {
            double exp = 1, best = offer_value(1,1);
            int bn = 0;
            last_cum = 1;
            for (int i = 0; i < nd; ++i) {
                double prob=stands(lastq[(size_t) i]);
                last_cum *= plan.conf==1?prob:std::pow(prob,(double)plan.conf);
                exp += last_cum;
                const double v = offer_value(exp,i+2);
                if (v > best) best = v, bn = i + 1;
            }
            nd = bn;

        }
        last_d = (now_s() - t0) * 1e3, last_nd = nd;
        t_draft += now_s() - t0;
        if(flow_prof)report(P,last_d*1000,(now_s()-hoststart)*1e6);
        ++rounds, offered += nd;
        return nd;
    }
};
