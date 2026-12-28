// Third logical device = physical middle P100. Keep both original GQA owners,
// down projections, row scales and reduction trees. Each owner computes the
// first 6656 of its 9984 neurons. Device 2 takes the other 3328 from each.
constexpr int LOCAL = FF / 3, TAIL = FFC - LOCAL;
static_assert(LOCAL == N && 2 * TAIL == LOCAL && TAIL % 128 == 0);
constexpr size_t PACK = NBN * (32 * sizeof(uint4) + 8 * sizeof(float)) + sizeof(float);
static LrX packed(void* base, int n) {
    uint4* x = (uint4*)base;
    float* ss = (float*)(x + n * NBN * 32);
    return {x, ss, ss + n * NBN * 8};
}

struct Third {
    Card card{};
    void *src = nullptr, *dst = nullptr;
    float* tail[REF_RANKS]{};
    cudaEvent_t ready[2]{}, done[2][2]{};
    unsigned seq[REF_RANKS][2]{};
    std::atomic<unsigned> posted[2]{}, consumed[2]{};
};

static Mat gu_shard(Card& k, const q4e::GTensor& g, const q4e::GTensor& u, int c) {
    if (g.ne[0] != N || u.ne[0] != N || g.ne[1] != FF || u.ne[1] != FF)
        throw std::runtime_error("threeway: unexpected FFN matrix");
    if (c == 2) return up_cat(k, {{&g, LOCAL, TAIL}, {&g, FFC+LOCAL, TAIL},
                                  {&u, LOCAL, TAIL}, {&u, FFC+LOCAL, TAIL}});
    return up_cat(k, {{&g, c*FFC, LOCAL}, {&u, c*FFC, LOCAL}});
}

static void third_init(Model& M, int layers, int first = 0) {
    auto& A = *M.third;
    int count;
    CK(cudaGetDeviceCount(&count));
    if (count != 3 || !g_il || (env("MG_XDMA") && !std::atoi(env("MG_XDMA"))))
        throw std::runtime_error("threeway requires 3 visible GPUs ordered 0,2,1 and MG_LR=MG_XDMA=1");
    for (int c=0; c<3; ++c) {
        CK(cudaSetDevice(c));
        for (int p=0; p<3; ++p) if (p!=c) {
            int ok;
            CK(cudaDeviceCanAccessPeer(&ok,c,p));
            if (!ok) throw std::runtime_error("threeway requires P2P on every link");
            auto err = cudaDeviceEnablePeerAccess(p,0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else CK(err);
        }
        if (c < 2) A.tail[c] = falloc(M.cards[c], WMAX * TAIL);
        if (!c) {
            A.src = dalloc(M.cards[0], PACK * WMAX);
            for (auto& e:A.ready) CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
        }
    }
    Card& D = A.card;
    D.c=2;
    for (int s=0; s<2; ++s) {
        CK(cudaStreamCreateWithFlags(&D.hs[s], cudaStreamNonBlocking));
        for (auto& e:A.done[s]) CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    }
    D.st = D.hs[0];
    A.dst = dalloc(D, PACK * WMAX);
    D.xa16 = halloc(D, size_t(M.tmax+128)*N);
    D.gu = falloc(D, size_t(std::max(M.tmax,WMAX*SG_GU))*2*LOCAL);
    D.L.resize(layers);
    for (int i=0; i<layers; ++i) {
        auto key = "blk." + std::to_string(first+i) + ".ffn_";
        D.L[i].gu = gu_shard(D,M.g.t(key+"gate.weight"),M.g.t(key+"up.weight"),2);
        // The original short prefill decoder is chosen per half-matrix.
        // If any new shard needs wide decoding, fail closed, avoiding a
        // change in dispatch in either half. MG_PF3=3 is always wide.
        if (g_pf3 != 3 && g_pf3 > 0 && (is_wide(D.L[i].gu.d) ||
            is_wide(M.cards[0].L[i].gu.d) || is_wide(M.cards[1].L[i].gu.d)))
            throw std::runtime_error("threeway: wide gate/up, set MG_PF3=3 for both runs");
    }
    std::fprintf(stderr,"threeway: logical 2 %.3f GiB, %d layers, %d + %d + %d gate/up, P2P\n",
                 D.vram / 1073741824.,layers,LOCAL,LOCAL,LOCAL);
    CK(cudaSetDevice(0));
}

// Each warp writes aligned pairs to just one owner. For decode retain the
// original FP32 activation until its owner's 9984-wide scale is determined.
template<bool DECODE>
__global__ void k_tail(const float* gu,int n,float* a,float* b,__half* ha,__half* hb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n*LOCAL/2) return;
    int t = i/(LOCAL/2), j = 2*i%LOCAL, c = j/TAIL;
    float v[2];
#pragma unroll
    for(int k=0;k<2;k++) {
        int idx = t*2*LOCAL+j+k;
        float g=gu[idx], u=gu[idx+LOCAL];
#pragma unroll
        for(int s=1; s<(DECODE?SG_GU:1); ++s) {
            g+=gu[idx+s*n*2*LOCAL];
            u+=gu[idx+LOCAL+s*n*2*LOCAL];
        }
        v[k]=g/(1.f+expf(-g))*u;
    }
    if constexpr (DECODE) {
        auto out = (unsigned long long*)((c?b:a) + t*TAIL+j%TAIL);
        *out = ((unsigned long long)__float_as_uint(v[1])<<32) | __float_as_uint(v[0]);
    } else {
        auto out = (__half2*)((c?hb:ha) + t*FFC+LOCAL+j%TAIL);
        *out = __floats2half2_rn(v[0],v[1]);
    }
}
__global__ void k_local16(const float* gu,__half* h,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*LOCAL) return;
    int t=i/LOCAL, j=i%LOCAL;
    float g=gu[t*2*LOCAL+j],u=gu[t*2*LOCAL+LOCAL+j];
    h[t*FFC+j]=__float2half(g/(1.f+expf(-g))*u);
}

