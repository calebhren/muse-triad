__global__ void __launch_bounds__(128) tp_qk(float* __restrict__ qkvg, int stride, const float* __restrict__ qw, const float* __restrict__ kw,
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
        float theta = (float) pos;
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
__global__ void __launch_bounds__(HD) tp_comb(const float* __restrict__ part, int S, const float* __restrict__ qkvg, int stride,
                                                  float* __restrict__ o, __half* __restrict__ o16, int width, int gate) {
    __shared__ float sm_[HD], sl_[HD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pp = part + ((size_t) t * S * QHC + h) * APART;
    if (d < S) sm_[d] = pp[(size_t) d * QHC * APART], sl_[d] = pp[(size_t) d * QHC * APART + 1];
    __syncthreads();
    float M = -INFINITY;
    for (int z = 0; z < S; ++z) M = fmaxf(M, sm_[z]);
    float l = 0.f, a = 0.f;
    for (int z = 0; z < S; ++z) {
        if (sl_[z] == 0.f) continue;
        const float w = expf(sm_[z] - M);
        l = fmaf(w, sl_[z], l);
        a = fmaf(w, pp[(size_t) z * QHC * APART + 2 + d], a);
    }
    a /= l;
    if (qkvg) {   // (null: no gate, the drafter)
        const float g = qkvg[(size_t) t * stride + gate + h * HD + d];
        a *= 1.f / (1.f + expf(-g));
    }
    const size_t i = (size_t) t * width + h * HD + d;
    if (o) o[i] = a;
    if (o16) o16[i] = __float2half(a);
}
__global__ void tp_silu(const float* __restrict__ gu, __half* __restrict__ h16, int T) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const size_t t = i / N, j = i % N;
    const float g = gu[t * 2 * N + j], u = gu[t * 2 * N + N + j];
    h16[i] = __float2half(g / (1.f + expf(-g)) * u);
}
// Each rank owns one contiguous third of the prefill token rows. The first
// inbox is both an input and the assembly buffer for the final f32 sum.
// No new storage, half conversion or arithmetic reordering.
__global__ void tp_pf_add(const float* __restrict__ local, float* __restrict__ a,
                          const float* __restrict__ b, int rank, int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) {
        const float m=local[i], o=a[i], z=b[i];
        a[i]=rank==0 ? (m+o)+z : rank==1 ? (o+m)+z : (o+z)+m;
    }
}
template <bool summed=false>
__global__ void __launch_bounds__(1024) tp_dma(const float* __restrict__ part, const float* __restrict__ other, const float* __restrict__ third, int c, float* __restrict__ x,
                                                   const float* __restrict__ pw, const float* __restrict__ wn, float* __restrict__ xa,
                                                   __half* __restrict__ xa16) {
    __shared__ float red[32];
    const size_t row = (size_t) blockIdx.x * N;
    constexpr int PT = (N + 1023) / 1024;
    float s[PT], ss = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        s[j] = 0.f;
        if (i < N) {
            if constexpr (summed) s[j]=other[row+i];
            else {
                const float o = other[row + i], m = part[row + i];
                const float z=third[row+i];
                s[j]=c==0 ? (m+o)+z : c==1 ? (o+m)+z : (o+z)+m;
            }
            ss = fmaf(s[j], s[j], ss);
        }
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + EPS_POST);
    float ss2 = 0.f;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            s[j] = x[row + i] + s[j] * sc * pw[i];
            x[row + i] = s[j];
            ss2 = fmaf(s[j], s[j], ss2);
        }
    }
    const float sc2 = rsqrtf(block_sum(ss2, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) {
            const float v = s[j] * sc2 * wn[i];
            if (xa) xa[row + i] = v;
            if (xa16) xa16[row + i] = __float2half(v);
        }
    }
}
template <int W, int NSEG>
__global__ void __launch_bounds__(1024) tp_join(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
        x_send<W>(Z.send, XW.send, slot + i, v[j], k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W],z[W];
        x_recv<W>(Z.recv,XW.recv,slot+i,z,k);
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float m=v[j][w];
            v[j][w]=c==0 ? (m+o[w])+z[w] : c==1 ? (o[w]+m)+z[w] : (o[w]+z[w])+m;
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    lr_store(P, t, NBN, u, on, lo, hi, mx);
}

template <int W, int NSEG, int ROUTE>
__global__ void __launch_bounds__(1024) tp_bridge(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    // Rank 1 is alone behind PHB. Owners 0 and 2 share a PCIe switch.
    // The choice is uniform within a warp. Each thread sees the same
    // owner for all of its packets. No other warp needs to run to post
    // the matching input on a peer once its CTA is resident.
    const int owner=2*(ROUTE==2 ? (t&1) : ROUTE==3 ? ((u>>8)&1) :
        ROUTE==4 ? (((u>>5)^t)&1) : ROUTE==5 ? ((u>>6)&1) :
        ROUTE==6 ? (((u>>7)^t)&1) : ROUTE==7 ? (((u>>9)^t)&1) : ((u>>5)&1));
    XchF link=owner ? Z : X;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        if(c!=owner) x_send<W>(link.send,nullptr,slot+i,v[j],k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        if(c==owner) {
            float o[W],z[W];
            // Consume the short link first. Never reassociate (r0+r1)+r2.
            if constexpr(ROUTE==10||ROUTE==11){
                // Both peers have posted in this warp's owner lane. Poll the
                // matching 64-bit slots together. Same sentinel and reset rules.
                static_assert(W==2);
                auto x=(volatile unsigned long long*)(X.recv+slot+i);
                auto y=(volatile unsigned long long*)(Z.recv+slot+i);
                const long long start=clock64();
                unsigned long long a=*x,b=*y;
                while(unsigned(a)==XNIL||unsigned(a>>32)==XNIL||unsigned(b)==XNIL||unsigned(b>>32)==XNIL){
                    a=*x;b=*y;if(clock64()-start>30000000000LL)__trap();
                }
                o[0]=__uint_as_float(unsigned(a));o[1]=__uint_as_float(unsigned(a>>32));
                z[0]=__uint_as_float(unsigned(b));z[1]=__uint_as_float(unsigned(b>>32));
                *x=~0ull;*y=~0ull;
            }else if((c==0)!=(ROUTE==8)) {
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
            }else{
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
            }
#pragma unroll
            for(int w=0;w<W;w++) {
                const float m=v[j][w];
                v[j][w]=c==0?(m+o[w])+z[w]:(o[w]+z[w])+m;
            }
            if((ROUTE==9||ROUTE==11)&&c==2){
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
            }else{
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
            }
        } else {
            x_recv<W>(link.recv,nullptr,slot+i,v[j],k);
        }
#pragma unroll
        for(int w=0;w<W;w++) sq=fmaf(v[j][w],v[j][w],sq);
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    lr_store(P, t, NBN, u, on, lo, hi, mx);
}

template <int W, int NSEG, bool POLL, bool PACK>
__global__ void __launch_bounds__(1024) tp_swjoin(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
        x_send<W>(Z.send, XW.send, slot + i, v[j], k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W],z[W];
        if constexpr(POLL){
                static_assert(W==2);
                auto x=(volatile unsigned long long*)(X.recv+slot+i);
                auto y=(volatile unsigned long long*)(Z.recv+slot+i);
                const long long start=clock64();
                unsigned long long a=*x,b=*y;
                while(unsigned(a)==XNIL||unsigned(a>>32)==XNIL||unsigned(b)==XNIL||unsigned(b>>32)==XNIL){
                    a=*x;b=*y;if(clock64()-start>30000000000LL)__trap();
                }
                o[0]=__uint_as_float(unsigned(a));o[1]=__uint_as_float(unsigned(a>>32));
                z[0]=__uint_as_float(unsigned(b));z[1]=__uint_as_float(unsigned(b>>32));
                *x=~0ull;*y=~0ull;
        }else{
        x_recv<W>(Z.recv,XW.recv,slot+i,z,k);
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float m=v[j][w];
            v[j][w]=c==0 ? (m+o[w])+z[w] : c==1 ? (o[w]+m)+z[w] : (o[w]+z[w])+m;
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    if constexpr(PACK) sw_store(P,t,NBN,u,on,lo,hi,mx);
    else lr_store(P,t,NBN,u,on,lo,hi,mx);
}

template <int W, int NSEG, int ROUTE>
__global__ void __launch_bounds__(1024) tp_swbridge(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    // Rank 1 is alone behind PHB. Owners 0 and 2 share a PCIe switch.
    // The choice is uniform within a warp. Each thread sees the same
    // owner for all of its packets. No other warp needs to run to post
    // the matching input on a peer once its CTA is resident.
    const int owner=2*(ROUTE==2 ? (t&1) : ROUTE==3 ? ((u>>8)&1) :
        ROUTE==4 ? (((u>>5)^t)&1) : ROUTE==5 ? ((u>>6)&1) :
        ROUTE==6 ? (((u>>7)^t)&1) : ROUTE==7 ? (((u>>9)^t)&1) : ((u>>5)&1));
    XchF link=owner ? Z : X;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        if(c!=owner) x_send<W>(link.send,nullptr,slot+i,v[j],k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        if(c==owner) {
            float o[W],z[W];
            // Consume the short link first. Never reassociate (r0+r1)+r2.
            if constexpr(ROUTE==10||ROUTE==11){
                // Both peers have posted in this warp's owner lane. Poll the
                // matching 64-bit slots together. Same sentinel and reset rules.
                static_assert(W==2);
                auto x=(volatile unsigned long long*)(X.recv+slot+i);
                auto y=(volatile unsigned long long*)(Z.recv+slot+i);
                const long long start=clock64();
                unsigned long long a=*x,b=*y;
                while(unsigned(a)==XNIL||unsigned(a>>32)==XNIL||unsigned(b)==XNIL||unsigned(b>>32)==XNIL){
                    a=*x;b=*y;if(clock64()-start>30000000000LL)__trap();
                }
                o[0]=__uint_as_float(unsigned(a));o[1]=__uint_as_float(unsigned(a>>32));
                z[0]=__uint_as_float(unsigned(b));z[1]=__uint_as_float(unsigned(b>>32));
                *x=~0ull;*y=~0ull;
            }else if((c==0)!=(ROUTE==8)) {
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
            }else{
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
            }
#pragma unroll
            for(int w=0;w<W;w++) {
                const float m=v[j][w];
                v[j][w]=c==0?(m+o[w])+z[w]:(o[w]+z[w])+m;
            }
            if((ROUTE==9||ROUTE==11)&&c==2){
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
            }else{
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
            }
        } else {
            x_recv<W>(link.recv,nullptr,slot+i,v[j],k);
        }
#pragma unroll
        for(int w=0;w<W;w++) sq=fmaf(v[j][w],v[j][w],sq);
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    sw_store(P, t, NBN, u, on, lo, hi, mx);
}


// Same 1024 lanes, shuffle tree and warp-0 lane-0 answer as block_sum and
// block_max.  Every warp repeats the second shuffle tree, using a separate
// shared strip per reduction so no overwrite barrier is needed. The last
// barrier also publishes every thread's sx writes to the packer.
template<bool MAXIMUM>
__device__ __forceinline__ float flow_fold(float v,float *red){
    const int lane=threadIdx.x&31;
    if constexpr(MAXIMUM){
#pragma unroll
        for(int s=16;s;s>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,s));
    }else v=warp_sum(v);
    if(lane==0)red[threadIdx.x>>5]=v;
    __syncthreads();
    v=red[lane];
    if constexpr(MAXIMUM){
#pragma unroll
        for(int s=16;s;s>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,s));
    }else v=warp_sum(v);
    return __shfl_sync(0xffffffffu,v,0);
}
// Aligned weights and own residual pair, both read once. Issue after
// peer stores and before polling, keeping remote store scheduling intact.
__device__ __forceinline__ void flow_load2(const float *ptr,float* dst){
    float a,b;
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(a),"=f"(b) : "l"(ptr) : "memory");
    dst[0]=a;dst[1]=b;
}

// Gather up to B pairs per thread before examining sentinels. All peers have
// posted their contribution first. Only the consumer resets a received slot.
template<int B,bool TWO>
__device__ __forceinline__ void flow_inbox(float *X,float *Z,size_t off,int first,int u,
                      unsigned long long (&a)[B],unsigned long long (&b)[B]){
    const long long start=clock64();
    bool missing;
    do {
#pragma unroll
        for(int j=0;j<B;++j){
            int i=2*(u+1024*(first+j));
            if(i<N){
                a[j]=*(volatile unsigned long long*)(X+off+i);
                if constexpr(TWO)b[j]=*(volatile unsigned long long*)(Z+off+i);
            }
        }
        missing=false;
#pragma unroll
        for(int j=0;j<B;j++){
            if(2*(u+1024*(first+j))<N){
                missing |= (unsigned(a[j])==XNIL)|(unsigned(a[j]>>32)==XNIL);
                if constexpr(TWO)missing |= (unsigned(b[j])==XNIL)|(unsigned(b[j]>>32)==XNIL);
            }
        }
        if(clock64()-start>30000000000LL)__trap();
    }while(missing);
#pragma unroll
    for(int j=0;j<B;j++){
        int i=2*(u+1024*(first+j));
        if(i<N){
            *(volatile unsigned long long*)(X+off+i)=~0ull;
            if constexpr(TWO)*(volatile unsigned long long*)(Z+off+i)=~0ull;
        }
    }
}
template <int W, int NSEG, bool POLL, bool PACK, int FLOW>
__global__ void __launch_bounds__(1024) tp_flowjoin(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    static_assert(W==2 && N%2==0);
    __shared__ float red[96];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        if(FLOW==3 && c==2){
        x_send<W>(Z.send, XW.send, slot + i, v[j], k);
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
        }else{
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
        x_send<W>(Z.send, XW.send, slot + i, v[j], k);
        }
    }
    float prior[J][W],gain[J][W],norm[J][W];
    if constexpr(FLOW>=2){
#pragma unroll
        for(int j=0;j<J;++j){
            const int i=W*(u+1024*j);
            if(i<N){
                flow_load2(x+row+i,prior[j]);
                flow_load2(pw+i,gain[j]);
                flow_load2(wn+i,norm[j]);
            }
        }
    }

    if constexpr(FLOW>=4){
    constexpr int B=FLOW==4?2:4;
    static_assert(J==4);
#pragma unroll
    for(int first=0;first<J;first+=B){
        unsigned long long a[B],b[B];
        if(true)flow_inbox<B,true>(X.recv,Z.recv,slot,first,u,a,b);
        
#pragma unroll
        for(int j=0;j<B;j++){
            const int q=first+j,i=2*(u+1024*q);
            if(i>=N)continue;
#pragma unroll
            for(int w=0;w<2;w++){
                const float o=__uint_as_float(unsigned(a[j]>>(32*w)));
                if(true){
                    const float z=__uint_as_float(unsigned(b[j]>>(32*w))),m=v[q][w];
                    v[q][w]=c==0?(m+o)+z:c==1?(o+m)+z:(o+z)+m;
                }else v[q][w]=o;
                sq=fmaf(v[q][w],v[q][w],sq);
            }
            
        }
    }
    }else{
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W],z[W];
        if constexpr(POLL){
                static_assert(W==2);
                auto x=(volatile unsigned long long*)(X.recv+slot+i);
                auto y=(volatile unsigned long long*)(Z.recv+slot+i);
                const long long start=clock64();
                unsigned long long a=*x,b=*y;
                while(unsigned(a)==XNIL||unsigned(a>>32)==XNIL||unsigned(b)==XNIL||unsigned(b>>32)==XNIL){
                    a=*x;b=*y;if(clock64()-start>30000000000LL)__trap();
                }
                o[0]=__uint_as_float(unsigned(a));o[1]=__uint_as_float(unsigned(a>>32));
                z[0]=__uint_as_float(unsigned(b));z[1]=__uint_as_float(unsigned(b>>32));
                *x=~0ull;*y=~0ull;
        }else{
        x_recv<W>(Z.recv,XW.recv,slot+i,z,k);
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float m=v[j][w];
            v[j][w]=c==0 ? (m+o[w])+z[w] : c==1 ? (o[w]+m)+z[w] : (o[w]+z[w])+m;
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    }
    const float sc = rsqrtf(flow_fold<false>(sq,red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if constexpr(FLOW>=2) v[j][w]=prior[j][w]+v[j][w]*sc*gain[j][w];
            else v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(flow_fold<false>(sq,red+32) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * (FLOW>=2?norm[j][w]:wn[i + w]);
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = flow_fold<true>(mx,red+64);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    if constexpr(PACK) sw_store(P,t,NBN,u,on,lo,hi,mx);
    else lr_store(P,t,NBN,u,on,lo,hi,mx);
}

template <int W, int NSEG, int ROUTE, int FLOW>
__global__ void __launch_bounds__(1024) tp_flowbridge(const float* __restrict__ part, size_t ss, XchF X, XchF Z, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    static_assert(W==2 && N%2==0);
    __shared__ float red[96];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    // Rank 1 is alone behind PHB. Owners 0 and 2 share a PCIe switch.
    // The choice is uniform within a warp. Each thread sees the same
    // owner for all of its packets. No other warp needs to run to post
    // the matching input on a peer once its CTA is resident.
    const int owner=2*(ROUTE==2 ? (t&1) : ROUTE==3 ? ((u>>8)&1) :
        ROUTE==4 ? (((u>>5)^t)&1) : ROUTE==5 ? ((u>>6)&1) :
        ROUTE==6 ? (((u>>7)^t)&1) : ROUTE==7 ? (((u>>9)^t)&1) : ((u>>5)&1));
    XchF link=owner ? Z : X;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        if(c!=owner) x_send<W>(link.send,nullptr,slot+i,v[j],k);
    }
    float prior[J][W],gain[J][W],norm[J][W];
    if constexpr(FLOW>=2){
#pragma unroll
        for(int j=0;j<J;++j){
            const int i=W*(u+1024*j);
            if(i<N){
                flow_load2(x+row+i,prior[j]);
                flow_load2(pw+i,gain[j]);
                flow_load2(wn+i,norm[j]);
            }
        }
    }

    if constexpr(FLOW>=4){
    constexpr int B=FLOW==4?2:4;
    static_assert(J==4);
#pragma unroll
    for(int first=0;first<J;first+=B){
        unsigned long long a[B],b[B];
        if(c==owner)flow_inbox<B,true>(X.recv,Z.recv,slot,first,u,a,b);
        else flow_inbox<B,false>(link.recv,nullptr,slot,first,u,a,b);
#pragma unroll
        for(int j=0;j<B;j++){
            const int q=first+j,i=2*(u+1024*q);
            if(i>=N)continue;
#pragma unroll
            for(int w=0;w<2;w++){
                const float o=__uint_as_float(unsigned(a[j]>>(32*w)));
                if(c==owner){
                    const float z=__uint_as_float(unsigned(b[j]>>(32*w))),m=v[q][w];
                    v[q][w]=c==0?(m+o)+z:c==1?(o+m)+z:(o+z)+m;
                }else v[q][w]=o;
                sq=fmaf(v[q][w],v[q][w],sq);
            }
            if(c==owner){
                if(c==2){x_send<W>(Z.send,nullptr,slot+i,v[q],k);x_send<W>(X.send,nullptr,slot+i,v[q],k);}
                else{x_send<W>(X.send,nullptr,slot+i,v[q],k);x_send<W>(Z.send,nullptr,slot+i,v[q],k);}
            }
        }
    }
    }else{
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        if(c==owner) {
            float o[W],z[W];
            // Consume the short link first. Never reassociate (r0+r1)+r2.
            if constexpr(ROUTE==10||ROUTE==11){
                // Both peers have posted in this warp's owner lane. Poll the
                // matching 64-bit slots together. Same sentinel and reset rules.
                static_assert(W==2);
                auto x=(volatile unsigned long long*)(X.recv+slot+i);
                auto y=(volatile unsigned long long*)(Z.recv+slot+i);
                const long long start=clock64();
                unsigned long long a=*x,b=*y;
                while(unsigned(a)==XNIL||unsigned(a>>32)==XNIL||unsigned(b)==XNIL||unsigned(b>>32)==XNIL){
                    a=*x;b=*y;if(clock64()-start>30000000000LL)__trap();
                }
                o[0]=__uint_as_float(unsigned(a));o[1]=__uint_as_float(unsigned(a>>32));
                z[0]=__uint_as_float(unsigned(b));z[1]=__uint_as_float(unsigned(b>>32));
                *x=~0ull;*y=~0ull;
            }else if((c==0)!=(ROUTE==8)) {
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
            }else{
                x_recv<W>(X.recv,nullptr,slot+i,o,k);
                x_recv<W>(Z.recv,nullptr,slot+i,z,k);
            }
#pragma unroll
            for(int w=0;w<W;w++) {
                const float m=v[j][w];
                v[j][w]=c==0?(m+o[w])+z[w]:(o[w]+z[w])+m;
            }
            if(FLOW==3 && c==2){
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
            }else{
                x_send<W>(X.send,nullptr,slot+i,v[j],k);
                x_send<W>(Z.send,nullptr,slot+i,v[j],k);
            }
        } else {
            x_recv<W>(link.recv,nullptr,slot+i,v[j],k);
        }
#pragma unroll
        for(int w=0;w<W;w++) sq=fmaf(v[j][w],v[j][w],sq);
    }
    }
    const float sc = rsqrtf(flow_fold<false>(sq,red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if constexpr(FLOW>=2) v[j][w]=prior[j][w]+v[j][w]*sc*gain[j][w];
            else v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(flow_fold<false>(sq,red+32) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * (FLOW>=2?norm[j][w]:wn[i + w]);
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = flow_fold<true>(mx,red+64);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    sw_store(P, t, NBN, u, on, lo, hi, mx);
}

__global__ void __launch_bounds__(HD) tp_comb8(const float* __restrict__ part, int S, const float* __restrict__ q, int stride,
                                                  float* __restrict__ o, int width, int gate) {
    const int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    const float* pp=part+((size_t)t*S*QHC+h)*APART;
    __shared__ float mx[9],ls[9];
    if(d<S){const float* x=pp+(size_t)d*QHC*APART;mx[d]=x[0];ls[d]=x[1];}
    float vals[9];
#pragma unroll
    for(int z=0;z<9;z++) vals[z]=z<S?__ldg(pp+(size_t)z*QHC*APART+2+d):0.f;
    float gatev=q[(size_t)t*stride+gate+h*HD+d];
    __syncthreads();
    float M=-INFINITY;
#pragma unroll
    for(int z=0;z<9;z++)if(z<S)M=fmaxf(M,mx[z]);
    float l=0.f,a=0.f;
#pragma unroll
    for(int z=0;z<9;z++)if(z<S && ls[z]!=0.f){
        const float w=expf(mx[z]-M);
        l=fmaf(w,ls[z],l);a=fmaf(w,vals[z],a);
    }
    a/=l;a*=1.f/(1.f+expf(-gatev));
    o[(size_t)t*width+h*HD+d]=a;
}
