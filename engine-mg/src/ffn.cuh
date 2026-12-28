// Fixed FFN geometry. Both projections have exactly 26 Q4_K blocks
// split at 0,6,13,19,26. Preserve each segment's original output slot.
// Store x in [block][token][word] order for contiguous writes, followed
// by warp-uniform reads. Every thread participates in the staging barrier.
template<int TT,int RL,int WPB,int MINCT=1,int UQ=4>
__global__ void __launch_bounds__(WPB*32,MINCT) k_ff(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order){
    constexpr int nb=26,NT=32*WPB;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && N%(32*WPB*RL)==0);
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    const int g0=(blockIdx.x*WPB+(tid>>5))*RL;
    const int seg=int(blockIdx.y)^order,bb=seg*26/4,nt=6+(seg&1);
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, g0+r, bb+ib, 1 + 2 * q, lane);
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[(ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

// Reuse a single kernel for all four projections in a wide verification layer.
template<int TT,int RL,int WPB,int MINCT=1,int UQ=4>
__global__ void __launch_bounds__(WPB*32,MINCT) k_wideff(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    constexpr int NT=32*WPB;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    const int g0=(blockIdx.x*WPB+(tid>>5))*RL;
    const int seg=int(blockIdx.y)^order,bb=nb*seg/divisions,nt=nb*(seg+1)/divisions-bb;
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    if(g0>=ldy/32)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, g0+r, bb+ib, 1 + 2 * q, lane);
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[(ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

// Reuse a single kernel for all four projections in a wide verification layer.
template<int TT,int RL,int WPB,int MINCT=1,int UQ=4>
__global__ void __launch_bounds__(WPB*32,MINCT) k_banked(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    constexpr int NT=32*WPB;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    const int g0=(blockIdx.x*WPB+(tid>>5))*RL;
    const int seg=int(blockIdx.y)^order,bb=nb*seg/divisions,nt=nb*(seg+1)/divisions-bb;
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    if(g0>=ldy/32)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, g0+r, bb+ib, 1 + 2 * q, lane);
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[(ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

// Wide projection with independently sized CTAs and 32-bit block offsets.
template<int TT,int RL,int MAXW,int UQ, bool PREF>
__global__ void __launch_bounds__(MAXW*32,1) k_strip(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    const int NT=int(blockDim.x), WPB=NT>>5;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    const int g0=(int(blockIdx.x)*WPB+(tid>>5))*RL;
    const int seg=int(blockIdx.y)^order;
    // All segment boundaries remain the reference floor divisions.
    const int bb=divisions==4?((nb*seg)>>2):nb*seg/6;
    const int nt=(divisions==4?((nb*(seg+1))>>2):nb*(seg+1)/6)-bb;
    const int n=nt*TT;
    // Valid groups are always a multiple of two. With the last CTA
    // partly full, inactive warps help load x before returning.
    uint4 first[RL];
    if constexpr(PREF) {
#pragma unroll
        for(int r=0;r<RL;r++) first[r]=__ldg(il32(W,nb,min(g0+r,ldy/32-1),bb,0,lane));
    }
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    if(g0>=ldy/32)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = (PREF && ib==0)?first[r]:__ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = W+(((g0+r)*nb+bb+ib)*9+1+2*q)*32+lane;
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[(ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

// One code path for the four 8-row projections. Only CTA width and staging change.
template<int TT,int RL,int MX,int UQ,bool PACK>
__global__ void __launch_bounds__(MX*32,1) k_flex8(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    const int NT=blockDim.x, WPB=NT/32;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    const int g0=(int(blockIdx.x)*WPB+(tid>>5))*RL;
    const int seg=int(blockIdx.y)^order;
    const int bb=divisions==4 ? (nb*seg)>>2 : nb*seg/6;
    const int nt=(divisions==4 ? (nb*(seg+1))>>2 : nb*(seg+1)/6)-bb;
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[PACK ? ((v/TT*32+(i&31))*TT+t) : i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    if(g0>=ldy/32)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = W+(((g0+r)*nb+bb+ib)*9+1+2*q)*32+lane;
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[PACK ? ((ib*32+8*q+wi)*TT+t) : (ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

template<int TT,int MODE>
__global__ void __launch_bounds__(512,1) k_fold_short(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    static_assert(TT>=1 && TT<=4 && MODE>=1 && MODE<=4);
    constexpr int RL=1, UQ=MODE==4?2:4, PACK=TT==2?2:0;
    constexpr bool EARLY=(MODE!=3), QUARTER=(MODE==2 || MODE==4);
    const int NT=blockDim.x, WPB=NT/32;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    int x=blockIdx.x,active=WPB,seg=int(blockIdx.y)^order;
    if(order>=2){
        // 416 IL32 groups for gate/up, 208 for down. For every 416
        // groups at RL=2, launch 30 seven-warp and 26 eight-warp CTAs.
        const int units=(ldy==2*N?4:2)/RL;
        const int wave=x/(28*units);
        int i=x%(28*units);
        if(order==3){i=(i+15*units)%(28*units);}
        seg=(i<15*units)+2*wave;
        active=(seg&1)?7:8;
        x=i<15*units?i:i-15*units;
    }
    const int g0=(x*active+(tid>>5))*RL;
    constexpr int G=TT&-TT;
    // Supported shapes: 26 blocks split six ways (QKV), 26, 6 or 4
    // split four ways (GU, WD, WO). Keep each original segment boundary.
    const unsigned sg=unsigned(seg);
    const int bb=divisions==4 ? (unsigned(nb)*sg)>>2 : (13u*sg)/3u;
    const int nt=divisions==4 ? ((unsigned(nb)*(sg+1))>>2)-bb : 4+(sg%3==2);
    const bool live=g0<ldy/32 && (tid>>5)<active;
    // Padded warps participate in staging and the barrier. They issue no
    // speculative out-of-range accesses, even at the last weight group.
    const uint4* first=W+(((live?g0:0)*nb+bb)*288+lane);
    uint4 next_hd={}, next_lo={}, next_hi={};
    if constexpr(EARLY){
        if(live){
            next_hd=__ldg(first);
            if constexpr(QUARTER){ next_lo=__ldg(first+32);next_hi=__ldg(first+64); }
        }
    }
    const int n=nt*TT;
    if(tid<n*4){
        const unsigned v=unsigned(tid)>>2;
        s2[tid]=__ldg((const float2*)ssn+((v%TT*nb+bb+v/TT)*4+(tid&3)));
    }
    for(unsigned v=unsigned(tid)>>5;v<unsigned(n);v+=WPB){
        const unsigned t=v%TT;
        const unsigned target=PACK?((v/TT*32+lane)*TT+(t^((lane>>2)&1))):v*32+lane;
        xs[target]=__ldg(xh+((t*nb+bb+v/TT)*32+lane));
    }
    __syncthreads();
    if(!live)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            const uint4* cur=first+ib*288;
            uint4 hd[RL], here_lo=next_lo, here_hi=next_hi;
            hd[0]=EARLY ? next_hd : __ldg(cur);
            if constexpr(EARLY){
                if(ib+1<nt){
                    next_hd=__ldg(cur+288);
                    if constexpr(QUARTER){ next_lo=__ldg(cur+320);next_hi=__ldg(cur+352); }
                }
            }
#pragma unroll UQ
            for(int q=0;q<4;++q){
                uint32_t w[RL][8];
                const uint4* p=cur+32+64*q;
                *(uint4*)&w[0][0]=QUARTER && q==0 ? here_lo : __ldg(p);
                *(uint4*)&w[0][4]=QUARTER && q==0 ? here_hi : __ldg(p+32);
                half2 h[RL][TT][4];
#pragma unroll
                for (int r = 0; r < RL; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int k = 0; k < 4; ++k) h[r][t][k] = as_h2(0u);
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[PACK ? ((ib*32+8*q+wi)*TT+(PACK==2?t^((wi/(8/G))&(G-1)):t)) : (ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

template<int TT,int RL,int MX,int UQ,int PACK>
__global__ void __launch_bounds__(MX*32,1) k_fold(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order,int nb,int divisions){
    const int NT=blockDim.x, WPB=NT/32;
    static_assert(SG_D==4 && SG_GU==4 && N==26*QK && (RL==1||RL==2));
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    int x=blockIdx.x,active=WPB,seg=int(blockIdx.y)^order;
    if(order>=2){
        // 416 IL32 groups for gate/up, 208 for down. For every 416
        // groups at RL=2, launch 30 seven-warp and 26 eight-warp CTAs.
        const int units=(ldy==2*N?4:2)/RL;
        const int wave=x/(28*units);
        int i=x%(28*units);
        if(order==3){i=(i+15*units)%(28*units);}
        seg=(i<15*units)+2*wave;
        active=(seg&1)?7:8;
        x=i<15*units?i:i-15*units;
    }
    const int g0=(x*active+(tid>>5))*RL;
    constexpr int G=TT&-TT;
    const int bb=divisions==4 ? (nb*seg)>>2 : nb*seg/6;
    const int nt=(divisions==4 ? (nb*(seg+1))>>2 : nb*(seg+1)/6)-bb;
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        xs[PACK ? ((v/TT*32+(i&31))*TT+(PACK==2?t^(((i&7)/(8/G))&(G-1)):t)) : i]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
    }
    for(int i=tid;i<n*4;i+=NT){
        int v=i>>2,t=v%TT;
        s2[i]=__ldg((const float2*)ssn+((t*nb+bb+v/TT)*4+(i&3)));
    }
    __syncthreads();
    if(g0>=ldy/32||(tid>>5)>=active)return;
    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, g0+r, bb+ib, 0, lane));
#pragma unroll UQ
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = W+(((g0+r)*nb+bb+ib)*9+1+2*q)*32+lane;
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
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[PACK ? ((ib*32+8*q+wi)*TT+(PACK==2?t^((wi/(8/G))&(G-1)):t)) : (ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}

// Short FFN IL32. Keep the precise 6,7,6,7 block boundaries and output slots.
// P is the number of 16-byte vectors to load early per lane inside each IL32 block.
// B=8/16. Balanced dispatch assigns 7/14 warps to long segments, 8/16 to short.
// WD uses 56 CTAs at B=16 and GU 112. The last long CTA in each segment
// may contain padded warps. They help stage X and branch out after the barrier.
template<int TT,int P>
__global__ void __launch_bounds__(512,1) k_fold_flow(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int ldy,int order) {
    static_assert(SG_GU==4 && SG_D==4 && N==6656 && QK==256);
    static_assert(TT>=1 && TT<=4 && (P==3 || P==5 || P==9));
    constexpr int RL=1, nb=26, G=TT&-TT, PACK=TT==2?2:0;
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x, lane=tid&31, WPB=blockDim.x>>5;
    int seg=int(blockIdx.y)^1, group=int(blockIdx.x)*WPB, active=WPB;
    if(order){
        const int units=(ldy==2*N?2:1)*(WPB==8?2:1);
        const int stripe=28*units, x=blockIdx.x;
        const int wave=x>=stripe;
        int j=x-wave*stripe;
        if(order==2){j+=15*units;if(j>=stripe)j-=stripe;}
        const bool odd=j<15*units;
        seg=2*wave+int(odd);
        active=odd?WPB-WPB/8:WPB;
        group=(odd?j:j-15*units)*active;
    }
    const int bb=seg*26/4, nt=6+(seg&1);
    const int g0=group+(tid>>5);
    const bool live=g0<ldy/32 && (tid>>5)<active;
    const uint4* first=W+(((live?g0:0)*nb+bb)*288+lane);
    uint4 ahead[P]={};
    if(live){
#pragma unroll
        for(int j=0;j<P;j++) ahead[j]=__ldg(first+j*32);
    }
    const int n=nt*TT;
    if(tid<n*4){
        const unsigned v=unsigned(tid)>>2;
        s2[tid]=__ldg((const float2*)ssn+((v%TT*nb+bb+v/TT)*4+(tid&3)));
    }
    for(unsigned v=unsigned(tid)>>5;v<unsigned(n);v+=WPB){
        const unsigned t=v%TT;
        const unsigned target=PACK?((v/TT*32+lane)*TT+(t^((lane>>2)&1))):v*32+lane;
        xs[target]=__ldg(xh+((t*nb+bb+v/TT)*32+lane));
    }
    __syncthreads();
    if(!live)return;

    float s[RL][TT]={};
#pragma unroll 1
    for(int ib=0;ib<nt;ib++){
            const uint4* cur=first+ib*288;
            uint4 hd[RL]={ahead[0]}, data[8];
#pragma unroll
            for(int j=0;j<8;j++){
                if(j<P-1)data[j]=ahead[j+1];
                else data[j]=__ldg(cur+32*(j+1));
            }
            if(ib+1<nt){
#pragma unroll
                for(int j=0;j<P;j++)ahead[j]=__ldg(cur+288+j*32);
            }
#pragma unroll
            for(int q=0;q<4;++q){
                uint32_t w[RL][8];
                *(uint4*)&w[0][0]=data[2*q];
                *(uint4*)&w[0][4]=data[2*q+1];
                half2 h[RL][TT][4];
#pragma unroll
                for (int r = 0; r < RL; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int k = 0; k < 4; ++k) h[r][t][k] = as_h2(0u);
                
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[PACK ? ((ib*32+8*q+wi)*TT+(PACK==2?t^((wi/(8/G))&(G-1)):t)) : (ib*TT+t)*32+8*q+wi];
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
                        const float2 sv = s2[(ib*TT+t)*4+q];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
    }
#pragma unroll
    for(int r=0;r<RL;r++){
        int row=(g0+r)*32+lane;
#pragma unroll
        for(int t=0;t<TT;t++)y[(seg*TT+t)*ldy+row]=s[r][t]*un[t];
    }
}
