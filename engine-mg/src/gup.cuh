// Only main-model gate/up verification. No extra global allocations.
template<int TT,int RL,int MX,int UQ,int FMT>
__global__ void __launch_bounds__(MX*32,1) k_gup(const uint4* __restrict__ W,
    const uint4* __restrict__ xh,const float* __restrict__ ssn,const float* __restrict__ un,
    float* __restrict__ y,int schedule){
    constexpr int ldy=2*N,nb=26,G=TT&-TT;
    const int NT=blockDim.x, WPB=NT/32;
    static_assert(SG_GU==4 && N==26*QK && 416%RL==0 && TT>=1 && TT<=8);
    // One warp owns RL complete IL32 groups. Put the seven-block segments
    // first or interleave them, always writing the original segment offsets.
    __shared__ uint4 xs[7*TT*32];
    __shared__ float2 s2[7*TT*4];
    const int tid=threadIdx.x,lane=tid&31;
    int x=blockIdx.x,seg=int(blockIdx.y)^1;
    if(schedule==1){int i=x;seg=(i&3)^1;x=i>>2;}
    if(schedule==2)seg=1-((blockIdx.y>>1)&1)+2*(blockIdx.y&1);
    if(schedule==3)seg=blockIdx.y;
    const int g0=(x*WPB+(tid>>5))*RL;
    const int bb=seg*26/4,nt=6+(seg&1);
    const int n=nt*TT;
    for(int i=tid;i<n*32;i+=NT){
        int v=i>>5,t=v%TT;
        const int w=i&31;
        // Map eight consecutive uint4 lanes onto disjoint groups of four banks.
        const int index=FMT==0?i:(v/TT*32+w)*TT+(FMT==2?t^((w/(8/G))&(G-1)):t);
        xs[index]=__ldg(xh+((t*nb+bb+v/TT)*32+(i&31)));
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
                    for (int t = 0; t < TT; ++t) xv[t] = xs[FMT==0?(ib*TT+t)*32+8*q+wi:(ib*32+8*q+wi)*TT+(FMT==2?t^((wi/(8/G))&(G-1)):t)];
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
