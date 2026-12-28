"""Conservative parking capacity projection for Muse triple P100, with RC1 F16 history."""
from math import ceil
M=1024**2
block=32*M
round_block=lambda n: ceil(n/block)*block
def estimate(position,origin=0):
    # Three DFlash feature blocks of 5*6656 FP16 rows per token, saved once.
    feats=3*1024*6656*5*2
    # 39 sliding layers times (1,1,2) heads. Global KV totals (18,17,17).
    global_kv=sum(round_block(512*h*position) for h in (18,17,17))
    rings=sum(round_block(512*h*39*3072) for h in (1,1,2))
    # Origin retained plus an equally large validation buffer on lookup.
    both=origin*512*(39*4+52)*2
    return (feats+global_kv+rings+both+position*4+6*M)/M
def plan(n,cap,origin=0):
    if cap not in (800,1024) or n-origin<=7168 or n-origin>65536 or not 0<=origin<=256:
        return 0
    return max((p for p in range(origin+4096,min(n-63,origin+24577),1024)
                if estimate(p,origin)<=cap),default=0)
if __name__=='__main__':
    for cap in [800,1024]:
        for origin in [0,42,149,256]:
            pos=plan(50000,cap,origin)
            print(cap,origin,pos,round(estimate(pos,origin),2))
        for n in [9216,15361]:
            pos=plan(n,cap)
            print(n,cap,pos,round(estimate(pos)-6,2))
    assert plan(9216,800)==8192 and plan(15361,800)==11264
    assert estimate(9216)-6==774934528/M
    assert estimate(11264)-6==808497152/M
    assert plan(917504,1024)==0

