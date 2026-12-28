"""Upper bounds before live RAM admission, temporary DFlash and pool accounting."""
from math import ceil
M=1024**2
block=32*M
round_block=lambda n: ceil(n/block)*block
caps=(800,1024,1280,1536,2048,2560,3072)
def estimate(position,origin=0,unique=False):
    # DFlash features, global KV, rings, prompt origin, token IDs and 6 MiB scratch/headroom.
    feats=3*1024*6656*5*2
    global_kv=sum(round_block(512*h*position) for h in ((8,9,9) if unique else (18,17,17)))
    rings=sum(round_block(512*h*39*3072) for h in (1,1,2))
    both=origin*512*(39*4+52)*2
    return (feats+global_kv+rings+both+position*4+6*M)/M
def plan(n,cap,origin=0,unique=False):
    if cap not in caps or n-origin<=7168 or n-origin>131072 or not 0<=origin<=256:
        return 0
    return max((p for p in range(origin+4096,min(n-63,origin+102401),1024)
                if estimate(p,origin,unique)<=cap),default=0)
if __name__=='__main__':
    for cap in caps:
        for unique in [False,True]:
            pos=plan(120000,cap,0,unique)
            print(cap,unique,pos,round(estimate(pos,0,unique)-6,2))
    assert plan(9216,800)==8192 and plan(15361,800)==11264
    assert plan(917504,3072)==0 and plan(120000,1024)==18432
    assert plan(120000,3072,unique=True)==102400
