"""Planning estimate for one noncompact, three-rank Muse snapshot with DFlash."""
MIB=1 << 20
def blocks(n):
    return (n+32*MIB-1)//(32*MIB)*32
def cost(n):
    if not 1 <= n <= 917504:
        raise ValueError('Context outside 896K')
    # KV, f16, 128 features. One crossing rank for each of 13 global layers.
    row=2*2*128
    glob=sum(blocks(n*row*h) for h in (18,17,17))
    ring=sum(blocks(row*(39*min(3072,n)*heads + 5*min(3072,n+8)*draft))
             for heads,draft in ((1,3),(1,3),(2,2)))
    return glob,ring
if __name__=='__main__':
    assert cost(6186)==(192,352)
    assert cost(8192)==(288,352)
    assert cost(16384)==(480,352)
    assert cost(917504)[0]==23296
    for n in (6186,8192,12288,16384,54008,917504):
        g,r=cost(n)
        print(f'{n:6d} tokens: global {g} MiB + rings {r} MiB = {g+r} MiB pinned, excluding IDs, scratch and pooled blocks')
