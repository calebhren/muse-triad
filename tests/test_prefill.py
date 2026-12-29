"""CPU model of the two-phase prefill exchange. No GPU required."""
import unittest
import random
import struct
import itertools

# All ranks schedule the same number of reductions per half. Every host rank
# posts the final event only after consuming every first-phase event. Check
# that no legal interleaving can take an event from the wrong generation.
def schedules(ring):
    # host program counters: 0 enter, 1 scatter published, 2 gather published.
    stack=[(0,0,0)]
    seen=set()
    while stack:
        pc=stack.pop()
        if pc in seen:continue
        seen.add(pc)
        if min(pc)==len(ring)*3:continue
        progress=False
        for c,x in enumerate(pc):
            k,phase=divmod(x,3)
            if k>=len(ring):continue
            if phase==1 and ring[k]:
                if min(pc)<x:continue
                assert max(pc)<3*(k+1)+1,('evx overwritten',ring,pc)
            if phase==2:
                if min(pc)<x:continue
                assert max(pc)<3*(k+2)+2,('hx overwritten',ring,pc)
            new=list(pc);new[c]+=1
            stack.append(tuple(new));progress=True
        assert progress,('deadlock',ring,pc)
    return len(seen)

def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]
def reduce(m,o,z,rank):
    if rank==0:return f32(f32(m+o)+z)
    if rank==1:return f32(f32(o+m)+z)
    return f32(f32(o+z)+m)

def exchange(n):
    bounds=[0,n//3,(2*n)//3,n]
    rng=random.Random(n)
    def val():return f32(rng.uniform(-1,1)*2**rng.randrange(-20,20))
    data=[[val() for i in range(n)] for c in range(3)]
    inbox=[[[None]*n for _ in range(2)] for c in range(3)]
    total=0;phb=0
    for c in range(3):
        for i in [1,2]:
            p=(c+i)%3
            q=c-(c>p)
            a,b=bounds[p:p+2]
            assert all(z is None for z in inbox[p][q][a:b])
            inbox[p][q][a:b]=data[c][a:b]
            total+=b-a
            if 1 in (p,c):phb+=b-a
    for c in range(3):
        a,b=bounds[c:c+2]
        for i in range(a,b):
            j=reduce(data[c][i],inbox[c][0][i],inbox[c][1][i],c)
            inbox[c][0][i]=j
        for p in range(3):
            if c==p:continue
            assert all(z is None for z in inbox[p][0][a:b])
            inbox[p][0][a:b]=inbox[c][0][a:b]
            total+=b-a
            if 1 in (p,c):phb+=b-a
    ref=[f32(f32(a+b)+c) for a,b,c in zip(*data)]
    assert all(x[0]==ref for x in inbox)
    assert total==4*n and phb==(2*n+2*(bounds[2]-bounds[1]))
    return n*3

class Prefill(unittest.TestCase):
    def test_event_reuse(self):
        for pattern in itertools.product((0, 1), repeat=8):
            self.assertGreater(schedules(pattern), 0)

    def test_fp32_sum_and_transfer_volume(self):
        for n in [128, 129, 130, 131, 255, 256, 257, 511, 512, 513, 1024, 2048]:
            with self.subTest(rows=n):
                self.assertEqual(exchange(n), 3*n)
