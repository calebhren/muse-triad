"""CPU-only vocabulary test. Supply an actual Muse model path before considering activation."""
from pathlib import Path
import random, subprocess as sp, sys, time, statistics, os, re
model=sys.argv[1] if len(sys.argv)>1 else '../llama.cpp/models/ggml-vocab-llama-bpe.gguf'
reference=sys.argv[2] if len(sys.argv)>2 else './Scream-P100'
class Tok:
    def __init__(self, binary='./muse_tok',mib=8, check=False):
        self.p=sp.Popen([binary,'--model',model],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE,
                         env=dict(os.environ,MG_TOK_MIB=str(mib),MG_TOK_STATS='1',MG_TOK_CHECK=str(int(check)),CUDA_VISIBLE_DEVICES=''))
        ready=self.p.stdout.readline()
        assert ready.startswith(b'ready '),ready
    def ids(self,s,owner='',bos=True):
        b=s.encode()
        self.p.stdin.write(f'{len(b)} {int(bos)}{owner}\n'.encode()+b)
        self.p.stdin.flush()
        x=self.p.stdout.readline().split()
        assert x and x[0]==b'ok'
        return [int(v) for v in x[1:]]
    def close(self):
        self.p.stdin.close()
        err=self.p.stderr.read().decode()
        assert not self.p.wait() and 'CHECK:' not in err, err
        return [tuple(map(int,g)) for g in re.findall(r'cache enabled=(\d+) hits=(\d+) misses=(\d+) held=(\d+)',err)]
a,b=' o=1',' o=2'
one=Tok()
for owner in (a,b,a,'',' o=9',' o=1 extra'):
    one.ids("Unique user content",owner)
stats=one.close()
print('isolated cache counts (enabled, hits, misses, held estimate)',stats,flush=True)
assert [s[:3] for s in stats]==[(1,1,1),(1,0,1)],'cache disabled or isolation mismatch'
ref=Tok(reference)
fast=Tok()
shadow=Tok(check=True)
off=Tok(mib=0)
rnd=random.Random(99)
fragments=['','hello','\nhello  ','\r\n//abc','\n//','\n  1','🚀','x\x00z','É中\nß','\n\n','<|begin_of_text|>','<|end_of_text|>','<|eot_id|>','<|eot|>','<|start_header_id|>','<|end_header_id|>','<|reserved_special_token_2047|>','<|vid_start|>','<|vid_end|>','<|vid_frame_separator|>','<|','|>','\\n','\t','1234.1']
cases=fragments+[a1+b1 for a1 in fragments[10:20] for b1 in fragments]+[''.join(rnd.choices(fragments,k=rnd.randint(1,180))) for _ in range(200)]
cases += ['A'*250+'\nhello\na/b\n#123\n'*800,'<|eot_id|>'*4100]
for i,t in enumerate(cases):
    for bos in (True,False):
        baseline=ref.ids(t,'',bos)
        for tok in fast,shadow,off:
            assert tok.ids(t,(a,b)[i%2],bos)==baseline, (i,bos)
print('exact ID equality to original, BOS both ways',2*len(cases),'per mode, cache, check and off',flush=True)
assert not any(any(s) for s in off.close())
assert all(s[0] for s in shadow.close())
evict=Tok(mib=1)
evict.ids("Keep me",b)
for k in range(14):
    text=''.join(rnd.choices('abcd 123',k=24000))
    assert evict.ids(text,a)==ref.ids(text)
evict.ids("Keep me",b)
stats=evict.close()
print('eviction isolation',stats,flush=True)
assert stats[0][3]<=1<<20 and stats[1][:3]==(1,1,1)
header='<|start_header_id|>system<|end_header_id|>\n\n'
end='<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n'
if all(len(ref.ids(x,'',False))==1 for x in ('<|start|>','<|message|>','<|eot|>')):
    header='<|start|>system<|message|>'
    end='<|eot|><|start|>user<|message|>'
    print('Muse boundary tokens recognized')
prefix=header+''.join(f'field_{i}: interpret names and interpret terms in the specified sequence.\n' for i in range(400))+end
print('CPU synthetic prefix tokens',len(ref.ids(prefix)),'fixture',Path(model).name,flush=True)
for mode in ('changed suffix','changed same fragment'):
    stats=[[],[]]
    for i in range(22):
        t=prefix+'request '+str(i) if mode=='changed suffix' else prefix.replace(end,'')+'request '+str(i)
        ids={}
        for j in ([0,1] if i%2==0 else [1,0]):
            start=time.perf_counter()
            ids[j]=[ref,fast][j].ids(t,a if j else '')
            if i>1:stats[j].append((time.perf_counter()-start)*1000)
        assert ids[0]==ids[1]
    print(mode,'median reference/candidate ms',*(round(statistics.median(x),3) for x in stats),flush=True)
ref.close()
assert all(s[0] for s in fast.close())
