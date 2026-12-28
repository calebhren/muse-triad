"""Compare completed dump directories only. Never starts an engine."""
import argparse
import math
from pathlib import Path
import struct

VOCAB=202048

def compare(a,b,rows,gen,draft=False):
    if rows<=0 or gen<=0:
        raise ValueError('Require positive row and generation counts')
    if a.samefile(b):
        raise ValueError('Expected independent reference and candidate directories')
    for name, count in [('logits.bin',rows*VOCAB),('out_tokens.bin',gen)]:
        paths = a/name,b/name
        if paths[0].samefile(paths[1]) or any(p.stat().st_size!=count*4 for p in paths):
            raise ValueError('Missing, shared, truncated or oversized dump '+name)
        with paths[0].open('rb') as f,paths[1].open('rb') as g:
            for start in range(0,count,65536):
                block=f.read(4*65536)
                if block!=g.read(len(block)):
                    raise ValueError(f'{name} mismatch in block starting at element {start}')
                if name=='logits.bin':
                    if not all(math.isfinite(x) for x, in struct.iter_unpack('<f',block)):
                        raise ValueError('Nonfinite logit')
                elif any(not 0<=x<VOCAB for x, in struct.iter_unpack('<i',block)):
                    raise ValueError('Token outside vocabulary')
    if draft:
        for d in [a,b]:
            ref=(d/'out_tokens.bin').read_bytes()
            for f in ['0.plain','0.drafts']:
                if (d/f).read_bytes()!=ref:
                    raise ValueError('Draft/greedy token mismatch '+f)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--rows',type=int,required=True)
    p.add_argument('--gen',type=int,required=True)
    p.add_argument('--draft',action='store_true')
    a=p.parse_args()
    compare(a.reference,a.candidate,a.rows,a.gen,a.draft)
    print('Matched full finite logits and tokens for this dump pair')
