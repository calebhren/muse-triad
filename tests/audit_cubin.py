"""Check code sections in extracted sm_60 cubins. No GPU or model required."""
from pathlib import Path
import argparse, struct, re, subprocess
def sections(path):
    blob=path.read_bytes()
    table=subprocess.check_output(['readelf','-SW',str(path)],stderr=subprocess.PIPE,text=True)
    found={}
    for line in table.splitlines():
        m=re.search(r'\]\s+\.text\.(\S+)\s+PROGBITS\s+\S+\s+([a-fA-F0-9]+)\s+([a-fA-F0-9]+)',line)
        if not m:continue
        name=m[1]
        at,n=int(m[2],16),int(m[3],16)
        if name in found or not n or n%32 or at+n>len(blob):
            raise ValueError('Malformed Pascal text section')
        found[name]=blob[at:at+n]
    if not found:raise ValueError('No kernels')
    return found

def audit(a,b,reuse=False):
    old,new=sections(a),sections(b)
    if old.keys()!=new.keys():raise ValueError('Different kernel sets')
    changed=ops=controls=0
    mask=sum(((7<<17)|(1<<4))<<(21*j) for j in range(3)) if reuse else 0
    for k,x in old.items():
        y=new[k]
        if len(x)!=len(y):raise ValueError('Kernel length mismatch')
        if x==y:continue
        changed+=1
        if reuse and 'k_gemm3' not in k:raise ValueError('Unexpected reuse scope')
        for i,((s,),(t,)) in enumerate(zip(struct.iter_unpack('<Q',x),struct.iter_unpack('<Q',y))):
            if s==t:continue
            if i%4==0:
                if (s^t)&~mask:raise ValueError('Unexpected control change')
                controls+=1
            else:
                if reuse:raise ValueError('Reuse-only test changed instruction bits')
                ops+=1
    if not changed:raise ValueError('No change to compare')
    print('functions',len(old),'changed',changed,'different instructions',ops,'different control words',controls)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--reuse-only',action='store_true')
    v=p.parse_args()
    audit(v.reference,v.candidate,v.reuse_only)
