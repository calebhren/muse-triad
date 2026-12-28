"""Offline admission model. Never reads prompts, maps GPU memory, or restores model state."""
from dataclasses import dataclass
from parking_budget import cost
from math import isfinite

@dataclass(frozen=True)
class Pressure:
    available: int  # MiB, smaller of host availability and applicable cgroup headroom
    swap_free: int
    quiet_seconds: float
    psi_full: float
    permit: int
    measured: bool = True

def proposal(owner, tokens, state, committed, removable, *, text=True, completed=True,
             verified=False, scratch=32, object_overhead=16):
    """Conservative MiB estimate for one completed prompt snapshot, one set of rings.
    committed includes both slots and ALL charged free blocks. removable is already
    released capacity from this same owner only. Scratch and overhead are scenarios,
    not measured bounds. Recheck the actual allocator before any live use.
    """
    if type(owner)!=int or owner not in (1,2) or not text or not completed or not verified:
        return False
    if type(tokens)!=int or not 4096<=tokens<=8192 or not state.measured or state.permit!=2:
        return False
    if not all(isfinite(x) and x>=0 for x in (committed,removable,scratch,object_overhead,
            state.available,state.swap_free,state.quiet_seconds,state.psi_full)):
        return False
    if not 0<=removable<=min(800,committed) or committed>1600 or scratch<32 or object_overhead<16:
        return False
    if state.quiet_seconds<30 or state.psi_full>0.5 or state.swap_free<2048:
        return False
    charged=sum(cost(tokens))+scratch+object_overhead
    return (charged<=800 and committed-removable+charged<=1600 and
            state.available>=max(10240,9216+charged))

def potential_hit(owner, saved_owner, *, exact_ids, same_origin, compatible,
                  valid_draft, clean, no_media, greater_reuse):
    return (type(owner)==type(saved_owner)==int and owner in (1,2) and owner==saved_owner and
            all(x is True for x in (exact_ids,same_origin,compatible,valid_draft,
                                     clean,no_media,greater_reuse)))

def replay(path):
    """Upper bound only. No avg10/admit history, assume both permit. No actual allocations."""
    rows=[list(map(float,line.split())) for line in path.read_text().splitlines()]
    quiet=rows[0][0]
    old=rows[0]
    eligible=0
    for r in rows:
        if (r[0]-old[0]>2 or r[3:5]!=old[3:5] or r[9]!=old[9] or r[-1]!=old[-1]):
            quiet=r[0]
        s=Pressure(r[1]/1024,4095-r[2]/1024,r[0]-quiet,0,2)
        eligible+=int(proposal(1,6186,s,800,0,verified=True))
        old=r
    return eligible,len(rows)

if __name__=='__main__':
    from pathlib import Path
    import sys
    for f in sys.argv[1:]:
        print(Path(f).name,*replay(Path(f)))
