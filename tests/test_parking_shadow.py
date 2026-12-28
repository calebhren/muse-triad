import unittest
from dataclasses import replace
from parking_shadow import Pressure,proposal,potential_hit

class Guard(unittest.TestCase):
    def test_limits(self):
        p=Pressure(11000,3000,31,0,2)
        def ok(n=6186,s=p,c=800,released=0,**kw):
            return proposal(1,n,s,c,released,verified=True,**kw)
        self.assertTrue(ok())
        self.assertTrue(ok(8192))
        for n in (0,3072,8193,16384,917504): self.assertFalse(ok(n))
        for field,value in [('available',10239),('swap_free',2047),('quiet_seconds',29),
                            ('psi_full',0.6),('psi_full',float('nan')),('permit',0),
                            ('permit',1),('measured',False)]:
            self.assertFalse(ok(s=replace(p,**{field:value})))
        self.assertFalse(ok(c=1600))
        self.assertTrue(ok(c=1600,released=800))
        self.assertFalse(ok(c=1600,released=801))
        self.assertFalse(ok(text=False))
        self.assertFalse(ok(completed=False))
        self.assertFalse(ok(scratch=280))
        self.assertFalse(proposal(1,6186,p,0,0))
    def test_isolation(self):
        flags=dict(exact_ids=True,same_origin=True,compatible=True,valid_draft=True,
                   clean=True,no_media=True,greater_reuse=True)
        for a in (0,1,2,3,True):
            for b in (0,1,2,3,True):
                self.assertEqual(potential_hit(a,b,**flags),type(a)==type(b)==int and a==b and a in (1,2))
        for key in flags:
            self.assertFalse(potential_hit(1,1,**{**flags,key:False}))
