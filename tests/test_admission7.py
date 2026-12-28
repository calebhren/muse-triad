"""Run the actual admission code offline with synthesized /proc samples."""
import ast
from pathlib import Path
import time
TRACE_PRIVATE=False
import unittest
from unittest.mock import patch
p=Path(__file__).resolve().parents[1]/'engine-mg/serve/video_server.py'
cls,=[x for x in ast.parse(p.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='Admission']
exec(compile(ast.Module(body=[cls],type_ignores=[]),str(p),'exec'))
def sample(mb=9600,swap=2256,out=100,reads=300,us=1000000,avg=.1):
    return (mb*1024,swap*1024,4096*1024,out,reads,us,avg)
class TestAdmission(unittest.TestCase):
    def setUp(self):
        self.g=Admission()
        self.assertEqual(self.g.decide(0,sample()),1)
        self.assertEqual(self.g.decide(12,sample()),2)
    def test_long_replay(self):
        # Scaled to the observed shift, healthy avg10 is an assumption.
        for mb in [7765,9000]:
            s=sample(mb,reads=3604,us=1130692,avg=1.45)
            self.assertEqual(self.g.decide(215,s),3)
            self.assertEqual(self.g.decide(219,s),3)
            self.assertEqual(self.g.decide(224,s),2)
    def test_sustained(self):
        self.assertEqual(self.g.decide(16,sample(us=1100000)),3)
        self.assertEqual(self.g.decide(19,sample(us=1200000)),1)
        self.assertEqual(self.g.decide(24,sample(us=1200000)),1)
        self.assertEqual(self.g.decide(28,sample(us=1200000)),2)
    def test_shrink(self):
        for kw in [dict(avg=1.51),dict(out=1124),dict(reads=16684),dict(us=1250000),
                   dict(mb=6600),dict(swap=420),dict(us=1130000,mb=7200),
                   dict(us=1130000,swap=800),dict(us=1130000,out=101)]:
            self.setUp()
            self.assertEqual(self.g.decide(21,sample(**kw)),1,kw)
    def test_stop(self):
        for kw in [dict(out=99),dict(us=99),dict(avg=float('nan')),dict(swap=4100),dict(mb=6143),dict(swap=255),dict(avg=10)]:
            self.setUp()
            self.assertEqual(self.g.decide(21,sample(**kw)),0,kw)
        with patch.object(self.g,'read',side_effect=OSError):
            self.assertEqual(self.g.sample(),0)
    def test_sample(self):
        with patch.object(self.g,'read',return_value=sample(us=1131000)):
            self.assertEqual(self.g.sample(),3)
