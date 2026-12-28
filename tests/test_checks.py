import tempfile
from pathlib import Path
import unittest
import sys
import struct
from compare_dumps import compare, VOCAB
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine-mg/tools'))
import sassfix, sassfix_hazards

class Checks(unittest.TestCase):
    def test_pair(self):
        s = """
 Function : test
 /* 0x001c4400fe0007f6 */
 /*0008*/   { MOV R1, R2 ;  /* 0x0000000000000001 */
 /*0010*/     MOV R5, R6 }
                             /* 0x0000000000000002 */
 /*0018*/     NOP;           /* 0x0000000000000003 */
"""
        f=sassfix.functions(s)['test']
        self.assertEqual([x['hex'] for x in f],[1,2,3])
        self.assertEqual(f[1]['txt'],'MOV R5, R6')
        self.assertEqual(f[2]['ctl'],0x001c4400fe0007f6 >> 42)
        with self.assertRaises(ValueError):
            sassfix.functions(s.replace('0010','0028'))
    def test_late_reader(self):
        old=[dict(txt='HFMA2 R3, R4, R5, R6',ctl=(1<<8)|(7<<5)|2),
             dict(txt='MOV R9, R2',ctl=0x7f1)]
        new=[old[0],dict(txt='MOV R6, R2',ctl=0x7f1)]
        self.assertTrue(sassfix_hazards.check(new,old,0,1))
        new[1]['ctl'] |= (1<<12)
        self.assertFalse(sassfix_hazards.check(new,old,0,1))
    def test_dumps(self):
        with tempfile.TemporaryDirectory() as t:
            a,b=Path(t)/'a',Path(t)/'b'
            for d in a,b:
                d.mkdir()
                (d/'logits.bin').write_bytes(bytes(4*VOCAB))
                for f in 'out_tokens.bin','0.plain','0.drafts':
                    (d/f).write_bytes(bytes(4))
            compare(a,b,1,1,True)
            with self.assertRaises(ValueError):
                compare(a,a,1,1)
            (b/'0.drafts').write_bytes(bytes(3))
            with self.assertRaises(ValueError):
                compare(a,b,1,1,True)
            (b/'logits.bin').write_bytes(bytes(4*VOCAB-4)+struct.pack('<f',1))
            with self.assertRaises(ValueError):
                compare(a,b,1,1)
            for d in a,b:
                (d/'logits.bin').write_bytes(struct.pack('<f',float('nan'))*VOCAB)
            with self.assertRaises(ValueError):
                compare(a,b,1,1)
            with self.assertRaises(ValueError):
                compare(a,b,2,1)
if __name__=='__main__':
    unittest.main()
