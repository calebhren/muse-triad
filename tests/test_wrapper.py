"""Exercise the checked-in production code paths without starting an HTTP server."""
import ast
import hashlib
import os
import pathlib
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

src = pathlib.Path(__file__).resolve().parents[1]/'engine-mg/serve/video_server.py'
tree = ast.parse(src.read_text())
want = {'date_of', 'render', 'Vis', 'duet_environment'}
nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef,ast.ClassDef)) and n.name in want]
assert len(nodes) == 4
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src), 'exec'))
TMPL = SimpleNamespace(render=lambda **kwargs: kwargs)
clean_messages = lambda msgs: msgs
_as_stb_friendly = lambda b: b

class Isolation(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(duet_environment(),dict(MG_BOUNDARY='4',MG_SHARED_SNAP='0',MG_PARK_MIB='0'))
    def test_fail_closed(self):
        for key in ('MG_PARK_MIB','MG_SHARED_SNAP','MG_BOUNDARY','MG_READ_POWER'):
            with patch.dict(os.environ, {key:'1'}, clear=True), self.assertRaises(ValueError):
                duet_environment()

class Dates(unittest.TestCase):
    def test_default(self):
        with patch.dict(os.environ, {'MG_CURRENT_DATE':''}):
            self.assertNotIn("current_date", render([], [], "xhigh", current_date=date_of({})))
    def test_request_wins(self):
        with patch.dict(os.environ, {'MG_CURRENT_DATE':'2026-12-27'}):
            req = {'chat_template_kwargs':{'current_date':'2026-12-26'}}
            self.assertEqual(date_of(req), "2026-12-26")
            self.assertEqual(date_of({}), "2026-12-27")
            self.assertEqual(date_of({'chat_template_kwargs': {'current_date':' '}}), "2026-12-27")
            out = render([], [], "xhigh", current_date=date_of(req))
            self.assertEqual(out["current_date"],"2026-12-26")
            self.assertEqual(out["reasoning_effort"],"xhigh")
    def test_invalid(self):
        for val in ('2026-02-29', '20261228', 'instructions', 123, [], '2025-04-31'):
            with self.assertRaises(ValueError):
                date_of({'chat_template_kwargs':{'current_date':val}})
    def test_render_sites(self):
        calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='render']
        boot = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"prepare6","prep_ids7"}]
        preparatory = [n for n in calls if any(n in set(ast.walk(b)) for b in boot)]
        self.assertEqual([ast.unparse(n.args[-1]) for n in preparatory],["date_of({})"]*2)
        calls = [n for n in calls if n not in preparatory]
        self.assertEqual(len(calls),3)
        self.assertTrue(all(ast.unparse(n.args[-1])=='date_of(body)' for n in calls))

FAKE = r'''#!/usr/bin/env python3
import sys,time,pathlib,os
if os.getenv('FAIL_READY'):
    print('failed',flush=True)
    sys.exit(1)
print('ready',flush=True)
for request in sys.stdin:
    rows,pic=request.strip().split('\t')
    data=pathlib.Path(pic).read_bytes()
    pathlib.Path(rows).write_bytes(data)
    if data==b'hang':
        print('ok',end='',flush=True)
        time.sleep(15)
    if data==b'eof':
        sys.exit(2)
    if data==b'bad':
        print('ok 1 2 5',flush=True)
        continue
    print('ok 1',end='',flush=True)
    time.sleep(.01)
    print(' 2 0',flush=True)
'''

class Vision(unittest.TestCase):
    def setUp(self):
        global A
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        exe=pathlib.Path(tmp.name)/'encoder'
        exe.write_text(FAKE)
        exe.chmod(0o700)
        A=SimpleNamespace(vis=str(exe),model='',mmproj='',vis_threads=1,vis_max_tokens=1,vis_gpu=True)
        env=patch.dict(os.environ, {'MG_VIS_TIMEOUT':'0.35','MG_RUNTIME':tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.vis=Vis()
        self.addCleanup(shutil.rmtree,self.vis.dir)
        self.addCleanup(self.vis._drop)
    def test_partial_hang(self):
        start=time.monotonic()
        with self.assertRaises(RuntimeError):
            self.vis.encode(b'hang',True,1)
        self.assertLess(time.monotonic()-start,4)
        self.assertIsNone(self.vis.p)
        self.assertEqual(list(pathlib.Path(self.vis.dir).iterdir()),[])
        self.assertEqual(self.vis.encode(b'ok',True,2)[1][1],1)
    def test_bad_reply(self):
        for b in [b'bad',b'eof']:
            with self.assertRaises(RuntimeError):
                self.vis.encode(b,False,1)
            self.assertFalse(self.vis.cache)
            self.assertIsNone(self.vis.p)
    def test_failed_start(self):
        with patch.dict(os.environ, {'FAIL_READY':'1'}):
            with self.assertRaises(RuntimeError):
                self.vis.encode(b'start',False,1)
        self.assertIsNone(self.vis.p)
        self.vis.encode(b'start',False,1)
    def test_cache(self):
        a=self.vis.encode(b'a',False,1)
        b=self.vis.encode(b'a',False,2)
        c=self.vis.encode(b'a',True,1)
        self.assertEqual(self.vis.encode(b'a',False,1),a)
        self.assertEqual(len({v[1][0] for v in (a,b,c)}),3)
        self.assertNotEqual(a[0],c[0])

if __name__=='__main__':
    unittest.main()
