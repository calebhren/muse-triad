"""The boot profile and advisory prefix never supply a user's real request."""
import ast
import json
import os
import sys
from pathlib import Path
import pathlib
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

source = Path(__file__).resolve().parents[1]/'engine-mg/serve/video_server.py'
nodes = [f for f in ast.parse(source.read_text()).body
         if isinstance(f,ast.FunctionDef) and f.name in {'stable_end6','prepare6'}]


class Profiles(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)/'profile.json'
        self.profile = dict(owner=1, system='example', tools=[], effort='xhigh')
        self.write([self.profile])
        env = patch.dict(os.environ, dict(MG_BOOT_PROFILE6=str(self.path),MG_HINT6='1',MG_PREFIX6='1'))
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('MG_LEARN_DIR6', None)
        self.ids = [1]*7100
        self.fg = Mock()
        self.fg.wait.return_value = self.fg.is_set.return_value = False
        self.engine = Mock()
        self.engine.line.return_value = 'DONE ok'
        self.ctx = dict(globals(),ENGINE=self.engine, STATE={'ready':True,'requests':0},
                        GATE=Mock(), TOK=Mock(), FOREGROUND6=self.fg, SECOND=True,
                        TRACE_PRIVATE=False,LOCK=threading.Lock(), EFFORT=['xhigh'], gen_line=Mock(return_value='GEN'),
                        render=Mock(), effort_of=Mock(), date_of=Mock())
        self.ctx['GATE'].sample.return_value = 2
        self.ctx['TOK'].ids.return_value = self.ids
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),self.ctx)

    def write(self,rows):
        self.path.write_text(json.dumps(rows))
        self.path.chmod(0o600)

    def test_authorized(self):
        self.write([self.profile,dict(self.profile,owner=2)])
        self.ctx['prepare6']()
        self.assertEqual([c.kwargs['owner'] for c in self.ctx['gen_line'].call_args_list],[1,2])
        self.assertEqual([c.args[-1] for c in self.ctx['TOK'].ids.call_args_list],[1,2])
        self.assertFalse(self.ctx['LOCK'].locked())

    @unittest.skipUnless(os.name=='posix','Linux permissions')
    def test_public(self):
        self.path.chmod(0o644)
        self.ctx['prepare6']()
        self.engine.send.assert_not_called()

    def test_busy(self):
        with self.ctx['LOCK']:
            self.ctx['prepare6']()
        self.ctx['GATE'].sample.assert_not_called()
        self.engine.send.assert_not_called()

    def test_already_served(self):
        self.ctx['STATE']['requests'] = 1
        self.ctx['prepare6']()
        self.engine.send.assert_not_called()

    def test_symlink(self):
        other = self.path.with_suffix(".link")
        other.symlink_to(self.path)
        os.environ['MG_BOOT_PROFILE6'] = str(other)
        self.ctx['prepare6']()
        self.engine.send.assert_not_called()

    def test_denied(self):
        for bad in [dict(self.profile,owner=3),dict(self.profile,owner=True),dict(self.profile,messages=[])]:
            self.write([bad])
            self.ctx['prepare6']()
        self.ctx['SECOND']=False
        self.write([dict(self.profile,owner=2)])
        self.ctx['prepare6']()
        self.engine.send.assert_not_called()

    def test_pressure_return(self):
        self.ctx['GATE'].sample.side_effect = [2,0]
        self.ctx['prepare6']()
        self.engine.send.assert_not_called()
        self.assertFalse(self.ctx['LOCK'].locked())

    def test_interrupt_drains_before_unlock(self):
        self.write([self.profile]*2)
        def line(timeout):
            self.assertTrue(self.ctx['LOCK'].locked())
            self.fg.is_set.return_value = True
            return 'DONE ok' if self.engine.send.call_count>=2 else ''
        self.engine.line.side_effect = line
        self.ctx['prepare6']()
        self.assertEqual([c.args[0] for c in self.engine.send.call_args_list],['GEN','STOP'])
        self.assertEqual(self.engine.line.call_count,2)
        self.assertFalse(self.ctx['LOCK'].locked())

    def test_hint(self):
        msgs=[dict(role='system',content='example'),dict(role='user',content='private')]
        for i in [0,4095,4096,6800]:
            actual=self.ids.copy()
            actual[i]=42
            end=self.ctx['stable_end6'](actual,msgs,[{}],{},2)
            self.assertEqual(end, i if i>=4096 else 0)
        self.assertNotIn('private',str(self.ctx['render'].call_args))
        self.assertEqual(self.ctx['TOK'].ids.call_args.args[-1],2)
        self.assertEqual(self.ctx['stable_end6'](actual,msgs,[],{},2),0)
