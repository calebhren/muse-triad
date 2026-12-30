import hashlib
import threading
import pathlib
import os
import time
import sys
import json
import unittest
from unittest.mock import Mock, patch


class Idle(unittest.TestCase):
    def setUp(self):
        code = (pathlib.Path(__file__).resolve().parents[1] / "engine-mg/serve/video_server.py").read_text()
        self.ctx = dict(globals(), SECOND=True, EFFORT={"xhigh", "low"}, ENGINE=Mock(),
                        TOK=Mock(), GATE=Mock(), LOCK=threading.Lock(), TRACE_PRIVATE=False,
                        render=Mock(), date_of=Mock(), STATE={"ready": True})
        with patch.dict(os.environ, MG_RESUME7="1"):
            exec(code[code.index("class Idle7:"):code.index("class H(")], self.ctx)
        self.idle = self.ctx["IDLE7"]
        self.engine = self.ctx["ENGINE"]
        self.ctx["GATE"].sample.return_value = 2
        self.ctx["GATE"].previous = (12000*1024, 1800*1024)
        self.ctx["TOK"].ids.return_value = [5] * 5000
        self.main = dict(owner=1, system="OpenCode", effort="xhigh", tools=[{}])
        self.title = dict(owner=1, system="Title", effort="low", tools=[])
        self.job = self.ctx["jobs7"]([self.main])[0]

    def test_priority(self):
        jobs = self.ctx["jobs7"]
        self.idle.learned((1, "he"))
        entries = [self.title, self.main, dict(self.main, system="Hermes Agent"), dict(self.main, owner=2)]
        self.assertEqual([j[1] for j in jobs(entries)], [(1,"he"), (2,"oc"), (1,"oc")])
        self.assertEqual(jobs(entries)[2][2], self.title)
        with self.assertRaises(ValueError):
            jobs([self.title, dict(self.main, owner=2)])
        with self.assertRaises(ValueError):
            jobs([dict(self.main, owner=True)])
        with self.assertRaises(ValueError):
            jobs([dict(self.main, messages=["private"])])

    def test_two_waiting(self):
        self.idle.enter()
        self.idle.enter()
        self.idle.leave()
        self.assertTrue(self.idle.interrupted(2))
        self.idle.leave()
        self.assertGreater(self.idle.quiet, time.monotonic() + 29)
        self.assertTrue(self.idle.interrupted(0))
        self.assertEqual(self.ctx["run_job7"](self.job, 0), "paused")
        self.engine.send.assert_not_called()

    def test_pressure(self):
        for level in (0, 1, 3):
            self.ctx["GATE"].sample.return_value = level
            self.assertEqual(self.ctx["run_job7"](self.job, 0), "paused")
        self.engine.send.assert_not_called()

    def test_stop_once_and_drain(self):
        def enter(*_):
            self.idle.enter()
            self.engine.line.side_effect = [None, None, "DONE PREP7 0"]
        self.engine.line.side_effect = enter
        self.assertEqual(self.ctx["run_job7"](self.job, 0), "paused")
        self.assertEqual(self.engine.send.call_count, 2)
        self.engine.send.assert_called_with("STOP")
        self.assertEqual(self.engine.line.call_count, 4)

    def test_resume_remaining(self):
        self.engine.line.side_effect = ["DONE PREP7 1", None, "DONE PREP7 0", "DONE PREP7 1"]
        def wait(t):
            if self.engine.line.call_count == 1:
                self.engine.line.side_effect = self.interrupt()
            return self.idle.epoch
        self.idle.wait = wait
        with patch.dict(os.environ, clear=True):
            self.ctx["prepare7"]([self.main, dict(self.main, owner=2)])
        self.assertEqual([c.args[0].split()[:2] for c in self.engine.send.call_args_list],
                         [["PREP7","1"],["PREP7","2"],["STOP"],["PREP7","2"]])
        self.assertFalse(self.ctx["LOCK"].locked())

    def interrupt(self):
        self.idle.enter()
        self.idle.leave()
        yield None
        yield "DONE PREP7 0"
        yield "DONE PREP7 1"

    def test_title_pair(self):
        self.ctx["TOK"].ids.side_effect = [[1,2], [3]*5000]
        self.engine.line.return_value = "DONE PREP7 2"
        job = self.ctx["jobs7"]([self.title, self.main])[0]
        self.assertEqual(self.ctx["run_job7"](job, 0), "hit")
        self.assertTrue(self.engine.send.call_args.args[0].startswith("PREP7 1 2 5000 1 2 3 "))

    def test_long_title_uses_only_causal_start(self):
        self.ctx["TOK"].ids.side_effect = [[1]*512, [3]*5000]
        self.engine.line.return_value = "DONE PREP7 1"
        job = self.ctx["jobs7"]([dict(self.title, system="t"*1806), self.main])[0]
        self.assertEqual(self.ctx["run_job7"](job, 0), "saved")
        values = list(map(int,self.engine.send.call_args.args[0].split()[1:]))
        self.assertEqual(values, [1,256,5000] + [1]*256 + [3]*5000)

    def test_worker_reserve(self):
        for available,free,ok in [(7296,1024,True),(7295,1024,False),(13000,960,False)]:
            self.ctx["GATE"].previous = (available*1024, free*1024)
            self.assertEqual(self.ctx["can_prepare7"](), ok)
