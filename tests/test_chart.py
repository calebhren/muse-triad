"""Keep uneven and single measurements in the archive, off the front page."""
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location("renderer", Path(__file__).resolve().parents[1] / "tools/render_benchmarks.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)


class ChartPolicy(unittest.TestCase):
    def test_table_requires_equal_repeated_runs(self):
        info, results = render.load()
        for counts in ((1, 1), (2, 5), (5, 2)):
            results["dialogue"] = (120, 100, -16.7, *counts)
            self.assertNotIn("| Dialogue |", render.table(info, results))
            with self.assertRaises(ValueError):
                render.chart(info, results)
        results["dialogue"] = (120, 100, -16.7, 3, 3)
        self.assertIn("| Dialogue |", render.table(info, results))
        self.assertIn("-16.7%", render.chart(info, results))
