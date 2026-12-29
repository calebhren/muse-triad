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

    def test_original_rows_and_plotted_rates(self):
        info, results = render.load()
        def original(tag):
            return [s for s in (render.DATA / (tag + ".csv")).read_text().splitlines()
                    if s.startswith("original,")]
        self.assertEqual(original(info["tag"]), original("rc3"))
        svg = render.chart(info, results)
        for key in render.PLOT:
            old, new, gain, *_ = results[key]
            self.assertIn(f">{old:.1f}</text>", svg)
            self.assertIn(f">{new:.1f}</text>", svg)
            self.assertIn(f">{gain:+.1f}%</text>", svg)
