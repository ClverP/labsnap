"""report 模块测试：结构、转义、零外链。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.diff import diff_snapshots  # noqa: E402
from labsnap.report import render_report  # noqa: E402
from labsnap.schema import MetricsInfo, RunInfo, Snapshot  # noqa: E402


def _snap(run_id: str, acc: float, note: str = "") -> Snapshot:
    snap = Snapshot(run=RunInfo(id=run_id, command=["python", "train.py"], note=note))
    snap.run.status = "success"
    snap.run.exit_code = 0
    snap.run.duration_s = 12.5
    snap.run.started_at = "2026-12-14T11:30:00Z"
    snap.metrics = MetricsInfo(data={"val_acc": acc, "final_loss": 0.3})
    return snap


class TestRender(unittest.TestCase):
    def test_single_report_has_structure(self):
        page = render_report(_snap("20261214-113000-aaaaaa", 0.91))
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertIn("20261214-113000-aaaaaa", page)
        self.assertIn("val_acc", page)
        self.assertIn("</html>", page)

    def test_comparison_report_shows_delta(self):
        a = _snap("20261214-113000-aaaaaa", 0.80)
        b = _snap("20261214-113100-bbbbbb", 0.90)
        page = render_report(a, snap_b=b, diff=diff_snapshots(a, b))
        self.assertIn("0.1", page)  # delta
        self.assertIn("实验对比", page)
        self.assertIn("bbbbbb", page)

    def test_escapes_html_injection(self):
        page = render_report(_snap("20261214-113000-aaaaaa", 0.9, note="<script>alert(1)</script>"))
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_no_external_resources(self):
        page = render_report(_snap("20261214-113000-aaaaaa", 0.9))
        # 单文件、断网可看：不允许任何 http(s) 外链
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)

    def test_warnings_rendered(self):
        page = render_report(_snap("20261214-113000-aaaaaa", 0.9), warnings=["commit 已失效"])
        self.assertIn("commit 已失效", page)

    def test_non_numeric_metrics_do_not_crash(self):
        snap = _snap("20261214-113000-aaaaaa", 0.9)
        snap.metrics = MetricsInfo(data={"tags": ["a", "b"], "nested": {"x": 1}, "flag": True})
        page = render_report(snap)
        self.assertIn("tags", page)


if __name__ == "__main__":
    unittest.main()
