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
from labsnap.schema import MetricsInfo, RunInfo, Snapshot, TbInfo  # noqa: E402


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


def _tb_snap(run_id: str, acc: float) -> Snapshot:
    """只有 TensorBoard 标量、没有 metrics.json 的运行（v0.8 的采集形态）。"""
    snap = Snapshot(run=RunInfo(id=run_id, command=["python", "train.py"]))
    snap.run.status = "success"
    snap.run.exit_code = 0
    snap.tb = TbInfo(
        files=["runs/exp/events.out.tfevents.1"],
        scalars={"val/acc": {"count": 3, "last_step": 2, "last_value": acc, "min": 0.5, "max": acc}},
    )
    return snap


class TestTensorBoardReport(unittest.TestCase):
    def test_single_report_shows_tb_scalars(self):
        page = render_report(_tb_snap("20261230-100000-aaaaaa", 0.9))
        self.assertIn("val/acc", page)
        self.assertIn("0.9", page)
        self.assertIn("TensorBoard", page)
        self.assertNotIn("这次运行没有写 metrics.json", page)

    def test_comparison_report_shows_tb_delta(self):
        a = _tb_snap("20261230-100000-aaaaaa", 0.80)
        b = _tb_snap("20261230-100100-bbbbbb", 0.90)
        page = render_report(a, snap_b=b, diff=diff_snapshots(a, b))
        self.assertIn("val/acc", page)
        self.assertIn("0.1", page)

    def test_metrics_json_wins_over_tb_in_single_report(self):
        snap = _tb_snap("20261230-100000-aaaaaa", 0.9)
        snap.metrics = MetricsInfo(data={"val/acc": 0.5})
        page = render_report(snap)
        self.assertIn("0.5", page)
        self.assertNotIn(">0.9<", page)
        self.assertIn("metrics.json 为准", page)

    def test_empty_run_message_mentions_both_sources(self):
        snap = _tb_snap("20261230-100000-aaaaaa", 0.9)
        snap.tb = TbInfo()
        page = render_report(snap)
        self.assertIn("没有记录到指标", page)


if __name__ == "__main__":
    unittest.main()
