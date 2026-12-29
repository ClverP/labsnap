"""agg 模块测试：统计口径（ddof=1、n<2 给 -、缺指标按实际 n）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.agg import AggRow, aggregate, filter_rows, to_csv, to_markdown, to_text  # noqa: E402
from labsnap.schema import MetricsInfo, RunInfo, Snapshot  # noqa: E402


def _snap(run_id: str, metrics: dict) -> Snapshot:
    return Snapshot(run=RunInfo(id=run_id), metrics=MetricsInfo(data=metrics))


class TestAggregate(unittest.TestCase):
    def test_mean_and_sample_std(self):
        snaps = [_snap("a", {"acc": 0.8}), _snap("b", {"acc": 0.9}), _snap("c", {"acc": 1.0})]
        rows = aggregate(snaps)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.key, "acc")
        self.assertEqual(row.n, 3)
        self.assertAlmostEqual(row.mean, 0.9)
        self.assertAlmostEqual(row.std, 0.1)  # 样本标准差（n-1）
        self.assertAlmostEqual(row.min, 0.8)
        self.assertAlmostEqual(row.max, 1.0)

    def test_single_run_has_no_std(self):
        rows = aggregate([_snap("a", {"acc": 0.9})])
        self.assertIsNone(rows[0].std)

    def test_skips_non_numeric_and_flattens_nested(self):
        snaps = [_snap("a", {"acc": 0.9, "flag": True, "name": "x", "deep": {"loss": 0.1}}),
                 _snap("b", {"acc": 0.7, "flag": False, "name": "y", "deep": {"loss": 0.3}})]
        keys = {r.key: r for r in aggregate(snaps)}
        self.assertIn("acc", keys)
        self.assertIn("deep.loss", keys)
        self.assertNotIn("flag", keys)  # bool 不算数值
        self.assertNotIn("name", keys)
        self.assertAlmostEqual(keys["deep.loss"].mean, 0.2)

    def test_missing_metric_uses_actual_n(self):
        snaps = [_snap("a", {"acc": 0.8, "extra": 1.0}), _snap("b", {"acc": 1.0})]
        keys = {r.key: r for r in aggregate(snaps)}
        self.assertEqual(keys["acc"].n, 2)
        self.assertEqual(keys["extra"].n, 1)
        self.assertIsNone(keys["extra"].std)

    def test_empty(self):
        self.assertEqual(aggregate([_snap("a", {})]), [])


class TestFormatting(unittest.TestCase):
    def setUp(self):
        self.snaps = [_snap("a", {"val_acc": 0.9056}), _snap("b", {"val_acc": 0.9143}),
                      _snap("c", {"val_acc": 0.9122})]
        self.rows = aggregate(self.snaps)

    def test_markdown(self):
        md = to_markdown(self.rows)
        self.assertIn("| metric | n | mean | std | min | max |", md)
        self.assertIn("| val_acc | 3 |", md)

    def test_csv(self):
        out = to_csv(self.rows)
        lines = out.splitlines()
        self.assertEqual(lines[0], "metric,n,mean,std,min,max")
        self.assertTrue(lines[1].startswith("val_acc,3,"))

    def test_text_lists_ids(self):
        text = to_text(self.rows, ["20260101-000000-aaaaaa", "20260101-000001-bbbbbb"])
        self.assertIn("聚合 2 个快照", text)
        self.assertIn("val_acc", text)

    def test_text_empty_rows(self):
        self.assertIn("没有数值指标", to_text([], ["x"]))
        self.assertIn("| metric", to_markdown([]))


if __name__ == "__main__":
    unittest.main()


class TestFilterRows(unittest.TestCase):
    def _rows(self):
        return [
            AggRow(key="val/acc", n=2, mean=0.9, std=0.01, min=0.89, max=0.91),
            AggRow(key="train/loss", n=2, mean=0.5, std=0.1, min=0.4, max=0.6),
            AggRow(key="Val/F1", n=1, mean=0.8, std=None, min=0.8, max=0.8),
        ]

    def test_single_substring(self):
        keys = [r.key for r in filter_rows(self._rows(), ["val"])]
        self.assertEqual(keys, ["val/acc", "Val/F1"])

    def test_multiple_needles_are_or(self):
        keys = [r.key for r in filter_rows(self._rows(), ["loss", "F1"])]
        self.assertEqual(keys, ["train/loss", "Val/F1"])

    def test_no_match_returns_empty(self):
        self.assertEqual(filter_rows(self._rows(), ["nothing"]), [])

    def test_empty_needles_keeps_all(self):
        self.assertEqual(len(filter_rows(self._rows(), [])), 3)
        self.assertEqual(len(filter_rows(self._rows(), [""])), 3)

    def test_does_not_mutate_input(self):
        rows = self._rows()
        filter_rows(rows, ["val"])
        self.assertEqual(len(rows), 3)
