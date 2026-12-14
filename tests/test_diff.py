"""diff 模块测试：重点在数值变化与"只报事实不判好坏"。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.diff import (  # noqa: E402
    diff_mapping,
    diff_snapshots,
    flatten,
    format_change,
)
from labsnap.schema import MetricsInfo, RunInfo, Snapshot  # noqa: E402


class TestFlatten(unittest.TestCase):
    def test_nested(self):
        self.assertEqual(
            flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}),
            {"a.b": 1, "a.c.d": 2, "e": 3},
        )

    def test_list_not_expanded(self):
        self.assertEqual(flatten({"a": [1, 2]}), {"a": [1, 2]})


class TestDiffMapping(unittest.TestCase):
    def test_identical(self):
        changes, same = diff_mapping({"a": 1}, {"a": 1})
        self.assertEqual(changes, [])
        self.assertEqual(same, 1)

    def test_numeric_delta_and_pct(self):
        changes, _ = diff_mapping({"acc": 0.80}, {"acc": 0.90})
        self.assertEqual(len(changes), 1)
        change = changes[0]
        self.assertTrue(change.numeric)
        self.assertAlmostEqual(change.delta, 0.10, places=6)
        self.assertAlmostEqual(change.pct, 12.5, places=4)

    def test_zero_baseline_gives_no_pct(self):
        changes, _ = diff_mapping({"n": 0}, {"n": 5})
        self.assertIsNone(changes[0].pct)

    def test_added_and_removed(self):
        changes, _ = diff_mapping({"a": 1}, {"b": 2})
        kinds = sorted(c.kind for c in changes)
        self.assertEqual(kinds, ["added", "removed"])

    def test_bool_is_not_numeric(self):
        changes, _ = diff_mapping({"flag": True}, {"flag": False})
        self.assertFalse(changes[0].numeric)

    def test_float_noise_counts_as_change(self):
        changes, _ = diff_mapping({"acc": 0.91}, {"acc": 0.9100001})
        self.assertEqual(len(changes), 1)


class TestDiffSnapshots(unittest.TestCase):
    def test_sections_and_command(self):
        a = Snapshot(run=RunInfo(id="a", command=["python", "train.py", "--lr", "1e-4"]))
        b = Snapshot(run=RunInfo(id="b", command=["python", "train.py", "--lr", "3e-4"]))
        result = diff_snapshots(a, b)
        names = [s.name for s in result.sections]
        self.assertEqual(names, ["执行", "代码", "配置", "指标", "环境", "硬件"])
        exec_keys = [c.key for c in result.sections[0].changes]
        self.assertIn("command", exec_keys)

    def test_metrics_diff(self):
        a = Snapshot(run=RunInfo(id="a"), metrics=MetricsInfo(data={"val_acc": 0.8}))
        b = Snapshot(run=RunInfo(id="b"), metrics=MetricsInfo(data={"val_acc": 0.9}))
        metrics = next(s for s in diff_snapshots(a, b).sections if s.name == "指标")
        self.assertEqual(metrics.changes[0].key, "val_acc")
        self.assertAlmostEqual(metrics.changes[0].delta, 0.1, places=6)

    def test_identical_snapshots_have_no_changes(self):
        snap = Snapshot(run=RunInfo(id="x", command=["python", "a.py"]))
        result = diff_snapshots(snap, Snapshot.from_dict(snap.to_dict()))
        self.assertEqual(result.total_changes, 0)
        self.assertGreater(result.total_same, 0)


class TestFormatChange(unittest.TestCase):
    def test_numeric_with_pct(self):
        changes, _ = diff_mapping({"acc": 0.80}, {"acc": 0.88})
        text = format_change(changes[0])
        self.assertIn("0.8", text)
        self.assertIn("+0.08", text)
        self.assertIn("10.00%", text)

    def test_added(self):
        changes, _ = diff_mapping({}, {"seed": 42})
        self.assertIn("新增", format_change(changes[0]))


if __name__ == "__main__":
    unittest.main()
