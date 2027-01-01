"""store 模块的单元测试。

用标准库 unittest，不引 pytest —— 保证 `python -m unittest` 立刻可跑，
装了 pytest 也能照样收集（pytest 兼容 unittest.TestCase）。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap import store  # noqa: E402
from labsnap.schema import SCHEMA_VERSION, RunInfo, Snapshot  # noqa: E402


class TestRunId(unittest.TestCase):
    def test_format(self):
        run_id = store.new_run_id()
        self.assertRegex(run_id, r"^\d{8}-\d{6}-[0-9a-f]{6}$")

    def test_format_many(self):
        """只断言格式，不断言"随机不重复"。

        背景（design-notes 第 17 条）：原测试断言"同一秒内 2000 个 id 全部唯一"，
        但 6 位十六进制、2000 次抽样下每次约有 11% 概率撞车 —— 这个测试本身就是
        flaky 来源，CI 上直接红了。唯一性不靠随机数保证（靠 allocate_run_id 的
        排他 mkdir，见下），概率断言删掉。
        """
        for _ in range(50):
            self.assertRegex(store.new_run_id(), r"^\d{8}-\d{6}-[0-9a-f]{6}$")


class TestAllocateRunId(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.store_dir = ".labsnap"

    def test_returns_id_with_dir_created(self):
        run_id = store.allocate_run_id(self.root, self.store_dir)
        self.assertTrue(store.run_dir(self.root, self.store_dir, run_id).is_dir())

    def test_skips_existing_dir(self):
        first = store.allocate_run_id(self.root, self.store_dir)
        second = store.allocate_run_id(self.root, self.store_dir)
        self.assertNotEqual(first, second)

    def test_gives_up_loudly(self):
        with self.assertRaises(RuntimeError):
            store.allocate_run_id(self.root, self.store_dir, attempts=0)

    def test_retries_until_id_is_free(self):
        """确定性地验证"撞了就重抽"：把 new_run_id 固定成先撞 3 次再换新。"""
        from unittest import mock

        seq = ["20261214-000000-aaaaaa"] * 3 + ["20261214-000000-bbbbbb"]
        gen = iter(seq)
        with mock.patch.object(store, "new_run_id", side_effect=lambda: next(gen)):
            first = store.allocate_run_id(self.root, self.store_dir)
            second = store.allocate_run_id(self.root, self.store_dir)

        self.assertEqual(first, "20261214-000000-aaaaaa")
        self.assertEqual(second, "20261214-000000-bbbbbb")


class TestAtomicWrite(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_write_json_roundtrip(self):
        target = self.tmp / "deep" / "nested" / "a.json"
        store.atomic_write_json(target, {"k": "中文", "n": 1})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"k": "中文", "n": 1})

    def test_no_tmp_left_behind(self):
        target = self.tmp / "a.json"
        store.atomic_write_json(target, {"a": 1})
        leftovers = [p.name for p in self.tmp.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftovers, [])


class TestSnapshotSchema(unittest.TestCase):
    def test_roundtrip(self):
        snap = Snapshot(labsnap_version="0.1.0", run=RunInfo(id="x", command=["python", "a.py"]))
        again = Snapshot.from_dict(snap.to_dict(), strict=True)
        self.assertEqual(again.run.command, ["python", "a.py"])
        self.assertEqual(again.schema_version, SCHEMA_VERSION)

    def test_unknown_field_ignored(self):
        raw = {"schema_version": SCHEMA_VERSION, "run": {"id": "x", "future_field": 1}}
        snap = Snapshot.from_dict(raw)
        self.assertEqual(snap.run.id, "x")

    def test_version_mismatch_strict_raises(self):
        with self.assertRaises(ValueError):
            Snapshot.from_dict({"schema_version": 999}, strict=True)


class TestProcessAlive(unittest.TestCase):
    def test_current_process_is_alive(self):
        self.assertTrue(store.process_alive(os.getpid()))

    def test_none_zero_negative_are_dead(self):
        self.assertFalse(store.process_alive(None))
        self.assertFalse(store.process_alive(0))
        self.assertFalse(store.process_alive(-5))

    def test_exited_process_is_dead(self):
        import subprocess
        import sys

        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self.assertFalse(store.process_alive(p.pid))

    def test_nonexistent_pid_is_dead(self):
        # 一个几乎不可能存在的 pid；Windows OpenProcess 返回 0，POSIX 抛 ProcessLookupError
        self.assertFalse(store.process_alive(2_000_000_000))


class TestResolve(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.store_dir = ".labsnap"
        for run_id in ("20260101-000000-aaaa", "20260102-000000-bbbb"):
            store.save_snapshot(self.root, self.store_dir, Snapshot(run=RunInfo(id=run_id)))

    def test_latest(self):
        self.assertEqual(
            store.resolve_run_id(self.root, self.store_dir, "latest"), "20260102-000000-bbbb"
        )

    def test_prefix(self):
        self.assertEqual(
            store.resolve_run_id(self.root, self.store_dir, "20260101"), "20260101-000000-aaaa"
        )

    def test_full_id(self):
        self.assertEqual(
            store.resolve_run_id(self.root, self.store_dir, "20260101-000000-aaaa"),
            "20260101-000000-aaaa",
        )

    def test_missing_raises(self):
        with self.assertRaises(store.SnapshotNotFound):
            store.resolve_run_id(self.root, self.store_dir, "20990101")

    def test_ambiguous_raises(self):
        store.save_snapshot(self.root, self.store_dir, Snapshot(run=RunInfo(id="20260101-000001-cccc")))
        with self.assertRaises(store.AmbiguousRunId):
            store.resolve_run_id(self.root, self.store_dir, "20260101-00000")

    def test_list_sorted_desc(self):
        ids = store.list_run_ids(self.root, self.store_dir)
        self.assertEqual(ids[0], "20260102-000000-bbbb")

    def test_list_orders_by_mtime_not_name(self):
        # design-notes #26/#35：同秒 run id 的目录名顺序是随机的。
        # 用 utime 强制让"字典序小"的快照变成最新，证明排序跟 mtime 走、不跟名字走。
        early = self.root / self.store_dir / "20260102-000000-bbbb" / "snapshot.json"
        late = self.root / self.store_dir / "20260101-000000-aaaa" / "snapshot.json"
        os.utime(early, (1_000_000_000, 1_000_000_000))
        os.utime(late, (2_000_000_000, 2_000_000_000))
        self.assertEqual(
            store.list_run_ids(self.root, self.store_dir),
            ["20260101-000000-aaaa", "20260102-000000-bbbb"],
        )
        self.assertEqual(
            store.resolve_run_id(self.root, self.store_dir, "latest"),
            "20260101-000000-aaaa",
        )


if __name__ == "__main__":
    unittest.main()
