"""TensorBoard 标量接入快照的测试。

合成字节复用 test_tb 里的小构造器（同样的原理：自己拼 TFRecord + protobuf，
不依赖 tensorflow/tensorboard）。CLI 端再用子进程跑一遍，确认真实路径通。
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (SRC, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from labsnap import collect  # noqa: E402
from labsnap.agg import aggregate  # noqa: E402
from labsnap.config import Config  # noqa: E402
from labsnap.diff import diff_snapshots  # noqa: E402
from labsnap.schema import Snapshot, TbInfo, effective_metrics  # noqa: E402
from test_tb import _event, _summary, _tfrecord, _value_simple  # noqa: E402


def _events_bytes(points: list[tuple[str, int, float]]) -> bytes:
    """把 (tag, step, value) 序列拼成最小 event 文件内容。"""
    out = b""
    for tag, step, value in points:
        out += _tfrecord(_event(1000.0 + step, step, _summary(_value_simple(tag, value))))
    return out


class TbCollectTestBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cwd = self.root
        self.cfg = Config(source=self.root / "labsnap.toml")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def write_events(self, rel: str, points: list[tuple[str, int, float]], mtime: float | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_events_bytes(points))
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path


class TestCollectTb(TbCollectTestBase):
    def test_collects_scalars_from_new_file(self):
        self.write_events("runs/exp1/events.out.tfevents.1", [("val/acc", 1, 0.8), ("val/acc", 2, 0.9)])
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(len(tb.files), 1)
        self.assertTrue(tb.files[0].startswith("runs/"))
        self.assertAlmostEqual(tb.scalars["val/acc"]["last_value"], 0.9, places=6)
        self.assertEqual(tb.scalars["val/acc"]["count"], 2)
        self.assertEqual(tb.skipped, [])

    def test_ignores_old_files(self):
        # 上一次实验留下的 event：mtime 在本次启动之前 → 不能算到这次头上
        self.write_events("runs/old/events.out.tfevents.1", [("val/acc", 1, 0.1)], mtime=time.time() - 3600)
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time())
        self.assertEqual(tb.files, [])
        self.assertEqual(tb.scalars, {})

    def test_old_and_new_mixed_only_new_kept(self):
        self.write_events("runs/old/events.out.tfevents.1", [("val/acc", 1, 0.1)], mtime=time.time() - 3600)
        self.write_events("runs/new/events.out.tfevents.2", [("val/acc", 1, 0.9)])
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(len(tb.files), 1)
        self.assertIn("new", tb.files[0])
        self.assertAlmostEqual(tb.scalars["val/acc"]["last_value"], 0.9, places=6)

    def test_missing_dirs_are_silent(self):
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(tb.files, [])
        self.assertEqual(tb.skipped, [])

    def test_empty_tb_dirs_disables_scan(self):
        self.write_events("runs/exp/events.out.tfevents.1", [("val/acc", 1, 0.9)])
        cfg = Config(source=self.root / "labsnap.toml", tb_dirs=[])
        tb = collect.collect_tb(self.cwd, self.root, cfg, time.time() - 5)
        self.assertEqual(tb.files, [])

    def test_custom_dir_from_config(self):
        self.write_events("tb_logs/exp/events.out.tfevents.1", [("loss", 1, 0.5)])
        cfg = Config(source=self.root / "labsnap.toml", tb_dirs=["tb_logs"])
        tb = collect.collect_tb(self.cwd, self.root, cfg, time.time() - 5)
        self.assertEqual(len(tb.files), 1)
        self.assertEqual(tb.scalars["loss"]["last_value"], 0.5)

    def test_corrupt_file_recorded_as_skipped_not_raised(self):
        path = self.write_events("runs/bad/events.out.tfevents.1", [("val/acc", 1, 0.9)])
        data = bytearray(path.read_bytes())
        data[-1] ^= 0xFF
        path.write_bytes(bytes(data))
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(tb.files, [])
        self.assertEqual(len(tb.skipped), 1)
        self.assertIn("events.out.tfevents.1", tb.skipped[0])

    def test_oversized_file_skipped(self):
        self.write_events("runs/big/events.out.tfevents.1", [("val/acc", 1, 0.9)])
        with mock.patch.object(collect, "TB_MAX_BYTES", 10):
            tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(tb.files, [])
        self.assertEqual(len(tb.skipped), 1)
        self.assertIn("上限", tb.skipped[0])

    def test_depth_limit(self):
        # 直接放在 runs 下（深度 0）和在 runs/a/b 下（深度 2）都能读到；runs/a/b/c 太深
        self.write_events("runs/events.out.tfevents.top", [("top", 1, 1.0)])
        self.write_events("runs/a/b/events.out.tfevents.deep", [("deep", 1, 2.0)])
        self.write_events("runs/a/b/c/events.out.tfevents.too_deep", [("too_deep", 1, 3.0)])
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        names = " ".join(tb.files)
        self.assertIn("events.out.tfevents.top", names)
        self.assertIn("events.out.tfevents.deep", names)
        self.assertNotIn("too_deep", names)
        self.assertNotIn("too_deep", tb.scalars)

    def test_file_count_cap(self):
        for i in range(4):
            self.write_events(f"runs/e{i}/events.out.tfevents.{i}", [(f"t{i}", 1, float(i))])
        with mock.patch.object(collect, "TB_MAX_FILES", 2):
            tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertEqual(len(tb.files), 2)
        self.assertEqual(len(tb.skipped), 2)

    def test_paths_are_relative_not_absolute(self):
        self.write_events("runs/exp/events.out.tfevents.1", [("val/acc", 1, 0.9)])
        tb = collect.collect_tb(self.cwd, self.root, self.cfg, time.time() - 5)
        self.assertFalse(Path(tb.files[0]).is_absolute())
        self.assertNotIn(str(self.root), tb.files[0])


class TestMetricsWindow(TbCollectTestBase):
    """和 TensorBoard 采集同一条规则：mtime 早于启动的 metrics.json 不算本次的。"""

    def _write_metrics(self, value: float, mtime: float | None = None) -> Path:
        path = self.root / "metrics.json"
        path.write_text(json.dumps({"val_acc": value}), encoding="utf-8")
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def test_stale_file_ignored_when_since_given(self):
        self._write_metrics(0.5, mtime=time.time() - 3600)
        info = collect.collect_metrics(self.root, self.cfg, since_epoch=time.time())
        self.assertEqual(info.data, {})

    def test_fresh_file_read_when_since_given(self):
        self._write_metrics(0.9, mtime=time.time())
        info = collect.collect_metrics(self.root, self.cfg, since_epoch=time.time() - 60)
        self.assertEqual(info.data, {"val_acc": 0.9})

    def test_without_since_keeps_old_behaviour(self):
        self._write_metrics(0.5, mtime=time.time() - 3600)
        info = collect.collect_metrics(self.root, self.cfg)
        self.assertEqual(info.data, {"val_acc": 0.5})


class TestEffectiveMetrics(unittest.TestCase):
    def test_tb_last_values_are_used(self):
        snap = Snapshot()
        snap.tb = TbInfo(scalars={"val/acc": {"count": 3, "last_step": 2, "last_value": 0.9,
                                              "min": 0.5, "max": 0.9}})
        self.assertEqual(effective_metrics(snap), {"val/acc": 0.9})

    def test_metrics_json_wins_on_same_key(self):
        snap = Snapshot()
        snap.metrics.data = {"val/acc": 0.95, "seed": 42}
        snap.tb = TbInfo(scalars={"val/acc": {"count": 1, "last_step": 0, "last_value": 0.9,
                                              "min": 0.9, "max": 0.9},
                                   "train/loss": {"count": 1, "last_step": 0, "last_value": 0.1,
                                                  "min": 0.1, "max": 0.1}})
        merged = effective_metrics(snap)
        self.assertEqual(merged["val/acc"], 0.95)
        self.assertEqual(merged["seed"], 42)
        self.assertEqual(merged["train/loss"], 0.1)

    def test_empty_entry_without_last_value_ignored(self):
        snap = Snapshot()
        snap.tb = TbInfo(scalars={"broken": {"count": 0}})
        self.assertEqual(effective_metrics(snap), {})


class TestSnapshotRoundTrip(unittest.TestCase):
    def test_tb_survives_to_dict_and_from_dict(self):
        snap = Snapshot()
        snap.tb = TbInfo(
            files=["runs/exp/events.out.tfevents.1"],
            skipped=["runs/exp/bad (truncated)"],
            scalars={"val/acc": {"count": 2, "last_step": 1, "last_value": 0.9, "min": 0.8, "max": 0.9}},
        )
        restored = Snapshot.from_dict(snap.to_dict())
        self.assertEqual(restored.tb.files, snap.tb.files)
        self.assertEqual(restored.tb.skipped, snap.tb.skipped)
        self.assertAlmostEqual(restored.tb.scalars["val/acc"]["last_value"], 0.9, places=6)

    def test_old_snapshot_without_tb_still_loads(self):
        raw = Snapshot().to_dict()
        raw.pop("tb")  # v0.7 及更早写的快照没有这个字段
        snap = Snapshot.from_dict(raw)
        self.assertEqual(snap.tb, TbInfo())
        self.assertEqual(effective_metrics(snap), {})


class TestDiffAndAggUseTb(TbCollectTestBase):
    def _snap(self, run_id: str, value: float) -> Snapshot:
        snap = Snapshot()
        snap.run.id = run_id
        snap.tb = TbInfo(scalars={"val/acc": {"count": 1, "last_step": 0, "last_value": value,
                                              "min": value, "max": value}})
        return snap

    def test_diff_compares_tb_only_metrics(self):
        result = diff_snapshots(self._snap("a", 0.80), self._snap("b", 0.90))
        metrics_section = next(s for s in result.sections if s.name == "指标")
        self.assertEqual([c.key for c in metrics_section.changes], ["val/acc"])
        self.assertAlmostEqual(metrics_section.changes[0].delta, 0.10, places=6)

    def test_agg_includes_tb_only_metrics(self):
        rows = aggregate([self._snap("a", 0.80), self._snap("b", 0.90)])
        row = next(r for r in rows if r.key == "val/acc")
        self.assertEqual(row.n, 2)
        self.assertAlmostEqual(row.mean, 0.85, places=6)
        self.assertIsNotNone(row.std)

    def test_agg_metrics_json_overrides_tb(self):
        snap = self._snap("a", 0.80)
        snap.metrics.data = {"val/acc": 0.5}
        rows = aggregate([snap])
        row = next(r for r in rows if r.key == "val/acc")
        self.assertEqual(row.n, 1)
        self.assertAlmostEqual(row.mean, 0.5, places=6)


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class TestCliTbIntegration(unittest.TestCase):
    """端到端：脚本只往 runs/ 写 event 文件，不写 metrics.json。"""

    def setUp(self):
        self.work = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "labsnap", *args],
            cwd=str(self.work),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_cli_env(),
        )

    def latest_snapshot(self) -> dict:
        # 不能按目录名排序：run id 是"秒级时间 + 随机十六进制"，两次运行落在同一秒时
        # 名字顺序是随机的。按 snapshot.json 的 mtime（纳秒）取最新才稳。
        files = [
            p / "snapshot.json"
            for p in (self.work / ".labsnap").iterdir()
            if (p / "snapshot.json").is_file()
        ]
        latest = max(files, key=lambda f: f.stat().st_mtime_ns)
        return json.loads(latest.read_text(encoding="utf-8"))

    def test_run_captures_tb_scalars(self):
        blob = base64.b64encode(
            _events_bytes([("val/acc", 1, 0.8), ("val/acc", 2, 0.9), ("train/loss", 2, 0.25)])
        ).decode("ascii")
        script = (
            "import base64, pathlib;"
            "d = pathlib.Path('runs/exp1'); d.mkdir(parents=True, exist_ok=True);"
            f"(d / 'events.out.tfevents.1').write_bytes(base64.b64decode({blob!r}))"
        )
        result = self.cli("run", "--", sys.executable, "-c", script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tb", result.stdout)
        self.assertIn("2 个标量", result.stdout)

        snap = self.latest_snapshot()
        self.assertEqual(snap["tb"]["files"], ["runs/exp1/events.out.tfevents.1"])
        self.assertAlmostEqual(snap["tb"]["scalars"]["val/acc"]["last_value"], 0.9, places=6)
        self.assertEqual(snap["tb"]["scalars"]["train/loss"]["count"], 1)
        # 没有 metrics.json 也照常有指标可看
        self.assertEqual(snap["metrics"]["data"], {})

        shown = self.cli("show", "latest")
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertIn("TensorBoard", shown.stdout)
        self.assertIn("val/acc", shown.stdout)

        agg = self.cli("agg", "--last", "1")
        self.assertEqual(agg.returncode, 0, agg.stderr)
        self.assertIn("val/acc", agg.stdout)

        listed = self.cli("ls")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertIn("val/acc=0.9", listed.stdout)

    def test_second_run_does_not_reuse_first_runs_events(self):
        blob = base64.b64encode(_events_bytes([("val/acc", 1, 0.7)])).decode("ascii")
        script = (
            "import base64, pathlib;"
            "d = pathlib.Path('runs/first'); d.mkdir(parents=True, exist_ok=True);"
            f"(d / 'events.out.tfevents.1').write_bytes(base64.b64decode({blob!r}))"
        )
        self.assertEqual(self.cli("run", "--", sys.executable, "-c", script).returncode, 0)
        # 第二次跑什么都不写：上一次的 event 文件还在磁盘上，但不能被算进这次
        second = self.cli("run", "--", sys.executable, "-c", "print('no events')")
        self.assertEqual(second.returncode, 0, second.stderr)
        snap = self.latest_snapshot()
        self.assertEqual(snap["tb"]["files"], [])
        self.assertEqual(snap["tb"]["scalars"], {})


if __name__ == "__main__":
    unittest.main()
