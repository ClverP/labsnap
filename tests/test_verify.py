"""verify 测试：可重放 / 有偏差 / 不可重放 三条路径。"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.collect import collect_hardware  # noqa: E402
from labsnap.schema import EnvInfo, GitInfo, HardwareInfo, RunInfo, Snapshot  # noqa: E402
from labsnap.verify import verify_snapshot  # noqa: E402


class VerifyTestBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=str(self.root), capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def make_clean_snapshot(self) -> tuple[Snapshot, str]:
        self.git("init", "-b", "main")
        (self.root / "train.py").write_text("print(1)\n", encoding="utf-8")
        self.git("add", "train.py")
        self.git("commit", "-m", "init")
        sha = self.git("rev-parse", "HEAD")

        snap = Snapshot(run=RunInfo(
            id="20261220-140000-aaaaaa",
            command=[sys.executable, "-c", "print(1)"],
            cwd="$PROJECT",
            status="success",
            exit_code=0,
            duration_s=1.0,
        ))
        snap.git = GitInfo(is_repo=True, commit=sha, commit_short=sha[:7], branch="main", dirty=False)
        snap.env = EnvInfo(python=platform.python_version(), packages={})
        snap.hardware = HardwareInfo(gpus=collect_hardware().gpus)
        return snap, sha


class TestVerify(VerifyTestBase):
    def test_clean_snapshot_is_replayable(self):
        snap, _ = self.make_clean_snapshot()
        report = verify_snapshot(snap, self.root)
        self.assertFalse(report.has_failure, [c for c in report.checks if c.level == "fail"])
        self.assertEqual(report.verdict, "可重放")

    def test_dirty_worktree_is_not_replayable(self):
        snap, _ = self.make_clean_snapshot()
        snap.git.dirty = True
        snap.git.changed_files = 2
        report = verify_snapshot(snap, self.root)
        self.assertTrue(report.has_failure)
        self.assertEqual(report.verdict, "不可重放")

    def test_missing_commit_is_not_replayable(self):
        snap, _ = self.make_clean_snapshot()
        snap.git.commit = "0" * 40
        self.assertTrue(verify_snapshot(snap, self.root).has_failure)

    def test_not_a_repo_is_not_replayable(self):
        empty = Path(tempfile.mkdtemp())
        try:
            snap = Snapshot(run=RunInfo(id="x", command=[sys.executable], status="success"))
            report = verify_snapshot(snap, empty)
            self.assertTrue(report.has_failure)
        finally:
            shutil.rmtree(empty, ignore_errors=True)

    def test_missing_executable_is_not_replayable(self):
        snap, _ = self.make_clean_snapshot()
        snap.run.command = ["definitely-not-a-real-binary-xyz", "train.py"]
        self.assertTrue(verify_snapshot(snap, self.root).has_failure)

    def test_empty_command_is_not_replayable(self):
        snap, _ = self.make_clean_snapshot()
        snap.run.command = []
        self.assertTrue(verify_snapshot(snap, self.root).has_failure)

    def test_python_version_mismatch_is_warning_not_failure(self):
        snap, _ = self.make_clean_snapshot()
        snap.env.python = "3.0.0"
        report = verify_snapshot(snap, self.root)
        self.assertFalse(report.has_failure)
        self.assertEqual(report.verdict, "可重放（有偏差提醒）")

    def test_package_mismatch_is_warning(self):
        snap, _ = self.make_clean_snapshot()
        snap.env.packages = {"torch": "0.0.1"}
        report = verify_snapshot(snap, self.root)
        self.assertFalse(report.has_failure)
        self.assertTrue(any(c.name == "包版本" and c.level == "warn" for c in report.checks))

    def test_failed_run_is_warning(self):
        snap, _ = self.make_clean_snapshot()
        snap.run.status = "failed"
        snap.run.exit_code = 1
        report = verify_snapshot(snap, self.root)
        self.assertFalse(report.has_failure)
        self.assertEqual(report.verdict, "可重放（有偏差提醒）")

    def test_running_snapshot_is_not_replayable(self):
        snap, _ = self.make_clean_snapshot()
        snap.run.status = "running"
        self.assertTrue(verify_snapshot(snap, self.root).has_failure)

    def test_no_gpu_both_sides_is_ok(self):
        """记录时无 GPU、当前也无 GPU → 一致，不算偏差。CI 无卡 runner 上才会走到的分支。"""
        from unittest import mock

        snap, _ = self.make_clean_snapshot()
        snap.hardware.gpus = []
        with mock.patch("labsnap.verify.collect_hardware", return_value=HardwareInfo(gpus=[])):
            report = verify_snapshot(snap, self.root)
        self.assertEqual(report.verdict, "可重放")
        self.assertTrue(any(c.name == "GPU" and c.level == "ok" for c in report.checks))

    def test_no_gpu_recorded_but_current_has_one_is_warning(self):
        from unittest import mock

        snap, _ = self.make_clean_snapshot()
        snap.hardware.gpus = []
        with mock.patch("labsnap.verify.collect_hardware",
                        return_value=HardwareInfo(gpus=[{"name": "Fake GPU"}])):
            report = verify_snapshot(snap, self.root)
        self.assertFalse(report.has_failure)
        self.assertTrue(any(c.name == "GPU" and c.level == "warn" for c in report.checks))


if __name__ == "__main__":
    unittest.main()
