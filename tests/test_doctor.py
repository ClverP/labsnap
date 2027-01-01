"""doctor 模块测试：自检项必须能真的抓到问题，而不只是打印 ok。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap import store  # noqa: E402
from labsnap.config import load_config  # noqa: E402
from labsnap.doctor import has_failure, run_checks, store_is_ignored  # noqa: E402
from labsnap.schema import RunInfo, Snapshot  # noqa: E402


def _levels(findings) -> dict[str, str]:
    return {f.name: f.level for f in findings}


class DoctorTestBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def write_gitignore(self, text: str) -> None:
        (self.root / ".gitignore").write_text(text, encoding="utf-8")

    def write_config(self, *, redact: bool = True, env_whitelist=None) -> None:
        lines = [
            "[store]",
            'dir = ".labsnap"',
            f"redact = {'true' if redact else 'false'}",
            "[collect]",
        ]
        if env_whitelist is None:
            lines.append('env_whitelist = ["CUDA_VISIBLE_DEVICES"]')
        else:
            quoted = ", ".join(f'"{n}"' for n in env_whitelist)
            lines.append(f"env_whitelist = [{quoted}]")
        (self.root / "labsnap.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def add_snapshot(self, run_id: str, *, status: str = "success", commit: str | None = None,
                     pid: int | None = None) -> None:
        snap = Snapshot(run=RunInfo(id=run_id, status=status, pid=pid))
        snap.git.commit = commit
        store.save_snapshot(self.root, ".labsnap", snap)


class TestIgnoreRule(DoctorTestBase):
    def test_ignored_by_gitignore_text(self):
        self.write_gitignore(".labsnap/\n")
        self.assertTrue(store_is_ignored(self.root, ".labsnap"))

    def test_not_ignored(self):
        self.write_gitignore("__pycache__/\n")
        self.assertFalse(store_is_ignored(self.root, ".labsnap"))

    def test_no_gitignore_file(self):
        self.assertFalse(store_is_ignored(self.root, ".labsnap"))


class TestChecks(DoctorTestBase):
    def test_all_ok_minimal(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        levels = _levels(run_checks(self.root, load_config(self.root)))
        self.assertEqual(levels["忽略规则"], "ok")
        self.assertEqual(levels["脱敏"], "ok")
        self.assertEqual(levels["环境变量白名单"], "ok")

    def test_missing_gitignore_with_snapshots_is_fail(self):
        self.write_config()
        self.add_snapshot("20261214-000000-aaaaaa")
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["忽略规则"], "fail")

    def test_missing_gitignore_without_snapshots_is_warn(self):
        self.write_config()
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["忽略规则"], "warn")

    def test_redact_off_is_warn(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config(redact=False)
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["脱敏"], "warn")

    def test_suspicious_env_var_is_fail(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config(env_whitelist=["CUDA_VISIBLE_DEVICES", "OPENAI_API_KEY"])
        findings = run_checks(self.root, load_config(self.root))
        self.assertEqual(_levels(findings)["环境变量白名单"], "fail")
        self.assertTrue(has_failure(findings))

    def test_running_orphan_detected(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        self.add_snapshot("20261214-000000-aaaaaa", status="running")
        findings = run_checks(self.root, load_config(self.root))
        self.assertEqual(_levels(findings)["中断残留"], "warn")
        # 提示里必须指向真实存在的命令（design-notes 第 27 条：prune 做了，文案还写着"尚未实现"）
        hint = next(f.hint for f in findings if f.name == "中断残留")
        self.assertIn("labsnap prune", hint)
        self.assertNotIn("尚未实现", hint)

    def test_no_orphan_when_all_finished(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        self.add_snapshot("20261214-000000-aaaaaa", status="success")
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["中断残留"], "ok")

    def test_alive_pid_is_in_progress_not_orphan(self):
        # v0.12：pid 还活着 → "进行中"（ok），不算中断残留
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        self.add_snapshot("20261214-000000-aaaaaa", status="running", pid=os.getpid())
        findings = run_checks(self.root, load_config(self.root))
        levels = _levels(findings)
        self.assertEqual(levels["进行中"], "ok")
        self.assertEqual(levels["中断残留"], "ok")

    def test_dead_pid_is_orphan(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self.add_snapshot("20261214-000000-aaaaaa", status="running", pid=p.pid)
        findings = run_checks(self.root, load_config(self.root))
        levels = _levels(findings)
        self.assertEqual(levels["中断残留"], "warn")
        self.assertNotIn("进行中", levels)


class TestCommitAnchor(DoctorTestBase):
    def _git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_reachable_commit_ok_and_stale_commit_warn(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        self._git("init", "-b", "main")
        (self.root / "a.txt").write_text("x", encoding="utf-8")
        self._git("add", "a.txt")
        self._git("commit", "-m", "init")
        sha = self._git("rev-parse", "HEAD")

        self.add_snapshot("20261214-000000-aaaaaa", commit=sha)
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["commit 锚点"], "ok")

        self.add_snapshot("20261214-000001-bbbbbb", commit="0" * 40)
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["commit 锚点"], "warn")

    def test_git_check_ignore_used_when_repo(self):
        self.write_config()
        self._git("init", "-b", "main")
        self.write_gitignore(".labsnap/\n")
        self.assertTrue(store_is_ignored(self.root, ".labsnap"))


class TestTbDirsFinding(DoctorTestBase):
    def _tb(self):
        findings = run_checks(self.root, load_config(self.root))
        return next(f for f in findings if f.name == "TensorBoard 目录")

    def test_missing_dirs_is_info_only(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        f = self._tb()
        self.assertEqual(f.level, "ok")
        self.assertIn("runs/ 不存在", f.detail)
        self.assertIn("logs/ 不存在", f.detail)

    def test_counts_event_files(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        (self.root / "runs" / "exp1").mkdir(parents=True)
        (self.root / "runs" / "exp1" / "events.out.tfevents.1").write_bytes(b"x")
        f = self._tb()
        self.assertEqual(f.level, "ok")
        self.assertIn("runs/ 有 1 个 event 文件", f.detail)
        self.assertIn("logs/ 不存在", f.detail)

    def test_disabled_when_tb_dirs_empty(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        with (self.root / "labsnap.toml").open("a", encoding="utf-8") as fh:
            fh.write("[metrics]\ntb_dirs = []\n")
        f = self._tb()
        self.assertEqual(f.level, "ok")
        self.assertIn("已关闭", f.detail)


if __name__ == "__main__":
    unittest.main()
