"""doctor 模块测试：自检项必须能真的抓到问题，而不只是打印 ok。"""

from __future__ import annotations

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
from labsnap.config import Config, load_config  # noqa: E402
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

    def add_snapshot(self, run_id: str, *, status: str = "success", commit: str | None = None) -> None:
        snap = Snapshot(run=RunInfo(id=run_id, status=status))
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
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["中断残留"], "warn")

    def test_no_orphan_when_all_finished(self):
        self.write_gitignore(".labsnap/\n")
        self.write_config()
        self.add_snapshot("20261214-000000-aaaaaa", status="success")
        self.assertEqual(_levels(run_checks(self.root, load_config(self.root)))["中断残留"], "ok")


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


if __name__ == "__main__":
    unittest.main()
