"""CLI 端到端测试：真的起子进程跑 `python -m labsnap`。

这样测的是用户实际看到的行为，不是内部函数的假设。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class CliTestBase(unittest.TestCase):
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
            env=_env(),
        )

    def latest_snapshot(self) -> dict:
        runs_dir = self.work / ".labsnap"
        dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
        return json.loads((dirs[-1] / "snapshot.json").read_text(encoding="utf-8"))


class TestInit(CliTestBase):
    def test_creates_config(self):
        result = self.cli("init")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.work / "labsnap.toml").is_file())

    def test_does_not_overwrite_without_force(self):
        self.cli("init")
        config = self.work / "labsnap.toml"
        config.write_text("# hand edited\n", encoding="utf-8")
        self.cli("init")
        self.assertEqual(config.read_text(encoding="utf-8"), "# hand edited\n")

    def test_force_overwrites(self):
        self.cli("init")
        (self.work / "labsnap.toml").write_text("# hand edited\n", encoding="utf-8")
        self.cli("init", "--force")
        self.assertIn("[project]", (self.work / "labsnap.toml").read_text(encoding="utf-8"))


class TestRun(CliTestBase):
    def test_success_records_metrics(self):
        script = (
            "import json;"
            "json.dump({'val_acc': 0.91, 'final_loss': 0.12}, open('metrics.json','w'))"
        )
        result = self.cli("run", "--", sys.executable, "-c", script)
        self.assertEqual(result.returncode, 0, result.stderr)

        snap = self.latest_snapshot()
        self.assertEqual(snap["run"]["status"], "success")
        self.assertEqual(snap["run"]["exit_code"], 0)
        self.assertEqual(snap["metrics"]["data"]["val_acc"], 0.91)
        self.assertGreater(snap["run"]["duration_s"], 0)
        self.assertTrue(snap["run"]["ended_at"])

    def test_failure_exit_code_propagates(self):
        result = self.cli("run", "--", sys.executable, "-c", "import sys; sys.exit(3)")
        self.assertEqual(result.returncode, 3)

        snap = self.latest_snapshot()
        self.assertEqual(snap["run"]["status"], "failed")
        self.assertEqual(snap["run"]["exit_code"], 3)

    def test_log_written(self):
        script = "print('hello-from-child')"
        self.cli("run", "--", sys.executable, "-c", script)
        runs_dir = self.work / ".labsnap"
        run_path = sorted(p for p in runs_dir.iterdir() if p.is_dir())[-1]
        log = (run_path / "stdout.log").read_text(encoding="utf-8", errors="replace")
        self.assertIn("hello-from-child", log)

    def test_no_command_is_user_error(self):
        result = self.cli("run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("没有要执行的命令", result.stderr)

    def test_missing_metrics_file_is_not_an_error(self):
        result = self.cli("run", "--", sys.executable, "-c", "print(1)")
        self.assertEqual(result.returncode, 0)
        snap = self.latest_snapshot()
        self.assertEqual(snap["metrics"]["data"], {})

    def test_hardware_collected(self):
        self.cli("run", "--", sys.executable, "-c", "pass")
        snap = self.latest_snapshot()
        self.assertGreater(snap["hardware"]["cpu_count"], 0)


class TestLsShow(CliTestBase):
    def setUp(self):
        super().setUp()
        self.cli("run", "--", sys.executable, "-c", "print(1)")

    def test_ls_lists_run(self):
        result = self.cli("ls")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SUCCESS", result.stdout.upper())

    def test_ls_on_empty_project(self):
        empty = Path(tempfile.mkdtemp())
        try:
            result = subprocess.run(
                [sys.executable, "-m", "labsnap", "ls"],
                cwd=str(empty),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=_env(),
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn("还没有任何快照", result.stdout)
        finally:
            shutil.rmtree(empty, ignore_errors=True)

    def test_show_latest(self):
        result = self.cli("show", "latest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("run", result.stdout)

    def test_show_json_parses(self):
        result = self.cli("show", "latest", "--json")
        payload = json.loads(result.stdout)
        self.assertEqual(payload["schema_version"], 1)

    def test_show_unknown_id_returns_2(self):
        result = self.cli("show", "20990101")
        self.assertEqual(result.returncode, 2)


class TestDiffReport(CliTestBase):
    def _run_with_acc(self, acc: float) -> None:
        script = f"import json;json.dump({{'val_acc': {acc}}}, open('metrics.json','w'))"
        result = self.cli("run", "--", sys.executable, "-c", script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_diff_needs_two_runs(self):
        self._run_with_acc(0.8)
        result = self.cli("diff")
        self.assertEqual(result.returncode, 2)
        self.assertIn("至少需要两次", result.stderr)

    def test_diff_compares_last_two_by_default(self):
        self._run_with_acc(0.80)
        self._run_with_acc(0.90)
        result = self.cli("diff")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("val_acc", result.stdout)
        self.assertIn("处差异", result.stdout)

    def test_diff_single_arg_uses_previous(self):
        self._run_with_acc(0.80)
        self._run_with_acc(0.90)
        result = self.cli("diff", "latest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("val_acc", result.stdout)

    def test_diff_json_is_parseable(self):
        self._run_with_acc(0.80)
        self._run_with_acc(0.90)
        result = self.cli("diff", "--json")
        payload = json.loads(result.stdout)
        self.assertEqual(payload["total_changes"] > 0, True)
        names = [s["name"] for s in payload["sections"]]
        self.assertIn("指标", names)

    def test_diff_same_run_twice(self):
        self._run_with_acc(0.80)
        result = self.cli("diff", "latest", "latest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("完全一致", result.stdout)

    def test_report_single(self):
        self._run_with_acc(0.91)
        result = self.cli("report", "-o", "one.html")
        self.assertEqual(result.returncode, 0, result.stderr)
        page = (self.work / "one.html").read_text(encoding="utf-8")
        self.assertIn("<!doctype html>", page)
        self.assertIn("val_acc", page)

    def test_report_comparison(self):
        self._run_with_acc(0.80)
        self._run_with_acc(0.90)
        result = self.cli("report", "latest", "latest", "-o", "cmp.html")
        self.assertEqual(result.returncode, 0, result.stderr)
        page = (self.work / "cmp.html").read_text(encoding="utf-8")
        self.assertIn("实验对比", page)

    def test_report_default_filename(self):
        self._run_with_acc(0.91)
        result = self.cli("report")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.work / "report.html").is_file())


class TestOnlyAndDoctor(CliTestBase):
    def _run_with_acc(self, acc: float) -> None:
        script = f"import json;json.dump({{'val_acc': {acc}}}, open('metrics.json','w'))"
        self.assertEqual(self.cli("run", "--", sys.executable, "-c", script).returncode, 0)

    def test_only_filters_sections(self):
        self._run_with_acc(0.8)
        self._run_with_acc(0.9)
        result = self.cli("diff", "--only", "metrics")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("指标", result.stdout)
        self.assertNotIn("\n执行\n", result.stdout)
        self.assertNotIn("\n环境\n", result.stdout)

    def test_only_accepts_english_alias(self):
        self._run_with_acc(0.8)
        self._run_with_acc(0.9)
        result = self.cli("diff", "--only", "exec,metrics")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("\n执行\n", result.stdout)
        self.assertIn("\n指标\n", result.stdout)
        self.assertNotIn("\n环境\n", result.stdout)

    def test_only_unknown_section_is_user_error(self):
        self._run_with_acc(0.8)
        self._run_with_acc(0.9)
        result = self.cli("diff", "--only", "不存在")
        self.assertEqual(result.returncode, 2)
        self.assertIn("不认识的节", result.stderr)

    def test_doctor_passes_on_clean_project(self):
        (self.work / ".gitignore").write_text(".labsnap/\n", encoding="utf-8")
        self.cli("init")
        result = self.cli("doctor")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[ok]", result.stdout)

    def test_doctor_fails_without_gitignore(self):
        self.cli("init")
        self._run_with_acc(0.8)
        result = self.cli("doctor")
        self.assertEqual(result.returncode, 1)
        self.assertIn("[fail]", result.stdout)


class TestExportCommand(CliTestBase):
    def _run(self) -> None:
        script = "import json;json.dump({'val_acc': 0.91}, open('metrics.json','w'))"
        self.assertEqual(self.cli("run", "--", sys.executable, "-c", script).returncode, 0)

    def test_export_writes_redacted_file(self):
        self._run()
        result = self.cli("export", "-o", "share.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (self.work / "share.json").read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertEqual(data["env"]["hostname"], "<host>")
        self.assertNotIn("Users", json.dumps(data["env"], ensure_ascii=False))
        self.assertIn("val_acc", text)

    def test_export_default_name(self):
        self._run()
        result = self.cli("export")
        self.assertEqual(result.returncode, 0, result.stderr)
        files = list(self.work.glob("labsnap-*.json"))
        self.assertEqual(len(files), 1, result.stdout)

    def test_export_unknown_id(self):
        self._run()
        result = self.cli("export", "20990101")
        self.assertEqual(result.returncode, 2)


class TestVerifyCommand(CliTestBase):
    def _git(self, *args: str) -> None:
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=str(self.work), capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def _init_repo(self) -> None:
        (self.work / ".gitignore").write_text(".labsnap/\nmetrics.json\n", encoding="utf-8")
        self._git("init", "-b", "main")
        self._git("add", ".gitignore")
        self._git("commit", "-m", "init")

    def test_clean_run_is_replayable(self):
        self._init_repo()
        self.assertEqual(self.cli("run", "--", sys.executable, "-c", "print(1)").returncode, 0)
        result = self.cli("verify", "latest")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("可重放", result.stdout)

    def test_no_git_is_not_replayable(self):
        self.assertEqual(self.cli("run", "--", sys.executable, "-c", "print(1)").returncode, 0)
        result = self.cli("verify")
        self.assertEqual(result.returncode, 1)
        self.assertIn("不可重放", result.stdout)

    def test_verify_json(self):
        self._init_repo()
        self.cli("run", "--", sys.executable, "-c", "print(1)")
        result = self.cli("verify", "latest", "--json")
        payload = json.loads(result.stdout)
        self.assertEqual(payload["run_id"].count("-"), 2)
        self.assertIn("checks", payload)


if __name__ == "__main__":
    unittest.main()
