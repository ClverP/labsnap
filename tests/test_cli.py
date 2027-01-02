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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap import store  # noqa: E402
from labsnap.schema import RunInfo, Snapshot  # noqa: E402


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("LABSNAP_LANG", None)  # 外部 shell 设了英文也不能影响默认中文测试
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
        # 按 snapshot.json 的 mtime 取最新：同一秒内两次运行的目录名顺序是随机的
        runs_dir = self.work / ".labsnap"
        files = [p / "snapshot.json" for p in runs_dir.iterdir() if (p / "snapshot.json").is_file()]
        latest = max(files, key=lambda f: f.stat().st_mtime_ns)
        return json.loads(latest.read_text(encoding="utf-8"))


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

    def test_stale_metrics_from_previous_run_not_reused(self):
        # 第一次正常写出 metrics.json
        first = self.cli("run", "--", sys.executable, "-c",
                         "import json; json.dump({'val_acc': 0.91}, open('metrics.json','w'))")
        self.assertEqual(first.returncode, 0, first.stderr)
        # 第二次在写指标之前就崩溃：上一次留下的 metrics.json 不能被算到这次头上
        second = self.cli("run", "--", sys.executable, "-c", "import sys; sys.exit(1)")
        self.assertEqual(second.returncode, 1)
        snap = self.latest_snapshot()
        self.assertEqual(snap["run"]["status"], "failed")
        self.assertEqual(snap["metrics"]["data"], {})
        self.assertIn("上次运行留下", second.stdout)

    def test_metrics_rewritten_each_run_are_used(self):
        self.cli("run", "--", sys.executable, "-c",
                 "import json; json.dump({'val_acc': 0.5}, open('metrics.json','w'))")
        self.cli("run", "--", sys.executable, "-c",
                 "import json; json.dump({'val_acc': 0.9}, open('metrics.json','w'))")
        snap = self.latest_snapshot()
        self.assertEqual(snap["metrics"]["data"], {"val_acc": 0.9})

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

    def test_ls_distinguishes_live_and_dead_running(self):
        # v0.12：活 pid → running；死 pid → running*（可能残留）
        live = Snapshot(run=RunInfo(id="20260101-000000-aaaaaa", status="running",
                                    command=["x"], pid=os.getpid()))
        store.save_snapshot(self.work, ".labsnap", live)
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        dead = Snapshot(run=RunInfo(id="20260101-000000-bbbbbb", status="running",
                                    command=["x"], pid=p.pid))
        store.save_snapshot(self.work, ".labsnap", dead)
        r = self.cli("ls")
        self.assertEqual(r.returncode, 0, r.stderr)
        # "running" 是 "running*" 的前缀，用带空格的形式区分活/死两行
        self.assertIn("running ", r.stdout)
        self.assertIn("running*", r.stdout)

    def test_ls_json_includes_pid_and_alive(self):
        # v0.16：ls --json 行尾追加 pid / alive（alive 只对 running 快照有意义）
        live = Snapshot(run=RunInfo(id="20260101-000000-aaaaaa", status="running",
                                    command=["x"], pid=os.getpid(),
                                    started_at=store.iso(store.utc_now())))
        store.save_snapshot(self.work, ".labsnap", live)
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        dead = Snapshot(run=RunInfo(id="20260101-000000-bbbbbb", status="running",
                                    command=["x"], pid=p.pid,
                                    started_at=store.iso(store.utc_now())))
        store.save_snapshot(self.work, ".labsnap", dead)
        done = Snapshot(run=RunInfo(id="20260101-000000-cccccc", status="success",
                                    command=["x"], pid=p.pid))
        store.save_snapshot(self.work, ".labsnap", done)
        r = self.cli("ls", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        payload = json.loads(r.stdout)
        rows = {row[0]: row for row in payload["runs"]}
        # setUp 已经跑过一次 run，所以只断言我们造的三条都在，不锁 total
        self.assertGreaterEqual(payload["total"], 3)
        self.assertIn("20260101-000000-aaaaaa", rows)
        self.assertEqual(rows["20260101-000000-aaaaaa"][6], os.getpid())
        self.assertIs(rows["20260101-000000-aaaaaa"][7], True)
        self.assertIs(rows["20260101-000000-bbbbbb"][7], False)
        self.assertIsNone(rows["20260101-000000-cccccc"][7])

    def test_doctor_json_is_parseable(self):
        # v0.16：doctor --json 供脚本/CI 消费。
        # setUp 的目录里有快照但没 gitignore → doctor 按设计返回 1；JSON 仍然完整可解析。
        r = self.cli("doctor", "--json")
        self.assertIn(r.returncode, (0, 1))
        payload = json.loads(r.stdout)
        self.assertIn("has_failure", payload)
        self.assertIn("warnings", payload)
        self.assertTrue(payload["findings"])
        self.assertTrue(all({"level", "name", "detail", "hint"} <= set(f) for f in payload["findings"]))

    def test_show_running_reports_pid_state(self):
        # v0.12.2：show 对 running 快照显示 pid 与存活状态
        live = Snapshot(run=RunInfo(id="20260101-000000-aaaaaa", status="running",
                                    command=["x"], pid=os.getpid()))
        store.save_snapshot(self.work, ".labsnap", live)
        r = self.cli("show", "20260101-000000-aaaaaa")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("pid", r.stdout)
        self.assertIn("运行中", r.stdout)

        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        dead = Snapshot(run=RunInfo(id="20260101-000000-bbbbbb", status="running",
                                    command=["x"], pid=p.pid))
        store.save_snapshot(self.work, ".labsnap", dead)
        r2 = self.cli("show", "20260101-000000-bbbbbb")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("已退出", r2.stdout)

        # 复用态：pid 活着但快照早于进程创建 → "已被其他进程复用"
        recycled = Snapshot(run=RunInfo(id="20260101-000000-cccccc", status="running",
                                        command=["x"], pid=os.getpid(),
                                        started_at="2026-01-01T00:00:00Z"))
        store.save_snapshot(self.work, ".labsnap", recycled)
        r3 = self.cli("show", "20260101-000000-cccccc")
        self.assertEqual(r3.returncode, 0, r3.stderr)
        self.assertIn("已被其他进程复用", r3.stdout)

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


class TestRerun(CliTestBase):
    def _git(self, *args: str) -> None:
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=str(self.work), capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def _init_repo(self) -> None:
        (self.work / ".gitignore").write_text(".labsnap/\nmetrics.json\nflag.txt\n", encoding="utf-8")
        self._git("init", "-b", "main")
        self._git("add", ".gitignore")
        self._git("commit", "-m", "init")

    def _run_id(self, result: subprocess.CompletedProcess) -> str:
        import re
        m = re.search(r"run (\d{8}-\d{6}-[0-9a-f]{6})", result.stdout)
        self.assertIsNotNone(m, result.stdout)
        return m.group(1)

    def test_rerun_dry_run_does_not_execute(self):
        self._init_repo()
        before = set((self.work / ".labsnap").iterdir()) if (self.work / ".labsnap").exists() else set()
        r = self.cli("run", "--", sys.executable, str(ROOT / "examples" / "toy_experiment.py"), "42")
        self.assertEqual(r.returncode, 0, r.stderr)
        before = {p.name for p in (self.work / ".labsnap").iterdir()}
        d = self.cli("rerun", "latest", "--dry-run")
        self.assertEqual(d.returncode, 0, d.stdout + d.stderr)
        self.assertIn("将执行", d.stdout)
        after = {p.name for p in (self.work / ".labsnap").iterdir()}
        self.assertEqual(before, after)

    def test_rerun_identical_metrics(self):
        self._init_repo()
        r = self.cli("run", "--", sys.executable, str(ROOT / "examples" / "toy_experiment.py"), "42")
        self.assertEqual(r.returncode, 0, r.stderr)
        res = self.cli("rerun", "latest")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("全部一致", res.stdout)

    def test_rerun_refuses_when_not_replayable_then_force_runs(self):
        r = self.cli("run", "--", sys.executable, str(ROOT / "examples" / "toy_experiment.py"), "42")
        self.assertEqual(r.returncode, 0, r.stderr)
        refused = self.cli("rerun", "latest")
        self.assertEqual(refused.returncode, 1)
        self.assertIn("拒绝重跑", refused.stderr)
        forced = self.cli("rerun", "latest", "--force")
        self.assertEqual(forced.returncode, 0, forced.stdout + forced.stderr)
        self.assertIn("全部一致", forced.stdout)

    def test_rerun_detects_divergence_and_tolerance(self):
        self._init_repo()
        (self.work / "flag.txt").write_text("a", encoding="utf-8")
        script = (
            "import json;"
            "v=0.5 if open('flag.txt').read().strip()=='a' else 0.9;"
            "json.dump({'val_acc': v}, open('metrics.json','w'))"
        )
        r = self.cli("run", "--", sys.executable, "-c", script)
        self.assertEqual(r.returncode, 0, r.stderr)
        orig = self._run_id(r)

        (self.work / "flag.txt").write_text("b", encoding="utf-8")
        # flag.txt 是 untracked → 工作区 dirty → verify 判不可重放；--force 跳过
        res = self.cli("rerun", orig, "--force")
        self.assertEqual(res.returncode, 1, res.stdout)
        self.assertIn("不一致", res.stdout)
        self.assertIn("val_acc", res.stdout)

        # 容差 0.5：差值 0.4 在容差内
        tol = self.cli("rerun", orig, "--force", "--tol", "0.5")
        self.assertEqual(tol.returncode, 0, tol.stdout)
        self.assertIn("全部一致", tol.stdout)

    def test_rerun_unknown_id(self):
        r = self.cli("rerun", "20990101")
        self.assertEqual(r.returncode, 2)


    def test_show_broken_snapshot_is_readable_error(self):
        # v0.15：结构损坏的快照给出可读报错 + 退出码 2，不甩 traceback
        snap_dir = self.work / ".labsnap" / "20260101-000000-aaaaaa"
        snap_dir.mkdir(parents=True)
        (snap_dir / "snapshot.json").write_text(
            json.dumps({"schema_version": 1, "run": {"id": "x", "status": "success"},
                        "metrics": {"data": [1, 2]}, "tb": {}}),
            encoding="utf-8",
        )
        r = self.cli("show", "20260101")
        self.assertEqual(r.returncode, 2)
        self.assertIn("快照损坏", r.stderr)
        self.assertIn("metrics.data", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class TestPrune(CliTestBase):
    def _make_snapshot(self, run_id: str, *, status: str, started_at: str, pid: int | None = None) -> None:
        snap = Snapshot(run=RunInfo(id=run_id, status=status, started_at=started_at, command=["x"], pid=pid))
        store.save_snapshot(self.work, ".labsnap", snap)

    def _exists(self, run_id: str) -> bool:
        return store.run_dir(self.work, ".labsnap", run_id).is_dir()

    def test_dry_run_lists_but_keeps(self):
        self._make_snapshot("20260101-000000-aaaaaa", status="running",
                            started_at="2026-01-01T00:00:00Z")
        r = self.cli("prune")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dry-run", r.stdout)
        self.assertIn("20260101-000000-aaaaaa", r.stdout)
        self.assertTrue(self._exists("20260101-000000-aaaaaa"))

    def test_force_deletes_only_orphans(self):
        self._make_snapshot("20260101-000000-aaaaaa", status="running",
                            started_at="2026-01-01T00:00:00Z")
        self._make_snapshot("20260102-000000-bbbbbb", status="success",
                            started_at="2026-01-02T00:00:00Z")
        r = self.cli("prune", "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(self._exists("20260101-000000-aaaaaa"))
        self.assertTrue(self._exists("20260102-000000-bbbbbb"))

    def test_older_than_skips_recent(self):
        now = store.iso(store.utc_now())
        self._make_snapshot("20261224-000000-cccccc", status="running", started_at=now)
        r = self.cli("prune", "--older-than", "60")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("无需清理", r.stdout)
        self.assertTrue(self._exists("20261224-000000-cccccc"))

    def test_nothing_to_do(self):
        r = self.cli("prune")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("无需清理", r.stdout)

    def test_alive_pid_is_never_deleted_even_with_force(self):
        # v0.12：pid 还活着 → prune 一律不删（--force 也不删）。
        # 用测试进程自己的 pid：CLI 是测试进程的子进程，父进程必然活着。
        # started_at 必须晚于进程创建时刻，否则会被判成"pid 被复用"（见下一个用例）。
        self._make_snapshot("20260101-000000-aaaaaa", status="running",
                            started_at=store.iso(store.utc_now()), pid=os.getpid())
        r = self.cli("prune", "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("仍在运行", r.stdout)
        self.assertTrue(self._exists("20260101-000000-aaaaaa"))

    def test_recycled_pid_is_prunable(self):
        # v0.14：快照早于 pid 持有进程的创建时刻 → pid 已被回收复用，判死可清理。
        # 用测试进程自己的 pid 当"复用者"（它肯定晚于 2026-01-01 存在）。
        self._make_snapshot("20260101-000000-aaaaaa", status="running",
                            started_at="2026-01-01T00:00:00Z", pid=os.getpid())
        dry = self.cli("prune")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("pid 已被其他进程复用", dry.stdout)
        self.assertTrue(self._exists("20260101-000000-aaaaaa"))
        r = self.cli("prune", "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(self._exists("20260101-000000-aaaaaa"))

    def test_dead_pid_is_prunable_regardless_of_age(self):
        # pid 已退出 → 立即视为残留，不受 --older-than 默认 60 分钟限制
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self._make_snapshot("20260101-000000-aaaaaa", status="running",
                            started_at=store.iso(store.utc_now()), pid=p.pid)
        dry = self.cli("prune")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("进程已退出", dry.stdout)
        self.assertIn("20260101-000000-aaaaaa", dry.stdout)
        self.assertTrue(self._exists("20260101-000000-aaaaaa"))
        r = self.cli("prune", "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(self._exists("20260101-000000-aaaaaa"))


class TestAgg(CliTestBase):
    TOY = str(ROOT / "examples" / "toy_experiment.py")

    def _three_seeds(self) -> None:
        for seed in ("42", "7", "123"):
            r = self.cli("run", "--", sys.executable, self.TOY, seed)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_agg_last_three_markdown(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "3", "--md")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| val_acc | 3 |", r.stdout)

    def test_agg_csv(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "3", "--csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("metric,n,mean,std,min,max"))

    def test_agg_text_with_explicit_ids(self):
        self._three_seeds()
        listed = self.cli("ls", "--json")
        ids = [run[0] for run in json.loads(listed.stdout)["runs"]]
        r = self.cli("agg", ids[0], ids[1])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("聚合 2 个快照", r.stdout)
        self.assertIn("val_acc", r.stdout)

    def test_agg_needs_selection(self):
        r = self.cli("agg")
        self.assertEqual(r.returncode, 2)
        self.assertIn("要聚合哪些快照", r.stderr)

    def test_agg_md_and_csv_conflict(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "1", "--md", "--csv")
        self.assertEqual(r.returncode, 2)

    def test_agg_tag_filters_table(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "3", "--tag", "val", "--md")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| val_acc |", r.stdout)
        self.assertNotIn("final_loss", r.stdout)

    def test_agg_tag_is_case_insensitive_and_repeatable(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "3", "--tag", "VAL", "--tag", "loss", "--md")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| val_acc |", r.stdout)
        self.assertIn("| final_loss |", r.stdout)
        self.assertNotIn("| seed |", r.stdout)

    def test_agg_tag_no_match_lists_available_metrics(self):
        self._three_seeds()
        r = self.cli("agg", "--last", "1", "--tag", "nothing-here")
        self.assertEqual(r.returncode, 2)
        self.assertIn("没有指标匹配", r.stderr)
        self.assertIn("val_acc", r.stderr)


if __name__ == "__main__":
    unittest.main()
