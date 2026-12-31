"""英文输出（i18n）测试：默认中文不变，`--lang en` / `LABSNAP_LANG=en` 切英文。

既测子进程真实输出，也测库内全局 `_current` 在测试后复位（不污染同进程其它测试文件）。
"""

from __future__ import annotations

import json
import os
import re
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

from labsnap import i18n  # noqa: E402
from labsnap.diff import Change, diff_snapshots, filter_sections, format_change  # noqa: E402
from labsnap.schema import RunInfo, Snapshot  # noqa: E402


def _base_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("LABSNAP_LANG", None)
    return env


class TestLangResolution(unittest.TestCase):
    def tearDown(self):
        i18n.set_lang("zh")

    def test_normalize(self):
        self.assertEqual(i18n.normalize_lang("en"), "en")
        self.assertEqual(i18n.normalize_lang("en_US.UTF-8"), "en")
        self.assertEqual(i18n.normalize_lang("zh-CN"), "zh")
        self.assertEqual(i18n.normalize_lang("fr"), "zh")
        self.assertEqual(i18n.normalize_lang(None), "zh")

    def test_priority_explicit_over_env_over_default(self):
        old = os.environ.get("LABSNAP_LANG")
        try:
            os.environ["LABSNAP_LANG"] = "en"
            self.assertEqual(i18n.resolve_lang(None), "en")
            self.assertEqual(i18n.resolve_lang("zh"), "zh")
            os.environ["LABSNAP_LANG"] = "fr"
            self.assertEqual(i18n.resolve_lang(None), "zh")
        finally:
            if old is None:
                os.environ.pop("LABSNAP_LANG", None)
            else:
                os.environ["LABSNAP_LANG"] = old

    def test_default_section_names_stay_canonical(self):
        i18n.set_lang("en")
        a, b = Snapshot(run=RunInfo(id="a")), Snapshot(run=RunInfo(id="b"))
        res = diff_snapshots(a, b)
        # 内部 Section.name 是稳定标识，不受语言影响；展示时才翻
        self.assertEqual([s.name for s in res.sections],
                         ["执行", "代码", "配置", "指标", "环境", "硬件"])
        self.assertEqual(len(filter_sections(res.sections, ["execution", "metrics"])), 2)
        self.assertEqual(format_change(Change("x", 1.0, 2.0, "changed", True, 1.0, 100.0)),
                         "1 -> 2   (+1, +100.00%)")


class TestEnglishCli(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="labsnap-en-"))

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def cli(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = _base_env()
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-m", "labsnap", *args],
            cwd=str(self.work),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    @staticmethod
    def has_cjk(text: str) -> bool:
        return bool(re.search(r"[一-鿿]", text))

    def _run_once(self, val: float = 0.9, note: str = "") -> subprocess.CompletedProcess:
        code = f"import pathlib; pathlib.Path('metrics.json').write_text('{{\"val_acc\": {val}}}')"
        args = ["run", "--note", note, "--", sys.executable, "-c", code] if note else [
            "run", "--", sys.executable, "-c", code
        ]
        return self.cli(*args, extra_env={"LABSNAP_LANG": "en"})

    def test_help_and_global_flags(self):
        r = self.cli("--lang", "en", "--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("Freeze a run's full context", r.stdout)
        self.assertFalse(self.has_cjk(r.stdout))

        r2 = self.cli("diff", "--lang", "en", "--help")
        self.assertEqual(r2.returncode, 0)
        self.assertIn("A=older, B=newer", r2.stdout)
        self.assertFalse(self.has_cjk(r2.stdout))

        # 非法语言值由 argparse choices 拒绝，退出码 2
        bad = self.cli("--lang", "fr", "ls")
        self.assertEqual(bad.returncode, 2)

    def test_env_lang_and_explicit_override(self):
        r_env = self.cli("ls", extra_env={"LABSNAP_LANG": "en"})
        self.assertIn("No snapshots yet", r_env.stdout)
        # --lang zh 显式覆盖环境变量
        r_zh = self.cli("ls", "--lang", "zh", extra_env={"LABSNAP_LANG": "en"})
        self.assertIn("还没有任何快照", r_zh.stdout)
        self.assertIn("No snapshots yet", self.cli("--lang=en", "ls").stdout)

    def test_lang_after_double_dash_belongs_to_child(self):
        code = "import sys; print('CHILD_ARGV', sys.argv)"
        r = self.cli("run", "--", sys.executable, "-c", code, "--lang", "en")
        self.assertEqual(r.returncode, 0, r.stderr)
        # labsnap 自己仍是中文，--lang en 透传给了子进程
        self.assertIn("CHILD_ARGV", r.stdout)
        self.assertIn("'--lang', 'en'", r.stdout)
        self.assertIn("日志", r.stdout)

    def test_init_run_ls_show_and_english_toml(self):
        init = self.cli("init", "--lang", "en")
        self.assertEqual(init.returncode, 0)
        self.assertIn("[labsnap] Config:", init.stdout)
        toml_text = (self.work / "labsnap.toml").read_text(encoding="utf-8")
        self.assertIn("# Snapshot directory (relative to project root)", toml_text)
        self.assertFalse(self.has_cjk(toml_text))

        run1 = self._run_once(0.9, note="baseline")
        self.assertEqual(run1.returncode, 0, run1.stderr)
        self.assertIn("metrics  val_acc=0.9", run1.stdout)
        self.assertIn("log      ", run1.stdout)
        self.assertFalse(self.has_cjk(run1.stdout))

        # 失败且不写新 metrics.json：英文提示不继承上次指标
        fail = self.cli("run", "--", sys.executable, "-c", "raise SystemExit(3)",
                        extra_env={"LABSNAP_LANG": "en"})
        self.assertEqual(fail.returncode, 3)
        self.assertIn("FAILED", fail.stdout)
        self.assertIn("from an earlier run; excluded", fail.stdout)

        ls = self.cli("ls", "--lang", "en")
        self.assertIn("STATUS", ls.stdout)
        self.assertIn("METRICS", ls.stdout)
        self.assertFalse(self.has_cjk(ls.stdout))

        show = self.cli("show", "latest", "--lang", "en")
        self.assertEqual(show.returncode, 0)
        self.assertIn("Code", show.stdout)
        self.assertIn("Environment", show.stdout)
        self.assertFalse(self.has_cjk(show.stdout))

        prefix_ls = self.cli("ls", "--lang", "en")
        self.assertTrue(prefix_ls.stdout)

    def test_diff_agg_rerun_prune_export_report_verify_doctor(self):
        r1 = self._run_once(0.8)
        r2 = self._run_once(0.9)
        self.assertEqual(r1.returncode, 0)
        self.assertEqual(r2.returncode, 0)
        # 两次运行可能落在同一秒，目录名的随机 hex 后缀顺序不保证时间顺序；
        # 显式取每次运行的 run id 传给 diff A B，避免依赖同秒排序运气。
        id1 = re.search(r"run (\d{8}-\d{6}-[0-9a-f]{6})", r1.stdout).group(1)
        id2 = re.search(r"run (\d{8}-\d{6}-[0-9a-f]{6})", r2.stdout).group(1)

        diff = self.cli("diff", id1, id2, "--lang", "en")
        self.assertEqual(diff.returncode, 0, diff.stderr)
        self.assertIn("Metrics", diff.stdout)
        self.assertIn("0.8 -> 0.9", diff.stdout)
        self.assertIn("Execution", diff.stdout)
        self.assertFalse(self.has_cjk(diff.stdout))

        diff_only = self.cli("diff", "--only", "metrics,exec", "--lang", "en")
        self.assertEqual(diff_only.returncode, 0, diff_only.stderr)
        self.assertIn("Metrics", diff_only.stdout)
        self.assertNotIn("\nCode\n", diff_only.stdout)

        diff_json = self.cli("diff", "--json", "--lang", "en")
        payload = json.loads(diff_json.stdout)
        self.assertIn("Metrics", [s["name"] for s in payload["sections"]])

        agg = self.cli("agg", "--last", "2", "--lang", "en")
        self.assertEqual(agg.returncode, 0, agg.stderr)
        self.assertIn("Aggregating 2 snapshots:", agg.stdout)
        self.assertIn("mean", agg.stdout)
        self.assertFalse(self.has_cjk(agg.stdout))

        agg_bad = self.cli("agg", "--last", "2", "--tag", "nope", "--lang", "en")
        self.assertEqual(agg_bad.returncode, 2)
        self.assertIn("no metrics match --tag nope", agg_bad.stderr)

        rerun_dry = self.cli("rerun", "latest", "--dry-run", "--force", "--lang", "en")
        self.assertEqual(rerun_dry.returncode, 0, rerun_dry.stderr)
        self.assertIn("[dry-run] would run:", rerun_dry.stdout)

        rerun = self.cli("rerun", "latest", "--force", "--lang", "en")
        self.assertEqual(rerun.returncode, 0, rerun.stderr)
        self.assertIn("Metric comparison (original vs rerun):", rerun.stdout)
        self.assertIn("all 1 metric(s) match", rerun.stdout)

        prune = self.cli("prune", "--lang", "en")
        self.assertEqual(prune.returncode, 0)
        self.assertIn("nothing to clean", prune.stdout)

        export = self.cli("export", "latest", "--lang", "en")
        self.assertEqual(export.returncode, 0, export.stderr)
        self.assertIn("[labsnap] Exported:", export.stdout)
        self.assertIn("Redacted (hostname / username", export.stdout)

        rep1 = self.cli("report", "latest", "--lang", "en", "-o", "one.html")
        self.assertEqual(rep1.returncode, 0, rep1.stderr)
        one_html = (self.work / "one.html").read_text(encoding="utf-8")
        self.assertIn('<html lang="en">', one_html)
        self.assertIn("Run report", one_html)

        rep2 = self.cli("report", "--lang", "en", "-o", "two.html")  # 单次默认 latest
        self.assertEqual(rep2.returncode, 0)
        ls_out = self.cli("ls", "--json", "--lang", "en").stdout
        ids = sorted({r[0] for r in json.loads(ls_out)["runs"]})
        rep_cmp = self.cli("report", ids[0], ids[1], "--lang", "en", "-o", "cmp.html")
        self.assertEqual(rep_cmp.returncode, 0, rep_cmp.stderr)
        cmp_html = (self.work / "cmp.html").read_text(encoding="utf-8")
        self.assertIn("Run comparison", cmp_html)
        self.assertFalse(self.has_cjk(cmp_html))

        verify = self.cli("verify", "latest", "--lang", "en")
        self.assertIn("Verdict:", verify.stdout)
        self.assertIn("not replayable", verify.stdout)  # 非 git 目录
        self.assertFalse(self.has_cjk(verify.stdout))

        doctor = self.cli("doctor", "--lang", "en")
        self.assertIn("[labsnap] doctor", doctor.stdout)
        self.assertIn("redaction", doctor.stdout)
        self.assertIn("gitignore", doctor.stdout)
        self.assertFalse(self.has_cjk(doctor.stdout))

    def test_errors_and_tb_in_english(self):
        err = self.cli("run", "--lang", "en")
        self.assertEqual(err.returncode, 2)
        self.assertIn("no command given", err.stderr)

        agg_empty = self.cli("agg", "--lang", "en")
        self.assertEqual(agg_empty.returncode, 2)
        self.assertIn("which snapshots to aggregate?", agg_empty.stderr)

        tb_empty = self.cli("tb", str(self.work), "--lang", "en")
        self.assertEqual(tb_empty.returncode, 2)
        self.assertIn("no events.out.tfevents* files under", tb_empty.stderr)

        show_missing = self.cli("show", "nonexistent", "--lang", "en")
        self.assertEqual(show_missing.returncode, 2)
        self.assertIn("[labsnap] not found:", show_missing.stderr)


if __name__ == "__main__":
    unittest.main()
