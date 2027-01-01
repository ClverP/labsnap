"""export 模块测试：导出必须强制脱敏，且不改原快照。"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.export import build_export, write_export  # noqa: E402
from labsnap.schema import (  # noqa: E402
    EnvInfo,
    GitInfo,
    HardwareInfo,
    MetricsInfo,
    RunInfo,
    Snapshot,
)

# 用本机真实分隔符构造路径，才测得到 redact_path 的分隔符处理
ROOT = Path(tempfile.gettempdir()) / "labsnap-export-demo" / "proj"


def _snap() -> Snapshot:
    snap = Snapshot(labsnap_version="0.3.0")
    snap.run = RunInfo(
        id="20261214-113058-bb8be4",
        command=["python", "train.py"],
        cwd=str(ROOT),
        duration_s=12.5,
        exit_code=0,
        status="success",
    )
    snap.git = GitInfo(is_repo=True, commit="a" * 40, commit_short="aaaaaaa", branch="main")
    snap.env = EnvInfo(
        python="3.13.14",
        executable=str(ROOT / ".venv" / "bin" / "python"),
        hostname="someone-laptop",
        user="someone",
        packages={"torch": "2.5.0"},
        env_vars={"CUDA_VISIBLE_DEVICES": "0", "DATA_DIR": str(ROOT / "data")},
    )
    snap.hardware = HardwareInfo(cpu="x86", cpu_count=8, ram_gb=16.0, gpus=[{"name": "RTX 3060"}])
    snap.metrics = MetricsInfo(data={"val_acc": 0.91})
    return snap


class TestBuildExport(unittest.TestCase):
    def test_scrubs_identity_fields(self):
        out = build_export(_snap(), ROOT)
        self.assertEqual(out.env.hostname, "<host>")
        self.assertEqual(out.env.user, "<user>")
        self.assertEqual(out.run.cwd, "$PROJECT")
        self.assertEqual(out.env.executable, "python")
        self.assertNotIn("labsnap-export-demo", out.env.executable)
        self.assertNotIn(".venv", out.env.executable)

    def test_env_var_values_are_redacted(self):
        out = build_export(_snap(), ROOT)
        self.assertEqual(out.env.env_vars["CUDA_VISIBLE_DEVICES"], "0")
        self.assertIn("$PROJECT", out.env.env_vars["DATA_DIR"])
        self.assertNotIn("labsnap-export-demo", out.env.env_vars["DATA_DIR"])

    def test_gitbash_drive_letter_path_is_redacted(self):
        # design-notes #14 的残余缺口（v0.11.1 修复）：`E:/x/y` 还能写成 Git Bash 的 `/e/x/y`
        from labsnap.collect import redact_path

        forward = str(ROOT).replace("\\", "/")
        if re.match(r"^[A-Za-z]:", forward):  # 只有 Windows 盘符路径才有 /e/... 改写
            drive, rest = forward[0], forward.split("/", 1)[1]
            self.assertEqual(redact_path(f"/{drive.lower()}/{rest}", ROOT), "$PROJECT")
            self.assertEqual(redact_path(f"/{drive.upper()}/{rest}", ROOT), "$PROJECT")
            # 家目录同样盖住（redact_path 对 home 也走 _path_variants）
            home = os.environ.get("USERPROFILE")
            if home:
                hf = home.replace("\\", "/")
                hdrive, hrest = hf[0], hf.split("/", 1)[1]
                self.assertEqual(redact_path(f"/{hdrive.lower()}/{hrest}", ROOT), "~")
        else:
            # POSIX 路径没有盘符，正斜杠原形本就该被盖住
            self.assertEqual(redact_path(forward, ROOT), "$PROJECT")

    def test_preserves_metrics_git_hardware(self):
        out = build_export(_snap(), ROOT)
        self.assertEqual(out.metrics.data, {"val_acc": 0.91})
        self.assertEqual(out.git.commit_short, "aaaaaaa")
        self.assertEqual(out.hardware.gpus, [{"name": "RTX 3060"}])

    def test_does_not_mutate_original(self):
        original = _snap()
        build_export(original, ROOT)
        self.assertEqual(original.env.hostname, "someone-laptop")
        self.assertEqual(original.run.cwd, str(ROOT))

    def test_schema_version_kept(self):
        out = build_export(_snap(), ROOT)
        self.assertEqual(out.to_dict()["schema_version"], 1)


class TestWriteExport(unittest.TestCase):
    def test_writes_valid_json_and_no_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "share.json"
            write_export(_snap(), ROOT, target)
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(data["env"]["hostname"], "<host>")
            self.assertEqual(data["metrics"]["data"]["val_acc"], 0.91)
            self.assertNotIn("stdout", target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
