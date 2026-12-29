"""verify：判断一条历史快照"现在还能不能忠实重放"。

只读取证，不执行任何训练，也不改文件。

为什么值得单独做一层：
快照只是**当时**冻结下来的事实。隔了几天/换机器/改了依赖之后，那份记录
可能已经无法还原：commit 被 gc、工作区当时有未提交改动、解释器版本变了。
`rerun` 真跑之前先 `verify`，避免"跑了 4 小时最后发现代码根本不对"。

判定分层（和 doctor 一致）：
    ok   这一项能还原
    warn 能还原但有偏差（版本不同、依赖缺失，未必导致结果不同）
    fail 这一项无法还原 —— 任何一条 fail，结论就是"不可重放"
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path

from .collect import collect_hardware, commit_status
from .schema import Snapshot


@dataclass
class Check:
    level: str  # ok | warn | fail
    name: str
    detail: str = ""
    hint: str = ""


@dataclass
class ReplayReport:
    run_id: str
    checks: list[Check]

    @property
    def has_failure(self) -> bool:
        return any(c.level == "fail" for c in self.checks)

    @property
    def warnings(self) -> int:
        return sum(1 for c in self.checks if c.level == "warn")

    @property
    def verdict(self) -> str:
        if self.has_failure:
            return "不可重放"
        if self.warnings:
            return "可重放（有偏差提醒）"
        return "可重放"


def _check_status(snap: Snapshot) -> Check:
    if snap.run.status == "success":
        return Check("ok", "原实验状态", "success")
    if snap.run.status == "failed":
        return Check("warn", "原实验状态", f"failed（exit {snap.run.exit_code}），重放只用于复现失败")
    return Check("fail", "原实验状态", "running：记录没正常收尾，无法确定当时跑完没有")


def _check_command(snap: Snapshot) -> list[Check]:
    if not snap.run.command:
        return [Check("fail", "命令", "快照里没有命令，无从重放")]

    checks = [Check("ok", "命令", " ".join(snap.run.command))]
    exe = snap.run.command[0]
    resolved = shutil.which(exe)
    if not resolved and Path(exe).exists():
        resolved = exe
    if resolved:
        checks.append(Check("ok", "可执行文件", f"{exe} → {resolved}"))
    else:
        checks.append(Check("fail", "可执行文件", f"找不到 {exe!r}", "确认它在 PATH 里，或原命令用的是绝对路径"))
    return checks


def _check_code(snap: Snapshot, root: Path) -> list[Check]:
    if not snap.git.is_repo:
        return [Check("fail", "代码", "记录时不在 git 仓库，没有任何 commit 可检出")]

    checks: list[Check] = []
    if not snap.git.commit:
        return [Check("fail", "代码", "快照里没有 commit（当时仓库还没有任何提交）")]

    status = commit_status(root, snap.git.commit)
    short = snap.git.commit_short or snap.git.commit[:7]
    if status == "reachable":
        checks.append(Check("ok", "commit", f"{short} 可达"))
    elif status == "unreachable":
        checks.append(
            Check("fail", "commit", f"{short} 已不在当前分支历史（历史被重写或来自其他分支）",
                  "从原分支找回，或在设计笔记第 3 条的背景下接受不可追溯")
        )
    elif status == "missing":
        checks.append(Check("fail", "commit", f"{short} 已不存在（可能被 gc）"))
    else:  # no-repo
        checks.append(Check("fail", "commit", "当前目录不是 git 仓库，无法校验"))

    if snap.git.dirty:
        checks.append(
            Check(
                "fail",
                "工作区",
                f"记录时有 {snap.git.changed_files} 个未提交改动（只留了 diff 哈希 {snap.git.diff_sha256 or '-'}，没有 diff 内容）",
                "这份记录无法还原出当时的代码，只能知道它和提交版本不一样",
            )
        )
    else:
        checks.append(Check("ok", "工作区", "记录时干净"))
    return checks


def _check_environment(snap: Snapshot, root: Path) -> list[Check]:
    checks: list[Check] = []

    cwd = snap.run.cwd
    if cwd in ("$PROJECT", str(root)):
        checks.append(Check("ok", "工作目录", "$PROJECT（项目根目录存在）"))
    elif cwd:
        checks.append(
            Check("ok" if Path(cwd).is_dir() else "warn", "工作目录",
                  f"{cwd}" if Path(cwd).is_dir() else f"{cwd} 当前不存在（可手动 cd 到等价目录）")
        )

    current_python = platform.python_version()
    if snap.env.python == current_python:
        checks.append(Check("ok", "Python", current_python))
    else:
        checks.append(
            Check("warn", "Python", f"记录 {snap.env.python or '?'} / 当前 {current_python}",
                  "小版本差异通常无碍，但有依赖编译产物时可能不同")
        )

    mismatches: list[str] = []
    for name, recorded in snap.env.packages.items():
        try:
            current = md.version(name)
        except Exception:
            mismatches.append(f"{name} {recorded} → 未安装")
            continue
        if current != recorded:
            mismatches.append(f"{name} {recorded} → {current}")
    if mismatches:
        checks.append(Check("warn", "包版本", "；".join(mismatches), "版本不同可能影响结果，确认后再下结论"))
    else:
        checks.append(Check("ok", "包版本", f"{len(snap.env.packages)} 个记录的包均一致"
                            if snap.env.packages else "未记录包版本"))

    recorded_gpus = [str(g.get("name") or "?") for g in snap.hardware.gpus]
    current_gpus = [str(g.get("name") or "?") for g in collect_hardware().gpus]
    # "记录时没 GPU" 不等于"不一致"：如果当前也没 GPU，两边一致就该判 ok。
    # （这个分支在有 3060 的本地永远走不到，是 CI 的无 GPU runner 首次触发的 —— design-notes 第 18 条）
    if recorded_gpus == current_gpus:
        checks.append(Check("ok", "GPU", ", ".join(recorded_gpus) or "无 GPU（记录与当前一致）"))
    elif not recorded_gpus:
        checks.append(
            Check("warn", "GPU", f"记录时没有 GPU / 当前 {', '.join(current_gpus)}",
                  "设备不同，耗时与数值可能不同")
        )
    else:
        checks.append(
            Check("warn", "GPU", f"记录 {', '.join(recorded_gpus)} / 当前 {', '.join(current_gpus) or '无'}",
                  "设备不同，耗时与数值可能不同")
        )

    return checks


def verify_snapshot(snap: Snapshot, root: Path) -> ReplayReport:
    checks: list[Check] = [_check_status(snap)]
    checks.extend(_check_command(snap))
    checks.extend(_check_code(snap, root))
    checks.extend(_check_environment(snap, root))
    return ReplayReport(run_id=snap.run.id, checks=checks)
