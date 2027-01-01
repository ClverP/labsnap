"""采集器：把"这次实验的上下文"抓下来。

原则：
- 每个采集项都可能失败（不是 git 仓库、没有 nvidia-smi、没有 metrics.json），
  **失败一律降级为空值，绝不抛异常**。记录工具不能因为采集失败而让实验跑不起来。
- 只采集复现必需项。少即是多——采集过头就成了噪声，用户会关掉它。
"""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from .config import Config
from .schema import ConfigInfo, EnvInfo, GitInfo, HardwareInfo, MetricsInfo, TbInfo
from .tb import EVENTS_GLOB, ScalarPoint, TfEventError, iter_scalars, summarize

GIT_TIMEOUT = 10
SMI_TIMEOUT = 5

# TensorBoard 采集的护栏：目录里可能堆着几百个历史 event 文件、单个文件可能上 GB。
# 只读本次运行期间新写入的，并设上限，超了就记到 skipped 里，不静默丢。
TB_MAX_DEPTH = 3
TB_MAX_FILES = 20
TB_MAX_BYTES = 256 * 1024 * 1024


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = GIT_TIMEOUT) -> tuple[int, str]:
    """跑子命令，失败返回 (127, "")。绝不抛。"""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "").strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return 127, ""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _path_variants(path: str) -> set[str]:
    """同一个目录在 Windows 上可能有反斜杠、正斜杠（Git Bash / WSL 风格）两种写法。

    只按 str(Path) 的一种写法替换会漏掉另一种 —— 漏掉就等于没脱敏。
    另外补 Git Bash 的盘符写法：`E:\\a\\b` -> `/e/a/b`（小写盘符 + 正斜杠），
    这是 v0.11.1 之前一直没盖住的残余缺口（design-notes #14 / #36）。
    """
    if not path:
        return set()
    forward = path.replace("\\", "/")
    back = forward.replace("/", "\\")
    variants = {p for p in (path, forward, back) if p}
    m = re.match(r"^([A-Za-z]):/(.*)$", forward)
    if m:
        drive, rest = m.group(1), m.group(2)
        variants.add(f"/{drive.lower()}/{rest}")
        variants.add(f"/{drive.upper()}/{rest}")
    return variants


def redact_path(text: str, root: Path) -> str:
    """把项目根和家目录换成占位符，防止快照里出现 `C:\\Users\\你的名字`。"""
    if not text:
        return text
    out = text
    for variant in _path_variants(str(root)):
        out = out.replace(variant, "$PROJECT")
    for home_attr in ("USERPROFILE", "HOME"):
        home = os.environ.get(home_attr)
        if home:
            for variant in _path_variants(home):
                out = out.replace(variant, "~")
    return out


# --------------------------------------------------------------------------- git


def collect_git(root: Path) -> GitInfo:
    info = GitInfo()
    rc, inside = _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root)
    if rc != 0 or inside != "true":
        return info
    info.is_repo = True

    rc, commit = _run(["git", "rev-parse", "HEAD"], cwd=root)
    if rc == 0 and commit:
        info.commit = commit
        info.commit_short = commit[:7]

    rc, branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    if rc == 0 and branch:
        info.branch = branch

    rc, porcelain = _run(["git", "status", "--porcelain"], cwd=root)
    if rc == 0:
        lines = [ln for ln in porcelain.splitlines() if ln.strip()]
        info.changed_files = len(lines)
        info.untracked_count = sum(1 for ln in lines if ln.startswith("??"))
        info.dirty = bool(lines)

    rc, stat = _run(["git", "diff", "--stat"], cwd=root)
    if rc == 0 and stat:
        info.diff_stat = stat.splitlines()[-1]

    rc, diff = _run(["git", "diff"], cwd=root)
    if rc == 0 and diff:
        info.diff_sha256 = sha256_text(diff)[:16]

    return info


# --------------------------------------------------------------------------- env


def collect_env(root: Path, cfg: Config) -> EnvInfo:
    info = EnvInfo()
    info.python = platform.python_version()
    info.executable = sys.executable
    info.platform = platform.platform()
    info.machine = platform.machine()

    for name in cfg.packages:
        try:
            info.packages[name] = md.version(name)
        except Exception:  # 没装、或元数据坏了：跳过，不记不报
            continue

    for key in cfg.env_whitelist:
        value = os.environ.get(key)
        if value is not None:
            info.env_vars[key] = value

    if cfg.redact:
        info.hostname = "<host>"
        info.user = "<user>"
        info.executable = redact_path(info.executable, root)
    else:
        info.hostname = platform.node()
        info.user = os.environ.get("USERNAME") or os.environ.get("USER") or ""

    return info


# --------------------------------------------------------------------------- hardware


def _ram_gb() -> float:
    """Windows 走 ctypes，Linux/WSL 走 /proc/meminfo。都失败返回 0。"""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return round(status.ullTotalPhys / 1024**3, 1)
    except Exception:
        pass

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except Exception:
        pass
    return 0.0


def collect_hardware() -> HardwareInfo:
    info = HardwareInfo()
    try:
        info.cpu = platform.processor() or platform.machine()
    except Exception:
        info.cpu = ""
    info.cpu_count = os.cpu_count() or 0
    info.ram_gb = _ram_gb()

    rc, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        timeout=SMI_TIMEOUT,
    )
    if rc == 0 and out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            gpu: dict[str, Any] = {"name": parts[0]}
            if len(parts) > 1:
                gpu["memory_total"] = parts[1]
            if len(parts) > 2:
                gpu["driver"] = parts[2]
            info.gpus.append(gpu)

    return info


# --------------------------------------------------------------------------- config / metrics


def collect_config(root: Path, cfg: Config) -> ConfigInfo:
    info = ConfigInfo()
    if cfg.source is None or not Path(cfg.source).is_file():
        return info
    try:
        info.source = str(Path(cfg.source).name)
        info.sha256 = sha256_file(cfg.source)[:16]
        with Path(cfg.source).open("rb") as f:
            info.data = tomllib.load(f)
    except Exception:
        pass
    return info


def metrics_file_path(cwd: Path, cfg: Config) -> Path:
    """metrics.json 的实际路径（相对执行目录或绝对路径）。"""
    path = Path(cfg.metrics_path)
    if not path.is_absolute():
        path = Path(cwd) / path
    return path


def collect_metrics(cwd: Path, cfg: Config, *, since_epoch: float | None = None) -> MetricsInfo:
    """读 cwd 下的 metrics.json。文件不存在是正常情况（不是所有脚本都写指标）。

    `since_epoch` 给出时只认 mtime >= 它的文件：上一次运行残留的 metrics.json
    不能算到这一次头上 —— 否则一次还没走到写指标就崩溃的运行，会继承上次的数字
    （和 TensorBoard 采集同一条规则，见 design-notes 第 24 条）。
    """
    info = MetricsInfo()
    path = metrics_file_path(cwd, cfg)
    if not path.is_file():
        return info
    if since_epoch is not None:
        try:
            if path.stat().st_mtime < since_epoch:
                return info
        except OSError:
            return info
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        info.source = str(Path(cfg.metrics_path))
        info.data = data if isinstance(data, dict) else {"value": data}
    except (OSError, json.JSONDecodeError):
        info.source = str(Path(cfg.metrics_path))
        info.data = {"_error": "metrics 文件存在但读不出合法 JSON"}
    return info


# --------------------------------------------------------------------------- TensorBoard


def _recent_event_files(base: Path, since_epoch: float) -> list[Path]:
    """在 base 下（限深度）找 mtime 不早于 since_epoch 的 event 文件。

    为什么按 mtime 过滤：`runs/` 里通常堆着上一次、上上次实验留下的 event 文件。
    本次运行"有没有产生新的 event"是唯一能区分它们的信号（event 文件名带时间戳和主机名，
    但格式不可靠，别解析它）。判据是 mtime >= 进程启动时刻，不给容差：
    容差会把上一次刚结束的实验也算进来（测试抓到过）。
    """
    found: list[Path] = []
    base = base.resolve()
    base_depth = len(base.parts)
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        if len(current.parts) - base_depth >= TB_MAX_DEPTH:
            # 太深的目录整个不读（包括它自身的文件）。只清 dirnames 的话，
            # 该层目录里的文件还会被处理 —— 深度限制必须在这里 continue。
            dirnames[:] = []
            continue
        for name in filenames:
            if not fnmatch.fnmatch(name, EVENTS_GLOB):
                continue
            path = current / name
            try:
                if path.stat().st_mtime < since_epoch:
                    continue
            except OSError:
                continue
            found.append(path)
    return sorted(found)


def _display_path(path: Path, cwd: Path, root: Path, cfg: Config) -> str:
    """快照里只记相对执行目录的路径；脱敏开关打开时再过一遍 redact_path。"""
    try:
        text = str(path.resolve().relative_to(Path(cwd).resolve()))
    except ValueError:
        text = str(path)
    if os.sep != "/":
        text = text.replace(os.sep, "/")
    return redact_path(text, root) if cfg.redact else text


def collect_tb(cwd: Path, root: Path, cfg: Config, since_epoch: float) -> TbInfo:
    """扫 cfg.tb_dirs 里这次运行新产生的 event 文件，把标量摘要写进快照。

    读不出来（截断、CRC 错）或超过上限的文件记到 skipped，不抛异常 ——
    一个坏 event 文件不能让整次实验的记录失败。
    """
    info = TbInfo()
    if not cfg.tb_dirs:
        return info

    # 只认本次运行写出的文件：mtime 早于启动时刻的一律不读（理由见 _recent_event_files）

    since = since_epoch
    candidates: list[Path] = []
    for entry in cfg.tb_dirs:
        base = Path(entry)
        if not base.is_absolute():
            base = Path(cwd) / base
        if not base.is_dir():
            continue
        candidates.extend(_recent_event_files(base, since))
    if not candidates:
        return info
    candidates.sort()

    for extra in candidates[TB_MAX_FILES:]:
        info.skipped.append(
            f"{_display_path(extra, cwd, root, cfg)}（超过本次最多读 {TB_MAX_FILES} 个文件的上限）"
        )
    points: list[ScalarPoint] = []
    for path in candidates[:TB_MAX_FILES]:
        shown = _display_path(path, cwd, root, cfg)
        try:
            size = path.stat().st_size
            if size > TB_MAX_BYTES:
                info.skipped.append(
                    f"{shown}（{size / 1024 / 1024:.0f} MB，超过 {TB_MAX_BYTES // 1024 // 1024} MB 上限）"
                )
                continue
            points.extend(iter_scalars(path))
        except (OSError, TfEventError) as exc:
            info.skipped.append(f"{shown}（{exc}）")
            continue
        info.files.append(shown)

    info.scalars = summarize(points)
    return info


# --------------------------------------------------------------------------- commit 有效性


def commit_status(root: Path, commit: str | None) -> str:
    """判断快照里记的 commit 现在还能不能追。

    背景（见 docs/design-notes.md 第 3 条）：commit hash 由内容+父提交+作者信息共同决定，
    改邮箱、改历史、rebase 都会让旧 hash 失效。所以"记下来"不等于"追得回"。

    返回：
        reachable   —— 在当前 HEAD 的历史里，正常情况
        unreachable —— 对象还在，但不在当前分支历史（历史被重写，或来自其他分支）
        missing     —— 对象已不存在（被 gc 过，或根本不是这个仓库的 commit）
        no-repo     —— 当前目录不是 git 仓库，无从校验
    """
    if not commit:
        return "missing"

    rc, inside = _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root)
    if rc != 0 or inside != "true":
        return "no-repo"

    rc, _ = _run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=root)
    if rc != 0:
        return "missing"

    rc, _ = _run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root)
    return "reachable" if rc == 0 else "unreachable"


# --------------------------------------------------------------------------- 汇总


def scalar_summary(metrics: dict[str, Any], limit: int = 3) -> str:
    """把指标压成一行，给 `ls` 用。只挑标量，嵌套结构跳过。"""
    picked: list[str] = []
    for key, value in metrics.items():
        if len(picked) >= limit:
            break
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        text = f"{value:g}" if isinstance(value, float) else str(value)
        picked.append(f"{key}={text}")
    return ", ".join(picked)
