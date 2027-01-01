"""快照的落盘与检索。

两个关键点，都用标准库硬做，不引依赖：

1. **原子写**：先写临时文件、fsync、再 os.replace。
   好处是——半个快照永远不会出现在磁盘上，`ls` 不会读到坏 JSON。
2. **ID 前缀解析**：支持 `labsnap show latest`、`labsnap show 20261214` 这种写法
   （和 git 的短哈希一个思路）。前缀有歧义时明确报错，不做猜。
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .i18n import t
from .schema import Snapshot

SNAPSHOT_NAME = "snapshot.json"
LOG_NAME = "stdout.log"
LATEST_ALIASES = ("latest", "last", "@")


class SnapshotNotFound(FileNotFoundError):
    pass


class AmbiguousRunId(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(now: datetime | None = None) -> str:
    """20261214-193245-a3f1c9：可读的时间 + 6 位随机。

    为什么是 6 位而不是 4 位：4 位十六进制只有 65536 种，同一秒内并发跑
    200 次时按生日问题约有 30% 概率撞车（这不是理论洁癖，单元测试真的撞到了）。
    6 位把同一秒的碰撞概率压到千分之一量级；再配合 allocate_run_id 的
    排他建目录，才真正安全。
    """
    now = now or utc_now()
    return f"{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def allocate_run_id(project_root: Path | str, store_dir: str, *, attempts: int = 16) -> str:
    """生成一个磁盘上确实不存在的 run id。

    仅靠随机数不够（并发时两边可能抽到同一个 id 并同时开始写），
    这里用"排他 mkdir"做最终裁决：谁先建出目录谁赢，另一个重抽。
    """
    for _ in range(attempts):
        candidate = new_run_id()
        try:
            run_dir(project_root, store_dir, candidate).mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(t(f"连续 {attempts} 次都没能分配到空闲 run id，请检查 {store_dir} 目录",
                        f"could not allocate a free run id in {attempts} tries; check {store_dir}"))


def runs_root(project_root: Path | str, store_dir: str) -> Path:
    return Path(project_root) / store_dir


def run_dir(project_root: Path | str, store_dir: str, run_id: str) -> Path:
    return runs_root(project_root, store_dir) / run_id


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def atomic_write_json(path: Path | str, data: Any) -> Path:
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def save_snapshot(project_root: Path | str, store_dir: str, snap: Snapshot) -> Path:
    """写快照，返回该 run 的目录。同一 id 多次调用会覆盖——这是刻意的，
    `run` 命令靠它实现"先写 running、跑完再补 final"两阶段写入。
    """
    directory = ensure_dir(run_dir(project_root, store_dir, snap.run.id))
    atomic_write_json(directory / SNAPSHOT_NAME, snap.to_dict())
    return directory


def load_raw(project_root: Path | str, store_dir: str, run_id: str) -> dict[str, Any]:
    path = run_dir(project_root, store_dir, run_id) / SNAPSHOT_NAME
    if not path.is_file():
        raise SnapshotNotFound(t(f"找不到快照：{path}", f"snapshot not found: {path}"))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_snapshot(project_root: Path | str, store_dir: str, run_id: str) -> Snapshot:
    return Snapshot.from_dict(load_raw(project_root, store_dir, run_id))


def list_run_ids(project_root: Path | str, store_dir: str) -> list[str]:
    """按快照文件的 mtime 倒序返回所有 run id。

    为什么不按目录名排序：目录名 = 启动秒 + 6 位随机 hex，同一秒内两次运行的
    名字顺序是随机的（design-notes #26 在测试里踩过，产品层这里一直留着同样的坑：
    `latest`、无参 `diff`、`ls` 都可能把同秒的后一次当成前一次）。
    改按 snapshot.json 的 mtime 排序，代价是每个快照多一次 stat()，可忽略。
    mtime 相同时退回目录名倒序，保证输出稳定。
    """
    root = runs_root(project_root, store_dir)
    if not root.is_dir():
        return []
    entries: list[tuple[int, str]] = []
    for p in root.iterdir():
        snap_file = p / SNAPSHOT_NAME
        if snap_file.is_file():
            try:
                mtime = snap_file.stat().st_mtime_ns
            except OSError:
                mtime = 0
            entries.append((mtime, p.name))
    entries.sort(reverse=True)
    return [name for _mtime, name in entries]


def resolve_run_id(project_root: Path | str, store_dir: str, ref: str) -> str:
    """把 latest / 完整 id / 唯一前缀 解析成完整 id。"""
    ids = list_run_ids(project_root, store_dir)
    if not ids:
        raise SnapshotNotFound(t("还没有任何快照，先跑一次 `labsnap run -- <命令>`",
                                "no snapshots yet; run `labsnap run -- <command>` first"))

    if ref in LATEST_ALIASES:
        return ids[0]
    if ref in ids:
        return ref

    matches = [i for i in ids if i.startswith(ref)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SnapshotNotFound(t(f"没有匹配 {ref!r} 的快照", f"no snapshot matching {ref!r}"))
    raise AmbiguousRunId(
        t(f"{ref!r} 有 {len(matches)} 个候选，请多给几位：", f"{ref!r} is ambiguous ({len(matches)} matches); give more chars: ") + ", ".join(matches[:5])
    )


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def process_alive(pid: int | None) -> bool:
    """判断进程是否还活着（纯标准库）。

    Windows 不能用 os.kill(pid, 0)：Windows 的 os.kill 对其他信号走 TerminateProcess，
    sig=0 会真的把进程杀掉。必须走 OpenProcess 只查询、不杀。
    POSIX 的 os.kill(pid, 0) 是标准的存在性探测（不产生任何信号）。
    注意：这只回答"这个 pid 上有没有进程"，不回答"还是不是当初那个实验" ——
    pid 会被系统回收复用，要判断后者请用 recorded_process_alive。
    """
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def process_start_time(pid: int | None) -> float | None:
    """进程创建时刻（epoch 秒）。拿不到返回 None（macOS 没有 /proc，直接 None）。

    为什么需要它：pid 会被系统回收复用。死实验的 pid 被新进程占用时，
    只看"pid 是否存在"会把死实验永远误判成活着（方向安全但快照清不掉）。
    对比进程创建时刻与快照 started_at 就能识别"这个 pid 已经是别人了"。
    """
    if not pid or pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return None
        try:
            creation = wintypes.FILETIME()
            exit_ft = wintypes.FILETIME()
            kernel_ft = wintypes.FILETIME()
            user_ft = wintypes.FILETIME()
            if not kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_ft),
                ctypes.byref(kernel_ft),
                ctypes.byref(user_ft),
            ):
                return None
            stamp = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
            return stamp / 10_000_000 - 11_644_473_600  # FILETIME：1601-01-01 UTC 起 100ns
        finally:
            kernel32.CloseHandle(handle)
    if sys.platform == "linux":
        try:
            stat_text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
            # comm 字段可能含空格且被括号包裹，取最后一个 ')' 之后的部分；
            # starttime 是第 22 个字段，括号后从第 3 个字段起，所以下标 19
            fields = stat_text.rsplit(")", 1)[1].split()
            starttime_ticks = int(fields[19])
            with open("/proc/stat", encoding="ascii") as f:
                btime = next(float(line.split()[1]) for line in f if line.startswith("btime"))
            clk = os.sysconf("SC_CLK_TCK") or 100
            return btime + starttime_ticks / clk
        except (OSError, ValueError, IndexError, StopIteration):
            return None
    return None


def _parse_iso_epoch(value: str | None) -> float | None:
    if not value:
        return None
    try:
        dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


# 进程创建时刻允许晚于 started_at 的秒数（时钟取整误差；正常情况 T0 < started_at）
_PROCESS_START_TOLERANCE_S = 2.0


def recorded_process_alive(pid: int | None, started_at: str | None) -> bool:
    """快照记录的实验进程是否还是"原来那个"。

    两层判断：
    1. pid 上有没有进程（process_alive）；
    2. 进程创建时刻是否早于快照 started_at（+ 容差）。晚于 = pid 已被回收复用，
       现在这个进程不是当初的实验 —— 判死（可以安全清理）。
    拿不到创建时刻（macOS）或旧快照没有 started_at 时退回第 1 层，方向安全。
    """
    if not pid or pid <= 0:
        return False
    if not process_alive(pid):
        return False
    start = process_start_time(pid)
    snap_start = _parse_iso_epoch(started_at)
    if start is None or snap_start is None:
        return True
    return start <= snap_start + _PROCESS_START_TOLERANCE_S
