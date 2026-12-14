"""labsnap 命令行入口。

用 argparse 而不是 typer：v0.1 的目标是**零运行时依赖**。
`pip install labsnap` 不拉任何第三方包，安装失败率最低，也少一类
"半年后依赖升级把我干趴"的维护坑。

v0.1 已实现：init / run / ls / show
v0.1 未实现（按计划在 W3）：diff / report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from . import store
from .collect import (
    collect_config,
    collect_env,
    collect_git,
    collect_hardware,
    collect_metrics,
    redact_path,
    scalar_summary,
)
from .config import CONFIG_NAME, find_project_root, load_config, write_default_config
from .schema import RunInfo, Snapshot

PLANNED = "计划在 v0.2（W3）实现，当前版本只做 init / run / ls / show"


class LabsnapError(Exception):
    """可预期的用户错误：打印信息，返回码 2，不打 traceback。"""


# --------------------------------------------------------------------------- 输出小工具


def _kv_block(title: str, pairs: Sequence[tuple[str, Any]]) -> None:
    print(f"\n{title}")
    width = max((len(k) for k, _ in pairs), default=0)
    for key, value in pairs:
        if value in ("", None, [], {}):
            continue
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        print(f"  {key.ljust(width)}  {value}")


def _fmt_duration(seconds: float) -> str:
    if not seconds:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _fmt_local_time(iso_utc: str) -> str:
    """快照里存 UTC，展示时转本地——比让人心算时区友好。"""
    if not iso_utc:
        return "-"
    try:
        from datetime import datetime, timezone

        dt = datetime.strptime(iso_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%m-%d %H:%M:%S")
    except ValueError:
        return iso_utc


# --------------------------------------------------------------------------- init


def cmd_init(args: argparse.Namespace) -> int:
    root = Path.cwd()
    existed = (root / "labsnap.toml").exists()
    path = write_default_config(root, force=args.force)

    print(f"[labsnap] 配置：{path}")
    if existed and not args.force:
        print("           文件已存在，未改动。要覆盖加 --force")
    else:
        print("           已生成。里面每一项都有注释，改之前先读一遍。")
    print("\n下一步：")
    print("  labsnap run -- python examples/toy_experiment.py 42")
    print("  labsnap run -- python train.py --lr 3e-4")
    print("\n指标约定：训练脚本结束前把最终指标写入 metrics.json：")
    print('  {"val_acc": 0.91, "final_loss": 0.12, "seed": 42}')
    return 0


# --------------------------------------------------------------------------- run


def _execute_with_tee(cmd: Sequence[str], cwd: Path, log_path: Path) -> int:
    """执行子进程，同时把输出打到终端并落盘。

    单线程逐行读，不用线程/selectors —— 够用，且行为在 Windows / Linux 一致。
    """
    store.ensure_dir(log_path.parent)
    interactive = hasattr(sys.stdout, "buffer")
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(  # noqa: S603 - 用户显式给出的命令
            list(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        try:
            for chunk in iter(proc.stdout.readline, b""):
                if interactive:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                log_file.write(chunk)
                log_file.flush()
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise


def cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise LabsnapError(
            "没有要执行的命令。用法：labsnap run -- python train.py --lr 3e-4"
        )

    root = find_project_root()
    cfg = load_config(root)
    cwd = Path.cwd()

    if not cfg.enabled:
        print(
            f"[labsnap] 提示：当前目录及上层没有 {CONFIG_NAME}，使用默认配置（全默认也能跑）。",
            file=sys.stderr,
        )

    # 排他建目录拿 id：并发跑两个实验也不会互相覆盖快照
    run_id = store.allocate_run_id(root, cfg.store_dir)

    snap = Snapshot(labsnap_version=__version__)
    snap.run = RunInfo(
        id=run_id,
        command=cmd,
        cwd=redact_path(str(cwd), root) if cfg.redact else str(cwd),
        started_at=store.iso(store.utc_now()),
        note=args.note or cfg.note,
    )
    snap.git = collect_git(root)
    snap.env = collect_env(root, cfg)
    snap.hardware = collect_hardware()
    snap.config = collect_config(root, cfg)

    # 两阶段写入：先落 running，跑完再补 final。
    # 好处是进程被 kill 时磁盘上仍留着"我跑过什么"；代价是可能留下 status=running 的孤儿。
    directory = store.save_snapshot(root, cfg.store_dir, snap)
    log_path = directory / store.LOG_NAME

    print(f"[labsnap] run {snap.run.id}")
    print(f"          dir     {directory}")
    if snap.git.is_repo:
        dirty = " (dirty)" if snap.git.dirty else ""
        print(f"          git     {snap.git.commit_short or '-'}{dirty} on {snap.git.branch or '-'}")
    if snap.hardware.gpus:
        print(f"          gpu     {snap.hardware.gpus[0].get('name', '-')}")
    print(f"          cmd     {' '.join(cmd)}\n")

    started = time.perf_counter()
    exit_code = 127
    try:
        if args.no_capture:
            exit_code = subprocess.call(list(cmd), cwd=str(cwd))  # noqa: S603
        else:
            exit_code = _execute_with_tee(cmd, cwd, log_path)
    finally:
        snap.run.duration_s = round(time.perf_counter() - started, 2)
        snap.run.ended_at = store.iso(store.utc_now())
        snap.run.exit_code = exit_code
        snap.run.status = "success" if exit_code == 0 else "failed"
        snap.metrics = collect_metrics(cwd, cfg)
        store.save_snapshot(root, cfg.store_dir, snap)

    print(f"\n[labsnap] {'OK' if exit_code == 0 else 'FAILED'}  "
          f"exit={exit_code}  {_fmt_duration(snap.run.duration_s)}  run {snap.run.id}")
    if snap.metrics.data:
        print(f"          metrics  {scalar_summary(snap.metrics.data, limit=6)}")
    else:
        print(f"          没有读到 {cfg.metrics_path}（脚本没写指标，正常）")
    if not args.no_capture:
        print(f"          日志     {log_path}")

    return exit_code


# --------------------------------------------------------------------------- ls


def cmd_ls(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    ids = store.list_run_ids(root, cfg.store_dir)
    if not ids:
        print("还没有任何快照。先跑一次：labsnap run -- python examples/toy_experiment.py 42")
        return 0

    rows: list[list[str]] = []
    for run_id in ids[: args.limit]:
        try:
            snap = store.load_snapshot(root, cfg.store_dir, run_id)
        except (store.SnapshotNotFound, json.JSONDecodeError, TypeError, ValueError):
            rows.append([run_id, "-", "-", "-", "broken", "快照损坏"])
            continue
        status = snap.run.status
        if status == "running":
            status = "running*"  # * 表示可能已崩溃，进程没正常收尾
        rows.append(
            [
                run_id,
                _fmt_local_time(snap.run.started_at),
                _fmt_duration(snap.run.duration_s),
                "-" if snap.run.exit_code is None else str(snap.run.exit_code),
                status,
                scalar_summary(snap.metrics.data) or "-",
            ]
        )

    if args.json:
        print(json.dumps({"runs": rows, "total": len(ids)}, ensure_ascii=False, indent=2))
        return 0

    headers = ["ID", "STARTED", "DUR", "EXIT", "STATUS", "METRICS"]
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    if len(ids) > args.limit:
        print(f"\n（共 {len(ids)} 条，只显示最近 {args.limit} 条，用 --limit 调整）")
    return 0


# --------------------------------------------------------------------------- show


def cmd_show(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    run_id = store.resolve_run_id(root, cfg.store_dir, args.run_id)

    if args.json:
        print(json.dumps(store.load_raw(root, cfg.store_dir, run_id), ensure_ascii=False, indent=2))
        return 0

    snap = store.load_snapshot(root, cfg.store_dir, run_id)

    print(f"run      {snap.run.id}")
    print(f"status   {snap.run.status}   exit={snap.run.exit_code}   "
          f"duration={_fmt_duration(snap.run.duration_s)}")
    print(f"started  {_fmt_local_time(snap.run.started_at)} (local)")
    print(f"command  {' '.join(snap.run.command)}")
    print(f"cwd      {snap.run.cwd}")
    if snap.run.note:
        print(f"note     {snap.run.note}")

    git_pairs: list[tuple[str, Any]] = [("commit", snap.git.commit_short), ("branch", snap.git.branch)]
    if snap.git.is_repo:
        git_pairs.append(("dirty", "yes" if snap.git.dirty else "no"))
        git_pairs.append(("changed", f"{snap.git.changed_files} 个文件（未跟踪 {snap.git.untracked_count}）"))
        git_pairs.append(("diff", snap.git.diff_stat))
        git_pairs.append(("diff_hash", snap.git.diff_sha256))
    else:
        git_pairs = [("repo", "不是 git 仓库（建议 git init，否则代码版本无法追溯）")]
    _kv_block("代码", git_pairs)

    _kv_block(
        "环境",
        [
            ("python", snap.env.python),
            ("platform", snap.env.platform),
            ("host", snap.env.hostname),
            ("packages", [f"{k}={v}" for k, v in snap.env.packages.items()]),
            ("env", [f"{k}={v}" for k, v in snap.env.env_vars.items()]),
        ],
    )

    gpu_text = [
        f"{g.get('name', '?')} ({g.get('memory_total', '?')}, driver {g.get('driver', '?')})"
        for g in snap.hardware.gpus
    ]
    _kv_block(
        "硬件",
        [
            ("cpu", snap.hardware.cpu),
            ("cores", snap.hardware.cpu_count),
            ("ram", f"{snap.hardware.ram_gb} GB" if snap.hardware.ram_gb else ""),
            ("gpu", gpu_text or "未检测到 nvidia-smi"),
        ],
    )

    if snap.config.data:
        _kv_block("配置", [("file", snap.config.source), ("sha256", snap.config.sha256)])

    if snap.metrics.data:
        print("\n指标")
        for key, value in snap.metrics.data.items():
            print(f"  {key}  {value}")
    else:
        print("\n指标  （没有 metrics.json）")
    return 0


# --------------------------------------------------------------------------- 未实现


def cmd_not_implemented(args: argparse.Namespace) -> int:
    print(f"[labsnap] `{args.command}` 尚未实现。{PLANNED}", file=sys.stderr)
    return 2


# --------------------------------------------------------------------------- 参数树


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="labsnap",
        description="把一次实验的完整上下文冻结成可 diff、可复现的快照。零服务端，零依赖。",
    )
    parser.add_argument("--version", action="version", version=f"labsnap {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<命令>")

    p_init = sub.add_parser("init", help="在当前目录生成 labsnap.toml")
    p_init.add_argument("--force", action="store_true", help="覆盖已存在的配置")
    p_init.set_defaults(handler=cmd_init)

    p_run = sub.add_parser("run", help="包装执行一条命令并记录快照")
    p_run.add_argument("--note", default="", help="给这次实验加一句备注")
    p_run.add_argument("--no-capture", action="store_true", help="不落盘日志（输出直通终端）")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="-- 之后是要执行的命令")
    p_run.set_defaults(handler=cmd_run)

    p_ls = sub.add_parser("ls", help="列出所有快照")
    p_ls.add_argument("--limit", type=int, default=20, help="最多显示几条（默认 20）")
    p_ls.add_argument("--json", action="store_true", help="机器可读输出")
    p_ls.set_defaults(handler=cmd_ls)

    p_show = sub.add_parser("show", help="查看某个快照的详情（支持 latest 和 id 前缀）")
    p_show.add_argument("run_id", help="完整 id、唯一前缀，或 latest")
    p_show.add_argument("--json", action="store_true", help="输出原始 JSON")
    p_show.set_defaults(handler=cmd_show)

    p_diff = sub.add_parser("diff", help="对比两次快照（尚未实现）")
    p_diff.add_argument("a", nargs="?")
    p_diff.add_argument("b", nargs="?")
    p_diff.set_defaults(handler=cmd_not_implemented)

    p_report = sub.add_parser("report", help="生成 HTML 报告（尚未实现）")
    p_report.add_argument("-o", "--output", default="report.html")
    p_report.set_defaults(handler=cmd_not_implemented)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        return int(handler(args) or 0)
    except LabsnapError as exc:
        print(f"[labsnap] 错误：{exc}", file=sys.stderr)
        return 2
    except store.SnapshotNotFound as exc:
        print(f"[labsnap] 找不到：{exc}", file=sys.stderr)
        return 2
    except store.AmbiguousRunId as exc:
        print(f"[labsnap] id 有歧义：{exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"[labsnap] 命令不存在：{exc}", file=sys.stderr)
        return 127
    except KeyboardInterrupt:
        print("\n[labsnap] 已中断（快照保留为 running，可用 labsnap ls 查看）", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
