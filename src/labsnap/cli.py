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
    commit_status,
    redact_path,
    scalar_summary,
)
from .config import CONFIG_NAME, find_project_root, load_config, write_default_config
from .diff import DiffResult, diff_snapshots, filter_sections, format_change
from .doctor import has_failure, run_checks
from .export import write_export
from .report import render_report
from .schema import RunInfo, Snapshot
from .verify import verify_snapshot

# commit 失效时的提示文案，show / diff 共用
_COMMIT_WARNINGS = {
    "unreachable": "快照 {id} 记录的 commit {sha} 已不在当前分支历史（历史被重写，或那次实验在别的分支），代码版本无法完整追溯",
    "missing": "快照 {id} 记录的 commit {sha} 在本仓库已不存在（可能被 gc），代码版本无法追溯",
    "no-repo": "当前目录不是 git 仓库，无法校验快照记录的 commit",
}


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
    for warning in _commit_warnings(root, [("A", snap)]):
        print(f"  [!] {warning}")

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


# --------------------------------------------------------------------------- 差异与报告


def _commit_warnings(root: Path, snaps: Sequence[tuple[str, Snapshot]]) -> list[str]:
    """检查快照记录的 commit 还能不能追。宁可多报，不可漏报。"""
    warnings: list[str] = []
    seen_status: set[str] = set()
    for _label, snap in snaps:
        sha = snap.git.commit
        if not sha:
            continue
        status = commit_status(root, sha)
        if status == "reachable":
            continue
        # 同一个原因只提示一次，避免两份快照刷两屏
        if status in seen_status:
            continue
        seen_status.add(status)
        text = _COMMIT_WARNINGS.get(status)
        if text:
            warnings.append(text.format(id=snap.run.id, sha=sha[:7]))
    return warnings


def _print_diff(result: DiffResult) -> None:
    print(f"A  {result.a_id}")
    print(f"B  {result.b_id}")

    for section in result.sections:
        if section.empty:
            continue
        print(f"\n{section.name}")
        width = max(len(c.key) for c in section.changes)
        for change in section.changes:
            print(f"  {change.key.ljust(width)}  {format_change(change)}")

    if result.warnings:
        print()
        for warning in result.warnings:
            print(f"[!] {warning}")

    print()
    if result.total_changes == 0:
        print(f"两次快照完全一致（{result.total_same} 项相同）")
    else:
        print(f"共 {result.total_changes} 处差异，{result.total_same} 项相同")


def cmd_diff(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    ids = store.list_run_ids(root, cfg.store_dir)
    if not ids:
        raise store.SnapshotNotFound("还没有任何快照，先跑一次 `labsnap run -- <命令>`")

    if args.b:
        id_a = store.resolve_run_id(root, cfg.store_dir, args.a or "latest")
        id_b = store.resolve_run_id(root, cfg.store_dir, args.b)
    elif args.a:
        # 只给一个：拿它和"前一次"比，省得每次敲两串 id
        id_b = store.resolve_run_id(root, cfg.store_dir, args.a)
        older = [i for i in ids if i < id_b]
        if not older:
            raise LabsnapError(f"{id_b} 已经是最早的一次快照，没有更早的可对比")
        id_a = older[0]
    else:
        if len(ids) < 2:
            raise LabsnapError("至少需要两次快照才能对比，先多跑一次实验")
        id_a, id_b = ids[1], ids[0]  # A=旧，B=新

    snap_a = store.load_snapshot(root, cfg.store_dir, id_a)
    snap_b = store.load_snapshot(root, cfg.store_dir, id_b)

    result = diff_snapshots(snap_a, snap_b)
    result.warnings = _commit_warnings(root, [("A", snap_a), ("B", snap_b)])

    if args.only:
        try:
            result.sections = filter_sections(result.sections, args.only.split(","))
        except ValueError as exc:
            raise LabsnapError(str(exc)) from exc

    if args.json:
        payload = {
            "a": result.a_id,
            "b": result.b_id,
            "total_changes": result.total_changes,
            "total_same": result.total_same,
            "warnings": result.warnings,
            "sections": [
                {
                    "name": section.name,
                    "same": section.same,
                    "changes": [
                        {
                            "key": change.key,
                            "kind": change.kind,
                            "a": change.a,
                            "b": change.b,
                            "delta": change.delta,
                            "pct": change.pct,
                        }
                        for change in section.changes
                    ],
                }
                for section in result.sections
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    _print_diff(result)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    ref_a = args.a or "latest"
    id_a = store.resolve_run_id(root, cfg.store_dir, ref_a)
    snap_a = store.load_snapshot(root, cfg.store_dir, id_a)

    snap_b: Snapshot | None = None
    result: DiffResult | None = None
    snaps: list[tuple[str, Snapshot]] = [("A", snap_a)]
    if args.b:
        id_b = store.resolve_run_id(root, cfg.store_dir, args.b)
        snap_b = store.load_snapshot(root, cfg.store_dir, id_b)
        result = diff_snapshots(snap_a, snap_b)
        snaps.append(("B", snap_b))

    warnings = _commit_warnings(root, snaps)
    page = render_report(snap_a, snap_b=snap_b, diff=result, warnings=warnings)

    output = Path(args.output)
    store.atomic_write_text(output, page)
    print(f"[labsnap] 报告：{output.resolve()}")
    if snap_b:
        print(f"          对比  {snap_a.run.id} → {snap_b.run.id}")
    else:
        print(f"          单次  {snap_a.run.id}")
    print("          用浏览器打开即可；单文件、无外链，断网也能看。")
    return 0


# --------------------------------------------------------------------------- export


def cmd_export(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    run_id = store.resolve_run_id(root, cfg.store_dir, args.run_id)
    snap = store.load_snapshot(root, cfg.store_dir, run_id)

    output = Path(args.output) if args.output else Path(f"labsnap-{run_id.split('-')[0]}-{run_id[-6:]}.json")
    write_export(snap, root, output)

    print(f"[labsnap] 导出：{output.resolve()}")
    print(f"          run   {run_id}")
    print("          已强制脱敏（主机名 / 用户名 / 绝对路径）；不含 stdout 日志。")
    return 0


# --------------------------------------------------------------------------- verify


def cmd_verify(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    run_id = store.resolve_run_id(root, cfg.store_dir, args.run_id)
    snap = store.load_snapshot(root, cfg.store_dir, run_id)
    report = verify_snapshot(snap, root)

    if args.json:
        print(json.dumps({
            "run_id": report.run_id,
            "verdict": report.verdict,
            "has_failure": report.has_failure,
            "warnings": report.warnings,
            "checks": vars_list(report.checks),
        }, ensure_ascii=False, indent=2))
        return 1 if report.has_failure else 0

    print(f"[labsnap] verify  {report.run_id}\n")
    for check in report.checks:
        print(f"  [{check.level}]  {check.name}  {check.detail}")
        if check.hint and check.level != "ok":
            print(f"           → {check.hint}")
    print(f"\n结论：{report.verdict}")

    if report.has_failure:
        print("      有 fail 项：这次记录无法忠实还原，直接重跑会得到不可比的结果。")
        return 1
    if report.warnings:
        print(f"      有 {report.warnings} 项偏差提醒，重放结果只能当参考。")
    return 0


def vars_list(checks: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"level": c.level, "name": c.name, "detail": c.detail, "hint": c.hint} for c in checks]


# --------------------------------------------------------------------------- doctor


def cmd_doctor(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    findings = run_checks(root, cfg)
    print(f"[labsnap] doctor  ({root})\n")
    for finding in findings:
        print(f"  [{finding.level}]  {finding.name}  {finding.detail}")
        if finding.hint and finding.level != "ok":
            print(f"           → {finding.hint}")

    failed = has_failure(findings)
    warned = sum(1 for f in findings if f.level == "warn")
    print()
    if failed:
        print("结论：有 fail 项，先修掉再用 —— 尤其注意泄漏类问题。")
        return 1
    if warned:
        print(f"结论：{warned} 项警告，不阻塞使用，但建议处理。")
        return 0
    print("结论：全部通过。")
    return 0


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

    p_diff = sub.add_parser(
        "diff",
        help="对比两次快照（默认对比最近两次）",
        description="A=旧、B=新。无参数比最近两次；给一个参数则与它前一次比。",
    )
    p_diff.add_argument("a", nargs="?", help="快照 A（旧）/ 或唯一给定的那次")
    p_diff.add_argument("b", nargs="?", help="快照 B（新）")
    p_diff.add_argument("--json", action="store_true", help="机器可读输出")
    p_diff.add_argument(
        "--only",
        default="",
        help="只比这几节，逗号分隔（执行,代码,配置,指标,环境,硬件；英文别名 exec/code/config/metrics/env/hardware）",
    )
    p_diff.set_defaults(handler=cmd_diff)

    p_doctor = sub.add_parser(
        "doctor",
        help="自检：配置、忽略规则、脱敏、敏感变量、中断残留、commit 锚点",
        description="只读检查，不改任何文件。有 fail 项返回码为 1。",
    )
    p_doctor.set_defaults(handler=cmd_doctor)

    p_verify = sub.add_parser(
        "verify",
        help="检查一条快照现在还能不能忠实重放（只读，不跑训练）",
        description="检查 commit 可达性、工作区是否干净、命令可执行、Python/包版本/GPU 是否一致。不可重放返回码为 1。",
    )
    p_verify.add_argument("run_id", nargs="?", default="latest", help="默认 latest")
    p_verify.add_argument("--json", action="store_true", help="机器可读输出")
    p_verify.set_defaults(handler=cmd_verify)

    p_export = sub.add_parser(
        "export",
        help="导出一份脱敏后的快照 JSON，可发给别人",
        description="强制脱敏（不看 [store] redact 配置），不含 stdout 日志。",
    )
    p_export.add_argument("run_id", nargs="?", default="latest", help="默认 latest")
    p_export.add_argument("-o", "--output", default="", help="输出文件（默认 labsnap-<日期>-<id>.json）")
    p_export.set_defaults(handler=cmd_export)

    p_report = sub.add_parser(
        "report",
        help="生成单文件 HTML 报告（可单次，也可两次对比）",
        description="无参数取最近一次；给两个参数则出对比报告。",
    )
    p_report.add_argument("a", nargs="?", help="快照 A / 单次报告的那次")
    p_report.add_argument("b", nargs="?", help="快照 B（给了就出对比报告）")
    p_report.add_argument("-o", "--output", default="report.html", help="输出文件（默认 report.html）")
    p_report.set_defaults(handler=cmd_report)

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
