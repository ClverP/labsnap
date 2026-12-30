"""labsnap 命令行入口。

用 argparse 而不是 typer：v0.1 的目标是**零运行时依赖**。
`pip install labsnap` 不拉任何第三方包，安装失败率最低，也少一类
"半年后依赖升级把我干趴"的维护坑。

已实现：init / run / ls / show / diff / report / doctor / verify / export / rerun / prune / agg / tb
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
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
    collect_tb,
    commit_status,
    metrics_file_path,
    redact_path,
    scalar_summary,
)
from .agg import aggregate, filter_rows, to_csv, to_markdown, to_text
from .tb import EVENTS_GLOB, ScalarPoint, TfEventError, find_event_files, iter_scalars, summarize
from .config import CONFIG_NAME, find_project_root, load_config, write_default_config
from .diff import DiffResult, diff_mapping, diff_snapshots, filter_sections, format_change
from .doctor import has_failure, run_checks
from .export import write_export
from .report import render_report
from .schema import RunInfo, Snapshot, effective_metrics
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
    print("\n指标约定（二选一，都给也行）：")
    print("  1) 训练脚本结束前把最终指标写入 metrics.json：")
    print('     {"val_acc": 0.91, "final_loss": 0.12, "seed": 42}')
    print("  2) 用 TensorBoard 记日志（HF Trainer / SummaryWriter）写到 runs/ 或 logs/：")
    print("     labsnap run 结束时会自动读其中的标量，不用手写 metrics.json")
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


def _run_and_record(
    root: Path,
    cfg: Any,
    cmd: Sequence[str],
    *,
    cwd: Path,
    note: str = "",
    label: str = "run",
    capture: bool = True,
) -> Snapshot:
    """起子进程、tee 日志、落两阶段快照。`run` 和 `rerun` 共用这一条路径。"""
    # 排他建目录拿 id：并发跑两个实验也不会互相覆盖快照
    run_id = store.allocate_run_id(root, cfg.store_dir)

    snap = Snapshot(labsnap_version=__version__)
    snap.run = RunInfo(
        id=run_id,
        command=list(cmd),
        cwd=redact_path(str(cwd), root) if cfg.redact else str(cwd),
        started_at=store.iso(store.utc_now()),
        note=note,
    )
    snap.git = collect_git(root)
    snap.env = collect_env(root, cfg)
    snap.hardware = collect_hardware()
    snap.config = collect_config(root, cfg)

    # 两阶段写入：先落 running，跑完再补 final。
    # 好处是进程被 kill 时磁盘上仍留着"我跑过什么"；代价是可能留下 status=running 的孤儿。
    directory = store.save_snapshot(root, cfg.store_dir, snap)
    log_path = directory / store.LOG_NAME

    print(f"[labsnap] {label} {snap.run.id}")
    print(f"          dir     {directory}")
    if snap.git.is_repo:
        dirty = " (dirty)" if snap.git.dirty else ""
        print(f"          git     {snap.git.commit_short or '-'}{dirty} on {snap.git.branch or '-'}")
    if snap.hardware.gpus:
        print(f"          gpu     {snap.hardware.gpus[0].get('name', '-')}")
    print(f"          cmd     {' '.join(cmd)}\n")

    started = time.perf_counter()
    start_epoch = time.time()  # 给 TensorBoard 采集用：只看这之后 mtime 的 event 文件
    exit_code = 127
    try:
        if capture:
            exit_code = _execute_with_tee(cmd, cwd, log_path)
        else:
            exit_code = subprocess.call(list(cmd), cwd=str(cwd))  # noqa: S603
    finally:
        snap.run.duration_s = round(time.perf_counter() - started, 2)
        snap.run.ended_at = store.iso(store.utc_now())
        snap.run.exit_code = exit_code
        snap.run.status = "success" if exit_code == 0 else "failed"
        snap.metrics = collect_metrics(cwd, cfg, since_epoch=start_epoch)
        snap.tb = collect_tb(cwd, root, cfg, start_epoch)
        store.save_snapshot(root, cfg.store_dir, snap)

    print(f"\n[labsnap] {'OK' if exit_code == 0 else 'FAILED'}  "
          f"exit={exit_code}  {_fmt_duration(snap.run.duration_s)}  run {snap.run.id}")
    metrics_view = effective_metrics(snap)
    if metrics_view:
        print(f"          metrics  {scalar_summary(metrics_view, limit=6)}")
    else:
        hint = "（脚本没写指标，正常）"
        try:
            mpath = metrics_file_path(cwd, cfg)
            if mpath.is_file() and mpath.stat().st_mtime < start_epoch:
                hint = f"（cwd 里的 {cfg.metrics_path} 是上次运行留下的，未记入本次快照）"
        except OSError:
            pass
        print(f"          没有读到 {cfg.metrics_path}{hint}")
    if snap.tb.files or snap.tb.skipped:
        skipped_note = f"，跳过 {len(snap.tb.skipped)} 个文件" if snap.tb.skipped else ""
        print(f"          tb       {len(snap.tb.files)} 个 event 文件，"
              f"{len(snap.tb.scalars)} 个标量{skipped_note}")
    if capture:
        print(f"          日志     {log_path}")

    return snap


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

    if not cfg.enabled:
        print(
            f"[labsnap] 提示：当前目录及上层没有 {CONFIG_NAME}，使用默认配置（全默认也能跑）。",
            file=sys.stderr,
        )

    snap = _run_and_record(
        root, cfg, cmd, cwd=Path.cwd(),
        note=args.note or cfg.note, capture=not args.no_capture,
    )
    return int(snap.run.exit_code or 0)


# --------------------------------------------------------------------------- rerun / prune


def cmd_rerun(args: argparse.Namespace) -> int:
    """重跑一条历史快照的命令，并比对指标是否一致。

    先过 verify：不可重放的记录直接重跑，得到的数字与原记录不可比 —— 默认拒绝。
    """
    root = find_project_root()
    cfg = load_config(root)
    orig_id = store.resolve_run_id(root, cfg.store_dir, args.run_id)
    orig = store.load_snapshot(root, cfg.store_dir, orig_id)

    report = verify_snapshot(orig, root)
    print(f"[labsnap] rerun {orig_id} —— 先做可重放性检查")
    for check in report.checks:
        print(f"  [{check.level}]  {check.name}  {check.detail}")
    print(f"结论：{report.verdict}\n")

    if report.has_failure and not args.force:
        print("有 fail 项，拒绝重跑：重跑结果与原记录不可比。确认仍要跑加 --force。",
              file=sys.stderr)
        return 1

    cwd = root if orig.run.cwd in ("$PROJECT", str(root)) else Path(orig.run.cwd)
    if not cwd.is_dir():
        raise LabsnapError(f"原工作目录不存在：{orig.run.cwd}，无法在等价位置重跑")

    if args.dry_run:
        print(f"[dry-run] 将执行：{' '.join(orig.run.command)}")
        print(f"          cwd：{cwd}")
        print("          不加 --dry-run 才真正重跑。")
        return 0

    note = f"rerun {orig_id}" + (f"；{args.note}" if args.note else "")
    new = _run_and_record(root, cfg, orig.run.command, cwd=cwd, note=note, label="rerun")

    print("\n指标对比（原记录 vs 重跑）：")
    orig_metrics = effective_metrics(orig)
    new_metrics = effective_metrics(new)
    if not orig_metrics and not new_metrics:
        print("  两边都没有指标，无法比对（脚本不写 metrics.json 时属正常）。")
        return int(new.run.exit_code or 0)

    changes, same = diff_mapping(orig_metrics, new_metrics)
    tol = float(args.tol)
    if tol > 0:
        diverged = [
            c for c in changes
            if not (c.numeric and c.delta is not None and abs(c.delta) <= tol)
        ]
    else:
        diverged = changes
    consistent = same + (len(changes) - len(diverged))

    for change in diverged:
        print(f"  [不一致] {change.key}  {format_change(change)}")
    if not diverged:
        print(f"  全部一致（{consistent} 项）—— 重跑结果与原记录吻合。")
    else:
        if consistent:
            print(f"  另有 {consistent} 项一致")
        print(f"\n结论：{len(diverged)} 项不一致（容差 tol={args.tol:g}）。")

    if new.run.exit_code:
        return int(new.run.exit_code)
    return 1 if diverged else 0


def _parse_started(started_at: str):
    try:
        return datetime.strptime(started_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def cmd_prune(args: argparse.Namespace) -> int:
    """列出/清理停在 running 的孤儿快照。默认 dry-run；--force 才真删。"""
    root = find_project_root()
    cfg = load_config(root)
    now = store.utc_now()

    orphans: list[tuple[str, float]] = []
    for run_id in store.list_run_ids(root, cfg.store_dir):
        try:
            snap = store.load_snapshot(root, cfg.store_dir, run_id)
        except Exception:  # 坏快照交给 ls 报，prune 不碰
            continue
        if snap.run.status != "running":
            continue
        started = _parse_started(snap.run.started_at)
        age_min = (now - started).total_seconds() / 60 if started else float("inf")
        if age_min >= args.older_than:
            orphans.append((run_id, age_min))

    if not orphans:
        print(f"没有超过 {args.older_than:g} 分钟仍停在 running 的快照，无需清理。")
        return 0

    print(f"停在 running 且超过 {args.older_than:g} 分钟的快照（{len(orphans)} 个）：")
    for run_id, age in orphans:
        age_text = "开始时间未知" if age == float("inf") else f"已 {age:.0f} 分钟"
        print(f"  {run_id}  （{age_text}）")

    if not args.force:
        print("\ndry-run：没有删除任何东西。确认这些实验都不再需要后加 --force。")
        return 0

    runs_root = store.runs_root(root, cfg.store_dir).resolve()
    removed = 0
    for run_id, _ in orphans:
        target = store.run_dir(root, cfg.store_dir, run_id)
        # 守卫：只能删 .labsnap 下直接一层的 run 目录，别的一律不碰
        try:
            target.parent.resolve().relative_to(runs_root)
            ok = target.parent.resolve() == runs_root
        except ValueError:
            ok = False
        if not ok:
            print(f"  跳过（不在快照根下）：{target}")
            continue
        shutil.rmtree(target)
        removed += 1
        print(f"  已删除 {run_id}")
    print(f"\n共删除 {removed} 个 running 孤儿快照。")
    return 0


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
                scalar_summary(effective_metrics(snap)) or "-",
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
        print("\n指标  （metrics.json）")
        for key, value in snap.metrics.data.items():
            print(f"  {key}  {value}")
    else:
        print("\n指标  （没有 metrics.json）")

    if snap.tb.files or snap.tb.skipped:
        print(f"\nTensorBoard  （{len(snap.tb.files)} 个 event 文件，{len(snap.tb.scalars)} 个标量）")
        for rel in snap.tb.files:
            print(f"  {rel}")
        for tag, entry in snap.tb.scalars.items():
            last = entry.get("last_value")
            last_text = f"{last:g}" if isinstance(last, float) else str(last)
            print(f"  {tag}  最后 {last_text}  step {entry.get('last_step')}"
                  f"  （{entry.get('count')} 点）")
        for note in snap.tb.skipped:
            print(f"  [!] 跳过 {note}")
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


# --------------------------------------------------------------------------- agg


def cmd_agg(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    if args.runs and args.last:
        raise LabsnapError("快照 id 和 --last 只能给一种")
    if args.last and args.last < 1:
        raise LabsnapError("--last 至少为 1")
    if args.md and args.csv:
        raise LabsnapError("--md 和 --csv 只能给一种")

    ids = list(args.runs or [])
    if args.last:
        ids = store.list_run_ids(root, cfg.store_dir)[: args.last]
    if not ids:
        raise LabsnapError(
            "要聚合哪些快照？给出 id，或用 --last N 取最近 N 个。例：labsnap agg --last 3"
        )

    resolved = [store.resolve_run_id(root, cfg.store_dir, ref) for ref in ids]
    snaps = [store.load_snapshot(root, cfg.store_dir, run_id) for run_id in resolved]

    not_success = [s.run.id for s in snaps if s.run.status != "success"]
    if not_success:
        print(
            f"[labsnap] 注意：{len(not_success)} 个快照状态不是 success（{', '.join(not_success[:2])}…），"
            "它们的指标也被算进去了",
            file=sys.stderr,
        )

    all_rows = aggregate(snaps)
    rows = all_rows
    if args.tag:
        rows = filter_rows(all_rows, args.tag)
        if not rows:
            preview = "、".join(row.key for row in all_rows[:8]) or "（没有任何数值指标）"
            raise LabsnapError(
                f"没有指标匹配 --tag {' / '.join(args.tag)}。这些快照里有：{preview}"
            )
    if args.md:
        print(to_markdown(rows))
    elif args.csv:
        print(to_csv(rows))
    else:
        print(to_text(rows, resolved))
    return 0


# --------------------------------------------------------------------------- tb


def cmd_tb(args: argparse.Namespace) -> int:
    """读 TensorBoard event 文件里的标量（纯标准库）。"""
    try:
        files = find_event_files(args.path)
    except FileNotFoundError as exc:
        raise LabsnapError(str(exc)) from exc
    if not files:
        raise LabsnapError(f"{args.path} 下没有 {EVENTS_GLOB} 文件")

    points: list[ScalarPoint] = []
    for path in files:
        try:
            points.extend(iter_scalars(path))
        except TfEventError as exc:
            raise LabsnapError(f"{path} 解析失败：{exc}") from exc
    if args.tag:
        points = [p for p in points if args.tag in p.tag]

    if args.json:
        payload = {
            "files": [str(p) for p in files],
            "points": [
                {"tag": p.tag, "step": p.step, "value": p.value, "wall_time": p.wall_time}
                for p in points
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"读取 {len(files)} 个 event 文件，{len(points)} 个标量点：")
    for path in files:
        print(f"  {path}")

    tags = summarize(points)
    if not tags:
        print("\n没有标量数据（文件里可能只有直方图/图像，或 tag 过滤后为空）。")
        return 0

    headers = ["标签", "点数", "最后step", "最后值", "最小", "最大"]
    rows = [
        [name, str(e["count"]), str(e["last_step"]), f"{e['last_value']:.6g}",
         f"{e['min']:.6g}", f"{e['max']:.6g}"]
        for name, e in tags.items()
    ]
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    print()
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    return 0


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

    p_rerun = sub.add_parser(
        "rerun",
        help="重跑某次快照的命令，并比对指标是否一致",
        description="先做可重放性检查（verify），有 fail 项默认拒绝；重跑会生成一条新快照。",
    )
    p_rerun.add_argument("run_id", nargs="?", default="latest", help="默认 latest")
    p_rerun.add_argument("--force", action="store_true", help="verify 有 fail 项也照样重跑")
    p_rerun.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不真跑")
    p_rerun.add_argument("--tol", type=float, default=0.0, help="数值指标允许的绝对误差（默认 0=完全一致）")
    p_rerun.add_argument("--note", default="", help="给重跑生成的快照加备注")
    p_rerun.set_defaults(handler=cmd_rerun)

    p_prune = sub.add_parser(
        "prune",
        help="列出/删除停在 running 的孤儿快照（默认 dry-run，--force 才删）",
        description="只动 .labsnap 下直接一层的 run 目录；默认不删除任何东西。",
    )
    p_prune.add_argument("--force", action="store_true", help="真正删除（默认只列出）")
    p_prune.add_argument("--older-than", type=float, default=60.0,
                         help="只处理开始时间超过 N 分钟的 running 快照（默认 60）")
    p_prune.set_defaults(handler=cmd_prune)

    p_agg = sub.add_parser(
        "agg",
        help="把多个快照的指标聚合为 mean ± std 表（--md / --csv）",
        description="不写 id 时需用 --last N。std 为样本标准差（n-1）；n<2 时显示 '-'；每个指标用实际出现的 n。",
    )
    p_agg.add_argument("runs", nargs="*", help="快照 id（完整 id / 唯一前缀 / latest）")
    p_agg.add_argument("--last", type=int, default=0, help="取最近 N 个快照")
    p_agg.add_argument("--md", action="store_true", help="输出 Markdown 表")
    p_agg.add_argument("--csv", action="store_true", help="输出 CSV")
    p_agg.add_argument(
        "--tag", action="append", default=[], metavar="SUBSTR",
        help="只聚合名字包含该子串的指标（不区分大小写；可重复，多个是 OR）",
    )
    p_agg.set_defaults(handler=cmd_agg)

    p_tb = sub.add_parser(
        "tb",
        help="读 TensorBoard 的 events.out.tfevents 文件（纯标准库，不装 tensorboard）",
        description="path 可以是单个 event 文件，或目录（递归找 events.out.tfevents*）。只解析标量。",
    )
    p_tb.add_argument("path", help="event 文件或目录")
    p_tb.add_argument("--tag", default="", help="只显示 tag 名包含该子串的标量")
    p_tb.add_argument("--json", action="store_true", help="机器可读输出（全部点）")
    p_tb.set_defaults(handler=cmd_tb)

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
