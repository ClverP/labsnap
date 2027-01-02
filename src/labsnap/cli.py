"""labsnap 命令行入口。

用 argparse 而不是 typer：v0.1 的目标是**零运行时依赖**。
`pip install labsnap` 不拉任何第三方包，安装失败率最低，也少一类
"半年后依赖升级把我干趴"的维护坑。

已实现：init / run / ls / show / diff / report / doctor / verify / export / rerun / prune / agg / tb
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from . import store
from .i18n import SUPPORTED_LANGS, normalize_lang, resolve_lang, set_lang, t, t_section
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
from .schema import RunInfo, Snapshot, SnapshotTypeError, effective_metrics
from .verify import verify_snapshot

# commit 失效时的提示文案，show / diff 共用（函数内取当前语言，避免 import 时固化）
def _commit_warning_text(status: str) -> str:
    return {
        "unreachable": t("快照 {id} 记录的 commit {sha} 已不在当前分支历史（历史被重写，或那次实验在别的分支），代码版本无法完整追溯",
                         "snapshot {id} references commit {sha}, which is no longer on this branch's history (rewritten, or from another branch); code version is not fully traceable"),
        "missing": t("快照 {id} 记录的 commit {sha} 在本仓库已不存在（可能被 gc），代码版本无法追溯",
                     "snapshot {id} references commit {sha}, which no longer exists in this repo (possibly gc'd); code version cannot be traced"),
        "no-repo": t("当前目录不是 git 仓库，无法校验快照记录的 commit",
                     "not a git repository here; cannot verify the commit recorded in snapshot"),
    }.get(status, "")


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

    print(t(f"[labsnap] 配置：{path}", f"[labsnap] Config: {path}"))
    if existed and not args.force:
        print(t("           文件已存在，未改动。要覆盖加 --force",
                "           File already exists, left unchanged. Pass --force to overwrite."))
    else:
        print(t("           已生成。里面每一项都有注释，改之前先读一遍。",
                "           Created. Every setting has a comment — read them before editing."))
    print(t("\n下一步：", "\nNext steps:"))
    print("  labsnap run -- python examples/toy_experiment.py 42")
    print("  labsnap run -- python train.py --lr 3e-4")
    print(t("\n指标约定（二选一，都给也行）：", "\nMetrics (either one works, or both):"))
    print(t("  1) 训练脚本结束前把最终指标写入 metrics.json：",
            "  1) Write final metrics to metrics.json before your script exits:"))
    print('     {"val_acc": 0.91, "final_loss": 0.12, "seed": 42}')
    print(t("  2) 用 TensorBoard 记日志（HF Trainer / SummaryWriter）写到 runs/ 或 logs/：",
            "  2) Log TensorBoard events (HF Trainer / SummaryWriter) to runs/ or logs/:"))
    print(t("     labsnap run 结束时会自动读其中的标量，不用手写 metrics.json",
            "     labsnap run reads their scalars automatically — no metrics.json needed"))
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
        # 记包装进程自己的 pid：只要 labsnap run 还活着，实验就在跑。
        # prune / doctor / ls 靠它区分"正在跑"和"残留"（v0.12 之前只能按超时猜）。
        pid=os.getpid(),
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
        hint = t("（脚本没写指标，正常）", " (script did not write metrics — fine)")
        try:
            mpath = metrics_file_path(cwd, cfg)
            if mpath.is_file() and mpath.stat().st_mtime < start_epoch:
                hint = t(f"（cwd 里的 {cfg.metrics_path} 是上次运行留下的，未记入本次快照）",
                         f" ({cfg.metrics_path} in cwd is from an earlier run; excluded from this snapshot)")
        except OSError:
            pass
        print(t(f"          没有读到 {cfg.metrics_path}{hint}",
                f"          no {cfg.metrics_path} read{hint}"))
    if snap.tb.files or snap.tb.skipped:
        skipped_note = t(f"，跳过 {len(snap.tb.skipped)} 个文件", f", {len(snap.tb.skipped)} skipped") if snap.tb.skipped else ""
        print(t(f"          tb       {len(snap.tb.files)} 个 event 文件，{len(snap.tb.scalars)} 个标量{skipped_note}",
                f"          tb       {len(snap.tb.files)} event file(s), {len(snap.tb.scalars)} scalar tag(s){skipped_note}"))
    if capture:
        print(t(f"          日志     {log_path}", f"          log      {log_path}"))

    return snap


def cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise LabsnapError(
            t("没有要执行的命令。用法：labsnap run -- python train.py --lr 3e-4",
              "no command given. Usage: labsnap run -- python train.py --lr 3e-4")
        )

    root = find_project_root()
    cfg = load_config(root)

    if not cfg.enabled:
        print(
            t(f"[labsnap] 提示：当前目录及上层没有 {CONFIG_NAME}，使用默认配置（全默认也能跑）。",
              f"[labsnap] note: no {CONFIG_NAME} found here or in parent directories; using defaults (works out of the box)."),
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
    print(t(f"[labsnap] rerun {orig_id} —— 先做可重放性检查",
            f"[labsnap] rerun {orig_id} — checking replayability first"))
    for check in report.checks:
        print(f"  [{check.level}]  {check.name}  {check.detail}")
    print(t(f"结论：{report.verdict}", f"Verdict: {report.verdict}") + "\n")

    if report.has_failure and not args.force:
        print(t("有 fail 项，拒绝重跑：重跑结果与原记录不可比。确认仍要跑加 --force。",
                "verification failed; refusing to rerun because results would not be comparable. Pass --force to rerun anyway."),
              file=sys.stderr)
        return 1

    cwd = root if orig.run.cwd in ("$PROJECT", str(root)) else Path(orig.run.cwd)
    if not cwd.is_dir():
        raise LabsnapError(t(f"原工作目录不存在：{orig.run.cwd}，无法在等价位置重跑",
                             f"original working directory does not exist: {orig.run.cwd}; cannot rerun in an equivalent location"))

    if args.dry_run:
        print(t(f"[dry-run] 将执行：{' '.join(orig.run.command)}", f"[dry-run] would run: {' '.join(orig.run.command)}"))
        print(t(f"          cwd：{cwd}", f"          cwd: {cwd}"))
        print(t("          不加 --dry-run 才真正重跑。", "          omit --dry-run to actually rerun."))
        return 0

    note = f"rerun {orig_id}" + (t("；", "; ") + args.note if args.note else "")
    new = _run_and_record(root, cfg, orig.run.command, cwd=cwd, note=note, label="rerun")

    print(t("\n指标对比（原记录 vs 重跑）：", "\nMetric comparison (original vs rerun):"))
    orig_metrics = effective_metrics(orig)
    new_metrics = effective_metrics(new)
    if not orig_metrics and not new_metrics:
        print(t("  两边都没有指标，无法比对（脚本不写 metrics.json 时属正常）。",
                "  neither side has metrics; nothing to compare (normal if the script writes none)."))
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
        print(t(f"  [不一致] {change.key}  {format_change(change)}", f"  [DIFF] {change.key}  {format_change(change)}"))
    if not diverged:
        print(t(f"  全部一致（{consistent} 项）—— 重跑结果与原记录吻合。",
                f"  all {consistent} metric(s) match — rerun matches the original record."))
    else:
        if consistent:
            print(t(f"  另有 {consistent} 项一致", f"  ({consistent} other metric(s) matched)"))
        print(t(f"\n结论：{len(diverged)} 项不一致（容差 tol={args.tol:g}）。",
                f"\nResult: {len(diverged)} metric(s) differ (tolerance tol={args.tol:g})."))

    if new.run.exit_code:
        return int(new.run.exit_code)
    return 1 if diverged else 0


def _parse_started(started_at: str):
    try:
        return datetime.strptime(started_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def cmd_prune(args: argparse.Namespace) -> int:
    """列出/清理停在 running 的孤儿快照。默认 dry-run；--force 才真删。

    v0.12 起快照记录包装进程的 pid：进程还在跑的一律不删（--force 也不删），
    避免"把正在跑的实验当残留删了"。没有 pid 的旧快照退回"按开始时间超时"判断。
    """
    root = find_project_root()
    cfg = load_config(root)
    now = store.utc_now()

    orphans: list[tuple[str, float, str]] = []  # (run_id, 已等待分钟数, 原因)
    alive: list[tuple[str, int]] = []  # (run_id, pid)
    for run_id in store.list_run_ids(root, cfg.store_dir):
        try:
            snap = store.load_snapshot(root, cfg.store_dir, run_id)
        except Exception:  # 坏快照交给 ls 报，prune 不碰
            continue
        if snap.run.status != "running":
            continue
        pid = snap.run.pid
        if pid:
            if not store.process_alive(pid):
                started = _parse_started(snap.run.started_at)
                age_min = (now - started).total_seconds() / 60 if started else float("inf")
                # 有 pid 且进程已退出：不管等多久都是残留，立即可清理
                orphans.append((run_id, age_min, t("进程已退出", "process has exited")))
                continue
            if not store.recorded_process_alive(pid, snap.run.started_at):
                started = _parse_started(snap.run.started_at)
                age_min = (now - started).total_seconds() / 60 if started else float("inf")
                orphans.append((run_id, age_min,
                                t("pid 已被其他进程复用", "pid has been reused by another process")))
                continue
            alive.append((run_id, pid))
            continue
        started = _parse_started(snap.run.started_at)
        age_min = (now - started).total_seconds() / 60 if started else float("inf")
        if age_min >= args.older_than:
            orphans.append((run_id, age_min, t(
                f"没有 pid 记录（旧版本快照），开始已超过 {args.older_than:g} 分钟",
                f"no pid recorded (pre-v0.12 snapshot); started over {args.older_than:g} min ago",
            )))

    if alive:
        preview = t("、", ", ").join(f"{rid} (pid {p})" for rid, p in alive[:3])
        preview += t("…", "...") if len(alive) > 3 else ""
        print(t(f"{len(alive)} 个 running 快照的进程仍在运行，不清理：{preview}",
                f"{len(alive)} running snapshot(s) still have a live process, skipping: {preview}"))

    if not orphans:
        if not alive:
            print(t(f"没有超过 {args.older_than:g} 分钟仍停在 running 的快照，无需清理。",
                    f"no snapshots stuck in running for more than {args.older_than:g} minutes; nothing to clean."))
        return 0

    print(t(f"可清理的 running 孤儿快照（{len(orphans)} 个）：",
            f"Prunable orphaned running snapshots ({len(orphans)}):"))
    for run_id, age, reason in orphans:
        age_text = (t("开始时间未知", "unknown start time") if age == float("inf")
                    else t(f"已 {age:.0f} 分钟", f"{age:.0f} min ago"))
        print(t(f"  {run_id}  （{age_text}；{reason}）", f"  {run_id}  ({age_text}; {reason})"))

    if not args.force:
        print(t("\ndry-run：没有删除任何东西。确认这些实验都不再需要后加 --force。",
                "\ndry-run: nothing was deleted. Pass --force once you are sure these runs are no longer needed."))
        return 0

    runs_root = store.runs_root(root, cfg.store_dir).resolve()
    removed = 0
    for run_id, _, _ in orphans:
        target = store.run_dir(root, cfg.store_dir, run_id)
        # 守卫：只能删 .labsnap 下直接一层的 run 目录，别的一律不碰
        try:
            target.parent.resolve().relative_to(runs_root)
            ok = target.parent.resolve() == runs_root
        except ValueError:
            ok = False
        if not ok:
            print(t(f"  跳过（不在快照根下）：{target}", f"  skipped (outside snapshot root): {target}"))
            continue
        shutil.rmtree(target)
        removed += 1
        print(t(f"  已删除 {run_id}", f"  deleted {run_id}"))
    print(t(f"\n共删除 {removed} 个 running 孤儿快照。", f"\nDeleted {removed} orphaned running snapshot(s)."))
    return 0


# --------------------------------------------------------------------------- ls


def cmd_ls(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    ids = store.list_run_ids(root, cfg.store_dir)
    if not ids:
        print(t("还没有任何快照。先跑一次：labsnap run -- python examples/toy_experiment.py 42",
                "No snapshots yet. Run one first: labsnap run -- python examples/toy_experiment.py 42"))
        return 0

    rows: list[list[str]] = []
    extras: list[tuple[int | None, bool | None]] = []  # (pid, alive)，只进 JSON，不进表格
    for run_id in ids[: args.limit]:
        try:
            snap = store.load_snapshot(root, cfg.store_dir, run_id)
        except (store.SnapshotNotFound, json.JSONDecodeError, TypeError, ValueError):
            rows.append([run_id, "-", "-", "-", "broken", t("快照损坏", "corrupt snapshot")])
            extras.append((None, None))
            continue
        status = snap.run.status
        alive: bool | None = None
        if status == "running":
            # pid 还是"原来那个进程" → 真在跑；pid 死了/被复用/没记录 → 大概率残留（*）
            if snap.run.pid and store.recorded_process_alive(snap.run.pid, snap.run.started_at):
                status = "running"
                alive = True
            else:
                status = "running*"  # * 表示可能已崩溃，进程没正常收尾
                alive = False
        extras.append((snap.run.pid, alive))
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
        # 行尾追加 pid / alive：JSON 消费者按位置读前 6 列不受影响，
        # alive 只对 running 快照有意义（其他为 null）
        json_rows = [row + [extra[0], extra[1]] for row, extra in zip(rows, extras)]
        print(json.dumps({"runs": json_rows, "total": len(ids)}, ensure_ascii=False, indent=2))
        return 0

    headers = ["ID", "STARTED", "DUR", "EXIT", "STATUS", "METRICS"]
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    if len(ids) > args.limit:
        print(t(f"\n（共 {len(ids)} 条，只显示最近 {args.limit} 条，用 --limit 调整）",
                f"\n({len(ids)} total; showing latest {args.limit} — adjust with --limit)"))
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
    status_line = (f"status   {snap.run.status}   exit={snap.run.exit_code}   "
                   f"duration={_fmt_duration(snap.run.duration_s)}")
    if snap.run.status == "running" and snap.run.pid:
        pid = snap.run.pid
        if store.process_alive(pid) and not store.recorded_process_alive(pid, snap.run.started_at):
            status_line += t(
                f"   pid {pid}（已被其他进程复用，疑似残留，可 labsnap prune 清理）",
                f"   pid {pid} (reused by another process; likely orphaned, cleanable via labsnap prune)",
            )
        elif store.recorded_process_alive(pid, snap.run.started_at):
            status_line += t(f"   pid {pid}（运行中）", f"   pid {pid} (alive)")
        else:
            status_line += t(
                f"   pid {pid}（已退出，疑似残留，可 labsnap prune 清理）",
                f"   pid {pid} (exited; likely orphaned, cleanable via labsnap prune)",
            )
    print(status_line)
    print(f"started  {_fmt_local_time(snap.run.started_at)} (local)")
    print(f"command  {' '.join(snap.run.command)}")
    print(f"cwd      {snap.run.cwd}")
    if snap.run.note:
        print(f"note     {snap.run.note}")

    git_pairs: list[tuple[str, Any]] = [("commit", snap.git.commit_short), ("branch", snap.git.branch)]
    if snap.git.is_repo:
        git_pairs.append(("dirty", "yes" if snap.git.dirty else "no"))
        git_pairs.append(("changed", t(f"{snap.git.changed_files} 个文件（未跟踪 {snap.git.untracked_count}）",
                                      f"{snap.git.changed_files} file(s) ({snap.git.untracked_count} untracked)")))
        git_pairs.append(("diff", snap.git.diff_stat))
        git_pairs.append(("diff_hash", snap.git.diff_sha256))
    else:
        git_pairs = [("repo", t("不是 git 仓库（建议 git init，否则代码版本无法追溯）",
                                 "not a git repository (run `git init` — otherwise code version is untraceable)"))]
    _kv_block(t("代码", "Code"), git_pairs)
    for warning in _commit_warnings(root, [("A", snap)]):
        print(f"  [!] {warning}")

    _kv_block(
        t("环境", "Environment"),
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
        t("硬件", "Hardware"),
        [
            ("cpu", snap.hardware.cpu),
            ("cores", snap.hardware.cpu_count),
            ("ram", f"{snap.hardware.ram_gb} GB" if snap.hardware.ram_gb else ""),
            ("gpu", gpu_text or t("未检测到 nvidia-smi", "nvidia-smi not found")),
        ],
    )

    if snap.config.data:
        _kv_block(t("配置", "Config"), [("file", snap.config.source), ("sha256", snap.config.sha256)])

    if snap.metrics.data:
        print(t("\n指标  （metrics.json）", "\nMetrics  (from metrics.json)"))
        for key, value in snap.metrics.data.items():
            print(f"  {key}  {value}")
    else:
        print(t("\n指标  （没有 metrics.json）", "\nMetrics  (no metrics.json)"))

    if snap.tb.files or snap.tb.skipped:
        print(t(f"\nTensorBoard  （{len(snap.tb.files)} 个 event 文件，{len(snap.tb.scalars)} 个标量）",
                f"\nTensorBoard  ({len(snap.tb.files)} event file(s), {len(snap.tb.scalars)} scalar tag(s))"))
        for rel in snap.tb.files:
            print(f"  {rel}")
        for tag, entry in snap.tb.scalars.items():
            last = entry.get("last_value")
            last_text = f"{last:g}" if isinstance(last, float) else str(last)
            print(t(f"  {tag}  最后 {last_text}  step {entry.get('last_step')}  （{entry.get('count')} 点）",
                    f"  {tag}  last {last_text}  step {entry.get('last_step')}  ({entry.get('count')} pts)"))
        for note in snap.tb.skipped:
            print(t(f"  [!] 跳过 {note}", f"  [!] skipped {note}"))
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
        text = _commit_warning_text(status)
        if text:
            warnings.append(text.format(id=snap.run.id, sha=sha[:7]))
    return warnings


def _print_diff(result: DiffResult) -> None:
    print(f"A  {result.a_id}")
    print(f"B  {result.b_id}")

    for section in result.sections:
        if section.empty:
            continue
        print(f"\n{t_section(section.name)}")
        width = max(len(c.key) for c in section.changes)
        for change in section.changes:
            print(f"  {change.key.ljust(width)}  {format_change(change)}")

    if result.warnings:
        print()
        for warning in result.warnings:
            print(f"[!] {warning}")

    print()
    if result.total_changes == 0:
        print(t(f"两次快照完全一致（{result.total_same} 项相同）",
                f"identical snapshots ({result.total_same} item(s) unchanged)"))
    else:
        print(t(f"共 {result.total_changes} 处差异，{result.total_same} 项相同",
                f"{result.total_changes} change(s), {result.total_same} unchanged"))


def cmd_diff(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    ids = store.list_run_ids(root, cfg.store_dir)
    if not ids:
        raise store.SnapshotNotFound(t("还没有任何快照，先跑一次 `labsnap run -- <命令>`",
                                        "no snapshots yet; run `labsnap run -- <command>` first"))

    if args.b:
        id_a = store.resolve_run_id(root, cfg.store_dir, args.a or "latest")
        id_b = store.resolve_run_id(root, cfg.store_dir, args.b)
    elif args.a:
        # 只给一个：拿它和"前一次"比，省得每次敲两串 id。
        # ids 现在按快照 mtime 倒序（真实时间序），"前一次"就是列表里它后面那个。
        # 不能再用 `i < id_b` 字符串比较 —— 同秒 run id 的字典序与时间序无关（design-notes #35）。
        id_b = store.resolve_run_id(root, cfg.store_dir, args.a)
        pos = ids.index(id_b)
        if pos + 1 >= len(ids):
            raise LabsnapError(t(f"{id_b} 已经是最早的一次快照，没有更早的可对比",
                                 f"{id_b} is already the earliest snapshot; nothing earlier to compare with"))
        id_a = ids[pos + 1]
    else:
        if len(ids) < 2:
            raise LabsnapError(t("至少需要两次快照才能对比，先多跑一次实验",
                                 "need at least two snapshots to compare; run another experiment first"))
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
                    "name": t_section(section.name),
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
    print(t(f"[labsnap] 报告：{output.resolve()}", f"[labsnap] Report: {output.resolve()}"))
    if snap_b:
        print(t(f"          对比  {snap_a.run.id} → {snap_b.run.id}", f"          compare  {snap_a.run.id} → {snap_b.run.id}"))
    else:
        print(t(f"          单次  {snap_a.run.id}", f"          single   {snap_a.run.id}"))
    print(t("          用浏览器打开即可；单文件、无外链，断网也能看。",
            "          Open in any browser; single file, no external assets, works offline."))
    return 0


# --------------------------------------------------------------------------- export


def cmd_export(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)
    run_id = store.resolve_run_id(root, cfg.store_dir, args.run_id)
    snap = store.load_snapshot(root, cfg.store_dir, run_id)

    output = Path(args.output) if args.output else Path(f"labsnap-{run_id.split('-')[0]}-{run_id[-6:]}.json")
    write_export(snap, root, output)

    print(t(f"[labsnap] 导出：{output.resolve()}", f"[labsnap] Exported: {output.resolve()}"))
    print(f"          run   {run_id}")
    print(t("          已强制脱敏（主机名 / 用户名 / 绝对路径）；不含 stdout 日志。",
            "          Redacted (hostname / username / absolute paths); excludes stdout logs."))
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
    print(t(f"\n结论：{report.verdict}", f"\nVerdict: {report.verdict}"))

    if report.has_failure:
        print(t("      有 fail 项：这次记录无法忠实还原，直接重跑会得到不可比的结果。",
                "      has fail items: this run cannot be faithfully reproduced; rerunning directly yields non-comparable results."))
        return 1
    if report.warnings:
        print(t(f"      有 {report.warnings} 项偏差提醒，重放结果只能当参考。",
                f"      {report.warnings} warning(s): treat replay results as approximate."))
    return 0


def vars_list(checks: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"level": c.level, "name": c.name, "detail": c.detail, "hint": c.hint} for c in checks]


# --------------------------------------------------------------------------- agg


def cmd_agg(args: argparse.Namespace) -> int:
    root = find_project_root()
    cfg = load_config(root)

    if args.runs and args.last:
        raise LabsnapError(t("快照 id 和 --last 只能给一种", "pass either snapshot ids or --last, not both"))
    if args.last and args.last < 1:
        raise LabsnapError(t("--last 至少为 1", "--last must be at least 1"))
    if args.md and args.csv:
        raise LabsnapError(t("--md 和 --csv 只能给一种", "pass either --md or --csv, not both"))

    ids = list(args.runs or [])
    if args.last:
        ids = store.list_run_ids(root, cfg.store_dir)[: args.last]
    if not ids:
        raise LabsnapError(
            t("要聚合哪些快照？给出 id，或用 --last N 取最近 N 个。例：labsnap agg --last 3",
              "which snapshots to aggregate? Pass ids or --last N. Example: labsnap agg --last 3")
        )

    resolved = [store.resolve_run_id(root, cfg.store_dir, ref) for ref in ids]
    snaps = [store.load_snapshot(root, cfg.store_dir, run_id) for run_id in resolved]

    not_success = [s.run.id for s in snaps if s.run.status != "success"]
    if not_success:
        print(
            t(f"[labsnap] 注意：{len(not_success)} 个快照状态不是 success（{', '.join(not_success[:2])}…），它们的指标也被算进去了",
              f"[labsnap] note: {len(not_success)} snapshot(s) are not status=success ({', '.join(not_success[:2])}...); their metrics are included"),
            file=sys.stderr,
        )

    all_rows = aggregate(snaps)
    rows = all_rows
    if args.tag:
        rows = filter_rows(all_rows, args.tag)
        if not rows:
            preview = t("、", ", ").join(row.key for row in all_rows[:8]) or t("（没有任何数值指标）", "(no numeric metrics)")
            raise LabsnapError(
                t(f"没有指标匹配 --tag {' / '.join(args.tag)}。这些快照里有：{preview}",
                  f"no metrics match --tag {' / '.join(args.tag)}. Available in these snapshots: {preview}")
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
        raise LabsnapError(t(f"{args.path} 下没有 {EVENTS_GLOB} 文件", f"no {EVENTS_GLOB} files under {args.path}"))

    points: list[ScalarPoint] = []
    for path in files:
        try:
            points.extend(iter_scalars(path))
        except TfEventError as exc:
            raise LabsnapError(t(f"{path} 解析失败：{exc}", f"failed to parse {path}: {exc}")) from exc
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

    print(t(f"读取 {len(files)} 个 event 文件，{len(points)} 个标量点：",
            f"Read {len(files)} event file(s), {len(points)} scalar point(s):"))
    for path in files:
        print(f"  {path}")

    tags = summarize(points)
    if not tags:
        print(t("\n没有标量数据（文件里可能只有直方图/图像，或 tag 过滤后为空）。",
                "\nNo scalar data (files may contain only histograms/images, or --tag filtered everything out)."))
        return 0

    headers = [t("标签", "tag"), t("点数", "points"), t("最后step", "last_step"),
               t("最后值", "last"), t("最小", "min"), t("最大", "max")]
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
    failed = has_failure(findings)
    warned = sum(1 for f in findings if f.level == "warn")

    if args.json:
        # 供脚本/CI 消费：has_failure 直接对应退出码（1），warnings 需要人工判断是否处理
        print(json.dumps({
            "root": str(root),
            "has_failure": failed,
            "warnings": warned,
            "findings": [
                {"level": f.level, "name": f.name, "detail": f.detail, "hint": f.hint}
                for f in findings
            ],
        }, ensure_ascii=False, indent=2))
        return 1 if failed else 0

    print(f"[labsnap] doctor  ({root})\n")
    for finding in findings:
        print(f"  [{finding.level}]  {finding.name}  {finding.detail}")
        if finding.hint and finding.level != "ok":
            print(f"           → {finding.hint}")

    print()
    if failed:
        print(t("结论：有 fail 项，先修掉再用 —— 尤其注意泄漏类问题。",
                "Verdict: FAIL items found — fix them before using (especially leak risks)."))
        return 1
    if warned:
        print(t(f"结论：{warned} 项警告，不阻塞使用，但建议处理。",
                f"Verdict: {warned} warning(s) — non-blocking, but worth fixing."))
        return 0
    print(t("结论：全部通过。", "Verdict: all checks passed."))
    return 0


# --------------------------------------------------------------------------- 参数树


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="labsnap",
        description=t("把一次实验的完整上下文冻结成可 diff、可复现的快照。零服务端，零依赖。",
                      "Freeze a run's full context into a diffable, reproducible snapshot. No server, zero dependencies."),
    )
    parser.add_argument("--version", action="version", version=f"labsnap {__version__}")
    sub = parser.add_subparsers(dest="command", metavar=t("<命令>", "<command>"))

    p_init = sub.add_parser("init", help=t("在当前目录生成 labsnap.toml", "generate labsnap.toml in the current directory"))
    p_init.add_argument("--force", action="store_true", help=t("覆盖已存在的配置", "overwrite an existing config"))
    p_init.set_defaults(handler=cmd_init)

    p_run = sub.add_parser("run", help=t("包装执行一条命令并记录快照", "run a command and record a snapshot"))
    p_run.add_argument("--note", default="", help=t("给这次实验加一句备注", "add a note to this run"))
    p_run.add_argument("--no-capture", action="store_true", help=t("不落盘日志（输出直通终端）", "do not write a log file (stream straight to terminal)"))
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help=t("-- 之后是要执行的命令", "command to run, after --"))
    p_run.set_defaults(handler=cmd_run)

    p_ls = sub.add_parser("ls", help=t("列出所有快照", "list snapshots"))
    p_ls.add_argument("--limit", type=int, default=20, help=t("最多显示几条（默认 20）", "max rows to show (default: 20)"))
    p_ls.add_argument("--json", action="store_true", help=t("机器可读输出", "machine-readable JSON output"))
    p_ls.set_defaults(handler=cmd_ls)

    p_show = sub.add_parser("show", help=t("查看某个快照的详情（支持 latest 和 id 前缀）", "show snapshot details (supports latest and id prefixes)"))
    p_show.add_argument("run_id", help=t("完整 id、唯一前缀，或 latest", "full id, unique prefix, or latest"))
    p_show.add_argument("--json", action="store_true", help=t("输出原始 JSON", "print raw JSON"))
    p_show.set_defaults(handler=cmd_show)

    p_diff = sub.add_parser(
        "diff",
        help=t("对比两次快照（默认对比最近两次）", "diff two snapshots (defaults to the latest two)"),
        description=t("A=旧、B=新。无参数比最近两次；给一个参数则与它前一次比。",
                      "A=older, B=newer. No args: latest two; one arg: compare it with the one before it."),
    )
    p_diff.add_argument("a", nargs="?", help=t("快照 A（旧）/ 或唯一给定的那次", "snapshot A (older) / or the single given snapshot"))
    p_diff.add_argument("b", nargs="?", help=t("快照 B（新）", "snapshot B (newer)"))
    p_diff.add_argument("--json", action="store_true", help=t("机器可读输出", "machine-readable JSON output"))
    p_diff.add_argument(
        "--only",
        default="",
        help=t("只比这几节，逗号分隔（执行,代码,配置,指标,环境,硬件；英文别名 exec/code/config/metrics/env/hardware）",
               "only compare these sections, comma-separated (exec,code,config,metrics,env,hardware)"),
    )
    p_diff.set_defaults(handler=cmd_diff)

    p_doctor = sub.add_parser(
        "doctor",
        help=t("自检：配置、忽略规则、脱敏、敏感变量、中断残留、commit 锚点",
               "self-check: config, gitignore, redaction, sensitive vars, orphan runs, commit anchors"),
        description=t("只读检查，不改任何文件。有 fail 项返回码为 1。",
                      "Read-only checks; never modifies files. Exit code 1 if any check fails."),
    )
    p_doctor.add_argument("--json", action="store_true",
                          help=t("机器可读输出（含 findings / has_failure / warnings）",
                                 "machine-readable JSON output (findings / has_failure / warnings)"))
    p_doctor.set_defaults(handler=cmd_doctor)

    p_verify = sub.add_parser(
        "verify",
        help=t("检查一条快照现在还能不能忠实重放（只读，不跑训练）",
               "check whether a snapshot can still be faithfully replayed (read-only, runs nothing)"),
        description=t("检查 commit 可达性、工作区是否干净、命令可执行、Python/包版本/GPU 是否一致。不可重放返回码为 1。",
                      "Checks commit reachability, clean worktree, executable, Python/package/GPU match. Exit code 1 if not replayable."),
    )
    p_verify.add_argument("run_id", nargs="?", default="latest", help=t("默认 latest", "default: latest"))
    p_verify.add_argument("--json", action="store_true", help=t("机器可读输出", "machine-readable JSON output"))
    p_verify.set_defaults(handler=cmd_verify)

    p_export = sub.add_parser(
        "export",
        help=t("导出一份脱敏后的快照 JSON，可发给别人", "export a redacted snapshot JSON you can share"),
        description=t("强制脱敏（不看 [store] redact 配置），不含 stdout 日志。",
                      "Always redacts (ignores [store] redact config) and excludes stdout logs."),
    )
    p_export.add_argument("run_id", nargs="?", default="latest", help=t("默认 latest", "default: latest"))
    p_export.add_argument("-o", "--output", default="", help=t("输出文件（默认 labsnap-<日期>-<id>.json）", "output file (default: labsnap-<date>-<id>.json)"))
    p_export.set_defaults(handler=cmd_export)

    p_report = sub.add_parser(
        "report",
        help=t("生成单文件 HTML 报告（可单次，也可两次对比）", "render a single-file HTML report (single run or comparison)"),
        description=t("无参数取最近一次；给两个参数则出对比报告。",
                      "No args: latest run; two args: comparison report."),
    )
    p_report.add_argument("a", nargs="?", help=t("快照 A / 单次报告的那次", "snapshot A / the single run"))
    p_report.add_argument("b", nargs="?", help=t("快照 B（给了就出对比报告）", "snapshot B (makes it a comparison report)"))
    p_report.add_argument("-o", "--output", default="report.html", help=t("输出文件（默认 report.html）", "output file (default: report.html)"))
    p_report.set_defaults(handler=cmd_report)

    p_rerun = sub.add_parser(
        "rerun",
        help=t("重跑某次快照的命令，并比对指标是否一致", "rerun a snapshot's command and compare metrics"),
        description=t("先做可重放性检查（verify），有 fail 项默认拒绝；重跑会生成一条新快照。",
                      "Runs verify first (refuses on fail unless --force); always creates a new snapshot."),
    )
    p_rerun.add_argument("run_id", nargs="?", default="latest", help=t("默认 latest", "default: latest"))
    p_rerun.add_argument("--force", action="store_true", help=t("verify 有 fail 项也照样重跑", "rerun even if verify has fail items"))
    p_rerun.add_argument("--dry-run", action="store_true", help=t("只打印将执行的命令，不真跑", "print the command without running it"))
    p_rerun.add_argument("--tol", type=float, default=0.0, help=t("数值指标允许的绝对误差（默认 0=完全一致）", "allowed absolute tolerance for numeric metrics (default: 0 = exact)"))
    p_rerun.add_argument("--note", default="", help=t("给重跑生成的快照加备注", "note to attach to the rerun snapshot"))
    p_rerun.set_defaults(handler=cmd_rerun)

    p_prune = sub.add_parser(
        "prune",
        help=t("列出/删除停在 running 的孤儿快照（默认 dry-run，--force 才删）",
               "list/delete orphaned running snapshots (dry-run by default; --force deletes)"),
        description=t("只动 .labsnap 下直接一层的 run 目录；默认不删除任何东西。"
                      "进程仍在运行的快照一律不删（--force 也不删）。",
                      "Only touches direct run subdirectories of .labsnap; deletes nothing by default. "
                      "Snapshots with a live process are never deleted, even with --force."),
    )
    p_prune.add_argument("--force", action="store_true", help=t("真正删除（默认只列出）", "actually delete (default is list only)"))
    p_prune.add_argument("--older-than", type=float, default=60.0,
                         help=t("只对没有 pid 记录的旧快照生效：开始超过 N 分钟才处理（默认 60）",
                                "only applies to pre-v0.12 snapshots without a pid: consider running snapshots older than N minutes (default: 60)"))
    p_prune.set_defaults(handler=cmd_prune)

    p_agg = sub.add_parser(
        "agg",
        help=t("把多个快照的指标聚合为 mean ± std 表（--md / --csv）", "aggregate metrics across snapshots as mean +/- std (--md / --csv)"),
        description=t("不写 id 时需用 --last N。std 为样本标准差（n-1）；n<2 时显示 '-'；每个指标用实际出现的 n。",
                      "Pass ids or --last N. std uses n-1 (sample stdev); '-' when n<2; per-metric n."),
    )
    p_agg.add_argument("runs", nargs="*", help=t("快照 id（完整 id / 唯一前缀 / latest）", "snapshot ids (full id / unique prefix / latest)"))
    p_agg.add_argument("--last", type=int, default=0, help=t("取最近 N 个快照", "take the latest N snapshots"))
    p_agg.add_argument("--md", action="store_true", help=t("输出 Markdown 表", "output a Markdown table"))
    p_agg.add_argument("--csv", action="store_true", help=t("输出 CSV", "output CSV"))
    p_agg.add_argument(
        "--tag", action="append", default=[], metavar="SUBSTR",
        help=t("只聚合名字包含该子串的指标（不区分大小写；可重复，多个是 OR）",
               "only aggregate metrics containing this substring (case-insensitive; repeatable, OR semantics)"),
    )
    p_agg.set_defaults(handler=cmd_agg)

    p_tb = sub.add_parser(
        "tb",
        help=t("读 TensorBoard 的 events.out.tfevents 文件（纯标准库，不装 tensorboard）",
               "read TensorBoard events.out.tfevents scalars (pure stdlib, no tensorboard install)"),
        description=t("path 可以是单个 event 文件，或目录（递归找 events.out.tfevents*）。只解析标量。",
                      "path is an event file or a directory (searched recursively for events.out.tfevents*). Scalars only."),
    )
    p_tb.add_argument("path", help=t("event 文件或目录", "event file or directory"))
    p_tb.add_argument("--tag", default="", help=t("只显示 tag 名包含该子串的标量", "only show scalars whose tag contains this substring"))
    p_tb.add_argument("--json", action="store_true", help=t("机器可读输出（全部点）", "machine-readable JSON output (all points)"))
    p_tb.set_defaults(handler=cmd_tb)

    # 顶层和所有子命令都挂 --lang：labsnap --lang en run ... 和 labsnap run --lang en ... 都能用
    lang_help = t("输出语言（默认中文；也可用环境变量 LABSNAP_LANG=en）",
                  "output language (default: zh; or set env LABSNAP_LANG=en)")
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default=None, help=lang_help)
    for child in (p_init, p_run, p_ls, p_show, p_diff, p_doctor, p_verify,
                  p_export, p_report, p_rerun, p_prune, p_agg, p_tb):
        child.add_argument("--lang", choices=SUPPORTED_LANGS, default=None, help=lang_help)

    return parser


def _prescan_lang(raw_argv: Sequence[str]) -> str:
    """在 argparse 之前找到 --lang，让 --help 和帮助报错也能按目标语言输出。

    遇到独立的 `--` 就停：`labsnap run -- python train.py --lang en` 里的 `--lang`
    属于子进程，不能抢。
    """
    for i, token in enumerate(raw_argv):
        if token == "--":
            break
        if token == "--lang" and i + 1 < len(raw_argv):
            return normalize_lang(raw_argv[i + 1])
        if token.startswith("--lang="):
            return normalize_lang(token.split("=", 1)[1])
    return resolve_lang(None)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    set_lang(_prescan_lang(raw_argv))
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if getattr(args, "lang", None):
        set_lang(args.lang)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        return int(handler(args) or 0)
    except LabsnapError as exc:
        print(t(f"[labsnap] 错误：{exc}", f"[labsnap] error: {exc}"), file=sys.stderr)
        return 2
    except store.SnapshotNotFound as exc:
        print(t(f"[labsnap] 找不到：{exc}", f"[labsnap] not found: {exc}"), file=sys.stderr)
        return 2
    except store.AmbiguousRunId as exc:
        print(t(f"[labsnap] id 有歧义：{exc}", f"[labsnap] ambiguous id: {exc}"), file=sys.stderr)
        return 2
    except SnapshotTypeError as exc:
        print(t(f"[labsnap] 快照损坏：{exc}\n用 labsnap ls 查看（损坏的会标为 broken）。",
                f"[labsnap] corrupt snapshot: {exc}\nUse `labsnap ls` (corrupt ones are marked broken)."),
              file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(t(f"[labsnap] 命令不存在：{exc}", f"[labsnap] command not found: {exc}"), file=sys.stderr)
        return 127
    except KeyboardInterrupt:
        print(t("\n[labsnap] 已中断（快照保留为 running，可用 labsnap ls 查看）",
                "\n[labsnap] interrupted (snapshot kept as running; see `labsnap ls`)"), file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
