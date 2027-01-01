"""labsnap doctor：开跑前 / 出问题时的自检。

为什么需要它：labsnap 最大的风险不是跑不起来，而是**静默失效** ——
快照没被 gitignore（于是环境变量被提交进公开仓库）、脱敏被关掉、
白名单里混进了 TOKEN、或者一堆中断留下的 running 孤儿没人管。

doctor 就是把这类"没人会主动检查、但一出事就很贵"的问题摆到台面上。
每条结论分三级：ok / warn / fail。只读检查，不改任何文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import store
from .collect import _run, commit_status
from .i18n import t
from .config import Config
from .schema import Snapshot
from .tb import EVENTS_GLOB

# 环境变量白名单里出现这些字样就告警：大概率会把凭据写进快照
SENSITIVE_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "APIKEY", "API_KEY")

# 最近多少个快照参与 commit 锚点检查（全量扫在快照多时会慢）
COMMIT_CHECK_LIMIT = 20


@dataclass
class Finding:
    level: str  # ok | warn | fail
    name: str
    detail: str = ""
    hint: str = ""


def is_git_repo(root: Path) -> bool:
    rc, out = _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root)
    return rc == 0 and out == "true"


def store_is_ignored(root: Path, store_dir: str) -> bool:
    """快照目录有没有被 .gitignore 覆盖。

    优先问 git 本身（git check-ignore，唯一权威）；
    不是 git 仓库时退化为读 .gitignore 文本做匹配。
    """
    if is_git_repo(root):
        rc, _ = _run(["git", "check-ignore", "-q", f"{store_dir}/"], cwd=root)
        if rc in (0, 1):
            return rc == 0

    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return False
    lines = {
        line.strip()
        for line in gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
    }
    candidates = {store_dir, f"{store_dir}/", f"/{store_dir}", f"/{store_dir}/"}
    return bool(lines & candidates)


def _suspicious_env_vars(names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if any(marker in name.upper() for marker in SENSITIVE_MARKERS)
    ]


def _recent_snapshots(root: Path, store_dir: str) -> list[tuple[str, Snapshot]]:
    out: list[tuple[str, Snapshot]] = []
    for run_id in store.list_run_ids(root, store_dir)[:COMMIT_CHECK_LIMIT]:
        try:
            out.append((run_id, store.load_snapshot(root, store_dir, run_id)))
        except Exception:  # 损坏的快照由 ls 报，doctor 不重复
            continue
    return out


def tb_dirs_finding(root: Path, cfg: Config) -> Finding:
    """TensorBoard 采集目录是否存在、里面有没有 event 文件。

    只报 ok：不用 TensorBoard 的人目录不存在完全正常，这不是错误。
    但"配了 tb_dirs 却一个 event 都找不到"是常见困惑点，写清楚省得来回猜。
    """
    name = t("TensorBoard 目录", "TensorBoard dirs")
    if not cfg.tb_dirs:
        return Finding("ok", name, t("已关闭（[metrics] tb_dirs = []）", "disabled ([metrics] tb_dirs = [])"))
    parts: list[str] = []
    total = 0
    for entry in cfg.tb_dirs:
        base = Path(entry)
        if not base.is_absolute():
            base = Path(root) / base
        if not base.is_dir():
            parts.append(t(f"{entry}/ 不存在", f"{entry}/ does not exist"))
            continue
        count = sum(1 for path in base.rglob(EVENTS_GLOB) if path.is_file())
        total += count
        parts.append(t(f"{entry}/ 有 {count} 个 event 文件", f"{entry}/ has {count} event file(s)"))
    hint = "" if total else t("用 TensorBoard 记录时会自动读；没用 TensorBoard 可忽略",
                              "read automatically when using TensorBoard; safe to ignore otherwise")
    return Finding("ok", name, t("；", "; ").join(parts), hint)


def run_checks(root: Path, cfg: Config) -> list[Finding]:
    findings: list[Finding] = []
    has_snapshots = bool(store.list_run_ids(root, cfg.store_dir))

    # 1. 配置文件
    if cfg.enabled:
        source_name = cfg.source.name if cfg.source is not None else "?"
        findings.append(Finding("ok", t("配置", "config"), t(f"找到 {source_name}", f"found {source_name}")))
    else:
        findings.append(Finding("warn", t("配置", "config"),
                                t("没有 labsnap.toml，全部用默认值", "no labsnap.toml, using defaults"),
                                "labsnap init"))

    # 2. 快照目录是否被 git 忽略（最重要的一条：防泄漏）
    if store_is_ignored(root, cfg.store_dir):
        findings.append(Finding("ok", t("忽略规则", "gitignore"),
                                t(f"{cfg.store_dir}/ 已被 .gitignore 忽略",
                                  f"{cfg.store_dir}/ is ignored by .gitignore")))
    else:
        level = "fail" if has_snapshots else "warn"
        findings.append(
            Finding(
                level,
                t("忽略规则", "gitignore"),
                t(f"{cfg.store_dir}/ 没有被 .gitignore 忽略，快照可能被提交进仓库",
                  f"{cfg.store_dir}/ is not ignored by .gitignore; snapshots could be committed"),
                t(f"在 .gitignore 里加一行：{cfg.store_dir}/",
                  f"add a line to .gitignore: {cfg.store_dir}/"),
            )
        )

    # 3. 脱敏
    if cfg.redact:
        findings.append(Finding("ok", t("脱敏", "redaction"), t("已开启", "enabled")))
    else:
        findings.append(
            Finding("warn", t("脱敏", "redaction"),
                    t("已关闭：主机名、用户名、家目录路径会原样写进快照",
                      "disabled: hostname, username, and home path are written as-is"),
                    "[store] redact = true")
        )

    # 4. 环境变量白名单里的敏感项
    suspicious = _suspicious_env_vars(cfg.env_whitelist)
    if suspicious:
        findings.append(
            Finding(
                "fail",
                t("环境变量白名单", "env allowlist"),
                t(f"包含疑似敏感变量：{', '.join(suspicious)}，它们的值会被写进快照",
                  f"suspicious variables listed: {', '.join(suspicious)}; their values get recorded"),
                t("从 [collect] env_whitelist 里删掉", "remove them from [collect] env_whitelist"),
            )
        )
    else:
        findings.append(Finding("ok", t("环境变量白名单", "env allowlist"),
                                t(f"{len(cfg.env_whitelist)} 项，无敏感词",
                                  f"{len(cfg.env_whitelist)} item(s), none look sensitive")))

    # 5. git 仓库
    if not is_git_repo(root):
        findings.append(
            Finding("warn", t("git 仓库", "git repo"),
                    t("当前目录不是 git 仓库，代码版本无法追溯",
                      "not a git repository; code version cannot be traced"),
                    "git init")
        )
    else:
        findings.append(Finding("ok", t("git 仓库", "git repo"), t("存在", "present")))

    # 6. TensorBoard 采集目录（只报信息，不影响结论）
    findings.append(tb_dirs_finding(root, cfg))

    # 7. 未提交改动 / 中断残留 / commit 锚点
    recent = _recent_snapshots(root, cfg.store_dir)
    if not recent:
        findings.append(Finding("ok", t("快照", "snapshots"),
                                t("还没有快照，先跑一次 labsnap run",
                                  "no snapshots yet; run `labsnap run` first")))
        return findings

    total_n = len(store.list_run_ids(root, cfg.store_dir))
    findings.append(Finding("ok", t("快照", "snapshots"), t(f"共 {total_n} 个", f"{total_n} total")))

    running = [(run_id, snap) for run_id, snap in recent if snap.run.status == "running"]
    # pid 还活着的是"正在进行"，不是残留 —— doctor 要把这两种情况分开说
    alive_ids = {rid for rid, snap in running
                 if snap.run.pid and store.recorded_process_alive(snap.run.pid, snap.run.started_at)}
    if alive_ids:
        alive_runs = [(rid, snap.run.pid) for rid, snap in running if rid in alive_ids]
        preview = t("、", ", ").join(f"{rid} (pid {pid})" for rid, pid in alive_runs[:3])
        preview += t("…", "...") if len(alive_runs) > 3 else ""
        findings.append(
            Finding("ok", t("进行中", "in progress"),
                    t(f"{len(alive_runs)} 个实验正在运行：{preview}",
                      f"{len(alive_runs)} experiment(s) currently running: {preview}"))
        )
    dead_running = [rid for rid, _snap in running if rid not in alive_ids]
    if dead_running:
        preview = t("、", ", ").join(dead_running[:3]) + (t("…", "...") if len(dead_running) > 3 else "")
        findings.append(
            Finding(
                "warn",
                t("中断残留", "orphan runs"),
                t(f"{len(dead_running)} 个快照停在 running（可能是被中断或崩溃的实验）：{preview}",
                  f"{len(dead_running)} snapshot(s) still marked running (interrupted or crashed?): {preview}"),
                t("用 labsnap prune 清理（默认 dry-run，--force 删除；pid 还活着的会被跳过）",
                  "clean with `labsnap prune` (dry-run by default, --force deletes; snapshots with a live process are skipped)"),
            )
        )
    else:
        findings.append(Finding("ok", t("中断残留", "orphan runs"), t("无", "none")))

    bad_commits: list[tuple[str, str]] = []
    for run_id, snap in recent:
        if not snap.git.commit:
            continue
        status = commit_status(root, snap.git.commit)
        if status in ("unreachable", "missing"):
            bad_commits.append((run_id, status))
    if bad_commits:
        findings.append(
            Finding(
                "warn",
                t("commit 锚点", "commit anchor"),
                t(f"最近 {len(recent)} 个快照里有 {len(bad_commits)} 个的 commit 已不可追溯"
                  "（历史被重写，或来自其他分支）",
                  f"{len(bad_commits)} of the last {len(recent)} snapshot(s) reference unreachable commits "
                  "(rewritten history, or another branch)"),
                t("见 docs/design-notes.md 第 3 条", "see docs/design-notes.md entry 3"),
            )
        )
    else:
        findings.append(Finding("ok", t("commit 锚点", "commit anchor"),
                                t(f"最近 {len(recent)} 个快照均可追溯",
                                  f"all of the last {len(recent)} snapshot(s) are traceable")))

    return findings


def has_failure(findings: list[Finding]) -> bool:
    return any(f.level == "fail" for f in findings)
