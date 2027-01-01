"""快照的数据模型。

三条设计原则（README 和面试都会问，先写死在代码里）：

1. **纯标准库 dataclass**，不用 pydantic。少一个会破坏兼容的依赖，
   也让 `pip install labsnap` 真的零依赖。
2. **每个快照都带 schema_version**。读取方必须显式判断版本，
   不允许"默认能读"。这是向后兼容的底线。
3. **字段只增不改**。要改名必须同时升 schema_version 并提供迁移函数。
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from typing import Any

# 快照格式版本。任何破坏性变更必须 +1，并在 MIGRATIONS 里登记。
SCHEMA_VERSION = 1


class SnapshotTypeError(TypeError):
    """快照已知字段的结构类型不对。

    与"宽容读"不冲突：宽容的是**未知字段**（前向兼容），严格的是**已知字段的结构**
    —— metrics.data 变成 list 这类损坏如果继续宽容，会在 show/diff/report 深处
    以 AttributeError 的形式爆炸，或者 run 被静默吞成空对象（还挂着 running 孤儿）。
    """


@dataclass
class GitInfo:
    """代码状态。dirty 时不记 diff 全文，只记哈希——避免仓库里塞大段 diff。"""

    is_repo: bool = False
    commit: str | None = None
    commit_short: str | None = None
    branch: str | None = None
    dirty: bool = False
    changed_files: int = 0
    untracked_count: int = 0
    diff_stat: str = ""
    diff_sha256: str | None = None


@dataclass
class EnvInfo:
    """运行环境。redact 打开时，主机名/用户名/绝对路径都会被替换掉。"""

    python: str = ""
    executable: str = ""
    platform: str = ""
    machine: str = ""
    hostname: str = ""
    user: str = ""
    packages: dict[str, str] = field(default_factory=dict)
    env_vars: dict[str, str] = field(default_factory=dict)


@dataclass
class HardwareInfo:
    cpu: str = ""
    cpu_count: int = 0
    ram_gb: float = 0.0
    gpus: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunInfo:
    """一次执行。status 为 running 的快照说明进程没正常收尾（中断/崩溃）。"""

    id: str = ""
    command: list[str] = field(default_factory=list)
    cwd: str = ""
    started_at: str = ""
    ended_at: str = ""
    duration_s: float = 0.0
    exit_code: int | None = None
    status: str = "running"  # running | success | failed
    note: str = ""
    pid: int | None = None  # labsnap 包装进程的 pid；running 快照用它判断"是否真的还在跑"


@dataclass
class ConfigInfo:
    """实验配置（labsnap.toml 的内容 + 指纹）。"""

    source: str | None = None
    sha256: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricsInfo:
    """指标。约定：训练脚本把最终指标写成 cwd 下的 metrics.json。"""

    source: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class TbInfo:
    """TensorBoard event 文件里读到的标量摘要（每个 tag 的统计，不存整条曲线）。

    与 MetricsInfo 分开存：metrics.json 是"作者有意写下的最终指标"，
    tb 是"训练框架顺手记的过程日志"。混成一坨就说不清来源，也会互相覆盖。
    files / skipped 都是相对执行目录的路径（脱敏后的），不存绝对路径。
    """

    files: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    scalars: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Snapshot:
    schema_version: int = SCHEMA_VERSION
    labsnap_version: str = ""
    run: RunInfo = field(default_factory=RunInfo)
    git: GitInfo = field(default_factory=GitInfo)
    env: EnvInfo = field(default_factory=EnvInfo)
    hardware: HardwareInfo = field(default_factory=HardwareInfo)
    config: ConfigInfo = field(default_factory=ConfigInfo)
    metrics: MetricsInfo = field(default_factory=MetricsInfo)
    tb: TbInfo = field(default_factory=TbInfo)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, strict: bool = False) -> "Snapshot":
        """从 JSON 还原。

        strict=False 时：版本不一致只告警不抛错，且忽略未来版本多出来的字段。
        这样 v0.1 写的快照，v0.3 还能读——兼容性靠宽容读取 + 严格写入。
        """
        if not isinstance(raw, dict):
            raise TypeError("snapshot 必须是 dict")

        version = raw.get("schema_version")
        if version != SCHEMA_VERSION:
            msg = f"快照 schema_version={version!r}，当前程序支持 {SCHEMA_VERSION}"
            if strict:
                raise ValueError(msg)
            import sys

            print(f"[labsnap] warning: {msg}（尽力读取）", file=sys.stderr)

        snap = cls(
            schema_version=version if isinstance(version, int) else SCHEMA_VERSION,
            labsnap_version=raw.get("labsnap_version", ""),
            run=_fill(RunInfo, raw.get("run")),
            git=_fill(GitInfo, raw.get("git")),
            env=_fill(EnvInfo, raw.get("env")),
            hardware=_fill(HardwareInfo, raw.get("hardware")),
            config=_fill(ConfigInfo, raw.get("config")),
            metrics=_fill(MetricsInfo, raw.get("metrics")),
            tb=_fill(TbInfo, raw.get("tb")),
        )
        _validate(snap)
        return snap


def _fill(cls: type, data: Any):
    """按 dataclass 已知字段过滤后构造。

    未知字段忽略（前向兼容）；字段缺失用默认值；但"字段存在却不是 dict"
    属于损坏，直接抛 SnapshotTypeError —— 静默吞成空对象会把损坏伪装成
    "running 孤儿"，比报错更危险。
    """
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise SnapshotTypeError(f"{cls.__name__} 应为 dict，实际为 {_type_name(data)}")
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def _type_name(value: Any) -> str:
    return type(value).__name__


def _validate(snap: Snapshot) -> None:
    """已知字段的结构校验：只查"容器类型 + 会导致崩溃/静默错乱"的字段。

    不做值域校验（status 是否合法枚举、duration 是否非负等）—— 那是写入方的
    责任；读取方只保证"后续代码不会因为这些类型炸掉"。问题一次性全部列出，
    不做 fail-fast，方便一次看清快照坏在哪。
    """
    problems: list[str] = []

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    run = snap.run
    expect(isinstance(run.command, list) and all(isinstance(c, str) for c in run.command),
           f"run.command 应为字符串列表（实际 {_type_name(run.command)}）")
    expect(isinstance(run.status, str),
           f"run.status 应为字符串（实际 {_type_name(run.status)}）")
    expect(run.exit_code is None or isinstance(run.exit_code, int),
           f"run.exit_code 应为 int 或 null（实际 {_type_name(run.exit_code)}）")
    expect(run.pid is None or isinstance(run.pid, int),
           f"run.pid 应为 int 或 null（实际 {_type_name(run.pid)}）")

    expect(isinstance(snap.env.packages, dict) and
           all(isinstance(k, str) and isinstance(v, str) for k, v in snap.env.packages.items()),
           f"env.packages 应为字符串字典（实际 {_type_name(snap.env.packages)}）")
    expect(isinstance(snap.env.env_vars, dict) and
           all(isinstance(k, str) and isinstance(v, str) for k, v in snap.env.env_vars.items()),
           f"env.env_vars 应为字符串字典（实际 {_type_name(snap.env.env_vars)}）")
    expect(isinstance(snap.hardware.gpus, list) and all(isinstance(g, dict) for g in snap.hardware.gpus),
           f"hardware.gpus 应为对象数组（实际 {_type_name(snap.hardware.gpus)}）")
    expect(isinstance(snap.config.data, dict),
           f"config.data 应为 dict（实际 {_type_name(snap.config.data)}）")
    expect(isinstance(snap.metrics.data, dict),
           f"metrics.data 应为 dict（实际 {_type_name(snap.metrics.data)}）")
    expect(isinstance(snap.tb.files, list) and all(isinstance(f, str) for f in snap.tb.files),
           f"tb.files 应为字符串数组（实际 {_type_name(snap.tb.files)}）")
    expect(isinstance(snap.tb.skipped, list) and all(isinstance(f, str) for f in snap.tb.skipped),
           f"tb.skipped 应为字符串数组（实际 {_type_name(snap.tb.skipped)}）")
    scalars = snap.tb.scalars
    expect(isinstance(scalars, dict) and all(isinstance(v, dict) for v in scalars.values()),
           f"tb.scalars 应为对象字典（实际 {_type_name(scalars)}）")

    if problems:
        raise SnapshotTypeError("快照结构损坏：" + "；".join(problems))


def effective_metrics(snap: "Snapshot") -> dict[str, Any]:
    """一次快照"实际可用的指标"：TensorBoard 标量的最后值打底，metrics.json 覆盖同名键。

    为什么合并而不是二选一：
    - 只用 metrics.json：用 HF Trainer / SummaryWriter 的人拿不到任何数字（他们不写这个文件）。
    - 只用 tb：手写 metrics.json 的人被忽略，而且过程日志里几十个 tag 会淹没最终指标。
    - 合并时 **metrics.json 优先**：作者显式写下的"最终指标"比日志里顺手记的值更可信。
    """
    merged: dict[str, Any] = {}
    for tag, entry in snap.tb.scalars.items():
        if isinstance(entry, dict) and "last_value" in entry:
            merged[tag] = entry["last_value"]
    merged.update(snap.metrics.data)
    return merged
