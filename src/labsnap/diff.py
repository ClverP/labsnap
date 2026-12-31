"""两次快照的差异计算。

设计原则：
- **只报事实，不判好坏。** 这里产出"变了多少"，不产出"变好还是变坏"。
  工具不知道 `val_loss` 上升是坏事还是 `val_acc` 上升是好事，猜错一次就失去信任。
- 不引第三方 diff 库。结构化数据（嵌套 dict）的差异逻辑很浅，
  用 40 行扁平淡化就够，引库反而是负担。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .i18n import get_lang, t
from .schema import Snapshot, effective_metrics

# `diff --only` 接受中文节名、英文节名和英文别名
SECTION_NAMES = ("执行", "代码", "配置", "指标", "环境", "硬件")
SECTION_ALIASES = {
    "exec": "执行",
    "execution": "执行",
    "code": "代码",
    "config": "配置",
    "metrics": "指标",
    "env": "环境",
    "environment": "环境",
    "hardware": "硬件",
}


def filter_sections(sections: list["Section"], wanted: Sequence[str]) -> list["Section"]:
    """按 `--only` 过滤节。未知名字抛 ValueError（由 CLI 转成可读提示）。"""
    keep: list[str] = []
    unknown: list[str] = []
    for raw in wanted:
        name = SECTION_ALIASES.get(raw.strip().lower(), raw.strip())
        if name in SECTION_NAMES:
            keep.append(name)
        else:
            unknown.append(raw)
    if unknown:
        raise ValueError(
            t(
                f"不认识的节：{', '.join(unknown)}。可选：{', '.join(SECTION_NAMES)}"
                f"（英文别名：{', '.join(SECTION_ALIASES)}）",
                f"unknown section(s): {', '.join(unknown)}. "
                f"Available: {', '.join(SECTION_ALIASES)}",
            )
        )
    # 保持固定节序，而不是用户输入顺序 —— 输出稳定，便于 diff 两次结果
    return [section for section in sections if section.name in keep]


@dataclass
class Change:
    key: str
    a: Any = None
    b: Any = None
    kind: str = "changed"  # added | removed | changed
    numeric: bool = False
    delta: float | None = None
    pct: float | None = None


@dataclass
class Section:
    name: str
    changes: list[Change] = field(default_factory=list)
    same: int = 0

    @property
    def empty(self) -> bool:
        return not self.changes


@dataclass
class DiffResult:
    a_id: str
    b_id: str
    sections: list[Section] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_changes(self) -> int:
        return sum(len(s.changes) for s in self.sections)

    @property
    def total_same(self) -> int:
        return sum(s.same for s in self.sections)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """把嵌套 dict 摊平成 'a.b.c' -> value。list 不展开（整体比较）。"""
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(flatten(value, path))
            else:
                out[path] = value
    elif prefix:
        out[prefix] = data
    return out


def diff_mapping(a: Any, b: Any) -> tuple[list[Change], int]:
    """比较两个（可能嵌套的）映射，返回 (差异列表, 相同项数)。"""
    flat_a, flat_b = flatten(a), flatten(b)
    changes: list[Change] = []
    same = 0

    for key in sorted(set(flat_a) | set(flat_b)):
        in_a, in_b = key in flat_a, key in flat_b
        if in_a and not in_b:
            changes.append(Change(key, flat_a[key], None, "removed"))
            continue
        if in_b and not in_a:
            changes.append(Change(key, None, flat_b[key], "added"))
            continue

        value_a, value_b = flat_a[key], flat_b[key]
        if value_a == value_b:
            same += 1
            continue

        if _is_number(value_a) and _is_number(value_b):
            delta = value_b - value_a
            pct = (delta / value_a * 100.0) if value_a else None
            changes.append(Change(key, value_a, value_b, "changed", True, delta, pct))
        else:
            changes.append(Change(key, value_a, value_b, "changed"))

    return changes, same


def _section(name: str, a: Any, b: Any) -> Section:
    changes, same = diff_mapping(a, b)
    return Section(name, changes, same)


def diff_snapshots(a: Snapshot, b: Snapshot) -> DiffResult:
    """按"人关心"的顺序分节对比。顺序：执行 → 代码 → 配置 → 指标 → 环境 → 硬件。"""
    result = DiffResult(a_id=a.run.id, b_id=b.run.id)

    result.sections.append(
        _section(
            "执行",
            {
                "command": " ".join(a.run.command),
                "status": a.run.status,
                "exit_code": a.run.exit_code,
                "duration_s": a.run.duration_s,
                "note": a.run.note,
            },
            {
                "command": " ".join(b.run.command),
                "status": b.run.status,
                "exit_code": b.run.exit_code,
                "duration_s": b.run.duration_s,
                "note": b.run.note,
            },
        )
    )

    result.sections.append(
        _section(
            "代码",
            {
                "commit": a.git.commit_short,
                "branch": a.git.branch,
                "dirty": a.git.dirty,
                "changed_files": a.git.changed_files,
                "diff_sha256": a.git.diff_sha256,
            },
            {
                "commit": b.git.commit_short,
                "branch": b.git.branch,
                "dirty": b.git.dirty,
                "changed_files": b.git.changed_files,
                "diff_sha256": b.git.diff_sha256,
            },
        )
    )

    result.sections.append(_section("配置", a.config.data, b.config.data))
    # metrics.json 与 TensorBoard 标量合并后比（metrics.json 优先）。用户只写了一种也能比。
    result.sections.append(_section("指标", effective_metrics(a), effective_metrics(b)))

    env_a = {"python": a.env.python, **{f"packages.{k}": v for k, v in a.env.packages.items()}}
    env_b = {"python": b.env.python, **{f"packages.{k}": v for k, v in b.env.packages.items()}}
    result.sections.append(_section("环境", env_a, env_b))

    result.sections.append(
        _section(
            "硬件",
            {
                "gpu": [g.get("name") for g in a.hardware.gpus],
                "cpu_count": a.hardware.cpu_count,
                "ram_gb": a.hardware.ram_gb,
            },
            {
                "gpu": [g.get("name") for g in b.hardware.gpus],
                "cpu_count": b.hardware.cpu_count,
                "ram_gb": b.hardware.ram_gb,
            },
        )
    )

    return result


def format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) if value else "-"
    return str(value)


def format_change(change: Change) -> str:
    """一行文本：`key   a 变 b   (+0.0011, +0.12%)`。"""
    if change.kind == "added":
        return f"{format_value(change.b)}  {t('(新增)', '(added)')}"
    if change.kind == "removed":
        return f"{format_value(change.a)}  {t('(已移除)', '(removed)')}"

    arrow = " 变 " if get_lang() == "zh" else " -> "
    text = f"{format_value(change.a)}{arrow}{format_value(change.b)}"
    if change.numeric and change.delta is not None:
        sign = "+" if change.delta >= 0 else ""
        text += f"   ({sign}{change.delta:g}"
        if change.pct is not None:
            text += f", {sign}{change.pct:.2f}%"
        text += ")"
    return text
