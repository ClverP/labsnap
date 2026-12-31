"""多种子聚合：把一组 run 的指标压成 mean ± std 表。

设计决定（都可以在 docs 里追问）：
- **样本标准差用 n-1（ddof=1）**：这是一组实验的样本，不是总体。
- **n < 2 时标准差输出 `-`，不输出 0**。0 会让人误以为"完全稳定"，是撒谎。
- **某个指标不是每个 run 都有 → 用实际出现的 n**，并在表里如实写出 n，
  不偷偷把缺的当 0。
- **非数值指标不进表**（布尔、字符串看 `diff` 就行）。
- **统计只算数，不判断"稳不稳"**：多少方差算稳定是用户的实验问题，工具不替他下结论。
"""

from __future__ import annotations

import csv
import io
import statistics
from dataclasses import dataclass
from typing import Any, Sequence

from .diff import flatten
from .schema import Snapshot, effective_metrics


@dataclass
class AggRow:
    key: str
    n: int
    mean: float
    std: float | None  # n < 2 时为 None
    min: float
    max: float


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def aggregate(snaps: Sequence[Snapshot]) -> list[AggRow]:
    """同一指标跨快照聚合。保持指标首次出现的顺序，方便和 metrics.json 对照。"""
    values: dict[str, list[float]] = {}
    order: list[str] = []

    for snap in snaps:
        # metrics.json 优先、TensorBoard 标量的最后值补充：只用一种指标来源的人也能聚合
        for key, value in flatten(effective_metrics(snap)).items():
            if not _is_number(value):
                continue
            if key not in values:
                values[key] = []
                order.append(key)
            values[key].append(float(value))

    rows: list[AggRow] = []
    for key in order:
        xs = values[key]
        rows.append(
            AggRow(
                key=key,
                n=len(xs),
                mean=sum(xs) / len(xs),
                std=statistics.stdev(xs) if len(xs) >= 2 else None,
                min=min(xs),
                max=max(xs),
            )
        )
    return rows


def filter_rows(rows: Sequence[AggRow], needles: Sequence[str]) -> list[AggRow]:
    """按指标名子串过滤（不区分大小写，多个子串是 OR）。

    空 needles 返回原样。接入 TensorBoard 之后一个快照可能有几十个 tag，
    "只看 val/ 的" 是常见需求 —— 但工具不猜哪个重要，只提供过滤。
    """
    wanted = [n.lower() for n in needles if n]
    if not wanted:
        return list(rows)
    return [row for row in rows if any(w in row.key.lower() for w in wanted)]


def _num(x: float) -> str:
    return f"{x:.6g}"


def _std_text(row: AggRow) -> str:
    return "-" if row.std is None else _num(row.std)


def to_text(rows: Sequence[AggRow], ids: Sequence[str]) -> str:
    from .i18n import t

    lines = [t(f"聚合 {len(ids)} 个快照：", f"Aggregating {len(ids)} snapshots:")]
    lines += [f"  {run_id}" for run_id in ids]
    lines.append("")

    headers = [t("指标", "metric"), "n", t("均值", "mean"), t("标准差", "std"),
               t("最小", "min"), t("最大", "max")]
    table = [[r.key, str(r.n), _num(r.mean), _std_text(r), _num(r.min), _num(r.max)] for r in rows]
    widths = [max(len(headers[i]), *(len(row[i]) for row in table)) if table else len(headers[i])
              for i in range(len(headers))]
    widths[1] = max(widths[1], 1)
    lines.append("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    lines.append("  ".join("-" * w for w in widths))
    for row in table:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    if not rows:
        lines.append(t("（这些快照里没有数值指标）", "(no numeric metrics in these snapshots)"))
    return "\n".join(lines)


def to_markdown(rows: Sequence[AggRow]) -> str:
    out = ["| metric | n | mean | std | min | max |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r.key} | {r.n} | {_num(r.mean)} | {_std_text(r)} | {_num(r.min)} | {_num(r.max)} |")
    return "\n".join(out)


def to_csv(rows: Sequence[AggRow]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["metric", "n", "mean", "std", "min", "max"])
    for r in rows:
        writer.writerow([r.key, r.n, _num(r.mean), "" if r.std is None else _num(r.std), _num(r.min), _num(r.max)])
    return buf.getvalue().rstrip("\n")
