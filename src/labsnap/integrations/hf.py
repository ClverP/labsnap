"""HuggingFace Trainer 回调（可选集成）。

3 行接入，训练结束时把最终指标写进执行目录的 `metrics.json`，
`labsnap run -- python train.py` 之后 `show` / `diff` / `agg` 就有数了::

    from labsnap.integrations.hf import LabsnapCallback
    trainer.add_callback(LabsnapCallback())
    trainer.train()

关于记什么：
- 取 `trainer.state.log_history` 里**所有数值型标量**的**最后一次**值
  （`loss`、`grad_norm`、`train_loss`、`train_runtime`、`total_flos`、`eval_loss`…）。
- **忽略 `learning_rate`**：它是超参/调度值（输入），不是跑出来的测量结果，
  按 docs/design-notes.md 第 12 条的约定不进 metrics。
- `state.best_metric` 存在时记成 `best_metric`。
- 写文件失败（磁盘满、路径不可写）只告警到 stderr，**不让训练在最后一步崩掉**。

装在可选依赖里：`pip install labsnap[hf]`（需要 transformers；torch 通常你本来就有）。
"""

from __future__ import annotations

import numbers
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..metrics import write_metrics

# 没装 transformers 时基类降级为 object：模块仍可被 import，
# 单元测试因此不需要装 torch / transformers。
def _callback_base() -> type:
    try:
        from transformers import TrainerCallback
    except ImportError:
        return object
    return TrainerCallback if isinstance(TrainerCallback, type) else object


_Base: Any = _callback_base()

# log_history 里由框架自动记、但属于"输入"的键（见 design-notes 第 12 条）
IGNORED_KEYS = frozenset({"learning_rate"})


def _as_number(value: Any) -> int | float | None:
    """只收实数标量（排除 bool、字符串、张量、None），numpy 标量转成 Python 数字。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    return value if isinstance(value, int) else float(value)


def metrics_from_log_history(log_history: Any) -> dict[str, int | float]:
    """把 `state.log_history`（list[dict]）压成每个键的最后一次数值。"""
    out: dict[str, int | float] = {}
    if not isinstance(log_history, (list, tuple)):
        return out
    for entry in log_history:
        if not isinstance(entry, Mapping):
            continue
        for key, raw in entry.items():
            if not isinstance(key, str) or key in IGNORED_KEYS:
                continue
            number = _as_number(raw)
            if number is not None:
                out[key] = number
    return out


def metrics_from_state(state: Any) -> dict[str, int | float]:
    """从 Trainer 的 `state` 里提取最终指标（回调与测试共用）。"""
    metrics = metrics_from_log_history(getattr(state, "log_history", None))
    best = _as_number(getattr(state, "best_metric", None))
    if best is not None:
        metrics["best_metric"] = best
    return metrics


class LabsnapCallback(_Base):  # type: ignore[misc, valid-type]
    """训练结束时写 `metrics.json` 的 HF Trainer 回调。"""

    def __init__(self, path: str | Path = "metrics.json") -> None:
        try:
            super().__init__()
        except TypeError:  # 某些版本的基类 __init__ 需要参数
            pass
        self.path = Path(path)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        metrics = metrics_from_state(state)
        if not metrics:
            return control
        try:
            write_metrics(metrics, path=self.path)
        except (OSError, TypeError, ValueError) as exc:
            print(f"[labsnap] LabsnapCallback 写 {self.path} 失败（训练不受影响）：{exc}", file=sys.stderr)
        return control
