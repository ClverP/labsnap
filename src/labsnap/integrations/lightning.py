"""PyTorch Lightning 回调（可选集成）。

3 行接入，fit 结束时把 `trainer.callback_metrics` 里的数值写进执行目录的 `metrics.json`::

    from labsnap.integrations.lightning import LabsnapCallback
    trainer = L.Trainer(callbacks=[LabsnapCallback()])
    trainer.fit(model)

记什么：
- `trainer.callback_metrics` 里所有能转成实数的项（0 维张量会 `.item()`，字符串/字典跳过）。
- 外加 `global_step`。
- 不替用户过滤键：Lightning 的 `callback_metrics` 只包含你自己 `self.log()` 的东西，
  想记 lr 就自己决定记不记（和 HF 的 `log_history` 会自动带 `learning_rate` 不同）。

同时兼容 `lightning.pytorch`（2.x）和 `pytorch_lightning`（旧版）；都没装时基类降级为 object，
所以这个模块在零依赖环境里也能 import。
"""

from __future__ import annotations

import importlib
import numbers
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..metrics import write_metrics


def _callback_base() -> type:
    for module_name in ("lightning.pytorch", "pytorch_lightning"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        base = getattr(module, "Callback", None)
        if isinstance(base, type):
            return base
    return object


_Base: Any = _callback_base()


def _as_number(value: Any) -> int | float | None:
    """收实数标量；0 维张量 / numpy 标量先 .item()。高维张量 / 字符串 / 字典返回 None。"""
    if isinstance(value, bool):
        return None
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (int, float)):
        try:
            value = item()
        except (ValueError, RuntimeError):  # 非 0 维张量没有标量值
            return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    return value if isinstance(value, int) else float(value)


def metrics_from_trainer(trainer: Any) -> dict[str, int | float]:
    """从已训练完的 Lightning Trainer 里提取最终指标。"""
    raw = getattr(trainer, "callback_metrics", None)
    out: dict[str, int | float] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            number = _as_number(value)
            if number is not None:
                out[str(key)] = number
    step = getattr(trainer, "global_step", None)
    if isinstance(step, int) and not isinstance(step, bool):
        out.setdefault("global_step", step)
    return out


class LabsnapCallback(_Base):  # type: ignore[misc, valid-type]
    """fit 结束时写 `metrics.json` 的 Lightning Callback。"""

    def __init__(self, path: str | Path = "metrics.json") -> None:
        try:
            super().__init__()
        except TypeError:
            pass
        self.path = Path(path)

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        metrics = metrics_from_trainer(trainer)
        if not metrics:
            return
        try:
            write_metrics(metrics, path=self.path)
        except (OSError, TypeError, ValueError) as exc:
            print(f"[labsnap] LabsnapCallback 写 {self.path} 失败（训练不受影响）：{exc}", file=sys.stderr)
