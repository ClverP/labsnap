"""写 `metrics.json` 的唯一入口。

所有集成（HF Trainer 回调、Lightning 回调、以及用户自己的脚本）都走这个函数，
而不是各自 open().write()：

1. **原子写**：先写临时文件再 replace。训练跑完那一刻进程被杀，也不会留下半截 JSON。
2. **键排序 + 固定缩进**：两次运行的 `metrics.json` 逐字节可比，git diff 里只有真正变化的值。
3. **不静默转换类型**：张量、自定义对象直接报错（带键名），不偷偷 `str()` 成 "<Tensor ...>"。
   指标文件里出现 `"<Tensor ...>"` 比没有这个键更糟 —— 后面 diff / agg 都会拿它当数据。

约定仍是 README 里那条：只放**跑完才知道的测量结果**；seed、学习率这类输入别进来
（见 docs/design-notes.md 第 12 条）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from . import store


def write_metrics(
    values: Mapping[str, Any] | None = None,
    /,
    *,
    path: str | Path = "metrics.json",
    **kwargs: Any,
) -> Path:
    """把指标写成 JSON 文件（默认执行目录下的 metrics.json）。

    两种写法等价，也可以混用（关键字优先）::

        write_metrics({"val_acc": 0.91})
        write_metrics(val_acc=0.91, final_loss=0.12)

    相对路径按**当前工作目录**解析 —— 和 `labsnap run` 读 metrics.json 的位置一致。
    """
    data: dict[str, Any] = {}
    if values is not None:
        if not isinstance(values, Mapping):
            raise TypeError("write_metrics 的第一个参数必须是映射（dict）")
        data.update(dict(values))
    data.update(kwargs)
    if not data:
        raise ValueError("write_metrics: 没有可写入的指标")

    try:
        text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    except TypeError as exc:
        raise TypeError(
            f"write_metrics: 指标里有不能序列化为 JSON 的值（张量请先 .item()）: {exc}"
        ) from exc

    return store.atomic_write_text(Path(path), text + "\n")
