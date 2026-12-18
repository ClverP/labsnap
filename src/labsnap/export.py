"""把一次快照导出成"可以发给别人"的版本。

为什么单独做一层，而不是让人直接发 .labsnap/<id>/snapshot.json：

1. **导出必须强制脱敏。** 快照是给自己看的，里面可以有主机名、用户名、绝对路径；
   一旦发出去（导师、合作者、issue 里贴），这些就成了对方的负担也是你的泄漏。
   所以导出**不信任** [store] redact 配置：无论配置怎么设，导出时一律脱敏。
2. **日志不导出。** stdout.log 可能很长、可能带路径、可能带打印出来的 token。
   导出只保留结构化上下文 + 指标。
3. **产物仍是 Snapshot 形状**（schema_version 一致）。别人可以用 `labsnap show --json`
   的思路直接读，不需要学新格式。
"""

from __future__ import annotations

import copy
from pathlib import Path

from .collect import redact_path
from .schema import Snapshot


def build_export(snap: Snapshot, root: Path) -> Snapshot:
    """返回一份脱敏后的快照副本，不修改原对象。"""
    out = copy.deepcopy(snap)

    out.run.cwd = redact_path(out.run.cwd, root) if out.run.cwd else "<redacted>"
    out.env.hostname = "<host>"
    out.env.user = "<user>"
    # 解释器只留文件名：家目录替换后剩下的目录名没有复现价值，
    # 但会暴露工具链（比如 .workbuddy / .venv 的目录结构）。版本字段已经单独记了。
    out.env.executable = Path(out.env.executable).name if out.env.executable else ""
    out.env.env_vars = {
        key: redact_path(value, root) for key, value in out.env.env_vars.items()
    }
    # 配置里的路径同理（labsnap.toml 的值通常不含路径，但 store.dir 之类可能有）
    if out.config.source:
        out.config.source = Path(out.config.source).name
    return out


def write_export(snap: Snapshot, root: Path, output: Path) -> Path:
    """导出到文件。用原子写，避免导出到一半留下半截文件。"""
    from .store import atomic_write_json

    return atomic_write_json(output, build_export(snap, root).to_dict())
