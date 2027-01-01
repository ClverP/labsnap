"""labsnap —— 单卡实验的可复现快照工具。

一条命令冻结一次实验的完整上下文（代码、环境、配置、硬件、命令、指标、日志），
存成可直接读、可 diff、可进 git 的 JSON 快照。零服务端、零运行时依赖。
"""

__version__ = "0.11.1"

from .metrics import write_metrics  # noqa: E402

__all__ = ["__version__", "write_metrics"]
