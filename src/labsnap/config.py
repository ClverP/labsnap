"""labsnap.toml 的读取与生成。

配置故意做得很小：只有"要采集什么"和"指标从哪读"，不做实验参数管理
（那是你的训练脚本和 argparse 的事，labsnap 不抢）。
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAME = "labsnap.toml"
DEFAULT_STORE_DIR = ".labsnap"

# 默认关注的包：装了才记，没装跳过，不会报错。
DEFAULT_PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "scikit-learn",
    "tensorflow",
    "jax",
    "vllm",
    "lerobot",
]

# 默认采集的环境变量白名单。宁可少记，也不要泄露 token。
DEFAULT_ENV_WHITELIST = [
    "CUDA_VISIBLE_DEVICES",
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NCCL_DEBUG",
]

# 默认扫这些目录（相对执行目录）找 TensorBoard 的 event 文件。
# 只在"这次运行期间新写出来的"文件才读，旧实验留下的不管。换成 [] 关闭。
DEFAULT_TB_DIRS = ["runs", "logs"]


@dataclass
class Config:
    source: Path | None = None
    project_name: str = ""
    store_dir: str = DEFAULT_STORE_DIR
    redact: bool = True
    env_whitelist: list[str] = field(default_factory=lambda: list(DEFAULT_ENV_WHITELIST))
    packages: list[str] = field(default_factory=lambda: list(DEFAULT_PACKAGES))
    metrics_path: str = "metrics.json"
    tb_dirs: list[str] = field(default_factory=lambda: list(DEFAULT_TB_DIRS))
    note: str = ""

    @property
    def enabled(self) -> bool:
        return self.source is not None


def find_project_root(start: Path | None = None) -> Path:
    """向上找含 labsnap.toml 的目录；找不到就返回当前目录。

    这样在子目录里跑 `labsnap run` 也能定位到项目根，快照不会散落。
    """
    cur = Path(start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    return cur


def load_config(root: Path) -> Config:
    """读取配置。文件不存在时返回默认配置（并且 enabled=False），保证能直接跑。"""
    path = Path(root) / CONFIG_NAME
    if not path.is_file():
        return Config()

    with path.open("rb") as f:
        raw = tomllib.load(f)

    project = raw.get("project", {}) if isinstance(raw.get("project"), dict) else {}
    collect = raw.get("collect", {}) if isinstance(raw.get("collect"), dict) else {}
    metrics = raw.get("metrics", {}) if isinstance(raw.get("metrics"), dict) else {}
    store = raw.get("store", {}) if isinstance(raw.get("store"), dict) else {}

    return Config(
        source=path,
        project_name=str(project.get("name", "")),
        store_dir=str(store.get("dir", DEFAULT_STORE_DIR)) or DEFAULT_STORE_DIR,
        redact=bool(store.get("redact", True)),
        env_whitelist=list(collect.get("env_whitelist", DEFAULT_ENV_WHITELIST)),
        packages=list(collect.get("packages", DEFAULT_PACKAGES)),
        metrics_path=str(metrics.get("path", "metrics.json")),
        tb_dirs=[str(x) for x in metrics.get("tb_dirs", DEFAULT_TB_DIRS)],
        note=str(project.get("note", "")),
    )


_CONFIG_EN = '''# labsnap config — describes what to collect, not experiment hyperparameters.
# Delete this file and labsnap still works with defaults.

[project]
name = "{project_name}"
note = ""

[store]
# Snapshot directory (relative to project root). Ignored by .gitignore by default.
dir = ".labsnap"
# Redact hostname, username, and home path. Keep true unless you know what you are doing.
redact = true

[collect]
# Only these environment variables are recorded. Never add tokens here.
env_whitelist = ["CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NCCL_DEBUG"]
# Only record versions of packages that are installed.
packages = ["torch", "numpy", "transformers", "datasets", "accelerate", "peft", "scikit-learn"]

[metrics]
# Your training script writes final metrics here before exiting (relative to cwd).
path = "metrics.json"
# TensorBoard event directories written by your framework (HF Trainer / SummaryWriter).
# Scalars from files written during this run are read automatically. Set [] to disable.
tb_dirs = ["runs", "logs"]
'''


def render_default_config(project_name: str) -> str:
    """生成默认 labsnap.toml 的文本。带注释，用户会读。"""
    from .i18n import get_lang

    if get_lang() == "en":
        return _CONFIG_EN.format(project_name=project_name)
    return f"""# labsnap 配置 —— 只描述"采集什么"，不描述实验参数。
# 删掉本文件 labsnap 也能跑，只是全部用默认值。

[project]
name = "{project_name}"
note = ""

[store]
# 快照存放目录（相对项目根）。默认已被 .gitignore 排除。
dir = ".labsnap"
# 脱敏：把主机名、用户名、家目录路径替换成占位符。除非你清楚后果，别关。
redact = true

[collect]
# 只采集这些环境变量。别把 token 加进来。
env_whitelist = ["CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NCCL_DEBUG"]
# 只记录这些包的版本；没装的会跳过。
packages = ["torch", "numpy", "transformers", "datasets", "accelerate", "peft", "scikit-learn"]

[metrics]
# 训练脚本在结束前把最终指标写到这个文件（相对执行目录）。
path = "metrics.json"
# 训练框架（HF Trainer / SummaryWriter）往这些目录写 TensorBoard event 文件。
# 跑完自动把标量的最后值读进快照，不用你手写 metrics.json。留空列表 [] 关闭。
# 只读本次运行期间新写出来的文件；目录不存在就跳过。
tb_dirs = ["runs", "logs"]
"""


def write_default_config(root: Path, *, force: bool = False) -> Path:
    """写出 labsnap.toml。已存在且未 force 时不动，直接返回现有路径。"""
    root = Path(root)
    path = root / CONFIG_NAME
    if path.exists() and not force:
        return path
    path.write_text(render_default_config(root.name or "experiment"), encoding="utf-8")
    return path
