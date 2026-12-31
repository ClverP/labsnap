"""极简双语支持：默认中文，`--lang en` 或 `LABSNAP_LANG=en` 切英文。

为什么用 `t(中文, 英文)` 内联写法而不是 key 字典表：
- 文案就放在调用点旁边，改一处时不会漏改另一处，也不存在 key 拼错/漏翻译。
- 零依赖、零配置文件，mypy 能直接检查参数类型。
- 默认 `"zh"` 保持 v0.10 及以前的输出逐字不变，老用户脚本与测试不受影响。

优先级：CLI `--lang` > 环境变量 `LABSNAP_LANG` > 默认 `zh`。
`--lang` 写在子命令前后都可以（顶层 parser 和各子 parser 都接受）。
"""

from __future__ import annotations

import os

SUPPORTED_LANGS = ("zh", "en")
ENV_VAR = "LABSNAP_LANG"

_current = "zh"

# diff 六节：内部 Section.name 始终用中文做稳定标识（JSON/查找不受语言影响），展示时再翻。
_SECTION_EN = {
    "执行": "Execution",
    "代码": "Code",
    "配置": "Config",
    "指标": "Metrics",
    "环境": "Environment",
    "硬件": "Hardware",
}


def set_lang(lang: str | None) -> None:
    """设置当前语言。接受 'en' / 'en_US.UTF-8' / 'zh-CN' 等写法，未知值回退 'zh'。"""
    global _current
    _current = normalize_lang(lang)


def get_lang() -> str:
    return _current


def normalize_lang(raw: str | None) -> str:
    if not raw:
        return "zh"
    prefix = raw.strip().lower().replace("_", "-").split(".")[0].split("-")[0]
    return prefix if prefix in SUPPORTED_LANGS else "zh"


def resolve_lang(explicit: str | None = None) -> str:
    """按 --lang > LABSNAP_LANG > 默认 的顺序解析语言。"""
    if explicit:
        return normalize_lang(explicit)
    env_lang = os.environ.get(ENV_VAR)
    if env_lang:
        return normalize_lang(env_lang)
    return "zh"


def t(zh: str, en: str) -> str:
    """按当前语言返回对应文案。"""
    return en if _current == "en" else zh


def t_section(name: str) -> str:
    """把 diff 的稳定中文节名翻译成当前语言的展示名。"""
    if _current == "en":
        return _SECTION_EN.get(name, name)
    return name
