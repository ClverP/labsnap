"""HTML 报告生成。

三个刻意的决定：

1. **不用 jinja2。** 报告模板就这么点结构，为它引一个模板引擎不值。
   用 f-string + html.escape 手拼，代价是转义必须自己保证 —— 所以有一个专门的
   XSS 测试用例（往 note 里塞 `<script>`）。
2. **单文件、零外链。** 内嵌 CSS，没有 CDN、没有 JS。断网也能打开，
   发给导师/贴进 wiki 都不会出现"样式丢了"。
3. **不对指标涨跌做红绿判断。** 用中性色（蓝=升、橙=降）只标示方向，
   不暗示好坏。工具不知道你的指标哪个方向才是好的。
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Iterable

from .diff import DiffResult, Section, format_value
from .schema import Snapshot, effective_metrics

_CSS = """
:root {
  --bg: #ffffff; --fg: #1b1f24; --muted: #6a737d; --line: #e3e6ea;
  --panel: #f7f8fa; --up: #1a6fd4; --down: #b4600a; --accent: #2f6f4f;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 32px 20px 64px;
  background: var(--bg); color: var(--fg);
  font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
}
.wrap { max-width: 980px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -.01em; }
h2 { font-size: 15px; margin: 28px 0 10px; color: var(--muted);
     text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.sub { color: var(--muted); font-size: 13px; margin-bottom: 24px; }
.card { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 8px; }
.kv { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
      padding: 10px 14px; min-width: 150px; flex: 1 1 150px; }
.kv .k { color: var(--muted); font-size: 12px; }
.kv .v { font-family: var(--mono); font-size: 14px; word-break: break-all; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 12px;
     text-transform: uppercase; letter-spacing: .04em; }
td.mono, .mono { font-family: var(--mono); }
td.num { text-align: right; font-family: var(--mono); white-space: nowrap; }
tr:hover td { background: var(--panel); }
.up { color: var(--up); }
.down { color: var(--down); }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px;
        font-size: 12px; border: 1px solid var(--line); }
.ok { color: #1a7f37; border-color: #b7e0c3; background: #f0f9f3; }
.fail { color: #b42318; border-color: #f3c2bd; background: #fdf3f2; }
.empty { color: var(--muted); font-size: 13px; padding: 4px 0; }
.warn { background: #fff8e6; border: 1px solid #f0dca8; border-radius: 8px;
        padding: 10px 14px; font-size: 13px; margin: 16px 0; }
footer { margin-top: 40px; padding-top: 14px; border-top: 1px solid var(--line);
         color: var(--muted); font-size: 12px; }
code { font-family: var(--mono); background: var(--panel); padding: 1px 5px;
       border-radius: 4px; font-size: 13px; }
@media print { body { padding: 0; } .kv { break-inside: avoid; } }
"""


def _e(value: Any) -> str:
    """所有进入 HTML 的动态内容都必须过这里。"""
    return html.escape(format_value(value), quote=True)


def _delta_cell(change: Any) -> str:
    if change.kind != "changed" or not change.numeric or change.delta is None:
        return '<td class="num">-</td>'
    cls = "up" if change.delta > 0 else ("down" if change.delta < 0 else "")
    sign = "+" if change.delta > 0 else ""
    text = f"{sign}{change.delta:g}"
    if change.pct is not None:
        text += f" ({sign}{change.pct:.2f}%)"
    return f'<td class="num {cls}">{html.escape(text)}</td>'


def _status_pill(snap: Snapshot) -> str:
    css = "ok" if snap.run.status == "success" else "fail"
    return f'<span class="pill {css}">{_e(snap.run.status)}</span>'


def _section_table(section: Section, with_delta: bool) -> str:
    if section.empty:
        return '<div class="empty">无差异</div>'

    head = "<tr><th>项</th><th>A</th><th>B</th>"
    if with_delta:
        head += "<th style='text-align:right'>变化</th>"
    head += "</tr>"

    rows = []
    for change in section.changes:
        cells = f"<tr><td class='mono'>{_e(change.key)}</td>"
        cells += f"<td class='mono'>{_e(change.a) if change.kind != 'added' else '-'}</td>"
        cells += f"<td class='mono'>{_e(change.b) if change.kind != 'removed' else '-'}</td>"
        if with_delta:
            cells += _delta_cell(change)
        cells += "</tr>"
        rows.append(cells)

    table = f"<table>{head}{''.join(rows)}</table>"
    if section.same:
        table += f'<div class="empty">另有 {section.same} 项相同，未列出</div>'
    return table


def _single_metrics_table(snap: Snapshot) -> str:
    # 必须走 effective_metrics：只用 TensorBoard 标量的运行没有 metrics.json，
    # 直接读 snap.metrics.data 会让单次报告显示"没有写 metrics.json"并且不显示任何数字。
    items = _flatten_metrics(effective_metrics(snap))
    if not items:
        return '<div class="empty">这次运行没有记录到指标（既没有 metrics.json，也没有 TensorBoard 标量）</div>'
    rows = "".join(
        f"<tr><td class='mono'>{_e(k)}</td><td class='num'>{_e(v)}</td></tr>"
        for k, v in items
    )
    table = f"<table><tr><th>指标</th><th style='text-align:right'>值</th></tr>{rows}</table>"
    if snap.tb.scalars:
        if snap.metrics.data:
            note = "含 TensorBoard 标量：同名键以 metrics.json 为准，其余取各 tag 的最后值"
        else:
            note = "指标来自 TensorBoard 标量（本次运行没有写 metrics.json）"
        table += f'<div class="empty">{_e(note)}</div>'
    return table


def _flatten_metrics(data: dict[str, Any]) -> list[tuple[str, Any]]:
    from .diff import flatten

    return sorted(flatten(data).items())


def render_report(
    snap: Snapshot,
    *,
    snap_b: Snapshot | None = None,
    diff: DiffResult | None = None,
    warnings: Iterable[str] = (),
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = "实验对比" if snap_b else "实验报告"

    parts: list[str] = []
    parts.append(f"<h1>{title}</h1>")
    if snap_b:
        parts.append(f'<div class="sub">{_e(snap.run.id)} &nbsp;→&nbsp; {_e(snap_b.run.id)}</div>')
    else:
        parts.append(f'<div class="sub">{_e(snap.run.id)}</div>')

    cards = [
        ("status", _status_pill(snap)),
        ("exit", _e(snap.run.exit_code)),
        ("duration", f"{snap.run.duration_s:g}s"),
        ("started", _e(snap.run.started_at)),
        ("command", f"<code>{_e(' '.join(snap.run.command))}</code>"),
    ]
    if snap_b:
        cards[0] = ("status", f"{_status_pill(snap)} → {_status_pill(snap_b)}")
    if snap.run.note:
        cards.append(("note", _e(snap.run.note)))
    if snap_b is not None and snap_b.run.note:
        cards.append(("note (B)", _e(snap_b.run.note)))
    card_html = "".join(
        f'<div class="kv"><div class="k">{_e(k)}</div><div class="v">{v}</div></div>'
        for k, v in cards
    )
    parts.append(f'<div class="card">{card_html}</div>')

    if warnings:
        items = "".join(f"<div>· {_e(w)}</div>" for w in warnings)
        parts.append(f'<div class="warn">{items}</div>')

    if diff is not None and snap_b is not None:
        parts.append("<h2>指标</h2>")
        metrics = next((s for s in diff.sections if s.name == "指标"), None)
        parts.append(_section_table(metrics, True) if metrics else '<div class="empty">无指标</div>')

        parts.append("<h2>配置</h2>")
        config = next((s for s in diff.sections if s.name == "配置"), None)
        parts.append(_section_table(config, True) if config else '<div class="empty">无配置</div>')

        for name in ("执行", "代码", "环境", "硬件"):
            section = next((s for s in diff.sections if s.name == name), None)
            if section is None:
                continue
            parts.append(f"<h2>{name}</h2>")
            parts.append(_section_table(section, True))
    else:
        parts.append("<h2>指标</h2>")
        parts.append(_single_metrics_table(snap))
        parts.append("<h2>环境与硬件</h2>")
        env_rows = [
            ("python", snap.env.python),
            ("platform", snap.env.platform),
            ("commit", snap.git.commit_short or ("非 git 仓库" if not snap.git.is_repo else "-")),
            ("branch", snap.git.branch),
            ("dirty", "yes" if snap.git.dirty else "no"),
            ("cpu", f"{snap.hardware.cpu} x{snap.hardware.cpu_count}"),
            ("ram", f"{snap.hardware.ram_gb} GB" if snap.hardware.ram_gb else "-"),
            ("gpu", ", ".join(g.get("name", "?") for g in snap.hardware.gpus) or "未检测到"),
        ]
        body = "".join(
            f"<tr><td class='mono'>{_e(k)}</td><td>{_e(v)}</td></tr>" for k, v in env_rows
        )
        parts.append(f"<table>{body}</table>")

    parts.append(
        f"<footer>由 labsnap {_e(snap.labsnap_version or '?')} 生成 · {_e(now)} · "
        "本报告不含结论，只呈现事实：指标涨跌方向不代表好坏，请结合你的指标含义自行判断。</footer>"
    )

    return (
        "<!doctype html>\n<html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>labsnap · {html.escape(title)}</title>"
        f"<style>{_CSS}</style></head><body><div class=\"wrap\">"
        + "\n".join(parts)
        + "</div></body></html>\n"
    )
