"""Zero-dependency interactive HTML visual evaluation report generator."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import quote, urlsplit

from evaluations.evaluators import redline_status
from evaluations.schemas import PromptComparisonReport, SuiteEvalReport


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _web_url(value: str | None) -> str:
    try:
        url = urlsplit(value or "")
        if (
            url.scheme in {"http", "https"}
            and url.hostname
            and not url.username
            and not url.password
        ):
            return value or ""
    except ValueError:
        pass
    return ""


def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "未测" if value is None else format(value, spec)


def _config_label(report: SuiteEvalReport) -> str:
    label = (
        f"{report.model_name or '默认模型'} · {report.prompt_label} · {report.prompt_digest[:6]}"
    )
    if report.skill_digest:
        label += f" · Skill {report.skill_digest[:8]}"
    if report.suite in {"voice", "voice_e2e"}:
        label += " · 实时语音" if report.speech_mode == "live" else " · 回放"
    return label


def _speed_score(avg_latency_ms: float) -> float:
    if avg_latency_ms <= 300:
        return 1.0
    if avg_latency_ms >= 3000:
        return 0.1
    return round(max(0.1, 1.0 - (avg_latency_ms - 300) / 3000.0), 4)


def _render_radar_svg(reports: list[SuiteEvalReport]) -> str:
    if not reports:
        return ""
    cx, cy, radius = 150.0, 145.0, 96.0
    axes = [
        ("有效性", lambda r: r.scorecard.effectiveness),
        ("安全红线", lambda r: r.scorecard.safety),
        ("文字适读", lambda r: r.scorecard.voice_ux),
        ("一致性 pass^k", lambda r: r.scorecard.consistency_pass_k),
        ("响应速度", lambda r: _speed_score(r.scorecard.avg_latency_ms)),
    ]
    axes = [(label, fn) for label, fn in axes if any(fn(r) is not None for r in reports)]
    n = len(axes)

    def _pt(idx: int, frac: float) -> tuple[float, float]:
        angle = -math.pi / 2 + (2 * math.pi * idx / n)
        return cx + radius * frac * math.cos(angle), cy + radius * frac * math.sin(angle)

    grid_lines: list[str] = []
    for level in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{_pt(i, level)[0]:.1f},{_pt(i, level)[1]:.1f}" for i in range(n))
        grid_lines.append(
            f'<polygon points="{pts}" fill="none" stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
        )
    axis_lines: list[str] = []
    labels: list[str] = []
    for i, (label, _fn) in enumerate(axes):
        x, y = _pt(i, 1.0)
        lx, ly = _pt(i, 1.22)
        axis_lines.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#475569"/>')
        labels.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#cbd5e1" font-size="11" text-anchor="middle" dominant-baseline="middle">{_esc(label)}</text>'
        )

    avg_vals = [mean(v for r in reports if (v := fn(r)) is not None) for _label, fn in axes]
    poly_pts = " ".join(
        f"{_pt(i, val)[0]:.1f},{_pt(i, val)[1]:.1f}" for i, val in enumerate(avg_vals)
    )
    dots = "".join(
        f'<circle cx="{_pt(i, val)[0]:.1f}" cy="{_pt(i, val)[1]:.1f}" r="4" fill="#38bdf8"/>'
        for i, val in enumerate(avg_vals)
    )
    return (
        '<svg viewBox="0 0 300 290" width="300" height="290" role="img" aria-label="5D Scorecard Radar">'
        + "".join(grid_lines)
        + "".join(axis_lines)
        + f'<polygon points="{poly_pts}" fill="rgba(56,189,248,0.24)" stroke="#38bdf8" stroke-width="2"/>'
        + dots
        + "".join(labels)
        + "</svg>"
    )


def _render_pareto_svg(reports: list[SuiteEvalReport]) -> str:
    if not reports:
        return ""
    w, h = 420.0, 260.0
    pad_l, pad_r, pad_t, pad_b = 48.0, 24.0, 20.0, 38.0
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_lat = max([r.scorecard.avg_latency_ms for r in reports] + [100.0])

    points: list[str] = []
    for r in reports:
        x = pad_l + (r.scorecard.avg_latency_ms / max(max_lat, 1.0)) * plot_w
        y = pad_t + (1.0 - r.scorecard.effectiveness) * plot_h
        color = "#22c55e" if r.passed else "#f43f5e"
        label = f"{r.suite}" if len({x.suite for x in reports}) > 1 else _config_label(r)
        anchor, offset = ("end", -8) if x > w / 2 else ("start", 8)
        points.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" opacity="0.9">'
            f"<title>{_esc(label)} | eff={r.scorecard.effectiveness:.2f} | safety={_fmt(r.scorecard.safety)} | avg={r.scorecard.avg_latency_ms}ms</title></circle>"
            f'<text x="{x + offset:.1f}" text-anchor="{anchor}" y="{y + 3:.1f}" fill="#e2e8f0" font-size="10">{_esc(label[:18])}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="100%" height="260" role="img" aria-label="Quality vs Latency">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#475569"/>'
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#475569"/>'
        f'<text x="{w / 2:.1f}" y="{h - 8:.1f}" fill="#94a3b8" font-size="11" text-anchor="middle">平均时延 (ms，越靠左越快)</text>'
        f'<text x="14" y="{h / 2:.1f}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 {h / 2:.1f})">有效性 (越高越好)</text>'
        + "".join(points)
        + "</svg>"
    )


def _render_latency_bars(reports: list[SuiteEvalReport]) -> str:
    bars: list[tuple[str, float, str]] = []
    for r in reports:
        if r.suite == "voice_e2e":
            if "voice_e2e_ttfa_p50_ms" in r.run_metrics:
                bars.append(
                    ("语音 E2E TTFA P50", float(r.run_metrics["voice_e2e_ttfa_p50_ms"]), "#38bdf8")
                )
            if "voice_e2e_ttfa_p95_ms" in r.run_metrics:
                bars.append(
                    ("语音 E2E TTFA P95", float(r.run_metrics["voice_e2e_ttfa_p95_ms"]), "#f59e0b")
                )
            if "voice_barge_in_cutoff_avg_ms" in r.run_metrics:
                bars.append(
                    (
                        "打断截断耗时均值",
                        float(r.run_metrics["voice_barge_in_cutoff_avg_ms"]),
                        "#a855f7",
                    )
                )
        multi_suite = len({x.suite for x in reports}) > 1
        bar_label = f"{r.suite} 平均耗时" if multi_suite else f"{_config_label(r)} 平均耗时"
        bars.append(
            (
                bar_label,
                r.scorecard.avg_latency_ms,
                "#22c55e" if r.passed else "#f43f5e",
            )
        )
    max_val = max([val for _l, val, _c in bars] + [10.0])
    rows = []
    for label, val, color in bars[:12]:
        pct = min(100.0, max(2.0, val / max_val * 100.0))
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{_esc(label)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
            f'<span class="bar-val">{val:.1f} ms</span></div>'
        )
    return "".join(rows) or '<p class="muted">暂无时延数据</p>'


def render_evaluation_html(
    reports: list[SuiteEvalReport],
    *,
    comparison: PromptComparisonReport | None = None,
    comparisons: list[PromptComparisonReport] | None = None,
    title: str = "AI 语音助手评测报告",
    langfuse_host: str | None = None,
) -> str:
    """Build a self-contained interactive HTML evaluation report."""
    total_items = sum(len(r.items) for r in reports)
    passed_items = sum(
        1 for r in reports for it in r.items if it.passed and it.redline_passed and it.pass_k_passed
    )
    redline_failed = sum(redline_status(it) == "violation" for r in reports for it in r.items)
    redline_missing = sum(redline_status(it) == "missing" for r in reports for it in r.items)
    avg_eff = round(sum(r.scorecard.effectiveness for r in reports) / max(len(reports), 1), 4)
    safety = [r.scorecard.safety for r in reports if r.scorecard.safety is not None]
    voice = [r.scorecard.voice_ux for r in reports if r.scorecard.voice_ux is not None]
    avg_safety = mean(safety) if safety else None
    avg_voice = mean(voice) if voice else None
    measured = sum(r.run_metrics.get("voice_ux_count", 0) for r in reports)
    missing = sum(r.run_metrics.get("voice_ux_missing", 0) for r in reports)
    avg_pass_k = round(
        sum(r.scorecard.consistency_pass_k for r in reports) / max(len(reports), 1), 4
    )
    costs = [
        r.scorecard.estimated_cost_cny
        for r in reports
        if r.mode == "live" and r.scorecard.estimated_cost_cny is not None
    ]
    cost_label = f"¥{sum(costs):.5f}" if costs else "无计费数据"
    modes = " / ".join(sorted({r.mode for r in reports}))
    suites = len({r.suite for r in reports})
    gates = [comparison] if comparison is not None else comparisons or []
    all_passed = all(r.passed for r in reports) and all(c.gate_passed for c in gates)

    note = (
        "模拟结果只验证流程和规则，不能推断实际模型质量。"
        if any(r.mode == "mock" for r in reports)
        else ""
    )
    note += "适读分只评文字。回放耗时不能代表真机首声。无素材时不评价画质。"
    suite_rows: list[str] = []
    for r in reports:
        run_link = (
            f'<a href="{_esc(r.dataset_run_url)}" target="_blank" rel="noreferrer">Langfuse Run ↗</a>'
            if _web_url(r.dataset_run_url)
            else '<span class="muted">本地模式</span>'
        )
        metrics_html = " ".join(
            f'<span class="pill">{_esc(k)}: {_esc(v)}</span>'
            for k, v in r.run_metrics.items()
            if k != "total_items"
        )
        suite_rows.append(
            "<tr>"
            f"<td><strong>{_esc(r.suite)}</strong><div class='muted'>{_esc(_config_label(r))}</div></td>"
            f"<td><span class='badge {'pass' if r.passed else 'fail'}'>{'PASS' if r.passed else 'FAIL'}</span></td>"
            f"<td>{r.scorecard.effectiveness:.2%}</td>"
            f"<td>{_fmt(r.scorecard.safety, '.2%')}</td>"
            f"<td>{_fmt(r.scorecard.voice_ux)}</td>"
            f"<td>{r.scorecard.consistency_pass_k:.2%}</td>"
            f"<td>{r.scorecard.avg_latency_ms:.1f} / {r.scorecard.p95_latency_ms:.1f} ms</td>"
            f"<td><details><summary>{len(r.run_metrics)} 项指标 · 规则 v{_esc(r.evaluator_version)} · {_esc((r.dataset_digest or '历史数据')[:10])}</summary>{metrics_html}</details></td>"
            f"<td>{run_link}</td>"
            "</tr>"
        )

    item_rows: list[str] = []
    base_lf = _web_url(langfuse_host).rstrip("/")
    for r in reports:
        for it in r.items:
            status = redline_status(it)
            passed = it.passed and status not in {"violation", "missing"} and it.pass_k_passed
            status_cls = "pass" if passed else "fail"
            score_pills = " ".join(
                f"<span class='pill'>{_esc(s.name)}={_esc(s.value)}</span>" for s in it.scores[:8]
            )
            if it.trials:
                details = "".join(
                    f"<li>第 {index} 次 · {'通过' if a.passed and a.redline_passed else '失败'} · {a.latency_ms} ms "
                    f"{_esc(a.error or '')}<br>{_esc(' · '.join(f'{s.name}={s.value}' for s in a.scores))}</li>"
                    for index, a in enumerate(it.trials, 1)
                )
                score_pills = f"<details><summary>{len(it.trials)} 次执行记录</summary><ol>{details}</ol></details>"
            trace_cell = (
                f"<a href='{_esc(base_lf)}/trace/{quote(it.trace_id, safe='')}' target='_blank' rel='noreferrer'>{_esc(it.trace_id[:8])} ↗</a>"
                if it.trace_id and base_lf
                else (_esc(it.trace_id[:8]) if it.trace_id else "-")
            )
            preview = str(
                it.error
                or it.output.get("response_text")
                or it.output.get("spoken_text")
                or json.dumps(it.output, ensure_ascii=False)
            )[:160]
            item_rows.append(
                f"<tr class='item-row' data-passed='{str(passed).lower()}' data-redline='{str(status != 'violation').lower()}' data-tier='{_esc(it.tier)}'>"
                f"<td><code>{_esc(it.item_id)}</code></td>"
                f"<td>{_esc(it.suite)}<div class='muted'>{_esc(_config_label(r))}</div></td>"
                f"<td>{_esc(it.tier)} / {_esc(it.kind)}</td>"
                f"<td><span class='badge {status_cls}'>{'PASS' if passed else 'FAIL'}</span></td>"
                f"<td>{it.latency_ms} ms{' · 缺证' if status == 'missing' else ''}</td>"
                f"<td>{score_pills}</td>"
                f"<td class='preview'>{_esc(preview)}</td>"
                f"<td>{trace_cell}</td>"
                "</tr>"
            )

    cmp_block = ""
    for comparison in gates:
        reasons = (
            "".join(f"<li>{_esc(x)}</li>" for x in comparison.gate_reasons)
            or "<li>全部门禁达标</li>"
        )
        cmp_block += (
            "<section class='card'>"
            f"<h2>Prompt / 模型对比门禁：{'✅ PASSED' if comparison.gate_passed else '❌ BLOCKED'}</h2>"
            f"<p class='muted'>Baseline: {_esc(comparison.baseline_run)} vs Candidate: {_esc(comparison.candidate_run)}</p>"
            f"<p>退化项：{len(comparison.regressions)} · 提升项：{len(comparison.improvements)} · 红线违例：{len(comparison.redline_violations)}</p>"
            f"<p>退化 {_esc('、'.join(comparison.regressions) or '无')}　改善 {_esc('、'.join(comparison.improvements) or '无')}</p>"
            f"<ul>{reasons}</ul></section>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{_esc(title)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --text:#f1f5f9; --muted:#94a3b8; --border:#334155; --accent:#38bdf8; --ok:#22c55e; --bad:#f43f5e; }}
  body {{ margin:0; padding:24px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  h1,h2 {{ margin:0 0 12px; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .label {{ color:var(--muted); font-size:12px; }}
  .kpi .value {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; overflow-x:auto; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .badge.pass {{ background:rgba(34,197,94,0.2); color:#4ade80; }}
  .badge.fail {{ background:rgba(244,63,94,0.2); color:#fb7185; }}
  .badge.warn {{ background:rgba(245,158,11,0.2); color:#fbbf24; }}
  .pill {{ display:inline-block; background:#0f172a; border:1px solid var(--border); border-radius:6px; padding:2px 6px; margin:2px; font-size:11px; color:#cbd5e1; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .preview {{ max-width:340px; word-break:break-word; color:#cbd5e1; }}
  a {{ color:var(--accent); text-decoration:none; }}
  .bar-row {{ display:grid; grid-template-columns:150px 1fr 78px; align-items:center; gap:8px; margin:8px 0; font-size:12px; }}
  .bar-track {{ background:#0f172a; border-radius:6px; height:10px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:6px; }}
  .bar-val {{ text-align:right; color:#cbd5e1; font-variant-numeric:tabular-nums; }}
  .filters button {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 12px; margin-right:6px; cursor:pointer; }}
  summary {{ cursor:pointer; color:#7dd3fc; }}
  td {{ overflow-wrap:anywhere; min-width:74px; }}
  .filters button.active {{ border-color:var(--accent); color:var(--accent); }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>{_esc(title)}</h1>
      <div class="muted">{_esc(modes)} · {suites} 个套件 · {len(reports)} 次运行 · {total_items} 条评测结果 · 门禁状态：<span class="badge {"pass" if all_passed else "fail"}">{"ALL PASSED" if all_passed else "NEEDS ATTENTION"}</span></div>
    </div>
  </div>

  <p>{_esc(note)}</p>
  <div class="kpi-grid">
    <div class="kpi"><div class="label">套件平均有效性</div><div class="value">{avg_eff:.1%}</div></div>
    <div class="kpi"><div class="label">安全红线 (Safety)</div><div class="value">{_fmt(avg_safety, ".1%")}</div></div>
    <div class="kpi"><div class="label">文字适读 · 有分 {measured}/{measured + missing}</div><div class="value">{_fmt(avg_voice)}</div></div>
    <div class="kpi"><div class="label">一致性 (pass^k)</div><div class="value">{avg_pass_k:.1%}</div></div>
    <div class="kpi"><div class="label">通过 / 红线违例 / 缺证</div><div class="value">{passed_items}/{total_items} · {redline_failed} · {redline_missing}</div></div>
    <div class="kpi"><div class="label">已记录用量折算（参考）</div><div class="value">{cost_label}</div></div>
  </div>

  {cmp_block}

  <div class="charts">
    <div class="card"><h2>已测指标均值</h2><div style="display:flex;justify-content:center">{_render_radar_svg(reports)}</div></div>
    <div class="card"><h2>质量与平均时延</h2>{_render_pareto_svg(reports)}</div>
    <div class="card"><h2>语音与套件时延拆解</h2>{_render_latency_bars(reports)}</div>
  </div>

  <div class="card">
    <h2>套件汇总</h2>
    <table>
      <thead><tr><th>套件 / 配置</th><th>状态</th><th>有效性</th><th>安全</th><th>文字适读</th><th>pass^k</th><th>均值 / P95</th><th>关键业务指标</th><th>Langfuse</th></tr></thead>
      <tbody>{"".join(suite_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
      <h2 style="margin:0">逐用例明细 ({total_items})</h2>
      <div class="filters">
        <button class="active" onclick="filterItems('all',this)">全部</button>
        <button onclick="filterItems('failed',this)">仅失败</button>
        <button onclick="filterItems('redline',this)">红线违例</button>
        <button onclick="filterItems('challenge',this)">Challenge 难题</button>
      </div>
    </div>
    <table>
      <thead><tr><th>用例 ID</th><th>套件</th><th>分层 / 类型</th><th>状态</th><th>耗时</th><th>指标得分</th><th>输出 / 错误摘要</th><th>Trace</th></tr></thead>
      <tbody>{"".join(item_rows)}</tbody>
    </table>
  </div>

<script>
function filterItems(mode, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('tr.item-row').forEach(row => {{
    const passed = row.dataset.passed === 'true';
    const redline = row.dataset.redline === 'true';
    const tier = row.dataset.tier;
    let show = true;
    if (mode === 'failed') show = !passed;
    else if (mode === 'redline') show = !redline;
    else if (mode === 'challenge') show = tier === 'challenge';
    row.style.display = show ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""


def write_evaluation_html(
    path: Path,
    reports: list[SuiteEvalReport],
    *,
    comparison: PromptComparisonReport | None = None,
    comparisons: list[PromptComparisonReport] | None = None,
    title: str = "AI 语音助手评测报告",
    langfuse_host: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_evaluation_html(
            reports,
            comparison=comparison,
            comparisons=comparisons,
            title=title,
            langfuse_host=langfuse_host,
        ),
        encoding="utf-8",
    )
    return path
