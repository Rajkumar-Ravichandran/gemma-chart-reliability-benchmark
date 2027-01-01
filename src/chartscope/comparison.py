"""Paired, source-cluster comparisons between ChartScope runs."""

from __future__ import annotations

import html
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .fileio import write_text_atomically
from .scoring import score_run


def _run_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metadata.get(key)
        for key in (
            "backend",
            "model_id",
            "model_revision",
            "prompt_version",
            "prompt_template_sha256",
            "example_count",
            "inference_endpoint",
            "requested_concurrency",
            "warmup_request_count",
            "warmup_error_count",
            "measured_request_count",
            "measured_wall_clock_seconds",
            "request_throughput_per_second",
            "request_latency_p50_seconds",
            "request_latency_p95_seconds",
        )
    }


def _cluster_key(row: dict[str, Any]) -> tuple[str, ...]:
    document = row.get("source_document_sha256")
    if isinstance(document, str) and document:
        return ("pdf", document)
    family = row.get("chart_family")
    seed = row.get("source_seed")
    if (
        not isinstance(family, str)
        or isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError(
            "scored rows need a source-document hash or chart-family/source-seed cluster"
        )
    return ("synthetic", family, str(seed))


def _paired_accuracy(
    paired_rows: list[tuple[dict[str, Any], dict[str, Any]]], draws: int, seed: int
) -> dict[str, Any]:
    if not paired_rows:
        return {
            "run_a_accuracy": None,
            "run_b_accuracy": None,
            "difference_b_minus_a": None,
            "difference_ci_95": None,
            "paired_questions": 0,
            "independent_clusters": 0,
            "both_correct": 0,
            "run_a_only_correct": 0,
            "run_b_only_correct": 0,
            "both_incorrect": 0,
            "reason": "no matched questions in this slice",
        }

    pairs_by_cluster: dict[
        tuple[str, ...], list[tuple[dict[str, Any], dict[str, Any]]]
    ] = defaultdict(list)
    for row_a, row_b in paired_rows:
        pairs_by_cluster[_cluster_key(row_a)].append((row_a, row_b))
    pdf_clusters = [key for key in pairs_by_cluster if key[0] == "pdf"]
    if pdf_clusters and len(pdf_clusters) != len(pairs_by_cluster):
        raise ValueError("a comparison cannot mix PDF and synthetic source clusters")

    count = len(paired_rows)
    accuracy_a = sum(bool(row_a["correct"]) for row_a, _ in paired_rows) / count
    accuracy_b = sum(bool(row_b["correct"]) for _, row_b in paired_rows) / count
    both_correct = sum(
        bool(row_a["correct"]) and bool(row_b["correct"])
        for row_a, row_b in paired_rows
    )
    run_a_only_correct = sum(
        bool(row_a["correct"]) and not bool(row_b["correct"])
        for row_a, row_b in paired_rows
    )
    run_b_only_correct = sum(
        not bool(row_a["correct"]) and bool(row_b["correct"])
        for row_a, row_b in paired_rows
    )
    both_incorrect = count - both_correct - run_a_only_correct - run_b_only_correct
    point = accuracy_b - accuracy_a
    intervals: list[float] = []
    reason = None

    if pdf_clusters:
        clusters = {key: pairs_by_cluster[key] for key in pdf_clusters}
        if len(clusters) < 2:
            reason = "at least two independent source documents are required"
            cluster_count = len(clusters)
        else:
            cluster_count = len(clusters)
            keys = list(clusters)
            rng = random.Random(seed)
            for _ in range(draws):
                sampled = [row for _ in keys for row in clusters[rng.choice(keys)]]
                intervals.append(
                    sum(
                        int(row_b["correct"]) - int(row_a["correct"])
                        for row_a, row_b in sampled
                    )
                    / len(sampled)
                )
    else:
        by_family: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        for key, rows in pairs_by_cluster.items():
            by_family[key[1]][key[2]].extend(rows)
        too_small = [
            family for family, clusters in by_family.items() if len(clusters) < 2
        ]
        cluster_count = len(pairs_by_cluster)
        if too_small:
            reason = "at least two source seeds per chart family are required"
        else:
            rng = random.Random(seed)
            for _ in range(draws):
                sampled = []
                for clusters in by_family.values():
                    keys = list(clusters)
                    for _ in keys:
                        sampled.extend(clusters[rng.choice(keys)])
                intervals.append(
                    sum(
                        int(row_b["correct"]) - int(row_a["correct"])
                        for row_a, row_b in sampled
                    )
                    / len(sampled)
                )

    interval = None
    if intervals:
        intervals.sort()
        interval = [
            intervals[int(0.025 * (draws - 1))],
            intervals[int(0.975 * (draws - 1))],
        ]
    return {
        "run_a_accuracy": accuracy_a,
        "run_b_accuracy": accuracy_b,
        "difference_b_minus_a": point,
        "difference_ci_95": interval,
        "paired_questions": count,
        "independent_clusters": cluster_count,
        "both_correct": both_correct,
        "run_a_only_correct": run_a_only_correct,
        "run_b_only_correct": run_b_only_correct,
        "both_incorrect": both_incorrect,
        "reason": reason,
    }


def compare_runs(
    dataset_dir: str | Path,
    run_a_dir: str | Path,
    run_b_dir: str | Path,
    *,
    draws: int = 2000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare two runs on exactly matched model inputs with a paired cluster bootstrap."""
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scored_a = score_run(dataset_dir, run_a_dir)
    scored_b = score_run(dataset_dir, run_b_dir)
    metadata_a, metadata_b = scored_a["run"], scored_b["run"]
    for key in ("protocol_version", "split", "control"):
        if metadata_a.get(key) != metadata_b.get(key):
            raise ValueError(f"runs must use the same {key}")
    digest_a = metadata_a.get("dataset_input_sha256")
    digest_b = metadata_b.get("dataset_input_sha256")
    if not isinstance(digest_a, str) or not digest_a or digest_a != digest_b:
        raise ValueError(
            "runs must record the same dataset input hash; rerun both on the current dataset"
        )
    if set(metadata_a.get("evaluated_example_ids", [])) != set(
        metadata_b.get("evaluated_example_ids", [])
    ):
        raise ValueError("runs must evaluate the same chart examples")

    def row_map(scored: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
        result = {}
        for row in scored["rows"]:
            key = (row["example_id"], row["question_id"])
            if key in result:
                raise ValueError("scored run contains duplicate chart-question rows")
            result[key] = row
        return result

    rows_a, rows_b = row_map(scored_a), row_map(scored_b)
    if rows_a.keys() != rows_b.keys():
        raise ValueError("runs must contain the same chart-question rows")
    paired = [(rows_a[key], rows_b[key]) for key in sorted(rows_a)]
    primary = _paired_accuracy(paired, draws, seed)
    slices: dict[str, dict[str, Any]] = {}
    for field in ("task_family", "chart_family", "style_preset"):
        names = sorted({str(row_a[field]) for row_a, _ in paired})
        slices[field] = {
            name: _paired_accuracy(
                [
                    (row_a, row_b)
                    for row_a, row_b in paired
                    if str(row_a[field]) == name
                ],
                draws,
                seed,
            )
            for name in names
        }

    return {
        "schema_version": "chartscope-paired-run-comparison-v2",
        "protocol_version": metadata_a.get("protocol_version"),
        "split": metadata_a.get("split"),
        "control": metadata_a.get("control"),
        "dataset_input_sha256": digest_a,
        "run_a": _run_summary(metadata_a),
        "run_b": _run_summary(metadata_b),
        "primary": primary,
        "slices": slices,
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "method": (
                "paired percentile bootstrap; source-document clusters for PDF data, or "
                "source-seed clusters stratified by chart family for synthetic data"
            ),
        },
        "limits": [
            "Positive differences favor run B; negative differences favor run A.",
            "Intervals describe these matched clusters and do not establish performance on other charts.",
            "Slice intervals are exploratory and have no multiple-comparison adjustment.",
        ],
    }


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{value:+.3f}"


def comparison_markdown(result: dict[str, Any]) -> str:
    """Render a concise paired comparison report."""
    primary = result["primary"]
    interval = primary["difference_ci_95"]
    interval_text = "not estimable"
    if interval is not None:
        interval_text = f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"
    lines = [
        "# ChartScope paired run comparison",
        "",
        f"- Protocol: {result['protocol_version']}",
        f"- Split: {result['split']}",
        f"- Input control: {result['control']}",
        f"- Paired questions: {result['primary']['paired_questions']}",
        f"- Independent clusters: {result['primary']['independent_clusters']}",
        "",
        "Run A: "
        + ", ".join(
            str(result["run_a"].get(key) or "not recorded")
            for key in ("backend", "model_id", "model_revision", "prompt_version")
        ),
        "Run B: "
        + ", ".join(
            str(result["run_b"].get(key) or "not recorded")
            for key in ("backend", "model_id", "model_revision", "prompt_version")
        ),
        "",
        "## Primary result",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Run A accuracy | {_fmt(result['primary']['run_a_accuracy'])} |",
        f"| Run B accuracy | {_fmt(result['primary']['run_b_accuracy'])} |",
        f"| Difference (B − A) | {_fmt(result['primary']['difference_b_minus_a'])} |",
        f"| Paired 95% cluster-bootstrap interval | {interval_text} |",
        "",
        "Positive differences favor run B. The interval is descriptive for these matched source clusters.",
        "",
        "## Paired outcomes",
        "",
        "| Outcome | Questions |",
        "|---|---:|",
        f"| Both runs correct | {primary['both_correct']} |",
        f"| Run A correct only | {primary['run_a_only_correct']} |",
        f"| Run B correct only | {primary['run_b_only_correct']} |",
        f"| Both runs incorrect | {primary['both_incorrect']} |",
    ]
    for field, heading in (
        ("task_family", "Task family"),
        ("chart_family", "Chart family"),
        ("style_preset", "Visual style"),
    ):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| Slice | A accuracy | B accuracy | B − A | 95% interval | A only correct | B only correct | Questions |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, values in result["slices"][field].items():
            ci = values["difference_ci_95"]
            ci_text = "not estimable" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(
                f"| {name} | {_fmt(values['run_a_accuracy'])} | {_fmt(values['run_b_accuracy'])} | "
                f"{_fmt(values['difference_b_minus_a'])} | {ci_text} | {values['run_a_only_correct']} | "
                f"{values['run_b_only_correct']} | {values['paired_questions']} |"
            )
    lines.extend(
        ["", "## Limits", "", *[f"- {limit}" for limit in result["limits"]], ""]
    )
    return "\n".join(lines)


def comparison_html(result: dict[str, Any]) -> str:
    """Render an offline visual report for a paired run comparison."""
    primary = result["primary"]
    rows: list[tuple[str, str, dict[str, Any]]] = [
        ("Overall", "All paired questions", primary)
    ]
    for field, heading in (
        ("task_family", "Task"),
        ("chart_family", "Chart family"),
        ("style_preset", "Visual style"),
    ):
        rows.extend(
            (heading, str(name), values)
            for name, values in sorted(result["slices"][field].items())
        )

    def text(value: Any) -> str:
        return html.escape("not recorded" if value is None else str(value), quote=True)

    def number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None

    def formatted(value: Any) -> str:
        parsed = number(value)
        return "not estimable" if parsed is None else f"{parsed:+.3f}"

    def interval_text(value: Any) -> str:
        if not isinstance(value, list) or len(value) != 2:
            return "not estimable"
        low, high = number(value[0]), number(value[1])
        if low is None or high is None:
            return "not estimable"
        return f"[{low:+.3f}, {high:+.3f}]"

    plot_left, plot_width = 300.0, 560.0
    plot_top, row_height = 56.0, 40.0
    chart_height = plot_top + len(rows) * row_height + 28
    zero_x = plot_left + plot_width / 2
    axis = (
        f'<line x1="{plot_left:g}" y1="34" x2="{plot_left + plot_width:g}" y2="34" '
        'stroke="#aeb8c5" stroke-width="1" />'
        f'<line x1="{zero_x:g}" y1="34" x2="{zero_x:g}" y2="{chart_height - 18:g}" '
        'stroke="#667085" stroke-width="1.5" stroke-dasharray="4 4" />'
    )
    axis_labels = "".join(
        f'<text x="{plot_left + plot_width * (fraction / 2):g}" y="24" text-anchor="middle">{label}</text>'
        for fraction, label in ((0, "−1.0"), (1, "0"), (2, "+1.0"))
    )
    marks = [axis, axis_labels]
    table_rows = []
    for index, (group, label, values) in enumerate(rows):
        y = plot_top + index * row_height
        delta = number(values.get("difference_b_minus_a"))
        ci = values.get("difference_ci_95")
        low = number(ci[0]) if isinstance(ci, list) and len(ci) == 2 else None
        high = number(ci[1]) if isinstance(ci, list) and len(ci) == 2 else None
        marks.append(
            f'<text x="0" y="{y + 4:g}" class="plot-label">{text(group)} · {text(label)}</text>'
        )
        if delta is not None:
            point_x = plot_left + (max(-1.0, min(1.0, delta)) + 1.0) * plot_width / 2
            if low is not None and high is not None:
                low_x = plot_left + (max(-1.0, min(1.0, low)) + 1.0) * plot_width / 2
                high_x = plot_left + (max(-1.0, min(1.0, high)) + 1.0) * plot_width / 2
                marks.append(
                    f'<line x1="{low_x:g}" y1="{y:g}" x2="{high_x:g}" y2="{y:g}" '
                    'stroke="#2867a8" stroke-width="3" stroke-linecap="round" />'
                )
            marks.append(
                f'<circle cx="{point_x:g}" cy="{y:g}" r="5" fill="#143d68">'
                f"<title>{text(group)} {text(label)}: difference {formatted(delta)}, interval {text(interval_text(ci))}</title>"
                "</circle>"
            )
        table_rows.append(
            "<tr>"
            f'<th scope="row">{text(group)} · {text(label)}</th>'
            f"<td>{formatted(values.get('run_a_accuracy'))}</td>"
            f"<td>{formatted(values.get('run_b_accuracy'))}</td>"
            f"<td>{formatted(values.get('difference_b_minus_a'))}</td>"
            f"<td>{text(interval_text(ci))}</td>"
            f"<td>{text(values.get('run_a_only_correct', 0))}</td>"
            f"<td>{text(values.get('run_b_only_correct', 0))}</td>"
            f"<td>{text(values.get('paired_questions', 0))}</td>"
            f"<td>{text(values.get('independent_clusters', 0))}</td>"
            "</tr>"
        )

    run_a = result.get("run_a", {})
    run_b = result.get("run_b", {})

    def run_label(run: dict[str, Any]) -> str:
        return " · ".join(
            text(run.get(key) or "not recorded")
            for key in ("backend", "model_id", "model_revision", "prompt_version")
        )

    limits = "".join(f"<li>{text(limit)}</li>" for limit in result.get("limits", []))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ChartScope paired run comparison</title>
  <style>
    :root {{ color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #202936; background: #f5f7fa; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; line-height: 1.55; }}
    .shell {{ width: min(1100px, calc(100% - 2rem)); margin: 0 auto; }}
    header {{ padding: 2rem 0 1.2rem; }}
    .eyebrow {{ margin: 0; color: #536579; font-size: .8rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }}
    h1 {{ margin: .35rem 0; font-size: clamp(1.65rem, 4vw, 2.4rem); }}
    .lede, .limits {{ color: #536579; }}
    main {{ display: grid; gap: 1rem; padding-bottom: 2rem; }}
    section {{ min-width: 0; padding: clamp(1rem, 3vw, 1.5rem); border: 1px solid #d6dee8; border-radius: .9rem; background: white; box-shadow: 0 2px 8px #24364b0a; }}
    h2 {{ margin: 0 0 .7rem; font-size: 1.2rem; }}
    .runs {{ display: grid; gap: .5rem; }}
    .run {{ overflow-wrap: anywhere; padding: .65rem .8rem; border-radius: .55rem; background: #f5f7fa; }}
    .run strong {{ display: block; color: #536579; font-size: .75rem; text-transform: uppercase; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .65rem; margin: 1rem 0; }}
    .outcomes {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .65rem; margin: 1rem 0; }}
    .metric {{ padding: .8rem; border: 1px solid #dfe5ec; border-radius: .65rem; }}
    .metric span {{ display: block; color: #536579; font-size: .78rem; }}
    .metric strong {{ display: block; margin-top: .2rem; font-size: 1.15rem; overflow-wrap: anywhere; }}
    .plot-wrap {{ overflow-x: auto; }}
    svg {{ display: block; min-width: 760px; width: 100%; color: #536579; font-size: 12px; }}
    .plot-label {{ fill: #202936; font-size: 12px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: .65rem .55rem; border-bottom: 1px solid #e5eaf0; text-align: right; white-space: nowrap; }}
    th:first-child {{ text-align: left; white-space: normal; }}
    thead th {{ color: #536579; font-size: .78rem; }}
    .limits {{ margin-bottom: 0; }}
    footer {{ padding: 0 0 2rem; color: #536579; font-size: .85rem; }}
    @media (max-width: 680px) {{ .summary, .outcomes {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .shell {{ width: min(100% - 1rem, 1100px); }} }}
  </style>
</head>
<body>
  <header class="shell">
    <p class="eyebrow">ChartScope · Local benchmark</p>
    <h1>Paired run comparison</h1>
    <p class="lede">Run B minus run A on the same chart questions. The interval resamples independent source clusters.</p>
    <div class="runs"><div class="run"><strong>Run A</strong>{run_label(run_a)}</div><div class="run"><strong>Run B</strong>{run_label(run_b)}</div></div>
  </header>
  <main class="shell">
    <section aria-labelledby="result-heading">
      <h2 id="result-heading">Primary result</h2>
      <div class="summary">
        <div class="metric"><span>Run A accuracy</span><strong>{formatted(primary.get("run_a_accuracy"))}</strong></div>
        <div class="metric"><span>Run B accuracy</span><strong>{formatted(primary.get("run_b_accuracy"))}</strong></div>
        <div class="metric"><span>Change (B − A)</span><strong>{formatted(primary.get("difference_b_minus_a"))}</strong></div>
        <div class="metric"><span>95% cluster interval</span><strong>{text(interval_text(primary.get("difference_ci_95")))}</strong></div>
      </div>
      <p class="lede">Positive values favor run B. The center line marks no change. Intervals show uncertainty across the included clusters.</p>
      <h3>Paired outcomes</h3>
      <div class="outcomes">
        <div class="metric"><span>Both correct</span><strong>{text(primary.get("both_correct", 0))}</strong></div>
        <div class="metric"><span>A only correct</span><strong>{text(primary.get("run_a_only_correct", 0))}</strong></div>
        <div class="metric"><span>B only correct</span><strong>{text(primary.get("run_b_only_correct", 0))}</strong></div>
        <div class="metric"><span>Both incorrect</span><strong>{text(primary.get("both_incorrect", 0))}</strong></div>
      </div>
      <div class="plot-wrap"><svg viewBox="0 0 900 {chart_height:g}" role="img" aria-labelledby="plot-title plot-desc"><title id="plot-title">Paired accuracy change by group</title><desc id="plot-desc">Points show run B accuracy minus run A accuracy. Horizontal bars show 95 percent source-cluster bootstrap intervals when estimable. Values to the right of zero favor run B.</desc>{"".join(marks)}</svg></div>
    </section>
    <section aria-labelledby="slices-heading">
      <h2 id="slices-heading">Results by slice</h2>
      <div class="table-wrap"><table><thead><tr><th scope="col">Group</th><th scope="col">A accuracy</th><th scope="col">B accuracy</th><th scope="col">B − A</th><th scope="col">95% interval</th><th scope="col">A only correct</th><th scope="col">B only correct</th><th scope="col">Questions</th><th scope="col">Clusters</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table></div>
    </section>
    <section aria-labelledby="limits-heading"><h2 id="limits-heading">Limits</h2><ul class="limits">{limits}</ul></section>
  </main>
  <footer class="shell">Generated locally by ChartScope. This page makes no network requests.</footer>
</body>
</html>
"""


def write_comparison(result: dict[str, Any], output_dir: str | Path) -> Path:
    """Write comparison JSON and Markdown to a real output directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("comparison output path must be a real directory")
    for name in ("comparison.json", "report.md", "report.html"):
        target = out / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"comparison output must be a regular file: {name}")
    payload = (
        json.dumps(
            result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )
    write_text_atomically(out / "comparison.json", payload)
    write_text_atomically(out / "report.md", comparison_markdown(result))
    write_text_atomically(out / "report.html", comparison_html(result))
    return out / "report.md"
