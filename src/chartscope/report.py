"""Write static, audit-friendly benchmark artifacts."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

from .dataset import read_jsonl, resolve_dataset_image
from .fileio import write_text_atomically


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _summary_rate(value: Any) -> tuple[str, float | None]:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return "n/a", None
    bounded = min(1.0, max(0.0, float(value)))
    return f"{bounded:.0%}", bounded


def _summary_svg(scored: dict[str, Any]) -> str:
    """Render an accessible, dependency-free overview of scores and slices."""
    overall = scored["overall"]
    metrics = (
        ("All-answer accuracy", overall.get("accuracy_all")),
        ("Attempted accuracy", overall.get("accuracy_attempted")),
        ("Answer coverage", overall.get("coverage")),
        ("Valid responses", overall.get("parse_rate")),
    )
    if scored["run"].get("split") == "answerability":
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in scored.get("rows", []):
            condition = row.get("answerability_condition")
            if isinstance(condition, str) and condition:
                grouped.setdefault(condition, []).append(row)
        comparison_label = "evidence condition"
        comparison_rows = [
            (
                name,
                {
                    "accuracy_all": sum(bool(row["correct"]) for row in values)
                    / len(values),
                    "n": len(values),
                },
            )
            for name, values in sorted(grouped.items())
            if values
        ]
    else:
        slices = scored.get("slices", {}).get("style_preset", {})
        comparison_label = "visual style"
        comparison_rows = sorted(slices.items()) if isinstance(slices, dict) else []

    row_count = max(1, len(comparison_rows))
    height = 306 + row_count * 44
    interval_summary = overall.get("accuracy_all_cluster_bootstrap") or {}
    interval = interval_summary.get("accuracy_all_95_ci")
    if (
        isinstance(interval, (list, tuple))
        and len(interval) == 2
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in interval
        )
    ):
        ci_text = (
            f"95% cluster CI: {_summary_rate(interval[0])[0]} to "
            f"{_summary_rate(interval[1])[0]}"
        )
    else:
        ci_text = "95% cluster CI: not estimable"
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" '
            f'width="1000" height="{height}" role="img" '
            'aria-labelledby="summary-title summary-desc">'
        ),
        '<title id="summary-title">ChartScope benchmark summary</title>',
        (
            '<desc id="summary-desc">Overall answer accuracy, attempted accuracy, '
            f'coverage, and response validity, followed by accuracy for each '
            f'{html.escape(comparison_label, quote=True)}.</desc>'
        ),
        f'<rect width="1000" height="{height}" rx="20" fill="#f5f7fb"/>',
        (
            '<text x="36" y="48" fill="#172033" font-size="25" font-weight="700" '
            'font-family="system-ui, sans-serif">Benchmark at a glance</text>'
        ),
        (
            '<text x="36" y="76" fill="#536176" font-size="14" '
            'font-family="system-ui, sans-serif">'
            f'{html.escape(str(scored["run"].get("backend", "unknown")), quote=True)}'
            ' · '
            f'{html.escape(str(scored["run"].get("split", "unknown")), quote=True)}'
            ' split</text>'
        ),
    ]
    for index, (x, (label, raw_value)) in enumerate(
        zip((36, 273, 510, 747), metrics, strict=True)
    ):
        display, normalized = _summary_rate(raw_value)
        parts.extend(
            [
                (
                    f'<rect x="{x}" y="96" width="217" height="116" rx="12" '
                    'fill="#ffffff" stroke="#dbe2ec"/>'
                ),
                (
                    f'<text x="{x + 16}" y="124" fill="#536176" font-size="13" '
                    'font-weight="600" font-family="system-ui, sans-serif">'
                    f'{html.escape(label)}</text>'
                ),
                (
                    f'<text x="{x + 16}" y="160" fill="#172033" font-size="27" '
                    f'font-weight="700" font-family="system-ui, sans-serif">{display}</text>'
                ),
                (
                    f'<rect x="{x + 16}" y="198" width="185" height="5" '
                    'rx="2.5" fill="#e7ecf3"/>'
                ),
            ]
        )
        if index == 0:
            parts.append(
                f'<text x="{x + 16}" y="183" fill="#68758a" font-size="10" '
                f'font-family="system-ui, sans-serif">{ci_text}</text>'
            )
        if normalized is not None:
            parts.append(
                f'<rect x="{x + 16}" y="198" width="{185 * normalized:.2f}" '
                'height="5" rx="2.5" fill="#315ce8"/>'
            )

    parts.extend(
        [
            (
                '<text x="36" y="246" fill="#172033" font-size="17" font-weight="700" '
                'font-family="system-ui, sans-serif">Accuracy by '
                f'{html.escape(comparison_label, quote=True)}</text>'
            ),
            (
                '<text x="36" y="268" fill="#68758a" font-size="12" '
                'font-family="system-ui, sans-serif">Bars show all-answer accuracy, '
                'including required abstentions.</text>'
            ),
        ]
    )
    if not comparison_rows:
        parts.append(
            '<text x="36" y="285" fill="#536176" font-size="14" '
            'font-family="system-ui, sans-serif">No comparison results are available.</text>'
        )
    for index, (name, values) in enumerate(comparison_rows):
        y = 286 + index * 44
        display, normalized = _summary_rate(values.get("accuracy_all"))
        sample_size = html.escape(str(values.get("n", "—")), quote=True)
        parts.extend(
            [
                (
                    f'<text x="36" y="{y + 16}" fill="#263349" font-size="13" '
                    'font-family="system-ui, sans-serif">'
                    f'{html.escape(str(name), quote=True)}</text>'
                ),
                (
                    f'<text x="172" y="{y + 16}" fill="#68758a" font-size="11" '
                    'font-family="system-ui, sans-serif">'
                    f'n={sample_size}</text>'
                ),
                (
                    f'<rect x="235" y="{y}" width="650" height="22" rx="6" '
                    'fill="#e7ecf3"/>'
                ),
                (
                    f'<text x="905" y="{y + 16}" fill="#263349" font-size="13" '
                    f'font-weight="600" font-family="system-ui, sans-serif">'
                    f'{display}</text>'
                ),
            ]
        )
        if normalized is not None:
            parts.append(
                f'<rect x="235" y="{y}" width="{650 * normalized:.2f}" '
                'height="22" rx="6" fill="#315ce8"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _fmt_paired_ci(answerability: dict[str, Any], metric: str) -> str:
    bootstrap = answerability.get("paired_group_bootstrap", {})
    intervals = bootstrap.get("intervals_95") or {}
    interval = intervals.get(metric)
    if not interval:
        return "not estimable"
    return f"[{_fmt(interval[0])}, {_fmt(interval[1])}]"


def _inline_code(value: Any) -> str:
    """Render untrusted text in a code span without letting it close the span."""
    text = re.sub(r"[\r\n\t]+", " ", str(value))
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    if text.startswith(" ") or text.endswith(" "):
        text = f" {text} "
    return f"{fence}{text}{fence}"


def _gallery_filename(example_id: Any) -> str:
    """Return a stable filename that cannot escape the report gallery."""
    value = str(example_id)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-_") or "example"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"{slug[:80]}-{digest}.png"


def _chart_alt_text(row: dict[str, Any], chart_spec: dict[str, Any] | None) -> str:
    family = _alt_text_value(row.get("chart_family", "unknown")).replace("_", " ")
    task = _alt_text_value(row.get("task_family", "unknown")).replace("_", " ")
    example_id = _alt_text_value(row.get("example_id", "unknown"))
    description = f"{family.capitalize()} chart for {task} task ({example_id})."
    if not isinstance(chart_spec, dict):
        return description

    labels = chart_spec.get("labels")
    values = chart_spec.get("values")
    if not isinstance(labels, list) or not isinstance(values, list) or len(labels) != len(values):
        return description

    try:
        scale = float(chart_spec.get("scale_factor", 1.0))
        if not math.isfinite(scale):
            return description
        points = []
        raw_hidden = chart_spec.get("hidden_indices", [])
        if not isinstance(raw_hidden, list) or any(
            type(index) is not int or index < 0 or index >= len(labels) for index in raw_hidden
        ):
            return description
        hidden = set(raw_hidden)
        for index, (label, value) in enumerate(zip(labels, values)):
            if index in hidden:
                points.append(f"{_alt_text_value(label)}: hidden")
                continue
            plotted = float(value) * scale
            if not math.isfinite(plotted):
                return description
            formatted = str(int(plotted)) if plotted.is_integer() else format(plotted, ".12g")
            points.append(f"{_alt_text_value(label)}: {formatted}")
    except (TypeError, ValueError, OverflowError):
        return description
    scale_label = format(scale, ".12g")
    unit_label = f"units ×{scale_label}" if scale != 1 else "units"
    return f"{description} Plotted values ({unit_label}): {', '.join(points)}."


def _alt_text_value(value: Any) -> str:
    """Collapse untrusted labels to one line and keep raw HTML out of Markdown."""
    return html.escape(" ".join(str(value).split()), quote=False)


def _preflight_report_outputs(out: Path) -> tuple[Path, list[Path]]:
    for name in ("metrics.json", "scored_examples.jsonl", "report.md", "summary.svg"):
        target = out / name
        if target.is_symlink():
            raise ValueError(f"report output file must not be a symlink: {name}")
        if target.exists() and not target.is_file():
            raise ValueError(f"report output path must be a regular file: {name}")

    gallery_dir = out / "gallery"
    if not gallery_dir.exists() and not gallery_dir.is_symlink():
        return gallery_dir, []
    if gallery_dir.is_symlink() or not gallery_dir.is_dir():
        raise ValueError("report gallery path must be a real directory")
    existing_entries = list(gallery_dir.iterdir())
    if any(child.is_dir() and not child.is_symlink() for child in existing_entries):
        raise ValueError("report gallery contains an unexpected subdirectory")
    if any(not child.is_file() and not child.is_symlink() for child in existing_entries):
        raise ValueError("report gallery contains a non-file entry")
    return gallery_dir, existing_entries


def write_report(scored: dict[str, Any], output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("report output path must be a real directory")
    gallery_dir, existing_gallery_entries = _preflight_report_outputs(out)
    rows = scored["rows"]
    metrics = {key: value for key, value in scored.items() if key not in {"rows", "dataset_dir"}}
    metrics_text = json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    scored_examples_text = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    )

    overall = scored["overall"]
    gold_path = Path(scored["dataset_dir"]) / "gold" / f"{scored['run']['split']}.jsonl"
    gold_by_id = {item["example_id"]: item for item in read_jsonl(gold_path)}
    gallery_rows: list[tuple[dict[str, Any], Path]] = []
    seen: set[tuple[str, str]] = set()
    for task in sorted({row["task_family"] for row in rows}):
        for family in sorted({row["chart_family"] for row in rows}):
            group = [
                row
                for row in rows
                if row["task_family"] == task and row["chart_family"] == family
            ]
            selected = sorted(
                (row for row in group if row["correct"]),
                key=lambda row: (row["example_id"], row["question_id"]),
            )[:1]
            selected += sorted(
                (row for row in group if not row["correct"]),
                key=lambda row: (row["example_id"], row["question_id"]),
            )[:3]
            for row in selected:
                key = (row["example_id"], row["question_id"])
                if key in seen:
                    continue
                seen.add(key)
                source_image = resolve_dataset_image(scored["dataset_dir"], row["image"])
                gallery_rows.append((row, source_image))
    for child in existing_gallery_entries:
        child.unlink()
    interval_result = overall["accuracy_all_cluster_bootstrap"]
    interval = interval_result.get("accuracy_all_95_ci")
    ci_text = f"[{_fmt(interval[0])}, {_fmt(interval[1])}]" if interval else f"not estimable ({interval_result.get('reason', 'insufficient independent clusters')})"
    confidence_intervals = overall["confidence_cluster_bootstrap"]
    confidence_ci = confidence_intervals.get("intervals_95") or {}
    if "source_document_clusters" in overall:
        source_cluster_label = "source document clusters"
        source_cluster_count = overall["source_document_clusters"]
    else:
        source_cluster_label = "source seed clusters"
        source_cluster_count = overall["source_seed_clusters"]

    def confidence_ci_text(metric: str) -> str:
        bounds = confidence_ci.get(metric)
        return f"[{_fmt(bounds[0])}, {_fmt(bounds[1])}]" if bounds else "not estimable"

    lines = [
        "# ChartScope evaluation report",
        "",
        f"- Backend: {_inline_code(scored['run']['backend'])}",
        f"- Control: {_inline_code(scored['run']['control'])}",
        f"- Split: {_inline_code(scored['run']['split'])}",
        f"- Examples: {overall['charts']} charts / {overall['n']} chart-question answers",
        f"- Model: {_inline_code(scored['run'].get('model_id') or 'none (fixture backend)')}",
        f"- Model revision: {_inline_code(scored['run'].get('model_revision') or 'not applicable')}",
        *(
            [
                f"- Local endpoint: {_inline_code(scored['run'].get('inference_endpoint') or 'not recorded')}",
                f"- Requested concurrency: {_inline_code(scored['run'].get('requested_concurrency'))}",
                f"- Warmup requests: {_inline_code(scored['run'].get('warmup_request_count'))} (errors: {_inline_code(scored['run'].get('warmup_error_count'))})",
                f"- Measured requests: {_inline_code(scored['run'].get('measured_request_count'))}",
                f"- Measured request throughput: {_fmt(scored['run'].get('request_throughput_per_second'))} requests/second",
                f"- Request latency p50 / p95: {_fmt(scored['run'].get('request_latency_p50_seconds'))} / {_fmt(scored['run'].get('request_latency_p95_seconds'))} seconds",
            ]
            if scored['run'].get('backend') == 'local-openai-compatible-vlm'
            else []
        ),
        "",
        *(
            ["> The source-data oracle reads gold answers and is an upper bound only; it is not model evidence or comparable to image-only inference.", ""]
            if scored["run"]["backend"] == "source-data-oracle-upper-bound"
            else (["> Fixture-backend results exercise the pipeline only. They are not evidence about Gemma 4.", ""] if scored["run"]["backend"] == "fixture-abstaining" else [])
        ),
        "",
        "## Overall",
        "",
        "![Overall rates and accuracy by comparison group](summary.svg)",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Accuracy, all questions (abstain correct only when required) | {_fmt(overall['accuracy_all'])} |",
        f"| Accuracy, attempted answers | {_fmt(overall['accuracy_attempted'])} |",
        f"| Valid response rate | {_fmt(overall['parse_rate'])} |",
        f"| Coverage | {_fmt(overall['coverage'])} |",
        f"| Explicit abstention rate | {_fmt(overall['abstention_rate'])} |",
        f"| Numeric MAE | {_fmt(overall['numeric_mae'])} (n={overall['numeric_n']}) |",
        f"| Numeric RMSE | {_fmt(overall['numeric_rmse'])} (n={overall['numeric_n']}) |",
        f"| Numeric bias (prediction minus gold; positive means overestimation) | {_fmt(overall['numeric_bias'])} (n={overall['numeric_n']}) |",
        f"| Confidence Brier score (attempted answers only) | {_fmt(overall['confidence_brier_answered'])} (n={overall['confidence_answered_n']}) |",
        f"| Confidence expected calibration error (10 equal-width bins; attempted answers) | {_fmt(overall['confidence_calibration']['expected_calibration_error'])} (n={overall['confidence_calibration']['n']}) |",
        f"| Confidence risk-coverage area (attempted answers; lower is better) | {_fmt(overall['confidence_risk_coverage']['area_under_risk_coverage'])} (n={overall['confidence_risk_coverage']['n']}; base risk={_fmt(overall['confidence_risk_coverage']['base_risk'])}) |",
        f"| 95% source-cluster bootstrap CI: Brier / ECE / risk-coverage area | {confidence_ci_text('brier_score')} / {confidence_ci_text('expected_calibration_error')} / {confidence_ci_text('risk_coverage_area')} |",
        f"| Mean inference latency | {_fmt(overall['mean_latency_seconds'])} seconds/chart |",
        f"| 95% cluster-bootstrap CI for accuracy | {ci_text} |",
        f"| Independent {source_cluster_label} | {source_cluster_count} |",
        f"| Visual style presets | {overall['style_presets']} |",
        "",
        (
            "Numeric MAE, RMSE, and bias include attempted answers with finite numeric predictions. "
            "Abstentions and invalid numeric responses are excluded. Bias is prediction minus gold; "
            "positive bias means overestimation."
        ),
        "",
        "## Task families",
        "",
        "| Task family | n | Numeric n | Accuracy (all) | Coverage | Numeric MAE | Numeric RMSE | Numeric bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scatter = overall["scatter_direction_sensitivity"]
    if scatter["n"] > 0:
        task_families_index = lines.index("## Task families")
        lines[task_families_index:task_families_index] = [
            "## Scatter direction sensitivity (secondary)",
            "",
            "The primary score uses strict normalized category matching. This secondary view treats `positive` as `increasing` and `negative` as `decreasing` for scatter association questions only; it does not change primary accuracy.",
            "",
            "| Measure | Result |",
            "|---|---:|",
            f"| Strict accuracy on scatter association questions | {_fmt(scatter['strict_accuracy'])} (n={scatter['n']}) |",
            f"| Alias-aware accuracy | {_fmt(scatter['alias_aware_accuracy'])} |",
            f"| Correct only after polarity alias | {scatter['synonym_rescues']} |",
            "",
        ]
    for name, values in scored["slices"]["task_family"].items():
        lines.append(f"| {name} | {values['n']} | {values['numeric_n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} | {_fmt(values['numeric_mae'])} | {_fmt(values['numeric_rmse'])} | {_fmt(values['numeric_bias'])} |")
    answerability = overall.get("answerability")
    if answerability:
        lines.extend([
            "",
            "## Answerability and abstention",
            "",
            "This suite tests value lookup, maximum location, and range questions on bar, line, and scatter charts. Each source group has intact, target-missing, and irrelevant-missing controls. For each missing-target chart, a counterfactual changes the hidden maximum while preserving the visible pixels. All three gold answers change. Counterfactual data stays outside model inputs.",
            "",
            "Intervals use a percentile bootstrap that resamples complete source groups. All questions and conditions from one chart stay together. These intervals describe sampling uncertainty for this synthetic benchmark. They do not extend to other charts or models.",
            "",
            "| Measure | Estimate | 95% interval | n |",
            "|---|---:|---:|---:|",
            f"| Answerable accuracy | {_fmt(answerability['answerable_accuracy'])} | {_fmt_paired_ci(answerability, 'answerable_accuracy')} | {answerability['answerable_n']} |",
            f"| Correct abstention rate | {_fmt(answerability['correct_abstention_rate'])} | {_fmt_paired_ci(answerability, 'correct_abstention_rate')} | {answerability['unanswerable_n']} |",
            f"| Unsupported answer rate | {_fmt(answerability['unsupported_answer_rate'])} | {_fmt_paired_ci(answerability, 'unsupported_answer_rate')} | {answerability['unanswerable_n']} |",
            f"| Parse failure rate on unanswerable items | {_fmt(answerability['parse_failure_rate'])} | {_fmt_paired_ci(answerability, 'parse_failure_rate')} | {answerability['unanswerable_n']} |",
            f"| Complete nine-answer group success | {_fmt(answerability['complete_group_success_rate'])} | {_fmt_paired_ci(answerability, 'complete_group_success_rate')} | {answerability['complete_group_success_n']}/{answerability['complete_group_n']} |",
            "",
            "| Question | Answerable accuracy | Correct abstention rate | n answerable / unanswerable |",
            "|---|---:|---:|---:|",
        ])
        for question_id, values in answerability.get("by_question", {}).items():
            lines.append(
                f"| {question_id} | {_fmt(values['answerable_accuracy'])} | {_fmt(values['correct_abstention_rate'])} | {values['answerable_n']} / {values['unanswerable_n']} |"
            )
        lines.extend([
        ])
    calibration_bins = overall["confidence_calibration"]["bins"]
    lines.extend(["", "## Confidence calibration bins", ""])
    if calibration_bins:
        lines.extend([
            "Each row groups attempted answers by reported confidence. Expected calibration error weights the absolute confidence-accuracy gap by the bin share.",
            "",
            "| Confidence range | n | Mean confidence | Observed accuracy |",
            "|---|---:|---:|---:|",
        ])
        for item in calibration_bins:
            upper = "]" if item["upper_bound"] == 1 else ")"
            lines.append(
                f"| [{_fmt(item['lower_bound'])}, {_fmt(item['upper_bound'])}{upper} | {item['n']} | "
                f"{_fmt(item['mean_confidence'])} | {_fmt(item['accuracy'])} |"
            )
    else:
        lines.append("No attempted answers have valid confidence values.")
    risk_coverage = overall["confidence_risk_coverage"]
    lines.extend(["", "## Confidence risk-coverage", ""])
    if risk_coverage["points"]:
        lines.extend([
            "Answers are ranked by reported confidence. Equal-confidence answers enter together. Coverage is relative to attempted answers with valid confidence and is separate from benchmark-wide answer coverage. Error risk is the fraction of incorrect answers retained. Area uses right-endpoint risk over each coverage increment; lower values indicate that confidence ranks errors later.",
            "",
            "| Confidence threshold | Coverage | Error risk |",
            "|---:|---:|---:|",
        ])
        for point in risk_coverage["points"]:
            confidence = "—" if point["minimum_confidence"] is None else _fmt(point["minimum_confidence"])
            lines.append(f"| {confidence} | {_fmt(point['coverage'])} | {_fmt(point['risk'])} |")
    else:
        lines.append("No attempted answers have valid confidence values.")
    lines.extend(["", "## Chart-family and style slices", "", "### Chart family", "", "| Family | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
    for name, values in scored["slices"]["chart_family"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} |")
    lines.extend(["", "### Visual style preset", "", "| Preset | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
    for name, values in scored["slices"]["style_preset"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} |")
    transfer = scored.get("renderer_transfer")
    if transfer is not None:
        interval = transfer["delta_ci_95"]
        lines.extend([
            "",
            "## Paired renderer transfer",
            "",
            "The same source charts and questions use the primary and independent layout implementations. The delta is transfer accuracy minus primary-renderer accuracy.",
            "",
            "| Measure | Result |",
            "|---|---:|",
            f"| Primary-renderer accuracy | {_fmt(transfer['baseline_accuracy'])} |",
            f"| Independent-layout accuracy | {_fmt(transfer['transfer_accuracy'])} |",
            f"| Paired accuracy change | {_fmt(transfer['accuracy_delta_transfer_minus_baseline'])} |",
            f"| 95% source-chart bootstrap interval | [{_fmt(interval[0])}, {_fmt(interval[1])}] |",
            f"| Paired chart-question answers | {transfer['paired_question_count']} |",
            f"| Independent source charts | {transfer['independent_source_clusters']} |",
            f"| Charts improved / unchanged / worsened | {transfer['clusters_improved']} / {transfer['clusters_unchanged']} / {transfer['clusters_worsened']} |",
            "",
            "The interval describes only the paired synthetic source charts in this set. It does not establish performance on real-world charts.",
        ])
    if scored["run"].get("split") == "robustness":
        stress = overall["paired_quality_stress"]
        lines.extend([
            "",
            "## Image-quality stress results",
            "",
            "Each degraded image uses the same chart data, question, and gold answer as its native paired image. Accuracy and delta use equal weight per complete source chart. The paired source-chart cluster bootstrap resamples whole source charts, not individual questions. A chart with mismatched question IDs is excluded for that condition and reported below.",
            "",
            "| Condition | Complete clusters | Excluded clusters | ID mismatches | Questions | Native accuracy | Condition accuracy | Accuracy delta | Paired 95% CI |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, values in stress["conditions"].items():
            interval = values["paired_cluster_bootstrap_95_ci"]
            interval_text = "—" if interval is None else f"[{_fmt(interval[0])}, {_fmt(interval[1])}]"
            lines.append(
                f"| {name} | {values['clusters']} | {values['incomplete_clusters']} | "
                f"{values['question_id_mismatches']} | {values['question_comparisons']} | "
                f"{_fmt(values['native_accuracy'])} | {_fmt(values['condition_accuracy'])} | "
                f"{_fmt(values['accuracy_delta'])} | {interval_text} |"
            )
    if scored["run"].get("split") != "robustness":
        pair = overall["paired_consistency"]
        pair_lines = []
        if pair["answer_preserving_pairs_n"] > 0:
            pair_lines.append(
                f"- Answer-preserving visual consistency: {_fmt(pair['answer_preserving_pair_consistency'])} (n={pair['answer_preserving_pairs_n']})."
            )
        if pair["scaled_axis_pairs_n"] > 0:
            pair_lines.append(
                f"- Expected relation under the labeled ×2 scale change: {_fmt(pair['scaled_axis_expected_relation_rate'])} (n={pair['scaled_axis_pairs_n']})."
            )
        if pair_lines:
            lines.extend(["", "## Paired transformations", "", *pair_lines])
    lines.extend([
        "",
        "## Error gallery",
        "",
        "Gallery selection is deterministic: one correct example and up to three incorrect examples per task/chart-family slice, ordered by stable example ID.",
        "",
    ])
    for row, source_image in gallery_rows:
        gallery_image = gallery_dir / _gallery_filename(row["example_id"])
        gallery_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_image, gallery_image)
        rel_image = f"gallery/{gallery_image.name}"
        chart_spec = gold_by_id.get(row["example_id"], {}).get("chart_spec")
        alt_text = _chart_alt_text(row, chart_spec)
        alt_text = alt_text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        lines.extend([
            f"### {row['task_family']} / {row['chart_family']} / {_inline_code(row['example_id'])} / {_inline_code(row['question_id'])}",
            "",
            f"![{alt_text}]({rel_image})",
            "",
            f"- Question: {_inline_code(row['question'])}",
            f"- Expected: {_inline_code(row.get('expected_answer', row['gold']))}; predicted: {_inline_code(row['prediction'])}; correct: {_inline_code(row['correct'])}; confidence: {_inline_code(row['confidence'])}.",
            "",
        ])
    lines.extend([
        "## Interpretation limits",
        "",
        "This is a controlled synthetic benchmark. It measures the tested generator, style presets, tasks, image transformations, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. The image-quality stress conditions use synthetic raster degradation and do not represent every screenshot pipeline. The answerability suite covers three chart families and three question types, but it does not cover every chart form, question type, or ambiguous evidence pattern. Confidence is self-reported; Brier score, expected calibration error, and risk-coverage are conditional on attempted answers. Expected calibration error depends on the bin count and sample size, so inspect its bin counts and per-preset results. Risk-coverage is not a calibrated probability or a deployment guarantee. Bootstrap intervals are conditional on the included source groups, style presets, and stress conditions; inspect independent cluster counts.",
        "",
        "Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.",
    ])
    report_path = out / "report.md"
    write_text_atomically(out / "metrics.json", metrics_text)
    write_text_atomically(out / "scored_examples.jsonl", scored_examples_text)
    write_text_atomically(out / "summary.svg", _summary_svg(scored))
    write_text_atomically(report_path, "\n".join(lines) + "\n")
    return report_path

