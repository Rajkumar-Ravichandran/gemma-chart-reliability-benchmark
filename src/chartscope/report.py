"""Write static, audit-friendly benchmark artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(scored: dict[str, Any], output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = scored["rows"]
    metrics = {key: value for key, value in scored.items() if key not in {"rows", "dataset_dir"}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "scored_examples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    overall = scored["overall"]
    interval_result = overall["accuracy_all_cluster_bootstrap"]
    interval = interval_result.get("accuracy_all_95_ci")
    ci_text = f"[{_fmt(interval[0])}, {_fmt(interval[1])}]" if interval else f"not estimable ({interval_result.get('reason', 'insufficient independent clusters')})"
    lines = [
        "# ChartScope evaluation report",
        "",
        f"- Backend: `{scored['run']['backend']}`",
        f"- Control: `{scored['run']['control']}`",
        f"- Split: `{scored['run']['split']}`",
        f"- Examples: {overall['charts']} charts / {overall['n']} chart-question answers",
        f"- Model: `{scored['run'].get('model_id') or 'none (fixture backend)'}`",
        f"- Model revision: `{scored['run'].get('model_revision') or 'not applicable'}`",
        "",
        *(
            ["> The source-data oracle reads gold answers and is an upper bound only; it is not model evidence or comparable to image-only inference.", ""]
            if scored["run"]["backend"] == "source-data-oracle-upper-bound"
            else (["> Fixture-backend results exercise the pipeline only. They are not evidence about Gemma 4.", ""] if scored["run"]["backend"] == "fixture-abstaining" else [])
        ),
        "",
        "## Overall",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Accuracy, all questions (abstentions count incorrect) | {_fmt(overall['accuracy_all'])} |",
        f"| Accuracy, attempted answers | {_fmt(overall['accuracy_attempted'])} |",
        f"| Valid response rate | {_fmt(overall['parse_rate'])} |",
        f"| Coverage | {_fmt(overall['coverage'])} |",
        f"| Explicit abstention rate | {_fmt(overall['abstention_rate'])} |",
        f"| Numeric MAE | {_fmt(overall['numeric_mae'])} (n={overall['numeric_n']}) |",
        f"| Confidence Brier score (attempted answers only) | {_fmt(overall['confidence_brier_answered'])} (n={overall['confidence_answered_n']}) |",
        f"| Mean inference latency | {_fmt(overall['mean_latency_seconds'])} seconds/chart |",
        f"| 95% cluster-bootstrap CI for accuracy | {ci_text} |",
        f"| Independent source seed clusters | {overall['source_seed_clusters']} |",
        f"| Visual style presets | {overall['style_presets']} |",
        "",
        "## Task families",
        "",
        "| Task family | n | Accuracy (all) | Coverage | Numeric MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in scored["slices"]["task_family"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} | {_fmt(values['numeric_mae'])} |")
    lines.extend(["", "## Chart-family and style slices", "", "### Chart family", "", "| Family | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
    for name, values in scored["slices"]["chart_family"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} |")
    lines.extend(["", "### Visual style preset", "", "| Preset | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
    for name, values in scored["slices"]["style_preset"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} |")
    pair = overall["paired_consistency"]
    lines.extend([
        "",
        "## Paired transformations",
        "",
        f"- Answer-preserving visual consistency: {_fmt(pair['answer_preserving_pair_consistency'])} (n={pair['answer_preserving_pairs_n']}).",
        f"- Expected relation under the labeled ×2 scale change: {_fmt(pair['scaled_axis_expected_relation_rate'])} (n={pair['scaled_axis_pairs_n']}).",
        "",
        "## Error gallery",
        "",
        "Gallery selection is deterministic: one correct example and up to three incorrect examples per task/chart-family slice, ordered by stable example ID.",
        "",
    ])
    seen: set[tuple[str, str]] = set()
    for task in sorted({row["task_family"] for row in rows}):
        for family in sorted({row["chart_family"] for row in rows}):
            group = [row for row in rows if row["task_family"] == task and row["chart_family"] == family]
            selected = sorted((row for row in group if row["correct"]), key=lambda row: (row["example_id"], row["question_id"]))[:1]
            selected += sorted((row for row in group if not row["correct"]), key=lambda row: (row["example_id"], row["question_id"]))[:3]
            for row in selected:
                key = (row["example_id"], row["question_id"])
                if key in seen:
                    continue
                seen.add(key)
                gallery_image = out / "gallery" / f"{row['example_id']}.png"
                gallery_image.parent.mkdir(parents=True, exist_ok=True)
                source_image = Path(scored["dataset_dir"]) / row["image"]
                shutil.copyfile(source_image, gallery_image)
                rel_image = f"gallery/{row['example_id']}.png"
                alt_text = (
                    f"{family.capitalize()} chart for {task.replace('_', ' ')} task "
                    f"({row['example_id']})."
                )
                lines.extend([
                    f"### {task} / {family} / `{row['example_id']}` / `{row['question_id']}`",
                    "",
                    f"![{alt_text}]({rel_image})",
                    "",
                    f"- Question: {row['question']}",
                    f"- Expected: `{row['gold']}`; predicted: `{row['prediction']}`; correct: `{row['correct']}`; confidence: `{row['confidence']}`.",
                    "",
                ])
    lines.extend([
        "## Interpretation limits",
        "",
        "This is a controlled synthetic benchmark. It measures the tested generator, style presets, tasks, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. Confidence is self-reported; Brier score is conditional on attempted answers. Bootstrap intervals are conditional on the included style presets; inspect per-preset results and independent cluster counts.",
        "",
        "Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.",
    ])
    report_path = out / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path

