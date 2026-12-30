"""Paired, source-cluster comparisons between ChartScope runs."""

from __future__ import annotations

import json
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
        "schema_version": "chartscope-paired-run-comparison-v1",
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
    interval = result["primary"]["difference_ci_95"]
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
                "| Slice | A accuracy | B accuracy | B − A | 95% interval | Questions |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, values in result["slices"][field].items():
            ci = values["difference_ci_95"]
            ci_text = "not estimable" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(
                f"| {name} | {_fmt(values['run_a_accuracy'])} | {_fmt(values['run_b_accuracy'])} | "
                f"{_fmt(values['difference_b_minus_a'])} | {ci_text} | {values['paired_questions']} |"
            )
    lines.extend(
        ["", "## Limits", "", *[f"- {limit}" for limit in result["limits"]], ""]
    )
    return "\n".join(lines)


def write_comparison(result: dict[str, Any], output_dir: str | Path) -> Path:
    """Write comparison JSON and Markdown to a real output directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("comparison output path must be a real directory")
    for name in ("comparison.json", "report.md"):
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
    return out / "report.md"
