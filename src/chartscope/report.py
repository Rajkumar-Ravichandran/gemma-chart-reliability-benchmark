"""Write static, audit-friendly benchmark artifacts."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import shutil
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from .dataset import read_jsonl, resolve_dataset_image
from .fileio import write_text_atomically

_CONDITION_DISPLAY_NAMES = {
    "eval_reference": "Reference",
    "eval_mono": "Monochrome",
    "eval_pastel": "Pastel palette",
    "eval_rotated": "Rotated labels",
    "eval_compact": "Compact layout",
    "eval_scaled": "Values doubled",
}
_REPORT_INTEGRITY_SCHEMA = "chartscope_report_integrity_v1"
_REPORT_INTEGRITY_NAME = "artifact-manifest.json"
_REPORT_CORE_ARTIFACTS = (
    "metrics.json",
    "scored_examples.jsonl",
    "report.md",
    "report.html",
    "summary.svg",
)
_REPORT_INTEGRITY_MAX_BYTES = 8 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def _condition_display_name(value: str) -> str:
    """Show readable preset names while keeping IDs in machine-readable artifacts."""
    return _CONDITION_DISPLAY_NAMES.get(value, value)


def _finite_rate(value: Any) -> bool:
    """Check a numeric rate without letting oversized integers break reports."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _summary_rate(value: Any) -> tuple[str, float | None]:
    if not _finite_rate(value):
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
        comparison_label = "evaluation condition"
        comparison_rows = sorted(slices.items()) if isinstance(slices, dict) else []

    row_count = max(1, len(comparison_rows))
    height = 306 + row_count * 44
    interval_summary = overall.get("accuracy_all_cluster_bootstrap") or {}
    interval = interval_summary.get("accuracy_all_95_ci")
    if (
        isinstance(interval, (list, tuple))
        and len(interval) == 2
        and all(_finite_rate(value) for value in interval)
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
        display_name = _condition_display_name(name) if comparison_label == "evaluation condition" else name
        parts.extend(
            [
                (
                    f'<text x="36" y="{y + 16}" fill="#263349" font-size="13" '
                    'font-family="system-ui, sans-serif">'
                    f'{html.escape(str(display_name), quote=True)}</text>'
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
    for name in (
        _REPORT_INTEGRITY_NAME,
        "metrics.json",
        "scored_examples.jsonl",
        "report.md",
        "report.html",
        "summary.svg",
    ):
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


def _report_artifact_inventory(
    out: Path, *, allow_missing: frozenset[str] = frozenset()
) -> list[tuple[str, Path | None]]:
    """List the report files that the integrity manifest must cover."""
    artifacts: list[tuple[str, Path | None]] = []
    for name in _REPORT_CORE_ARTIFACTS:
        path = out / name
        if path.is_symlink():
            raise ValueError(f"report artifact must not be a symlink: {name}")
        if not path.exists() and name in allow_missing:
            artifacts.append((name, None))
            continue
        if not path.is_file():
            raise ValueError(f"report artifact must be a regular file: {name}")
        artifacts.append((name, path))

    gallery = out / "gallery"
    if gallery.is_symlink() or not gallery.is_dir():
        raise ValueError("report gallery must be a real directory")
    for path in sorted(gallery.iterdir()):
        relative = f"gallery/{path.name}"
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".png":
            raise ValueError(f"report gallery contains an invalid artifact: {relative}")
        artifacts.append((relative, path))
    return artifacts


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_report_integrity_manifest(out: Path) -> Path:
    artifacts = []
    for relative, path in _report_artifact_inventory(out):
        assert path is not None
        artifacts.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    manifest = {
        "schema": _REPORT_INTEGRITY_SCHEMA,
        "algorithm": "sha256",
        "artifacts": artifacts,
        "limits": [
            "detects missing or changed listed files; it does not prove who created them",
            "the manifest is not signed and does not prove result correctness",
        ],
    }
    target = out / _REPORT_INTEGRITY_NAME
    write_text_atomically(target, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return target


def _verify_report_integrity(
    out: Path,
    *,
    allow_missing: frozenset[str] = frozenset(),
    skip_hashes: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    errors: list[str] = []
    manifest_path = out / _REPORT_INTEGRITY_NAME
    if out.is_symlink() or not out.is_dir():
        return {"passed": False, "errors": ["report path must be a real directory"]}
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return {"passed": False, "errors": ["integrity manifest must be a regular file"]}
    try:
        if manifest_path.stat().st_size > _REPORT_INTEGRITY_MAX_BYTES:
            raise ValueError("integrity manifest exceeds the 8 MiB limit")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("integrity manifest must be an object")
        if manifest.get("schema") != _REPORT_INTEGRITY_SCHEMA:
            raise ValueError(f"integrity manifest schema must be {_REPORT_INTEGRITY_SCHEMA}")
        if manifest.get("algorithm") != "sha256":
            raise ValueError("integrity manifest algorithm must be sha256")
        rows = manifest.get("artifacts")
        if not isinstance(rows, list):
            raise ValueError("integrity manifest artifacts must be a list")

        inventory = _report_artifact_inventory(out, allow_missing=allow_missing)
        expected_paths = {relative for relative, _path in inventory}
        records: dict[str, dict[str, Any]] = {}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"artifacts[{index}] must be an object")
                continue
            relative = row.get("path")
            if not isinstance(relative, str):
                errors.append(f"artifacts[{index}].path must be text")
                continue
            normalized = PurePosixPath(relative)
            if (
                normalized.is_absolute()
                or "\\" in relative
                or str(normalized) != relative
                or any(part in {"", ".", ".."} for part in normalized.parts)
            ):
                errors.append(f"artifacts[{index}].path is not a safe relative path")
                continue
            if relative in records:
                errors.append(f"duplicate artifact path: {relative}")
                continue
            records[relative] = row
        if set(records) != expected_paths:
            missing = sorted(expected_paths - set(records))
            extra = sorted(set(records) - expected_paths)
            if missing:
                errors.append(f"integrity manifest omits artifacts: {', '.join(missing)}")
            if extra:
                errors.append(f"integrity manifest lists unknown artifacts: {', '.join(extra)}")

        checked = 0
        total_bytes = 0
        for relative, path in inventory:
            row = records.get(relative)
            if row is None:
                continue
            expected_size = row.get("size_bytes")
            expected_hash = row.get("sha256")
            if type(expected_size) is not int or expected_size < 0:
                errors.append(f"invalid size_bytes for {relative}")
                continue
            if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(expected_hash):
                errors.append(f"invalid sha256 for {relative}")
                continue
            if path is None:
                continue
            checked += 1
            total_bytes += path.stat().st_size
            if relative in skip_hashes:
                continue
            actual_size = path.stat().st_size
            if actual_size != expected_size:
                errors.append(f"size mismatch for {relative}")
                continue
            if _sha256_file(path) != expected_hash:
                errors.append(f"SHA-256 mismatch for {relative}")
        return {
            "passed": not errors,
            "schema": _REPORT_INTEGRITY_SCHEMA,
            "checked_artifacts": checked,
            "total_bytes": total_bytes,
            "errors": errors,
        }
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return {"passed": False, "errors": [str(exc)]}


def verify_report_integrity(report_dir: str | Path) -> dict[str, Any]:
    """Check report files against their local SHA-256 inventory."""
    return _verify_report_integrity(Path(report_dir))


def _html_report(
    scored: dict[str, Any],
    gallery_rows: list[tuple[dict[str, Any], Path]],
    gold_by_id: dict[str, dict[str, Any]],
) -> str:
    """Render a responsive, offline HTML overview with no script or remote assets."""
    run = scored["run"]
    overall = scored["overall"]

    def text(value: Any) -> str:
        return html.escape("not available" if value is None else str(value), quote=True)

    def rate(value: Any) -> str:
        if not _finite_rate(value):
            return "—"
        return f"{value:.1%}"

    interval_result = overall.get("accuracy_all_cluster_bootstrap") or {}
    interval = interval_result.get("accuracy_all_95_ci")
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        interval_text = f"{_fmt(interval[0])} to {_fmt(interval[1])}"
    else:
        interval_text = f"Not estimable: {interval_result.get('reason', 'insufficient independent clusters')}"

    backend = str(run.get("backend", "unknown"))
    if backend == "fixture-abstaining":
        evidence_note = (
            '<aside class="notice" role="note"><strong>Pipeline fixture.</strong> '
            "These results check report generation. They are not evidence about Gemma 4.</aside>"
        )
    elif backend == "source-data-oracle-upper-bound":
        evidence_note = (
            '<aside class="notice" role="note"><strong>Oracle upper bound.</strong> '
            "This control reads source data. It is not model evidence and is not comparable to image-only inference.</aside>"
        )
    else:
        evidence_note = ""

    cards = (
        ("All-answer accuracy", overall.get("accuracy_all"), "Includes required abstentions."),
        ("Attempted accuracy", overall.get("accuracy_attempted"), "Correct answers among attempted answers."),
        ("Answer coverage", overall.get("coverage"), "Share of questions with an answer."),
        ("Valid responses", overall.get("parse_rate"), "Share that passed response parsing."),
    )
    card_html_parts = []
    for label, value, description in cards:
        if label == "Attempted accuracy" and rate(value) == "—":
            description = "No attempted answers to score."
        card_html_parts.append(
            '<article class="metric-card">'
            f'<h3>{text(label)}</h3><p class="metric">{rate(value)}</p>'
            f"<p>{text(description)}</p></article>"
        )
    card_html = "\n".join(card_html_parts)

    confidence = overall.get("confidence_calibration") or {}
    confidence_risk = overall.get("confidence_risk_coverage") or {}
    confidence_ci = (overall.get("confidence_cluster_bootstrap") or {}).get("intervals_95") or {}

    def confidence_interval(metric: str) -> str:
        bounds = confidence_ci.get(metric)
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            return f"{text(_fmt(bounds[0]))} to {text(_fmt(bounds[1]))}"
        return "Not estimable"

    confidence_metrics = (
        (
            "Brier score",
            overall.get("confidence_brier_answered"),
            overall.get("confidence_answered_n"),
            "brier_score",
        ),
        (
            "Expected calibration error",
            confidence.get("expected_calibration_error"),
            confidence.get("n"),
            "expected_calibration_error",
        ),
        (
            "Risk-coverage area",
            confidence_risk.get("area_under_risk_coverage"),
            confidence_risk.get("n"),
            "risk_coverage_area",
        ),
    )
    confidence_cards = "".join(
        '<article class="metric-card">'
        f'<h3>{text(label)}</h3><p class="metric">{text(_fmt(value))}</p>'
        f'<p>n={text(sample_size if sample_size is not None else "—")}</p>'
        f'<p>95% source-cluster interval: {confidence_interval(interval_key)}</p></article>'
        for label, value, sample_size, interval_key in confidence_metrics
    )
    calibration_rows = []
    calibration_bins = confidence.get("bins") or []
    for item in calibration_bins:
        lower = item.get("lower_bound")
        upper = item.get("upper_bound")
        mean_confidence = item.get("mean_confidence")
        accuracy = item.get("accuracy")
        if not all(_finite_rate(value) for value in (lower, upper, mean_confidence, accuracy)):
            continue
        confidence_label = f"{_fmt(lower)}–{_fmt(upper)} confidence; n={text(item.get('n', '—'))}"
        calibration_rows.append(
            '<li class="calibration-row">'
            f'<span class="accuracy-label">{text(confidence_label)}</span>'
            '<span class="calibration-tracks">'
            f'<span class="calibration-track"><span class="calibration-fill" style="width:{min(100, max(0, mean_confidence * 100)):.2f}%"></span></span>'
            f'<span class="calibration-track observed"><span class="calibration-fill" style="width:{min(100, max(0, accuracy * 100)):.2f}%"></span></span>'
            '</span>'
            f'<span class="calibration-values">{rate(mean_confidence)} / {rate(accuracy)}</span>'
            '</li>'
        )
    if calibration_rows:
        confidence_chart = (
            '<ul class="calibration-chart" aria-label="Mean confidence and observed accuracy by confidence bin">'
            + "".join(calibration_rows)
            + '</ul><p class="legend"><span class="legend-confidence">Mean confidence</span>'
            '<span class="legend-observed">Observed accuracy</span></p>'
        )
    else:
        confidence_chart = '<p class="empty">No attempted answers have valid confidence values.</p>'
    confidence_html = (
        '<section class="panel" aria-labelledby="confidence-title">'
        '<h2 id="confidence-title" class="section-heading">Confidence reliability</h2>'
        '<p class="ci">Scores use attempted answers with valid confidence values. Lower Brier, calibration error, and risk-coverage area are better. Intervals resample source clusters.</p>'
        f'<div class="confidence-grid">{confidence_cards}</div>'
        '<h3 class="subheading">Confidence versus observed accuracy</h3>'
        '<p class="ci">Each row compares mean reported confidence with observed accuracy inside that bin.</p>'
        f'{confidence_chart}</section>'
    )

    def slice_table(
        title: str,
        heading: str,
        values: Any,
        *,
        display_name: Callable[[str], str] | None = None,
    ) -> str:
        if not isinstance(values, dict) or not values:
            return ""
        body = []
        for name, metrics in sorted(values.items()):
            if not isinstance(metrics, dict):
                continue
            shown_name = display_name(name) if display_name is not None else name
            body.append(
                "<tr>"
                f"<th scope=\"row\">{text(shown_name)}</th>"
                f"<td data-label=\"Answers\">{text(metrics.get('n', '—'))}</td>"
                f"<td data-label=\"Accuracy\">{rate(metrics.get('accuracy_all'))}</td>"
                f"<td data-label=\"Coverage\">{rate(metrics.get('coverage'))}</td>"
                f"<td data-label=\"Numeric MAE\">{text(_fmt(metrics.get('numeric_mae')))}</td>"
                "</tr>"
            )
        if not body:
            return ""
        return (
            f"<section class=\"report-section\"><h3>{text(title)}</h3>"
            f"<div class=\"table-scroll\" role=\"region\" aria-label=\"{text(heading)}\" tabindex=\"0\">"
            "<table><thead><tr><th scope=\"col\">Group</th><th scope=\"col\">Answers</th>"
            "<th scope=\"col\">Accuracy</th><th scope=\"col\">Coverage</th>"
            "<th scope=\"col\">Numeric MAE</th></tr></thead><tbody>"
            + "".join(body)
            + "</tbody></table></div></section>"
        )

    slices = scored.get("slices", {})
    task_table = slice_table("Task performance", "Task performance table", slices.get("task_family"))
    style_slices = slices.get("style_preset")
    style_table = slice_table(
        "Evaluation condition performance",
        "Evaluation condition performance table",
        style_slices,
        display_name=_condition_display_name,
    )
    style_rows = []
    if isinstance(style_slices, dict):
        for name, values in sorted(style_slices.items()):
            if not isinstance(values, dict):
                continue
            value = values.get("accuracy_all")
            shown_name = _condition_display_name(name)
            width = (
                min(max(float(value), 0.0), 1.0) * 100
                if _finite_rate(value)
                else 0.0
            )
            style_rows.append(
                '<li class="accuracy-row">'
                f'<span class="accuracy-label">{text(shown_name)}</span>'
                f'<span class="accuracy-track" aria-hidden="true"><span class="accuracy-fill" '
                f'style="width: {width:.2f}%"></span></span>'
                f'<span class="accuracy-value">{rate(value)}</span>'
                "</li>"
            )
    if style_rows:
        style_chart = (
            '<ul class="accuracy-chart" aria-label="Accuracy by evaluation condition">'
            + "".join(style_rows)
            + "</ul>"
        )
    else:
        style_chart = '<p class="empty">No evaluation-condition accuracy results are available.</p>'

    gallery_cards = []
    for row, _source_image in gallery_rows:
        filename = _gallery_filename(row["example_id"])
        # The chart alt text describes visible values when the gold specification is available.
        chart_spec = gold_by_id.get(row["example_id"], {}).get("chart_spec")
        alt_text = html.unescape(_chart_alt_text(row, chart_spec))
        decision = "Correct" if row.get("correct") else "Incorrect"
        gallery_cards.append(
            '<article class="case-card">'
            f'<img src="gallery/{text(filename)}" alt="{text(alt_text)}" loading="lazy">'
            f"<div class=\"case-copy\"><p class=\"case-tag\">{text(row.get('task_family'))} · "
            f"{text(row.get('chart_family'))} · {decision}</p>"
            f"<h3>{text(row.get('question'))}</h3>"
            f"<dl><div><dt>Expected</dt><dd>{text(row.get('expected_answer', row.get('gold')))}</dd></div>"
            f"<div><dt>Predicted</dt><dd>{text(row.get('prediction'))}</dd></div>"
            f"<div><dt>Confidence</dt><dd>{text(row.get('confidence'))}</dd></div></dl></div></article>"
        )
    gallery_html = "\n".join(gallery_cards) or '<p class="empty">No examples are available.</p>'
    gallery_description = (
        "Oracle examples are correct by construction because they read source answers. "
        "Use a model-run report to inspect prediction errors."
        if backend == "source-data-oracle-upper-bound"
        else "The gallery contains a deterministic sample of correct and incorrect answers. "
        "Use the Markdown report for full metric definitions and interpretation limits."
    )

    model = run.get("model_id") or "No model (fixture backend)"
    metadata = (
        ("Backend", backend),
        ("Control", run.get("control", "unknown")),
        ("Split", run.get("split", "unknown")),
        ("Charts", overall.get("charts", "—")),
        ("Answers", overall.get("n", "—")),
        ("Model", model),
    )
    metadata_html = "\n".join(
        f"<div><dt>{text(label)}</dt><dd>{text(value)}</dd></div>"
        for label, value in metadata
    )
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; object-src 'none'">
  <meta name="color-scheme" content="light">
  <title>ChartScope evaluation report</title>
  <style>
    :root {{ color-scheme: light; --ink: #172033; --muted: #536176; --line: #dbe2ec; --paper: #ffffff; --wash: #f5f7fb; --blue: #315ce8; --blue-soft: #eaf0ff; --amber: #fff5dc; --amber-line: #e9c565; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: var(--ink); background: var(--wash); font: 16px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    a {{ color: #2149c8; text-underline-offset: .18em; }}
    a:focus-visible, [tabindex="0"]:focus-visible {{ outline: 3px solid #123ba9; outline-offset: 3px; }}
    .skip-link {{ position: absolute; left: 1rem; top: -5rem; z-index: 2; padding: .65rem 1rem; background: white; border: 2px solid var(--blue); border-radius: .5rem; }}
    .skip-link:focus {{ top: 1rem; }}
    .shell {{ width: min(1160px, calc(100% - 2rem)); margin: 0 auto; }}
    header {{ padding: 2.4rem 0 1.5rem; }}
    .eyebrow {{ margin: 0 0 .4rem; color: var(--blue); font-size: .76rem; font-weight: 750; letter-spacing: .11em; text-transform: uppercase; }}
    h1 {{ margin: 0; font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.08; letter-spacing: -.04em; }}
    .lede {{ max-width: 68ch; margin: .8rem 0 1.1rem; color: var(--muted); }}
    .links {{ display: flex; flex-wrap: wrap; gap: .6rem 1.1rem; font-size: .92rem; }}
    main {{ padding-bottom: 4rem; }}
    .panel {{ margin: 1rem 0; padding: clamp(1rem, 3vw, 1.6rem); border: 1px solid var(--line); border-radius: 1rem; background: var(--paper); box-shadow: 0 4px 16px rgb(23 32 51 / 4%); }}
    .notice {{ margin: 1rem 0; padding: .9rem 1rem; border: 1px solid var(--amber-line); border-radius: .7rem; background: var(--amber); color: #3b2d0b; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem; }}
    .metric-card {{ min-width: 0; padding: 1rem; border: 1px solid var(--line); border-radius: .8rem; }}
    .metric-card h3 {{ margin: 0; color: var(--muted); font-size: .83rem; font-weight: 650; }}
    .metric-card .metric {{ margin: .25rem 0; color: var(--blue); font-size: clamp(1.7rem, 4vw, 2.4rem); font-weight: 750; letter-spacing: -.04em; }}
    .metric-card p:last-child {{ margin: .25rem 0 0; color: var(--muted); font-size: .83rem; }}
    .chart {{ margin: 1.2rem 0 0; padding: .5rem; border: 1px solid var(--line); border-radius: .8rem; background: var(--paper); }}
    .chart img {{ display: block; width: 100%; height: auto; }}
    .section-heading {{ margin: 0 0 1rem; font-size: clamp(1.25rem, 3vw, 1.65rem); letter-spacing: -.025em; }}
    .subheading {{ margin: 1.3rem 0 .6rem; font-size: 1.05rem; }}
    .meta {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem; margin: 1.2rem 0 0; }}
    .meta div {{ padding: .75rem .9rem; border-radius: .7rem; background: var(--wash); min-width: 0; }}
    dt {{ color: var(--muted); font-size: .76rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }}
    dd {{ margin: .15rem 0 0; overflow-wrap: anywhere; font-weight: 600; }}
    .ci {{ margin: .85rem 0 0; color: var(--muted); font-size: .92rem; }}
    .accuracy-chart {{ display: grid; gap: .65rem; margin: 1.2rem 0 0; padding: 0; list-style: none; }}
    .accuracy-row {{ display: grid; grid-template-columns: minmax(7rem, 12rem) minmax(3rem, 1fr) 3.5rem; gap: .75rem; align-items: center; }}
    .accuracy-label {{ overflow-wrap: anywhere; font-size: .9rem; font-weight: 650; }}
    .accuracy-track {{ display: block; height: .7rem; overflow: hidden; border-radius: 999px; background: #e7ecf3; }}
    .accuracy-fill {{ display: block; height: 100%; border-radius: inherit; background: var(--blue); }}
    .accuracy-value {{ text-align: right; font-size: .9rem; font-variant-numeric: tabular-nums; font-weight: 700; }}
    .confidence-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem; }}
    .calibration-chart {{ display: grid; gap: .65rem; margin: 1.2rem 0 0; padding: 0; list-style: none; }}
    .calibration-row {{ display: grid; grid-template-columns: minmax(9rem, 13rem) minmax(5rem, 1fr) minmax(5.5rem, 6rem); gap: .75rem; align-items: center; }}
    .calibration-tracks {{ display: grid; gap: .25rem; }}
    .calibration-track {{ display: block; height: .42rem; overflow: hidden; border-radius: 999px; background: #e7ecf3; }}
    .calibration-fill {{ display: block; height: 100%; border-radius: inherit; background: var(--blue); }}
    .calibration-track.observed .calibration-fill {{ background: #198754; }}
    .calibration-values {{ text-align: right; font-size: .86rem; font-variant-numeric: tabular-nums; font-weight: 700; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: .5rem 1rem; margin: .7rem 0 0; color: var(--muted); font-size: .82rem; }}
    .legend span::before {{ content: ""; display: inline-block; width: .65rem; height: .65rem; margin-right: .35rem; border-radius: 50%; background: var(--blue); }}
    .legend .legend-observed::before {{ background: #198754; }}
    .table-scroll {{ overflow-x: auto; border: 1px solid var(--line); border-radius: .7rem; }}
    table {{ width: 100%; border-collapse: collapse; text-align: left; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: .7rem .8rem; border-bottom: 1px solid var(--line); white-space: nowrap; }}
    tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: 0; }}
    thead th {{ background: var(--wash); color: var(--muted); font-size: .78rem; }}
    tbody th {{ font-weight: 650; }}
    .cases {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }}
    .case-card {{ min-width: 0; overflow: hidden; border: 1px solid var(--line); border-radius: .8rem; background: var(--paper); }}
    .case-card img {{ display: block; width: 100%; max-height: 360px; object-fit: contain; background: #f8f9fb; }}
    .case-copy {{ padding: 1rem; }}
    .case-tag {{ margin: 0 0 .35rem; color: var(--muted); font-size: .76rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }}
    .case-copy h3 {{ margin: 0 0 .8rem; overflow-wrap: anywhere; font-size: 1rem; }}
    .case-copy dl {{ display: grid; gap: .55rem; margin: 0; }}
    .case-copy dl div {{ display: grid; grid-template-columns: 6rem minmax(0, 1fr); gap: .6rem; }}
    .case-copy dd {{ font-weight: 500; }}
    .empty, .limits {{ color: var(--muted); }}
    footer {{ padding: 1.1rem 0 2rem; color: var(--muted); font-size: .85rem; }}
    @media (max-width: 760px) {{ .metric-grid, .confidence-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .meta {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .cases {{ grid-template-columns: 1fr; }} }}
    @media (max-width: 600px) {{
      .confidence-grid {{ grid-template-columns: 1fr; }}
      .table-scroll {{ overflow: visible; border: 0; }}
      table, tbody {{ display: block; width: 100%; }}
      thead {{ position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }}
      tbody {{ display: grid; gap: .65rem; }}
      tbody tr {{ display: block; padding: .45rem .75rem; border: 1px solid var(--line); border-radius: .65rem; background: var(--paper); }}
      tbody th {{ display: block; padding: .35rem 0 .55rem; border-bottom: 1px solid var(--line); white-space: normal; }}
      tbody td {{ display: grid; grid-template-columns: minmax(5.5rem, .8fr) minmax(0, 1.2fr); gap: .75rem; padding: .4rem 0; border: 0; text-align: right; white-space: normal; overflow-wrap: anywhere; }}
      tbody td::before {{ content: attr(data-label); color: var(--muted); font-size: .78rem; font-weight: 650; text-align: left; }}
      .calibration-row {{ grid-template-columns: minmax(6rem, .9fr) minmax(3rem, 1fr) minmax(4.5rem, .7fr); gap: .45rem; }}
    }}
    @media (max-width: 420px) {{ .shell {{ width: min(calc(100% - 1rem), 1160px); }} .metric-grid {{ gap: .5rem; }} .metric-card {{ padding: .75rem; }} .meta {{ gap: .5rem; }} .case-copy dl div {{ grid-template-columns: 5rem minmax(0, 1fr); }} }}
  </style>
</head>
<body>
  <a class="skip-link" href="#main">Skip to report</a>
  <header class="shell">
    <p class="eyebrow">ChartScope · Local benchmark</p>
    <h1>Evaluation report</h1>
    <p class="lede">A concise view of chart-reading results, with the full audit trail and per-example scores available alongside this page.</p>
    <nav class="links" aria-label="Report files"><a href="report.md">Full Markdown report</a><a href="metrics.json">Run metrics</a><a href="scored_examples.jsonl">Per-question scores</a><a href="summary.svg">Summary graphic (SVG)</a><a href="artifact-manifest.json">Integrity manifest</a></nav>
    {evidence_note}
  </header>
  <main id="main" class="shell">
    <section class="panel" aria-labelledby="overview-title">
      <h2 id="overview-title" class="section-heading">Overview</h2>
      <div class="metric-grid">{card_html}</div>
      <p class="ci"><strong>95% source-cluster interval for all-answer accuracy:</strong> {text(interval_text)}</p>
      <h3 class="subheading">Accuracy by evaluation condition</h3>
      <p class="ci">All-question accuracy, including required abstentions. Conditions include visual-style variants and a doubled-value stress condition. The full comparison table follows below.</p>
      {style_chart}
      <h3 class="subheading">Run details</h3>
      <dl class="meta">{metadata_html}</dl>
    </section>
    <section class="panel" aria-labelledby="breakdown-title">
      <h2 id="breakdown-title" class="section-heading">Performance breakdown</h2>
      {task_table}
      {style_table}
    </section>
    {confidence_html}
    <section class="panel" aria-labelledby="examples-title">
      <h2 id="examples-title" class="section-heading">Example answers</h2>
      <p class="lede">{text(gallery_description)}</p>
      <div class="cases">{gallery_html}</div>
    </section>
    <section class="panel" aria-labelledby="limits-title">
      <h2 id="limits-title" class="section-heading">Interpretation</h2>
      <p class="limits">This benchmark measures its declared chart families, tasks, visual styles, and evaluation split. It does not establish performance on all real-world charts. Confidence and bootstrap intervals have the limits stated in the full report.</p>
    </section>
  </main>
  <footer class="shell">Generated locally by ChartScope. This page makes no network requests.</footer>
</body>
</html>
'''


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
        f"| Evaluation conditions (style and value-scale presets) | {overall['style_presets']} |",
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
    lines.extend(["", "## Chart-family and evaluation-condition slices", "", "### Chart family", "", "| Family | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
    for name, values in scored["slices"]["chart_family"].items():
        lines.append(f"| {name} | {values['n']} | {_fmt(values['accuracy_all'])} | {_fmt(values['coverage'])} |")
    lines.extend(["", "### Evaluation condition preset", "", "| Condition | n | Accuracy (all) | Coverage |", "|---|---:|---:|---:|"])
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
        "This is a controlled synthetic benchmark. It measures the tested generator, visual-style and value-scale conditions, tasks, image transformations, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. The image-quality stress conditions use synthetic raster degradation and do not represent every screenshot pipeline. The answerability suite covers three chart families and three question types, but it does not cover every chart form, question type, or ambiguous evidence pattern. Confidence is self-reported; Brier score, expected calibration error, and risk-coverage are conditional on attempted answers. Expected calibration error depends on the bin count and sample size, so inspect its bin counts and per-condition results. Risk-coverage is not a calibrated probability or a deployment guarantee. Bootstrap intervals are conditional on the included source groups, visual-style and value-scale conditions, and stress conditions; inspect independent cluster counts.",
        "",
        "Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.",
    ])
    report_path = out / "report.md"
    write_text_atomically(out / "metrics.json", metrics_text)
    write_text_atomically(out / "scored_examples.jsonl", scored_examples_text)
    write_text_atomically(out / "summary.svg", _summary_svg(scored))
    write_text_atomically(report_path, "\n".join(lines) + "\n")
    write_text_atomically(out / "report.html", _html_report(scored, gallery_rows, gold_by_id))
    _write_report_integrity_manifest(out)
    return report_path


def write_saved_report_views(output_dir: str | Path) -> tuple[Path, Path]:
    """Rebuild the HTML and SVG views from saved report data without rescoring."""
    out = Path(output_dir)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("saved report path must be a real directory")
    for name in ("metrics.json", "scored_examples.jsonl", "report.md", "gallery"):
        source = out / name
        if source.is_symlink():
            raise ValueError(f"saved report input must not be a symlink: {name}")
        if not source.exists():
            raise ValueError(f"saved report is missing {name}")
        if name != "gallery" and not source.is_file():
            raise ValueError(f"saved report input must be a regular file: {name}")
    gallery_dir = out / "gallery"
    if gallery_dir.is_symlink() or not gallery_dir.is_dir():
        raise ValueError("saved report gallery path must be a real directory")
    for name in ("report.html", "summary.svg"):
        target = out / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"saved report output must be a regular file: {name}")

    manifest_path = out / _REPORT_INTEGRITY_NAME
    if manifest_path.exists() or manifest_path.is_symlink():
        integrity = _verify_report_integrity(
            out,
            allow_missing=frozenset({"report.html", "summary.svg"}),
            skip_hashes=frozenset({"report.html", "summary.svg"}),
        )
        if not integrity["passed"]:
            detail = "; ".join(integrity["errors"])
            raise ValueError(f"saved report integrity check failed: {detail}")

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (out / "scored_examples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not isinstance(metrics, dict) or not isinstance(metrics.get("run"), dict):
        raise ValueError("saved report metrics have an invalid structure")
    if not isinstance(metrics.get("overall"), dict) or not isinstance(metrics.get("slices"), dict):
        raise ValueError("saved report metrics have an invalid structure")
    scored = {**metrics, "rows": rows}
    gallery_rows = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("example_id"), str):
            raise ValueError("saved report contains an invalid scored row")
        image = gallery_dir / _gallery_filename(row["example_id"])
        if image.is_file() and not image.is_symlink():
            gallery_rows.append((row, image))
    if not gallery_rows:
        raise ValueError("saved report has no gallery images that match its scored rows")

    svg_path = out / "summary.svg"
    html_path = out / "report.html"
    svg_text = _summary_svg(scored)
    html_text = _html_report(scored, gallery_rows, {})
    write_text_atomically(svg_path, svg_text)
    write_text_atomically(html_path, html_text)
    _write_report_integrity_manifest(out)
    return html_path, svg_path

