"""Score MinerU chart-region proposals against reviewed PDF crop boxes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .dataset import read_jsonl
from .pdf_corpus import MAX_PDF_BYTES, SAFE_CROP_ID, _validate_record

DEFAULT_IOU_THRESHOLDS = (0.5, 0.75)
DEFAULT_DOCUMENT_BOOTSTRAP_DRAWS = 2000
DEFAULT_DOCUMENT_BOOTSTRAP_SEED = 20270101
MAX_DOCUMENT_BOOTSTRAP_DRAWS = 100_000
MAX_MANIFEST_BYTES = 50 * 1024 * 1024
MINERU_PAGE_ROUNDING_TOLERANCE_PT = 0.5
MIDDLE_SCHEMA = "docvortex.middle"
MIDDLE_SCHEMA_VERSION = "2.1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(
    path: str | Path, *, allow_empty: bool
) -> tuple[Path, list[dict[str, Any]]]:
    manifest = Path(path).resolve(strict=True)
    if not manifest.is_file() or manifest.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"Manifest is missing, not a file, or exceeds {MAX_MANIFEST_BYTES // (1024 * 1024)} MiB"
        )
    try:
        rows = read_jsonl(manifest)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Manifest is not valid UTF-8 JSONL: {exc}") from exc
    if not rows and not allow_empty:
        raise ValueError(
            "Reviewed annotation manifest must contain at least one chart region"
        )
    return manifest.parent.resolve(strict=True), rows


def _source_pdf(root: Path, record: dict[str, Any], line: int) -> Path:
    value = record.get("source_pdf")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Manifest row {line} source_pdf must be a non-empty relative path"
        )
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(
            f"Manifest row {line} source_pdf must be relative to the manifest"
        )
    try:
        source = (root / relative).resolve(strict=True)
        source.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Manifest row {line} source_pdf is missing or escapes the manifest directory"
        ) from exc
    if not source.is_file() or source.stat().st_size > MAX_PDF_BYTES:
        raise ValueError(
            f"Manifest row {line} PDF is missing, not a file, or exceeds 100 MiB"
        )
    return source


def _box(value: Any, *, label: str) -> tuple[float, float, float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in value
        )
    ):
        raise ValueError(f"{label} bbox_points must contain four finite numbers")
    box = tuple(float(v) for v in value)
    if box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(
            f"{label} bbox_points must have positive area and non-negative coordinates"
        )
    return box


def _iou(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _validate_candidate(
    record: dict[str, Any], line: int
) -> tuple[str, int, tuple[float, float, float, float], str, str, str, str]:
    if not isinstance(record, dict):
        raise ValueError(f"Candidate row {line} must be a JSON object")
    crop_id = record.get("crop_id")
    if not isinstance(crop_id, str) or not SAFE_CROP_ID.fullmatch(crop_id):
        raise ValueError(
            f"Candidate row {line} crop_id must be a safe 1-128 character identifier"
        )
    page = record.get("page_index")
    if type(page) is not int or page < 0:
        raise ValueError(
            f"Candidate row {line} page_index must be a non-negative integer"
        )
    source = record.get("candidate_source")
    if (
        not isinstance(source, dict)
        or source.get("tool") != "MinerU"
        or source.get("schema") != MIDDLE_SCHEMA
        or source.get("schema_version") != MIDDLE_SCHEMA_VERSION
        or type(source.get("block_index")) is not int
        or source["block_index"] < 0
    ):
        raise ValueError(
            f"Candidate row {line} must identify a MinerU Middle JSON 2.1 block"
        )
    block_type = source.get("block_type")
    if not isinstance(block_type, str) or block_type not in {"chart", "image"}:
        raise ValueError(
            f"Candidate row {line} MinerU block_type must be chart or image"
        )
    crop_extent = source.get("crop_extent", "unknown")
    if not isinstance(crop_extent, str) or crop_extent not in {
        "body",
        "group",
        "unknown",
    }:
        raise ValueError(
            f"Candidate row {line} MinerU crop_extent must be body or group"
        )
    mineru_version = source.get("mineru_version", "unknown")
    if (
        not isinstance(mineru_version, str)
        or not mineru_version.strip()
        or len(mineru_version) > 64
    ):
        raise ValueError(
            f"Candidate row {line} MinerU version must be a non-empty string of at most 64 characters"
        )
    mineru_tier = source.get("mineru_tier", "unknown")
    if not isinstance(mineru_tier, str) or mineru_tier not in {
        "flash",
        "basic",
        "standard",
        "advanced",
        "unknown",
    }:
        raise ValueError(
            f"Candidate row {line} MinerU tier must be flash, basic, standard, advanced, or unknown"
        )
    return (
        crop_id,
        page,
        _box(record.get("bbox_points"), label=f"Candidate row {line}"),
        block_type,
        crop_extent,
        mineru_version.strip(),
        mineru_tier,
    )


def _maximum_matching(
    edges: list[list[tuple[int, float]]], candidate_count: int
) -> list[tuple[int, int, float]]:
    """Maximize match count, then total IoU, with stable row and column order."""
    truth_count = len(edges)
    if not truth_count:
        return []
    column_count = candidate_count + truth_count
    match_bonus = min(truth_count, candidate_count) + 1.0
    weights = [[0.0] * column_count for _ in range(truth_count)]
    overlaps: dict[tuple[int, int], float] = {}
    for truth_index, choices in enumerate(edges):
        for candidate_index, overlap in choices:
            weights[truth_index][candidate_index] = match_bonus + overlap
            overlaps[(truth_index, candidate_index)] = overlap

    # Hungarian assignment minimizes cost. Dummy columns allow unmatched truth rows.
    max_weight = match_bonus + 1.0
    costs = [[max_weight - weight for weight in row] for row in weights]
    row_potential = [0.0] * (truth_count + 1)
    column_potential = [0.0] * (column_count + 1)
    assigned_row = [0] * (column_count + 1)
    previous_column = [0] * (column_count + 1)

    for row in range(1, truth_count + 1):
        assigned_row[0] = row
        current_column = 0
        minimum_cost = [math.inf] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[current_column] = True
            current_row = assigned_row[current_column]
            delta = math.inf
            next_column = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                reduced_cost = (
                    costs[current_row - 1][column - 1]
                    - row_potential[current_row]
                    - column_potential[column]
                )
                if reduced_cost < minimum_cost[column]:
                    minimum_cost[column] = reduced_cost
                    previous_column[column] = current_column
                if minimum_cost[column] < delta:
                    delta = minimum_cost[column]
                    next_column = column
            for column in range(column_count + 1):
                if used[column]:
                    row_potential[assigned_row[column]] += delta
                    column_potential[column] -= delta
                else:
                    minimum_cost[column] -= delta
            current_column = next_column
            if assigned_row[current_column] == 0:
                break
        while True:
            next_column = previous_column[current_column]
            assigned_row[current_column] = assigned_row[next_column]
            current_column = next_column
            if current_column == 0:
                break

    result = []
    for column in range(1, candidate_count + 1):
        row = assigned_row[column]
        if row and (row - 1, column - 1) in overlaps:
            result.append((row - 1, column - 1, overlaps[(row - 1, column - 1)]))
    return result


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 8) if denominator else None


def _score_group(
    truth: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    threshold: float,
    *,
    typed: bool,
) -> dict[str, Any]:
    edges: list[list[tuple[int, float]]] = []
    for gold in truth:
        choices = []
        for index, candidate in enumerate(candidates):
            if typed and candidate["block_type"] != "chart":
                continue
            overlap = _iou(gold["bbox"], candidate["bbox"])
            if overlap >= threshold:
                choices.append((index, overlap))
        choices.sort(key=lambda item: (-item[1], candidates[item[0]]["crop_id"]))
        edges.append(choices)
    matched = _maximum_matching(edges, len(candidates))
    tp = len(matched)
    fp = len(candidates) - tp
    fn = len(truth) - tp
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 8)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision == 0 or recall == 0 else None)
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_mean_iou": round(sum(overlap for _, _, overlap in matched) / tp, 8)
        if tp
        else None,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(row["true_positives"] for row in rows)
    fp = sum(row["false_positives"] for row in rows)
    fn = sum(row["false_negatives"] for row in rows)
    precision, recall = _safe_ratio(tp, tp + fp), _safe_ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 8)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision == 0 or recall == 0 else None)
    )
    eligible = [
        row for row in rows if row["precision"] is not None or row["recall"] is not None
    ]
    matched_iou_sum = sum(
        row["matched_mean_iou"] * row["true_positives"]
        for row in rows
        if row["matched_mean_iou"] is not None
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_mean_iou": round(matched_iou_sum / tp, 8) if tp else None,
        "macro_page_f1": round(
            sum(row["f1"] or 0.0 for row in eligible) / len(eligible), 8
        )
        if eligible
        else None,
    }


def _macro_f1(rows: list[dict[str, Any]]) -> float | None:
    eligible = [row["f1"] for row in rows if row["f1"] is not None]
    return round(sum(eligible) / len(eligible), 8) if eligible else None


def _document_cluster_bootstrap(
    document_scores: list[dict[str, Any]], *, draws: int, seed: int
) -> dict[str, Any]:
    document_scores = [
        document for document in document_scores if document["geometry_only_pages"]
    ]
    modes = ("geometry_only", "mineru_chart_type_only")
    metrics = (
        "precision",
        "recall",
        "f1",
        "matched_mean_iou",
        "macro_page_f1",
        "macro_document_f1",
    )
    result: dict[str, Any] = {
        "method": "source-document cluster percentile bootstrap; each sampled PDF keeps all its evaluated pages",
        "draws": draws,
        "seed": seed,
        "clusters": len(document_scores),
        "intervals_95": {mode: {} for mode in modes},
    }
    if len(document_scores) < 2:
        result["reason"] = "at least two independent source PDFs are required"
        for mode in modes:
            result["intervals_95"][mode] = {metric: None for metric in metrics}
        return result

    rng = random.Random(seed)
    estimates = {mode: {metric: [] for metric in metrics} for mode in modes}
    for _ in range(draws):
        sample = [
            document_scores[rng.randrange(len(document_scores))]
            for _ in document_scores
        ]
        for mode in modes:
            page_scores = [
                page_score
                for document in sample
                for page_score in document[f"{mode}_pages"]
            ]
            aggregate = _aggregate(page_scores)
            aggregate["macro_document_f1"] = _macro_f1(
                [document[mode] for document in sample]
            )
            for metric in metrics:
                value = aggregate[metric]
                if value is not None:
                    estimates[mode][metric].append(value)

    for mode in modes:
        for metric in metrics:
            values = estimates[mode][metric]
            interval = None
            if len(values) == draws:
                values.sort()
                interval = [
                    values[int(0.025 * (draws - 1))],
                    values[int(0.975 * (draws - 1))],
                ]
            result["intervals_95"][mode][metric] = {
                "ci95": interval,
                "valid_draws": len(values),
                "reason": (
                    None
                    if interval is not None
                    else "metric is undefined in one or more document resamples"
                ),
            }
    return result


def score_pdf_detection(
    gold_manifest: str | Path,
    candidate_manifest: str | Path,
    *,
    thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
    source_pdfs: tuple[str | Path, ...] = (),
    bootstrap_draws: int = DEFAULT_DOCUMENT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_DOCUMENT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare reviewed chart boxes with MinerU proposals without exposing source paths."""
    if not thresholds or any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or not 0 < v <= 1
        for v in thresholds
    ):
        raise ValueError(
            "IoU thresholds must be a non-empty list of finite values in (0, 1]"
        )
    normalized_thresholds = tuple(sorted({float(v) for v in thresholds}))
    if (
        type(bootstrap_draws) is not int
        or not 100 <= bootstrap_draws <= MAX_DOCUMENT_BOOTSTRAP_DRAWS
    ):
        raise ValueError(
            f"bootstrap_draws must be an integer from 100 to {MAX_DOCUMENT_BOOTSTRAP_DRAWS}"
        )
    if type(bootstrap_seed) is not int or not 0 <= bootstrap_seed <= 2**32 - 1:
        raise ValueError("bootstrap_seed must be an integer from 0 to 4294967295")
    gold_root, gold_rows = _read_rows(gold_manifest, allow_empty=True)
    candidate_root, candidate_rows = _read_rows(candidate_manifest, allow_empty=True)

    truth_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    candidate_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    document_hashes: set[str] = set()
    gold_document_hashes: set[str] = set()
    explicitly_listed_hashes: set[str] = set()
    source_pages: dict[str, dict[int, tuple[float, float]]] = {}
    source_splits: dict[str, str] = {}
    gold_ids: set[str] = set()
    candidate_ids: set[str] = set()
    candidate_crop_extents: set[str] = set()
    candidate_mineru_versions: set[str] = set()
    candidate_mineru_tiers: set[str] = set()

    for line, record in enumerate(gold_rows, 1):
        _validate_record(record, line)
        if record["crop_id"] in gold_ids:
            raise ValueError(
                f"Duplicate crop_id in reviewed annotations: {record['crop_id']}"
            )
        gold_ids.add(record["crop_id"])
        source_path = _source_pdf(gold_root, record, line)
        digest = _sha256(source_path)
        if digest not in source_pages:
            source_pages[digest] = _pdf_page_dimensions(source_path)
        _check_source_row(record, line, digest, source_pages, source_splits, "gold")
        gold_box = _box(record["bbox_points"], label=f"Gold row {line}")
        gold_box = _clip_box_to_page(
            record["page_index"], gold_box, source_pages[digest], line
        )
        document_hashes.add(digest)
        gold_document_hashes.add(digest)
        truth_by_page[(digest, record["page_index"])].append(
            {
                "crop_id": record["crop_id"],
                "bbox": _box(record["bbox_points"], label=f"Gold row {line}"),
            }
        )

    for line, record in enumerate(candidate_rows, 1):
        (
            crop_id,
            page,
            bbox,
            block_type,
            crop_extent,
            mineru_version,
            mineru_tier,
        ) = _validate_candidate(record, line)
        candidate_crop_extents.add(crop_extent)
        known_extents = candidate_crop_extents & {"body", "group"}
        if len(known_extents) > 1:
            raise ValueError(
                "Candidate manifest mixes body and group crop extents; score them in separate runs"
            )
        candidate_mineru_versions.add(mineru_version)
        if len(candidate_mineru_versions) > 1:
            raise ValueError(
                "Candidate manifest mixes MinerU versions; score them in separate runs"
            )
        candidate_mineru_tiers.add(mineru_tier)
        if len(candidate_mineru_tiers) > 1:
            raise ValueError(
                "Candidate manifest mixes MinerU tiers; score them in separate runs"
            )
        if crop_id in candidate_ids:
            raise ValueError(f"Duplicate crop_id in MinerU candidates: {crop_id}")
        candidate_ids.add(crop_id)
        source_path = _source_pdf(candidate_root, record, line)
        digest = _sha256(source_path)
        if digest not in source_pages:
            source_pages[digest] = _pdf_page_dimensions(source_path)
        _check_source_row(
            record, line, digest, source_pages, source_splits, "candidate"
        )
        bbox = _clip_box_to_page(
            page,
            bbox,
            source_pages[digest],
            line,
            tolerance=MINERU_PAGE_ROUNDING_TOLERANCE_PT,
        )
        document_hashes.add(digest)
        candidate_by_page[(digest, page)].append(
            {"crop_id": crop_id, "bbox": bbox, "block_type": block_type}
        )

    for value in source_pdfs:
        source = Path(value).resolve(strict=True)
        if not source.is_file() or source.stat().st_size > MAX_PDF_BYTES:
            raise ValueError(
                "Listed source PDF is missing, not a file, or exceeds 100 MiB"
            )
        digest = _sha256(source)
        if digest not in source_pages:
            source_pages[digest] = _pdf_page_dimensions(source)
        document_hashes.add(digest)
        explicitly_listed_hashes.add(digest)

    if not document_hashes:
        raise ValueError(
            "At least one reviewed source PDF is required in a manifest or --source-pdf"
        )

    candidate_document_hashes = {digest for digest, _ in candidate_by_page}
    unreviewed_candidate_docs = (
        candidate_document_hashes - gold_document_hashes - explicitly_listed_hashes
    )
    if unreviewed_candidate_docs:
        raise ValueError(
            "MinerU proposals reference a source PDF with no reviewed chart boxes; list it with --source-pdf only when all pages were reviewed"
        )

    # Identical source bytes are the document identity. Hashes stay internal to this process.
    for group in (*truth_by_page.values(), *candidate_by_page.values()):
        group.sort(key=lambda item: item["crop_id"])
    pages = sorted(set(truth_by_page) | set(candidate_by_page))
    threshold_results: list[dict[str, Any]] = []
    document_threshold_scores: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for threshold in normalized_thresholds:
        geometry_pages: list[dict[str, Any]] = []
        chart_type_pages: list[dict[str, Any]] = []
        document_scores: list[dict[str, Any]] = []
        document_score_details: list[dict[str, Any]] = []
        for digest, page_index in pages:
            truth = truth_by_page.get((digest, page_index), [])
            candidates = candidate_by_page.get((digest, page_index), [])
            geometry = _score_group(truth, candidates, threshold, typed=False)
            chart_typed = _score_group(truth, candidates, threshold, typed=True)
            geometry_pages.append(geometry)
            chart_type_pages.append(chart_typed)
        for ordinal, digest in enumerate(sorted(document_hashes), 1):
            doc_pages = [
                page_index
                for source_digest, page_index in pages
                if source_digest == digest
            ]
            truth = [
                item
                for page_index in doc_pages
                for item in truth_by_page.get((digest, page_index), [])
            ]
            candidates = [
                item
                for page_index in doc_pages
                for item in candidate_by_page.get((digest, page_index), [])
            ]
            geometry_page_scores = [
                _score_group(
                    truth_by_page.get((digest, page_index), []),
                    candidate_by_page.get((digest, page_index), []),
                    threshold,
                    typed=False,
                )
                for page_index in doc_pages
            ]
            typed_page_scores = [
                _score_group(
                    truth_by_page.get((digest, page_index), []),
                    candidate_by_page.get((digest, page_index), []),
                    threshold,
                    typed=True,
                )
                for page_index in doc_pages
            ]
            geometry_document = _aggregate(geometry_page_scores)
            typed_document = _aggregate(typed_page_scores)
            document_scores.append(
                {
                    "document_id": f"document-{ordinal:03d}",
                    "geometry_only": geometry_document,
                    "mineru_chart_type_only": typed_document,
                }
            )
            document_score_details.append(
                {
                    "geometry_only": geometry_document,
                    "mineru_chart_type_only": typed_document,
                    "geometry_only_pages": geometry_page_scores,
                    "mineru_chart_type_only_pages": typed_page_scores,
                }
            )
            document_threshold_scores[f"document-{ordinal:03d}"].append(
                {
                    "iou_threshold": threshold,
                    "geometry_only": geometry_document,
                    "mineru_chart_type_only": typed_document,
                }
            )
        geometry_aggregate = _aggregate(geometry_pages)
        typed_aggregate = _aggregate(chart_type_pages)
        geometry_aggregate["macro_document_f1"] = _macro_f1(
            [item["geometry_only"] for item in document_scores]
        )
        typed_aggregate["macro_document_f1"] = _macro_f1(
            [item["mineru_chart_type_only"] for item in document_scores]
        )
        threshold_results.append(
            {
                "iou_threshold": threshold,
                "geometry_only": geometry_aggregate,
                "mineru_chart_type_only": typed_aggregate,
                "document_cluster_bootstrap": _document_cluster_bootstrap(
                    document_score_details, draws=bootstrap_draws, seed=bootstrap_seed
                ),
            }
        )

    per_document: list[dict[str, Any]] = []
    for ordinal, digest in enumerate(sorted(document_hashes), 1):
        pages_for_document = sorted(
            {page for source_digest, page in pages if source_digest == digest}
        )
        counts = {
            "document_id": f"document-{ordinal:03d}",
            "page_count_with_regions_or_candidates": len(pages_for_document),
            "source_pdf_page_count": len(source_pages[digest]),
            "reviewed_chart_regions": sum(
                len(truth_by_page.get((digest, page), []))
                for page in pages_for_document
            ),
            "mineru_candidates": sum(
                len(candidate_by_page.get((digest, page), []))
                for page in pages_for_document
            ),
        }
        counts["threshold_results"] = document_threshold_scores[counts["document_id"]]
        per_document.append(counts)

    return {
        "schema_version": 1,
        "task": "pdf_chart_region_detection",
        "candidate_crop_extent": next(iter(candidate_crop_extents))
        if len(candidate_crop_extents) == 1
        else "unknown",
        "mineru_version": next(iter(candidate_mineru_versions))
        if len(candidate_mineru_versions) == 1
        else "unknown",
        "mineru_tier": next(iter(candidate_mineru_tiers))
        if len(candidate_mineru_tiers) == 1
        else "unknown",
        "matching": "maximum-cardinality one-to-one bipartite matching, then maximum total IoU; ties use stable crop_id order; edges require IoU >= threshold",
        "coordinate_system": "PDF page points in displayed orientation; page_index is zero-based",
        "candidate_edge_tolerance_points": MINERU_PAGE_ROUNDING_TOLERANCE_PT,
        "documents_are_grouped_by": "source PDF SHA-256 (digest not written to report)",
        "document_count": len(document_hashes),
        "fully_empty_source_document_count": len(
            document_hashes - gold_document_hashes - candidate_document_hashes
        ),
        "explicitly_listed_documents_without_chart_annotations": sum(
            1
            for digest in explicitly_listed_hashes
            if digest not in gold_document_hashes
        ),
        "page_group_count": len(pages),
        "document_cluster_bootstrap": {
            "draws": bootstrap_draws,
            "seed": bootstrap_seed,
            "unit": "source PDF; all pages and regions from a selected PDF stay together",
            "interval": "two-sided 95% percentile interval",
        },
        "threshold_results": threshold_results,
        "documents": per_document,
        "limitations": [
            "Document bootstrap intervals describe resampling sensitivity in this reviewed corpus. At least two independent source PDFs are required, and a small document count can produce unstable intervals.",
            "Reviewed annotations must cover every chart in every source document. Use --source-pdf to include a fully reviewed document with no chart annotations or proposals.",
            "Geometry-only scores accept image proposals that overlap a reviewed chart. Chart-type-only scores accept only MinerU blocks labeled chart.",
            "IoU scores depend on consistent human crop-boundary rules. They measure proposal localization, not chart interpretation.",
            "The report contains no source path, URL, document text, crop pixels, or source digest. Keep the local inputs and report private when required by source terms.",
        ],
    }


def _pdf_page_dimensions(path: Path) -> dict[int, tuple[float, float]]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF detection scoring needs the optional dependency: install with `uv sync --extra pdf`"
        ) from exc
    try:
        with pymupdf.open(path) as document:
            if not document.is_pdf:
                raise ValueError("Source is not a PDF")
            dimensions = {}
            for page_index, page in enumerate(document):
                dimensions[page_index] = (
                    float(page.rect.width),
                    float(page.rect.height),
                )
            return dimensions
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Cannot read source PDF page geometry: {path.name}") from exc


def _check_source_row(
    record: dict[str, Any],
    line: int,
    digest: str,
    pages: dict[str, dict[int, tuple[float, float]]],
    splits: dict[str, str],
    source_label: str,
) -> None:
    page_index = record.get("page_index")
    if page_index not in pages[digest]:
        raise ValueError(
            f"{source_label.title()} row {line} page_index is outside the source PDF"
        )
    split = record.get("split")
    if not isinstance(split, str) or split not in {"dev", "eval"}:
        raise ValueError(f"{source_label.title()} row {line} split must be dev or eval")
    if digest in splits and splits[digest] != split:
        raise ValueError(
            "The same source PDF cannot appear in both dev and eval splits"
        )
    splits[digest] = split


def _clip_box_to_page(
    page_index: int,
    box: tuple[float, float, float, float],
    pages: dict[int, tuple[float, float]],
    line: int,
    *,
    tolerance: float = 0.0,
) -> tuple[float, float, float, float]:
    width, height = pages[page_index]
    if box[2] > width + tolerance or box[3] > height + tolerance:
        raise ValueError(
            f"Manifest row {line} bbox_points extends beyond the source PDF page"
        )
    clipped = (box[0], box[1], min(box[2], width), min(box[3], height))
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError(
            f"Manifest row {line} bbox_points is outside the source PDF page"
        )
    return clipped


def write_pdf_detection_report(result: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish metrics and document counts together without replacing existing files."""
    root = Path(output_dir).absolute()
    if root.is_symlink() or (
        root.exists() and (not root.is_dir() or any(root.iterdir()))
    ):
        raise ValueError(
            f"Output directory must be new or empty and must not be a symlink: {root}"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{root.name}.chartscope-", dir=root.parent
    ) as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        (stage / "metrics.json").write_text(
            json.dumps({k: v for k, v in result.items() if k != "documents"}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        with (stage / "documents.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            for row in result["documents"]:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Output directory must be empty: {root}")
        os.replace(stage, root)
    return root / "metrics.json"
