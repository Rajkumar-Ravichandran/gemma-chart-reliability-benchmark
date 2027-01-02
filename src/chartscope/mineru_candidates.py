"""Prepare reviewed ChartScope crop rows from MinerU Middle JSON 2.1."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .pdf_corpus import _safe_source_url

MAX_MIDDLE_JSON_BYTES = 50 * 1024 * 1024
MIDDLE_SCHEMA = "docvortex.middle"
MIDDLE_SCHEMA_VERSION = "2.1"
VISUAL_BODY_TYPES = {"chart": "chart_body", "image": "image_body"}


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"MinerU {label} must be an object")
    return value


def _page_number(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"MinerU {label} must be a non-negative integer")
    return value


def _page_dimensions(value: Any, page_index: int) -> tuple[float, float]:
    page = _mapping(value, f"layout page {page_index}")
    width = page.get("width_pt")
    height = page.get("height_pt")
    if any(
        not _finite_number(item)
        or item <= 0
        for item in (width, height)
    ):
        raise ValueError(
            f"MinerU layout page {page_index} needs positive finite width_pt and height_pt"
        )
    return float(width), float(height)


def _normalized_bbox(value: Any, label: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"MinerU {label} bbox must contain four normalized values")
    if any(
        not _finite_number(item)
        for item in value
    ):
        raise ValueError(f"MinerU {label} bbox values must be finite numbers")
    x0, y0, x1, y1 = (float(item) for item in value)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"MinerU {label} bbox must be inside the normalized page")
    return x0, y0, x1, y1


def _inverse_source_transform(value: Any, page_index: int) -> tuple[tuple[float, ...], ...]:
    label = f"MinerU source transform for page {page_index}"
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a 3 by 3 matrix")
    matrix: list[tuple[float, float, float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"{label} must be a 3 by 3 matrix")
        if any(
            not _finite_number(item)
            for item in row
        ):
            raise ValueError(f"{label} values must be finite numbers")
        matrix.append(tuple(float(item) for item in row))

    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(determinant) or determinant == 0:
        raise ValueError(f"{label} must be invertible")
    inverse = (
        ((e * i - f * h) / determinant, (c * h - b * i) / determinant, (b * f - c * e) / determinant),
        ((f * g - d * i) / determinant, (a * i - c * g) / determinant, (c * d - a * f) / determinant),
        ((d * h - e * g) / determinant, (b * g - a * h) / determinant, (a * e - b * d) / determinant),
    )
    if any(not math.isfinite(item) for row in inverse for item in row):
        raise ValueError(f"{label} inverse must contain finite numbers")
    return inverse


def _source_bbox(
    bbox: tuple[float, float, float, float],
    inverse: tuple[tuple[float, ...], ...],
    page_index: int,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    projected: list[tuple[float, float]] = []
    homogeneous_w: list[float] = []
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        u = inverse[0][0] * x + inverse[0][1] * y + inverse[0][2]
        v = inverse[1][0] * x + inverse[1][1] * y + inverse[1][2]
        w = inverse[2][0] * x + inverse[2][1] * y + inverse[2][2]
        if not all(math.isfinite(item) for item in (u, v, w)) or abs(w) <= 1e-15:
            raise ValueError(
                f"MinerU source transform for page {page_index} maps a crop corner to infinity"
            )
        point = (u / w, v / w)
        if not all(math.isfinite(item) for item in point):
            raise ValueError(
                f"MinerU source transform for page {page_index} maps a crop corner outside finite coordinates"
            )
        projected.append(point)
        homogeneous_w.append(w)
    if min(homogeneous_w) < 0 < max(homogeneous_w):
        raise ValueError(
            f"MinerU source transform for page {page_index} maps the crop across infinity"
        )
    source_x0 = max(0.0, min(point[0] for point in projected))
    source_y0 = max(0.0, min(point[1] for point in projected))
    source_x1 = min(1.0, max(point[0] for point in projected))
    source_y1 = min(1.0, max(point[1] for point in projected))
    if not (source_x0 < source_x1 and source_y0 < source_y1):
        raise ValueError(
            f"MinerU source transform for page {page_index} maps the crop outside the source page"
        )
    return source_x0, source_y0, source_x1, source_y1


def _candidate_body_box(block: dict[str, Any], page_index: int) -> tuple[float, float, float, float]:
    block_type = block.get("type")
    body_type = VISUAL_BODY_TYPES[block_type]
    content = block.get("content")
    if not isinstance(content, list):
        raise TypeError(
            f"MinerU {block_type} block on page {page_index} needs a content list"
        )
    bodies = [
        _mapping(child, f"{block_type} child on page {page_index}")
        for child in content
        if isinstance(child, dict) and child.get("type") == body_type
    ]
    if len(bodies) != 1:
        raise ValueError(
            f"MinerU {block_type} block on page {page_index} must have exactly one {body_type}"
        )
    return _normalized_bbox(bodies[0].get("bbox"), body_type)


def _group_child_boxes(
    block: dict[str, Any], page_index: int
) -> list[tuple[float, float, float, float]]:
    block_type = block.get("type")
    body_type = VISUAL_BODY_TYPES[block_type]
    content = block.get("content")
    if not isinstance(content, list):
        raise TypeError(f"MinerU {block_type} block on page {page_index} needs a content list")
    boxes = [
        _normalized_bbox(child["bbox"], f"{child.get('type', 'visual')} on page {page_index}")
        for child in content
        if isinstance(child, dict) and child.get("bbox") is not None
    ]
    if not any(
        isinstance(child, dict)
        and child.get("type") == body_type
        and child.get("bbox") is not None
        for child in content
    ):
        raise ValueError(
            f"MinerU {block_type} block on page {page_index} needs a positioned {body_type}"
        )
    return boxes


def _union_boxes(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    if not boxes:
        raise ValueError("MinerU visual group needs at least one positioned child")
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def mineru_candidate_rows(
    middle_json_path: str | Path,
    source_pdf_path: str | Path,
    manifest_path: str | Path,
    *,
    split: str,
    license_name: str,
    redistribution_status: str,
    source_url: str = "",
    crop_extent: str = "body",
) -> list[dict[str, Any]]:
    """Return incomplete, human-reviewable manifest rows from MinerU output.

    Only MinerU Middle JSON 2.1 is accepted. Body extent uses normalized body boxes by default.
    Group extent uses MinerU's visual-group box, including positioned captions and footnotes. The
    importer maps corrected-page boxes back to the source page when a source transform is present
    and uses MinerU's source-page dimensions. It does not create questions, answers, or chart labels.
    """
    if split not in {"dev", "eval"}:
        raise ValueError("split must be dev or eval")
    if not isinstance(crop_extent, str) or crop_extent not in {"body", "group"}:
        raise ValueError("crop_extent must be body or group")
    if not isinstance(license_name, str) or not license_name.strip():
        raise ValueError("license must name source terms or be 'unknown'")
    if redistribution_status not in {"allowed", "not_allowed", "unknown"}:
        raise ValueError(
            "redistribution_status must be allowed, not_allowed, or unknown"
        )
    if not isinstance(source_url, str):
        raise TypeError("source_url must be a string")

    middle_path = Path(middle_json_path).resolve(strict=True)
    if not middle_path.is_file() or middle_path.stat().st_size > MAX_MIDDLE_JSON_BYTES:
        raise ValueError("MinerU Middle JSON is missing, not a file, or exceeds 50 MiB")
    try:
        document = json.loads(middle_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"MinerU Middle JSON is not valid UTF-8 JSON: {exc}") from exc
    document = _mapping(document, "Middle JSON")
    if document.get("schema") != MIDDLE_SCHEMA:
        raise ValueError("MinerU input must use schema 'docvortex.middle'")
    if document.get("schema_version") != MIDDLE_SCHEMA_VERSION:
        raise ValueError("MinerU input must use Middle JSON schema version 2.1")

    metadata = _mapping(document.get("metadata"), "metadata")
    producer = _mapping(metadata.get("producer"), "producer")
    producer_version = producer.get("version", "unknown")
    if (
        not isinstance(producer_version, str)
        or not producer_version.strip()
        or len(producer_version) > 64
    ):
        raise ValueError("MinerU producer version must be a non-empty string of at most 64 characters")
    producer_version = producer_version.strip()
    extensions = _mapping(document.get("extensions", {}), "extensions")
    mineru_extension = _mapping(extensions.get("mineru", {}), "mineru extension")
    mineru_tier = mineru_extension.get("tier", "unknown")
    if not isinstance(mineru_tier, str) or mineru_tier not in {
        "flash",
        "basic",
        "standard",
        "advanced",
        "unknown",
    }:
        raise ValueError("MinerU tier must be flash, basic, standard, advanced, or unknown")
    source_transforms = extensions.get("mineru_source_transforms", {})
    if source_transforms is not None and not isinstance(source_transforms, dict):
        raise ValueError("MinerU source transforms must be an object")
    source_transforms = source_transforms or {}
    for key in source_transforms:
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("MinerU source transform keys must be canonical page-index strings")
    layout = _mapping(extensions.get("docvortex_layout"), "docvortex_layout")
    if type(layout.get("version")) is not int or layout["version"] != 1:
        raise ValueError("MinerU docvortex_layout version 1 is required")
    layout_pages = layout.get("pages")
    if not isinstance(layout_pages, list):
        raise TypeError("MinerU docvortex_layout.pages must be a list")
    dimensions: dict[int, tuple[float, float]] = {}
    for entry in layout_pages:
        page = _mapping(entry, "layout page")
        page_index = _page_number(page.get("page_idx"), "layout page_idx")
        if page_index in dimensions:
            raise ValueError(f"MinerU layout has duplicate page_idx {page_index}")
        dimensions[page_index] = _page_dimensions(page, page_index)

    pages = document.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("MinerU Middle JSON needs a non-empty pages list")
    output_path = Path(manifest_path).absolute()
    output_root = output_path.parent.resolve()
    source_path = Path(source_pdf_path).resolve(strict=True)
    if not source_path.is_file():
        raise ValueError("source_pdf must be a local file")
    try:
        relative_pdf = source_path.relative_to(output_root).as_posix()
    except ValueError as exc:
        raise ValueError(
            "source_pdf must be inside the manifest output directory so the generated manifest stays portable"
        ) from exc
    safe_url = _safe_source_url(source_url)

    rows: list[dict[str, Any]] = []
    seen_pages: set[int] = set()
    seen_ids: set[str] = set()
    for page_value in pages:
        page = _mapping(page_value, "page")
        page_index = _page_number(page.get("page_idx"), "page_idx")
        if page_index in seen_pages:
            raise ValueError(f"MinerU pages contain duplicate page_idx {page_index}")
        seen_pages.add(page_index)
        blocks = page.get("blocks")
        if not isinstance(blocks, list):
            raise TypeError(f"MinerU page {page_index} needs a blocks list")
        visual_blocks = [
            _mapping(block, f"block on page {page_index}")
            for block in blocks
            if isinstance(block, dict)
            and isinstance(block.get("type"), str)
            and block["type"] in VISUAL_BODY_TYPES
        ]
        if visual_blocks and page_index not in dimensions:
            raise ValueError(f"MinerU layout has no dimensions for page {page_index}")
        transform_key = str(page_index)
        transform = source_transforms.get(transform_key)
        inverse_transform = (
            _inverse_source_transform(transform, page_index)
            if visual_blocks and transform_key in source_transforms
            else None
        )
        width_pt, height_pt = dimensions.get(page_index, (0.0, 0.0))
        for block in visual_blocks:
            index = _page_number(block.get("index"), "block index")
            block_type = block["type"]
            if crop_extent == "body":
                candidate_boxes = [_candidate_body_box(block, page_index)]
            elif inverse_transform is None:
                candidate_boxes = [
                    _normalized_bbox(block.get("bbox"), f"{block_type} group on page {page_index}")
                ]
            else:
                # Project children separately before taking the union. A projective
                # page transform can change the bounds of a union box.
                candidate_boxes = _group_child_boxes(block, page_index)
            if inverse_transform is not None:
                candidate_boxes = [
                    _source_bbox(box, inverse_transform, page_index)
                    for box in candidate_boxes
                ]
            normalized_bbox = _union_boxes(candidate_boxes)
            bbox = normalized_bbox
            x0, y0, x1, y1 = bbox
            points = [
                round(x0 * width_pt, 6),
                round(y0 * height_pt, 6),
                round(x1 * width_pt, 6),
                round(y1 * height_pt, 6),
            ]
            crop_id = f"mineru-p{page_index:04d}-b{index:04d}"
            if crop_id in seen_ids:
                raise ValueError(f"MinerU produced duplicate crop identity {crop_id}")
            seen_ids.add(crop_id)
            rows.append(
                {
                    "crop_id": crop_id,
                    "source_pdf": relative_pdf,
                    "source_url": safe_url,
                    "license": license_name.strip(),
                    "redistribution_status": redistribution_status,
                    "split": split,
                    "page_index": page_index,
                    "bbox_points": points,
                    "chart_family": "",
                    "questions": [],
                    "answers": {},
                    "candidate_source": {
                        "tool": "MinerU",
                        "schema": MIDDLE_SCHEMA,
                        "schema_version": MIDDLE_SCHEMA_VERSION,
                        "mineru_version": producer_version,
                        "mineru_tier": mineru_tier,
                        "block_type": block_type,
                        "block_index": index,
                        "crop_extent": crop_extent,
                        "source_transform_applied": inverse_transform is not None,
                    },
                }
            )
    unknown_transform_pages = set(source_transforms) - {str(index) for index in seen_pages}
    if unknown_transform_pages:
        raise ValueError("MinerU source transforms reference pages missing from the document")
    if not rows:
        raise ValueError("MinerU input contains no chart or image blocks")
    return rows


def write_mineru_template(
    middle_json_path: str | Path,
    source_pdf_path: str | Path,
    manifest_path: str | Path,
    *,
    split: str,
    license_name: str,
    redistribution_status: str,
    source_url: str = "",
    crop_extent: str = "body",
) -> dict[str, Any]:
    """Write a new JSONL template without replacing an existing file."""
    output_path = Path(manifest_path).absolute()
    rows = mineru_candidate_rows(
        middle_json_path,
        source_pdf_path,
        output_path,
        split=split,
        license_name=license_name,
        redistribution_status=redistribution_status,
        source_url=source_url,
        crop_extent=crop_extent,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return {
        "manifest": str(output_path),
        "candidate_count": len(rows),
        "annotated": False,
        "next_step": "Review every crop, set chart_family, then add questions and visible-evidence answers.",
    }
