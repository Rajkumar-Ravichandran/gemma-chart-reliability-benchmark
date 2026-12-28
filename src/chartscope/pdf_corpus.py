"""Build an auditable ChartScope corpus from chart crops in local PDF files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .dataset import _write_jsonl, read_jsonl, resolve_dataset_image

MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_PAGE_COUNT = 10_000
MAX_CROP_SIDE_PIXELS = 4096
SPLITS = {"dev", "eval"}
ANSWER_TYPES = {"category", "numeric"}
SAFE_CROP_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    records = read_jsonl(path)
    if not records:
        raise ValueError("PDF crop manifest must contain at least one JSONL row")
    return records


def _safe_source_url(value: str) -> str:
    """Keep citation location while dropping user info, query tokens, and fragments."""
    if not value:
        return ""
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("source_url must be an HTTP(S) URL or an empty string")
    host = parts.hostname
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("source_url has an invalid port") from exc
    if ":" in host:
        host = f"[{host}]"
    if port is not None:
        host = f"{host}:{port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _validate_record(record: dict[str, Any], line_number: int) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Manifest row {line_number} must be a JSON object")
    required = {
        "crop_id",
        "source_pdf",
        "source_url",
        "license",
        "redistribution_status",
        "split",
        "page_index",
        "bbox_points",
        "chart_family",
        "questions",
        "answers",
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(
            f"Manifest row {line_number} is missing fields: {sorted(missing)}"
        )
    if not isinstance(record["split"], str) or record["split"] not in SPLITS:
        raise ValueError(f"Manifest row {line_number} split must be dev or eval")
    if type(record["page_index"]) is not int or record["page_index"] < 0:
        raise ValueError(
            f"Manifest row {line_number} page_index must be a non-negative integer"
        )
    bbox = record["bbox_points"]
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in bbox
        )
        or bbox[0] < 0
        or bbox[1] < 0
        or bbox[2] <= bbox[0]
        or bbox[3] <= bbox[1]
    ):
        raise ValueError(
            f"Manifest row {line_number} bbox_points must be [x0,y0,x1,y1] with positive area"
        )
    if not isinstance(record["crop_id"], str) or not SAFE_CROP_ID.fullmatch(
        record["crop_id"]
    ):
        raise ValueError(
            f"Manifest row {line_number} crop_id must be a safe filename component (1-128 ASCII letters, digits, dot, dash, underscore)"
        )
    if not isinstance(record["source_pdf"], str) or not record["source_pdf"].strip():
        raise ValueError(
            f"Manifest row {line_number} source_pdf must be a non-empty path"
        )
    if not isinstance(record["license"], str) or not record["license"].strip():
        raise ValueError(
            f"Manifest row {line_number} license must identify the source terms"
        )
    if not isinstance(record["source_url"], str):
        raise ValueError(
            f"Manifest row {line_number} source_url must be a string; use an empty string for private files"
        )
    if not isinstance(record["redistribution_status"], str) or record[
        "redistribution_status"
    ] not in {"allowed", "not_allowed", "unknown"}:
        raise ValueError(
            f"Manifest row {line_number} has an invalid redistribution_status"
        )
    if (
        not isinstance(record["chart_family"], str)
        or not record["chart_family"].strip()
    ):
        raise ValueError(
            f"Manifest row {line_number} chart_family must be a non-empty string"
        )
    if not isinstance(record["questions"], list) or not record["questions"]:
        raise ValueError(f"Manifest row {line_number} needs at least one question")
    if not isinstance(record["answers"], dict):
        raise ValueError(
            f"Manifest row {line_number} answers must be an object keyed by question ID"
        )
    question_ids: list[str] = []
    for question in record["questions"]:
        if (
            not isinstance(question, dict)
            or not isinstance(question.get("id"), str)
            or not question["id"].strip()
            or not isinstance(question.get("text"), str)
            or not question["text"].strip()
        ):
            raise ValueError(
                f"Manifest row {line_number} questions need string id and text fields"
            )
        question_ids.append(question["id"])
    if len(question_ids) != len(set(question_ids)) or set(question_ids) != set(
        record["answers"]
    ):
        raise ValueError(
            f"Manifest row {line_number} question IDs must match answer IDs exactly"
        )
    for question_id, answer in record["answers"].items():
        if (
            not isinstance(answer, dict)
            or not isinstance(answer.get("answer_type"), str)
            or answer["answer_type"] not in ANSWER_TYPES
            or not isinstance(answer.get("task_family"), str)
            or not answer["task_family"].strip()
            or not isinstance(answer.get("evidence"), str)
            or not answer["evidence"].strip()
            or "answer" not in answer
        ):
            raise ValueError(
                f"Manifest row {line_number} answer {question_id!r} needs answer, type, task family, and visible evidence"
            )
        if answer["answer_type"] == "numeric":
            value = answer["answer"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Manifest row {line_number} numeric answer {question_id!r} must be finite"
                )


def build_pdf_corpus(
    manifest_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Build and validate a PDF corpus before publishing it with one rename.

    Rendering happens in a temporary directory beside the destination. A failed
    build leaves the destination unchanged and removes the temporary files.
    """
    manifest = Path(manifest_path).resolve(strict=True)
    root = Path(output_dir).absolute()
    _validate_output_directory(root)
    root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f".{root.name}.chartscope-", dir=root.parent
    ) as temporary:
        staging = Path(temporary) / "corpus"
        protocol = _build_pdf_corpus_staged(manifest, staging)
        _validate_output_directory(root)
        os.replace(staging, root)
        return protocol


def _validate_output_directory(root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {root}")
    if root.exists() and not root.is_dir():
        raise ValueError(f"Output path must be a directory: {root}")
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Output directory must be empty: {root}")


def _build_pdf_corpus_staged(
    manifest: Path, root: Path
) -> dict[str, Any]:
    """Render annotated PDF rectangles and write isolated model input/gold files.

    Manifest coordinates use zero-based PDF page indices and unrotated page-point
    coordinates. PDF files are read locally. Their paths are never written to output.
    """
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF corpus support needs the optional dependency: pip install 'chartscope-benchmark[pdf]'"
        ) from exc

    manifest_root = manifest.parent.resolve(strict=True)
    records = _read_manifest(manifest)
    seen_crop_ids: set[str] = set()
    source_splits: dict[str, set[str]] = defaultdict(set)
    source_info: dict[str, dict[str, str]] = {}
    prepared: list[tuple[dict[str, Any], Path, str]] = []

    for line_number, record in enumerate(records, 1):
        _validate_record(record, line_number)
        if record["crop_id"] in seen_crop_ids:
            raise ValueError(f"Duplicate crop_id: {record['crop_id']}")
        seen_crop_ids.add(record["crop_id"])
        relative_source = Path(record["source_pdf"])
        if relative_source.is_absolute():
            raise ValueError(
                f"Manifest row {line_number} source_pdf must be relative to the manifest"
            )
        source = (manifest_root / relative_source).resolve(strict=True)
        try:
            source.relative_to(manifest_root)
        except ValueError as exc:
            raise ValueError(
                f"Manifest row {line_number} source_pdf escapes the manifest directory"
            ) from exc
        if not source.is_file() or source.stat().st_size > MAX_PDF_BYTES:
            raise ValueError(
                f"Manifest row {line_number} PDF is missing, not a file, or exceeds 100 MiB"
            )
        source_hash = _sha256(source)
        source_splits[source_hash].add(record["split"])
        provenance = {
            "source_sha256": source_hash,
            "source_url": _safe_source_url(record["source_url"]),
            "license": record["license"],
            "redistribution_status": record["redistribution_status"],
        }
        prior = source_info.setdefault(source_hash, provenance)
        if prior != provenance:
            raise ValueError(
                f"Conflicting provenance for source PDF {source_hash[:12]}"
            )
        prepared.append((record, source, source_hash))

    if any(len(splits) > 1 for splits in source_splits.values()):
        raise ValueError("A source PDF cannot contribute crops to both dev and eval")

    inputs_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    gold_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    source_indices: dict[str, int] = {}
    for record, source, source_hash in prepared:
        if source_hash not in source_indices:
            source_indices[source_hash] = len(source_indices) + 1
        try:
            document = pymupdf.open(source)
        except Exception as exc:
            raise ValueError(f"Cannot open PDF for crop {record['crop_id']!r}") from exc
        try:
            if document.is_encrypted:
                raise ValueError(
                    f"Encrypted PDFs are not supported: crop {record['crop_id']!r}"
                )
            if (
                document.page_count > MAX_PAGE_COUNT
                or record["page_index"] >= document.page_count
            ):
                raise ValueError(
                    f"Invalid or excessive page count for crop {record['crop_id']!r}"
                )
            page = document[record["page_index"]]
            if page.rotation != 0:
                raise ValueError(
                    f"Rotated PDF pages are not supported; rotate the page or correct the PDF first: {record['crop_id']!r}"
                )
            x0, y0, x1, y1 = map(float, record["bbox_points"])
            rectangle = pymupdf.Rect(x0, y0, x1, y1)
            if not page.rect.contains(rectangle):
                raise ValueError(
                    f"Crop rectangle is outside its PDF page: {record['crop_id']!r}"
                )
            if max(rectangle.width, rectangle.height) * 2 > MAX_CROP_SIDE_PIXELS:
                raise ValueError(
                    f"Crop is larger than {MAX_CROP_SIDE_PIXELS} pixels per side: {record['crop_id']!r}"
                )
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2), clip=rectangle, alpha=False
            )
            if max(pixmap.width, pixmap.height) > MAX_CROP_SIDE_PIXELS:
                raise ValueError(
                    f"Crop is larger than {MAX_CROP_SIDE_PIXELS} pixels per side: {record['crop_id']!r}"
                )
            image_path = Path("images") / record["split"] / f"{record['crop_id']}.png"
            destination = root / image_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            pixmap.save(destination)
        finally:
            document.close()

        image_hash = _sha256(destination)
        common = {
            "example_id": record["crop_id"],
            "source_seed": source_indices[source_hash],
            "source_document_sha256": source_hash,
            "source_provenance": {
                "source_url": source_info[source_hash]["source_url"],
                "license": source_info[source_hash]["license"],
                "redistribution_status": source_info[source_hash][
                    "redistribution_status"
                ],
            },
            "page_index": record["page_index"],
            "bbox_points": record["bbox_points"],
            "chart_family": record["chart_family"],
            "style_preset": "pdf_native_144dpi",
            "pair_group_id": record["crop_id"],
            "image": image_path.as_posix(),
            "image_sha256": image_hash,
        }
        inputs_by_split[record["split"]].append(
            {**common, "questions": record["questions"]}
        )
        gold_by_split[record["split"]].append(
            {
                **common,
                "answers": record["answers"],
                "transformation": "none",
                "scale_factor": 1,
            }
        )

    root.mkdir(parents=True, exist_ok=True)
    for split in sorted(SPLITS):
        if inputs_by_split[split]:
            _write_jsonl(root / "inputs" / f"{split}.jsonl", inputs_by_split[split])
            _write_jsonl(root / "gold" / f"{split}.jsonl", gold_by_split[split])
    protocol = {
        "dataset_type": "pdf_chart_corpus",
        "protocol_version": "1.0",
        "coordinate_system": "zero-based upright page index; PDF page points; [x0,y0,x1,y1]",
        "render": {"scale": 2, "alpha": False, "format": "PNG"},
        "source_documents": list(source_info.values()),
        "counts": {split: len(inputs_by_split[split]) for split in sorted(SPLITS)},
        "model_inputs_exclude_answers": True,
        "uncertainty_cluster": "source PDF SHA-256 across all crops and chart families",
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    validate_pdf_corpus(root, protocol)
    return protocol


def validate_pdf_corpus(
    root: str | Path, protocol: dict[str, Any] | None = None
) -> None:
    """Check corpus structure, document isolation, provenance, and image integrity."""
    base = Path(root)
    protocol = protocol or json.loads(
        (base / "protocol.json").read_text(encoding="utf-8")
    )
    if not isinstance(protocol, dict):
        raise ValueError("PDF chart corpus protocol must be a JSON object")
    if (
        protocol.get("dataset_type") != "pdf_chart_corpus"
        or protocol.get("protocol_version") != "1.0"
    ):
        raise ValueError("Unsupported PDF chart corpus protocol")
    source_splits: dict[str, set[str]] = defaultdict(set)
    seed_sources: dict[int, str] = {}
    source_seeds: dict[str, int] = {}
    row_provenance: dict[str, dict[str, str]] = {}
    seen: set[str] = set()
    for split in sorted(SPLITS):
        input_path, gold_path = (
            base / "inputs" / f"{split}.jsonl",
            base / "gold" / f"{split}.jsonl",
        )
        inputs = read_jsonl(input_path) if input_path.exists() else []
        gold = read_jsonl(gold_path) if gold_path.exists() else []
        if len(inputs) != len(gold) or not inputs:
            if inputs or gold:
                raise ValueError(
                    f"PDF {split} input and gold rows must both be non-empty and match"
                )
            continue
        if any(not isinstance(row, dict) for row in inputs + gold):
            raise ValueError(f"PDF {split} rows must be JSON objects")
        if any(
            not isinstance(row.get("example_id"), str)
            or not SAFE_CROP_ID.fullmatch(row["example_id"])
            for row in inputs + gold
        ):
            raise ValueError(f"PDF {split} example IDs must be safe string IDs")
        input_by_id = {row.get("example_id"): row for row in inputs}
        gold_by_id = {row.get("example_id"): row for row in gold}
        if (
            None in input_by_id
            or len(input_by_id) != len(inputs)
            or set(input_by_id) != set(gold_by_id)
        ):
            raise ValueError(f"PDF {split} has duplicate or unmatched example IDs")
        for example_id, source in input_by_id.items():
            label = gold_by_id[example_id]
            if example_id in seen:
                raise ValueError(f"Duplicate crop ID across splits: {example_id}")
            seen.add(example_id)
            digest = source.get("source_document_sha256")
            if (
                not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or label.get("source_document_sha256") != digest
            ):
                raise ValueError(
                    f"Missing or inconsistent source document hash for {example_id}"
                )
            seed = source.get("source_seed")
            if type(seed) is not int or seed < 1:
                raise ValueError(f"Invalid source seed for {example_id}")
            if digest in source_seeds and source_seeds[digest] != seed:
                raise ValueError(
                    f"One source PDF has inconsistent source seeds: {example_id}"
                )
            if seed in seed_sources and seed_sources[seed] != digest:
                raise ValueError(f"One source seed refers to multiple PDFs: {seed}")
            source_seeds[digest] = seed
            seed_sources[seed] = digest
            source_splits[digest].add(split)
            provenance = source.get("source_provenance")
            if not isinstance(provenance, dict):
                raise ValueError(f"Missing source provenance for {example_id}")
            if digest in row_provenance and row_provenance[digest] != provenance:
                raise ValueError(
                    f"Conflicting row provenance for source PDF {digest[:12]}"
                )
            row_provenance[digest] = provenance
            for field in (
                "source_seed",
                "source_document_sha256",
                "source_provenance",
                "page_index",
                "bbox_points",
                "chart_family",
                "style_preset",
                "pair_group_id",
                "image",
                "image_sha256",
            ):
                if source.get(field) != label.get(field):
                    raise ValueError(
                        f"Input/gold metadata mismatch for {example_id}: {field}"
                    )
            if (
                not isinstance(source.get("chart_family"), str)
                or not source["chart_family"].strip()
            ):
                raise ValueError(f"Invalid chart family for {example_id}")
            if (
                source.get("style_preset") != "pdf_native_144dpi"
                or source.get("pair_group_id") != example_id
            ):
                raise ValueError(f"Invalid PDF grouping metadata for {example_id}")
            bbox = source.get("bbox_points")
            if (
                type(source.get("page_index")) is not int
                or source["page_index"] < 0
                or not isinstance(bbox, list)
                or len(bbox) != 4
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in bbox
                )
                or bbox[0] < 0
                or bbox[1] < 0
                or bbox[2] <= bbox[0]
                or bbox[3] <= bbox[1]
            ):
                raise ValueError(f"Invalid crop coordinates for {example_id}")
            image_hash = source.get("image_sha256")
            if (
                not isinstance(image_hash, str)
                or not re.fullmatch(r"[a-f0-9]{64}", image_hash)
                or label.get("image_sha256") != image_hash
            ):
                raise ValueError(
                    f"Missing or inconsistent crop image hash for {example_id}"
                )
            questions = source.get("questions")
            if not isinstance(questions, list) or not questions:
                raise ValueError(f"Missing questions for {example_id}")
            question_ids = [
                item.get("id") for item in questions if isinstance(item, dict)
            ]
            if (
                len(question_ids) != len(questions)
                or any(
                    not isinstance(question_id, str) or not question_id.strip()
                    for question_id in question_ids
                )
                or len(question_ids) != len(set(question_ids))
                or any(
                    not isinstance(item.get("text"), str) or not item["text"].strip()
                    for item in questions
                )
            ):
                raise ValueError(f"Invalid question IDs for {example_id}")
            answers = label.get("answers")
            if not isinstance(answers, dict) or set(question_ids) != set(answers):
                raise ValueError(f"Question and answer IDs differ for {example_id}")
            for question_id, answer in answers.items():
                if (
                    not isinstance(answer, dict)
                    or not isinstance(answer.get("answer_type"), str)
                    or answer["answer_type"] not in ANSWER_TYPES
                    or not isinstance(answer.get("task_family"), str)
                    or not answer["task_family"].strip()
                    or not isinstance(answer.get("evidence"), str)
                    or not answer["evidence"].strip()
                    or "answer" not in answer
                ):
                    raise ValueError(
                        f"Invalid gold answer {question_id!r} for {example_id}"
                    )
                if answer["answer_type"] == "numeric" and (
                    isinstance(answer["answer"], bool)
                    or not isinstance(answer["answer"], (int, float))
                    or not math.isfinite(answer["answer"])
                ):
                    raise ValueError(
                        f"Invalid numeric gold answer {question_id!r} for {example_id}"
                    )
                if answer["answer_type"] == "category" and not isinstance(
                    answer["answer"], str
                ):
                    raise ValueError(
                        f"Invalid category gold answer {question_id!r} for {example_id}"
                    )
            if label.get("transformation") != "none" or label.get("scale_factor") != 1:
                raise ValueError(f"Invalid transformation metadata for {example_id}")
            if any(
                field in source
                for field in (
                    "answers",
                    "source_url",
                    "license",
                    "redistribution_status",
                    "source_pdf",
                    "source_data",
                    "chart_spec",
                )
            ):
                raise ValueError(
                    f"Source or gold fields leaked into model input {example_id}"
                )
            if not isinstance(source.get("image"), str):
                raise ValueError(f"Missing image path for {example_id}")
            image = resolve_dataset_image(base, source["image"])
            if not image.is_file() or _sha256(image) != image_hash:
                raise ValueError(f"Missing or changed image for {example_id}")
    if any(len(splits) > 1 for splits in source_splits.values()):
        raise ValueError("A source PDF appears in both dev and eval")
    source_documents = protocol.get("source_documents")
    if not isinstance(source_documents, list) or any(
        not isinstance(item, dict) for item in source_documents
    ):
        raise ValueError("Protocol source document list is invalid")
    for item in source_documents:
        if (
            not isinstance(item.get("source_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", item["source_sha256"])
            or not isinstance(item.get("license"), str)
            or not item["license"].strip()
            or not isinstance(item.get("redistribution_status"), str)
            or item["redistribution_status"]
            not in {"allowed", "not_allowed", "unknown"}
            or not isinstance(item.get("source_url"), str)
            or _safe_source_url(item["source_url"]) != item["source_url"]
        ):
            raise ValueError("Protocol source document provenance is invalid")
    expected_docs = {item.get("source_sha256") for item in source_documents}
    protocol_provenance = {
        item["source_sha256"]: {
            "source_url": item["source_url"],
            "license": item["license"],
            "redistribution_status": item["redistribution_status"],
        }
        for item in source_documents
    }
    if (
        None in expected_docs
        or expected_docs != set(source_splits)
        or len(expected_docs) != len(source_documents)
        or protocol_provenance != row_provenance
    ):
        raise ValueError("Protocol provenance does not match corpus source documents")
    counts = protocol.get("counts")
    observed_counts = {
        split: len(read_jsonl(base / "inputs" / f"{split}.jsonl"))
        if (base / "inputs" / f"{split}.jsonl").exists()
        else 0
        for split in sorted(SPLITS)
    }
    if counts != observed_counts or not any(observed_counts.values()):
        raise ValueError("Protocol split counts do not match corpus files")
