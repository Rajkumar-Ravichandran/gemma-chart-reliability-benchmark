from __future__ import annotations

import json
from pathlib import Path

import pytest

from chartscope.cli import main
from chartscope.mineru_candidates import mineru_candidate_rows, write_mineru_template
from chartscope.pdf_corpus import build_pdf_corpus, validate_pdf_corpus


def _block(block_type: str, index: int, body_bbox: list[float]) -> dict:
    body_type = "chart_body" if block_type == "chart" else "image_body"
    return {
        "type": block_type,
        "index": index,
        "bbox": [0.05, 0.05, 0.95, 0.95],
        "content": [
            {
                "type": f"{block_type}_caption",
                "bbox": [0.08, 0.08, 0.92, 0.12],
                "content": [],
            },
            {"type": body_type, "bbox": body_bbox, "content": ""},
        ],
    }


def _middle_json(
    path: Path,
    *,
    blocks: list[dict] | None = None,
    page_index: int = 4,
    layout_dimensions: tuple[int, int] = (600, 800),
) -> Path:
    document = {
        "schema": "docvortex.middle",
        "schema_version": "2.1",
        "metadata": {
            "file_suffix": "pdf",
            "producer": {"name": "mineru", "version": "4.5.6"},
        },
        "extensions": {
            "mineru": {"tier": "standard", "parse_mode": "txt"},
            "docvortex_layout": {
                "version": 1,
                "pages": [
                    {
                        "page_idx": page_index,
                        "width_pt": layout_dimensions[0],
                        "height_pt": layout_dimensions[1],
                    }
                ],
            },
        },
        "is_full_document": True,
        "pages": [
            {
                "page_idx": page_index,
                "blocks": blocks or [_block("chart", 2, [0.2, 0.1, 0.8, 0.7])],
            }
        ],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _inputs(
    tmp_path: Path, *, blocks: list[dict] | None = None
) -> tuple[Path, Path, Path]:
    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True)
    source = source_dir / "report.pdf"
    source.write_bytes(b"synthetic pdf bytes")
    middle = _middle_json(source_dir / "middle.json", blocks=blocks)
    manifest = source_dir / "manifest.jsonl"
    return middle, source, manifest


def _rows(middle: Path, source: Path, manifest: Path) -> list[dict]:
    return mineru_candidate_rows(
        middle,
        source,
        manifest,
        split="eval",
        license_name="CC BY 4.0",
        redistribution_status="allowed",
        source_url="https://user:secret@example.org/report.pdf?token=private#page=5",
    )


def _set_source_transform(middle: Path, matrix: list) -> None:
    document = json.loads(middle.read_text(encoding="utf-8"))
    document["extensions"]["mineru_source_transforms"] = {"4": matrix}
    middle.write_text(json.dumps(document), encoding="utf-8")


def test_mineru_template_uses_body_bbox_and_keeps_answers_unannotated(
    tmp_path: Path,
) -> None:
    middle, source, manifest = _inputs(
        tmp_path,
        blocks=[
            {"type": "text", "index": 0, "content": []},
            _block("chart", 2, [0.2, 0.1, 0.8, 0.7]),
            _block("image", 3, [0.1, 0.2, 0.5, 0.6]),
        ],
    )

    rows = _rows(middle, source, manifest)

    assert [row["crop_id"] for row in rows] == [
        "mineru-p0004-b0002",
        "mineru-p0004-b0003",
    ]
    assert rows[0]["bbox_points"] == [120.0, 80.0, 480.0, 560.0]
    assert rows[0]["source_pdf"] == "report.pdf"
    assert rows[0]["source_url"] == "https://example.org/report.pdf"
    assert rows[0]["candidate_source"]["block_type"] == "chart"
    assert rows[0]["candidate_source"]["mineru_version"] == "4.5.6"
    assert rows[0]["candidate_source"]["mineru_tier"] == "standard"
    assert rows[0]["candidate_source"]["crop_extent"] == "body"
    assert rows[0]["candidate_source"]["source_transform_applied"] is False
    assert rows[0]["questions"] == []
    assert rows[0]["answers"] == {}
    assert rows[0]["chart_family"] == ""


def test_rotated_page_uses_mineru_display_orientation_dimensions(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "rotated-source"
    source_dir.mkdir()
    source = source_dir / "rotated.pdf"
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    page = document.new_page(width=360, height=240)
    page.set_rotation(90)
    document.save(source)
    document.close()
    middle = _middle_json(
        source_dir / "middle.json",
        blocks=[_block("chart", 2, [0.1, 0.2, 0.5, 0.6])],
        page_index=0,
        layout_dimensions=(240, 360),
    )

    rows = _rows(middle, source, source_dir / "manifest.jsonl")

    assert rows[0]["bbox_points"] == [24.0, 72.0, 120.0, 216.0]


def test_group_extent_includes_positioned_caption_and_footnote(tmp_path: Path) -> None:
    block = {
        "type": "chart",
        "index": 2,
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "content": [
            {"type": "chart_caption", "bbox": [0.1, 0.1, 0.9, 0.15]},
            {"type": "chart_body", "bbox": [0.2, 0.2, 0.8, 0.7]},
            {"type": "chart_footnote", "bbox": [0.3, 0.75, 0.7, 0.9]},
        ],
    }
    middle, source, manifest = _inputs(tmp_path, blocks=[block])

    row = mineru_candidate_rows(
        middle,
        source,
        manifest,
        split="eval",
        license_name="CC BY 4.0",
        redistribution_status="allowed",
        crop_extent="group",
    )[0]

    assert row["bbox_points"] == [60.0, 80.0, 540.0, 720.0]
    assert row["candidate_source"]["crop_extent"] == "group"


def test_group_extent_maps_each_positioned_child_back_to_source_page(
    tmp_path: Path,
) -> None:
    block = {
        "type": "chart",
        "index": 2,
        "bbox": [0.1, 0.1, 0.8, 0.9],
        "content": [
            {"type": "chart_body", "bbox": [0.2, 0.1, 0.8, 0.7]},
            {"type": "chart_caption", "bbox": [0.1, 0.8, 0.4, 0.9]},
        ],
    }
    middle, source, manifest = _inputs(tmp_path, blocks=[block])
    _set_source_transform(middle, [[0, 1, 0], [-1, 0, 1], [0, 0, 1]])

    row = mineru_candidate_rows(
        middle,
        source,
        manifest,
        split="eval",
        license_name="CC BY 4.0",
        redistribution_status="allowed",
        crop_extent="group",
    )[0]

    assert row["bbox_points"] == [60.0, 80.0, 540.0, 640.0]
    assert row["candidate_source"]["source_transform_applied"] is True


def test_cli_writes_manifest_without_overwriting_existing_file(
    tmp_path: Path, capsys
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    args = [
        "pdf-corpus",
        "mineru-template",
        "--middle-json",
        str(middle),
        "--source-pdf",
        str(source),
        "--manifest-out",
        str(manifest),
        "--split",
        "dev",
        "--crop-extent",
        "group",
        "--license",
        "unknown",
        "--redistribution-status",
        "unknown",
    ]

    assert main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["candidate_count"] == 1
    row = json.loads(manifest.read_text(encoding="utf-8"))
    assert row["split"] == "dev"
    assert row["candidate_source"]["crop_extent"] == "group"
    assert row["questions"] == []
    assert main(args) == 2
    assert "File exists" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda doc: doc.update(schema="old.mineru"), "schema 'docvortex.middle'"),
        (lambda doc: doc.update(schema_version="2.0"), "schema version 2.1"),
        (
            lambda doc: doc["extensions"].pop("docvortex_layout"),
            "docvortex_layout must be an object",
        ),
        (
            lambda doc: doc["extensions"].update(
                mineru_source_transforms={"4": [[1, 0], [0, 1]]}
            ),
            "3 by 3 matrix",
        ),
    ],
)
def test_rejects_unsupported_or_incomplete_mineru_contract(
    tmp_path: Path, mutate, message: str
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    document = json.loads(middle.read_text(encoding="utf-8"))
    mutate(document)
    middle.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        _rows(middle, source, manifest)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda doc: doc["metadata"].pop("producer"), "producer must be an object"),
        (
            lambda doc: doc["extensions"]["mineru"].update(tier="experimental"),
            "MinerU tier must be",
        ),
    ],
)
def test_rejects_invalid_mineru_run_metadata(
    tmp_path: Path, mutate, message: str
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    document = json.loads(middle.read_text(encoding="utf-8"))
    mutate(document)
    middle.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        _rows(middle, source, manifest)


@pytest.mark.parametrize(
    ("bbox", "message"),
    [
        ([0.2, 0.1, 1.1, 0.7], "inside the normalized page"),
        ([0.2, 0.1, 0.2, 0.7], "inside the normalized page"),
        ([0.2, 0.1, float("nan"), 0.7], "finite numbers"),
        ([0.2, 0.1, 10**1000, 0.7], "finite numbers"),
    ],
)
def test_rejects_invalid_normalized_body_boxes(
    tmp_path: Path, bbox: list, message: str
) -> None:
    middle, source, manifest = _inputs(tmp_path, blocks=[_block("chart", 2, bbox)])

    with pytest.raises(ValueError, match=message):
        _rows(middle, source, manifest)


def test_rejects_missing_page_dimensions_and_missing_candidate(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(tmp_path)
    document = json.loads(middle.read_text(encoding="utf-8"))
    document["extensions"]["docvortex_layout"]["pages"] = []
    middle.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="no dimensions for page 4"):
        _rows(middle, source, manifest)

    middle, source, manifest = _inputs(
        tmp_path / "empty", blocks=[{"type": "text", "index": 0}]
    )
    with pytest.raises(ValueError, match="no chart or image blocks"):
        _rows(middle, source, manifest)


def test_rejects_source_outside_manifest_directory(tmp_path: Path) -> None:
    middle, _source, _manifest_path = _inputs(tmp_path)
    elsewhere = tmp_path / "outside.pdf"
    elsewhere.write_bytes(b"synthetic pdf bytes")

    with pytest.raises(ValueError, match="inside the manifest output directory"):
        _rows(middle, elsewhere, tmp_path / "source" / "manifest.jsonl")


def test_maps_corrected_page_chart_boxes_back_to_source_coordinates(
    tmp_path: Path,
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    # Source coordinates rotate clockwise into MinerU's corrected-page coordinates.
    _set_source_transform(middle, [[0, 1, 0], [-1, 0, 1], [0, 0, 1]])

    row = _rows(middle, source, manifest)[0]

    assert row["bbox_points"] == [180.0, 160.0, 540.0, 640.0]
    assert row["candidate_source"]["source_transform_applied"] is True


def test_clips_transformed_chart_boxes_to_the_source_page(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(
        tmp_path,
        blocks=[_block("chart", 2, [0.1, 0.1, 0.3, 0.3])],
    )
    # The forward transform moves source-page content 0.2 page widths to the right.
    _set_source_transform(middle, [[1, 0, 0.2], [0, 1, 0], [0, 0, 1]])

    row = _rows(middle, source, manifest)[0]

    assert row["bbox_points"] == [0.0, 80.0, 60.0, 240.0]


def test_maps_projective_boxes_and_clips_them_to_the_source_page(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(tmp_path)
    # The inverse transform applies perspective and moves part of the crop past the page edge.
    _set_source_transform(middle, [[1, 0, 0], [0, 1, 0], [0.5, 0, 1]])

    row = _rows(middle, source, manifest)[0]

    assert row["bbox_points"] == [133.333333, 88.888889, 600.0, 800.0]


def test_rejects_projective_boxes_that_cross_infinity(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(tmp_path)
    # This matrix is its own inverse and has a projective pole within the crop.
    _set_source_transform(middle, [[1, 0, 0], [0, 1, 0], [2, 0, -1]])

    with pytest.raises(ValueError, match="across infinity"):
        _rows(middle, source, manifest)


@pytest.mark.parametrize("key", ["04", "not-a-page"])
def test_rejects_noncanonical_source_transform_page_keys(
    tmp_path: Path, key: str
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    document = json.loads(middle.read_text(encoding="utf-8"))
    document["extensions"]["mineru_source_transforms"] = {
        key: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    }
    middle.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical page-index strings"):
        _rows(middle, source, manifest)


def test_rejects_singular_or_outside_source_page_transforms(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(tmp_path)
    _set_source_transform(middle, [[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="must be invertible"):
        _rows(middle, source, manifest)

    middle, source, manifest = _inputs(
        tmp_path / "outside",
        blocks=[_block("chart", 2, [0.1, 0.1, 0.3, 0.3])],
    )
    _set_source_transform(middle, [[1, 0, 0.5], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="outside the source page"):
        _rows(middle, source, manifest)

    middle, source, manifest = _inputs(tmp_path / "missing")
    document = json.loads(middle.read_text(encoding="utf-8"))
    document["extensions"]["mineru_source_transforms"] = {
        "8": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    }
    middle.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="pages missing from the document"):
        _rows(middle, source, manifest)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0, float("nan")], [0, 1, 0], [0, 0, 1]],
        [[10**1000, 0, 0], [0, 1, 0], [0, 0, 1]],
    ],
)
def test_rejects_unrepresentable_source_transform_values(
    tmp_path: Path, matrix: list
) -> None:
    middle, source, manifest = _inputs(tmp_path)
    _set_source_transform(middle, matrix)

    with pytest.raises(ValueError, match="values must be finite numbers"):
        _rows(middle, source, manifest)


def test_rejects_visual_block_without_exactly_one_body(tmp_path: Path) -> None:
    malformed = _block("chart", 2, [0.2, 0.1, 0.8, 0.7])
    malformed["content"] = [{"type": "chart_caption", "content": []}]
    middle, source, manifest = _inputs(tmp_path, blocks=[malformed])

    with pytest.raises(ValueError, match="exactly one chart_body"):
        _rows(middle, source, manifest)


def test_writer_returns_summary_and_does_not_add_answer_labels(tmp_path: Path) -> None:
    middle, source, manifest = _inputs(tmp_path)

    summary = write_mineru_template(
        middle,
        source,
        manifest,
        split="eval",
        license_name="unknown",
        redistribution_status="unknown",
    )

    assert summary["annotated"] is False
    row = json.loads(manifest.read_text(encoding="utf-8"))
    assert "answer" not in row
    assert row["answers"] == {}


def test_reviewed_template_builds_valid_pdf_corpus(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = source_dir / "report.pdf"
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.draw_line((100, 600), (500, 200), color=(0, 0, 1), width=3)
    document.save(source)
    document.close()
    middle = _middle_json(
        source_dir / "middle.json",
        blocks=[_block("chart", 2, [0.1, 0.1, 0.9, 0.9])],
        page_index=0,
    )
    manifest = source_dir / "manifest.jsonl"
    write_mineru_template(
        middle,
        source,
        manifest,
        split="eval",
        license_name="CC BY 4.0",
        redistribution_status="allowed",
    )
    row = json.loads(manifest.read_text(encoding="utf-8"))
    row["chart_family"] = "line"
    row["questions"] = [
        {"id": "direction", "text": "What direction does the line move?"}
    ]
    row["answers"] = {
        "direction": {
            "answer": "decreasing",
            "answer_type": "category",
            "task_family": "visual_reading",
            "evidence": "The line descends from left to right.",
        }
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    result = build_pdf_corpus(manifest, source_dir / "data")

    assert result["counts"] == {"dev": 0, "eval": 1}
    assert validate_pdf_corpus(source_dir / "data") is None
