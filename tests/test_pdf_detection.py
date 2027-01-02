from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")

from chartscope.cli import main
from chartscope.pdf_detection import (
    _maximum_matching,
    score_pdf_detection,
    write_pdf_detection_report,
)


def _pdf(
    path: Path,
    *,
    marker: str = "a",
    page_count: int = 1,
    rotation: int = 0,
    page_size: tuple[float, float] = (100, 100),
) -> Path:
    document = pymupdf.open()
    for _ in range(page_count):
        page = document.new_page(width=page_size[0], height=page_size[1])
        page.set_rotation(rotation)
    document.set_metadata({"title": marker})
    document.save(path)
    document.close()
    return path


def _gold(
    crop_id: str, bbox: list[float], *, page: int = 0, split: str = "eval"
) -> dict:
    return {
        "crop_id": crop_id,
        "source_pdf": "source.pdf",
        "source_url": "",
        "license": "unknown",
        "redistribution_status": "unknown",
        "split": split,
        "page_index": page,
        "bbox_points": bbox,
        "chart_family": "bar",
        "questions": [{"id": "q", "text": "What is the bar value?"}],
        "answers": {
            "q": {
                "answer": 1,
                "answer_type": "numeric",
                "task_family": "lookup",
                "evidence": "The first bar is at 1.",
            }
        },
    }


def _candidate(
    crop_id: str,
    bbox: list[float],
    *,
    page: int = 0,
    block_type: str = "chart",
    split: str = "eval",
    crop_extent: str | None = None,
    mineru_version: str | None = None,
    mineru_tier: str | None = None,
) -> dict:
    source = {
        "tool": "MinerU",
        "schema": "docvortex.middle",
        "schema_version": "2.1",
        "block_type": block_type,
        "block_index": int(crop_id[-1]),
    }
    if crop_extent is not None:
        source["crop_extent"] = crop_extent
    if mineru_version is not None:
        source["mineru_version"] = mineru_version
    if mineru_tier is not None:
        source["mineru_tier"] = mineru_tier
    return {
        "crop_id": crop_id,
        "source_pdf": "source.pdf",
        "split": split,
        "page_index": page,
        "bbox_points": bbox,
        "candidate_source": source,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _inputs(
    tmp_path: Path,
    gold: list[dict],
    candidates: list[dict],
    *,
    page_count: int = 1,
    rotation: int = 0,
    page_size: tuple[float, float] = (100, 100),
) -> tuple[Path, Path]:
    gold_dir, candidate_dir = tmp_path / "gold", tmp_path / "candidates"
    gold_dir.mkdir()
    candidate_dir.mkdir()
    source = _pdf(
        gold_dir / "source.pdf",
        page_count=page_count,
        rotation=rotation,
        page_size=page_size,
    )
    (candidate_dir / "source.pdf").write_bytes(source.read_bytes())
    return _write_jsonl(gold_dir / "manifest.jsonl", gold), _write_jsonl(
        candidate_dir / "manifest.jsonl", candidates
    )


def test_exact_match_scores_one_true_positive(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [10, 10, 30, 30])], [_candidate("p1", [10, 10, 30, 30])]
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))

    metrics = result["threshold_results"][0]["geometry_only"]
    assert metrics["true_positives"] == 1
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1.0
    assert metrics["matched_mean_iou"] == 1.0

    assert (
        score_pdf_detection(gold, candidates, thresholds=(0.5,))[
            "candidate_crop_extent"
        ]
        == "unknown"
    )


@pytest.mark.parametrize("input_kind", ["candidate_bbox", "threshold"])
def test_detection_rejects_integers_outside_finite_float_range(
    tmp_path: Path, input_kind: str
) -> None:
    huge_integer = 10**1000
    candidate_bbox = [huge_integer, 10, 30, 30]
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [
            _candidate(
                "p1",
                candidate_bbox if input_kind == "candidate_bbox" else [10, 10, 30, 30],
            )
        ],
    )

    with pytest.raises(ValueError):
        score_pdf_detection(
            gold,
            candidates,
            thresholds=(huge_integer,) if input_kind == "threshold" else (0.5,),
        )


def test_document_bootstrap_is_repeatable_and_resamples_complete_pdfs(
    tmp_path: Path,
) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [_candidate("p1", [10, 10, 30, 30])],
    )
    gold_second = _pdf(gold.parent / "second.pdf", marker="second")
    (candidates.parent / "second.pdf").write_bytes(gold_second.read_bytes())
    gold_rows = [json.loads(line) for line in gold.read_text().splitlines()]
    second_gold = _gold("g2", [10, 10, 30, 30])
    second_gold["source_pdf"] = "second.pdf"
    gold_rows.append(second_gold)
    _write_jsonl(gold, gold_rows)

    first = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), bootstrap_draws=2000, bootstrap_seed=17
    )
    second = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), bootstrap_draws=2000, bootstrap_seed=17
    )

    bootstrap = first["threshold_results"][0]["document_cluster_bootstrap"]
    assert bootstrap == second["threshold_results"][0]["document_cluster_bootstrap"]
    assert bootstrap["clusters"] == 2
    recall = bootstrap["intervals_95"]["geometry_only"]["recall"]
    assert recall["ci95"] == [0.0, 1.0]
    assert recall["valid_draws"] == 2000
    assert first["document_cluster_bootstrap"]["unit"].startswith("source PDF")


def test_document_bootstrap_is_not_reported_for_one_source_pdf(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [10, 10, 30, 30])], [_candidate("p1", [10, 10, 30, 30])]
    )

    result = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), bootstrap_draws=100
    )

    bootstrap = result["threshold_results"][0]["document_cluster_bootstrap"]
    assert bootstrap["clusters"] == 1
    assert bootstrap["reason"] == "at least two independent source PDFs are required"
    assert bootstrap["intervals_95"]["geometry_only"]["recall"] is None


@pytest.mark.parametrize("draws", [99, 100_001, True])
def test_document_bootstrap_rejects_invalid_draw_count(tmp_path: Path, draws) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [10, 10, 30, 30])], [_candidate("p1", [10, 10, 30, 30])]
    )

    with pytest.raises(ValueError, match="bootstrap_draws"):
        score_pdf_detection(gold, candidates, thresholds=(0.5,), bootstrap_draws=draws)


@pytest.mark.parametrize("seed", [-1, 2**32, True])
def test_document_bootstrap_rejects_invalid_seed(tmp_path: Path, seed) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [10, 10, 30, 30])], [_candidate("p1", [10, 10, 30, 30])]
    )

    with pytest.raises(ValueError, match="bootstrap_seed"):
        score_pdf_detection(gold, candidates, thresholds=(0.5,), bootstrap_seed=seed)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_detection_scores_rotated_pages_in_display_coordinates(
    tmp_path: Path, rotation: int
) -> None:
    box = [10, 10, 70, 50]
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", box)],
        [_candidate("p1", box)],
        rotation=rotation,
        page_size=(100, 80),
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))

    metrics = result["threshold_results"][0]["geometry_only"]
    assert metrics["true_positives"] == 1
    assert metrics["f1"] == 1.0
    assert result["coordinate_system"] == (
        "PDF page points in displayed orientation; page_index is zero-based"
    )


def test_detection_report_records_group_crop_extent(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [_candidate("p1", [10, 10, 30, 30], crop_extent="group")],
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))

    assert result["candidate_crop_extent"] == "group"


def test_detection_report_records_mineru_version_and_tier(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [
            _candidate(
                "p1",
                [10, 10, 30, 30],
                mineru_version="4.5.8",
                mineru_tier="basic",
            )
        ],
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))

    assert result["mineru_version"] == "4.5.8"
    assert result["mineru_tier"] == "basic"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mineru_version", "4.5.8", "mixes MinerU versions"),
        ("mineru_tier", "basic", "mixes MinerU tiers"),
    ],
)
def test_detection_rejects_mixed_mineru_runs(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    first = _candidate("p1", [10, 10, 30, 30])
    second = _candidate("p2", [40, 40, 60, 60])
    first["candidate_source"][field] = (
        "4.5.7" if field == "mineru_version" else "standard"
    )
    second["candidate_source"][field] = value
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [first, second],
    )

    with pytest.raises(ValueError, match=message):
        score_pdf_detection(gold, candidates, thresholds=(0.5,))


def test_detection_rejects_mixed_body_and_group_extents(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [
            _candidate("p1", [10, 10, 30, 30], crop_extent="body"),
            _candidate("p2", [10, 10, 30, 30], crop_extent="group"),
        ],
    )

    with pytest.raises(ValueError, match="mixes body and group"):
        score_pdf_detection(gold, candidates, thresholds=(0.5,))


def test_threshold_boundary_is_inclusive(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [0, 0, 10, 10])], [_candidate("p1", [0, 0, 5, 10])]
    )

    at_boundary = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]
    above_boundary = score_pdf_detection(gold, candidates, thresholds=(0.50001,))[
        "threshold_results"
    ][0]

    assert at_boundary["geometry_only"]["true_positives"] == 1
    assert above_boundary["geometry_only"]["true_positives"] == 0


def test_maximum_matching_avoids_greedy_loss(tmp_path: Path) -> None:
    gold_rows = [_gold("g1", [0, 0, 10, 10]), _gold("g2", [6, 0, 16, 10])]
    candidate_rows = [
        _candidate("p1", [3, 0, 13, 10]),
        _candidate("p2", [0, 0, 10, 10]),
    ]
    gold, candidates = _inputs(tmp_path, gold_rows, candidate_rows)

    metrics = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]["geometry_only"]

    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == metrics["false_negatives"] == 0


def test_matching_maximizes_total_iou_after_match_count() -> None:
    matches = _maximum_matching(
        [[(0, 0.9), (1, 0.8)], [(0, 0.85), (1, 0.2)]], candidate_count=2
    )

    assert {(truth, candidate) for truth, candidate, _ in matches} == {(0, 1), (1, 0)}
    assert sum(overlap for _, _, overlap in matches) == pytest.approx(1.65)


def test_matching_matches_brute_force_optimum_for_small_graphs() -> None:
    rng = random.Random(20261230)
    for truth_count in range(1, 5):
        for candidate_count in range(1, 5):
            for _ in range(10):
                edges = []
                for _ in range(truth_count):
                    row = [
                        (candidate, round(rng.uniform(0.5, 1.0), 3))
                        for candidate in range(candidate_count)
                        if rng.random() < 0.6
                    ]
                    edges.append(row)
                actual = _maximum_matching(edges, candidate_count)
                choices = [
                    [None, *(candidate for candidate, _ in row)] for row in edges
                ]
                best = (0, 0.0)
                overlap_lookup = {
                    (truth, candidate): overlap
                    for truth, row in enumerate(edges)
                    for candidate, overlap in row
                }
                for assignment in product(*choices):
                    matched_candidates = [
                        item for item in assignment if item is not None
                    ]
                    if len(matched_candidates) != len(set(matched_candidates)):
                        continue
                    objective = (
                        len(matched_candidates),
                        sum(
                            overlap_lookup[(truth, candidate)]
                            for truth, candidate in enumerate(assignment)
                            if candidate is not None
                        ),
                    )
                    best = max(best, objective)
                assert len(actual) == best[0]
                assert sum(overlap for _, _, overlap in actual) == pytest.approx(
                    best[1]
                )


def test_duplicate_proposal_counts_as_false_positive(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [_candidate("p1", [10, 10, 30, 30]), _candidate("p2", [10, 10, 30, 30])],
    )

    metrics = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]["geometry_only"]

    assert (
        metrics["true_positives"],
        metrics["false_positives"],
        metrics["false_negatives"],
    ) == (1, 1, 0)
    assert metrics["precision"] == 0.5


def test_candidate_on_wrong_page_does_not_match(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30], page=0)],
        [_candidate("p1", [10, 10, 30, 30], page=1)],
        page_count=2,
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]

    assert result["geometry_only"]["true_positives"] == 0
    assert result["geometry_only"]["false_positives"] == 1
    assert result["geometry_only"]["false_negatives"] == 1


def test_image_block_is_geometry_match_but_type_error(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [_candidate("p1", [10, 10, 30, 30], block_type="image")],
    )

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]

    assert result["geometry_only"]["true_positives"] == 1
    assert result["mineru_chart_type_only"]["true_positives"] == 0
    assert result["mineru_chart_type_only"]["false_positives"] == 1
    assert result["mineru_chart_type_only"]["false_negatives"] == 1


def test_empty_candidate_manifest_counts_all_regions_as_missed(tmp_path: Path) -> None:
    gold, candidates = _inputs(tmp_path, [_gold("g1", [10, 10, 30, 30])], [])

    metrics = score_pdf_detection(gold, candidates, thresholds=(0.5,))[
        "threshold_results"
    ][0]["geometry_only"]

    assert metrics["true_positives"] == 0
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 1
    assert metrics["recall"] == 0.0


def test_explicit_zero_chart_document_is_counted_without_source_details(
    tmp_path: Path,
) -> None:
    gold, candidates = _inputs(tmp_path, [_gold("g1", [10, 10, 30, 30])], [])
    empty_doc = _pdf(tmp_path / "no-chart.pdf", marker="no-chart")

    result = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), source_pdfs=(empty_doc,)
    )

    assert result["document_count"] == 2
    assert result["explicitly_listed_documents_without_chart_annotations"] == 1
    assert result["threshold_results"][0]["document_cluster_bootstrap"]["clusters"] == 1
    assert len(result["documents"]) == 2
    assert all("source_pdf" not in row for row in result["documents"])


def test_negative_only_corpus_counts_mineru_proposal_as_false_positive(
    tmp_path: Path,
) -> None:
    gold_dir, candidate_dir = tmp_path / "gold", tmp_path / "candidates"
    gold_dir.mkdir()
    candidate_dir.mkdir()
    gold = _write_jsonl(gold_dir / "manifest.jsonl", [])
    source = _pdf(candidate_dir / "source.pdf")
    candidates = _write_jsonl(
        candidate_dir / "manifest.jsonl", [_candidate("p1", [10, 10, 30, 30])]
    )

    result = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), source_pdfs=(source,)
    )
    metrics = result["threshold_results"][0]["geometry_only"]

    assert result["document_count"] == 1
    assert result["explicitly_listed_documents_without_chart_annotations"] == 1
    assert (
        metrics["true_positives"],
        metrics["false_positives"],
        metrics["false_negatives"],
    ) == (
        0,
        1,
        0,
    )
    assert metrics["precision"] == 0.0
    assert metrics["recall"] is None


def test_candidate_without_gold_annotations_requires_explicit_inventory(
    tmp_path: Path,
) -> None:
    gold, candidates = _inputs(tmp_path, [_gold("g1", [10, 10, 30, 30])], [])
    candidate_dir = candidates.parent
    extra_pdf = _pdf(candidate_dir / "unreviewed.pdf", marker="unreviewed")
    candidate_row = _candidate("p2", [10, 10, 30, 30])
    candidate_row["source_pdf"] = "unreviewed.pdf"
    _write_jsonl(candidates, [candidate_row])

    with pytest.raises(ValueError, match="no reviewed chart boxes"):
        score_pdf_detection(gold, candidates)

    result = score_pdf_detection(
        gold, candidates, thresholds=(0.5,), source_pdfs=(extra_pdf,)
    )
    assert result["document_count"] == 2
    assert result["threshold_results"][0]["geometry_only"]["false_positives"] == 1


def test_empty_gold_and_candidate_manifests_need_source_inventory(
    tmp_path: Path,
) -> None:
    gold_dir, candidate_dir = tmp_path / "gold", tmp_path / "candidates"
    gold_dir.mkdir()
    candidate_dir.mkdir()
    gold = _write_jsonl(gold_dir / "manifest.jsonl", [])
    candidates = _write_jsonl(candidate_dir / "manifest.jsonl", [])

    with pytest.raises(ValueError, match="At least one reviewed source PDF"):
        score_pdf_detection(gold, candidates, source_pdfs=())


def test_same_pdf_cannot_cross_splits_between_manifests(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30], split="eval")],
        [_candidate("p1", [10, 10, 30, 30], split="dev")],
    )

    with pytest.raises(ValueError, match="both dev and eval"):
        score_pdf_detection(gold, candidates)


def test_source_pdf_identity_uses_bytes_not_local_filename(tmp_path: Path) -> None:
    gold_dir, candidate_dir = tmp_path / "gold", tmp_path / "candidates"
    gold_dir.mkdir()
    candidate_dir.mkdir()
    _pdf(gold_dir / "original.pdf", marker="same")
    (candidate_dir / "renamed.pdf").write_bytes(
        (gold_dir / "original.pdf").read_bytes()
    )
    gold_row = _gold("g1", [10, 10, 30, 30])
    gold_row["source_pdf"] = "original.pdf"
    candidate_row = _candidate("p1", [10, 10, 30, 30])
    candidate_row["source_pdf"] = "renamed.pdf"
    gold = _write_jsonl(gold_dir / "manifest.jsonl", [gold_row])
    candidates = _write_jsonl(candidate_dir / "manifest.jsonl", [candidate_row])

    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))

    assert result["document_count"] == 1
    assert result["threshold_results"][0]["geometry_only"]["true_positives"] == 1


def test_rejects_bbox_beyond_source_page(tmp_path: Path) -> None:
    gold, candidates = _inputs(tmp_path, [_gold("g1", [10, 10, 101, 30])], [])

    with pytest.raises(ValueError, match="extends beyond"):
        score_pdf_detection(gold, candidates)


def test_clips_mineru_rounding_overflow_before_iou(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [90, 90, 100, 100])],
        [_candidate("p1", [90, 90, 100.25, 100.25])],
    )

    metrics = score_pdf_detection(gold, candidates, thresholds=(1.0,))[
        "threshold_results"
    ][0]["geometry_only"]

    assert metrics["true_positives"] == 1
    assert metrics["matched_mean_iou"] == 1.0


def test_rejects_candidate_beyond_mineru_rounding_tolerance(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [90, 90, 100, 100])],
        [_candidate("p1", [90, 90, 100.51, 100.51])],
    )

    with pytest.raises(ValueError, match="extends beyond"):
        score_pdf_detection(gold, candidates)


def test_rejects_duplicate_crop_ids(tmp_path: Path) -> None:
    gold, candidates = _inputs(
        tmp_path,
        [_gold("g1", [10, 10, 30, 30])],
        [_candidate("p1", [10, 10, 30, 30]), _candidate("p1", [40, 40, 60, 60])],
    )

    with pytest.raises(ValueError, match="Duplicate crop_id"):
        score_pdf_detection(gold, candidates)


@pytest.mark.parametrize("malformed_row", ["null", "[]", '"text"'])
def test_rejects_non_object_candidate_rows(tmp_path: Path, malformed_row: str) -> None:
    gold, candidates = _inputs(tmp_path, [_gold("g1", [10, 10, 30, 30])], [])
    candidates.write_text(malformed_row + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a JSON object"):
        score_pdf_detection(gold, candidates)


def test_report_contains_no_local_paths_or_source_hashes(tmp_path: Path) -> None:
    gold_row = _gold("g1", [10, 10, 30, 30])
    gold_row["source_url"] = "https://user:secret@example.org/file.pdf?token=private"
    gold, candidates = _inputs(
        tmp_path, [gold_row], [_candidate("p1", [10, 10, 30, 30])]
    )
    result = score_pdf_detection(gold, candidates, thresholds=(0.5,))
    output = write_pdf_detection_report(result, tmp_path / "report")
    report_text = output.read_text(encoding="utf-8") + (
        output.parent / "documents.jsonl"
    ).read_text(encoding="utf-8")

    assert str(tmp_path) not in report_text
    assert "source.pdf" not in report_text
    assert "secret" not in report_text
    assert "token=private" not in report_text
    assert "sha256" not in report_text.lower()
    assert (output.parent / "documents.jsonl").exists()
    with pytest.raises(ValueError, match="new or empty"):
        write_pdf_detection_report(result, output.parent)


def test_cli_writes_report_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gold, candidates = _inputs(
        tmp_path, [_gold("g1", [10, 10, 30, 30])], [_candidate("p1", [10, 10, 30, 30])]
    )
    output = tmp_path / "report"

    assert (
        main(
            [
                "pdf-detect",
                "score",
                "--gold-manifest",
                str(gold),
                "--candidate-manifest",
                str(candidates),
                "--iou-threshold",
                "0.5",
                "0.75",
                "--bootstrap-draws",
                "100",
                "--bootstrap-seed",
                "9",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    assert "PDF chart detection report" in capsys.readouterr().out
    payload = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert [item["iou_threshold"] for item in payload["threshold_results"]] == [
        0.5,
        0.75,
    ]
    assert payload["document_cluster_bootstrap"]["draws"] == 100
    assert payload["document_cluster_bootstrap"]["seed"] == 9
    assert (
        payload["threshold_results"][0]["document_cluster_bootstrap"]["clusters"] == 1
    )
