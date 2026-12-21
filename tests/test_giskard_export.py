from __future__ import annotations

from pathlib import Path

import pytest

from chartscope.deepeval_export import build_case_golden
from chartscope.giskard_export import (
    case_passes,
    export_suite_from_score,
    golden_to_test_case,
    suite_pass_rate,
)
from chartscope.inference import run_inference
from chartscope.scoring import score_run


def test_abstention_maps_to_pass_check() -> None:
    golden = build_case_golden({
        "example_id": "ex",
        "question_id": "q",
        "question": "Trend?",
        "expected_answer": "INSUFFICIENT",
        "prediction": None,
        "abstain": True,
        "parse_ok": True,
        "correct": False,
        "confidence": None,
        "control": "image",
    })
    case = golden_to_test_case(golden)
    assert case_passes(case)
    assert case["checks"][0]["name"] == "task_completion"


@pytest.mark.integration
def test_fixture_run_exports_giskard_suite(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture", per_cell=1)
    scored = score_run(dataset_dir, run_dir)
    suite = export_suite_from_score(scored, suite_id="fixture-smoke")
    assert suite["test_cases"]
    assert 0 <= suite_pass_rate(suite) <= 1