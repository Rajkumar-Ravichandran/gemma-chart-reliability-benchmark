from __future__ import annotations

from pathlib import Path

from chartscope.deepeval_export import (
    build_case_golden,
    evaluate_gate,
    export_goldens_from_score,
)
from chartscope.inference import run_inference
from chartscope.scoring import score_run


def test_fixture_run_exports_deepeval_goldens(dataset_dir: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "fixture-run"
    run_inference(dataset_dir, run_dir, split="eval", backend_name="fixture", per_cell=1)
    scored = score_run(dataset_dir, run_dir)
    goldens = export_goldens_from_score(scored)
    assert goldens
    assert all(g["schema_version"] == 1 for g in goldens)
    gate = evaluate_gate(goldens, min_task_completion_rate=0.0)
    assert gate["task_completion_rate"] is not None
    assert 0 <= gate["task_completion_rate"] <= 1
    assert gate["status"] == "pass"
    strict_gate = evaluate_gate(goldens, min_task_completion_rate=1.0)
    assert strict_gate["status"] in {"pass", "fail"}


def test_abstention_golden_uses_insufficient_contract() -> None:
    golden = build_case_golden({
        "example_id": "ex",
        "question_id": "q",
        "question": "Is the trend identifiable?",
        "expected_answer": "INSUFFICIENT",
        "prediction": None,
        "abstain": True,
        "parse_ok": True,
        "correct": False,
        "confidence": None,
        "control": "image",
    })
    assert golden["metrics"]["task_completion"]["passed"] is True