"""DeepEval-shaped goldens from ChartScope scored rows (synthetic ground truth, no LLM judge)."""

from __future__ import annotations

import json
from typing import Any

SCHEMA_VERSION = 1


def build_case_golden(row: dict[str, Any]) -> dict[str, Any]:
    """Map one scored question row to a deterministic task-completion golden."""
    requires_abstention = row.get("expected_answer") == "INSUFFICIENT"
    if requires_abstention:
        task_pass = bool(row.get("parse_ok") and row.get("abstain"))
        method = "gold requires abstention; pass when parse_ok and abstain"
    else:
        task_pass = bool(row.get("correct"))
        method = "exact ChartScope scoring (_is_correct); no LLM judge"
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": f"{row['example_id']}::{row['question_id']}",
        "input": row.get("question") or "",
        "actual_output": json.dumps(
            {
                "prediction": row.get("prediction"),
                "abstain": row.get("abstain"),
                "confidence": row.get("confidence"),
            },
            sort_keys=True,
        ),
        "expected_output": str(row.get("expected_answer")),
        "metrics": {
            "task_completion": {"passed": task_pass, "method": method},
            "chart_control": {
                "passed": row.get("control") == "image" or row.get("control") is not None,
                "control": row.get("control"),
            },
        },
    }


def export_goldens_from_score(scored: dict[str, Any]) -> list[dict[str, Any]]:
    rows = scored.get("rows")
    if not isinstance(rows, list):
        raise TypeError("scored result must include a rows list")
    return [build_case_golden(row) for row in rows]


def evaluate_gate(
    goldens: list[dict[str, Any]],
    *,
    min_task_completion_rate: float = 0.0,
) -> dict[str, Any]:
    if not 0 <= min_task_completion_rate <= 1:
        raise ValueError("min_task_completion_rate must be between 0 and 1")
    if not goldens:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "fail",
            "failures": [{"check": "non_empty", "message": "no goldens"}],
            "task_completion_rate": None,
        }
    passed = sum(g["metrics"]["task_completion"]["passed"] for g in goldens)
    rate = passed / len(goldens)
    failures: list[dict[str, Any]] = []
    if rate < min_task_completion_rate:
        failures.append({
            "check": "min_task_completion_rate",
            "minimum": min_task_completion_rate,
            "actual": rate,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass" if not failures else "fail",
        "cases": len(goldens),
        "task_completion_rate": rate,
        "failures": failures,
    }


def render_gate_markdown(scored: dict[str, Any], gate: dict[str, Any]) -> str:
    run = scored.get("run") or {}
    lines = [
        "### ChartScope → DeepEval export (deterministic)",
        "",
        f"- **run**: `{run.get('run_id', 'unknown')}`",
        f"- **backend**: `{run.get('backend', 'unknown')}`",
        f"- **gate**: `{gate['status']}`",
        f"- **task completion rate**: {gate['task_completion_rate']:.3f}" if gate["task_completion_rate"] is not None else "- **task completion rate**: —",
        "",
        "<!-- chartscope-deepeval-export -->",
    ]
    return "\n".join(lines)