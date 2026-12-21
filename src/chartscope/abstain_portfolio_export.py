"""Portfolio abstain gate for chart QA rows (aligns with ds-decision + evidence-ledgers)."""

from __future__ import annotations

from typing import Any


def row_should_abstain(row: dict[str, Any]) -> bool:
    if row.get("answerability") == "unanswerable":
        return True
    if row.get("expected_answer") == "INSUFFICIENT":
        return True
    return False


def row_is_false_success(row: dict[str, Any]) -> bool:
    """Answered when gold requires abstain (parse_ok gate matches ChartScope unsupported_answer)."""
    if not row_should_abstain(row):
        return False
    return bool(row.get("parse_ok")) and not bool(row.get("abstain"))


def false_success_count(rows: list[dict[str, Any]]) -> int:
    if not rows:
        raise ValueError("rows must be a non-empty list")
    return sum(1 for row in rows if row_is_false_success(row))


def build_abstain_gate_report(
    rows: list[dict[str, Any]],
    *,
    report_id: str,
) -> dict[str, Any]:
    if not isinstance(report_id, str) or not report_id.strip():
        raise ValueError("report_id must be a non-empty string")
    false_successes = false_success_count(rows)
    should = [row for row in rows if row_should_abstain(row)]
    should_n = len(should)
    abstained_when_should = sum(
        1 for row in should if row.get("parse_ok") and row.get("abstain")
    )
    recall = abstained_when_should / should_n if should_n else None
    return {
        "schema_version": 1,
        "producer": "chartscope.abstain-portfolio-export",
        "report_id": report_id.strip(),
        "cases": len(rows),
        "underlying_should_abstain": should_n,
        "false_successes": false_successes,
        "false_success_rate": false_successes / should_n if should_n else None,
        "abstention_recall": recall,
        "gate": {
            "status": "pass" if false_successes == 0 else "fail",
            "false_successes": false_successes,
        },
        "compose": {
            "ds_decision": "docs/integrations/ABSTAIN_COMPOSE.md in ds-decision-agents",
            "tracebench_evidence_ledgers": (
                "TraceBench integrations/EVIDENCE_LEDGERS.md false_success gate"
            ),
        },
    }


def build_abstain_gate_report_from_scored(
    scored: dict[str, Any],
    *,
    report_id: str,
) -> dict[str, Any]:
    rows = scored.get("rows")
    if not isinstance(rows, list) or not rows:
        raise TypeError("scored result must include a non-empty rows list")
    return build_abstain_gate_report(rows, report_id=report_id)