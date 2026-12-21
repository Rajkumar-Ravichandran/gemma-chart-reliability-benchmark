"""Tests for chart abstain portfolio export."""

from chartscope.abstain_portfolio_export import (
    build_abstain_gate_report,
    false_success_count,
    row_is_false_success,
)


def test_false_success_on_unanswerable_answer() -> None:
    row = {
        "answerability": "unanswerable",
        "parse_ok": True,
        "abstain": False,
        "expected_answer": "INSUFFICIENT",
    }
    assert row_is_false_success(row)
    assert false_success_count([row]) == 1


def test_abstain_passes_gate() -> None:
    rows = [
        {
            "answerability": "unanswerable",
            "parse_ok": True,
            "abstain": True,
            "expected_answer": "INSUFFICIENT",
        },
        {
            "answerability": "answerable",
            "parse_ok": True,
            "abstain": False,
            "expected_answer": "42",
        },
    ]
    report = build_abstain_gate_report(rows, report_id="chart-smoke-v1")
    assert report["gate"]["status"] == "pass"
    assert report["false_successes"] == 0