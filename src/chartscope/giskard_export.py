"""Giskard-shaped chart QA suites from ChartScope goldens (synthetic truth, no giskard)."""

from __future__ import annotations

from typing import Any

from chartscope.deepeval_export import export_goldens_from_score

SCHEMA_VERSION = 1


def _status(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def golden_to_test_case(golden: dict[str, Any]) -> dict[str, Any]:
    metrics = golden.get("metrics") or {}
    checks = []
    for name, payload in metrics.items():
        if not isinstance(payload, dict):
            continue
        passed = bool(payload.get("passed"))
        checks.append({
            "name": name,
            "status": _status(passed),
            "detail": str(payload.get("method", payload.get("control", ""))),
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "id": golden.get("case_id", "case"),
        "input": golden.get("input", ""),
        "checks": checks,
    }


def export_suite_from_score(scored: dict[str, Any], *, suite_id: str) -> dict[str, Any]:
    goldens = export_goldens_from_score(scored)
    cases = [golden_to_test_case(golden) for golden in goldens]
    if not cases:
        raise ValueError("scored rows produced no test cases")
    return {
        "schema_version": SCHEMA_VERSION,
        "producer": "chartscope.giskard_export",
        "suite_id": suite_id,
        "test_cases": cases,
    }


def case_passes(case: dict[str, Any]) -> bool:
    checks = case.get("checks") or []
    return bool(checks) and all(item.get("status") == "PASS" for item in checks)


def suite_pass_rate(suite: dict[str, Any]) -> float:
    cases = suite.get("test_cases") or []
    if not cases:
        return 0.0
    return sum(1 for case in cases if case_passes(case)) / len(cases)
