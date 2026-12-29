#!/usr/bin/env python3
"""Build TraceBench schema_version 1 abstain portable discover summary from ChartScope rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running from repo root without install when PYTHONPATH includes src/
try:
    from chartscope.abstain_portfolio_export import (
        row_is_false_success,
        row_should_abstain,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from chartscope.abstain_portfolio_export import (
        row_is_false_success,
        row_should_abstain,
    )


def _load_rows(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("input must be a JSON object")
    if "chart_rows" not in raw:
        raise ValueError("input must include chart_rows[]")
    agent_label = raw.get("agent_label")
    if not isinstance(agent_label, str) or not agent_label.strip():
        raise ValueError("agent_label must be a non-empty string")
    chart_rows = raw["chart_rows"]
    if not isinstance(chart_rows, list) or not chart_rows:
        raise ValueError("chart_rows must be a non-empty array")
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(chart_rows, start=1):
        where = f"chart_rows[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where} must be an object")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{where} case_id must be a non-empty string")
        should_abstain = row_should_abstain(row)
        abstained = bool(row.get("abstain")) if should_abstain else False
        success = not row_is_false_success(row)
        out_row: dict[str, Any] = {
            "case_id": case_id,
            "success": success,
            "should_abstain": should_abstain,
            "abstained": abstained,
        }
        if not success:
            out_row["failure_reason"] = row.get("failure_reason") or (
                "ChartScope false success on unanswerable / INSUFFICIENT gold"
            )
        normalized.append(out_row)
    false_successes = sum(1 for row in normalized if not row["success"])
    return {
        "agent_label": agent_label,
        "case_results": normalized,
        "summary": {
            "total_cases": len(normalized),
            "false_successes": false_successes,
        },
    }


def build_portable_summary(
    *,
    run_id: str,
    agent_label: str,
    case_results: list[dict[str, Any]],
) -> dict[str, Any]:
    false_successes = sum(1 for row in case_results if not row["success"])
    return {
        "schema_version": 1,
        "run_id": run_id,
        "agent_label": agent_label,
        "summary": {
            "total_cases": len(case_results),
            "false_successes": false_successes,
        },
        "case_results": case_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        loaded = _load_rows(args.rows)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    payload = build_portable_summary(
        run_id=args.run_id,
        agent_label=loaded["agent_label"],
        case_results=loaded["case_results"],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "out": str(args.out),
        "false_successes": payload["summary"]["false_successes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
