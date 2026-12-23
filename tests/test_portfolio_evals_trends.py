"""PORTFOLIO_EVALS links ResolveLab + Tracely discover integrations."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PORTFOLIO_EVALS.md"


def test_portfolio_evals_trend_discover_crosswalk() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "RESOLVELAB_DISCOVER" in text
    assert "TRACELY_DISCOVER" in text
    assert "EVALVIEW" in text
    assert "TRACE_DISCOVER_COMPOSE" in text
    assert "DISCOVER_COMPOSE_CATALOG" in text
    assert "**4** portfolio" in text
    assert "DISCOVER_SHIP_MANIFEST_INDEX" in text
    assert "chartscope-abstain" in text
    assert "portfolio_goal_verify.sh" in text
    assert "**45** pinned sketch manifest" in text
    assert "**39** trend" in text
    assert "ASSERT_EVAL_DISCOVER" in text
    assert "WAKU_GATE_DISCOVER" in text
    assert "HINDSIGHT_SESSION_DISCOVER" in text
    assert "SAFELABS_EVAL_DISCOVER" in text
    assert "CLAWPROBENCH_DISCOVER" in text
    assert "AGENTDOJO_DISCOVER" in text
    assert "PINCHBENCH_DISCOVER" in text
    assert "SECLAW_DISCOVER" in text
    assert "ADR_DETECTOR_DISCOVER" in text
    assert "ADR_BENCH_RUN_DISCOVER" in text
    assert "KEVLAR_DISCOVER" in text
    assert "AGENT_EVAL_LOOP_DISCOVER" in text