# Abstain compose (vision ↔ decisions ↔ TraceBench)

ChartScope marks **unanswerable** controls and `INSUFFICIENT` gold. Answering anyway is a **false success** — the same gate name as [ds-decision-agents `abstain_portfolio_export`](https://github.com/Rajkumar-Ravichandran/ds-decision-agents/blob/main/docs/integrations/ABSTAIN_COMPOSE.md) and TraceBench [Evidence Ledgers](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/EVIDENCE_LEDGERS.md).

Discover rollup: scored rows → [`scripts/build_abstain_discover_summary.py`](../../scripts/build_abstain_discover_summary.py) + [`examples/abstain/chart-rows-sketch.json`](../../examples/abstain/chart-rows-sketch.json) → TraceBench `abstain-discover-import` ([`ABSTAIN_DISCOVER.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/ABSTAIN_DISCOVER.md)). Hub parity: pinned [`chartscope-gemma-sketch.json`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/examples/abstain/chartscope-gemma-sketch.json) (`tests/test_chartscope_gemma_sketch_parity.py`); hub manifest case **`chartscope-abstain`** in agent-evals-lab [`discover_ship_sketch_manifest.json`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/data/fixtures/discover_ship_sketch_manifest.json). Portfolio hub gate: [`portfolio_goal_verify.sh`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/scripts/portfolio_goal_verify.sh). GHA: `chartscope-abstain-compose.yml`.

## End-to-end compose (TraceBench sibling)

```bash
python scripts/compose_abstain_discover_stack.py \
  --rows examples/abstain/chart-rows-sketch.json \
  --run-id chartscope-abstain-sketch \
  --out-dir output/abstain-compose \
  --tracebench-import
```

Writes portable summary, RELAI discover audit, and [`discover-ship-gate`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DISCOVER_SHIP_COMPOSE.md) receipt under `--out-dir`. The checked-in sketch includes one chart false success → **hold** (expected). Use `--require-zero-false-success` when gating a real MLX run.

CI: [`.github/workflows/chartscope-abstain-compose.yml`](../../.github/workflows/chartscope-abstain-compose.yml).

## Offline gate report

```python
from chartscope.abstain_portfolio_export import build_abstain_gate_report_from_scored

report = build_abstain_gate_report_from_scored(scored_json, report_id="mlx-smoke-v1")
assert report["gate"]["status"] == "pass"
```

`scoring.py` already reports `unsupported_answer_rate` on unanswerable rows; this export packages **`false_successes`** for portfolio compose scripts.

Portfolio hub: `github-portfolio/ABSTAIN_GATE_COMPOSE.md` (compose order with decisions + TraceBench ledgers).

When chart or UI copy feeds **ship/hold**, stack abstain export before TraceBench harness discover ([`TRACE_DISCOVER_COMPOSE`](https://github.com/Rajkumar-Ravichandran/ds-decision-agents/blob/main/docs/integrations/TRACE_DISCOVER_COMPOSE.md) on ds-decision-agents).

Ledger: `github-portfolio/TREND_LEDGER.jsonl`.