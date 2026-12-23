# Portfolio eval stack (ChartScope)

ChartScope measures **multimodal chart reading** on controlled synthetic data with known answers and negative controls. It complements agent-level evals in the rest of the portfolio.

| Repo | Role |
|------|------|
| [TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench) | Regression on agent **traces** (tool order, safety). Hub: [`integrations/PORTFOLIO_EVALS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/PORTFOLIO_EVALS.md) (evidence gates, evidence-ledgers abstain, harness A/B). |
| [ds-decision-agents](https://github.com/Rajkumar-Ravichandran/ds-decision-agents) | Decision quality on experiment/RCA/causal **simulators** — not vision. |
| [knowledge-graph-data-agent](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent) | Warehouse metrics agent; charts in prod often come **after** SQL, not from pixels alone. |

## Trend note: ChartVLM / ChartX

[ChartVLM](https://github.com/InternScience/ChartVLM) targets **complicated real-world chart reasoning** at benchmark scale. ChartScope’s twist is the opposite tradeoff: **fully synthetic, split-isolated, local, and ablatable** (image-only vs question-only vs wrong-image controls). Use ChartScope to debug a pinned local Gemma build; use external chart benchmarks for external validity claims.

## Compose a multimodal agent eval

1. ChartScope — did the vision path read the right encodings for this renderer preset?
2. TraceBench — if the model sits in a tool loop, did retrieval or compression drop chart-relevant evidence?
3. ds-decision — if the chart feeds a ship/hold metric decision, did the stats layer get grounded outputs?

When the same agent also runs coding or harness tasks, import **portable** external run summaries into TraceBench discover audits (τ-bench, Harbor, RSI Eval, DAB, BrowseComp-Plus, Skillgrade, SkillEvaluator, Verdict QA, claw-eval Pass^3, FrontierHarness, SanityHarness) per [`ds-decision` `TRACE_DISCOVER_COMPOSE`](https://github.com/Rajkumar-Ravichandran/ds-decision-agents/blob/main/docs/integrations/TRACE_DISCOVER_COMPOSE.md), sketch index [`examples/portable-discover/README.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/examples/portable-discover/README.md) (**26** importers incl. [`acg-discover-import`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/ACG.md) / [agent-context-graph](https://github.com/Rajkumar-Ravichandran/agent-context-graph)), Harbor/TB picker [`TERMINAL_BENCH_COMPOSE`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TERMINAL_BENCH_COMPOSE.md), warehouse SQL rollup [`DAB_DISCOVER`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DAB_DISCOVER.md) (row builder [`build_dab_discover_summary.py`](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/blob/main/eval/build_dab_discover_summary.py)), deep-research rollup [`BROWSECOMP_DISCOVER`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/BROWSECOMP_DISCOVER.md) (KGA [`build_browsecomp_discover_summary.py`](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/blob/main/eval/build_browsecomp_discover_summary.py)), and tier-1 skill gates [`SKILLEVALUATOR_DISCOVER`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/SKILLEVALUATOR_DISCOVER.md) (rows [`build_skillevaluator_discover_summary.py`](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent/blob/main/eval/build_skillevaluator_discover_summary.py)), Verdict [`VERDICT`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/VERDICT.md) (rows [`build_verdict_discover_summary.py`](https://github.com/Rajkumar-Ravichandran/Credit-Card-Tracker-App/blob/main/scripts/build_verdict_discover_summary.py)), ResolveLab fault desks [`RESOLVELAB_DISCOVER`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/RESOLVELAB_DISCOVER.md), Tracely CI gates [`TRACELY_DISCOVER`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/TRACELY_DISCOVER.md), EvalView golden diffs [`EVALVIEW`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/EVALVIEW.md)) before trusting multimodal + tool claims together.

**DeepEval-shaped export (no LLM judge):** [`integrations/DEEPEVAL.md`](integrations/DEEPEVAL.md) and `chartscope.deepeval_export`.

**Giskard-shaped suites (no giskard in CI):** [`integrations/GISKARD.md`](integrations/GISKARD.md) and `chartscope.giskard_export`.

**Abstain compose:** [`integrations/ABSTAIN_COMPOSE.md`](integrations/ABSTAIN_COMPOSE.md) — `chartscope.abstain_portfolio_export` false_success gate (pairs ds-decision + TraceBench evidence-ledgers); [`scripts/compose_abstain_discover_stack.py`](../../scripts/compose_abstain_discover_stack.py) → `abstain-discover-import` → [`discover-ship-gate`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/DISCOVER_SHIP_COMPOSE.md).

**AgentBus / NOCA (Dec 2025):** Paid vision/API gateways (AgentBus) and computer-use sandboxes (NOCA) are **trace layers**, not ChartScope pixels. When exports include `agentbus.cost.usd`, use TraceBench [`AGENTBUS.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/AGENTBUS.md); for browser/desktop tool loops, [`NOCA.md`](https://github.com/Rajkumar-Ravichandran/TraceBench/blob/main/integrations/NOCA.md). Run ChartScope first for encoding correctness, then OTLP gates for spend and tool errors.

**Hub discover compose:** agent-evals-lab [`DISCOVER_COMPOSE_CATALOG.md`](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/integrations/DISCOVER_COMPOSE_CATALOG.md) (**18** trend + **2** portfolio compose guides; **28** pinned sketch manifest).