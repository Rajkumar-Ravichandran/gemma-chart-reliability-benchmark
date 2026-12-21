# Portfolio eval stack (ChartScope)

ChartScope measures **multimodal chart reading** on controlled synthetic data with known answers and negative controls. It complements agent-level evals in the rest of the portfolio.

| Repo | Role |
|------|------|
| [TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench) | Regression on agent **traces** (tool order, safety). Use when a chart QA flow is an agent with tools, not a single VLM call. |
| [ds-decision-agents](https://github.com/Rajkumar-Ravichandran/ds-decision-agents) | Decision quality on experiment/RCA/causal **simulators** — not vision. |
| [knowledge-graph-data-agent](https://github.com/Rajkumar-Ravichandran/knowledge-graph-data-agent) | Warehouse metrics agent; charts in prod often come **after** SQL, not from pixels alone. |

## Trend note: ChartVLM / ChartX

[ChartVLM](https://github.com/InternScience/ChartVLM) targets **complicated real-world chart reasoning** at benchmark scale. ChartScope’s twist is the opposite tradeoff: **fully synthetic, split-isolated, local, and ablatable** (image-only vs question-only vs wrong-image controls). Use ChartScope to debug a pinned local Gemma build; use external chart benchmarks for external validity claims.

## Compose a multimodal agent eval

1. ChartScope — did the vision path read the right encodings for this renderer preset?
2. TraceBench — if the model sits in a tool loop, did retrieval or compression drop chart-relevant evidence?
3. ds-decision — if the chart feeds a ship/hold metric decision, did the stats layer get grounded outputs?

**DeepEval-shaped export (no LLM judge):** [`integrations/DEEPEVAL.md`](integrations/DEEPEVAL.md) and `chartscope.deepeval_export`.

**Giskard-shaped suites (no giskard in CI):** [`integrations/GISKARD.md`](integrations/GISKARD.md) and `chartscope.giskard_export`.