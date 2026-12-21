# DeepEval export (ChartScope twist)

[DeepEval](https://github.com/confident-ai/deepeval) v3.9+ emphasizes **LLM-judged** agentic metrics. ChartScope already has **synthetic gold** per question; `chartscope.deepeval_export` maps scored rows to DeepEval-shaped JSON without importing `deepeval`.

## Usage

```python
from chartscope.inference import run_inference
from chartscope.scoring import score_run
from chartscope.deepeval_export import export_goldens_from_score, evaluate_gate

run_inference(data, run_dir, split="eval", backend_name="mlx")
scored = score_run(data, run_dir)
goldens = export_goldens_from_score(scored)
gate = evaluate_gate(goldens, min_task_completion_rate=0.85)
assert gate["status"] == "pass"
```

## Twist vs ChartVLM / external VLMs

External chart benchmarks claim **ecological validity**. This path claims **auditable task completion** on known encodings — pair with [ds-decision-agents](https://github.com/Rajkumar-Ravichandran/ds-decision-agents) when chart output feeds ship/hold metrics.

See also [PORTFOLIO_EVALS.md](../PORTFOLIO_EVALS.md).