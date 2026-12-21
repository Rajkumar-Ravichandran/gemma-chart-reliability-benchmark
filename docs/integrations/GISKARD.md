# Giskard (trend note)

[Giskard-AI/giskard-oss](https://github.com/Giskard-AI/giskard-oss) v3 focuses on dynamic agent checks. ChartScope already scores against **synthetic chart gold**.

## Portfolio twist

`chartscope.giskard_export` mirrors [`deepeval_export`](DEEPEVAL.md) as PASS/FAIL **checks** (`task_completion`, `chart_control`) without installing giskard.

```python
from chartscope.inference import run_inference
from chartscope.scoring import score_run
from chartscope.giskard_export import export_suite_from_score, suite_pass_rate

scored = score_run(dataset_dir, run_dir)
suite = export_suite_from_score(scored, suite_id="chart-run-1")
assert suite_pass_rate(suite) >= 0.0
```

Ledger: `github-portfolio/TREND_LEDGER.jsonl`. Decision-agent parity: [ds-decision `giskard_export`](https://github.com/Rajkumar-Ravichandran/ds-decision-agents/blob/main/docs/integrations/GISKARD.md).