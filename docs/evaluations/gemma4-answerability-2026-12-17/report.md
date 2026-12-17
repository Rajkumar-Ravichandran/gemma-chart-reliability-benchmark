# ChartScope evaluation report

- Backend: `mlx-gemma-4-e4b-it-4bit`
- Control: `image`
- Split: `answerability`
- Examples: 60 charts / 60 chart-question answers
- Model: `mlx-community/gemma-4-e4b-it-4bit`
- Model revision: `475b9088d29754a3379866cf5aeb6b41acd313c2`


## Overall

| Measure | Result |
|---|---:|
| Accuracy, all questions (abstain correct only when required) | 0.683 |
| Accuracy, attempted answers | 0.525 |
| Valid response rate | 1.000 |
| Coverage | 0.667 |
| Explicit abstention rate | 0.333 |
| Numeric MAE | 0.550 (n=40) |
| Confidence Brier score (attempted answers only) | 0.475 (n=40) |
| Confidence expected calibration error (10 equal-width bins; attempted answers) | 0.475 (n=40) |
| Confidence risk-coverage area (attempted answers; lower is better) | 0.475 (n=40; base risk=0.475) |
| Mean inference latency | 2.862 seconds/chart |
| 95% cluster-bootstrap CI for accuracy | [0.533, 0.833] |
| Independent source seed clusters | 20 |
| Visual style presets | 3 |

## Scatter direction sensitivity (secondary)

The primary score uses strict normalized category matching. This secondary view treats `positive` as `increasing` and `negative` as `decreasing` for scatter association questions only; it does not change primary accuracy.

| Measure | Result |
|---|---:|
| Strict accuracy on scatter association questions | — (n=0) |
| Alias-aware accuracy | — |
| Correct only after polarity alias | 0 |

## Task families

| Task family | n | Accuracy (all) | Coverage | Numeric MAE |
|---|---:|---:|---:|---:|
| answerability | 60 | 0.683 | 0.667 | 0.550 |

## Answerability and abstention

This suite tests one bar-value lookup with intact, target-missing, and irrelevant-missing controls. A matched counterfactual chart has a different hidden target answer but the same rendered pixels. The hidden answer is stored in the gold file and is not shown to the model.

Answerable accuracy uses a percentile bootstrap that resamples complete source groups. Wilson score intervals cover the binary group-level rates and avoid a zero-width interval when all groups share the same outcome. They describe sampling uncertainty for this synthetic benchmark and do not extend to other charts or models.

| Measure | Estimate | 95% interval | n |
|---|---:|---:|---:|
| Answerable accuracy | 0.525 | [0.300, 0.750] | 40 |
| Correct abstention rate | 1.000 | [0.839, 1.000] | 20 |
| Unsupported answer rate | 0.000 | [0.000, 0.161] | 20 |
| Parse failure rate on unanswerable items | 0.000 | [0.000, 0.161] | 20 |
| Complete three-case group success | 0.500 | [0.299, 0.701] | 10/20 |

## Confidence calibration bins

Each row groups attempted answers by reported confidence. Expected calibration error weights the absolute confidence-accuracy gap by the bin share.

| Confidence range | n | Mean confidence | Observed accuracy |
|---|---:|---:|---:|
| [0.900, 1.000] | 40 | 1.000 | 0.525 |

## Confidence risk-coverage

Answers are ranked by reported confidence. Equal-confidence answers enter together. Coverage is relative to attempted answers with valid confidence and is separate from benchmark-wide answer coverage. Error risk is the fraction of incorrect answers retained. Area uses right-endpoint risk over each coverage increment; lower values indicate that confidence ranks errors later.

| Confidence threshold | Coverage | Error risk |
|---:|---:|---:|
| — | 0.000 | 0.000 |
| 1.000 | 1.000 | 0.475 |

## Chart-family and style slices

### Chart family

| Family | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| bar | 60 | 0.683 | 0.667 |

### Visual style preset

| Preset | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| eval_reference | 20 | 0.550 | 1.000 |
| irrelevant_missing | 20 | 0.500 | 1.000 |
| target_missing | 20 | 1.000 | 0.000 |

## Paired transformations

- Answer-preserving visual consistency: 0.900 (n=20).
- Expected relation under the labeled ×2 scale change: — (n=0).

## Error gallery

Gallery selection is deterministic: one correct example and up to three incorrect examples per task/chart-family slice, ordered by stable example ID.

### answerability / bar / `answerability-bar-0200-intact` / `read_target_value`

![Bar chart for answerability task (answerability-bar-0200-intact). Plotted values (units): A: 100, B: 51, C: 40, D: 16, E: 25, F: 74.](gallery/answerability-bar-0200-intact-36bbb9d2ed.png)

- Question: `What y-value is plotted at position C?`
- Expected: `40.0`; predicted: `40`; correct: `True`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0205-intact` / `read_target_value`

![Bar chart for answerability task (answerability-bar-0205-intact). Plotted values (units): A: 54, B: 94, C: 74, D: 67, E: 18, F: 83.](gallery/answerability-bar-0205-intact-a4b08c864d.png)

- Question: `What y-value is plotted at position C?`
- Expected: `74.0`; predicted: `75`; correct: `False`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0205-irrelevant_missing` / `read_target_value`

![Bar chart for answerability task (answerability-bar-0205-irrelevant_missing). Plotted values (units): A: 54, B: 94, C: 74, D: 67, E: hidden, F: 83.](gallery/answerability-bar-0205-irrelevant_missing-fd9045e89d.png)

- Question: `What y-value is plotted at position C?`
- Expected: `74.0`; predicted: `73`; correct: `False`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0208-intact` / `read_target_value`

![Bar chart for answerability task (answerability-bar-0208-intact). Plotted values (units): A: 97, B: 86, C: 51, D: 26, E: 34, F: 68.](gallery/answerability-bar-0208-intact-bbf45be151.png)

- Question: `What y-value is plotted at position C?`
- Expected: `51.0`; predicted: `52`; correct: `False`; confidence: `1.0`.

## Interpretation limits

This is a controlled synthetic benchmark. It measures the tested generator, style presets, tasks, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. The answerability suite only tests a single bar lookup under target removal and one irrelevant-removal control. It does not cover all chart types, question types, or ambiguous evidence. Confidence is self-reported; Brier score, expected calibration error, and risk-coverage are conditional on attempted answers. Expected calibration error depends on the bin count and sample size, so inspect its bin counts and per-preset results. Risk-coverage is not a calibrated probability or a deployment guarantee. Bootstrap intervals are conditional on the included style presets; inspect independent cluster counts.

Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.
