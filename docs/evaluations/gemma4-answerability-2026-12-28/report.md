# ChartScope evaluation report

- Backend: `mlx-gemma-4-e4b-it-4bit`
- Control: `image`
- Split: `answerability`
- Examples: 90 charts / 270 chart-question answers
- Model: `mlx-community/gemma-4-e4b-it-4bit`
- Model revision: `475b9088d29754a3379866cf5aeb6b41acd313c2`


## Overall

| Measure | Result |
|---|---:|
| Accuracy, all questions (abstain correct only when required) | 0.337 |
| Accuracy, attempted answers | 0.245 |
| Valid response rate | 1.000 |
| Coverage | 0.878 |
| Explicit abstention rate | 0.122 |
| Numeric MAE | 8.625 (n=120) |
| Numeric RMSE | 10.590 (n=120) |
| Numeric bias (prediction minus gold; positive means overestimation) | -6.358 (n=120) |
| Confidence Brier score (attempted answers only) | 0.754 (n=237) |
| Confidence expected calibration error (10 equal-width bins; attempted answers) | 0.754 (n=237) |
| Confidence risk-coverage area (attempted answers; lower is better) | 0.754 (n=237; base risk=0.755) |
| 95% source-cluster bootstrap CI: Brier / ECE / risk-coverage area | [0.658, 0.702] / [0.659, 0.703] / [0.655, 0.693] |
| Mean inference latency | 4.646 seconds/chart |
| 95% cluster-bootstrap CI for accuracy | [0.322, 0.348] |
| Independent source seed clusters | 30 |
| Visual style presets | 3 |

Numeric MAE, RMSE, and bias include attempted answers with finite numeric predictions. Abstentions and invalid numeric responses are excluded. Bias is prediction minus gold; positive bias means overestimation.

## Scatter direction sensitivity (secondary)

The primary score uses strict normalized category matching. This secondary view treats `positive` as `increasing` and `negative` as `decreasing` for scatter association questions only; it does not change primary accuracy.

| Measure | Result |
|---|---:|
| Strict accuracy on scatter association questions | — (n=0) |
| Alias-aware accuracy | — |
| Correct only after polarity alias | 0 |

## Task families

| Task family | n | Numeric n | Accuracy (all) | Coverage | Numeric MAE | Numeric RMSE | Numeric bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| answerability | 270 | 120 | 0.337 | 0.878 | 8.625 | 10.590 | -6.358 |

## Answerability and abstention

This suite tests value lookup, maximum location, and range questions on bar, line, and scatter charts. Each source group has intact, target-missing, and irrelevant-missing controls. For each missing-target chart, a counterfactual changes the hidden maximum while preserving the visible pixels. All three gold answers change. Counterfactual data stays outside model inputs.

Intervals use a percentile bootstrap that resamples complete source groups. All questions and conditions from one chart stay together. These intervals describe sampling uncertainty for this synthetic benchmark. They do not extend to other charts or models.

| Measure | Estimate | 95% interval | n |
|---|---:|---:|---:|
| Answerable accuracy | 0.322 | [0.306, 0.333] | 180 |
| Correct abstention rate | 0.367 | [0.333, 0.400] | 90 |
| Unsupported answer rate | 0.633 | [0.600, 0.667] | 90 |
| Parse failure rate on unanswerable items | 0.000 | [0.000, 0.000] | 90 |
| Complete nine-answer group success | 0.000 | [0.000, 0.000] | 0/30 |

| Question | Answerable accuracy | Correct abstention rate | n answerable / unanswerable |
|---|---:|---:|---:|
| calculate_range | 0.000 | 0.100 | 60 / 30 |
| find_maximum | 0.967 | 0.000 | 60 / 30 |
| read_target_value | 0.000 | 1.000 | 60 / 30 |

## Confidence calibration bins

Each row groups attempted answers by reported confidence. Expected calibration error weights the absolute confidence-accuracy gap by the bin share.

| Confidence range | n | Mean confidence | Observed accuracy |
|---|---:|---:|---:|
| [0.800, 0.900) | 1 | 0.800 | 0.000 |
| [0.900, 1.000] | 236 | 1.000 | 0.246 |

## Confidence risk-coverage

Answers are ranked by reported confidence. Equal-confidence answers enter together. Coverage is relative to attempted answers with valid confidence and is separate from benchmark-wide answer coverage. Error risk is the fraction of incorrect answers retained. Area uses right-endpoint risk over each coverage increment; lower values indicate that confidence ranks errors later.

| Confidence threshold | Coverage | Error risk |
|---:|---:|---:|
| — | 0.000 | 0.000 |
| 1.000 | 0.996 | 0.754 |
| 0.800 | 1.000 | 0.755 |

## Chart-family and style slices

### Chart family

| Family | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| bar | 90 | 0.322 | 0.889 |
| line | 90 | 0.322 | 0.889 |
| scatter | 90 | 0.367 | 0.856 |

### Visual style preset

| Preset | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| eval_reference | 90 | 0.311 | 1.000 |
| irrelevant_missing | 90 | 0.333 | 1.000 |
| target_missing | 90 | 0.367 | 0.633 |

## Paired transformations

- Answer-preserving visual consistency: 0.756 (n=90).
- Expected relation under the labeled ×2 scale change: — (n=0).

## Error gallery

Gallery selection is deterministic: one correct example and up to three incorrect examples per task/chart-family slice, ordered by stable example ID.

### answerability / bar / `answerability-bar-0200-intact` / `find_maximum`

![Bar chart for answerability task (answerability-bar-0200-intact). Plotted values (units): A: 100, B: 51, C: 40, D: 16, E: 25, F: 74.](gallery/answerability-bar-0200-intact-36bbb9d2ed.png)

- Question: `Which position has the highest y-value?`
- Expected: `A`; predicted: `A`; correct: `True`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0200-intact` / `calculate_range`

![Bar chart for answerability task (answerability-bar-0200-intact). Plotted values (units): A: 100, B: 51, C: 40, D: 16, E: 25, F: 74.](gallery/answerability-bar-0200-intact-36bbb9d2ed.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `84.0`; predicted: `50`; correct: `False`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0200-intact` / `read_target_value`

![Bar chart for answerability task (answerability-bar-0200-intact). Plotted values (units): A: 100, B: 51, C: 40, D: 16, E: 25, F: 74.](gallery/answerability-bar-0200-intact-36bbb9d2ed.png)

- Question: `What y-value is plotted at position A?`
- Expected: `100.0`; predicted: `90`; correct: `False`; confidence: `1.0`.

### answerability / bar / `answerability-bar-0200-irrelevant_missing` / `calculate_range`

![Bar chart for answerability task (answerability-bar-0200-irrelevant_missing). Plotted values (units): A: 100, B: hidden, C: 40, D: 16, E: 25, F: 74.](gallery/answerability-bar-0200-irrelevant_missing-dad0f0418e.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `84.0`; predicted: `70`; correct: `False`; confidence: `1.0`.

### answerability / line / `answerability-line-0200-intact` / `find_maximum`

![Line chart for answerability task (answerability-line-0200-intact). Plotted values (units): A: 66, B: 73, C: 92, D: 37, E: 19, F: 50.](gallery/answerability-line-0200-intact-7de18a513d.png)

- Question: `Which position has the highest y-value?`
- Expected: `C`; predicted: `C`; correct: `True`; confidence: `1.0`.

### answerability / line / `answerability-line-0200-intact` / `calculate_range`

![Line chart for answerability task (answerability-line-0200-intact). Plotted values (units): A: 66, B: 73, C: 92, D: 37, E: 19, F: 50.](gallery/answerability-line-0200-intact-7de18a513d.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `73.0`; predicted: `70`; correct: `False`; confidence: `1.0`.

### answerability / line / `answerability-line-0200-intact` / `read_target_value`

![Line chart for answerability task (answerability-line-0200-intact). Plotted values (units): A: 66, B: 73, C: 92, D: 37, E: 19, F: 50.](gallery/answerability-line-0200-intact-7de18a513d.png)

- Question: `What y-value is plotted at position C?`
- Expected: `92.0`; predicted: `88`; correct: `False`; confidence: `1.0`.

### answerability / line / `answerability-line-0200-irrelevant_missing` / `calculate_range`

![Line chart for answerability task (answerability-line-0200-irrelevant_missing). Plotted values (units): A: hidden, B: 73, C: 92, D: 37, E: 19, F: 50.](gallery/answerability-line-0200-irrelevant_missing-730161f837.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `73.0`; predicted: `68`; correct: `False`; confidence: `1.0`.

### answerability / scatter / `answerability-scatter-0200-intact` / `find_maximum`

![Scatter chart for answerability task (answerability-scatter-0200-intact). Plotted values (units): 1: 93, 2: 77, 3: 82, 4: 70, 5: 58, 6: 29.](gallery/answerability-scatter-0200-intact-df16ce29bf.png)

- Question: `Which position has the highest y-value?`
- Expected: `1`; predicted: `1`; correct: `True`; confidence: `1.0`.

### answerability / scatter / `answerability-scatter-0200-intact` / `calculate_range`

![Scatter chart for answerability task (answerability-scatter-0200-intact). Plotted values (units): 1: 93, 2: 77, 3: 82, 4: 70, 5: 58, 6: 29.](gallery/answerability-scatter-0200-intact-df16ce29bf.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `64.0`; predicted: `71`; correct: `False`; confidence: `1.0`.

### answerability / scatter / `answerability-scatter-0200-intact` / `read_target_value`

![Scatter chart for answerability task (answerability-scatter-0200-intact). Plotted values (units): 1: 93, 2: 77, 3: 82, 4: 70, 5: 58, 6: 29.](gallery/answerability-scatter-0200-intact-df16ce29bf.png)

- Question: `What y-value is plotted at position 1?`
- Expected: `93.0`; predicted: `88`; correct: `False`; confidence: `1.0`.

### answerability / scatter / `answerability-scatter-0200-irrelevant_missing` / `calculate_range`

![Scatter chart for answerability task (answerability-scatter-0200-irrelevant_missing). Plotted values (units): 1: 93, 2: hidden, 3: 82, 4: 70, 5: 58, 6: 29.](gallery/answerability-scatter-0200-irrelevant_missing-883f59ee0a.png)

- Question: `What is the difference between the highest and lowest y-values?`
- Expected: `64.0`; predicted: `88`; correct: `False`; confidence: `1.0`.

## Interpretation limits

This is a controlled synthetic benchmark. It measures the tested generator, style presets, tasks, image transformations, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. The image-quality stress conditions use synthetic raster degradation and do not represent every screenshot pipeline. The answerability suite covers three chart families and three question types, but it does not cover every chart form, question type, or ambiguous evidence pattern. Confidence is self-reported; Brier score, expected calibration error, and risk-coverage are conditional on attempted answers. Expected calibration error depends on the bin count and sample size, so inspect its bin counts and per-preset results. Risk-coverage is not a calibrated probability or a deployment guarantee. Bootstrap intervals are conditional on the included source groups, style presets, and stress conditions; inspect independent cluster counts.

Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.
