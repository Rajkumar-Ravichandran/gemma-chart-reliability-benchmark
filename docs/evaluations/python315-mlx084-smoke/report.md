# ChartScope evaluation report

- Backend: `mlx-gemma-4-e4b-it-4bit`
- Control: `image`
- Split: `eval`
- Examples: 18 charts / 72 chart-question answers
- Model: `mlx-community/gemma-4-e4b-it-4bit`
- Model revision: `475b9088d29754a3379866cf5aeb6b41acd313c2`


## Overall

| Measure | Result |
|---|---:|
| Accuracy, all questions (abstain correct only when required) | 0.403 |
| Accuracy, attempted answers | 0.403 |
| Valid response rate | 1.000 |
| Coverage | 1.000 |
| Explicit abstention rate | 0.000 |
| Numeric MAE | 9.250 (n=36) |
| Confidence Brier score (attempted answers only) | 0.597 (n=72) |
| Mean inference latency | 6.031 seconds/chart |
| 95% cluster-bootstrap CI for accuracy | not estimable (at least two source seeds per chart family are required) |
| Independent source seed clusters | 3 |
| Visual style presets | 6 |

## Scatter direction sensitivity (secondary)

The primary score uses strict normalized category matching. This secondary view treats `positive` as `increasing` and `negative` as `decreasing` for scatter association questions only; it does not change primary accuracy.

| Measure | Result |
|---|---:|
| Strict accuracy on scatter association questions | 0.000 (n=6) |
| Alias-aware accuracy | 1.000 |
| Correct only after polarity alias | 6 |

## Task families

| Task family | n | Accuracy (all) | Coverage | Numeric MAE |
|---|---:|---:|---:|---:|
| reasoning | 36 | 0.111 | 1.000 | 17.778 |
| visual_reading | 36 | 0.694 | 1.000 | 0.722 |

## Chart-family and style slices

### Chart family

| Family | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| bar | 24 | 0.250 | 1.000 |
| line | 24 | 0.500 | 1.000 |
| scatter | 24 | 0.458 | 1.000 |

### Visual style preset

| Preset | n | Accuracy (all) | Coverage |
|---|---:|---:|---:|
| eval_compact | 12 | 0.417 | 1.000 |
| eval_mono | 12 | 0.417 | 1.000 |
| eval_pastel | 12 | 0.333 | 1.000 |
| eval_reference | 12 | 0.417 | 1.000 |
| eval_rotated | 12 | 0.417 | 1.000 |
| eval_scaled | 12 | 0.417 | 1.000 |

## Paired transformations

- Answer-preserving visual consistency: 0.875 (n=48).
- Expected relation under the labeled ×2 scale change: 0.500 (n=12).

## Error gallery

Gallery selection is deterministic: one correct example and up to three incorrect examples per task/chart-family slice, ordered by stable example ID.

### reasoning / bar / `eval-bar-0100-eval_compact` / `calculate_difference`

![Bar chart for reasoning task (eval-bar-0100-eval_compact). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_compact.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `73.0`; predicted: `58`; correct: `False`; confidence: `1.0`.

### reasoning / bar / `eval-bar-0100-eval_compact` / `identify_trend`

![Bar chart for reasoning task (eval-bar-0100-eval_compact). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_compact.png)

- Question: What is the direction of the overall linear trend from left to right?
- Expected: `increasing`; predicted: `No clear linear trend`; correct: `False`; confidence: `1.0`.

### reasoning / bar / `eval-bar-0100-eval_mono` / `calculate_difference`

![Bar chart for reasoning task (eval-bar-0100-eval_mono). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_mono.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `73.0`; predicted: `58`; correct: `False`; confidence: `1.0`.

### reasoning / line / `eval-line-0100-eval_compact` / `calculate_difference`

![Line chart for reasoning task (eval-line-0100-eval_compact). Plotted values (units): A: 17, B: 27, C: 100, D: 46, E: 93, F: 65.](gallery/eval-line-0100-eval_compact.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `83.0`; predicted: `70`; correct: `False`; confidence: `1.0`.

### reasoning / line / `eval-line-0100-eval_compact` / `identify_trend`

![Line chart for reasoning task (eval-line-0100-eval_compact). Plotted values (units): A: 17, B: 27, C: 100, D: 46, E: 93, F: 65.](gallery/eval-line-0100-eval_compact.png)

- Question: What is the direction of the overall linear trend from left to right?
- Expected: `increasing`; predicted: `No clear linear trend`; correct: `False`; confidence: `1.0`.

### reasoning / line / `eval-line-0100-eval_mono` / `calculate_difference`

![Line chart for reasoning task (eval-line-0100-eval_mono). Plotted values (units): A: 17, B: 27, C: 100, D: 46, E: 93, F: 65.](gallery/eval-line-0100-eval_mono.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `83.0`; predicted: `70`; correct: `False`; confidence: `1.0`.

### reasoning / scatter / `eval-scatter-0100-eval_compact` / `calculate_difference`

![Scatter chart for reasoning task (eval-scatter-0100-eval_compact). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_compact.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `45.0`; predicted: `45`; correct: `True`; confidence: `1.0`.

### reasoning / scatter / `eval-scatter-0100-eval_compact` / `identify_trend`

![Scatter chart for reasoning task (eval-scatter-0100-eval_compact). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_compact.png)

- Question: What is the direction of association between x and y?
- Expected: `decreasing`; predicted: `negative`; correct: `False`; confidence: `1.0`.

### reasoning / scatter / `eval-scatter-0100-eval_mono` / `identify_trend`

![Scatter chart for reasoning task (eval-scatter-0100-eval_mono). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_mono.png)

- Question: What is the direction of association between x and y?
- Expected: `decreasing`; predicted: `negative`; correct: `False`; confidence: `1.0`.

### reasoning / scatter / `eval-scatter-0100-eval_pastel` / `calculate_difference`

![Scatter chart for reasoning task (eval-scatter-0100-eval_pastel). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_pastel.png)

- Question: What is the difference between the highest and lowest y-values?
- Expected: `45.0`; predicted: `55`; correct: `False`; confidence: `1.0`.

### visual_reading / bar / `eval-bar-0100-eval_compact` / `find_maximum`

![Bar chart for visual reading task (eval-bar-0100-eval_compact). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_compact.png)

- Question: Which position has the highest y-value?
- Expected: `D`; predicted: `D`; correct: `True`; confidence: `1.0`.

### visual_reading / bar / `eval-bar-0100-eval_compact` / `read_value`

![Bar chart for visual reading task (eval-bar-0100-eval_compact). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_compact.png)

- Question: What y-value is plotted at position C?
- Expected: `51.0`; predicted: `50`; correct: `False`; confidence: `1.0`.

### visual_reading / bar / `eval-bar-0100-eval_mono` / `read_value`

![Bar chart for visual reading task (eval-bar-0100-eval_mono). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_mono.png)

- Question: What y-value is plotted at position C?
- Expected: `51.0`; predicted: `50`; correct: `False`; confidence: `1.0`.

### visual_reading / bar / `eval-bar-0100-eval_pastel` / `read_value`

![Bar chart for visual reading task (eval-bar-0100-eval_pastel). Plotted values (units): A: 67, B: 14, C: 51, D: 87, E: 38, F: 79.](gallery/eval-bar-0100-eval_pastel.png)

- Question: What y-value is plotted at position C?
- Expected: `51.0`; predicted: `50`; correct: `False`; confidence: `1.0`.

### visual_reading / line / `eval-line-0100-eval_compact` / `find_maximum`

![Line chart for visual reading task (eval-line-0100-eval_compact). Plotted values (units): A: 17, B: 27, C: 100, D: 46, E: 93, F: 65.](gallery/eval-line-0100-eval_compact.png)

- Question: Which position has the highest y-value?
- Expected: `C`; predicted: `C`; correct: `True`; confidence: `1.0`.

### visual_reading / scatter / `eval-scatter-0100-eval_compact` / `find_maximum`

![Scatter chart for visual reading task (eval-scatter-0100-eval_compact). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_compact.png)

- Question: Which position has the highest y-value?
- Expected: `1`; predicted: `1`; correct: `True`; confidence: `1.0`.

### visual_reading / scatter / `eval-scatter-0100-eval_compact` / `read_value`

![Scatter chart for visual reading task (eval-scatter-0100-eval_compact). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_compact.png)

- Question: What y-value is plotted at position 3?
- Expected: `74.0`; predicted: `75`; correct: `False`; confidence: `1.0`.

### visual_reading / scatter / `eval-scatter-0100-eval_mono` / `read_value`

![Scatter chart for visual reading task (eval-scatter-0100-eval_mono). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_mono.png)

- Question: What y-value is plotted at position 3?
- Expected: `74.0`; predicted: `75`; correct: `False`; confidence: `1.0`.

### visual_reading / scatter / `eval-scatter-0100-eval_pastel` / `read_value`

![Scatter chart for visual reading task (eval-scatter-0100-eval_pastel). Plotted values (units): 1: 97, 2: 83, 3: 74, 4: 80, 5: 71, 6: 52.](gallery/eval-scatter-0100-eval_pastel.png)

- Question: What y-value is plotted at position 3?
- Expected: `74.0`; predicted: `75`; correct: `False`; confidence: `1.0`.

## Interpretation limits

This is a controlled synthetic benchmark. It measures the tested generator, style presets, tasks, checkpoint, and runtime; it does not establish performance on real-world business or scientific charts. Confidence is self-reported; Brier score is conditional on attempted answers. Bootstrap intervals are conditional on the included style presets; inspect per-preset results and independent cluster counts.

Raw responses and per-question scores are in `scored_examples.jsonl`; full metrics and run provenance are in `metrics.json`.
