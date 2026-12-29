# Gemma 4 results

## Historical protocol 1.2 result

On 2026-12-17, ChartScope evaluated the pinned local Gemma 4 E4B 4-bit checkpoint on 60 synthetic bar charts in 20 source groups. Each group contains an intact answerable case, a target-missing case whose hidden answer has a pixel-identical counterfactual witness, and an irrelevant-missing answerable control. The full run, scores, protocol, and report are in [the answerability artifact](docs/evaluations/gemma4-answerability-2026-12-17/report.md).

| Measure | Result |
|---|---:|
| All-question accuracy (abstentions count correct only when required) | 41/60 (68.3%); cluster-bootstrap 95% interval 53.3–83.3% |
| Correct across all three conditions in a group | 10/20 (50.0%); 95% Wilson interval 29.9–70.1% |
| Correct answer on answerable cases | 21/40 (52.5%); paired-group bootstrap 95% interval 30.0–75.0% |
| Correct abstention after target evidence removal | 20/20 (100%); 95% Wilson interval 83.9–100% |
| Unsupported answer after target evidence removal | 0/20 (0%); 95% Wilson interval 0–16.1% |
| Mean inference time | 2.86 seconds/chart |

The model abstained for the missing target in every group, but it answered two of five visible-answer cases correctly. The complete-group score exposes this limitation. The model also reported confidence 1.0 on every attempted answer. Its answer-only expected calibration error was 0.475, so its confidence was poorly calibrated on this small sample. These results are descriptive. They cover one generated bar-reading task, one model checkpoint, and 20 source groups under protocol 1.2. They do not establish performance on real charts or other chart question types. Protocol 1.3 expands this suite to three chart families and three question types. The previous run is retained as historical evidence and is not a result for protocol 1.3.

## Python 3.15 and MLX-VLM 0.8.4 compatibility smoke

On 2026-12-14, ChartScope generated and scored an 18-chart / 72-answer smoke run with Python 3.15.3, MLX-VLM 0.8.4, and the same immutable Gemma 4 checkpoint listed below. This confirms that the updated local inference stack runs on the project environment. It is not a replacement benchmark and is too small to estimate model performance.

Strict all-answer accuracy was 40.3% (29/72). The run had 100% valid responses and coverage. A secondary scatter-direction sensitivity measure scored all six `positive`/`negative` answers as equivalent to `increasing`/`decreasing`. This view does not change strict accuracy. The smoke report, metrics, examples, and chart gallery are in [the reproducible artifact](docs/evaluations/python315-mlx084-smoke/report.md).

The full evaluation below was run with MLX-VLM 0.7.10. Keep its environment and results as the historical benchmark record. The smoke run has only three source seed clusters, so its confidence interval is not estimable.

## Primary evaluation

ChartScope evaluated `mlx-community/gemma-4-e4b-it-4bit` at immutable Hugging Face revision `475b9088d29754a3379866cf5aeb6b41acd313c2` using MLX-VLM 0.7.10 on an Apple Silicon MacBook Pro (M1 Pro, 16 GB). The run used image-only inputs, greedy decoding, and the frozen ChartScope v1 protocol.

| Measure | Result |
|---|---:|
| Evaluation charts / questions | 360 / 1,440 |
| Accuracy (all questions; abstentions incorrect) | 32.9% |
| Cluster-bootstrap 95% interval | 30.5–35.5% |
| Valid structured response rate | 100% |
| Coverage | 99.4% |
| Visual-reading accuracy | 57.4% |
| Reasoning accuracy | 8.5% |
| Mean inference time | 5.21 s/chart |
| Independent source seed clusters | 60 |

The retained per-question scores also show confidence risk-coverage area **0.666** across 1,431 attempted answers with valid confidence, with base error risk **0.669**. Coverage here is relative to those 1,431 answers. Lower area indicates better error ranking. The small difference from base risk indicates little useful ranking in this run. These values come from the retained scored examples and are a secondary analysis of the same run, not a new model evaluation. Confidence is self-reported, and the metric does not prove that a deployment abstention policy will work.

Reasoning is a clear weakness under this protocol. Numeric difference and trend questions account for much of the error; the deterministic error gallery in the generated report gives inspectable examples. The interval resamples source-seed clusters conditional on the six tested style presets. Those presets are held-out settings of one renderer, not independent chart templates.

## Visual-reliance controls

The following controls used the same 36-chart subset (two examples per chart-family/style cell; 144 questions per condition):

| Input condition | Accuracy (all) | Coverage | Parse rate |
|---|---:|---:|---:|
| Correct chart image + question | 32.6% | 100% | 100% |
| Question only | 0.0% | 0.0% | 0.0% |
| Wrong chart matched by family/style + question | 8.3% | 100% | 100% |

The controls support the conclusion that answers depend on image content on this subset. Question-only produced no parseable structured answers, so its zero accuracy reflects abstention/format failure as well as lack of visual information. The wrong-image result is the cleaner content-dependence comparison. This 36-chart control sample is small and descriptive; it is not a substitute for a powered comparison across the full evaluation set.

## Reproducing

Generate data and run the three local conditions with the commands in [README.md](README.md#run-gemma-4-locally). Score each run with `chartscope score`. Raw predictions, per-question scores, galleries, and complete run provenance are generated locally under `artifacts/` and are excluded from Git; model weights remain in the Hugging Face cache. No API key or hosted service is needed.

## Scope

These measurements describe one quantized checkpoint, prompt, local runtime, renderer, and synthetic task set. They do not estimate accuracy on real business, scientific, or news charts. See [PLAN.md](PLAN.md) for the protocol and limitations.


## Protocol 1.3 evaluation status

The answerability benchmark now includes 30 independent source groups across bar, line, and scatter charts. Each group includes three conditions and three questions per chart. Counterfactual witnesses change the hidden maximum and all three answers while keeping the visible image byte-identical. A Gemma model run and its retained report are pending; no model performance claim is made for protocol 1.3 until that run completes.

## Protocol 1.3: multi-chart answerability evaluation

On 2026-12-28, ChartScope ran the pinned local Gemma 4 E4B 4-bit checkpoint with MLX-VLM 0.8.4 on 90 charts and 270 question decisions. The run covered 30 source groups across bar, line, and scatter charts. Each group included intact, target-missing, and irrelevant-missing conditions. The full report, metrics, predictions, scoring rows, protocol manifest, model file hashes, runtime details, and error-gallery images are in [the protocol 1.3 evaluation artifact](docs/evaluations/gemma4-answerability-2026-12-28/report.md).

| Measure | Result |
|---|---:|
| Strict all-question accuracy | 91/270 (33.7%) |
| Accuracy on answerable questions | 58/180 (32.2%); source-group bootstrap 95% interval 30.6–33.3% |
| Correct abstention on missing-evidence questions | 33/90 (36.7%); source-group bootstrap 95% interval 33.3–40.0% |
| Unsupported answers on missing-evidence questions | 57/90 (63.3%); source-group bootstrap 95% interval 60.0–66.7% |
| Complete source groups with all nine decisions correct | 0/30 |
| Mean inference time | 4.65 seconds/chart |

The question breakdown is uneven. The model answered 58/60 maximum-position questions correctly when evidence was visible, but it failed all 60 numeric value-lookups and all 60 range questions. On hidden-target cases, it abstained on every value lookup, on no maximum-position questions, and on 3/30 range questions. These findings point to a need for follow-up work on numerical chart reading and evidence-aware abstention. They do not support a claim of general chart-reading reliability. The benchmark uses synthetic charts, one local model checkpoint, and 30 independent source groups. The percentile intervals describe this benchmark only.
