# Project plan: ChartScope

## Purpose

Build a reproducible, local benchmark for how reliably Gemma 4 reads and reasons over synthetic charts. The benchmark is for controlled evaluation and error analysis; synthetic results do not establish performance on real reports, dashboards, or scientific plots.

## Primary model configuration

- Model: `mlx-community/gemma-4-e4b-it-4bit`
- Model revision: `475b9088d29754a3379866cf5aeb6b41acd313c2`
- Runtime: MLX-VLM 0.8.4 on Apple Silicon; pin the top-level runtime in the optional model extra and record resolved MLX, Transformers, and Hugging Face Hub versions. The full benchmark results retain their original runtime record; a smoke run validates the current dependency pin.
- Record the model ID and revision, model file hashes when available, runtime/library versions, prompt version, decoding parameters, image dimensions, device, elapsed time, and any inference errors with every run.
- Model inference is optional and downloads weights on first use. Dataset generation, scoring, report generation, and tests require no credentials, network, or model weights.

## Benchmark protocol

- Chart families: bar, line, and scatter with a numeric x-axis and a generated directional association. Use simple, unambiguous axes, labels, and units; avoid ties and near-ties among extrema in the primary score. Label any deliberately ambiguous cases separately.
- Task families: value lookup and maximum-position (visual reading); trend and maximum-minus-minimum calculation (reasoning). The prompt requests a machine-readable answer object for each task plus a confidence estimate and explicit abstention flag.
- Scoring is fixed before model evaluation: normalized exact match for category answers and numeric accuracy within `max(0.05, 1% of |gold|)`; MAE is secondary. Malformed outputs are invalid. An abstention counts as incorrect unless the gold label requires abstention. All-question accuracy follows this rule, with coverage and abstention metrics reported separately. No ties are generated in the primary suite.
- Generate deterministic examples from versioned configuration and seeds. Dev uses 4 seeds, 2 visual style presets, and 3 chart families (24 charts); eval uses 20 independent seeds, 6 style presets, and 3 chart families (360 charts / 1,440 questions). Save chart image, source data, chart specification, question set, and labels with stable IDs. Keep model input manifests separate from gold/source artifacts; the model adapter only receives image and questions.
- Keep all questions from a chart and source-data seed within one split. Dev presets/seeds are separate from eval presets/seeds. These are held-out parameter presets from the same renderer, not independently authored chart templates. Report independent chart, seed, and style-preset counts.
- Include matched negative controls: (1) identical questions with no image and (2) the same questions with a deterministically mismatched chart of the same chart family. Include a source-data solver only as an explicitly labeled upper bound, not as a comparable image-input baseline.
- Include paired transformations with stated expected behavior: answer-preserving changes (palette/grid/layout) and answer-changing changes (scale/unit changes). Report paired consistency and expected-answer changes separately.

## Metrics and analysis

- Reading: exact normalized match for category/comparison answers and numeric accuracy within a predeclared tolerance for values.
- Reasoning: numeric accuracy within the same declared tolerance; report mean absolute error as a secondary metric.
- Report parse/valid-response rate, explicit abstention rate, accuracy among attempted answers, coverage-versus-risk, confidence Brier score, and ten-bin equal-width expected calibration error on attempted answers only (with denominators and non-empty bin counts). Treat confidence as self-reported and the calibration estimate as sample-size and bin-dependent. Evaluate abstentions through coverage and all-question accuracy. Never count malformed output as correct.
- Report overall, task, chart-family, visual-style-preset, and perturbation-slice sample counts and metrics. Compute 95% cluster-bootstrap intervals by resampling independent source-data/chart clusters within chart-family strata; state that intervals are conditional on the included style presets and show per-preset results. The interval is a coarse estimate based on 20 data seeds per family.
- For paired answerability groups, keep all three conditions together during resampling. Use a source-group percentile bootstrap for all answerability rates. Keep every question and condition from a group together during resampling.
- Select error-gallery examples by stable ID using a fixed per-slice rule; include correct and incorrect examples.

## Implementation scope

1. Python package and CLI for deterministic generation, local model inference, controls, scoring, and static report output.
2. Offline unit and end-to-end fixture tests for generation determinism, split isolation, input/gold separation, label correctness, parsing, metrics, controls, and report contents.
3. A deterministic small fixture generated by tests and a one-command offline smoke run with a sample report. Full model-backed evaluation is a separate opt-in command and does not commit model weights or bulky generated data.
4. README, model/data protocol, reproducibility metadata, limitations, and a sample report generated from a clearly labeled fixture backend (never presented as Gemma results).
5. An optional offline answerability practice page generated from matched dataset cases. It keeps the condition label and feedback hidden until submission, embeds only local chart images, calculates deterministic user scores, and states that its embedded answer key makes it unsuitable as a blind evaluation.

## Acceptance criteria

- A clean checkout can install core dependencies and run the offline smoke command without secrets, network access, or model downloads. The demo is explicit fixture output, not model evidence.
- Fixed config and seed produce identical IDs, source labels, and chart image bytes in the pinned rendering environment.
- Tests prove no chart/source seed/style preset crosses the declared split boundary and that model-input files contain no labels, source data, or scale-transformation metadata.
- Scoring tests cover valid, malformed, abstaining, categorical, numeric-tolerance, confidence, and paired-control cases.
- A real model run records immutable model revision, model-file hashes, runtime/prompt/config provenance and raw responses; it is clearly separated from fixture and source-data-oracle runs.
- Reports expose task and slice counts, uncertainty, negative controls, and limitations; no single aggregate score is presented without context.
- The practice page is reproducible from the generated answerability data, works offline, and does not save or send user answers. Browser checks cover both a numeric answer and an abstention.

## Multi-chart stage diagnostics

The multi-chart protocol records four reported statistics (mean and range for each chart) and two final comparisons. It reports statistic extraction and comparison accuracy separately, plus comparison accuracy stratified by whether both required reported statistics are correct. It resamples complete source-seed groups for stage intervals. This follows the evaluation principle of measuring intermediate tasks separately from downstream decisions.

The reported statistics are separate outputs from the same model response as each final comparison. The conditional breakdown is descriptive. It does not reveal hidden reasoning, prove that the model used those exact values, or estimate causal error propagation. The local fixture verifies schema, scoring, and report behavior only. No model result is claimed until a full local inference run is completed.

## Temporal frame-replay extension

### Use case

Measure whether an image-capable system updates its chart reading after a plotted value changes across an ordered frame sequence. This is a frame-replay benchmark. It does not claim to measure native video perception, speech, turn-taking, or full-duplex live sessions.

### Protocol

- Generate short, deterministic sequences from one synthetic bar chart. Each clip contains ordered PNG frames at fixed 500 ms timestamps; a step-up, step-down, or unchanged series provides known event labels.
- Store model inputs and gold states in separate JSONL files. Inputs contain only clip IDs, frame times, image paths, and one question. Gold contains per-frame values and change events.
- Replay each frame as a separate request through an existing local image backend. Store one raw response, prompt hash, latency, and error state per frame. Do not add hosted API adapters.
- Score numeric frame accuracy using the existing absolute/relative tolerance. Match predicted state transitions to gold event frames; report event precision, recall, F1, false transitions, stale-answer rate on the first changed frame, and delay to the first correct post-change answer.
- Keep the fixture backend clearly labeled as a pipeline test. Do not present fixture output as model evidence.

### Acceptance criteria

- Fixed protocol and seed produce identical frame bytes, input rows, and gold rows.
- Input rows contain no labels, values, or event metadata. Frame paths resolve within the dataset root and reject symlinks.
- Tests cover increases, decreases, unchanged frames, duplicate frames, delayed updates, false transitions, abstentions, malformed predictions, missing frames, and invalid timestamps.
- The offline demo runs without network access, hosted APIs, or model weights and labels its output as fixture-only. A real local model run uses the existing local image backends and preserves per-frame provenance.
- Reports distinguish frame accuracy from event detection and state the temporal and synthetic-data limits.

## Image-quality robustness extension

### Use case

Measure whether common raster-quality loss changes answers to the same chart questions. This checks model sensitivity to reduced resolution, JPEG artifacts, and mild blur. It does not claim broad real-world chart robustness.

### Protocol

- Use 10 reserved source-data seeds per chart family. Keep them separate from the dev, eval, and answerability seeds.
- Generate one native chart and three paired image variants: half-resolution resampling followed by restoration to the original dimensions, JPEG quality 40, and Gaussian blur with radius 1.
- Decode the JPEG quality 40 variant and store its pixels as PNG so every local backend receives an accurate image MIME type.
- Keep chart data, chart specification, question text, and gold answers identical across the four conditions. Keep all conditions from one source chart in the same paired group.
- Keep model inputs separate from source data and labels. Run one fixed local model revision, prompt, and runtime across all conditions.
- Report accuracy for each condition and paired accuracy change from native. Resample independent source-chart groups, not individual questions, for the 95% percentile interval.

### Acceptance criteria

- Fixed protocol and seeds produce identical image bytes and JSONL records in the pinned rendering environment.
- Tests prove that every source group has all four conditions and that questions, source data, chart specification, and labels match across conditions.
- Tests reject leaked labels, duplicate or missing conditions, mismatched gold rows, and image paths outside the dataset root.
- The CLI runs and scores the robustness split with local fixture, MLX, and Magnitude image backends; the suite does not accept question-only or wrong-image controls.
- Reports show condition counts, macro native accuracy, macro condition accuracy, paired delta, complete and excluded cluster counts, question-ID mismatches, and a deterministic source-chart cluster-bootstrap interval. Each complete source chart has equal weight; incomplete pairs are excluded and counted.
- Report limits state that these synthetic degradations do not represent all screenshot pipelines or real-world charts.

## Local VLM server and concurrency evaluation

### Use case

Evaluate chart accuracy and serving behavior through an OpenAI-compatible local vision-language
server, starting with oMLX. Compare sequential and concurrent requests on the same fixed chart
inputs. This is a local serving evaluation. It does not establish performance on other machines,
models, server versions, or real-world charts.

### Protocol and safety

- Add one generic local VLM adapter. Keep the existing MLX and Magnitude backends working.
- Require an explicit model ID. Use a local OpenAI chat-completions endpoint, restricted to
  `localhost`, `127.0.0.1`, or `::1` over HTTP. Reject non-loopback hosts, URL credentials,
  query strings, fragments, unsupported paths, and redirects.
- Read an optional bearer key from a named environment variable. Do not write it to run metadata,
  report text, errors, or logs.
- Keep the existing prompt and decode settings fixed. Send image bytes as a MIME-correct data URL.
  Accept only documented string or text-block response content; reject malformed or oversized
  replies.
- Add optional request concurrency to the primary `run` command. Default to one request at a time.
  Apply concurrency only to the local VLM backend. Keep output rows in stable dataset order.
- Allow explicit warm-up requests. Exclude their response records and time from the measured run.
  Record the warm-up count. A zero count means the first request is measured.
- Record model ID, loopback endpoint, requested concurrency, warm-up count, measured request count, wall time,
  throughput, and latency percentiles. Keep chart accuracy and all existing uncertainty measures
  separate from serving metrics. Do not claim that server-side continuous batching occurred.
- Compare only the same dataset input digest and evaluated example IDs. Report each run's
  concurrency and serving metrics. Do not label throughput differences as speedup without a
  controlled, matched baseline.
- Document the oMLX setup and the need to record its version and model quantization with results.
  Tests must not download model weights or require an API key. Adapter tests prove the local API
  contract only; they are not model-quality evidence.

### Acceptance criteria

- Tests cover allowed loopback forms and reject remote, alternate, credential-bearing, query, and
  fragment URLs. Tests prove redirects do not reach their target.
- Tests cover image MIME type, model ID, optional bearer header, response parsing, malformed and
  oversized responses, HTTP errors, timeout or connection failure, and secret-free metadata.
- Concurrency tests prove the request limit, stable output ordering, warm-up exclusion, and correct
  wall-time, throughput, p50, and p95 calculations.
- The same chart inputs and gold labels feed sequential and concurrent runs. Existing scoring
  reports accuracy and its cluster-based intervals without using throughput as an accuracy claim.
- Existing MLX and Magnitude runs retain their behavior. The fixture path remains offline and
  clearly labeled as pipeline-only evidence.
- Local unit and full-suite tests pass. No GitHub Actions workflow is added or run.
