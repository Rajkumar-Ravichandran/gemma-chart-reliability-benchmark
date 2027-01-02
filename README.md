# ChartScope

**ChartScope is a reproducible local benchmark for chart reading and reasoning with Gemma 4.** It tests whether a multimodal model uses the chart image, whether accuracy changes across visual styles, and where it makes errors. It is designed to run without a hosted model API or API key.

This repository contains a controlled synthetic benchmark, not evidence about performance on real business, scientific, or news charts. It deliberately separates visual reading from reasoning and keeps model inputs separate from source data and answer labels. The evaluation styles are held-out parameter presets in the same renderer; they are not independent chart templates.

ChartScope also has an optional workflow to create a local benchmark from PDF charts. You can annotate crop coordinates by hand or prepare candidate coordinates from local MinerU Middle JSON 2.1 output. The template command supports body-only crops and visual-group crops that include positioned captions and footnotes. The `pdf-detect score` command compares proposals with reviewed chart regions by one-to-one IoU matching. It reports localization precision and recall separately from chart-reading results, with source-PDF bootstrap intervals when at least two documents are available. ChartScope does not run MinerU or infer benchmark answers. A person must review each crop and add its chart family, questions, and evidence-based answers. The corpus uses the existing inference and scoring pipeline, keeps source answers out of model inputs, and groups uncertainty estimates by source document. See [PDF chart corpus](docs/pdf-corpus.md) for setup, manifest format, licensing, and limits.

## Why this is a useful DS project

- Deterministic, versioned synthetic data with known answers and explicit split isolation.
- Image-only evaluation plus question-only and wrong-image negative controls.
- Reading and reasoning metrics reported separately, with task/style slices, clustered uncertainty, abstentions, and failure examples.
- Answer-preserving visual pairs and an answer-changing axis-scale pair test robustness and visual reliance.
- A separate answerability suite tests whether a model abstains when target evidence is removed, with pixel-identical counterfactual witnesses and irrelevant-removal controls.
- A local, quantized Gemma 4 vision model path for Apple Silicon; the evaluation harness itself is model-independent and runs offline.

## Quick start: offline pipeline

Python 3.13 or newer is required. The project is validated with Python 3.15.3. The offline fixture does not download any model or dataset.

```bash
uv sync --locked --extra dev
source .venv/bin/activate
chartscope demo --out ./artifacts/offline-demo
```

`uv.lock` pins the resolved versions for the runtime and optional project extras. `--locked` stops the command if `pyproject.toml` and the lock file differ.

If you use pip, install the development extra with `python -m pip install -e '.[dev]'` after you activate your virtual environment.

Open `./artifacts/offline-demo/report-oracle/report.html` for a responsive, offline overview with the scorecard and example gallery. Keep the report folder together so its local images and data links work. Open `report.md` for the full metric definitions, tables, and interpretation limits. The report includes `artifact-manifest.json`, which lists each standard report artifact with its size and SHA-256 digest. Check the files after copying or transfer with `chartscope verify-report --report ./artifacts/offline-demo/report-oracle`. The manifest detects missing or changed files. It is not signed, does not prove who created the files, and does not prove the reported results are correct. This preview uses the source-data oracle to show a complete report with known answers. The report labels this result as an upper bound. It reads source answers and is not model evidence or comparable to image-only inference. Use `chartscope run --backend fixture` to check the all-abstaining pipeline fixture.

If you remove `report.html` or `summary.svg` to save space, keep the report folder's `metrics.json`, `scored_examples.jsonl`, `report.md`, and `gallery/` directory. These files are the inputs for view restoration. The command rebuilds both views from the saved results. It does not run inference or change the saved scores. If an integrity manifest exists, it checks these source files before it rebuilds the views, then updates the manifest. It fails if a required input is missing or if no scored row has a matching gallery image.

```bash
chartscope render-saved-report --report ./docs/evaluations/my-run
```

### Compare two runs

Use `chartscope compare` to compare two complete runs on the same model inputs. It checks the protocol, split, control, input hash, and evaluated chart-question IDs. It reports the paired accuracy change (run B minus run A) and a source-cluster bootstrap interval. For generated charts, it resamples source seeds within chart family. For PDF charts, it resamples source documents. Slice intervals are exploratory and do not adjust for multiple comparisons.

```bash
chartscope compare --data ./artifacts/data \
  --run-a ./artifacts/run-before --run-b ./artifacts/run-after \
  --out ./artifacts/comparison
```

The command writes `comparison.json`, `report.md`, and an offline `report.html`. The HTML report plots the paired accuracy change and source-cluster interval for the overall result and each slice. It also shows how many answers both runs got right or wrong, and how many changed from correct to incorrect or the reverse. Positive net differences favor run B. The comparison JSON schema is versioned. The report makes no network requests. New runs record a SHA-256 hash of the protocol, model-input manifest, and referenced images. The hash excludes gold labels. Older runs without this hash remain scoreable, but they cannot be compared by this command until you rerun them.

### Test transfer to an independent chart layout

The ordinary evaluation holds chart styles out, but it uses one renderer. This separate suite keeps each source chart and question fixed, then renders it with the primary renderer and an independent editorial layout implementation. It reports the paired accuracy change by source chart with a cluster bootstrap interval. It uses the same evaluation seeds as the main suite. It does not change the existing dataset or results.

```bash
chartscope generate-template-transfer --out ./artifacts/template-transfer
chartscope run --data ./artifacts/template-transfer --split eval --backend mlx --out ./artifacts/template-transfer-run
chartscope score --data ./artifacts/template-transfer --run ./artifacts/template-transfer-run --out ./artifacts/template-transfer-report
```

The run evaluates 60 paired source charts and 240 paired chart-question answers. `fixture` can check the local pipeline without model weights, but it does not measure model performance. The transfer interval describes these synthetic chart families and seeds only. It does not establish performance on real charts.

## Run Gemma 4 locally

The primary configuration is the 4-bit Apple Silicon conversion [`mlx-community/gemma-4-e4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit), pinned to revision `475b9088d29754a3379866cf5aeb6b41acd313c2`. The checkpoint is about 5.15 GB. Its source model is Google Gemma 4 E4B instruction-tuned; review the [model card](https://huggingface.co/google/gemma-4-E4B-it) and license terms before use. MLX-VLM 0.8.4 is the only supported model runtime in version 0.1. The full evaluation in `RESULTS.md` used MLX-VLM 0.7.10; a follow-up smoke run uses the current pin and does not replace those benchmark results.

The first model run needs internet to fetch the approximately 5.15 GB checkpoint. After it is cached, inference runs locally; allow additional unified memory for the runtime. The selected 4-bit E4B model is intended to fit the 16 GB Apple Silicon laptop used to build this repo, but generation speed depends on chart count and other running apps. No OpenAI, Anthropic, Google, or AWS API key is used.

### Use a local Magnitude server

ChartScope also supports Magnitude through its local OpenAI-compatible image endpoint. This option is useful when Magnitude can run a vision-capable GGUF model on your hardware. It sends requests only to `127.0.0.1:10100`. It does not accept a remote endpoint or send an API key. Responses are limited to 8 MiB. Install and start Magnitude, then list its exact model IDs:

```bash
curl http://127.0.0.1:10100/inference/v1/models
export CHARTSCOPE_MAGNITUDE_MODEL='paste-an-exact-local-model-id-here'
chartscope run --data ./artifacts/data --split eval --backend magnitude --per-cell 1 --out ./artifacts/run-magnitude-smoke
chartscope score --data ./artifacts/data --run ./artifacts/run-magnitude-smoke --out ./artifacts/report-magnitude-smoke
```

The smoke run tests one example in each chart-family/style cell. Run all three image conditions with the same model before comparing results. ChartScope records the model ID and local endpoint. It cannot verify the model checkpoint revision through this API, so preserve the local model ID and Magnitude version with any published results. Adapter tests use a mocked local response and do not count as model evaluation evidence. See the [Magnitude local inference API](https://github.com/magnitudedev/magnitude/blob/main/docs/api/overview.mdx) for its current endpoint behavior.

### Evaluate a local OpenAI-compatible vision server

Use this backend with a local server such as [oMLX](https://github.com/jundot/omlx). It sends requests to loopback only. Set the exact model name returned by the server. If the server requires a key, provide it in `CHARTSCOPE_LOCAL_VLM_API_KEY`; ChartScope does not write the key to run metadata. The endpoint can be changed with `CHARTSCOPE_LOCAL_VLM_URL`, but it must use HTTP on a loopback address and the `/v1/chat/completions` path.

```bash
export CHARTSCOPE_LOCAL_VLM_MODEL='exact-model-id-from-local-server'
export CHARTSCOPE_LOCAL_VLM_URL='http://127.0.0.1:8000/v1/chat/completions'
chartscope run --data ./artifacts/data --split eval --backend local-vlm --per-cell 1 --warmup-requests 2 --concurrency 1 --out ./artifacts/run-local-vlm-serial
chartscope run --data ./artifacts/data --split eval --backend local-vlm --per-cell 1 --warmup-requests 2 --concurrency 4 --out ./artifacts/run-local-vlm-concurrent
chartscope score --data ./artifacts/data --run ./artifacts/run-local-vlm-concurrent --out ./artifacts/report-local-vlm-concurrent
```

Warmup requests are excluded from predictions and measured request counts. Reported concurrency is the requested client worker count. It does not prove that the server used continuous batching. Throughput is measured over the complete prediction batch; p50 and p95 use per-request latency. Compare only runs with the same dataset, split, model, and prompt. These serving measurements do not establish an accuracy improvement or a speedup against another runtime. The default and test suite need no model weights or API key.

See [RESULTS.md](RESULTS.md) for the full evaluation, a paired answerability result with retained model outputs, and a separate compatibility smoke report for Python 3.15.3 and MLX-VLM 0.8.4.

```bash
uv sync --locked --extra mlx --extra dev
source .venv/bin/activate
chartscope generate --out ./artifacts/data

# Evaluate abstention when the maximum is hidden, plus intact and irrelevant-removal controls.
chartscope run --data ./artifacts/data --split answerability --backend mlx --out ./artifacts/run-answerability
chartscope score --data ./artifacts/data --run ./artifacts/run-answerability --out ./artifacts/report-answerability

# Compare native charts with paired downsampled, JPEG-compressed, and blurred images.
chartscope run --data ./artifacts/data --split robustness --backend mlx --out ./artifacts/run-image-quality
chartscope score --data ./artifacts/data --run ./artifacts/run-image-quality --out ./artifacts/report-image-quality

# Smoke the model on one example in every chart-family/style cell (18 charts).
chartscope run --data ./artifacts/data --split eval --backend mlx --per-cell 1 --out ./artifacts/run-smoke
chartscope score --data ./artifacts/data --run ./artifacts/run-smoke --out ./artifacts/report-smoke

# Run each condition with the same checkpoint and evaluation questions.
chartscope run --data ./artifacts/data --split eval --backend mlx --control image --out ./artifacts/run-image
chartscope run --data ./artifacts/data --split eval --backend mlx --control question_only --out ./artifacts/run-question-only
chartscope run --data ./artifacts/data --split eval --backend mlx --control wrong_image --out ./artifacts/run-wrong-image
chartscope oracle --data ./artifacts/data --split eval --out ./artifacts/run-oracle

chartscope score --data ./artifacts/data --run ./artifacts/run-image --out ./artifacts/report-image
chartscope score --data ./artifacts/data --run ./artifacts/run-question-only --out ./artifacts/report-question-only
chartscope score --data ./artifacts/data --run ./artifacts/run-wrong-image --out ./artifacts/report-wrong-image
chartscope score --data ./artifacts/data --run ./artifacts/run-oracle --out ./artifacts/report-oracle
```

For pip, install the same extras with `python -m pip install -e '.[mlx,dev]'`.

Question-only sends the exact questions without an image. Wrong-image pairs each question with another chart of the same family and visual style preset. The `oracle` command uses source answers as a scoring upper bound; it is explicitly not image-only inference or a model competitor.

The `robustness` split uses 30 independent source-chart groups. Each group has one native image and three paired versions: 50% downsampled then resized to the original dimensions, JPEG quality 40 artifacts, and Gaussian blur with radius 1. JPEG artifacts are decoded and stored as PNG so all image adapters receive a correctly labeled PNG. The validator reproduces each transform from the native image and rejects pixels that do not match the declared condition. All conditions use the same chart data, questions, and gold answers. The report gives macro accuracy by condition, with equal weight per complete source chart, and a paired source-chart cluster-bootstrap interval for each accuracy change from native. It excludes and counts clusters whose question IDs do not match. This suite tests controlled synthetic image degradation. It does not establish robustness to all screenshot pipelines or real charts. Use the same model revision and runtime across the four conditions.

## Temporal chart update evaluation

ChartScope can also measure state updates across a short ordered sequence of chart images. The benchmark generates three synthetic clips: a value increase, a value decrease, and an unchanged value. It stores frame inputs separately from gold labels and scores frame accuracy, detected transitions, stale values after a change, and delay to a correct update. Each frame is sent as an independent image request to the selected local backend. This measures sequential frame replay; it does not measure native video input, audio, streaming, or live turn-taking.

Run the complete offline fixture without model weights:

```bash
chartscope temporal demo --out ./artifacts/temporal-demo
```

The resulting Markdown report labels fixture output as a pipeline check, not model evidence. To use a local image model, generate the data and select `mlx` or `magnitude`:

```bash
chartscope temporal generate --out ./artifacts/temporal-data
chartscope temporal run --data ./artifacts/temporal-data --backend mlx --out ./artifacts/temporal-run
chartscope temporal score --data ./artifacts/temporal-data --run ./artifacts/temporal-run --out ./artifacts/temporal-report
```

The MLX backend needs the optional model dependencies and the model checkpoint described above. The Magnitude backend must be running locally. Neither backend sends data to a hosted API.

## Multi-chart reasoning benchmark

The multi-chart suite tests comparative questions that require evidence from both charts. It covers all six unordered pairs of bar, line, and scatter charts. For each pair, it asks for each chart's mean and range, then asks which chart has the higher mean and which has the larger range. The development split has 10 independent source seeds. The evaluation split has 30 disjoint seeds, three held-out styles, and 540 composite images. Gold answers and source values stay outside model inputs. Pair answers have a minimum separation to reduce ambiguous cases.

```bash
chartscope multichart demo --out ./artifacts/multichart-demo

# Run a local vision model. This may take time and use local compute.
chartscope multichart generate --out ./artifacts/multichart-data
chartscope multichart run --data ./artifacts/multichart-data --split eval --backend mlx --out ./artifacts/multichart-run
chartscope multichart score --data ./artifacts/multichart-data --run ./artifacts/multichart-run --out ./artifacts/multichart-report
```

The report includes overall and per-question accuracy, stage-level accuracy for reported chart statistics and final comparisons, and source-seed cluster bootstrap intervals. It breaks results down by chart-family pair and shows comparison accuracy when both required reported statistics are correct. This is a descriptive diagnostic: separate answers do not prove which values the model used or establish causal error propagation. Fixture output validates the pipeline only. It is not model evidence. This suite uses synthetic charts from the existing renderer and does not measure generalization to real charts or other renderers.

The scorer requires predictions for every example in the selected split. It rejects partial runs, even when run metadata declares the same partial set, so a subset cannot be reported as a full-split result.

## What is generated

The dataset has bar, line, and numeric-x scatter charts. Each chart receives four questions: numeric value lookup and maximum-position reading, plus trend direction and maximum-minus-minimum calculation. The calculation question does not identify the maximum/minimum positions. Scatter values have a generated positive or negative numeric association with noise, including non-monotonic points. Data is generated without ties; evaluation includes held-out visual style presets from the same renderer, answer-preserving appearance changes, and a clearly labeled ×2 axis-scale transformation. The evaluation split contains 360 charts and 1,440 questions across 20 independent source seeds per chart family.

Protocol 1.3 expands the answerability split to 30 independent source groups across bar, line, and scatter charts. Each group has an intact chart, a target-missing chart, and an irrelevant-removal control. Each chart asks for the maximum value, its position, and the maximum-minus-minimum range. For each target-missing chart, the gold data changes the hidden maximum to a value below the runner-up. This changes all three answers while preserving every visible pixel. The validator checks the pixel-identical witness, matching non-target values, complete question coverage, and answer changes. Counterfactual answers stay in gold files and are not sent to the model. The 90 chart inputs contain 270 scored question decisions. Bootstrap samples keep all questions and conditions from each source group together.

Protocol 1.4 maps scatter points to their numeric x values and staggers close x labels so the renderer preserves both position and legibility. The main, answerability, multi-chart, and renderer-transfer dataset manifests use new protocol versions because their rendered inputs can change. Existing protocol 1.3 evaluation artifacts remain historical results.

Build a self-contained answerability practice page after generating the dataset:

```bash
chartscope practice-answerability --data ./artifacts/data --out ./artifacts/answerability-practice.html
```

Open the HTML file in a browser. It has no external assets or network calls. Use “View larger chart”
to inspect chart labels in a scrollable dialog, including on narrow screens. First identify whether
the requested position is visible, hidden, or visible while another position is hidden. Then answer
the chart, or select “Not enough visible evidence.” Before feedback appears, write a short reason
based on visible evidence and rate confidence. Feedback scores the evidence-state choice separately
from the answer decision, then asks one follow-up question. Free-text notes stay in page memory and
do not affect the score. The page reports false answers on hidden targets, unnecessary abstentions
on answerable charts, evidence-state accuracy, complete matched groups, and a Brier score for the
submitted decisions. The answer key is embedded in the local HTML and is revealed after each
submission, so this page is a practice tool and not a blind evaluation.

```text
data/
├── inputs/dev.jsonl       # only chart path, questions, and grouping metadata
├── inputs/eval.jsonl
├── inputs/answerability.jsonl
├── gold/dev.jsonl         # answers and source data; never passed to the model
├── gold/eval.jsonl
├── gold/answerability.jsonl
├── images/                # deterministic PNG charts
└── protocol.json
```

The development/evaluation split uses separate source-data seeds and style presets. Every question and visual variant derived from a source chart stays in the same split. Numeric answers are correct within `max(0.05, 1% of |gold|)`; categorical answers require normalized exact match. Invalid responses count as incorrect. Abstentions count as incorrect unless the gold label requires abstention. All-question accuracy follows this rule, and coverage and abstention rates are also reported.

## Reports and reproducibility

Each run stores raw responses, per-example inference errors and latency, model/runtime metadata, per-question prompt hashes, decoding settings, model revision, and model-file SHA-256 hashes. Reports include task, chart-family, style-preset, and transformation slices; response validity and coverage; numeric MAE; self-reported confidence Brier score and ten-bin equal-width expected calibration error on attempted answers, with non-empty bin counts; a tie-aware confidence risk-coverage curve and normalized area; stratified source-seed cluster-bootstrap intervals for accuracy, Brier score, calibration error, and risk-coverage area; paired transformation consistency; and a stable-ID error gallery with correct and incorrect examples. Confidence intervals resample whole source-seed groups within chart family, so questions and styles from a chart stay together. Intervals are not reported when a chart family has fewer than two valid-confidence source seeds. The answerability split also reports paired source-group uncertainty. It uses a percentile bootstrap that keeps all questions and conditions from each source group together. Risk-coverage ranks attempted answers by confidence and reports error risk as lower-confidence answers are removed. It describes ranking behavior on this benchmark. It does not prove that confidence is calibrated or provide a deployment guarantee. Calibration error depends on bin count and sample size. Intervals are conditional on tested clusters, style presets, and image-quality conditions. Inspect independent cluster counts and per-condition results with them.

To run the test suite:

```bash
python -m pip install -e '.[dev]'
pytest
# Optional: skip the marked offline end-to-end checks for a faster unit-test pass.
pytest -m 'not integration'
```

## Related portfolio repos

How ChartScope fits with trace, decision, and warehouse evals: [docs/PORTFOLIO_EVALS.md](docs/PORTFOLIO_EVALS.md).

## Limitations

- Synthetic plots allow exact labels and controlled perturbations, but they do not represent the full range of real chart design or data-reporting errors.
- Model confidence is self-reported and should not be treated as calibrated uncertainty without further validation.
- One model size, one quantization, and one local runtime are in scope. Results can change with the checkpoint, prompt, renderer, runtime, and hardware.
- The primary evaluation measures the declared chart families and four question types, not broad visual intelligence.

See [PLAN.md](PLAN.md) for the frozen protocol and acceptance criteria.

The completed Gemma 4 evaluation and matched visual-reliance controls are summarized in [RESULTS.md](RESULTS.md).
