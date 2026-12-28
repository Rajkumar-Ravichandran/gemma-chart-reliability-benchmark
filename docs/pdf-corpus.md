# PDF chart corpus

ChartScope can turn manually annotated chart regions from local PDF files into an input/gold dataset. The resulting dataset uses the normal ChartScope inference and scoring commands.

This workflow does not detect charts or generate answers. A person selects a crop, writes each question, and checks each answer against visible chart evidence. Do not ask a question that needs a caption, legend, or text outside the crop.

## Install

Install the optional PDF renderer:

```sh
uv sync --extra dev --extra pdf
```

Run this command from the repository root. It installs ChartScope and its base runtime dependencies, plus the test and PDF extras.

PyMuPDF has AGPL and commercial licensing terms. Review its current license before you use this optional dependency in a distributed or commercial product.

## Write the manifest

Create a JSONL file next to the source PDF. Each line is one chart crop. Start from [`examples/pdf-chart-crops.jsonl`](../examples/pdf-chart-crops.jsonl), then replace its example fields.

Required fields:

- `crop_id`: unique identifier for one crop.
- `source_pdf`: local path relative to the manifest file.
- `source_url`: source URL, or an empty string for a private file.
- `license`: source license or other terms that apply to the PDF.
- `redistribution_status`: `allowed`, `not_allowed`, or `unknown`.
- `split`: `dev` or `eval`.
- `page_index`: zero-based page number.
- `bbox_points`: `[x0, y0, x1, y1]` in page points. The page must have zero rotation.
- `chart_family`: a label used to group evaluation results.
- `questions`: a list of `{ "id", "text" }` objects.
- `answers`: one answer object per question ID. Each object has `answer`, `answer_type` (`category` or `numeric`), `task_family`, and a short `evidence` note.

All crops from one PDF must use the same split. This keeps related charts out of both development and evaluation data. The builder stores a PDF SHA-256 digest and does not store the source file path. It writes 144 dpi PNG crops. The source PDF is not copied.

The builder removes URL credentials, query parameters, and fragments from stored citations. Use a public base URL for provenance. It rejects unsafe crop IDs because the ID becomes part of an output filename.

The builder renders and validates the full corpus in a temporary directory beside the output path. It publishes the corpus with one directory rename. If validation or rendering fails, it leaves an existing empty output directory unchanged and removes the temporary files.

## Build and evaluate

Run these commands from the repository root. Replace the manifest and output paths with your files:

```sh
uv run chartscope pdf-corpus build --manifest ./my-crops.jsonl --out ./data/my-pdf-corpus
uv run chartscope run --data ./data/my-pdf-corpus --split eval --backend fixture --out ./runs/pdf-fixture
uv run chartscope score --data ./data/my-pdf-corpus --run ./runs/pdf-fixture --out ./reports/pdf-fixture
```

The fixture backend only checks that the workflow runs. It abstains and is not model evidence. Use `--backend mlx` for local Gemma evaluation on a supported Apple Silicon setup.

## Interpretation and privacy

Confidence intervals cluster all chart families and crops from one source PDF together. One PDF cannot support an independent-source interval. Use several independent documents for interval estimates. The source manifest, protocol, chart crops, and gold answers may contain private or copyrighted material. Keep the generated dataset local unless its redistribution terms allow publication. Do not commit a generated corpus by default.

This benchmark measures chart reading on selected PDF crops. It does not evaluate automatic chart detection, PDF layout extraction, extraction of underlying data tables, or generalization to all published charts.
