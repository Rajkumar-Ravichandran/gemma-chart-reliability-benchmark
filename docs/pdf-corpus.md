# PDF chart corpus

ChartScope can turn manually annotated chart regions from local PDF files into an input/gold dataset. The resulting dataset uses the normal ChartScope inference and scoring commands.

This workflow does not detect charts or generate answers. A person selects a crop, writes each question, and checks each answer against visible chart evidence. In body mode, do not ask a question that needs a caption, footnote, or text outside the body crop. Group mode can include positioned captions and footnotes.

## Prepare crop candidates from MinerU

The optional `mineru-template` command reads local MinerU Middle JSON 2.1 output. It finds
`chart` and `image` blocks and converts normalized coordinates to PDF page points. The default
`--crop-extent body` uses each chart or image body box. Set `--crop-extent group` to use the visual
group bounds, which include positioned captions and footnotes. This supports controlled checks of
whether nearby document context changes chart-reading results. Review the crop and its visible
evidence before adding questions or answers.

When MinerU supplies a source transform for an OCR-corrected page, ChartScope maps body boxes back
to source-page coordinates. For group crops, it maps each positioned child box first, then joins
the mapped boxes. This keeps projective transforms accurate. The template records the chosen crop
extent, whether this transform was applied, the MinerU version, and the parse tier. The score
report keeps the version and tier and rejects candidate manifests that mix runs. Score Basic and
Standard output in separate runs before comparing them. It writes a JSONL template beside the
source PDF.
The template has no questions, answers, or chart-family labels. Review each crop and add those
labels by hand before you run `build`. Candidate extraction does not measure MinerU detection
accuracy.

ChartScope does not install or run MinerU. Run MinerU separately and export Middle JSON 2.1 with
its `docvortex_layout` page dimensions. ChartScope reads the local JSON and PDF only. It does not
send either file to a service. Crop coordinates use the displayed page orientation, including
each PDF page's rotation. MinerU layout dimensions and boxes must use the same orientation. Check
the source document terms before you share the manifest, crops, or benchmark data.

```sh
uv run chartscope pdf-corpus mineru-template \
  --middle-json ./mineru-output/middle_json.json \
  --source-pdf ./report.pdf \
  --manifest-out ./mineru-crops.jsonl \
  --split eval \
  --license "CC BY 4.0" \
  --redistribution-status allowed
```

The source PDF must be inside the manifest output directory. This keeps the generated
`source_pdf` value relative and portable. The command will not replace an existing manifest.
Each generated row has an empty `chart_family`, an empty `questions` list, and an empty `answers`
object. Add a chart-family label, at least one question, and its reviewed answer with a short note
that cites visible evidence. The `build` command rejects rows that still need these labels.

This adapter follows MinerU's published Middle JSON 2.1 contract. It reads `extensions` for
`docvortex_layout` page dimensions. Body mode uses `chart_body.bbox` or `image_body.bbox`. Group
mode uses the top-level visual-group box, or the positioned child boxes when a source transform
must be applied. See [MinerU's output contract](https://github.com/opendatalab/MinerU/blob/master/docs/en/reference/output_files.md).

## Score chart-region proposals

Use `pdf-detect score` to compare MinerU proposals with reviewed chart-region boxes. The score
does not measure chart reading. It measures whether a proposal finds the reviewed region. Review
all charts in every source PDF before you use the result. A missed chart that is not in the gold
manifest cannot count as a false negative.

The command uses one-to-one matching within each source PDF and page. A pair matches when its
intersection over union (IoU) meets the threshold. Each proposal and reviewed region can match at
most once. Extra proposals, including duplicates, count as false positives. Unmatched reviewed
regions count as false negatives. The default thresholds are 0.50 and 0.75.

Keep body and group proposals in separate score runs. Group proposals include context outside the
visual body, so their IoU measures a different region definition. The report records the candidate
extent and rejects a manifest that mixes body and group rows. Do not compare scores from the two
extent modes as if they used the same target boxes. Older candidate rows without extent metadata
are reported as `unknown`.

The report gives micro precision, recall, F1, and mean IoU for matched pairs. It also gives
macro page F1, macro document F1, and per-document scores. A source-PDF cluster percentile
bootstrap gives 95% intervals for estimable metrics when at least two independent documents with
reviewed regions or candidate boxes are available. Each resampled document keeps all its evaluated
pages and regions together. The default is 2,000 draws with seed `20270101`; use
`--bootstrap-draws` and `--bootstrap-seed` to change them. Intervals describe resampling
sensitivity in the reviewed corpus. A small document count can produce unstable intervals. A
metric that is undefined in any resample has no interval. The bootstrap does not fix incomplete
or inconsistent annotations.
Groups with no human region and no candidate have no region-detection score; the report counts
fully empty source PDFs separately.
`geometry_only` accepts both MinerU `chart` and `image`
blocks when their boxes overlap a reviewed chart. `mineru_chart_type_only` accepts only blocks
that MinerU labels `chart`; its image blocks count as false positives. This shows whether a
failure comes from box placement or MinerU's block type.

Rows that describe the same source must point to the same local PDF bytes. The command checks the
source PDF hashes, page numbers, page rotations, and crop bounds. It does not write paths, source URLs, hashes, text,
or images to the report. The report can still reveal information through counts, so keep it local
when source terms or project privacy require it. The reviewed manifest must contain every chart
region in each PDF. For a fully reviewed
PDF with no chart regions and no MinerU proposal, add that PDF with `--source-pdf`. A MinerU
candidate PDF without reviewed chart boxes must also be listed this way. The scorer rejects
candidate PDFs that have no reviewed annotations and are not in this explicit inventory.

MinerU rounds its stored page dimensions to whole points. To handle that conversion, the scorer
accepts candidate boxes up to 0.5 points beyond a page edge and clips those boxes to the physical
page before it computes IoU. It rejects larger overflows. Human boxes must stay within the page.

```sh
uv sync --extra pdf
uv run chartscope pdf-detect score \
  --gold-manifest ./reviewed-crops.jsonl \
  --candidate-manifest ./mineru-crops.jsonl \
  --source-pdf ./reviewed-no-chart.pdf \
  --bootstrap-draws 5000 --bootstrap-seed 17 \
  --out ./reports/mineru-detection
```

The output directory must be new or empty. It contains `metrics.json` and `documents.jsonl`.
An empty candidate manifest is valid and scores all reviewed regions as misses. The reviewed
manifest can be empty when every evaluated document has zero chart regions. In this case, list
each reviewed PDF with `--source-pdf`. The report counts these documents and scores MinerU
proposals as false positives. It does not include true-negative pages in precision or recall.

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
- `bbox_points`: `[x0, y0, x1, y1]` in displayed page points. Page rotation is included in the
  coordinate system. For a rotated page, use its displayed width and height.
- `chart_family`: a label used to group evaluation results.
- `questions`: a list of `{ "id", "text" }` objects.
- `answers`: one answer object per question ID. Each object has `answer`, `answer_type` (`category` or `numeric`), `task_family`, and a short `evidence` note.

All crops from one PDF must use the same split. This keeps related charts out of both development and evaluation data. The builder stores a PDF SHA-256 digest and does not store the source file path. It writes 144 dpi PNG crops. The source PDF is not copied.

The builder removes URL credentials, query parameters, and fragments from stored citations. Use a public base URL for provenance. It rejects unsafe crop IDs because the ID becomes part of an output filename.

The builder renders and validates the full corpus in a temporary directory beside the output path. It publishes the corpus with one directory rename. If validation or rendering fails, it leaves an existing empty output directory unchanged and removes the temporary files.

## Build and evaluate

Run the build commands from the repository root. Replace the manifest and output paths with your files:

```sh
uv run chartscope pdf-corpus build --manifest ./my-crops.jsonl --out ./data/my-pdf-corpus
uv run chartscope run --data ./data/my-pdf-corpus --split eval --backend fixture --out ./runs/pdf-fixture
uv run chartscope score --data ./data/my-pdf-corpus --run ./runs/pdf-fixture --out ./reports/pdf-fixture
```

The fixture backend only checks that the workflow runs. It abstains and is not model evidence. Use `--backend mlx` for local Gemma evaluation on a supported Apple Silicon setup.

## Interpretation and privacy

Confidence intervals cluster all chart families and crops from one source PDF together. One PDF cannot support an independent-source interval. Use several independent documents for interval estimates. The source manifest, protocol, chart crops, and gold answers may contain private or copyrighted material. Keep the generated dataset local unless its redistribution terms allow publication. Do not commit a generated corpus by default.

This benchmark measures chart reading on selected PDF crops. It does not evaluate automatic chart detection, PDF layout extraction, extraction of underlying data tables, or generalization to all published charts.
