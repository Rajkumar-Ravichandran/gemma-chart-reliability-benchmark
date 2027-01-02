# Changelog

This file records notable project changes by implementation date.

## 2027-01-02

- Recompute the Gemma 4 answerability report's confidence intervals from its retained scored examples. The saved intervals did not agree with the benchmark's current cluster-bootstrap calculation. Regenerate the offline report and verify all 11 artifacts.
- Add a local integrity manifest to score reports. Verify each standard report artifact and gallery image after transfer, and block saved-view regeneration when source artifacts no longer match the manifest.
- Reject oversized JSON integers in PDF geometry, numeric answers, and detection thresholds with clear input errors instead of leaking `OverflowError`.
- Show readable names for chart evaluation conditions in HTML and SVG reports. Label the doubled-value stress condition separately from visual styles, and keep stable preset IDs in machine-readable artifacts.
- Show confidence reliability scores, source-cluster intervals, and confidence-versus-accuracy bins in the offline HTML report. Label the attempted-answer denominator and handle empty confidence data.
- Limit local Magnitude response reads to 8 MiB, matching the other local VLM adapter. Add exact-limit and over-limit tests.
- Expanded the multi-chart benchmark to record chart means and ranges before its paired comparison questions. Reports now separate statistic accuracy from comparison accuracy, add source-seed bootstrap intervals by stage, and show comparison accuracy by reported-statistic correctness. The diagnostic is descriptive and does not claim causal error propagation.
- Keep the MinerU producer version and parse tier in PDF candidate manifests and score reports. Reject mixed-version or mixed-tier candidate runs so parse-tier comparisons remain reproducible.
- Keep SVG and HTML report rendering available when malformed score inputs contain integers too large for finite-number checks. Mark those rates and intervals unavailable instead of raising an overflow error.

## 2027-01-01

- Add source-PDF cluster bootstrap intervals for MinerU chart-region detection precision, recall, F1, mean IoU, and macro F1. Report deterministic seed and draw count, and withhold intervals when fewer than two PDFs are available.
- Keep the optional PDF extra on PyMuPDF 1.x. PyMuPDF 2.x adds unrelated layout and ONNX dependencies that do not support this project’s Python 3.15 environment.
- Version paired-comparison output as v2 and show outcome counts so reports distinguish answers fixed by run B from regressions.
- State the actual gallery failure condition for saved report view restoration: no scored row has a matching image.
- Clarify which saved report files must remain to rebuild the HTML and SVG views without inference, and state the missing-input behavior.

- Add an offline HTML view for paired run comparisons. It plots run B minus run A with source-cluster intervals and shows slice counts, run details, and interpretation limits.
- Added `chartscope render-saved-report` to restore HTML and SVG views from retained metrics, scores, and gallery images without running inference or changing scored data.
- Changed the offline demo to show a clearly labeled source-data oracle preview. It gives the report gallery meaningful known-answer examples and states that the upper-bound results are not model evidence.
- Clarify that oracle preview examples are correct by construction; direct users to model-run reports for prediction errors.

## 2026-12-31

- Accept rotated source PDF pages by validating and rendering crop boxes in displayed page orientation, and score MinerU proposals in the same coordinate system.
- Added explicit MinerU body and visual-group crop extents. Group crops include positioned captions and footnotes, with each child box transformed before union on corrected pages. Detection reports name the candidate extent and reject mixed body/group runs.
- Replaced the tiny, duplicate SVG overview in the HTML report with a responsive visual-style accuracy chart. Keep the full SVG summary available as a separate linked artifact.
- Map MinerU corrected-page chart boxes back to source PDF coordinates with the published page transform. Clip boxes to the source page and reject malformed or singular transforms.
- Changed HTML report performance tables to labeled metric cards on narrow screens.
- Plotted scatter charts using numeric x positions, staggered close x labels, and rejected non-finite x values.
- Kept long rotated scatter labels clear and added checks for generated protocol versions.
- Advanced affected generated dataset protocol versions so old renderer outputs cannot be mistaken for current benchmark inputs.
- Added a responsive, offline HTML overview for score reports, with the scorecard, performance slices, and example gallery.

## 2026-12-30

- Added regression coverage for string-subclass response parsing and preservation of invalid raw responses in scored rows.
- Added an accessible, deterministic SVG scorecard to evaluation reports, with overall rates and accuracy by visual style or answerability condition.
- Corrected the practice summary's overall decision-score label and clear evidence notes when
  the learner starts the exercise again.
- Balanced the practice-page title wrapping on narrow screens.
- Added a paired renderer-transfer dataset with a separate chart-layout implementation.
- Added source-chart cluster bootstrap reporting for accuracy changes across renderers.
- Added a local fixture workflow and documented the limits of the synthetic transfer results.
- Kept line segments disconnected across hidden points in renderer-transfer charts.
- Preserved numeric x positions and spacing in renderer-transfer scatter charts.
