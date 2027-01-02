"""Command line entry point for the ChartScope benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .comparison import compare_runs, write_comparison
from .dataset import generate_dataset
from .inference import run_inference, run_oracle
from .mineru_candidates import write_mineru_template
from .multichart import (
    generate_multichart_dataset,
    run_multichart,
    score_multichart,
    write_multichart_report,
)
from .pdf_corpus import build_pdf_corpus
from .pdf_detection import (
    DEFAULT_DOCUMENT_BOOTSTRAP_DRAWS,
    DEFAULT_DOCUMENT_BOOTSTRAP_SEED,
    DEFAULT_IOU_THRESHOLDS,
    score_pdf_detection,
    write_pdf_detection_report,
)
from .practice import MAX_GROUPS, write_practice_page
from .report import verify_report_integrity, write_report, write_saved_report_views
from .scoring import score_run
from .template_transfer import generate_template_transfer_dataset
from .temporal import (
    generate_temporal_dataset,
    run_temporal,
    score_temporal,
    write_temporal_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chartscope", description="Generate and evaluate a local chart-reasoning benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="generate deterministic dev/eval, answerability, and image-quality data"
    )
    generate.add_argument("--out", type=Path, required=True)

    transfer_generate = subparsers.add_parser(
        "generate-template-transfer",
        help="generate paired charts for an independent renderer-layout transfer test",
    )
    transfer_generate.add_argument("--out", type=Path, required=True)

    run = subparsers.add_parser("run", help="run one inference condition")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--split", choices=("dev", "eval", "answerability", "robustness"), default="eval")
    run.add_argument("--backend", choices=("fixture", "mlx", "magnitude", "local-vlm"), default="fixture")
    run.add_argument("--control", choices=("image", "question_only", "wrong_image"), default="image")
    run.add_argument("--per-cell", type=int, help="evaluate the first N seeds per chart-family/style cell")
    run.add_argument("--concurrency", type=int, default=1, help="parallel local-vlm requests (1 to 16)")
    run.add_argument("--warmup-requests", type=int, default=0, help="unscored local-vlm warmup requests (0 to 64)")
    run.add_argument("--out", type=Path, required=True)

    oracle = subparsers.add_parser("oracle", help="write a source-data upper bound; not model inference")
    oracle.add_argument("--data", type=Path, required=True)
    oracle.add_argument("--split", choices=("dev", "eval"), default="eval")
    oracle.add_argument("--out", type=Path, required=True)

    score = subparsers.add_parser("score", help="score raw responses and write a static report")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)

    render_saved = subparsers.add_parser(
        "render-saved-report",
        help="rebuild HTML and SVG views from saved metrics, scored rows, and gallery images",
    )
    render_saved.add_argument("--report", type=Path, required=True)

    verify_report = subparsers.add_parser(
        "verify-report",
        help="check a saved score report against its local SHA-256 manifest",
    )
    verify_report.add_argument("--report", type=Path, required=True)

    compare = subparsers.add_parser("compare", help="compare two matched runs with source-cluster bootstrap")
    compare.add_argument("--data", type=Path, required=True)
    compare.add_argument("--run-a", type=Path, required=True)
    compare.add_argument("--run-b", type=Path, required=True)
    compare.add_argument("--draws", type=int, default=2000)
    compare.add_argument("--seed", type=int, default=20261229)
    compare.add_argument("--out", type=Path, required=True)

    practice = subparsers.add_parser(
        "practice-answerability",
        help="build an offline interactive exercise for the answerability dataset",
    )
    practice.add_argument("--data", type=Path, required=True)
    practice.add_argument("--groups", type=int, default=MAX_GROUPS, help=f"matched groups, from 1 to {MAX_GROUPS}")
    practice.add_argument("--out", type=Path, required=True)

    demo = subparsers.add_parser("demo", help="build an offline report preview with a labeled oracle upper bound")
    demo.add_argument("--out", type=Path, required=True)

    pdf_corpus = subparsers.add_parser("pdf-corpus", help="build or prepare a benchmark from local PDF charts")
    pdf_commands = pdf_corpus.add_subparsers(dest="pdf_action", required=True)
    pdf_build = pdf_commands.add_parser("build", help="build a dataset from reviewed crop annotations")
    pdf_build.add_argument("--manifest", type=Path, required=True, help="JSONL crop and answer annotations")
    pdf_build.add_argument("--out", type=Path, required=True, help="new or empty dataset directory")
    mineru_template = pdf_commands.add_parser(
        "mineru-template",
        help="write reviewable crop candidates from MinerU Middle JSON 2.1",
    )
    mineru_template.add_argument("--middle-json", type=Path, required=True)
    mineru_template.add_argument("--source-pdf", type=Path, required=True)
    mineru_template.add_argument("--manifest-out", type=Path, required=True)
    mineru_template.add_argument("--split", choices=("dev", "eval"), required=True)
    mineru_template.add_argument(
        "--crop-extent",
        choices=("body", "group"),
        default="body",
        help="crop only the body (default) or include positioned captions and footnotes",
    )
    mineru_template.add_argument(
        "--license", required=True, help="source license or terms, or 'unknown'"
    )
    mineru_template.add_argument(
        "--redistribution-status",
        choices=("allowed", "not_allowed", "unknown"),
        required=True,
    )
    mineru_template.add_argument("--source-url", default="", help="public source URL, if available")

    pdf_detect = subparsers.add_parser(
        "pdf-detect", help="evaluate PDF chart-region proposals against reviewed boxes"
    )
    pdf_detect_commands = pdf_detect.add_subparsers(dest="pdf_detect_command", required=True)
    pdf_detect_score = pdf_detect_commands.add_parser(
        "score", help="score MinerU candidates with one-to-one IoU matching"
    )
    pdf_detect_score.add_argument("--gold-manifest", type=Path, required=True)
    pdf_detect_score.add_argument("--candidate-manifest", type=Path, required=True)
    pdf_detect_score.add_argument(
        "--source-pdf", type=Path, action="append", default=[],
        help="fully reviewed PDF with no human chart boxes; include proposals if present (repeat as needed)",
    )
    pdf_detect_score.add_argument(
        "--iou-threshold", type=float, nargs="+", default=list(DEFAULT_IOU_THRESHOLDS),
        help="one or more IoU thresholds in (0, 1] (default: 0.5 0.75)",
    )
    pdf_detect_score.add_argument(
        "--bootstrap-draws",
        type=int,
        default=DEFAULT_DOCUMENT_BOOTSTRAP_DRAWS,
        help="source-PDF bootstrap draws (100 to 100000; default 2000)",
    )
    pdf_detect_score.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_DOCUMENT_BOOTSTRAP_SEED,
        help="integer seed for repeatable source-PDF resampling",
    )
    pdf_detect_score.add_argument("--out", type=Path, required=True, help="new or empty report directory")

    multichart = subparsers.add_parser("multichart", help="generate and evaluate paired-chart reasoning")
    multichart_commands = multichart.add_subparsers(dest="multichart_command", required=True)
    mc_generate = multichart_commands.add_parser("generate", help="generate isolated paired-chart inputs and gold")
    mc_generate.add_argument("--out", type=Path, required=True)
    mc_run = multichart_commands.add_parser("run", help="run a local backend on paired charts")
    mc_run.add_argument("--data", type=Path, required=True)
    mc_run.add_argument("--split", choices=("dev", "eval"), default="eval")
    mc_run.add_argument("--backend", choices=("fixture", "mlx", "magnitude", "local-vlm"), default="fixture")
    mc_run.add_argument("--out", type=Path, required=True)
    mc_score = multichart_commands.add_parser("score", help="score a paired-chart run")
    mc_score.add_argument("--data", type=Path, required=True)
    mc_score.add_argument("--run", type=Path, required=True)
    mc_score.add_argument("--out", type=Path, required=True)
    mc_demo = multichart_commands.add_parser("demo", help="run the fixture pipeline without model evidence")
    mc_demo.add_argument("--out", type=Path, required=True)

    temporal = subparsers.add_parser(
        "temporal", help="generate, replay, and score ordered chart-frame sequences"
    )
    temporal_commands = temporal.add_subparsers(dest="temporal_command", required=True)
    temporal_generate = temporal_commands.add_parser("generate", help="generate synthetic frame sequences")
    temporal_generate.add_argument("--out", type=Path, required=True)
    temporal_run = temporal_commands.add_parser("run", help="replay frames through a local image backend")
    temporal_run.add_argument("--data", type=Path, required=True)
    temporal_run.add_argument("--backend", choices=("fixture", "mlx", "magnitude", "local-vlm"), default="fixture")
    temporal_run.add_argument("--out", type=Path, required=True)
    temporal_score = temporal_commands.add_parser("score", help="score one temporal frame-replay run")
    temporal_score.add_argument("--data", type=Path, required=True)
    temporal_score.add_argument("--run", type=Path, required=True)
    temporal_score.add_argument("--out", type=Path, required=True)
    temporal_demo = temporal_commands.add_parser("demo", help="run the offline temporal fixture; no model evidence")
    temporal_demo.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate":
            print(json.dumps(generate_dataset(args.out), indent=2))
        elif args.command == "generate-template-transfer":
            print(json.dumps(generate_template_transfer_dataset(args.out), indent=2))
        elif args.command == "run":
            print(json.dumps(run_inference(
                args.data, args.out, args.split, args.backend, args.control,
                args.per_cell, args.concurrency, args.warmup_requests,
            ), indent=2))
        elif args.command == "oracle":
            print(json.dumps(run_oracle(args.data, args.out, args.split), indent=2))
        elif args.command == "score":
            report = write_report(score_run(args.data, args.run), args.out)
            print(f"Markdown report: {report}")
            print(f"HTML report: {report.with_suffix('.html')}")
        elif args.command == "render-saved-report":
            html_report, summary = write_saved_report_views(args.report)
            print(f"HTML report: {html_report}")
            print(f"Summary graphic: {summary}")
        elif args.command == "verify-report":
            result = verify_report_integrity(args.report)
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] else 1
        elif args.command == "compare":
            result = compare_runs(args.data, args.run_a, args.run_b, draws=args.draws, seed=args.seed)
            print(write_comparison(result, args.out))
        elif args.command == "practice-answerability":
            page = write_practice_page(args.data, args.out, args.groups)
            print(f"Offline answerability exercise: {page}")
            print("Answers are embedded locally and appear only after each submission.")
        elif args.command == "demo":
            data_dir = args.out / "data"
            run_dir = args.out / "run-oracle"
            report_dir = args.out / "report-oracle"
            generate_dataset(data_dir)
            run_oracle(data_dir, run_dir, split="eval")
            report = write_report(score_run(data_dir, run_dir), report_dir)
            print(f"Offline oracle-preview Markdown report: {report}")
            print(f"Offline oracle-preview HTML report: {report.with_suffix('.html')}")
            print("Oracle results read source answers. They are an upper bound, not model evidence, and are not comparable to image-only inference.")
        elif args.command == "pdf-corpus":
            if args.pdf_action == "build":
                print(json.dumps(build_pdf_corpus(args.manifest, args.out), indent=2))
            else:
                print(
                    json.dumps(
                        write_mineru_template(
                            args.middle_json,
                            args.source_pdf,
                            args.manifest_out,
                            split=args.split,
                            license_name=args.license,
                            redistribution_status=args.redistribution_status,
                            source_url=args.source_url,
                            crop_extent=args.crop_extent,
                        ),
                        indent=2,
                    )
                )
        elif args.command == "pdf-detect":
            result = score_pdf_detection(
                args.gold_manifest,
                args.candidate_manifest,
                thresholds=tuple(args.iou_threshold),
                source_pdfs=tuple(args.source_pdf),
                bootstrap_draws=args.bootstrap_draws,
                bootstrap_seed=args.bootstrap_seed,
            )
            report = write_pdf_detection_report(result, args.out)
            print(f"PDF chart detection report: {report}")
        elif args.command == "multichart":
            if args.multichart_command == "generate":
                print(json.dumps(generate_multichart_dataset(args.out), indent=2))
            elif args.multichart_command == "run":
                print(json.dumps(run_multichart(args.data, args.out, args.split, args.backend), indent=2))
            elif args.multichart_command == "score":
                print(write_multichart_report(score_multichart(args.data, args.run), args.out))
            else:
                data_dir, run_dir, report_dir = args.out / "data", args.out / "run-fixture", args.out / "report-fixture"
                generate_multichart_dataset(data_dir)
                run_multichart(data_dir, run_dir, backend_name="fixture")
                print(write_multichart_report(score_multichart(data_dir, run_dir), report_dir))
                print("Fixture output checks the pipeline only; it is not model evidence.")
        elif args.command == "temporal":
            if args.temporal_command == "generate":
                print(json.dumps(generate_temporal_dataset(args.out), indent=2))
            elif args.temporal_command == "run":
                print(json.dumps(run_temporal(args.data, args.out, args.backend), indent=2))
            elif args.temporal_command == "score":
                report = write_temporal_report(
                    score_temporal(args.data, args.run), args.out
                )
                print(f"Temporal frame-replay report: {report}")
            else:
                data_dir = args.out / "data"
                run_dir = args.out / "run-fixture"
                report_dir = args.out / "report-fixture"
                generate_temporal_dataset(data_dir)
                run_temporal(data_dir, run_dir, backend_name="fixture")
                report = write_temporal_report(
                    score_temporal(data_dir, run_dir), report_dir
                )
                print(f"Offline temporal fixture report: {report}")
                print("Fixture results check frame-replay logic only; they are not model evidence.")
    except (OSError, TypeError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"chartscope: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

