"""Command line entry point for the ChartScope benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import generate_dataset
from .inference import run_inference, run_oracle
from .practice import MAX_GROUPS, write_practice_page
from .report import write_report
from .scoring import score_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chartscope", description="Generate and evaluate a local chart-reasoning benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate deterministic dev/eval chart data")
    generate.add_argument("--out", type=Path, required=True)

    run = subparsers.add_parser("run", help="run one inference condition")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--split", choices=("dev", "eval", "answerability"), default="eval")
    run.add_argument("--backend", choices=("fixture", "mlx", "magnitude"), default="fixture")
    run.add_argument("--control", choices=("image", "question_only", "wrong_image"), default="image")
    run.add_argument("--per-cell", type=int, help="evaluate the first N seeds per chart-family/style cell")
    run.add_argument("--out", type=Path, required=True)

    oracle = subparsers.add_parser("oracle", help="write a source-data upper bound; not model inference")
    oracle.add_argument("--data", type=Path, required=True)
    oracle.add_argument("--split", choices=("dev", "eval"), default="eval")
    oracle.add_argument("--out", type=Path, required=True)

    score = subparsers.add_parser("score", help="score raw responses and write a static report")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)

    practice = subparsers.add_parser(
        "practice-answerability",
        help="build an offline interactive exercise for the answerability dataset",
    )
    practice.add_argument("--data", type=Path, required=True)
    practice.add_argument("--groups", type=int, default=MAX_GROUPS, help="matched groups, from 1 to 20")
    practice.add_argument("--out", type=Path, required=True)

    demo = subparsers.add_parser("demo", help="run the offline pipeline fixture; no model evidence")
    demo.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate":
            print(json.dumps(generate_dataset(args.out), indent=2))
        elif args.command == "run":
            print(json.dumps(run_inference(args.data, args.out, args.split, args.backend, args.control, args.per_cell), indent=2))
        elif args.command == "oracle":
            print(json.dumps(run_oracle(args.data, args.out, args.split), indent=2))
        elif args.command == "score":
            report = write_report(score_run(args.data, args.run), args.out)
            print(report)
        elif args.command == "practice-answerability":
            page = write_practice_page(args.data, args.out, args.groups)
            print(f"Offline answerability exercise: {page}")
            print("Answers are embedded locally and appear only after each submission.")
        elif args.command == "demo":
            data_dir = args.out / "data"
            run_dir = args.out / "run-fixture"
            report_dir = args.out / "report-fixture"
            generate_dataset(data_dir)
            run_inference(data_dir, run_dir, split="eval", backend_name="fixture")
            report = write_report(score_run(data_dir, run_dir), report_dir)
            print(f"Offline fixture report: {report}")
            print("Fixture results are pipeline checks, not Gemma 4 model evidence.")
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"chartscope: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

