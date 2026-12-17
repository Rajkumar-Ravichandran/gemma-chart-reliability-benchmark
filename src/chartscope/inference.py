"""Image-only inference adapters and auditable run capture."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path
from typing import Any, Protocol

from . import __version__
from .dataset import PROTOCOL_VERSION, read_jsonl, resolve_dataset_image

MODEL_ID = "mlx-community/gemma-4-e4b-it-4bit"
MODEL_REVISION = "475b9088d29754a3379866cf5aeb6b41acd313c2"
PROMPT_VERSION = "chartscope-json-v1"
PROMPT_INSTRUCTIONS = (
    "Return only valid JSON with this shape: "
    '{"answers":[{"id":"...","answer":"or number","confidence":0.0,"abstain":false}]}. '
    "Confidence must be a number from 0 to 1. Do not add commentary."
)


class Backend(Protocol):
    name: str

    def generate(self, image_path: Path | None, questions: list[dict[str, str]]) -> str: ...


def _prompt(questions: list[dict[str, str]], image_present: bool = True) -> str:
    rendered = "\n".join(f'{question["id"]}: {question["text"]}' for question in questions)
    context = (
        "Answer each question using only the chart image. If the chart does not provide enough information, abstain."
        if image_present
        else "No chart image is provided. Answer only if the question text itself contains enough information; otherwise abstain."
    )
    return (
        f"{context} {PROMPT_INSTRUCTIONS}\n\n"
        f"Questions:\n{rendered}"
    )


def _model_file_manifest(model_path: str | Path) -> list[dict[str, Any]]:
    base = Path(model_path)
    files: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        files.append({"name": path.relative_to(base).as_posix(), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    return files


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


class FixtureBackend:
    """Offline pipeline fixture. Deliberately abstains; never reads gold labels."""

    name = "fixture-abstaining"

    def generate(self, image_path: Path | None, questions: list[dict[str, str]]) -> str:
        return json.dumps({"answers": [
            {"id": question["id"], "answer": None, "confidence": 0.0, "abstain": True}
            for question in questions
        ]})


class MlxGemmaBackend:
    """Gemma 4 E4B 4-bit through MLX-VLM, loaded from a pinned HF revision."""

    name = "mlx-gemma-4-e4b-it-4bit"

    def __init__(self) -> None:
        try:
            from huggingface_hub import snapshot_download
            from mlx_vlm import generate, load
            from mlx_vlm.prompt_utils import apply_chat_template
            from mlx_vlm.utils import load_config
        except ImportError as exc:
            raise RuntimeError("Install the optional local model dependencies: pip install -e '.[mlx]'") from exc
        local_path = snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION)
        self.model, self.processor = load(local_path)
        self.config = load_config(local_path)
        self._generate = generate
        self._apply_chat_template = apply_chat_template
        self.local_path = local_path
        self.model_files = _model_file_manifest(local_path)

    def generate(self, image_path: Path | None, questions: list[dict[str, str]]) -> str:
        prompt_text = _prompt(questions, image_present=image_path is not None)
        prompt = self._apply_chat_template(
            self.processor,
            self.config,
            prompt_text,
            num_images=1 if image_path is not None else 0,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        result = self._generate(
            model=self.model,
            processor=self.processor,
            prompt=prompt,
            image=[str(image_path)] if image_path is not None else None,
            max_tokens=512,
            temperature=0.0,
            top_p=1.0,
            verbose=False,
        )
        return str(getattr(result, "text", result))


def _make_backend(name: str) -> Backend:
    if name == "fixture":
        return FixtureBackend()
    if name == "mlx":
        return MlxGemmaBackend()
    raise ValueError(f"Unknown backend: {name}")


def _mismatched_images(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Choose a stable image from another source seed, matching family and style."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["chart_family"], row["style_preset"]), []).append(row)
    result: dict[str, str] = {}
    for matches in groups.values():
        matches = sorted(matches, key=lambda row: row["example_id"])
        if len(matches) < 2:
            raise ValueError("Wrong-image control needs at least two examples per chart/style group")
        for index, row in enumerate(matches):
            result[row["example_id"]] = matches[(index + 1) % len(matches)]["image"]
    return result


def run_inference(
    dataset_dir: str | Path,
    output_dir: str | Path,
    split: str = "eval",
    backend_name: str = "fixture",
    control: str = "image",
    per_cell: int | None = None,
) -> dict[str, Any]:
    """Run one condition and preserve raw responses and provenance."""
    if control not in {"image", "question_only", "wrong_image"}:
        raise ValueError(f"Unsupported control: {control}")
    if split == "answerability" and control != "image":
        raise ValueError("Answerability runs require the original image control")
    # Image resolution returns canonical absolute paths, so keep the dataset root
    # canonical too. This also makes relative paths from the documented CLI work.
    root = Path(dataset_dir).resolve(strict=True)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = read_jsonl(root / "inputs" / f"{split}.jsonl")
    if per_cell is not None and per_cell < 1:
        raise ValueError("per_cell must be at least 1")
    if per_cell is None:
        rows = all_rows
    else:
        cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in all_rows:
            cells.setdefault((row["chart_family"], row["style_preset"]), []).append(row)
        rows = [
            row
            for cell_rows in cells.values()
            for row in sorted(cell_rows, key=lambda item: item["source_seed"])[:per_cell]
        ]
        rows.sort(key=lambda row: row["example_id"])
    backend = _make_backend(backend_name)
    wrong_images = _mismatched_images(all_rows) if control == "wrong_image" else {}
    predictions: list[dict[str, Any]] = []
    for row in rows:
        image = None
        if control == "image":
            image = resolve_dataset_image(root, row["image"])
        elif control == "wrong_image":
            image = resolve_dataset_image(root, wrong_images[row["example_id"]])
        start = time.perf_counter()
        try:
            raw = backend.generate(image, row["questions"])
            error = None
        except Exception as exc:  # noqa: BLE001 - Keep backend failures in the evaluation denominator.
            raw = ""
            error = f"{type(exc).__name__}: {exc}"
            for private_path in (str(root.resolve()), str(getattr(backend, "local_path", ""))):
                if private_path and private_path != ".":
                    error = error.replace(private_path, "<local-path>")
        elapsed = time.perf_counter() - start
        predictions.append({
            "example_id": row["example_id"],
            "control": control,
            "presented_image": str(image.relative_to(root)) if image is not None else None,
            "raw_response": raw,
            "latency_seconds": elapsed,
            "error": error,
            "prompt_sha256": hashlib.sha256(_prompt(row["questions"], image_present=control != "question_only").encode()).hexdigest(),
        })
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    metadata: dict[str, Any] = {
        "chartscope_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "backend": backend.name,
        "control": control,
        "split": split,
        "model_id": MODEL_ID if backend_name == "mlx" else None,
        "model_revision": MODEL_REVISION if backend_name == "mlx" else None,
        "prompt_version": PROMPT_VERSION if backend_name == "mlx" else None,
        "prompt_template_sha256": hashlib.sha256((PROMPT_VERSION + PROMPT_INSTRUCTIONS).encode()).hexdigest() if backend_name == "mlx" else None,
        "decode": {"max_tokens": 512, "temperature": 0.0, "top_p": 1.0} if backend_name == "mlx" else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device_architecture": platform.machine(),
        "processor": platform.processor(),
        "image_dimensions": [960, 640],
        "runtime_packages": {
            "mlx-vlm": _package_version("mlx-vlm"),
            "mlx": _package_version("mlx"),
            "transformers": _package_version("transformers"),
            "huggingface-hub": _package_version("huggingface-hub"),
        } if backend_name == "mlx" else None,
        "model_files": getattr(backend, "model_files", None),
        "example_count": len(rows),
        "evaluated_example_ids": [row["example_id"] for row in rows],
        "per_cell_limit": per_cell,
        "fixture_backend_is_not_model_evidence": backend_name == "fixture",
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def run_oracle(dataset_dir: str | Path, output_dir: str | Path, split: str = "eval") -> dict[str, Any]:
    """Write a source-data upper bound, explicitly outside image-only inference."""
    root, out = Path(dataset_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = read_jsonl(root / "gold" / f"{split}.jsonl")
    inputs = read_jsonl(root / "inputs" / f"{split}.jsonl")
    if {row["example_id"] for row in inputs} != {row["example_id"] for row in labels}:
        raise ValueError("Input/gold example IDs differ")
    predictions: list[dict[str, Any]] = []
    for label in labels:
        answers = [
            {"id": question_id, "answer": item["answer"], "confidence": 1.0, "abstain": False}
            for question_id, item in label["answers"].items()
        ]
        predictions.append({
            "example_id": label["example_id"],
            "control": "source_data_oracle_upper_bound",
            "presented_image": None,
            "raw_response": json.dumps({"answers": answers}),
            "latency_seconds": 0.0,
            "error": None,
        })
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    metadata = {
        "chartscope_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "backend": "source-data-oracle-upper-bound",
        "control": "upper_bound_with_source_data_access",
        "split": split,
        "model_id": None,
        "model_revision": None,
        "example_count": len(labels),
        "warning": "Not a model result and not comparable to image-only inference; reads gold/source data.",
        "fixture_backend_is_not_model_evidence": True,
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata

