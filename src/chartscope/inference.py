"""Image-only inference adapters and auditable run capture."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import ipaddress
import json
import math
import mimetypes
import os
import platform
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from . import __version__
from .dataset import (
    PROTOCOL_VERSION,
    dataset_input_sha256,
    read_jsonl,
    resolve_dataset_image,
)
from .fileio import write_text_atomically

MODEL_ID = "mlx-community/gemma-4-e4b-it-4bit"
MODEL_REVISION = "475b9088d29754a3379866cf5aeb6b41acd313c2"
PROMPT_VERSION = "chartscope-json-v1"
PROMPT_INSTRUCTIONS = (
    "Return only valid JSON with this shape: "
    '{"answers":[{"id":"...","answer":"or number","confidence":0.0,"abstain":false}]}. '
    "Confidence must be a number from 0 to 1. Do not add commentary."
)
MAGNITUDE_API_URL = "http://127.0.0.1:10100/inference/v1/chat/completions"
LOCAL_VLM_API_URL = "http://127.0.0.1:8000/v1/chat/completions"
LOCAL_MODEL_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
LOCAL_VLM_MAX_RESPONSE_BYTES = LOCAL_MODEL_MAX_RESPONSE_BYTES


def _prepare_run_output(output_dir: str | Path) -> Path:
    """Create a run directory and reject symlinked or non-file destinations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("run output path must be a real directory")
    for name in ("predictions.jsonl", "run.json"):
        target = out / name
        if target.is_symlink():
            raise ValueError(f"run output file must not be a symlink: {name}")
        if target.exists() and not target.is_file():
            raise ValueError(f"run output path must be a regular file: {name}")
    return out


def _write_run_outputs(out: Path, predictions: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    predictions_text = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in predictions
    )
    metadata_text = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    write_text_atomically(out / "predictions.jsonl", predictions_text)
    write_text_atomically(out / "run.json", metadata_text)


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


class MagnitudeBackend:
    """Send image-only requests to a local Magnitude OpenAI-compatible server."""

    name = "magnitude-local-openai-compatible"

    def __init__(self, model_id: str | None = None) -> None:
        import os

        self.model_id = model_id or os.environ.get("CHARTSCOPE_MAGNITUDE_MODEL", "").strip()
        if not self.model_id:
            raise RuntimeError(
                "Set CHARTSCOPE_MAGNITUDE_MODEL to an exact model ID from "
                "http://127.0.0.1:10100/inference/v1/models"
            )

    def generate(self, image_path: Path | None, questions: list[dict[str, str]]) -> str:
        text = _prompt(questions, image_present=image_path is not None)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if image_path is not None:
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            })
        payload = json.dumps({
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 512,
            "temperature": 0,
            "stream": False,
        }).encode("utf-8")
        request = urllib.request.Request(
            MAGNITUDE_API_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener = urllib.request.build_opener(_LocalOnlyRedirectHandler())
            with opener.open(request, timeout=180) as response:
                raw = response.read(LOCAL_MODEL_MAX_RESPONSE_BYTES + 1)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Cannot reach the local Magnitude server at 127.0.0.1:10100. "
                "Start Magnitude and confirm the selected model is available."
            ) from exc
        if len(raw) > LOCAL_MODEL_MAX_RESPONSE_BYTES:
            raise RuntimeError("Magnitude server response exceeds the 8 MiB limit")
        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Magnitude returned invalid JSON") from exc
        try:
            message = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Magnitude returned an invalid chat-completion response") from exc
        if isinstance(message, str):
            return message
        if isinstance(message, list):
            text_parts = [
                part["text"]
                for part in message
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if text_parts:
                return "\n".join(text_parts)
        raise RuntimeError("Magnitude returned no text content")


class LocalVlmBackend:
    """Send chart images to a loopback-only OpenAI-compatible VLM server."""

    name = "local-openai-compatible-vlm"

    def __init__(
        self,
        model_id: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_id = model_id or os.environ.get("CHARTSCOPE_LOCAL_VLM_MODEL", "").strip()
        if not self.model_id:
            raise RuntimeError("Set CHARTSCOPE_LOCAL_VLM_MODEL to an exact local model ID")
        configured_url = api_url or os.environ.get("CHARTSCOPE_LOCAL_VLM_URL", LOCAL_VLM_API_URL)
        self.api_url = _validate_local_vlm_url(configured_url)
        configured_key = api_key
        if configured_key is None:
            configured_key = os.environ.get("CHARTSCOPE_LOCAL_VLM_API_KEY")
        self.api_key = configured_key.strip() if configured_key else None
        if self.api_key and any(character in self.api_key for character in "\r\n"):
            raise RuntimeError("CHARTSCOPE_LOCAL_VLM_API_KEY must not contain line breaks")

    def generate(self, image_path: Path | None, questions: list[dict[str, str]]) -> str:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": _prompt(questions, image_present=image_path is not None)}
        ]
        if image_path is not None:
            image_mime, _ = mimetypes.guess_type(image_path.name)
            if image_mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
                raise RuntimeError("Local VLM input image must be PNG, JPEG, WEBP, or GIF")
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_mime};base64,{encoded}"},
                }
            )
        payload = json.dumps(
            {
                "model": self.model_id,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 512,
                "temperature": 0,
                "stream": False,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.api_url, data=payload, headers=headers, method="POST"
        )
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _LocalOnlyRedirectHandler()
            )
            with opener.open(request, timeout=180) as response:
                raw = response.read(LOCAL_VLM_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Local VLM server returned HTTP {exc.code}; check its model and API key settings."
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                "Cannot reach the configured local VLM server. Start the server and confirm its loopback URL."
            ) from exc
        if len(raw) > LOCAL_VLM_MAX_RESPONSE_BYTES:
            raise RuntimeError("Local VLM server response exceeds the 8 MiB limit")
        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Local VLM server returned invalid JSON") from exc
        try:
            message = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Local VLM server returned an invalid chat-completion response") from exc
        if isinstance(message, str):
            return message
        if isinstance(message, list):
            text_parts = [
                part["text"]
                for part in message
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if text_parts:
                return "\n".join(text_parts)
        raise RuntimeError("Local VLM server returned no supported text content")


def _validate_local_vlm_url(value: str) -> str:
    """Accept only a plain HTTP chat-completions URL on an explicit loopback host."""
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("CHARTSCOPE_LOCAL_VLM_URL must be a local chat-completions URL")
    url = value.strip()
    try:
        parts = urllib.parse.urlsplit(url)
        hostname = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise RuntimeError("CHARTSCOPE_LOCAL_VLM_URL is malformed") from exc
    if (
        parts.scheme != "http"
        or hostname is None
        or parts.username is not None
        or parts.password is not None
        or "?" in url
        or "#" in url
        or parts.path != "/v1/chat/completions"
    ):
        raise RuntimeError(
            "CHARTSCOPE_LOCAL_VLM_URL must use HTTP, /v1/chat/completions, and no credentials, query, or fragment"
        )
    if port is not None and not 1 <= port <= 65_535:
        raise RuntimeError("CHARTSCOPE_LOCAL_VLM_URL port must be from 1 to 65535")
    normalized_host = hostname.lower()
    if normalized_host != "localhost":
        try:
            loopback = ipaddress.ip_address(normalized_host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise RuntimeError(
                "CHARTSCOPE_LOCAL_VLM_URL host must be localhost or a loopback IP address"
            )
    return url


class _LocalOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not allow a local inference server to redirect image data elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _make_backend(name: str) -> Backend:
    if name == "fixture":
        return FixtureBackend()
    if name == "mlx":
        return MlxGemmaBackend()
    if name == "magnitude":
        return MagnitudeBackend()
    if name == "local-vlm":
        return LocalVlmBackend()
    raise ValueError(f"Unknown backend: {name}")


def _latency_percentile(values: list[float], quantile: float) -> float | None:
    """Return a deterministic nearest-rank latency percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def _one_prediction(
    backend: Backend,
    root: Path,
    row: dict[str, Any],
    control: str,
    wrong_images: dict[str, str],
    submitted_at: float | None = None,
) -> dict[str, Any]:
    start = time.perf_counter() if submitted_at is None else submitted_at
    image = None
    if control == "image":
        image = resolve_dataset_image(root, row["image"])
    elif control == "wrong_image":
        image = resolve_dataset_image(root, wrong_images[row["example_id"]])
    try:
        raw = backend.generate(image, row["questions"])
        error = None
    except Exception as exc:  # noqa: BLE001 - Keep backend failures in the evaluation denominator.
        raw = ""
        error = f"{type(exc).__name__}: {exc}"
        for private_path in (str(root.resolve()), str(getattr(backend, "local_path", ""))):
            if private_path and private_path != ".":
                error = error.replace(private_path, "<local-path>")
    return {
        "example_id": row["example_id"],
        "control": control,
        "presented_image": str(image.relative_to(root)) if image is not None else None,
        "raw_response": raw,
        "latency_seconds": time.perf_counter() - start,
        "error": error,
        "prompt_sha256": hashlib.sha256(
            _prompt(row["questions"], image_present=control != "question_only").encode()
        ).hexdigest(),
    }


def _run_prediction_batch(
    backend: Backend,
    root: Path,
    rows: list[dict[str, Any]],
    control: str,
    wrong_images: dict[str, str],
    concurrency: int,
) -> list[dict[str, Any]]:
    if concurrency == 1 or len(rows) < 2:
        return [
            _one_prediction(
                backend, root, row, control, wrong_images, time.perf_counter()
            )
            for row in rows
        ]
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                _one_prediction,
                backend,
                root,
                row,
                control,
                wrong_images,
                time.perf_counter(),
            )
            for row in rows
        ]
        # Future results are read in input order. Completion order cannot reorder reports.
        return [future.result() for future in futures]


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
    concurrency: int = 1,
    warmup_requests: int = 0,
) -> dict[str, Any]:
    """Run one condition and preserve raw responses and provenance."""
    if control not in {"image", "question_only", "wrong_image"}:
        raise ValueError(f"Unsupported control: {control}")
    if type(concurrency) is not int or not 1 <= concurrency <= 16:
        raise ValueError("concurrency must be an integer from 1 to 16")
    if type(warmup_requests) is not int or not 0 <= warmup_requests <= 64:
        raise ValueError("warmup_requests must be an integer from 0 to 64")
    if backend_name != "local-vlm" and (concurrency != 1 or warmup_requests != 0):
        raise ValueError("concurrency and warmup_requests are only available with the local-vlm backend")
    if split == "answerability" and control != "image":
        raise ValueError("Answerability runs require the original image control")
    if split == "robustness" and control != "image":
        raise ValueError("Image-quality stress runs require the paired image inputs")
    # Image resolution returns canonical absolute paths, so keep the dataset root
    # canonical too. This also makes relative paths from the documented CLI work.
    root = Path(dataset_dir).resolve(strict=True)
    input_digest = dataset_input_sha256(root, split)
    out = _prepare_run_output(output_dir)
    all_rows = read_jsonl(root / "inputs" / f"{split}.jsonl")
    if per_cell is not None and per_cell < 1:
        raise ValueError("per_cell must be at least 1")
    if per_cell is None:
        rows = all_rows
    else:
        cells: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for row in all_rows:
            cell = (row["chart_family"], row["style_preset"])
            if split == "robustness":
                cell += (row["stress_condition"],)
            cells.setdefault(cell, []).append(row)
        rows = [
            row
            for cell_rows in cells.values()
            for row in sorted(cell_rows, key=lambda item: item["source_seed"])[:per_cell]
        ]
        rows.sort(key=lambda row: row["example_id"])
    backend = _make_backend(backend_name)
    wrong_images = _mismatched_images(all_rows) if control == "wrong_image" else {}
    if warmup_requests and not rows:
        raise ValueError("warmup_requests requires at least one selected example")
    warmup_rows = [rows[index % len(rows)] for index in range(warmup_requests)]
    warmup_predictions = _run_prediction_batch(
        backend, root, warmup_rows, control, wrong_images, concurrency
    )
    warmup_error_count = sum(item["error"] is not None for item in warmup_predictions)
    measured_start = time.perf_counter()
    predictions = _run_prediction_batch(
        backend, root, rows, control, wrong_images, concurrency
    )
    wall_clock_seconds = time.perf_counter() - measured_start
    latencies = [item["latency_seconds"] for item in predictions]
    metadata: dict[str, Any] = {
        "chartscope_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "backend": backend.name,
        "control": control,
        "split": split,
        "dataset_input_sha256": input_digest,
        "model_id": MODEL_ID if backend_name == "mlx" else getattr(backend, "model_id", None),
        "model_revision": MODEL_REVISION if backend_name == "mlx" else None,
        "inference_endpoint": (
            MAGNITUDE_API_URL
            if backend_name == "magnitude"
            else getattr(backend, "api_url", None)
            if backend_name == "local-vlm"
            else None
        ),
        "prompt_version": PROMPT_VERSION if backend_name in {"mlx", "magnitude", "local-vlm"} else None,
        "prompt_template_sha256": hashlib.sha256(
            (PROMPT_VERSION + PROMPT_INSTRUCTIONS).encode()
        ).hexdigest() if backend_name in {"mlx", "magnitude", "local-vlm"} else None,
        "decode": (
            {"max_tokens": 512, "temperature": 0.0, "top_p": 1.0}
            if backend_name == "mlx"
            else {"max_tokens": 512, "temperature": 0.0}
            if backend_name in {"magnitude", "local-vlm"}
            else None
        ),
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
        "requested_concurrency": concurrency if backend_name == "local-vlm" else None,
        "warmup_request_count": warmup_requests if backend_name == "local-vlm" else None,
        "warmup_error_count": warmup_error_count if backend_name == "local-vlm" else None,
        "measured_request_count": len(predictions) if backend_name == "local-vlm" else None,
        "measured_wall_clock_seconds": (
            round(wall_clock_seconds, 6) if backend_name == "local-vlm" else None
        ),
        "request_throughput_per_second": (
            round(len(predictions) / wall_clock_seconds, 6)
            if backend_name == "local-vlm" and wall_clock_seconds > 0
            else None
        ),
        "request_latency_p50_seconds": (
            _latency_percentile(latencies, 0.50) if backend_name == "local-vlm" else None
        ),
        "request_latency_p95_seconds": (
            _latency_percentile(latencies, 0.95) if backend_name == "local-vlm" else None
        ),
        "fixture_backend_is_not_model_evidence": backend_name == "fixture",
    }
    _write_run_outputs(out, predictions, metadata)
    return metadata


def run_oracle(dataset_dir: str | Path, output_dir: str | Path, split: str = "eval") -> dict[str, Any]:
    """Write a source-data upper bound, explicitly outside image-only inference."""
    root = Path(dataset_dir).resolve(strict=True)
    input_digest = dataset_input_sha256(root, split)
    out = _prepare_run_output(output_dir)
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
    metadata = {
        "chartscope_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "backend": "source-data-oracle-upper-bound",
        "control": "upper_bound_with_source_data_access",
        "split": split,
        "dataset_input_sha256": input_digest,
        "model_id": None,
        "model_revision": None,
        "example_count": len(labels),
        "warning": "Not a model result and not comparable to image-only inference; reads gold/source data.",
        "fixture_backend_is_not_model_evidence": True,
    }
    _write_run_outputs(out, predictions, metadata)
    return metadata

