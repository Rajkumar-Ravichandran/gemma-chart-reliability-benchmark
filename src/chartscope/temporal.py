"""Offline frame-replay evaluation for chart state changes over time."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

from . import __version__
from .dataset import (
    NUMERIC_TOLERANCE_ABS,
    NUMERIC_TOLERANCE_REL,
    read_jsonl,
    resolve_dataset_image,
)
from .fileio import write_text_atomically
from .inference import (
    MODEL_ID,
    MODEL_REVISION,
    PROMPT_INSTRUCTIONS,
    PROMPT_VERSION,
    _make_backend,
    _prepare_run_output,
    _write_run_outputs,
)
from .render import render_chart
from .scoring import _answer_map, _is_correct, _numeric

TEMPORAL_PROTOCOL_VERSION = "chartscope-temporal-1.0"
FRAME_INTERVAL_MS = 500
_FRAME_QUESTION = {
    "id": "current_value",
    "text": "What numeric value is plotted for category B in this chart frame?",
}
_SCENARIOS = {
    "step-up": (12, 12, 23, 23),
    "step-down": (26, 26, 13, 13),
    "unchanged": (18, 18, 18, 18),
}


def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        for row in rows
    )


def temporal_dataset_sha256(dataset_dir: str | Path) -> str:
    """Hash the protocol, manifests, and every frame used by a replay."""
    root = Path(dataset_dir).resolve(strict=True)
    inputs, _gold = validate_temporal_dataset(root)
    relative_paths = {"inputs.jsonl", "gold.jsonl", "protocol.json"}
    relative_paths.update(
        frame["image"] for clip in inputs for frame in clip["frames"]
    )
    digest = hashlib.sha256()
    for relative_path in sorted(relative_paths):
        path = root / relative_path
        digest.update(relative_path.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def generate_temporal_dataset(output_dir: str | Path) -> dict[str, Any]:
    """Create deterministic frame-replay inputs and separate per-frame gold labels."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("temporal dataset path must be a real directory")

    inputs: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    frame_count = 0
    for clip_id, values in _SCENARIOS.items():
        frames: list[dict[str, Any]] = []
        frame_values: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        image_dir = root / "frames" / clip_id
        image_dir.mkdir(parents=True, exist_ok=True)
        for frame_index, value in enumerate(values):
            timestamp_ms = frame_index * FRAME_INTERVAL_MS
            relative_image = Path("frames") / clip_id / f"frame-{frame_index:03d}.png"
            image_path = root / relative_image
            if image_path.is_symlink():
                raise ValueError(f"temporal frame must not be a symlink: {relative_image}")
            render_chart(
                {
                    "chart_family": "bar",
                    "style_family": "eval_reference",
                    "labels": ["A", "B", "C"],
                    "values": [12, value, 30],
                    "axis_max": 30,
                },
                image_path,
            )
            frames.append(
                {"frame_index": frame_index, "timestamp_ms": timestamp_ms, "image": relative_image.as_posix()}
            )
            frame_values.append(
                {"frame_index": frame_index, "timestamp_ms": timestamp_ms, "value": value}
            )
            if frame_index and value != values[frame_index - 1]:
                previous = values[frame_index - 1]
                events.append(
                    {
                        "event_id": f"{clip_id}-event-{frame_index:03d}",
                        "frame_index": frame_index,
                        "timestamp_ms": timestamp_ms,
                        "from": previous,
                        "to": value,
                        "direction": "increase" if value > previous else "decrease",
                    }
                )
            frame_count += 1
        inputs.append(
            {"clip_id": clip_id, "question": _FRAME_QUESTION, "frames": frames}
        )
        gold.append({"clip_id": clip_id, "frame_values": frame_values, "events": events})

    write_text_atomically(root / "inputs.jsonl", _jsonl_text(inputs))
    write_text_atomically(root / "gold.jsonl", _jsonl_text(gold))
    metadata = {
        "protocol_version": TEMPORAL_PROTOCOL_VERSION,
        "frame_interval_ms": FRAME_INTERVAL_MS,
        "clip_count": len(inputs),
        "frame_count": frame_count,
        "clips": list(_SCENARIOS),
        "gold_is_separate_from_inputs": True,
        "native_video_perception_is_not_measured": True,
    }
    write_text_atomically(root / "protocol.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    validate_temporal_dataset(root)
    return metadata


def validate_temporal_dataset(dataset_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate frame order, image boundaries, gold alignment, and event labels."""
    root = Path(dataset_dir).resolve(strict=True)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or protocol.get("protocol_version") != TEMPORAL_PROTOCOL_VERSION:
        raise ValueError("temporal dataset uses an unsupported protocol")
    inputs = read_jsonl(root / "inputs.jsonl")
    gold = read_jsonl(root / "gold.jsonl")
    if any(not isinstance(row, dict) for row in inputs + gold):
        raise ValueError("temporal input and gold files must contain JSON objects")
    input_ids = [row.get("clip_id") for row in inputs]
    gold_ids = [row.get("clip_id") for row in gold]
    if any(not isinstance(clip_id, str) or not clip_id for clip_id in input_ids + gold_ids):
        raise ValueError("temporal clip IDs must be non-empty strings")
    if len(input_ids) != len(inputs) or len(input_ids) != len(set(input_ids)):
        raise ValueError("temporal inputs must have unique clip IDs")
    if len(gold_ids) != len(gold) or len(gold_ids) != len(set(gold_ids)):
        raise ValueError("temporal gold must have unique clip IDs")
    if set(input_ids) != set(gold_ids):
        raise ValueError("temporal input/gold clip IDs differ")
    gold_by_id = {row["clip_id"]: row for row in gold}

    for clip in inputs:
        clip_id = clip["clip_id"]
        if set(clip) != {"clip_id", "question", "frames"}:
            raise ValueError(f"temporal input {clip_id!r} has unexpected fields")
        question = clip["question"]
        if not isinstance(question, dict) or set(question) != {"id", "text"}:
            raise ValueError(f"temporal input {clip_id!r} has an invalid question")
        if (
            question["id"] != _FRAME_QUESTION["id"]
            or not isinstance(question["text"], str)
            or not question["text"].strip()
        ):
            raise ValueError(f"temporal input {clip_id!r} has an invalid question")
        frames = clip["frames"]
        label = gold_by_id[clip_id]
        if not isinstance(frames, list) or len(frames) < 2:
            raise ValueError(f"temporal input {clip_id!r} must have at least two frames")
        if not isinstance(label, dict) or set(label) != {"clip_id", "frame_values", "events"}:
            raise ValueError(f"temporal gold {clip_id!r} has unexpected fields")
        frame_values = label["frame_values"]
        if not isinstance(frame_values, list) or len(frame_values) != len(frames):
            raise ValueError(f"temporal gold frame count differs for {clip_id!r}")

        prior_timestamp = -1
        expected_events: list[dict[str, Any]] = []
        prior_value: float | None = None
        for index, (frame, state) in enumerate(zip(frames, frame_values, strict=True)):
            if not isinstance(frame, dict) or set(frame) != {"frame_index", "timestamp_ms", "image"}:
                raise ValueError(f"temporal frame {clip_id!r}/{index} has unexpected fields")
            if not isinstance(state, dict) or set(state) != {"frame_index", "timestamp_ms", "value"}:
                raise ValueError(f"temporal state {clip_id!r}/{index} has unexpected fields")
            frame_index = frame["frame_index"]
            timestamp = frame["timestamp_ms"]
            value = state["value"]
            if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index != index:
                raise ValueError(f"temporal frame indices must be consecutive for {clip_id!r}")
            gold_index = state["frame_index"]
            gold_timestamp = state["timestamp_ms"]
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, int)
                or timestamp < 0
                or timestamp <= prior_timestamp
                or isinstance(gold_index, bool)
                or not isinstance(gold_index, int)
                or gold_index != frame_index
                or isinstance(gold_timestamp, bool)
                or not isinstance(gold_timestamp, int)
                or gold_timestamp != timestamp
            ):
                raise ValueError(f"temporal timestamps or gold alignment are invalid for {clip_id!r}")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or _numeric(value) is None
            ):
                raise ValueError(f"temporal gold value is invalid for {clip_id!r}/{index}")
            image = frame["image"]
            if not isinstance(image, str):
                raise ValueError(f"temporal image path is invalid for {clip_id!r}/{index}")
            candidate = root / image
            if candidate.is_symlink():
                raise ValueError(f"temporal image must not be a symlink: {image}")
            resolve_dataset_image(root, image)
            if prior_value is not None and value != prior_value:
                expected_events.append(
                    {
                        "event_id": f"{clip_id}-event-{index:03d}",
                        "frame_index": index,
                        "timestamp_ms": timestamp,
                        "from": prior_value,
                        "to": value,
                        "direction": "increase" if value > prior_value else "decrease",
                    }
                )
            prior_timestamp = timestamp
            prior_value = float(value)

        if label["events"] != expected_events:
            raise ValueError(f"temporal event labels do not match frame states for {clip_id!r}")
    return inputs, gold


def _frame_answer(raw_response: str) -> tuple[float | None, bool]:
    if not isinstance(raw_response, str):
        return None, False
    answers = _answer_map(raw_response)
    if answers is None or set(answers) != {_FRAME_QUESTION["id"]}:
        return None, False
    item = answers[_FRAME_QUESTION["id"]]
    if not isinstance(item.get("abstain"), bool):
        return None, False
    if item["abstain"]:
        return None, True
    return _numeric(item.get("answer")), True


def run_temporal(
    dataset_dir: str | Path,
    output_dir: str | Path,
    backend_name: str = "fixture",
) -> dict[str, Any]:
    """Replay every frame through one existing local image backend."""
    root = Path(dataset_dir).resolve(strict=True)
    inputs, _gold = validate_temporal_dataset(root)
    out = _prepare_run_output(output_dir)
    backend = _make_backend(backend_name)
    predictions: list[dict[str, Any]] = []
    for clip in inputs:
        for frame in clip["frames"]:
            frame_id = f"{clip['clip_id']}:{frame['frame_index']}"
            image_path = resolve_dataset_image(root, frame["image"])
            start = time.perf_counter()
            try:
                raw = backend.generate(image_path, [clip["question"]])
                error = None
            except Exception as exc:  # noqa: BLE001 - preserve per-frame model failures in the run
                raw = ""
                error = type(exc).__name__
            predictions.append(
                {
                    "frame_id": frame_id,
                    "clip_id": clip["clip_id"],
                    "frame_index": frame["frame_index"],
                    "timestamp_ms": frame["timestamp_ms"],
                    "raw_response": raw,
                    "latency_seconds": time.perf_counter() - start,
                    "error": error,
                    "prompt_sha256": hashlib.sha256(
                        (PROMPT_VERSION + "\n" + clip["question"]["id"] + ": " + clip["question"]["text"]).encode()
                    ).hexdigest(),
                }
            )
    metadata = {
        "chartscope_version": __version__,
        "protocol_version": TEMPORAL_PROTOCOL_VERSION,
        "backend": backend.name,
        "backend_requested": backend_name,
        "model_id": MODEL_ID if backend_name == "mlx" else getattr(backend, "model_id", None),
        "model_revision": MODEL_REVISION if backend_name == "mlx" else None,
        "inference_endpoint": getattr(backend, "api_url", None),
        "prompt_version": PROMPT_VERSION,
        "prompt_template_sha256": hashlib.sha256(
            (PROMPT_VERSION + PROMPT_INSTRUCTIONS + "\n" + _FRAME_QUESTION["text"]).encode()
        ).hexdigest(),
        "clip_count": len(inputs),
        "frame_count": len(predictions),
        "temporal_dataset_sha256": temporal_dataset_sha256(root),
        "evaluated_clip_ids": [clip["clip_id"] for clip in inputs],
        "fixture_backend_is_not_model_evidence": backend_name == "fixture",
        "native_video_perception_is_not_measured": True,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device_architecture": platform.machine(),
    }
    _write_run_outputs(out, predictions, metadata)
    return metadata


def score_temporal(dataset_dir: str | Path, run_dir: str | Path) -> dict[str, Any]:
    """Score frame states, event transitions, stale answers, and update delays."""
    root = Path(dataset_dir).resolve(strict=True)
    run_root = Path(run_dir).resolve(strict=True)
    inputs, gold = validate_temporal_dataset(root)
    run_metadata = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    if not isinstance(run_metadata, dict):
        raise ValueError("temporal run metadata must be a JSON object")
    if run_metadata.get("protocol_version") != TEMPORAL_PROTOCOL_VERSION:
        raise ValueError("run uses an unsupported temporal protocol")
    if run_metadata.get("temporal_dataset_sha256") != temporal_dataset_sha256(root):
        raise ValueError("temporal run was produced from a different dataset")
    predictions = read_jsonl(run_root / "predictions.jsonl")
    by_frame: dict[str, dict[str, Any]] = {}
    for item in predictions:
        if not isinstance(item, dict) or not isinstance(item.get("frame_id"), str):
            raise ValueError("temporal predictions contain an invalid frame record")
        if item["frame_id"] in by_frame:
            raise ValueError(f"duplicate temporal prediction for {item['frame_id']!r}")
        by_frame[item["frame_id"]] = item

    expected_frame_ids = {
        f"{clip['clip_id']}:{frame['frame_index']}"
        for clip in inputs
        for frame in clip["frames"]
    }
    if set(by_frame) - expected_frame_ids:
        raise ValueError("temporal predictions contain unknown frame IDs")

    gold_by_clip = {item["clip_id"]: item for item in gold}
    per_clip: list[dict[str, Any]] = []
    total_frames = correct_frames = parsed_frames = 0
    all_events: list[dict[str, Any]] = []
    predicted_transition_count = 0
    false_transition_count = 0
    stale_count = 0
    delay_values: list[int] = []

    for clip in inputs:
        clip_id = clip["clip_id"]
        label = gold_by_clip[clip_id]
        states = label["frame_values"]
        frame_scores: list[dict[str, Any]] = []
        predicted_values: list[float | None] = []
        for frame, expected in zip(clip["frames"], states, strict=True):
            frame_id = f"{clip_id}:{frame['frame_index']}"
            record = by_frame.get(frame_id, {})
            if record:
                record_index = record.get("frame_index")
                record_timestamp = record.get("timestamp_ms")
                if (
                    record.get("clip_id") != clip_id
                    or isinstance(record_index, bool)
                    or not isinstance(record_index, int)
                    or record_index != frame["frame_index"]
                    or isinstance(record_timestamp, bool)
                    or not isinstance(record_timestamp, int)
                    or record_timestamp != frame["timestamp_ms"]
                ):
                    raise ValueError(f"temporal prediction metadata differs for {frame_id!r}")
                latency = record.get("latency_seconds")
                if latency is not None and (
                    isinstance(latency, bool)
                    or not isinstance(latency, (int, float))
                    or not math.isfinite(latency)
                    or latency < 0
                ):
                    raise ValueError(f"temporal prediction latency is invalid for {frame_id!r}")
            predicted, parsed = _frame_answer(record.get("raw_response", ""))
            expected_value = float(expected["value"])
            correct = parsed and predicted is not None and _is_correct(
                predicted, {"answer": expected_value, "answer_type": "numeric"}
            )[0]
            frame_scores.append(
                {
                    "frame_index": frame["frame_index"],
                    "timestamp_ms": frame["timestamp_ms"],
                    "expected_value": expected_value,
                    "predicted_value": predicted,
                    "parsed": parsed,
                    "correct": correct,
                    "latency_seconds": record.get("latency_seconds"),
                }
            )
            predicted_values.append(predicted)
            total_frames += 1
            parsed_frames += int(parsed)
            correct_frames += int(correct)

        predicted_transitions = []
        for index in range(1, len(predicted_values)):
            previous = predicted_values[index - 1]
            current = predicted_values[index]
            if previous is not None and current is not None:
                tolerance = max(NUMERIC_TOLERANCE_ABS, NUMERIC_TOLERANCE_REL * abs(previous))
                if abs(current - previous) > tolerance:
                    predicted_transitions.append(index)
        predicted_transition_count += len(predicted_transitions)

        events = label["events"]
        matched_transition_indices: set[int] = set()
        clip_events = []
        for event_index, event in enumerate(events):
            start_index = event["frame_index"]
            end_index = events[event_index + 1]["frame_index"] if event_index + 1 < len(events) else len(states)
            candidates = [
                transition
                for transition in predicted_transitions
                if start_index <= transition < end_index and transition not in matched_transition_indices
            ]
            detected_at = candidates[0] if candidates else None
            if detected_at is not None:
                matched_transition_indices.add(detected_at)
            first_correct = next(
                (score for score in frame_scores[start_index:] if score["correct"]), None
            )
            update_delay = (
                first_correct["timestamp_ms"] - event["timestamp_ms"] if first_correct else None
            )
            if update_delay is not None:
                delay_values.append(update_delay)
            previous_value = states[start_index - 1]["value"]
            stale = _is_correct(
                predicted_values[start_index] if predicted_values[start_index] is not None else None,
                {"answer": previous_value, "answer_type": "numeric"},
            )[0]
            stale_count += int(stale)
            clip_events.append(
                {
                    "event_id": event["event_id"],
                    "frame_index": start_index,
                    "timestamp_ms": event["timestamp_ms"],
                    "direction": event["direction"],
                    "detected": detected_at is not None,
                    "detected_frame_index": detected_at,
                    "correct_update": first_correct is not None,
                    "update_delay_ms": update_delay,
                    "stale_previous_value": stale,
                }
            )
        false_transitions = [index for index in predicted_transitions if index not in matched_transition_indices]
        false_transition_count += len(false_transitions)
        all_events.extend(clip_events)
        per_clip.append(
            {
                "clip_id": clip_id,
                "frame_count": len(frame_scores),
                "frame_accuracy": sum(item["correct"] for item in frame_scores) / len(frame_scores),
                "parse_rate": sum(item["parsed"] for item in frame_scores) / len(frame_scores),
                "gold_event_count": len(events),
                "predicted_transition_count": len(predicted_transitions),
                "false_transition_count": len(false_transitions),
                "events": clip_events,
                "frames": frame_scores,
            }
        )

    true_positives = sum(event["detected"] for event in all_events)
    precision = true_positives / predicted_transition_count if predicted_transition_count else None
    recall = true_positives / len(all_events) if all_events else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else (0.0 if precision == 0 or recall == 0 else None)
    )
    return {
        "protocol_version": TEMPORAL_PROTOCOL_VERSION,
        "run": run_metadata,
        "scope": "ordered frame replay through an image backend; native video perception is not measured",
        "overall": {
            "clip_count": len(inputs),
            "frame_count": total_frames,
            "frame_accuracy": correct_frames / total_frames if total_frames else None,
            "parse_rate": parsed_frames / total_frames if total_frames else None,
            "gold_event_count": len(all_events),
            "predicted_transition_count": predicted_transition_count,
            "event_precision": precision,
            "event_recall": recall,
            "event_f1": f1,
            "false_transition_count": false_transition_count,
            "stale_previous_value_rate": stale_count / len(all_events) if all_events else None,
            "correct_update_rate": sum(event["correct_update"] for event in all_events) / len(all_events) if all_events else None,
            "mean_update_delay_ms": sum(delay_values) / len(delay_values) if delay_values else None,
            "updated_event_count": len(delay_values),
        },
        "clips": per_clip,
    }


def write_temporal_report(scored: dict[str, Any], output_dir: str | Path) -> Path:
    """Write a compact JSON and Markdown temporal evaluation report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError("temporal report output path must be a real directory")
    for name in ("report.json", "report.md"):
        target = out / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"temporal report output must be a regular file: {name}")
    summary = scored["overall"]
    lines = [
            "# ChartScope temporal frame-replay report",
            "",
            f"- Backend: `{scored['run']['backend']}`",
            f"- Clips / frames: {summary['clip_count']} / {summary['frame_count']}",
            f"- Frame accuracy: {_fmt(summary['frame_accuracy'])}",
            f"- Event precision / recall / F1: {_fmt(summary['event_precision'])} / {_fmt(summary['event_recall'])} / {_fmt(summary['event_f1'])}",
            f"- False transitions: {summary['false_transition_count']}",
            f"- Stale previous-value rate: {_fmt(summary['stale_previous_value_rate'])}",
            f"- Correct update rate: {_fmt(summary['correct_update_rate'])}",
            f"- Mean update delay: {_fmt(summary['mean_update_delay_ms'])} ms (n={summary['updated_event_count']})",
            "",
        "## Per-clip results",
        "",
        "| Clip | Frames | Frame accuracy | Gold events | Predicted transitions | False transitions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for clip in scored["clips"]:
        clip_id = _markdown_table_cell(str(clip["clip_id"]))
        lines.append(
            f"| {clip_id} | {clip['frame_count']} | {_fmt(clip['frame_accuracy'])} | "
            f"{clip['gold_event_count']} | {clip['predicted_transition_count']} | "
            f"{clip['false_transition_count']} |"
        )
    lines.extend(
        [
            "",
            "> This report measures sequential frame replay through an image backend. It does not measure native video perception or full-duplex live sessions.",
        ]
    )
    if scored["run"].get("fixture_backend_is_not_model_evidence"):
        lines.append("> Fixture-backend output checks the pipeline only and is not model evidence.")
    lines.append("")
    markdown = "\n".join(lines)
    write_text_atomically(out / "report.json", json.dumps(scored, indent=2, sort_keys=True) + "\n")
    write_text_atomically(out / "report.md", markdown)
    return out / "report.md"


def _fmt(value: float | None) -> str:
    return "not available" if value is None else f"{value:.3f}"


def _markdown_table_cell(value: str) -> str:
    """Encode untrusted identifiers so they cannot change Markdown table shape."""
    return (
        value.replace("&", "&amp;")
        .replace("|", "&#124;")
        .replace("`", "&#96;")
        .replace("\r", "&#10;")
        .replace("\n", "&#10;")
    )
