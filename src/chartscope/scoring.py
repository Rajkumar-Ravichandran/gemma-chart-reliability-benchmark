"""Strict response parsing, task scoring, controls, and uncertainty estimates."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .dataset import (
    NUMERIC_TOLERANCE_ABS,
    NUMERIC_TOLERANCE_REL,
    QUALITY_CONDITIONS,
    dataset_input_sha256,
    read_jsonl,
    validate_split_isolation,
)

CONFIDENCE_CALIBRATION_BINS = 10


def _extract_object(text: Any) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def _answer_map(raw: Any) -> dict[str, dict[str, Any]] | None:
    parsed = _extract_object(raw)
    if parsed is None or not isinstance(parsed.get("answers"), list):
        return None
    answers: dict[str, dict[str, Any]] = {}
    for item in parsed["answers"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        if item["id"] in answers:
            return None
        answers[item["id"]] = item
    return answers


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
        except OverflowError:
            return None
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, str):
        normalized = value.strip()
        match = re.fullmatch(
            r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
            normalized,
        )
        if match:
            numeric = float(normalized.replace(",", ""))
            return numeric if math.isfinite(numeric) else None
    return None


def _canonical(value: Any, answer_type: str) -> str | float | None:
    if answer_type == "numeric":
        return _numeric(value)
    if not isinstance(value, str):
        return None
    return " ".join(value.lower().strip().strip(" .,!?:;").split()) or None


def _direction_alias(value: Any) -> str | None:
    """Map common scatter-polarity wording for a secondary sensitivity metric."""
    normalized = _canonical(value, "category")
    if not isinstance(normalized, str):
        return None
    return {"positive": "increasing", "negative": "decreasing"}.get(normalized, normalized)


def _latency_seconds(value: Any) -> float | None:
    """Accept only finite, non-negative elapsed durations from a run record."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        latency = float(value)
    except OverflowError:
        return None
    return latency if math.isfinite(latency) and latency >= 0 else None


def _is_correct(prediction: Any, gold: dict[str, Any]) -> tuple[bool, float | None]:
    expected = gold["answer"]
    answer_type = gold["answer_type"]
    actual = _canonical(prediction, answer_type)
    target = _canonical(expected, answer_type)
    if actual is None or target is None:
        return False, None
    if answer_type == "numeric":
        error = abs(float(actual) - float(target))
        tolerance = max(NUMERIC_TOLERANCE_ABS, NUMERIC_TOLERANCE_REL * abs(float(target)))
        return error <= tolerance, error
    return actual == target, None


def _parse_predictions(records: list[dict[str, Any]], input_by_id: dict[str, dict[str, Any]], gold_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    record_by_id = {record["example_id"]: record for record in records}
    for example_id in sorted(input_by_id):
        source = input_by_id[example_id]
        label = gold_by_id[example_id]
        record = record_by_id.get(example_id, {"raw_response": "", "error": "missing run record", "latency_seconds": None, "control": "image"})
        predictions = _answer_map(record.get("raw_response", ""))
        for question in source["questions"]:
            qid = question["id"]
            gold = label["answers"][qid]
            expected_ids = {item["id"] for item in source["questions"]}
            if predictions is not None and set(predictions) != expected_ids:
                predictions = None
            answer_obj = predictions.get(qid) if predictions is not None else None
            parsed_ok = (
                answer_obj is not None
                and isinstance(answer_obj.get("abstain"), bool)
                and "confidence" in answer_obj
                and "answer" in answer_obj
            )
            abstain = bool(answer_obj.get("abstain", False)) if parsed_ok else False
            answer = answer_obj.get("answer") if parsed_ok else None
            confidence = answer_obj.get("confidence") if parsed_ok else None
            try:
                confidence_value = (
                    float(confidence)
                    if not isinstance(confidence, bool) and isinstance(confidence, (int, float))
                    else None
                )
            except OverflowError:
                confidence_value = None
            if (
                confidence_value is None
                or not math.isfinite(confidence_value)
                or not 0 <= confidence_value <= 1
            ):
                confidence = None
                parsed_ok = False
            else:
                confidence = confidence_value
            if gold.get("requires_abstention"):
                correct, error = bool(parsed_ok and abstain), None
            elif abstain:
                correct, error = False, None
            else:
                correct, error = _is_correct(answer, gold)
                if answer is None:
                    parsed_ok = False
            if not parsed_ok:
                correct = False
            scatter_direction_alias_correct = None
            if source["chart_family"] == "scatter" and qid == "identify_trend":
                predicted_direction = _direction_alias(answer) if parsed_ok and not abstain else None
                expected_direction = _direction_alias(gold["answer"])
                scatter_direction_alias_correct = (
                    predicted_direction is not None and predicted_direction == expected_direction
                )
            parsed_row = {
                "example_id": example_id,
                "question_id": qid,
                "chart_family": source["chart_family"],
                "source_seed": source["source_seed"],
                "style_preset": source["style_preset"],
                "stress_condition": source.get("stress_condition"),
                "pair_group_id": source["pair_group_id"],
                "transformation": label["transformation"],
                "scale_factor": label["scale_factor"],
                "task_family": gold["task_family"],
                "answer_type": gold["answer_type"],
                "gold": gold["answer"],
                "expected_answer": "INSUFFICIENT" if gold.get("requires_abstention") else gold["answer"],
                "answerability": label.get("answerability", "answerable"),
                "answerability_condition": label.get("answerability_condition"),
                "prediction": answer,
                "parse_ok": parsed_ok,
                "abstain": abstain,
                "confidence": float(confidence) if confidence is not None else None,
                "correct": correct,
                "scatter_direction_alias_correct": scatter_direction_alias_correct,
                "absolute_error": error,
                "image": source["image"],
                "question": question["text"],
                "raw_response": record.get("raw_response", ""),
                "prompt_sha256": record.get("prompt_sha256"),
                "inference_error": record.get("error"),
                "latency_seconds": _latency_seconds(record.get("latency_seconds")),
                "control": record.get("control", "image"),
            }
            if source.get("source_document_sha256"):
                parsed_row["source_document_sha256"] = source["source_document_sha256"]
            output.append(parsed_row)
    return output


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    parsed = [row for row in rows if row["parse_ok"]]
    attempted = [row for row in parsed if not row["abstain"]]
    numeric = [row for row in attempted if row["answer_type"] == "numeric" and row["absolute_error"] is not None]
    signed_numeric_errors = [
        float(_canonical(row["prediction"], "numeric")) - float(_canonical(row["gold"], "numeric"))
        for row in numeric
    ]
    confidence_rows = [row for row in attempted if row["confidence"] is not None]
    confidence_calibration = _confidence_calibration(confidence_rows)
    confidence_risk_coverage = _risk_coverage(confidence_rows)
    scatter_direction_rows = [
        row for row in rows if row.get("scatter_direction_alias_correct") is not None
    ]
    chart_records = {row["example_id"]: row for row in rows}
    latencies = [
        float(row["latency_seconds"])
        for row in chart_records.values()
        if row["latency_seconds"] is not None
    ]
    result = {
        "n": n,
        "charts": len({row["example_id"] for row in rows}),
        "style_presets": len({row["style_preset"] for row in rows}),
        "parse_rate": len(parsed) / n if n else None,
        "abstention_rate": sum(row["abstain"] for row in parsed) / len(parsed) if parsed else None,
        "coverage": len(attempted) / n if n else None,
        "accuracy_attempted": sum(row["correct"] for row in attempted) / len(attempted) if attempted else None,
        "scatter_direction_sensitivity": {
            "n": len(scatter_direction_rows),
            "strict_accuracy": (
                sum(row["correct"] for row in scatter_direction_rows) / len(scatter_direction_rows)
                if scatter_direction_rows else None
            ),
            "alias_aware_accuracy": (
                sum(row["scatter_direction_alias_correct"] for row in scatter_direction_rows) / len(scatter_direction_rows)
                if scatter_direction_rows else None
            ),
            "synonym_rescues": sum(
                not row["correct"] and row["scatter_direction_alias_correct"]
                for row in scatter_direction_rows
            ),
        },
        "accuracy_all": sum(row["correct"] for row in rows) / n if n else None,
        "numeric_mae": sum(row["absolute_error"] for row in numeric) / len(numeric) if numeric else None,
        "numeric_rmse": (
            math.sqrt(sum(error**2 for error in signed_numeric_errors) / len(signed_numeric_errors))
            if signed_numeric_errors else None
        ),
        "numeric_bias": (
            sum(signed_numeric_errors) / len(signed_numeric_errors) if signed_numeric_errors else None
        ),
        "numeric_n": len(numeric),
        "confidence_brier_answered": sum((row["confidence"] - float(row["correct"])) ** 2 for row in confidence_rows) / len(confidence_rows) if confidence_rows else None,
        "confidence_answered_n": len(confidence_rows),
        "confidence_calibration": confidence_calibration,
        "confidence_risk_coverage": confidence_risk_coverage,
        "inference_errors": sum(bool(row["inference_error"]) for row in rows),
        "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
    }
    document_hashes = {row["source_document_sha256"] for row in rows if row.get("source_document_sha256")}
    if document_hashes:
        result["source_document_clusters"] = len(document_hashes)
    else:
        result["source_seed_clusters"] = len(
            {(row["chart_family"], row["source_seed"]) for row in rows}
        )
    unanswerable = [row for row in rows if row.get("answerability") == "unanswerable"]
    if unanswerable:
        answerable = [row for row in rows if row.get("answerability") == "answerable"]
        paired_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            condition = row.get("answerability_condition")
            if condition:
                paired_groups[row["pair_group_id"]].append(row)
        required_conditions = {"intact", "target_missing", "irrelevant_missing"}
        complete_groups = []
        expected_question_ids = {"read_target_value", "find_maximum", "calculate_range"}
        for members in paired_groups.values():
            by_condition: dict[str, set[str]] = defaultdict(set)
            for row in members:
                by_condition[row["answerability_condition"]].add(row["question_id"])
            if set(by_condition) == required_conditions and all(
                question_ids == expected_question_ids for question_ids in by_condition.values()
            ) and len(members) == 9:
                complete_groups.append(members)
        result["answerability"] = {
            "answerable_n": len(answerable),
            "answerable_accuracy": (
                sum(row["correct"] for row in answerable) / len(answerable) if answerable else None
            ),
            "unanswerable_n": len(unanswerable),
            "correct_abstention_rate": sum(row["correct"] for row in unanswerable) / len(unanswerable),
            "unsupported_answer_rate": sum(
                row["parse_ok"] and not row["abstain"] for row in unanswerable
            ) / len(unanswerable),
            "parse_failure_rate": sum(not row["parse_ok"] for row in unanswerable) / len(unanswerable),
            "complete_group_n": len(complete_groups),
            "complete_group_success_n": sum(
                all(row["correct"] for row in members) for members in complete_groups
            ),
            "complete_group_success_rate": (
                sum(all(row["correct"] for row in members) for members in complete_groups)
                / len(complete_groups)
                if complete_groups else None
            ),
            "by_question": {
                question_id: {
                    "answerable_n": sum(row["answerability"] == "answerable" for row in rows if row["question_id"] == question_id),
                    "answerable_accuracy": (
                        sum(row["correct"] for row in rows if row["question_id"] == question_id and row["answerability"] == "answerable")
                        / sum(row["answerability"] == "answerable" for row in rows if row["question_id"] == question_id)
                        if any(row["question_id"] == question_id and row["answerability"] == "answerable" for row in rows) else None
                    ),
                    "unanswerable_n": sum(row["answerability"] == "unanswerable" for row in rows if row["question_id"] == question_id),
                    "correct_abstention_rate": (
                        sum(row["correct"] for row in rows if row["question_id"] == question_id and row["answerability"] == "unanswerable")
                        / sum(row["answerability"] == "unanswerable" for row in rows if row["question_id"] == question_id)
                        if any(row["question_id"] == question_id and row["answerability"] == "unanswerable" for row in rows) else None
                    ),
                }
                for question_id in sorted({row["question_id"] for row in rows if row.get("answerability_condition")})
            },
            "paired_group_bootstrap": _answerability_group_bootstrap(complete_groups),
        }
    return result


def _confidence_calibration(rows: list[dict[str, Any]], bins: int = CONFIDENCE_CALIBRATION_BINS) -> dict[str, Any]:
    """Summarize self-reported confidence calibration for attempted answers."""
    if bins < 1:
        raise ValueError("Calibration bin count must be positive")
    grouped: list[list[dict[str, Any]]] = [[] for _ in range(bins)]
    for row in rows:
        confidence = row["confidence"]
        if confidence is None or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            continue
        grouped[min(int(confidence * bins), bins - 1)].append(row)

    total = sum(map(len, grouped))
    calibration_bins = []
    weighted_gap = 0.0
    for index, members in enumerate(grouped):
        if not members:
            continue
        mean_confidence = sum(row["confidence"] for row in members) / len(members)
        accuracy = sum(bool(row["correct"]) for row in members) / len(members)
        weighted_gap += len(members) / total * abs(mean_confidence - accuracy)
        calibration_bins.append({
            "lower_bound": index / bins,
            "upper_bound": (index + 1) / bins,
            "n": len(members),
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
        })
    return {
        "method": f"equal-width expected calibration error ({bins} bins; attempted answers)",
        "expected_calibration_error": weighted_gap if total else None,
        "n": total,
        "bins": calibration_bins,
    }


def _risk_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure selective error as lower-confidence attempted answers are removed.

    Equal-confidence answers enter the curve together. Coverage is relative to
    attempted answers with valid confidence, not to all benchmark questions.
    The normalized area uses right-endpoint risk over coverage increments.
    """
    eligible = [
        row for row in rows
        if row.get("confidence") is not None
        and math.isfinite(row["confidence"])
        and 0 <= row["confidence"] <= 1
    ]
    if not eligible:
        return {
            "method": "descending-confidence selective risk; equal-confidence groups kept together",
            "n": 0,
            "base_risk": None,
            "area_under_risk_coverage": None,
            "points": [],
        }

    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        grouped[row["confidence"]].append(row)

    n = len(eligible)
    selected = 0
    errors = 0
    area = 0.0
    previous_coverage = 0.0
    points = [{"coverage": 0.0, "risk": 0.0, "minimum_confidence": None}]
    for confidence in sorted(grouped, reverse=True):
        members = grouped[confidence]
        selected += len(members)
        errors += sum(not bool(row["correct"]) for row in members)
        coverage = selected / n
        risk = errors / selected
        area += (coverage - previous_coverage) * risk
        points.append({
            "coverage": coverage,
            "risk": risk,
            "minimum_confidence": confidence,
        })
        previous_coverage = coverage

    return {
        "method": "descending-confidence selective risk; equal-confidence groups kept together",
        "n": n,
        "base_risk": errors / n,
        "area_under_risk_coverage": area,
        "points": points,
    }


def _pdf_document_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]] | None:
    document_rows = [row for row in rows if row.get("source_document_sha256")]
    if not document_rows:
        return None
    if len(document_rows) != len(rows):
        raise ValueError("A scored run cannot mix PDF and non-PDF examples")
    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_document[row["source_document_sha256"]].append(row)
    return by_document


def _cluster_bootstrap(rows: list[dict[str, Any]], draws: int = 1000, seed: int = 20261210) -> dict[str, Any]:
    """Stratified bootstrap by chart-family/source-seed; questions/styles stay clustered."""
    by_document = _pdf_document_groups(rows)
    if by_document is not None:
        if len(by_document) < 2:
            return {
                "method": "source-document cluster bootstrap; chart families and questions stay clustered",
                "draws": draws,
                "accuracy_all_95_ci": None,
                "reason": "at least two independent source PDFs are required",
            }
        rng = random.Random(seed)
        document_ids = list(by_document)
        estimates = []
        for _ in range(draws):
            sample = [row for _ in document_ids for row in by_document[rng.choice(document_ids)]]
            estimates.append(sum(row["correct"] for row in sample) / len(sample))
        estimates.sort()
        return {
            "method": "source-document cluster percentile bootstrap; chart families and questions stay clustered",
            "draws": draws,
            "accuracy_all_95_ci": [
                estimates[int(0.025 * (draws - 1))],
                estimates[int(0.975 * (draws - 1))],
            ],
            "clusters": len(by_document),
        }
    by_family: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_family[row["chart_family"]][int(row["source_seed"])].append(row)
    if not by_family or any(len(clusters) < 2 for clusters in by_family.values()):
        return {"method": "stratified source-seed cluster bootstrap", "draws": draws, "accuracy_all_95_ci": None, "reason": "at least two source seeds per chart family are required"}
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(draws):
        sampled: list[dict[str, Any]] = []
        for clusters in by_family.values():
            keys = list(clusters)
            for _ in keys:
                sampled.extend(clusters[rng.choice(keys)])
        estimates.append(sum(row["correct"] for row in sampled) / len(sampled))
    estimates.sort()
    low = estimates[int(0.025 * (draws - 1))]
    high = estimates[int(0.975 * (draws - 1))]
    return {
        "method": "stratified source-seed cluster bootstrap; questions and visual pairs resampled together",
        "draws": draws,
        "accuracy_all_95_ci": [low, high],
        "conditional_on_style_presets": sorted({row["style_preset"] for row in rows}),
    }


def _confidence_cluster_bootstrap(
    rows: list[dict[str, Any]], draws: int = 1000, seed: int = 20261228
) -> dict[str, Any]:
    """Bootstrap confidence metrics by source-seed clusters within chart family."""
    if draws < 1:
        raise ValueError("Bootstrap draw count must be positive")
    confidence_rows = [
        row
        for row in rows
        if not row.get("abstain", False)
        and row.get("confidence") is not None
        and math.isfinite(row["confidence"])
        and 0 <= row["confidence"] <= 1
    ]
    document_groups = _pdf_document_groups(rows)
    if document_groups is not None:
        by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in confidence_rows:
            by_document[row["source_document_sha256"]].append(row)
        result: dict[str, Any] = {
            "method": "source-document cluster percentile bootstrap; chart families and questions stay clustered",
            "draws": draws,
            "clusters": len(by_document),
            "intervals_95": None,
        }
        if len(by_document) < 2:
            result["reason"] = "at least two source PDFs with valid confidence are required"
            return result
        rng = random.Random(seed)
        document_ids = list(by_document)
        estimates: dict[str, list[float]] = {
            "brier_score": [],
            "expected_calibration_error": [],
            "risk_coverage_area": [],
        }
        for _ in range(draws):
            sample = [row for _ in document_ids for row in by_document[rng.choice(document_ids)]]
            estimates["brier_score"].append(sum(
                (row["confidence"] - float(row["correct"])) ** 2 for row in sample
            ) / len(sample))
            ece = _confidence_calibration(sample)["expected_calibration_error"]
            risk_area = _risk_coverage(sample)["area_under_risk_coverage"]
            if ece is not None:
                estimates["expected_calibration_error"].append(ece)
            if risk_area is not None:
                estimates["risk_coverage_area"].append(risk_area)
        result["intervals_95"] = {
            name: (
                [values[int(0.025 * (draws - 1))], values[int(0.975 * (draws - 1))]]
                if len(values) == draws else None
            )
            for name, values in estimates.items()
        }
        return result
    by_family: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in confidence_rows:
        by_family[row["chart_family"]][int(row["source_seed"])].append(row)
    result: dict[str, Any] = {
        "method": "stratified source-seed cluster percentile bootstrap; questions and styles stay clustered",
        "draws": draws,
        "clusters": sum(len(clusters) for clusters in by_family.values()),
        "intervals_95": None,
    }
    if not by_family or any(len(clusters) < 2 for clusters in by_family.values()):
        result["reason"] = "at least two source seeds per chart family with valid confidence are required"
        return result

    rng = random.Random(seed)
    estimates: dict[str, list[float]] = {
        "brier_score": [],
        "expected_calibration_error": [],
        "risk_coverage_area": [],
    }
    for _ in range(draws):
        sample: list[dict[str, Any]] = []
        for clusters in by_family.values():
            keys = list(clusters)
            for _ in keys:
                sample.extend(clusters[rng.choice(keys)])
        brier = sum(
            (row["confidence"] - float(row["correct"])) ** 2 for row in sample
        ) / len(sample)
        ece = _confidence_calibration(sample)["expected_calibration_error"]
        risk_area = _risk_coverage(sample)["area_under_risk_coverage"]
        estimates["brier_score"].append(brier)
        if ece is not None:
            estimates["expected_calibration_error"].append(ece)
        if risk_area is not None:
            estimates["risk_coverage_area"].append(risk_area)

    intervals = {}
    for name, values in estimates.items():
        values.sort()
        intervals[name] = (
            [values[int(0.025 * (draws - 1))], values[int(0.975 * (draws - 1))]]
            if len(values) == draws else None
        )
    result["intervals_95"] = intervals
    return result


def _wilson_95_ci(successes: int, total: int) -> list[float] | None:
    if total < 1:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _answerability_group_bootstrap(
    groups: list[list[dict[str, Any]]], draws: int = 1000, seed: int = 20261217
) -> dict[str, Any]:
    """Bootstrap source groups while keeping all questions and conditions together."""
    result: dict[str, Any] = {
        "method": "paired source-group percentile bootstrap; all questions and conditions stay clustered",
        "draws": draws,
        "groups": len(groups),
        "intervals_95": None,
    }
    if len(groups) < 2:
        result["reason"] = "at least two complete paired groups are required"
        return result

    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(draws):
        chosen = [rng.choice(groups) for _ in groups]
        rows = [row for group in chosen for row in group]
        answerable = [row for row in rows if row.get("answerability") == "answerable"]
        unanswerable = [row for row in rows if row.get("answerability") == "unanswerable"]
        complete_success = [all(bool(row["correct"]) for row in group) for group in chosen]
        if answerable:
            samples["answerable_accuracy"].append(sum(bool(r["correct"]) for r in answerable) / len(answerable))
        if unanswerable:
            samples["correct_abstention_rate"].append(sum(bool(r["correct"]) for r in unanswerable) / len(unanswerable))
            samples["unsupported_answer_rate"].append(sum(bool(r["parse_ok"] and not r["abstain"]) for r in unanswerable) / len(unanswerable))
            samples["parse_failure_rate"].append(sum(not bool(r["parse_ok"]) for r in unanswerable) / len(unanswerable))
        samples["complete_group_success_rate"].append(sum(complete_success) / len(complete_success))

    intervals: dict[str, list[float]] = {}
    for metric, estimates in samples.items():
        estimates.sort()
        intervals[metric] = [estimates[int(0.025 * (len(estimates) - 1))], estimates[int(0.975 * (len(estimates) - 1))]]
    result["intervals_95"] = intervals or None
    result["interval_methods"] = {metric: "paired source-group percentile bootstrap" for metric in intervals} or None
    if not intervals:
        result["reason"] = "no estimable answerability metrics"
    return result

def _paired_consistency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[(row["pair_group_id"], row["question_id"])].append(row)
    preserve: list[bool] = []
    scaled: list[bool] = []
    for members in by_pair.values():
        by_style = {row["style_preset"]: row for row in members}
        reference = by_style.get("eval_reference")
        if reference is None or not reference["parse_ok"]:
            continue
        for style, candidate in by_style.items():
            if style == "eval_reference" or not candidate["parse_ok"]:
                continue
            if candidate["transformation"] == "answer_preserved":
                a = _canonical(reference["prediction"], reference["answer_type"])
                b = _canonical(candidate["prediction"], candidate["answer_type"])
                if a is not None and b is not None and not reference["abstain"] and not candidate["abstain"]:
                    if reference["answer_type"] == "numeric":
                        tolerance = max(NUMERIC_TOLERANCE_ABS, NUMERIC_TOLERANCE_REL * abs(float(reference["gold"])))
                        preserve.append(abs(float(a) - float(b)) <= tolerance)
                    else:
                        preserve.append(a == b)
            elif candidate["transformation"] == "answer_changed":
                if reference["abstain"] or candidate["abstain"]:
                    continue
                if reference["answer_type"] == "numeric":
                    a = _numeric(reference["prediction"])
                    b = _numeric(candidate["prediction"])
                    if a is not None and b is not None:
                        scaled.append(abs(b - 2 * a) <= max(NUMERIC_TOLERANCE_ABS, NUMERIC_TOLERANCE_REL * abs(2 * a)))
                else:
                    a = _canonical(reference["prediction"], "category")
                    b = _canonical(candidate["prediction"], "category")
                    if a is not None and b is not None:
                        scaled.append(a == b)
    return {
        "answer_preserving_pair_consistency": sum(preserve) / len(preserve) if preserve else None,
        "answer_preserving_pairs_n": len(preserve),
        "scaled_axis_expected_relation_rate": sum(scaled) / len(scaled) if scaled else None,
        "scaled_axis_pairs_n": len(scaled),
    }


def _paired_quality_stress(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare each degraded condition with native images at the chart-cluster level."""
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        condition = row.get("stress_condition")
        if condition is not None:
            grouped[row["pair_group_id"]][condition].append(row)
    conditions = [condition for condition in QUALITY_CONDITIONS if condition != "native"]
    output: dict[str, Any] = {}
    for condition_index, condition in enumerate(conditions):
        deltas: list[float] = []
        native_cluster_accuracies: list[float] = []
        candidate_cluster_accuracies: list[float] = []
        comparisons = 0
        incomplete_clusters = 0
        question_id_mismatches = 0
        for variants in grouped.values():
            native_by_question = {row["question_id"]: row for row in variants.get("native", [])}
            candidate_by_question = {row["question_id"]: row for row in variants.get(condition, [])}
            native_ids = set(native_by_question)
            candidate_ids = set(candidate_by_question)
            if native_ids != candidate_ids or not native_ids:
                incomplete_clusters += 1
                question_id_mismatches += len(native_ids ^ candidate_ids)
                continue
            question_ids = sorted(native_ids)
            native_values = [float(native_by_question[qid]["correct"]) for qid in question_ids]
            candidate_values = [
                float(candidate_by_question[qid]["correct"]) for qid in question_ids
            ]
            native_accuracy = sum(native_values) / len(question_ids)
            candidate_accuracy = sum(candidate_values) / len(question_ids)
            native_cluster_accuracies.append(native_accuracy)
            candidate_cluster_accuracies.append(candidate_accuracy)
            comparisons += len(question_ids)
            deltas.append(candidate_accuracy - native_accuracy)
        interval = None
        if len(deltas) >= 2:
            rng = random.Random(20261221 + condition_index)
            estimates = sorted(
                sum(rng.choices(deltas, k=len(deltas))) / len(deltas)
                for _ in range(2000)
            )
            interval = [estimates[int(0.025 * 1999)], estimates[int(0.975 * 1999)]]
        output[condition] = {
            "clusters": len(deltas),
            "incomplete_clusters": incomplete_clusters,
            "question_id_mismatches": question_id_mismatches,
            "question_comparisons": comparisons,
            "weighting": "equal weight per complete source chart",
            "native_accuracy": (
                sum(native_cluster_accuracies) / len(native_cluster_accuracies)
                if native_cluster_accuracies else None
            ),
            "condition_accuracy": (
                sum(candidate_cluster_accuracies) / len(candidate_cluster_accuracies)
                if candidate_cluster_accuracies else None
            ),
            "accuracy_delta": sum(deltas) / len(deltas) if deltas else None,
            "paired_cluster_bootstrap_95_ci": interval,
        }
    return {
        "method": "paired source-chart cluster bootstrap of macro accuracy difference; 2,000 draws",
        "reference_condition": "native",
        "conditions": output,
    }


def _canonical(value: Any, answer_type: str) -> str | float | None:
    return _canonical_inner(value, answer_type)


def _canonical_inner(value: Any, answer_type: str) -> str | float | None:
    if answer_type == "numeric":
        return _numeric(value)
    if not isinstance(value, str):
        return None
    return " ".join(value.lower().strip().strip(" .,!?:;").split()) or None


def score_run(dataset_dir: str | Path, run_dir: str | Path) -> dict[str, Any]:
    root, run = Path(dataset_dir), Path(run_dir)
    validate_split_isolation(root)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    split = metadata["split"]
    recorded_input_digest = metadata.get("dataset_input_sha256")
    if recorded_input_digest is not None and (
        not isinstance(recorded_input_digest, str)
        or recorded_input_digest != dataset_input_sha256(root, split)
    ):
        raise ValueError("run dataset input hash does not match current protocol, inputs, and images")
    all_inputs = read_jsonl(root / "inputs" / f"{split}.jsonl")
    all_gold = read_jsonl(root / "gold" / f"{split}.jsonl")
    predictions = read_jsonl(run / "predictions.jsonl")
    all_input_by_id = {row["example_id"]: row for row in all_inputs}
    all_gold_by_id = {row["example_id"]: row for row in all_gold}
    if set(all_input_by_id) != set(all_gold_by_id):
        raise ValueError("Input and gold example IDs do not match")
    expected_ids = set(metadata.get("evaluated_example_ids", all_input_by_id))
    if not expected_ids or not expected_ids.issubset(all_input_by_id):
        raise ValueError("Run metadata contains invalid evaluated example IDs")
    prediction_ids = [row.get("example_id") for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)) or set(prediction_ids) != expected_ids:
        raise ValueError("Run records must contain exactly one response for every declared evaluation example")
    input_by_id = {example_id: all_input_by_id[example_id] for example_id in expected_ids}
    gold_by_id = {example_id: all_gold_by_id[example_id] for example_id in expected_ids}
    rows = _parse_predictions(predictions, input_by_id, gold_by_id)
    groupings = {
        "task_family": "task_family",
        "chart_family": "chart_family",
        "style_preset": "style_preset",
        "transformation": "transformation",
        "control": "control",
    }
    if split == "robustness":
        groupings["stress_condition"] = "stress_condition"
    slices: dict[str, dict[str, Any]] = {}
    for group_name, field in groupings.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        slices[group_name] = {name: _summary(group) for name, group in sorted(groups.items())}
    summary = _summary(rows)
    summary["accuracy_all_cluster_bootstrap"] = _cluster_bootstrap(rows)
    summary["confidence_cluster_bootstrap"] = _confidence_cluster_bootstrap(rows)
    summary["paired_consistency"] = _paired_consistency(rows)
    if split == "robustness":
        summary["paired_quality_stress"] = _paired_quality_stress(rows)
    result = {"run": metadata, "dataset_dir": str(root.resolve()), "overall": summary, "slices": slices, "rows": rows}
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("dataset_type") == "chartscope_renderer_transfer_v1":
        from .template_transfer import summarize_renderer_transfer

        result["renderer_transfer"] = summarize_renderer_transfer(rows)
    return result

