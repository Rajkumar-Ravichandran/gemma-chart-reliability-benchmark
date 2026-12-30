import json
import re
import shutil
from pathlib import Path

import pytest

from chartscope.cli import main
from chartscope.practice import (
    load_practice_cases,
    render_practice_html,
    write_practice_page,
)


def test_answerability_practice_loads_complete_matched_groups(dataset_dir: Path) -> None:
    cases = load_practice_cases(dataset_dir, groups=2)

    assert len(cases) == 6
    by_group: dict[str, list[dict]] = {}
    for case in cases:
        by_group.setdefault(case["group"], []).append(case)
        assert case["image"].startswith("data:image/png;base64,")
    assert len(by_group) == 2
    assert all({case["condition"] for case in members} == {
        "intact", "target_missing", "irrelevant_missing",
    } for members in by_group.values())
    for members in by_group.values():
        hidden = next(case for case in members if case["condition"] == "target_missing")
        assert hidden["requires_abstention"] is True
        assert hidden["answer"] is None
        assert hidden["counterfactual_answer"] != hidden["alternate_answer"]
        assert all(case["requires_abstention"] is False for case in members if case is not hidden)


def test_practice_case_order_varies_by_group(dataset_dir: Path) -> None:
    cases = load_practice_cases(dataset_dir)
    group_orders = [
        tuple(case["condition"] for case in cases[index : index + 3])
        for index in range(0, len(cases), 3)
    ]

    assert len(set(group_orders)) > 1
    assert all(set(order) == {"intact", "target_missing", "irrelevant_missing"} for order in group_orders)


def test_accessible_chart_alt_text_describes_visible_values_without_hidden_target(
    dataset_dir: Path,
) -> None:
    cases = load_practice_cases(dataset_dir)
    hidden = next(case for case in cases if case["condition"] == "target_missing")
    visible = next(case for case in cases if case["condition"] == "intact")

    assert f"Hidden positions and marks: {hidden['target_label']}." in hidden["alt"]
    assert f"{hidden['target_label']}: {hidden['counterfactual_answer']:g}" not in hidden["alt"]
    assert f"{visible['target_label']}: {visible['answer']:g}" in visible["alt"]


def test_practice_loader_accepts_rows_in_any_condition_order(
    dataset_dir: Path, tmp_path: Path
) -> None:
    shuffled_dir = tmp_path / "shuffled-data"
    shutil.copytree(dataset_dir, shuffled_dir)
    for relative_path in (
        "inputs/answerability.jsonl",
        "gold/answerability.jsonl",
    ):
        path = shuffled_dir / relative_path
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")

    expected = load_practice_cases(dataset_dir)
    actual = load_practice_cases(shuffled_dir)

    assert {(case["id"], case["condition"]) for case in actual} == {
        (case["id"], case["condition"]) for case in expected
    }


def test_practice_page_is_offline_accessible_and_deterministic(
    dataset_dir: Path, tmp_path: Path
) -> None:
    first = tmp_path / "first.html"
    second = tmp_path / "second.html"

    assert main([
        "practice-answerability", "--data", str(dataset_dir), "--groups", "1", "--out", str(first),
    ]) == 0
    assert main([
        "practice-answerability", "--data", str(dataset_dir), "--groups", "1", "--out", str(second),
    ]) == 0

    page = first.read_text(encoding="utf-8")
    assert first.read_bytes() == second.read_bytes()
    assert "connect-src 'none'" in page
    assert "Answers and reflection notes stay in this page memory" in page
    template = render_practice_html(load_practice_cases(dataset_dir, groups=1))
    assert 'evidence-check' in template
    assert 'id="evidence-options"' in template
    assert "The requested position is visible." in template
    assert "The requested position is hidden." in template
    assert "The requested position is visible, but a different position is hidden." in template
    assert "response.evidenceState === item.condition" in template
    assert 'id="evidence-score"' in page
    assert "Answer and abstention decisions correct" in page
    assert "Evidence decisions correct" not in page
    assert 'id="evidence-note" rows="3" maxlength="500"' in page
    assert 'aria-describedby="evidence-note-help"' in page
    assert "Give a short reason based on the visible chart evidence before checking." in page
    assert "reason.length < 8" in page
    assert "answers[current] = {abstain, value, reason, evidenceState, confidence:" in page
    assert "evidenceNotes[current] = $('evidence-note').value" in page
    assert "evidenceNotes[current] = reason" in page
    assert "Two different hidden values produce this same visible image." in page
    assert "The hidden mark is unrelated. Which visible chart evidence still supports" in page
    assert "response.reflection = reflection.value" in page
    assert "This note stays in page memory and does not affect your score." in page
    assert 'aria-label="Practice progress"' in page
    assert 'id="step" aria-live="polite" aria-atomic="true"' in page
    assert 'id="expand-chart" class="chart-zoom" type="button" aria-haspopup="dialog"' in page
    assert '<dialog id="chart-dialog" class="chart-dialog" aria-labelledby="chart-dialog-title">' in page
    assert 'id="expanded-chart" class="expanded-chart" alt=""' in page
    assert 'id="chart-scroll-hint" class="chart-scroll-hint">Swipe or scroll horizontally' in page
    assert "$('chart-dialog').showModal()" in page
    assert "$('chart-dialog').close()" in page
    assert "$('review').disabled = completed === 0;" in page
    assert "evidenceNotes.fill('');" in page
    assert "Confidence Brier score" in page
    assert "https://" not in page
    match = re.search(r'<script id="practice-data" type="application/json">(.*?)</script>', page, re.DOTALL)
    assert match is not None
    cases = json.loads(match.group(1))
    assert len(cases) == 3
    assert all(case["image"].startswith("data:image/png;base64,") for case in cases)


def test_practice_page_balances_title_wrapping(dataset_dir: Path) -> None:
    page = render_practice_html(load_practice_cases(dataset_dir, groups=1))

    assert "h1 {" in page
    assert "text-wrap:balance" in page


def test_practice_writer_refuses_symlink_without_changing_target(
    dataset_dir: Path, tmp_path: Path
) -> None:
    target = tmp_path / "private-notes.txt"
    target.write_text("keep this file", encoding="utf-8")
    output = tmp_path / "practice.html"
    output.symlink_to(target)

    with pytest.raises(ValueError, match="must not be a symlink"):
        write_practice_page(dataset_dir, output, groups=1)

    assert target.read_text(encoding="utf-8") == "keep this file"
    assert output.is_symlink()


def test_practice_writer_rejects_directory_destination(dataset_dir: Path, tmp_path: Path) -> None:
    output = tmp_path / "practice.html"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a regular file"):
        write_practice_page(dataset_dir, output, groups=1)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_practice_writer_refuses_to_overwrite_dataset_files(dataset_dir: Path) -> None:
    output = dataset_dir / "inputs" / "answerability.jsonl"
    original = output.read_bytes()

    with pytest.raises(ValueError, match="outside the dataset directory"):
        write_practice_page(dataset_dir, output, groups=1)

    assert output.read_bytes() == original


def test_practice_writer_preserves_existing_file_when_atomic_replace_fails(
    dataset_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chartscope import fileio

    output = tmp_path / "practice.html"
    output.write_text("keep old artifact", encoding="utf-8")

    def fail_replace(*_args: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(fileio.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_practice_page(dataset_dir, output, groups=1)

    assert output.read_text(encoding="utf-8") == "keep old artifact"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["practice.html"]


def test_practice_page_escapes_untrusted_json_and_title() -> None:
    attack = "</script><script>window.injected = true</script>"
    case = {
        "id": attack,
        "group": "g1",
        "condition": "intact",
        "condition_label": attack,
        "question": attack,
        "image": "data:image/png;base64,",
        "alt": attack,
        "requires_abstention": False,
        "answer": 1.0,
        "counterfactual_answer": None,
    }
    page = render_practice_html([case], title=attack)

    assert attack not in page
    assert "\\u003c/script\\u003e" in page
    assert '<title>&lt;/script&gt;' in page


@pytest.mark.parametrize("groups", [0, -1, 31, True])
def test_practice_rejects_invalid_group_count(dataset_dir: Path, groups: int) -> None:
    with pytest.raises(ValueError, match="groups must be between"):
        load_practice_cases(dataset_dir, groups=groups)
