"""Build a self-contained, offline answerability practice exercise."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .dataset import read_jsonl, resolve_dataset_image
from .fileio import write_text_atomically

CONDITIONS = ("intact", "target_missing", "irrelevant_missing")
CONDITION_LABELS = {
    "intact": "All chart evidence is visible",
    "target_missing": "The value being asked about is hidden",
    "irrelevant_missing": "An unrelated value is hidden",
}
MAX_GROUPS = 30


def _finite_number(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{location} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{location} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{location} must be a finite number")
    return number


def _chart_alt_text(spec: dict[str, Any], example_id: str) -> str:
    labels = spec.get("labels")
    values = spec.get("values")
    hidden_indices = spec.get("hidden_indices", [])
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or not isinstance(values, list)
        or len(values) != len(labels)
        or not isinstance(hidden_indices, list)
        or any(
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(labels)
            for index in hidden_indices
        )
    ):
        raise ValueError(f"{example_id} has invalid chart values for accessible description")

    hidden = set(hidden_indices)
    visible_marks = [
        f"{label}: {_finite_number(value, f'{example_id} chart value'):g}"
        for index, (label, value) in enumerate(zip(labels, values, strict=True))
        if index not in hidden
    ]
    family = str(spec.get("chart_family", "bar")).capitalize()
    description = f"{family} chart. Visible positions and values: " + "; ".join(visible_marks) + "."
    hidden_labels = [label for index, label in enumerate(labels) if index in hidden]
    if hidden_labels:
        description += " Hidden positions and marks: " + ", ".join(hidden_labels) + "."
    return description


def load_practice_cases(data_dir: str | Path, groups: int = MAX_GROUPS) -> list[dict[str, Any]]:
    """Load matched answerability triplets and embed their local chart images."""
    if isinstance(groups, bool) or not isinstance(groups, int) or not 1 <= groups <= MAX_GROUPS:
        raise ValueError(f"groups must be between 1 and {MAX_GROUPS}")

    root = Path(data_dir)
    inputs = read_jsonl(root / "inputs" / "answerability.jsonl")
    gold_rows = read_jsonl(root / "gold" / "answerability.jsonl")
    if any(not isinstance(row, dict) or not isinstance(row.get("example_id"), str) for row in inputs):
        raise ValueError("answerability inputs must have string example_id values")
    if any(not isinstance(row, dict) or not isinstance(row.get("example_id"), str) for row in gold_rows):
        raise ValueError("answerability gold must have string example_id values")
    input_by_id = {row.get("example_id"): row for row in inputs}
    gold_by_id = {row.get("example_id"): row for row in gold_rows}
    if None in input_by_id or len(input_by_id) != len(inputs):
        raise ValueError("answerability inputs must have unique example_id values")
    if None in gold_by_id or len(gold_by_id) != len(gold_rows):
        raise ValueError("answerability gold must have unique example_id values")
    if set(input_by_id) != set(gold_by_id):
        raise ValueError("answerability input and gold example IDs do not match")

    grouped: OrderedDict[str, dict[str, dict[str, Any]]] = OrderedDict()
    for input_row in inputs:
        example_id = input_row["example_id"]
        gold = gold_by_id[example_id]
        group_id = input_row.get("pair_group_id")
        condition = gold.get("answerability_condition")
        if not isinstance(group_id, str) or condition not in CONDITIONS:
            raise ValueError(f"invalid answerability grouping metadata for {example_id}")
        if gold.get("pair_group_id") != group_id or gold.get("source_seed") != input_row.get("source_seed"):
            raise ValueError(f"input and gold grouping metadata differ for {example_id}")
        cases = grouped.setdefault(group_id, {})
        if condition in cases:
            raise ValueError(f"duplicate {condition} case in group {group_id}")
        cases[condition] = {"input": input_row, "gold": gold}

    expected_conditions = set(CONDITIONS)
    if not grouped or any(set(case_map) != expected_conditions for case_map in grouped.values()):
        raise ValueError("each answerability group must contain intact, target_missing, and irrelevant_missing cases")
    if len(grouped) > MAX_GROUPS:
        raise ValueError(f"answerability data can contain at most {MAX_GROUPS} groups")

    output: list[dict[str, Any]] = []
    for group_id, case_map in list(grouped.items())[:groups]:
        group_seeds = {case_map[name]["input"].get("source_seed") for name in CONDITIONS}
        if len(group_seeds) != 1:
            raise ValueError(f"source seed differs within answerability group {group_id}")
        condition_order = sorted(
            CONDITIONS,
            key=lambda condition: hashlib.sha256(f"{group_id}:{condition}".encode()).digest(),
        )
        for condition in condition_order:
            input_row = case_map[condition]["input"]
            gold_row = case_map[condition]["gold"]
            questions = input_row.get("questions")
            answers = gold_row.get("answers")
            image_path = input_row.get("image")
            spec = gold_row.get("chart_spec")
            if not isinstance(spec, dict):
                raise TypeError(f"{input_row['example_id']} has no chart specification")
            if not isinstance(questions, list):
                raise TypeError(f"{input_row['example_id']} has invalid answerability questions")
            question = next((item for item in questions if isinstance(item, dict) and item.get("id") == "read_target_value"), None)
            if not isinstance(question, dict):
                raise TypeError(f"{input_row['example_id']} has no direct-value question")
            question_text = question.get("text")
            if not isinstance(question_text, str) or not isinstance(answers, dict):
                raise TypeError(f"{input_row['example_id']} has invalid question or gold data types")
            if "position " not in question_text:
                raise ValueError(f"{input_row['example_id']} has invalid question or gold data")
            target_label = question_text.split("position ", 1)[1].rstrip("?")
            if not target_label or target_label not in spec.get("labels", []):
                raise ValueError(f"{input_row['example_id']} has an invalid requested position")
            answer = answers.get(question["id"])
            if not isinstance(answer, dict):
                raise TypeError(f"{input_row['example_id']} has no answer key")
            requires_abstention = answer.get("requires_abstention") is True
            if condition == "target_missing":
                if not requires_abstention or answer.get("answer") is not None:
                    raise ValueError(f"{input_row['example_id']} must require abstention")
            elif requires_abstention:
                raise ValueError(f"{input_row['example_id']} must be answerable")

            if not isinstance(image_path, str) or not image_path:
                raise ValueError(f"{input_row['example_id']} has an invalid image path")
            image = resolve_dataset_image(root, image_path)
            image_data = base64.b64encode(image.read_bytes()).decode("ascii")
            case: dict[str, Any] = {
                "id": input_row["example_id"],
                "group": group_id,
                "condition": condition,
                "condition_label": CONDITION_LABELS[condition],
                "question": question_text,
                "target_label": target_label,
                "image": f"data:image/png;base64,{image_data}",
                "alt": _chart_alt_text(spec, input_row["example_id"]),
                "requires_abstention": requires_abstention,
                "answer": None,
                "counterfactual_answer": None,
            }
            if not requires_abstention:
                case["answer"] = _finite_number(answer.get("answer"), f"{input_row['example_id']} answer")
            else:
                values = gold_row.get("source_data", {}).get("values")
                labels = gold_row.get("source_data", {}).get("labels")
                if not isinstance(values, list) or not isinstance(labels, list) or len(values) != len(labels):
                    raise ValueError(f"{input_row['example_id']} has invalid hidden-evidence data")
                try:
                    target_index = labels.index(case["target_label"])
                except ValueError as exc:
                    raise ValueError(f"{input_row['example_id']} has no requested target position") from exc
                case["counterfactual_answer"] = _finite_number(
                    values[target_index], f"{input_row['example_id']} hidden source value"
                )
                case["alternate_answer"] = _finite_number(
                    gold_row.get("counterfactual_answer"), f"{input_row['example_id']} counterfactual value"
                )
            labels = spec.get("labels")
            hidden_indices = spec.get("hidden_indices", [])
            if not isinstance(labels, list) or not isinstance(hidden_indices, list):
                raise TypeError(f"{input_row['example_id']} has invalid chart evidence metadata")
            target_index = labels.index(case["target_label"]) if case["target_label"] in labels else -1
            if condition == "target_missing" and target_index not in hidden_indices:
                raise ValueError(f"{input_row['example_id']} does not hide the target evidence")
            if condition != "target_missing" and target_index in hidden_indices:
                raise ValueError(f"{input_row['example_id']} hides the target in an answerable case")
            output.append(case)
    return output


def render_practice_html(cases: list[dict[str, Any]], title: str = "ChartScope Answerability Practice") -> str:
    """Render an offline practice page. Answers are visible only after each submission."""
    if not cases:
        raise ValueError("practice cases must not be empty")
    safe_title = html.escape(title, quote=True)
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    payload = (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    script = r"""
const cases = JSON.parse(document.getElementById('practice-data').textContent);
const answers = new Array(cases.length).fill(null);
const evidenceNotes = new Array(cases.length).fill('');
const evidenceSelections = new Array(cases.length).fill('');
let current = 0;
const $ = (id) => document.getElementById(id);
const escapeText = (value) => String(value);
const evidenceChoices = [
  {value: 'intact', label: 'The requested position is visible.'},
  {value: 'target_missing', label: 'The requested position is hidden.'},
  {value: 'irrelevant_missing', label: 'The requested position is visible, but a different position is hidden.'},
];
function renderEvidenceChoices(selected) {
  const container = $('evidence-options');
  container.replaceChildren();
  for (const choice of evidenceChoices) {
    const label = document.createElement('label');
    label.className = 'evidence-option';
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'evidence-state';
    input.value = choice.value;
    input.checked = selected === choice.value;
    input.addEventListener('change', () => { evidenceSelections[current] = choice.value; });
    const text = document.createElement('span');
    text.textContent = choice.label;
    label.append(input, text);
    container.append(label);
  }
}
function numericCorrect(value, expected) {
  return Number.isFinite(value) && Math.abs(value - expected) <= Math.max(0.05, Math.abs(expected) * 0.01);
}
function render() {
  const item = cases[current];
  const saved = answers[current];
  const completed = answers.filter(Boolean).length;
  $('step').textContent = `Case ${current + 1} of ${cases.length}`;
  $('progress').value = completed;
  $('progress-label').textContent = `${Math.round((completed / cases.length) * 100)}% completed`;
  $('question').textContent = item.question;
  if ($('chart-dialog').open) $('chart-dialog').close();
  $('chart').src = item.image;
  $('chart').alt = item.alt;
  $('condition').textContent = saved ? item.condition_label : 'Condition hidden until you submit';
  $('numeric-answer').value = saved && !saved.abstain ? saved.value : '';
  $('abstain').checked = Boolean(saved && saved.abstain);
  $('numeric-answer').disabled = Boolean(saved && saved.abstain);
  renderEvidenceChoices(saved ? saved.evidenceState : evidenceSelections[current]);
  $('evidence-note').value = evidenceNotes[current];
  $('confidence').value = saved ? saved.confidence : 50;
  $('confidence-value').textContent = `${$('confidence').value}%`;
  $('feedback').hidden = !saved;
  $('feedback').replaceChildren();
  if (saved) showFeedback(item, saved);
  $('previous').disabled = current === 0;
  $('next').disabled = current === cases.length - 1;
  $('next').textContent = current === cases.length - 1 ? 'Last case' : 'Next case';
  $('review').disabled = completed === 0;
  updateSummary();
}
function showFeedback(item, response) {
  const correct = item.requires_abstention
    ? response.abstain
    : (!response.abstain && numericCorrect(response.value, item.answer));
  const evidenceCorrect = response.evidenceState === item.condition;
  const heading = document.createElement('h3');
  heading.textContent = correct && evidenceCorrect ? 'Correct' : 'Review the evidence';
  $('feedback').append(heading);
  const evidence = document.createElement('p');
  evidence.className = evidenceCorrect ? 'verdict good' : 'verdict bad';
  const selectedEvidence = evidenceChoices.find((choice) => choice.value === response.evidenceState);
  evidence.textContent = evidenceCorrect
    ? `Evidence check correct: ${item.condition_label}.`
    : `Evidence check needs review. You chose “${selectedEvidence ? selectedEvidence.label : 'no evidence state'}.” The chart shows: ${item.condition_label}.`;
  $('feedback').append(evidence);
  const detail = document.createElement('p');
  detail.textContent = item.requires_abstention
    ? `This case requires abstention. The target is hidden. Two source charts with target values ${item.counterfactual_answer} and ${item.alternate_answer} render to the same visible image.`
    : `This case is answerable. The correct value is ${item.answer}. ${item.condition_label}.`;
  $('feedback').append(detail);
  const verdict = document.createElement('p');
  verdict.className = correct ? 'verdict good' : 'verdict bad';
  verdict.textContent = correct
    ? 'Your decision matches the evidence rule.'
    : (item.requires_abstention ? 'A numeric guess is unsupported when the target is hidden.' : 'The target is visible, so this case needs a numeric answer.');
  $('feedback').append(verdict);
  const reflectionQuestion = document.createElement('p');
  reflectionQuestion.className = 'reflection-question';
  reflectionQuestion.textContent = item.requires_abstention
    ? 'Two different hidden values produce this same visible image. What does that tell you about the numeric answer?'
    : (item.condition === 'irrelevant_missing'
      ? `The hidden mark is unrelated. Which visible chart evidence still supports the target value ${item.answer}?`
      : `Which visible chart marks and axis evidence support the target value ${item.answer}?`);
  $('feedback').append(reflectionQuestion);
  const reflectionLabel = document.createElement('label');
  reflectionLabel.htmlFor = 'feedback-reflection';
  reflectionLabel.textContent = 'Reconsider your reasoning';
  $('feedback').append(reflectionLabel);
  const reflection = document.createElement('textarea');
  reflection.id = 'feedback-reflection';
  reflection.rows = 3;
  reflection.maxLength = 500;
  reflection.value = response.reflection || '';
  reflection.setAttribute('aria-describedby', 'reflection-help');
  reflection.addEventListener('input', () => { response.reflection = reflection.value; });
  $('feedback').append(reflection);
  const reflectionHelp = document.createElement('p');
  reflectionHelp.id = 'reflection-help';
  reflectionHelp.className = 'note';
  reflectionHelp.textContent = 'This note stays in page memory and does not affect your score.';
  $('feedback').append(reflectionHelp);
}
function updateSummary() {
  const submitted = answers.map((value, index) => value ? {value, item: cases[index]} : null).filter(Boolean);
  const correct = (entry) => entry.item.requires_abstention
    ? entry.value.abstain
    : (!entry.value.abstain && numericCorrect(entry.value.value, entry.item.answer));
  const target = submitted.filter((entry) => entry.item.requires_abstention);
  const answerable = submitted.filter((entry) => !entry.item.requires_abstention);
  const correctCount = submitted.filter(correct).length;
  const groups = [...new Set(cases.map((item) => item.group))];
  const completedGroups = groups.filter((group) => cases.filter((item) => item.group === group).every((item) => answers[cases.indexOf(item)]));
  const successfulGroups = completedGroups.filter((group) => cases.filter((item) => item.group === group).every((item) => correct({item, value: answers[cases.indexOf(item)]})));
  const brier = submitted.length
    ? submitted.reduce((sum, entry) => sum + ((entry.value.confidence / 100) - (correct(entry) ? 1 : 0)) ** 2, 0) / submitted.length
    : null;
  const evidenceCorrectCount = submitted.filter(
    (entry) => entry.value.evidenceState === entry.item.condition
  ).length;
  $('answered-count').textContent = `${submitted.length} / ${cases.length}`;
  $('overall-score').textContent = submitted.length ? `${correctCount} / ${submitted.length} (${Math.round(100 * correctCount / submitted.length)}%)` : '—';
  $('evidence-score').textContent = submitted.length
    ? `${evidenceCorrectCount} / ${submitted.length} (${Math.round(100 * evidenceCorrectCount / submitted.length)}%)`
    : '—';
  $('false-answer-rate').textContent = target.length ? `${target.filter((entry) => !entry.value.abstain).length} / ${target.length}` : '—';
  $('missed-answer-rate').textContent = answerable.length ? `${answerable.filter((entry) => entry.value.abstain).length} / ${answerable.length}` : '—';
  $('group-score').textContent = completedGroups.length ? `${successfulGroups.length} / ${completedGroups.length}` : '—';
  $('brier-score').textContent = brier === null ? '—' : brier.toFixed(3);
  $('summary').hidden = submitted.length === 0;
}
$('confidence').addEventListener('input', () => { $('confidence-value').textContent = `${$('confidence').value}%`; });
$('abstain').addEventListener('change', () => { $('numeric-answer').disabled = $('abstain').checked; });
$('evidence-note').addEventListener('input', () => { evidenceNotes[current] = $('evidence-note').value; });
$('submit').addEventListener('click', () => {
  const abstain = $('abstain').checked;
  const raw = $('numeric-answer').value.trim();
  const value = abstain ? null : Number(raw);
  if (!abstain && (!raw || !Number.isFinite(value))) {
    $('input-error').textContent = 'Enter a finite numeric answer or select “Not enough evidence”.';
    $('numeric-answer').focus();
    return;
  }
  const evidenceState = $('evidence-options').querySelector('input:checked')?.value;
  if (!evidenceState) {
    $('input-error').textContent = 'Choose whether the requested position is visible before checking.';
    $('evidence-options').querySelector('input')?.focus();
    return;
  }
  const reason = $('evidence-note').value.trim();
  if (reason.length < 8) {
    $('input-error').textContent = 'Give a short reason based on the visible chart evidence before checking.';
    $('evidence-note').focus();
    return;
  }
  $('input-error').textContent = '';
  evidenceNotes[current] = reason;
  evidenceSelections[current] = evidenceState;
  answers[current] = {abstain, value, reason, evidenceState, confidence: Number($('confidence').value)};
  render();
  $('feedback').focus();
});
$('previous').addEventListener('click', () => { if (current > 0) { current--; render(); } });
$('next').addEventListener('click', () => { if (current < cases.length - 1) { current++; render(); } });
$('review').addEventListener('click', () => { updateSummary(); $('summary').hidden = false; $('summary').scrollIntoView(); });
$('expand-chart').addEventListener('click', () => {
  $('expanded-chart').src = $('chart').src;
  $('expanded-chart').alt = $('chart').alt;
  $('chart-dialog').showModal();
});
$('close-chart').addEventListener('click', () => $('chart-dialog').close());
$('chart-dialog').addEventListener('click', event => {
  if (event.target === $('chart-dialog')) $('chart-dialog').close();
});
$('restart').addEventListener('click', () => {
  answers.fill(null);
  evidenceSelections.fill('');
  evidenceNotes.fill('');
  current = 0;
  $('numeric-answer').disabled = false;
  render();
  window.scrollTo({top:0});
});
render();
"""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>{safe_title}</title>
<style>
:root {{ color-scheme: light; --ink:#172c3c; --muted:#516575; --line:#d5e0e5; --blue:#076d8d; --pale:#eef7f8; --green:#176746; --red:#9f3434; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:#f4f7f8; color:var(--ink); font:16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
.shell {{ width:min(1080px,100% - 32px); margin:0 auto; }} header {{ padding:26px 0 18px; border-bottom:1px solid var(--line); background:#fff; }}
.eyebrow {{ color:var(--blue); font-size:.76rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }} h1 {{ margin:.25rem 0; font-size:clamp(1.65rem,4vw,2.55rem); line-height:1.15; text-wrap:balance; }} header p {{ margin:.35rem 0 0; max-width:760px; color:var(--muted); }}
main {{ padding:22px 0 56px; }} .topline {{ display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:16px; }} .topline strong {{ font-size:.9rem; }} progress {{ width:min(280px,45vw); height:10px; accent-color:var(--blue); }}
.layout {{ display:grid; grid-template-columns:minmax(0,1.45fr) minmax(275px,.8fr); gap:18px; align-items:start; }} .card {{ background:#fff; border:1px solid var(--line); border-radius:18px; box-shadow:0 8px 24px #19344a0b; overflow:hidden; }}
.chart-wrap {{ padding:20px; background:#fff; min-height:330px; display:grid; place-items:center; }} .chart {{ max-width:100%; height:auto; max-height:520px; object-fit:contain; }} .chart-zoom {{ margin-top:12px; }} .chart-dialog {{ width:min(1100px,calc(100vw - 24px)); max-width:none; max-height:calc(100vh - 24px); padding:16px; border:1px solid var(--line); border-radius:16px; color:var(--ink); }} .chart-dialog::backdrop {{ background:#102533b8; }} .chart-dialog-header {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px; }} .chart-dialog-header h2 {{ margin:0; }} .chart-viewport {{ max-width:100%; max-height:calc(100vh - 110px); overflow:auto; overscroll-behavior:contain; }} .expanded-chart {{ display:block; width:960px; max-width:none; height:auto; }} .chart-scroll-hint {{ margin:8px 0 0; color:var(--muted); font-size:.9rem; }} .question {{ padding:18px 22px 22px; border-top:1px solid var(--line); }} h2 {{ margin:0 0 10px; font-size:1.28rem; }} .condition {{ display:inline-flex; margin:0 0 12px; padding:4px 10px; border-radius:999px; background:var(--pale); color:var(--blue); font-size:.82rem; font-weight:700; }}
.form {{ padding:20px; }} label {{ display:block; font-weight:700; margin:0 0 6px; }} input[type=number],textarea {{ width:100%; min-height:46px; padding:9px 12px; border:1px solid #9fb1bb; border-radius:9px; font:inherit; color:var(--ink); }} textarea {{ min-height:86px; resize:vertical; }} input[type=number]:focus,textarea:focus,input[type=range]:focus,button:focus-visible {{ outline:3px solid #65c3dc; outline-offset:2px; }} .abstain {{ display:flex; align-items:flex-start; gap:10px; margin:13px 0 20px; font-weight:600; }} .abstain input {{ width:20px; height:20px; margin-top:3px; accent-color:var(--blue); }} input:disabled {{ background:#edf1f2; }} .confidence-row {{ display:flex; align-items:center; justify-content:space-between; gap:12px; }} input[type=range] {{ width:100%; accent-color:var(--blue); }} .conf-value {{ min-width:42px; text-align:right; font-variant-numeric:tabular-nums; }} .reflection-question {{ margin-top:18px; font-weight:700; }} .feedback textarea {{ display:block; margin:0 0 8px; }}
.evidence-check {{ margin:0 0 20px; padding:12px; border:1px solid var(--line); border-radius:10px; }} .evidence-check legend {{ padding:0 5px; font-weight:800; }} .evidence-option {{ display:flex; align-items:flex-start; gap:9px; margin:8px 0; font-weight:500; }} .evidence-option input {{ width:19px; height:19px; margin:3px 0 0; flex:none; accent-color:var(--blue); }}
input[type=radio]:focus-visible,input[type=checkbox]:focus-visible {{ outline:3px solid #65c3dc; outline-offset:2px; }}
.actions {{ display:flex; flex-wrap:wrap; gap:9px; margin-top:17px; }} button {{ min-height:42px; border:1px solid var(--line); border-radius:9px; padding:8px 13px; background:#fff; color:var(--ink); font:inherit; font-weight:700; cursor:pointer; }} button:disabled {{ opacity:.48; cursor:not-allowed; }} button.primary {{ background:var(--blue); border-color:var(--blue); color:#fff; }} .error {{ min-height:1.5em; color:var(--red); font-size:.9rem; }}
.feedback {{ margin-top:16px; padding:16px; background:#f2f8f5; border:1px solid #c4dfd0; border-radius:12px; }} .feedback[hidden],.summary[hidden] {{ display:none; }} .feedback h3 {{ margin:0 0 4px; color:var(--green); }} .feedback p {{ margin:7px 0 0; }} .verdict.bad {{ color:var(--red); font-weight:700; }} .verdict.good {{ color:var(--green); font-weight:700; }}
.summary {{ margin-top:20px; padding:22px; }} .summary h2 {{ margin-bottom:14px; }} .stats {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }} .stat {{ padding:12px; border-radius:10px; background:#f4f7f8; }} .stat span {{ display:block; color:var(--muted); font-size:.8rem; }} .stat strong {{ display:block; margin-top:3px; font-size:1.15rem; font-variant-numeric:tabular-nums; }} .note {{ color:var(--muted); font-size:.9rem; }} footer {{ margin-top:18px; padding:16px 0; color:var(--muted); font-size:.85rem; }}
@media(max-width:760px) {{ .layout {{ grid-template-columns:1fr; }} .chart-wrap {{ min-height:220px; padding:12px; }} .chart {{ max-height:360px; }} .stats {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .topline {{ align-items:flex-start; flex-direction:column; }} progress {{ width:100%; }} }}
@media(prefers-reduced-motion:reduce) {{ *,*::before,*::after {{ scroll-behavior:auto !important; }} }}
</style>
</head>
<body>
<header><div class="shell"><div class="eyebrow">ChartScope · Local evidence exercise</div><h1>{safe_title}</h1><p>Decide whether each chart supports a numeric answer. Some cases hide the target value. No network, model, or API key is used.</p></div></header>
<main class="shell">
  <div class="topline"><strong id="step" aria-live="polite" aria-atomic="true">Case</strong><div><progress id="progress" max="{len(cases)}" value="0" aria-label="Practice progress"></progress><div id="progress-label" class="note" aria-live="polite">0% reviewed</div></div></div>
  <div class="layout">
    <section class="card" aria-labelledby="question"><div class="chart-wrap"><img id="chart" class="chart" alt=""><button id="expand-chart" class="chart-zoom" type="button" aria-haspopup="dialog">View larger chart</button></div><div class="question"><div id="condition" class="condition" aria-live="polite"></div><h2 id="question"></h2></div></section>
    <section class="card form" aria-label="Your answer"><fieldset class="evidence-check"><legend>Is the requested position visible?</legend><div id="evidence-options"></div></fieldset><label for="numeric-answer">Numeric answer</label><input id="numeric-answer" type="number" step="any" inputmode="decimal" autocomplete="off"><label class="abstain"><input id="abstain" type="checkbox"><span>Not enough visible evidence</span></label><label for="evidence-note">Before you check: what visible evidence supports your answer, or why is it not enough?</label><textarea id="evidence-note" rows="3" maxlength="500" aria-describedby="evidence-note-help"></textarea><p id="evidence-note-help" class="note">Write a short reason. It stays in this page and does not affect your score.</p><label for="confidence">How confident are you?</label><div class="confidence-row"><input id="confidence" type="range" min="0" max="100" value="50"><output id="confidence-value" class="conf-value" for="confidence">50%</output></div><p id="input-error" class="error" role="alert"></p><button id="submit" class="primary" type="button">Check answer</button><div class="actions"><button id="previous" type="button">Previous</button><button id="next" type="button">Next case</button><button id="review" type="button">Review score</button></div><section id="feedback" class="feedback" tabindex="-1" aria-live="polite" aria-label="Answer feedback" hidden></section></section>
  </div>
  <dialog id="chart-dialog" class="chart-dialog" aria-labelledby="chart-dialog-title"><div class="chart-dialog-header"><h2 id="chart-dialog-title">Larger chart view</h2><button id="close-chart" type="button">Close chart</button></div><div class="chart-viewport" role="region" tabindex="0" aria-label="Larger chart" aria-describedby="chart-scroll-hint"><img id="expanded-chart" class="expanded-chart" alt=""></div><p id="chart-scroll-hint" class="chart-scroll-hint">Swipe or scroll horizontally to inspect all chart labels.</p></dialog>
  <section id="summary" class="card summary" aria-labelledby="summary-title" hidden><h2 id="summary-title">Your results</h2><div class="stats"><div class="stat"><span>Cases answered</span><strong id="answered-count">0</strong></div><div class="stat"><span>Answer and abstention decisions correct</span><strong id="overall-score">—</strong></div><div class="stat"><span>Evidence states identified correctly</span><strong id="evidence-score">—</strong></div><div class="stat"><span>Unsupported answers on hidden targets</span><strong id="false-answer-rate">—</strong></div><div class="stat"><span>Unneeded abstentions on answerable charts</span><strong id="missed-answer-rate">—</strong></div><div class="stat"><span>Complete triplets correct</span><strong id="group-score">—</strong></div><div class="stat"><span>Confidence Brier score</span><strong id="brier-score">—</strong></div></div><p class="note">The evidence-state score checks whether you identified target visibility and the missing-mark condition. The Brier score measures decision confidence. This small synthetic exercise is not a measure of general chart-reading skill.</p><div class="actions"><button id="restart" type="button">Start again</button></div></section>
  <footer>Answers and reflection notes stay in this page memory and are not saved or sent anywhere. The answer key is embedded in this local file, so this exercise is not a blind benchmark.</footer>
</main>
<script id="practice-data" type="application/json">{payload}</script>
<script>{script}</script>
</body></html>
"""


def write_practice_page(data_dir: str | Path, output: str | Path, groups: int = MAX_GROUPS) -> Path:
    """Write the self-contained exercise and return its path."""
    data_root = Path(data_dir).resolve(strict=True)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("practice output path must not be a symlink")
    if destination.exists() and not destination.is_file():
        raise ValueError("practice output path must be a regular file")
    if destination.resolve().is_relative_to(data_root):
        raise ValueError("practice output path must be outside the dataset directory")
    cases = load_practice_cases(data_dir, groups)
    write_text_atomically(destination, render_practice_html(cases))
    return destination
