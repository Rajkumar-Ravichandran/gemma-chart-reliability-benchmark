"""Compose-built portable must match TraceBench chartscope-gemma-sketch on ship."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "examples" / "abstain" / "chart-rows-sketch.json"
SCRIPT = ROOT / "scripts" / "compose_abstain_discover_stack.py"
TRACEBENCH = ROOT.parent / "TraceBench"
SKETCH = TRACEBENCH / "examples" / "abstain" / "chartscope-gemma-sketch.json"
RUN_ID = "chartscope-gemma-sketch"


def _ship_decision(portable_path: Path) -> str:
    env = {**os.environ, "PYTHONPATH": str(TRACEBENCH / "src")}
    discover = portable_path.parent / "discover.json"
    receipt = portable_path.parent / "ship-receipt.json"
    for cmd in (
        [
            sys.executable,
            "-m",
            "tracebench",
            "abstain-discover-import",
            str(portable_path.resolve()),
            "--json-out",
            str(discover.resolve()),
        ],
        [
            sys.executable,
            "-m",
            "tracebench",
            "discover-ship-gate",
            str(discover.resolve()),
            "--json-out",
            str(receipt.resolve()),
        ],
    ):
        proc = subprocess.run(cmd, check=False, cwd=TRACEBENCH, env=env, capture_output=True, text=True)
        assert proc.returncode in (0, 1), proc.stderr or proc.stdout
    return json.loads(receipt.read_text(encoding="utf-8"))["decision"]


@pytest.mark.skipif(not SKETCH.is_file(), reason="TraceBench chartscope-gemma sketch missing")
def test_compose_rows_match_hub_sketch_hold() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--rows",
                str(ROWS),
                "--run-id",
                RUN_ID,
                "--out-dir",
                str(tmp_path),
                "--tracebench-import",
            ],
            check=False,
            cwd=ROOT,
            env={**os.environ, "TRACEBENCH_ROOT": str(TRACEBENCH)},
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        built = tmp_path / "abstain-portable.json"
        assert _ship_decision(built) == "hold"
        assert _ship_decision(SKETCH) == "hold"
