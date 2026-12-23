"""Prevent accidental commit of local compose output directories."""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_ci_repro_output_not_tracked() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["git", "ls-files", "output/ci-repro"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    tracked = [line for line in proc.stdout.splitlines() if line.strip()]
    assert tracked == [], tracked