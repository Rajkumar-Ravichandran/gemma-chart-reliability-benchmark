"""Dec 2025 portfolio crosswalk strings stay wired in PORTFOLIO_EVALS."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PortfolioEvalsTrendTests(unittest.TestCase):
    def test_agentbus_noca_crosswalk_present(self):
        text = (ROOT / "docs" / "PORTFOLIO_EVALS.md").read_text(encoding="utf-8")
        self.assertIn("AGENTBUS.md", text)
        self.assertIn("NOCA.md", text)
        self.assertIn("agentbus.cost.usd", text)


if __name__ == "__main__":
    unittest.main()