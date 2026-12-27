"""The project uses local tests and must not define hosted workflows."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_repository_has_no_github_actions_workflows() -> None:
    workflows = ROOT / ".github" / "workflows"
    if workflows.exists():
        assert not list(workflows.glob("*.yml"))
        assert not list(workflows.glob("*.yaml"))
