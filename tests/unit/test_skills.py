"""`npx skills add hybroai/a2a-adapter` must offer only the public skill."""

from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / ".claude/skills"


def frontmatter(skill: Path) -> str:
    return skill.read_text("utf-8").split("\n---\n")[0] + "\n"


def test_only_the_public_skill_is_installable():
    installable = [
        skill.parent.name
        for skill in SKILLS.glob("*/SKILL.md")
        if "\nmetadata:\n  internal: true\n" not in frontmatter(skill)
    ]

    assert installable == ["a2a-adapter"]
