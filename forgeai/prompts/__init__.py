"""Prompt templates live as plain files next to this module so they are reviewable and versioned.
Placeholders use string.Template syntax: $name / ${name}."""
from __future__ import annotations

from pathlib import Path
from string import Template

_DIR = Path(__file__).parent


def render(name: str, **kw) -> str:
    text = (_DIR / f"{name}.md").read_text(encoding="utf-8")
    return Template(text).safe_substitute(**{k: str(v) for k, v in kw.items()})


def available() -> list[str]:
    return sorted(p.stem for p in _DIR.glob("*.md"))
