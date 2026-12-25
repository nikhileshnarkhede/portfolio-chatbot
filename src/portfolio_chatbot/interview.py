"""
interview.py - the owner's own answers to interview questions.

They live in `resume.txt` as `<answer name="...">` items. A route can name one,
and it is then given exactly as written.
"""

from __future__ import annotations

import re

from .config import AppConfig
from .ingestion.parser import parse

#: The heading and the lead-in that help the search find the item.
_INTRO = re.compile(r"\A\s*#+[^\n]*\n(?:[^\n:]{0,60}in (?:his|her|their|my) own words:\s*)?")


def answer(name: str, cfg: AppConfig) -> str | None:
    """None when the resume has no such answer, as in a fork. The model then
    answers from whatever the search finds."""
    items = parse(cfg.resume_path.read_text(encoding="utf-8"), cfg)
    found = next((i for i in items if i.chunk_type == "interview" and i.attrs.get("name") == name), None)
    if not found:
        return None
    # Each line is its own paragraph, except inside a list.
    return re.sub(r"\n(?!\n|- )", "\n\n", _INTRO.sub("", found.content).strip())


__all__ = ["answer"]
