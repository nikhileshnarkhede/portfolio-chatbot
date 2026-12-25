"""
private_topics.py - questions the owner answers in person, not through a clone.

A model that sees "US work authorized" will happily work out an answer about
sponsorship from it, and that answer may be wrong. So these questions never
reach the model: the reply is fixed text from `safety.private_topics`, and a
job description loses the sentences about them before the model reads it.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .config import AppConfig, PrivateTopic

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


@lru_cache(maxsize=64)
def _pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    """Whole words, so "visa" does not match "advisable". `*` ends a stem."""
    parts = [re.escape(w).replace(r"\*", r"\w*").replace(r"\ ", r"[\s-]+") for w in words]
    return re.compile(rf"(?<!\w)(?:{'|'.join(parts)})(?!\w)", re.IGNORECASE)


def find(text: str, cfg: AppConfig) -> PrivateTopic | None:
    return next((t for t in cfg.safety.private_topics
                 if _pattern(tuple(t.words)).search(text)), None)


def remove(text: str, cfg: AppConfig) -> tuple[str, PrivateTopic | None]:
    """`text` without the sentences on a private topic, and the topic found."""
    found, lines = None, []
    for line in text.splitlines():
        kept = []
        for sentence in _SENTENCE_END.split(line):
            topic = find(sentence, cfg)
            found = found or topic
            if not topic:
                kept.append(sentence)
        if kept or not line:
            lines.append(" ".join(kept))
    return "\n".join(lines).strip(), found


__all__ = ["find", "remove"]
