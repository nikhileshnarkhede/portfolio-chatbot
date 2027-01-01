"""
followup.py - spot a question that only makes sense after the one before it.

"Tell me more about that one" finds nothing in a resume. `nodes/expand_query.py`
has such a question rewritten in full before the search. Spotting it is a
pattern, so an ordinary question costs no extra model call. A wrong guess here
costs one short call: the prompt leaves a clear question as it is.
"""

from __future__ import annotations

import re

_POINTS_BACK = re.compile(
    r"\b(?:it|its|that|this|those|these|them|they|their|ones?|both|same|others?|another|else|more|again"
    r"|instead|(?<!is )(?<!are )(?<!was )(?<!were )there"
    r"|the\s+(?:first|second|third|fourth|last|former|latter|previous)(?=\W*$))\b", re.IGNORECASE)
_GOES_ON = re.compile(
    r"^\W*(?:and|but|so|also|ok(?:ay)?|what\s+about|how\s+about|how\s+come|like\s+what|such\s+as"
    r"|for\s+example)\b", re.IGNORECASE)
_SHORT_WORDS = 3
MAX_CHARS = 300


def points_back(question: str) -> bool:
    """Does this question lean on what was said before?"""
    return (len(question) <= MAX_CHARS
            and bool(_POINTS_BACK.search(question) or _GOES_ON.search(question)
                     or len(question.split()) <= _SHORT_WORDS))


def usable(rewritten: str) -> str | None:
    """The one question the model wrote, or None when it wrote something else."""
    text = rewritten.strip().strip("\"'`“”").strip()
    return text if text and "\n" not in text and len(text) <= MAX_CHARS else None


__all__ = ["MAX_CHARS", "points_back", "usable"]
