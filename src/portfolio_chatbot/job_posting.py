"""
job_posting.py - recognise a job in what a visitor typed, and take it apart.

Plain rules, no model call. A miss is harmless: the text is answered as an
ordinary question.
"""

from __future__ import annotations

import re

_ROLE = (r"(?:engineer|scientist|researcher|developer|analyst|architect|manager|intern|"
         r"internship|specialist|consultant|programmer|lead|mlops)s?")
_ROLE_WORD = re.compile(rf"\b{_ROLE}\b", re.IGNORECASE)
_SIGNALS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bresponsibilit", r"\brequirements?\b", r"\bqualifications?\b", r"\bwe(?:'|\u2019)?(?: a)?re "
    r"(?:looking|seeking|hiring)", r"\byou(?:'|\u2019| wi)ll\b", r"\byears? of\b", r"\bexperience (?:with|in)\b",
    r"\babout the (?:role|job|team|position)", r"\bjob description\b", r"\bnice to have\b",
    r"\bpreferred\b", r"\bbenefits\b", r"\bfull[- ]time\b"))
_HIRING = re.compile(
    r"\b(?:i|we)(?:(?:'|\u2019)m|(?:'|\u2019)re| am| are)\s+(?:currently\s+)?(?:hiring|recruiting)\b(?:\s+for)?\s*",
    re.IGNORECASE)
_WANTED = re.compile(
    r"\b(?:i|we)(?:(?:'|\u2019)m|(?:'|\u2019)re| am| are)?\s+(?:currently\s+)?(?:looking for|need|"
    r"have (?:an? )?(?:open )?(?:role|opening|position)(?: for| as| of)?)\s+", re.IGNORECASE)
_NOT_A_TITLE = re.compile(
    r"^\W*(?:tell|what|how|who|where|when|why|which|do|does|did|are|is|can|could|would|will|"
    r"have|has|show|explain|describe|give|list|walk|send|email|book|hi|hello|hey|thanks|thank)\b",
    re.IGNORECASE)
_ARTICLE = re.compile(r"^(?:an?|the|our)\s+", re.IGNORECASE)

_LONG = 300
_TITLE_WORDS = 14
#: A requirement line shorter than this says too little to search with.
_NEED_CHARS = 20


def is_question(text: str) -> bool:
    return text.rstrip().endswith("?") or bool(_NOT_A_TITLE.match(text))


def is_posting(text: str) -> bool:
    """A pasted job description."""
    return len(text) >= _LONG and sum(bool(s.search(text)) for s in _SIGNALS) >= 2


def is_title(text: str) -> bool:
    """A bare position, such as "Senior ML engineer at Acme"."""
    return (len(text.split()) <= _TITLE_WORDS and bool(_ROLE_WORD.search(text))
            and not is_question(text))


def hiring_for(text: str) -> str | None:
    """What a "we're hiring" message is about. "" when it names no position,
    None when it is not such a message."""
    if text.rstrip().endswith("?"):
        return None
    match = _HIRING.search(text)
    if not match:
        match = _WANTED.search(text)
        if not match or not _ROLE_WORD.search(text[match.end():]):
            return None
    return _ARTICLE.sub("", text[match.end():].strip(" .!:"))


def is_short(text: str) -> bool:
    """Only a position, so it is worth asking what matters."""
    return len(text) < _LONG and "\n" not in text.strip()


def label(job: str, limit: int = 200) -> str:
    """One line that says which job this was, for the history and the report."""
    line = " ".join(job.split())
    return f"Job: {line if len(line) <= limit else line[:limit].rstrip() + '…'}"


def needs(job: str, limit: int = 10) -> list[str]:
    """The lines to search with, one by one.

    The embedding model reads about 200 words, so a whole posting would be
    ranked by its opening, which is usually about the company. Lines that name
    a requirement come first.
    """
    pieces = [p.strip(" \t-*•·") for line in job.splitlines()
              for p in re.split(r"(?<=[.;])\s+", line)]
    pieces = list(dict.fromkeys(p for p in pieces if len(p) >= _NEED_CHARS))
    asks = re.compile(r"experience|knowledge|skill|proficien|familiar|degree|build|design|develop|"
                      r"deploy|train|python|model|data|matters", re.IGNORECASE)
    ranked = sorted(pieces, key=lambda p: not asks.search(p))
    return ranked[:limit] or [" ".join(job.split())]


__all__ = ["hiring_for", "is_posting", "is_question", "is_short", "is_title", "label", "needs"]
