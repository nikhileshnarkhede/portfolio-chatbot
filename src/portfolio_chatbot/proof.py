"""
proof.py - links that let a recruiter check an answer.

Runs after the answer is final and never calls a model. An item is offered only
when the answer names it or links to it, or, failing that, when its own
**Skills:** line lists a skill the question asked about. The names and URLs come
from `resume.txt`, and every URL has to be on the allowlist, so nothing shown
here can be made up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import AppConfig
from .ingestion.parser import parse

MAX_SHOWN = 4

#: What each kind of item is called on the page. Kinds not listed have nothing
#: public to point at, such as a job entry.
_KINDS = {"project": "Project", "publication": "Paper", "research_project": "Research",
          "newsletter": "Newsletter"}
_CERTIFICATES = "certification_group"
_CERTIFICATE = re.compile(r"^- (?P<name>.+?) — .*?Verify: (?P<url>https?://\S+)", re.MULTILINE)
_SKILLS = re.compile(r"^\*\*Skills:\*\*\s*(.+)$", re.MULTILINE)
_URL = re.compile(r"https?://[^\s()\[\]<>\"']+")
#: Words too common in item names to tell one item from another.
_COMMON = frozenset("a an and the of for in to on with using applied machine learning deep real "
                    "time end high performance system systems application applications ai ml "
                    "based".split())


@dataclass(frozen=True)
class Proof:
    label: str
    kind: str
    url: str


@dataclass(frozen=True)
class _Item:
    proof: Proof
    urls: frozenset[str]
    skills: tuple[str, ...] = ()
    #: Certificate names differ by a word or two, so only the full name counts.
    exact: bool = False


def _plain(text: str) -> str:
    """Lowercase words with single spaces, and a space at both ends."""
    return f" {' '.join(re.findall(r'[a-z0-9+#]+', text.lower()))} "


def _key(url: str) -> str:
    return url.rstrip("/.,;:")


def _skill_names(content: str) -> tuple[str, ...]:
    """`Remaining Useful Life (RUL)` answers to both of its names."""
    line = _SKILLS.search(content)
    if not line:
        return ()
    names = re.split(r"[,()]", line.group(1).rstrip(". "))
    return tuple(name.strip() for name in names if name.strip())


def _own_url(attrs: dict[str, str], found: list[str]) -> str | None:
    doi = attrs.get("doi", "")
    if attrs.get("url"):
        return attrs["url"]
    if doi.lower().startswith("arxiv:"):
        return f"https://arxiv.org/abs/{doi[6:]}"
    if doi.startswith("10."):
        return f"https://doi.org/{doi}"
    return found[0] if found else None


def _items(raw: str, cfg: AppConfig) -> tuple[_Item, ...]:
    guard = cfg.safety.url_allowlist
    allowed = {_key(url) for url in guard.normalized}
    items = []
    for item in parse(raw, cfg):
        if item.chunk_type == _CERTIFICATES:
            for match in _CERTIFICATE.finditer(item.content):
                url = _key(match["url"])
                items.append(_Item(Proof(match["name"], "Certificate", match["url"]),
                                   frozenset({url}), exact=True))
        elif item.chunk_type in _KINDS and item.attrs.get("name"):
            found = [_key(url) for url in _URL.findall(item.content)]
            url = _own_url(item.attrs, found)
            if url:
                items.append(_Item(Proof(item.attrs["name"], _KINDS[item.chunk_type], url),
                                   frozenset({_key(url)}), _skill_names(item.content)))
    return tuple(i for i in items if not guard.enabled or _key(i.proof.url) in allowed)


def _named(item: _Item, answer: str, lines: list[set[str]]) -> bool:
    name = _plain(item.proof.label)
    if name in answer:
        return True
    words = set(name.split()) - _COMMON
    # The model shortens long names. Two thirds of the telling words on one line
    # is a mention; spread over the whole answer they would be a coincidence.
    return (not item.exact and len(words) >= 3
            and any(len(words & line) * 3 >= len(words) * 2 for line in lines))


def named(answer: str, cfg: AppConfig) -> list[str]:
    """The projects and papers an answer names or links to."""
    items = _items(cfg.resume_path.read_text(encoding="utf-8"), cfg)
    linked = {_key(url) for url in _URL.findall(answer)}
    text, lines = _plain(answer), [set(_plain(line).split()) for line in answer.splitlines()]
    return list(dict.fromkeys(i.proof.label for i in items if not i.exact
                              and (i.urls & linked or _named(i, text, lines))))


def find(question: str, answer: str, cfg: AppConfig) -> list[Proof]:
    """What backs this answer up, in resume order. Often nothing."""
    items = _items(cfg.resume_path.read_text(encoding="utf-8"), cfg)
    linked = {_key(url) for url in _URL.findall(answer)}
    text = _plain(answer)
    lines = [set(_plain(line).split()) for line in answer.splitlines()]

    found = [i.proof for i in items if i.urls & linked or _named(i, text, lines)]
    if not found:
        asked = _plain(question)
        for item in items:
            skill = next((s for s in item.skills if _asks_about(s, asked)), None)
            if skill:
                found.append(Proof(item.proof.label, f"Uses {skill}", item.proof.url))

    by_url: dict[str, Proof] = {}
    for proof in found:
        by_url.setdefault(_key(proof.url), proof)
    return list(by_url.values())[:MAX_SHOWN]


def _asks_about(skill: str, question: str) -> bool:
    name = _plain(skill)
    return bool(name.strip()) and (name in question or f"{name.rstrip()}s " in question
                                   or (name.endswith("s ") and f"{name.rstrip()[:-1]} " in question))


__all__ = ["MAX_SHOWN", "Proof", "find", "named"]
