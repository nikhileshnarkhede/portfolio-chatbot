"""
job_match.py - compare a job with the resume without letting a model write it.

Asked to write the comparison, every model tried added things: a tool at an
internship that never used it, years of work that were not there. A recruiter
acts on this answer, so the model only does the part it is good at. It picks,
for each thing the job asks for, the numbered resume line that shows it. The
answer is then built here from those lines, word for word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from langchain_core.documents import Document

from .config import AppConfig

MAX_FITS, MAX_GAPS, MAX_QUOTE, MAX_QUOTED = 15, 15, 260, 4

_YEARS = re.compile(r"\b\d+\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)\b", re.IGNORECASE)
_ROW = re.compile(r"^\W*(?:(?:FIT|GAP)\s*\|\s*)?([^|\n]+?)\s*\|\s*(?:\[?L?(\d+)\]?|GAP|none|-)?\s*\|?\s*$",
                  re.IGNORECASE | re.MULTILINE)
_JOB_LINE = re.compile(r"\[?J(\d+)\]?\.?", re.IGNORECASE)
_LABEL = re.compile(r"^\*\*([^*]+):\*\*\s*")
#: Lines that point somewhere instead of saying something.
_POINTERS = ("project page", "github", "code", "link", "doi", "live app", "claude plugin directory",
             "read / subscribe", "focus areas")
_LISTS = ("skills", "tools & skills")
_SKILLS = "skills"
_WORD = re.compile(r"[a-z0-9+#]+")
_FILLER = frozenset("a an and the of for in to on with or our your you we is are be as at by from that this "
                    "strong experience knowledge skills ability using production".split())
#: "Nikhilesh works" becomes "I work".
_PRESENT = {"works": "work", "is": "am", "has": "have", "holds": "hold", "writes": "write", "does": "do"}


@dataclass(frozen=True)
class Line:
    source: str
    detail: str
    text: str
    #: Tools listed with it. Only the ones the job named are shown.
    items: tuple[str, ...] = ()
    period: str = ""


def _words(text: str) -> set[str]:
    found = set(_WORD.findall(text.lower())) - _FILLER
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found}


def first_person(text: str, cfg: AppConfig) -> str:
    name = cfg.ui.contact.name.split()[0]

    def verb(match: re.Match) -> str:
        word = match.group(1)
        return f"I {_PRESENT.get(word, word)}"

    text = re.sub(rf"\b{re.escape(name)}(?:'|\u2019)s\b", "my", text)
    text = re.sub(rf"\b(?:{re.escape(name)}|He|he)\b\s+([a-z]\w*)", verb, text)
    for third, first in (("his", "my"), ("him", "me")):
        text = re.sub(rf"\b{third}\b", first, text)
    text = re.sub(r"\s*\(see [A-Z][\w &]* section\)", "", text)
    return text


def evidence(docs: list[Document], cfg: AppConfig) -> list[Line]:
    """The retrieved sections as single lines that can stand on their own."""
    lines: dict[str, Line] = {}
    waiting: dict[str, tuple[str, ...]] = {}
    for doc in docs:
        meta = doc.metadata
        skills = meta.get("chunk_type") == _SKILLS
        source = str(meta.get("role") or meta.get("name") or meta.get("title") or meta.get("header") or "").strip()
        period = str(meta.get("period") or "").strip()
        detail = str(meta.get("company") or meta.get("org") or "").strip()
        lead = next((key for key, line in lines.items() if line.source == source and not skills), None)
        for raw in doc.page_content.splitlines():
            text = raw.strip().lstrip("-• ").strip()
            if not text or text.startswith("#"):
                continue
            label = _LABEL.match(text)
            if label:
                text = text[label.end():]
                if label[1].lower() in _POINTERS:
                    continue
            if skills or (label and label[1].lower() in _LISTS):
                listed = text.split(":", 1)[-1].rstrip(". ")
                items = tuple(i.strip() for i in re.split(r",(?![^()]*\))", listed) if i.strip())
                if skills and items:
                    lines.setdefault(f"{source}|{text}", Line(source, detail, "", items))
                elif items and lead:
                    lines[lead] = replace(lines[lead], items=items)
                elif items:   # the part of the section that says what it is comes later
                    waiting[source] = items
            elif len(text) > 25:
                lead = lead or f"{source}|{text}"
                lines.setdefault(f"{source}|{text}", Line(source, detail, first_person(text, cfg), period=period))
    for key, line in lines.items():
        if line.text and line.source in waiting:
            lines[key] = replace(line, items=waiting.pop(line.source))
    return list(lines.values())


def numbered(lines: list[Line]) -> str:
    rows = []
    for i, line in enumerate(lines, 1):
        tools = ", ".join(line.items)
        text = f"{line.text} (Tools: {tools})" if line.text and tools else line.text or f"Skills list: {tools}"
        rows.append(f"[{i}] {line.source}{f', {line.detail}' if line.detail else ''}"
                    f"{f' ({line.period})' if line.period else ''}: {text}")
    return "\n".join(rows)


def _quote(line: Line, need: str) -> str | None:
    asked = _words(need)
    known = _words(line.text)
    named = ", ".join(i for i in line.items if _words(i) and not _words(i) <= known
                      and (_words(i) <= asked or asked <= _words(i)))
    if not line.text:
        return f"I list {named}." if named else None
    return _shorten(line.text) + (f" Skills listed there: {named}." if named else "")


def _shorten(text: str) -> str:
    """Whole sentences if they fit, else a cut at a clause."""
    if len(text) <= MAX_QUOTE:
        return text
    cut = text[:MAX_QUOTE]
    end = cut.rfind(". ")
    if end > 60:
        return cut[:end + 1]
    return cut[:max(cut.rfind(", "), cut.rfind(" "))].rstrip(",;: ") + "…"


def _covers(line: Line) -> set[str]:
    return _words(line.text) | {w for item in line.items for w in _words(item)}


def _best(need: str, picked: Line, lines: list[Line]) -> Line:
    """The picked line, or a better one it overlooked.

    A tool or language is best shown by a skills list, a task by something
    that was built.
    """
    asked = _words(need)
    if len(asked) <= 2:
        pool = [x for x in lines if not x.text and _quote(x, need)]
        if not pool and not picked.text:
            pool = [x for x in lines if asked <= _covers(x)]
        return picked if picked in pool or not pool else pool[0]
    if picked.text:
        return picked
    named = {w for item in picked.items for w in _words(item)} & asked
    done = [x for x in lines if x.text and x.items and named <= _covers(x)]

    def shared(line: Line) -> int:
        # The whole project counts, and "predict" meets "predictive".
        whole = {w[:5] for x in lines if x.source == line.source for w in _covers(x)}
        return len({w[:5] for w in asked} & whole)

    best = max(done, key=shared, default=picked)
    return best if done and shared(best) >= max(2, len(named) + 1) else picked


def job_lines(job: str) -> list[str]:
    """What the job says, one line for each thing it could ask for."""
    found = []
    for raw in job.splitlines()[1 if "\n" in job.strip() else 0:]:
        line = raw.strip().strip("-*\u2022\u00b7 \t")
        # A plain list, such as "Nice to have: Rust, publications".
        matters = re.match(r"(?:what matters most|nice to have|preferred|bonus|a plus|must have|skills|tools)"
                           r"[^:]{0,20}:\s*(.+)", line, re.IGNORECASE)
        if matters:
            found += [x.strip(" .") for x in re.split(r",|;|\band\b", matters[1])]
        else:
            found += re.split(r"(?<=[a-z0-9)][.;])\s+(?=[A-Z])", line)
    return [x.strip(" .;") for x in found if x.strip(" .;")][:60]


def numbered_job(job: str, only_title: bool) -> str:
    if only_title:
        return job
    title = f"Title: {job.strip().splitlines()[0]}"
    return "\n".join([title, *(f"J{i}: {x}" for i, x in enumerate(job_lines(job), 1))])


def _names(need: str) -> list[str]:
    """Tools and products in what the job asks for, such as Azure."""
    return [n for n in dict.fromkeys(re.findall(r"(?<=[a-z,:/&] )[A-Z][A-Za-z+#/]+", need))
            if _words(n) and n not in ("AI", "ML", "NLP", "IT")]


def _not_shown(need: str, resume: str) -> list[str]:
    known = _words(resume)
    return [n for n in _names(need) if not _words(n) <= known]


def _partly(need: str, lines: list[Line]) -> Line | None:
    """A line for something called a gap though it lists half the tools or more."""
    names = _names(need)

    def listed(line: Line) -> int:
        items = {w for item in line.items for w in _words(item)}
        return sum(_words(n) <= items for n in names)

    best = max(lines, key=lambda x: (listed(x), bool(x.text)), default=None)
    return best if best and len(names) > 1 and listed(best) * 2 >= len(names) else None


def quoted(picked: str, lines: list[Line]) -> str | None:
    """The answer to a question, from the lines the model picked for it."""
    if re.fullmatch(r"\W*NONE\W*", picked, re.IGNORECASE):
        return "My resume doesn't cover that, so I'd rather not guess. Ask me directly and I'll tell you."
    rows = [re.fullmatch(r"\W*L?(\d+)\W*", row, re.IGNORECASE) for row in picked.strip().splitlines() if row.strip()]
    if not rows or not all(rows):
        return None
    found = dict.fromkeys(lines[int(r[1]) - 1] for r in rows if 0 < int(r[1]) <= len(lines))
    if not found:
        return None
    by_source: dict[str, list[str]] = {}
    for line in list(found)[:MAX_QUOTED]:
        where = f"**{line.source}{f', {line.detail}' if line.detail else ''}**{f' ({line.period})' if line.period else ''}"
        by_source.setdefault(where, []).append(_shorten(line.text) if line.text else ", ".join(line.items) + ".")
    return "Here is what my resume says.\n\n" + "\n".join(f"- {s}: {' '.join(q)}" for s, q in by_source.items())


def render(picked: str, lines: list[Line], job: str, only_title: bool, resume: str = "") -> str | None:
    """The answer, from the model's picks. None when they can't be read.

    `lines` are what the search found. `resume` is all of it, so that nothing is
    called missing only because the search passed over it.
    """
    asks = [] if only_title else job_lines(job)
    fits: dict[str, list[str]] = {}
    gaps: list[str] = []
    seen: set[str] = set()
    partly = False
    for left, number in _ROW.findall(picked):
        job_line = _JOB_LINE.fullmatch(left.strip())
        if only_title:
            need = "" if job_line else left.strip(" .*-")
        else:
            # Only the job's own lines count, so nothing can be added or reworded.
            index = int(job_line[1]) - 1 if job_line else -1
            need = asks[index] if 0 <= index < len(asks) else ""
        if not need or need.lower() in seen:
            continue
        seen.add(need.lower())
        if need.split(" ")[0].islower():   # leaves iOS alone
            need = need[:1].upper() + need[1:]
        index = int(number) - 1 if number else -1
        line = lines[index] if 0 <= index < len(lines) else None
        line = _best(need, line, lines) if line else None if only_title else _partly(need, lines)
        if line and "confidential" in line.text.lower() and len(_words(need) & _covers(line)) < 2:
            line = None   # it says too little to show anything else
        if line and not line.text:
            # The skills are split into several lists. The recruiter wants all that match.
            line = Line("Skills", "", "", tuple(dict.fromkeys(i for x in lines if not x.text for i in x.items)))
        quote = _quote(line, need) if line else None
        # A resume line can't prove a number of years, so it is never a fit.
        if quote and not _YEARS.search(need):
            shown = f"*{line.source}{f', {line.detail}' if line.detail else ''}*: {quote}"
            missing = _not_shown(need, resume) if resume and not only_title else []
            if missing:
                partly = True
                shown = f"{shown.rstrip('.')}. Not in my resume: {', '.join(missing)}."
            fits.setdefault(shown, []).append(need)
        else:
            gaps.append(need)
    if not seen:
        return None

    met = sum(len(needs) for needs in fits.values())
    parts = [_opening(met, len(gaps), partly or any(_YEARS.search(g) for g in gaps), only_title)]
    if fits:
        parts.append("**What I can point to**\n" + "\n".join(
            f"- **{'; '.join(needs)}.** {shown}" for shown, needs in list(fits.items())[:MAX_FITS]))
    if only_title:
        parts.append("**What I don't have yet**\nA title alone doesn't tell me. Paste the job description and "
                     "I'll say what's missing.")
    elif gaps:
        parts.append("**What my resume doesn't show**\n" + "\n".join(f"- {g}" for g in gaps[:MAX_GAPS]))
    return "\n\n".join(parts)


def _opening(met: int, missing: int, short: bool, only_title: bool) -> str:
    if not met:
        return ("Honestly, this doesn't look like a match. I found nothing in my resume that covers "
                "the main things this job asks for.")
    if only_title:
        return "Here is what I'd point to for this role, in my resume's own words."
    total = met + missing
    if missing and met * 2 < total:
        level = "a weak match"
    elif short or met * 4 < total * 3:
        level = "a partial match"
    else:
        level = "a strong match"
    return (f"On paper this is {level}. Of the {total} main things you ask for, I can point to something for {met}. "
            "Each line below is copied from my resume, so you can judge how close it is.")


__all__ = ["Line", "evidence", "first_person", "job_lines", "numbered", "numbered_job", "quoted", "render"]
