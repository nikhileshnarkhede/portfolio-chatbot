"""
visitor.py - a short note about who the clone is talking to.

Role, company, must-haves, what was talked about already, and whether a call is
booked. It is filled in with plain rules, no model call. The model reads it, so
that it relates answers to the job and doesn't retell a project. Names, email
addresses and call times are never in it.

With the visitor's permission, `saved()` is what stays for their next visit
(`ui/components/keep.py`). A company or role that is missed is only missing:
nothing depends on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import job_posting, private_topics, proof
from .config import AppConfig

MAX_TEXT = 120
MAX_NEEDS = 5
MAX_TOPICS = 8

_NAME = r"([A-Z][\w&+'’-]*(?:[ \t]+[A-Z][\w&+'’-]*){0,3})"
_WHO = (r"(?i:\b(?:i|we|this)(?:['’]m|['’]re|\s+am|\s+are|\s+is)?\b|\brecruit\w*|\bhiring\b)"
        r"(?:(?!\b[Yy]our?\b)[^.\n?]){0,60}?")
_COMPANY = tuple(re.compile(p, re.MULTILINE) for p in (
    rf"^\W*(?i:company|employer|organi[sz]ation)\s*:\s*{_NAME}",
    rf"^{_NAME}\s+(?:is|are)\s+(?:hiring|looking|seeking|recruiting)\b",
    rf"^\W*About\s+{_NAME}\s*:?\s*$",
    rf"\b[Jj]oin\s+{_NAME}",
    rf"{_WHO}\b(?:at|from|with|work\s+for|recruit\s+for)\s+{_NAME}",
))
#: In a title: "Senior ML engineer at Acme".
_AT = re.compile(rf"\s+(?:at|with|for|@)\s+{_NAME}\s*$")
_NOT_A_COMPANY = re.compile(
    r"^(?:the|this|our|we|you|us|a|an|i|job|role|team|position|company|your|my|california|new york|"
    r"san\b.*|united states|usa|india|remote)$", re.IGNORECASE)
_TITLE_LINE = re.compile(r"^\W*(?:job\s+title|title|position|role)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MATTERS = re.compile(r"^What matters most: (.+)$", re.MULTILINE)

#: Topics that have no name of their own, by the route that answered.
_SUBJECTS = {"skills": "skills", "education": "education", "certifications": "certifications",
             "leadership": "leadership", "experience": "work experience",
             "current_role": "current role", "research": "research"}


def _short(text: str, limit: int = MAX_TEXT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def company_in(text: str) -> str | None:
    """The company the visitor says they are with. None if they don't."""
    for pattern in _COMPANY:
        for match in pattern.finditer(text):
            name = match.group(1).strip(" .,'’-")
            if name and not _NOT_A_COMPANY.match(name) and not job_posting.is_title(name):
                return _short(name, 60)
    return None


@dataclass
class Visitor:
    role: str = ""
    company: str = ""
    needs: list[str] = field(default_factory=list)
    #: Projects and papers the answers named.
    topics: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    call_booked: bool = False
    resume_sent: bool = False
    #: When they were last here. Only for somebody who asked to be remembered.
    last_visit: str = ""

    def hears(self, text: str) -> None:
        self.company = company_in(text) or self.company

    def hears_job(self, job: str, cfg: AppConfig) -> None:
        """The job they are hiring for. It replaces the one before."""
        job, _ = private_topics.remove(job, cfg)
        lines = [line.strip() for line in job.splitlines() if line.strip()]
        if not lines:
            return
        titled = _TITLE_LINE.search(job)
        role = titled.group(1) if titled else next(
            (line for line in lines[:5] if job_posting.is_title(line)), None)
        at = _AT.search(role or "")
        if at:
            role = role[:at.start()]
        self.company = company_in(job) or (at and _short(at.group(1), 60)) or self.company
        self.role = _short(role or job_posting.hiring_for(lines[0]) or "")
        matters = _MATTERS.search(job)
        if matters:
            self.needs = [_short(matters.group(1))]
        elif job_posting.is_short(job):
            self.needs = []
        else:
            self.needs = [_short(need) for need in job_posting.needs(job)[:MAX_NEEDS]]

    def hears_answer(self, answer: str, route: str | None, cfg: AppConfig) -> None:
        for known, new in ((self.topics, proof.named(answer, cfg)),
                           (self.subjects, [_SUBJECTS[route]] if route in _SUBJECTS else [])):
            known[:] = list(dict.fromkeys([*known, *new]))[-MAX_TOPICS:]

    def for_prompt(self) -> str:
        """Lines for the model. Empty when nothing is known."""
        lines = []
        if self.last_visit:
            lines.append("- They have been here before and came back. Their last visit is part of this note.")
        if self.role:
            lines.append(f"- Hiring for: {self.role}")
        if self.company:
            lines.append(f"- Company: {self.company}")
        if self.needs:
            lines.append(f"- Must-haves: {'; '.join(self.needs)}")
        if self.topics:
            lines.append(f"- Already told them about: {', '.join(self.topics)}. Don't retell these unless "
                         "they ask. For a new example, prefer another one that fits.")
        if self.call_booked:
            lines.append("- They booked a call with me in this chat. Don't suggest booking one again.")
        if self.resume_sent:
            lines.append("- My resume was emailed to them from this chat. Don't offer it again.")
        return "\n".join(lines)

    def in_words(self) -> str:
        """The same for the visitor to read."""
        parts = []
        if self.role:
            parts.append(f"you're hiring for {self.role}{f' at {self.company}' if self.company else ''}")
        elif self.company:
            parts.append(f"you're with {self.company}")
        if self.needs:
            parts.append(f"what matters is {'; '.join(self.needs)}")
        talked = [*self.topics, *self.subjects]
        if talked:
            parts.append(f"we talked about {', '.join(talked)}")
        return ", and ".join(parts) if len(parts) < 3 else f"{parts[0]}, {parts[1]}, and {parts[2]}"

    def job(self) -> str:
        """The job as later answers see it."""
        if not self.role:
            return ""
        return "\n".join([self.role, *(f"What matters most: {n}" for n in self.needs)])

    def saved(self) -> dict:
        """What is kept for the next visit, and nothing else."""
        return {"role": self.role, "company": self.company, "needs": self.needs,
                "topics": self.topics, "subjects": self.subjects}

    @classmethod
    def from_saved(cls, note: dict, last_visit: str) -> Visitor:
        def text(key: str) -> str:
            return _short(str(note.get(key) or ""))

        def texts(key: str, limit: int) -> list[str]:
            return [_short(str(item)) for item in (note.get(key) or [])[:limit]]

        return cls(text("role"), text("company"), texts("needs", MAX_NEEDS), texts("topics", MAX_TOPICS),
                   texts("subjects", MAX_TOPICS), last_visit=last_visit or "earlier")


__all__ = ["Visitor", "company_in"]
