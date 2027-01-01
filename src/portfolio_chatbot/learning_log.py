"""
learning_log.py - what visitors asked, what the clone said, and whether it helped.

Each answer becomes a row in a Google Sheet in the owner's account. Once a week an
email shows what was asked again and again and which answers were weak. The clone
never learns from this by itself: a visitor could plant a false claim, and the
next recruiter would hear it. The owner reads, decides, and edits `resume.txt`.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from email.message import EmailMessage

from .owner_script import OwnerScript
from .question_report import ANSWERED, UNANSWERED

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
YES, NO = "yes", "no"
MAX_LISTED = 12
#: Two questions are the same one when this much of their telling words match.
ALIKE = 0.6

_EMAIL = re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w/.-])\+?\(?\d[\d\s().-]{7,}\d(?![\w/])")
_NAME = re.compile(r"(?i:\b(my\s+name\s+is|my\s+name['’]s))\s+[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,2}"
                   r"|(?i:\b(i['’]?m|i\s+am|this\s+is))\s+[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)?"
                   r"(?=\s+(?:from|at|with)\b)")
_WORD = re.compile(r"[a-z0-9+#]+")
_COMMON = frozenset("a an and any are about at can could did do does for from have how i in is it me my of on or "
                    "please tell the this to was what when which who why with would you your".split())

log = logging.getLogger(__name__)


def without_contacts(text: str, keep: str | None = None) -> str:
    """Email addresses, phone numbers and "my name is ..." taken out. A name that
    is mentioned any other way is not recognised."""
    text = _EMAIL.sub(lambda m: m[0] if keep and m[0].lower() == keep.lower() else "[email]", text)
    text = _PHONE.sub(lambda m: "[phone]" if sum(c.isdigit() for c in m[0]) >= 9 else m[0], text)
    return _NAME.sub(lambda m: f"{m[1] or m[2]} [name]", text)


@dataclass(frozen=True)
class Row:
    asked: str
    visit: str
    question: str
    answer: str
    topic: str
    outcome: str
    helpful: str = ""


def _words(question: str) -> frozenset[str]:
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") else w
                     for w in _WORD.findall(question.lower()) if w not in _COMMON)


def repeated(rows: list[Row]) -> list[tuple[int, str]]:
    """Questions that came from more than one visit, most asked first."""
    groups: list[tuple[frozenset[str], list[Row]]] = []
    for row in rows:
        words = _words(row.question)
        if not words:
            continue
        near = next((g for g in groups if len(words & g[0]) >= ALIKE * len(words | g[0])), None)
        if near:
            near[1].append(row)
        else:
            groups.append((words, [row]))
    counted = [(len({r.visit for r in found}), found[0].question) for _, found in groups]
    return sorted((c for c in counted if c[0] > 1), key=lambda c: -c[0])[:MAX_LISTED]


def weak(rows: list[Row]) -> list[Row]:
    """Voted down, not answered, or failed. Votes first: a person took the trouble."""
    return sorted((r for r in rows if r.helpful == NO or r.outcome != ANSWERED),
                  key=lambda r: (r.helpful != NO, r.outcome != UNANSWERED))[:MAX_LISTED]


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def weekly_email(rows: list[Row], sender: str, recipient: str) -> EmailMessage:
    bad, again = weak(rows), repeated(rows)
    yes, no = (sum(r.helpful == v for r in rows) for v in (YES, NO))
    message = EmailMessage()
    message["Subject"] = f"Your clone's week: {len(rows)} questions, {len(bad)} to improve"
    message["From"], message["To"] = sender, recipient
    visits = len({r.visit for r in rows})
    lines = [f"{len(rows)} questions in {visits} visits. Helpful: {yes} yes, {no} no."]
    if bad:
        lines += ["", "WEAK ANSWERS"]
        for row in bad:
            why = "a visitor said no" if row.helpful == NO else (
                "not answered" if row.outcome == UNANSWERED else "an error")
            lines += [f"- {_clip(row.question, 200)} ({why})", f"  It said: {_clip(row.answer, 240)}"]
    if again:
        lines += ["", "ASKED BY MORE THAN ONE VISITOR", *(f"- {n}x {_clip(q, 200)}" for n, q in again)]
    topics = Counter(r.topic for r in rows if r.topic).most_common(6)
    if topics:
        lines += ["", "TOPICS", *(f"- {name.replace('_', ' ')}: {n}" for name, n in topics)]
    lines += ["", "Nothing changes by itself. To teach the clone something, add the fact to "
              "data/raw/resume.txt. Every question and answer is in the Google Sheet "
              "\"Chatbot learning log\" in your Drive."]
    message.set_content("\n".join(lines))
    return message


def is_due(now: datetime, last: datetime, weekday: str, at: time) -> bool:
    """Has the weekly moment passed since `last`? Late is fine, twice is not."""
    back = (now.weekday() - WEEKDAYS.index(weekday)) % 7
    moment = (now - timedelta(days=back)).replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    if moment > now:
        moment -= timedelta(days=7)
    return last < moment


class LearningLog:
    """Writes one thing after another in the background, so a vote can't overtake
    its answer and no visitor waits."""

    def __init__(self, script: OwnerScript) -> None:
        self._script = script
        self._todo: queue.SimpleQueue[Callable[[], object]] = queue.SimpleQueue()
        threading.Thread(target=self._work, daemon=True).start()

    def record(self, entry_id: str, asked: datetime, row: Row) -> None:
        self._todo.put(lambda: self._script.ask("log", id=entry_id, entry={
            "asked": asked.timestamp(), "visit": row.visit, "question": row.question,
            "answer": row.answer, "topic": row.topic, "outcome": row.outcome}))

    def vote(self, entry_id: str, vote: str) -> None:
        self._todo.put(lambda: self._script.ask("vote", id=entry_id, vote=vote))

    def _work(self) -> None:
        while True:
            self.do(self._todo.get())

    @staticmethod
    def do(job: Callable[[], object]) -> None:
        try:
            job()
        except Exception as exc:
            log.error("Learning log not written: %s", type(exc).__name__)


def send_if_due(script: OwnerScript, now: datetime, weekday: str, at: time,
                deliver: Callable[[list[Row]], None]) -> bool:
    """Send the weekly email when its time has come. True if it went out."""
    week_ago = now - timedelta(days=7)
    found = script.ask("logged", since=week_ago.timestamp())
    if found["weekly"]:
        last = datetime.fromtimestamp(found["weekly"], now.tzinfo)
    elif found["rows"]:   # the first one: a log that just began waits for its day
        last = datetime.fromisoformat(str(found["rows"][0][0])).replace(tzinfo=now.tzinfo)
    else:
        return False
    if not is_due(now, last, weekday, at):
        return False
    if found["weekly"] and last < week_ago:
        found = script.ask("logged", since=last.timestamp())
    deliver([Row(*(str(cell) for cell in [*row, *[""] * 7][:7])) for row in found["rows"]])
    script.ask("weekly_sent", at=now.timestamp())
    return True


__all__ = ["LearningLog", "NO", "Row", "WEEKDAYS", "YES", "is_due", "repeated", "send_if_due", "weak", "weekly_email",
           "without_contacts"]
