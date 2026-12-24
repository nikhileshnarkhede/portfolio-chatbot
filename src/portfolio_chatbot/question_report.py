"""
question_report.py - email the owner what visitors asked.

Questions wait in memory and go out together, once a day at a fixed time. A day
without questions sends a short email too, so a missing email always means
something is wrong. The app has to be running at that time: a free host puts an
idle app to sleep (after 12 hours on Streamlit Community Cloud), so something
has to visit it. A restart loses whatever is still waiting.

Only the question text and whether it was answered are kept: no address, name or
device. Turns about sending the resume never get here, because they can hold a
visitor's email address.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone, tzinfo
from email.message import EmailMessage

ANSWERED, UNANSWERED, FAILED = "answered", "unanswered", "failed"

MAX_QUESTIONS = 1000
MAX_CHARS = 500
RETRY_SECONDS = 3600

#: How the clone says it does not know. Narrower than the evaluation's list,
#: which also counts "feel free to reach out": the clone ends good answers so.
_NOT_KNOWN = re.compile(
    r"\b(?:don't|do not) have (?:that|this|those|any|the|specific|enough|more)?\s*"
    r"(?:specific\s+)?(?:details?|information|info)\b"
    r"|\bnot (?:mentioned |listed |covered )?in my resume\b"
    r"|\b(?:isn't|aren't) (?:mentioned |listed |covered )?in my resume\b", re.IGNORECASE)

log = logging.getLogger(__name__)


def is_unanswered(answer: str) -> bool:
    return bool(_NOT_KNOWN.search(answer.replace("\u2019", "'")))


@dataclass
class Batch:
    """The questions one report covers."""
    since: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    entries: list[tuple[str, str]] = field(default_factory=list)   # (outcome, question)
    visits: set[str] = field(default_factory=set)
    #: Questions past the cap: counted, not kept.
    dropped: int = 0


def build_message(batch: Batch, sender: str, recipient: str) -> EmailMessage:
    total = len(batch.entries) + batch.dropped
    missed = sum(outcome == UNANSWERED for outcome, _ in batch.entries)
    message = EmailMessage()
    message["Subject"] = (f"Chatbot report: {_count(total, 'question') if total else 'no questions'}"
                          + (f", {missed} not answered" if missed else ""))
    message["From"] = sender
    message["To"] = recipient

    since = f"since {batch.since:%a, %b} {batch.since.day}, {batch.since:%I:%M %p %Z}."
    lines = [f"{_count(total, 'question')} from {_count(len(batch.visits), 'visit')} {since}"
             if total else f"Nobody asked a question {since}"]
    for outcome, heading in (
        (UNANSWERED, "Not answered. Add these to your resume if you can"),
        (FAILED, "No answer because of an error or a Groq limit"),
        (ANSWERED, "Answered"),
    ):
        asked = [question for kind, question in batch.entries if kind == outcome]
        if asked:
            lines += ["", f"{heading} ({len(asked)}):", *(f"- {q}" for q in asked)]
    if batch.dropped:
        lines += ["", f"{batch.dropped} more did not fit in this report."]
    message.set_content("\n".join(lines))
    return message


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def next_report(after: datetime, at: time) -> datetime:
    """The first `at` o'clock later than `after`, in the time zone of `after`."""
    due = after.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    return due if due > after else due + timedelta(days=1)


class QuestionLog:
    """Collects questions from every visitor and delivers them once a day."""

    def __init__(self, deliver: Callable[[Batch], None], at: time, zone: tzinfo,
                 retry_seconds: float = RETRY_SECONDS,
                 now: Callable[[tzinfo], datetime] = datetime.now) -> None:
        self._deliver, self._at, self._zone = deliver, at, zone
        self._retry, self._now = retry_seconds, now
        self._lock = threading.Lock()
        self._closed = False
        self._batch = Batch(since=now(zone))
        self._due = next_report(now(zone), at)
        self._start(self._seconds_left())

    def record(self, visit: str, question: str, outcome: str) -> None:
        with self._lock:
            self._batch.visits.add(visit)
            if len(self._batch.entries) < MAX_QUESTIONS:
                text = " ".join(question.split())
                self._batch.entries.append((outcome, text[:MAX_CHARS]))
            else:
                self._batch.dropped += 1

    def flush(self) -> None:
        """Deliver now. On failure the questions go back and are tried later."""
        with self._lock:
            batch, self._batch = self._batch, Batch(since=self._now(self._zone))
        if self._closed and not batch.entries:
            return
        try:
            self._deliver(batch)
        except Exception as exc:
            # The type only: an SMTP error can quote an address.
            log.error("Question report failed: %s", type(exc).__name__)
            with self._lock:
                self._batch = _joined(batch, self._batch)
                self._start(self._retry)
            return
        if not self._closed:
            # Counted from the time just served: a timer that fires a moment
            # early must not serve the same evening twice.
            self._due = next_report(max(self._due, self._now(self._zone)), self._at)
            self._start(self._seconds_left())

    def close(self) -> None:
        """Stop the daily email. Questions already here still go out once."""
        self._closed = True

    def _seconds_left(self) -> float:
        # In UTC: subtracting two times in one zone ignores a clock change.
        left = self._due.astimezone(timezone.utc) - self._now(self._zone).astimezone(timezone.utc)
        return max(0.0, left.total_seconds())

    def _start(self, seconds: float) -> None:
        self._timer = threading.Timer(seconds, self.flush)
        self._timer.daemon = True
        self._timer.start()


def _joined(first: Batch, second: Batch) -> Batch:
    entries = first.entries + second.entries
    return Batch(first.since, entries[:MAX_QUESTIONS], first.visits | second.visits,
                 first.dropped + second.dropped + max(0, len(entries) - MAX_QUESTIONS))


__all__ = ["ANSWERED", "FAILED", "UNANSWERED", "Batch", "QuestionLog", "build_message",
           "is_unanswered", "next_report"]
