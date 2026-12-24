"""
question_report.py - email the owner what visitors asked.

Questions wait in memory and go out together, a fixed time after the first one,
so a busy day costs a few emails and a quiet day none. The wait has to be
shorter than the time a free host keeps an idle app running (12 hours on
Streamlit Community Cloud), or the report would be lost when the app sleeps. A
restart loses whatever is still waiting.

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
from datetime import datetime, timezone
from email.message import EmailMessage

ANSWERED, UNANSWERED, FAILED = "answered", "unanswered", "failed"

MAX_QUESTIONS = 300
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
    message["Subject"] = (f"Chatbot report: {_count(total, 'question')}"
                          + (f", {missed} not answered" if missed else ""))
    message["From"] = sender
    message["To"] = recipient

    lines = [f"{_count(total, 'question')} from {_count(len(batch.visits), 'visit')} "
             f"since {batch.since:%b %d, %H:%M} UTC."]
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


class QuestionLog:
    """Collects questions from every visitor and delivers them in batches."""

    def __init__(self, deliver: Callable[[Batch], None], wait_seconds: float,
                 retry_seconds: float = RETRY_SECONDS) -> None:
        self._deliver = deliver
        self._wait, self._retry = wait_seconds, retry_seconds
        self._lock = threading.Lock()
        self._batch: Batch | None = None
        self._timer: threading.Timer | None = None

    def record(self, visit: str, question: str, outcome: str) -> None:
        with self._lock:
            self._batch = self._batch or Batch()
            self._batch.visits.add(visit)
            if len(self._batch.entries) < MAX_QUESTIONS:
                text = " ".join(question.split())
                self._batch.entries.append((outcome, text[:MAX_CHARS]))
            else:
                self._batch.dropped += 1
            if self._timer is None:
                self._start(self._wait)

    def flush(self) -> None:
        """Deliver now. On failure the questions go back and are tried later."""
        with self._lock:
            batch, self._batch, self._timer = self._batch, None, None
        if batch is None:
            return
        try:
            self._deliver(batch)
        except Exception as exc:
            # The type only: an SMTP error can quote an address.
            log.error("Question report failed: %s", type(exc).__name__)
            with self._lock:
                self._batch = _joined(batch, self._batch)
                if self._timer is not None:
                    self._timer.cancel()
                self._start(self._retry)

    def _start(self, seconds: float) -> None:
        self._timer = threading.Timer(seconds, self.flush)
        self._timer.daemon = True
        self._timer.start()


def _joined(first: Batch, second: Batch | None) -> Batch:
    if second is None:
        return first
    entries = first.entries + second.entries
    return Batch(first.since, entries[:MAX_QUESTIONS], first.visits | second.visits,
                 first.dropped + second.dropped + max(0, len(entries) - MAX_QUESTIONS))


__all__ = ["ANSWERED", "FAILED", "UNANSWERED", "Batch", "QuestionLog", "build_message",
           "is_unanswered"]
