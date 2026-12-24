"""
question_report.py - email the owner what visitors asked.

Questions wait and go out together, once a day at a fixed time. A day
without questions sends a short email too, so a missing email always means
something is wrong. A free host puts an idle app to sleep (after 12 hours on
Streamlit Community Cloud), so something has to visit it. With a store
(`question_store.py`) the questions survive a restart, and a report whose time
passed while the app was down goes out when it is back. Without one, a restart
loses whatever is still waiting.

Only the question text and whether it was answered are kept: no address, name or
device. Turns about sending the resume never get here, because they can hold a
visitor's email address.
"""

from __future__ import annotations

import logging
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone, tzinfo
from email.message import EmailMessage
from typing import Protocol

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


@dataclass(frozen=True)
class Entry:
    asked: datetime
    visit: str
    outcome: str
    question: str


class Store(Protocol):
    """Where questions are safe from a restart."""
    def keep(self, entry_id: str, entry: Entry) -> None: ...
    def kept(self) -> tuple[dict[str, Entry], datetime | None]: ...
    def forget(self, ids: list[str], reported: datetime) -> None: ...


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
                 store: Store | None = None, retry_seconds: float = RETRY_SECONDS,
                 now: Callable[[tzinfo], datetime] = datetime.now) -> None:
        self._deliver, self._at, self._zone, self._store = deliver, at, zone, store
        self._retry, self._now = retry_seconds, now
        self._lock = threading.Lock()
        self._closed = False
        self._entries: dict[str, Entry] = {}
        self._dropped = 0
        #: Already emailed. Kept in case one reaches the store late.
        self._reported: set[str] = set()
        self._since = now(zone)
        self._due = next_report(self._since, at)
        self._start(self._seconds_left())
        if store:
            _in_background(self._catch_up)

    def record(self, visit: str, question: str, outcome: str) -> None:
        text = " ".join(question.split())[:MAX_CHARS]
        entry_id, entry = uuid.uuid4().hex, Entry(self._now(self._zone), visit, outcome, text)
        with self._lock:
            if len(self._entries) >= MAX_QUESTIONS:
                self._dropped += 1
                return
            self._entries[entry_id] = entry
        if self._store:
            # Saving takes a second or two. The visitor should not wait for it.
            _in_background(self._keep, entry_id, entry)

    def flush(self) -> None:
        """Deliver now. On failure the questions go back and are tried later."""
        kept, last = self._kept()
        with self._lock:
            entries, dropped, since = self._entries, self._dropped, self._since
            self._entries, self._dropped, self._since = {}, 0, self._now(self._zone)
        if self._closed and not entries:
            return
        report = {i: e for i, e in {**kept, **entries}.items() if i not in self._reported}
        ordered = sorted(report.values(), key=lambda e: e.asked)
        start = min([since, *([last] if last else []), *(e.asked for e in ordered[:1])])
        try:
            self._deliver(Batch(start.astimezone(self._zone),
                                [(e.outcome, e.question) for e in ordered],
                                {e.visit for e in ordered}, dropped))
        except Exception as exc:
            # The type only: an SMTP error can quote an address.
            log.error("Question report failed: %s", type(exc).__name__)
            with self._lock:
                self._entries, self._since = {**entries, **self._entries}, since
                self._dropped += dropped
                self._start(self._retry)
            return
        self._reported |= report.keys()
        if self._store:
            try:
                self._store.forget([*{**kept, **entries}], self._now(self._zone))
            except Exception as exc:
                log.error("Reported questions not deleted: %s", type(exc).__name__)
        if not self._closed:
            # Counted from the time just served: a timer that fires a moment
            # early must not serve the same evening twice.
            self._due = next_report(max(self._due, self._now(self._zone)), self._at)
            self._start(self._seconds_left())

    def close(self) -> None:
        """Stop the daily email. The next log sends what is in the store. Without
        a store, questions already here still go out once."""
        self._closed = True
        if self._store:
            self._timer.cancel()

    def _keep(self, entry_id: str, entry: Entry) -> None:
        try:
            self._store.keep(entry_id, entry)
        except Exception as exc:
            log.error("Question kept in memory only: %s", type(exc).__name__)

    def _kept(self) -> tuple[dict[str, Entry], datetime | None]:
        """What the store holds. Nothing if it can't be read: the report then
        covers what is in memory, and the rest waits for the next one."""
        if not self._store:
            return {}, None
        try:
            return self._store.kept()
        except Exception as exc:
            log.error("Kept questions not read: %s", type(exc).__name__)
            return {}, None

    def _catch_up(self) -> None:
        """Send now if a report came due while the app was down."""
        kept, last = self._kept()
        last = last or min((e.asked for e in kept.values()), default=None)
        now = self._now(self._zone)
        if last and next_report(last.astimezone(self._zone), self._at) <= now:
            self._timer.cancel()
            self._due = now
            self._start(0)

    def _seconds_left(self) -> float:
        # In UTC: subtracting two times in one zone ignores a clock change.
        left = self._due.astimezone(timezone.utc) - self._now(self._zone).astimezone(timezone.utc)
        return max(0.0, left.total_seconds())

    def _start(self, seconds: float) -> None:
        self._timer = threading.Timer(seconds, self.flush)
        self._timer.daemon = True
        self._timer.start()


def _in_background(work: Callable, *args) -> None:
    threading.Thread(target=work, args=args, daemon=True).start()


__all__ = ["ANSWERED", "FAILED", "UNANSWERED", "Batch", "Entry", "QuestionLog", "Store", "build_message",
           "is_unanswered", "next_report"]
