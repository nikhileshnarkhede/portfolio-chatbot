"""
owner_script.py - what is kept in the owner's Google account.

The same script that books calls (`integrations/google-calendar/`) keeps the
learning log and, for each visitor who asked to be remembered, a short note and a
spreadsheet with their conversations, named after their address. An older copy of
the script can't, so it is asked first what it can do, and nothing is offered that
would fail.

People are looked up by a keyed hash of the address, so the address is sent only
when somebody asks to be remembered.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from collections.abc import Callable

from . import call_booking

REMEMBER, LOG = "people", "log"
#: How long an answer to "what can you do?" holds.
FRESH_SECONDS = 1800
RETRY_SECONDS = 120

log = logging.getLogger(__name__)


class OwnerScript:
    def __init__(self, url: str, key: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._url, self._key, self._clock = url, key, clock
        self._can: frozenset[str] = frozenset()
        self._check_at = float("-inf")
        self._lock = threading.Lock()

    def ask(self, action: str, **fields) -> dict:
        return call_booking.ask_script(self._url, {"key": self._key, "action": action, **fields})

    def can(self, feature: str) -> bool:
        """Never waits. Until the first answer is in, the answer is no."""
        with self._lock:
            due = self._clock() >= self._check_at
            if due:
                self._check_at = self._clock() + RETRY_SECONDS
        if due:
            threading.Thread(target=self.check, daemon=True).start()
        return feature in self._can

    def check(self) -> None:
        try:
            self._can = frozenset(self.ask("about").get("can", ()))
            # An older or half set up script may be updated any minute.
            whole = {REMEMBER, LOG} <= self._can
            self._check_at = self._clock() + (FRESH_SECONDS if whole else RETRY_SECONDS)
        except RuntimeError:   # it answered, but doesn't know the question
            self._can = frozenset()
            log.warning("The Google script is an older version: it can't remember visitors or keep a log")
        except Exception as exc:
            log.warning("The Google script was not reached: %s", type(exc).__name__)

    # ---------- visitors who asked to be remembered ----------

    def note_id(self, email: str) -> str:
        return hmac.new(self._key.encode(), email.strip().lower().encode(),
                        hashlib.sha256).hexdigest()[:32]

    def remember(self, note_id: str, note: dict, rows: list[tuple[str, str, float]],
                 email: str = "") -> bool:
        """Add questions, replies and their times to this person's spreadsheet.

        With `email`, for somebody who just asked for it, it is made if need be.
        False if it is gone: then nothing is kept any more.
        """
        return bool(self.ask("remember", id=note_id, note=note, rows=rows, email=email).get("remembered"))

    def recall(self, note_id: str) -> tuple[dict, float] | None:
        """The note and when it was saved."""
        found = self.ask("recall", id=note_id)
        return (found["note"], float(found["saved"])) if found.get("note") else None

    def unremember(self, note_id: str) -> None:
        self.ask("unremember", id=note_id)


__all__ = ["LOG", "REMEMBER", "OwnerScript"]
