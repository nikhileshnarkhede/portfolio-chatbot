"""
question_store.py - keep questions in the owner's Google account until the report.

Memory is gone after a restart, so each question is also saved with the script
that books calls (`integrations/google-calendar/`). They are deleted there once
the report is sent.
"""

from __future__ import annotations

from datetime import datetime, timezone

from portfolio_chatbot.call_booking import ask_script
from portfolio_chatbot.question_report import Entry


class ScriptStore:
    def __init__(self, url: str, key: str) -> None:
        self._url, self._key = url, key

    def _ask(self, action: str, **fields) -> dict:
        return ask_script(self._url, {"key": self._key, "action": action, **fields})

    def keep(self, entry_id: str, entry: Entry) -> None:
        self._ask("keep", id=entry_id, entry={
            "asked": entry.asked.timestamp(), "visit": entry.visit,
            "outcome": entry.outcome, "question": entry.question})

    def kept(self) -> tuple[dict[str, Entry], datetime | None]:
        """Every question not reported yet, and when the last report was sent."""
        answer = self._ask("kept")
        entries = {i: Entry(_time(e["asked"]), e["visit"], e["outcome"], e["question"])
                   for i, e in answer["questions"].items()}
        return entries, _time(answer["reported"]) if answer["reported"] else None

    def forget(self, ids: list[str], reported: datetime) -> None:
        self._ask("forget", ids=ids, reported=reported.timestamp())


def _time(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, timezone.utc)


__all__ = ["ScriptStore"]
