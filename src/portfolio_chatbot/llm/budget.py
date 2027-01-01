"""
budget.py - a daily limit, in dollars, on what Claude may cost.

Off until the app calls `set_daily`, so an eval run is never cut short. Once the
day's money is used up, `fallback.py` passes Claude over and Groq answers.

The most a call can cost is set aside before it starts, and replaced with the
real figure when that is known. An answer the visitor cuts off never reports its
tokens, and two visitors can ask at the same moment: either way the day ends at
or under the limit.

Counted in memory, so a restart of the app starts the day again. The spend limit
in the Claude Console is the one that holds whatever happens here.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import date, datetime, timezone

log = logging.getLogger(__name__)


class BudgetSpent(RuntimeError):
    """Today's money for Claude is used up."""


class Hold:
    """Money set aside for one call."""

    def __init__(self, budget: Budget, usd: float) -> None:
        self._budget, self._usd = budget, usd

    def settle(self, usd: float) -> None:
        """Replace what was set aside with what the call cost."""
        self._budget._add(usd - self._usd)
        self._usd = usd


class Budget:
    """One count for the whole app. Days are UTC. Safe across threads."""

    def __init__(self, today: Callable[[], date] | None = None) -> None:
        self._today = today or (lambda: datetime.now(timezone.utc).date())
        self._lock = threading.Lock()
        self._daily: float | None = None
        self._day: date | None = None
        self._spent = 0.0
        self._told = False

    def set_daily(self, usd: float | None) -> None:
        """None is no limit."""
        self._daily = usd

    def hold(self, usd: float) -> Hold:
        """Set aside the most a call can cost. Raises `BudgetSpent` if that is not left."""
        with self._lock:
            if self._day != self._today():
                self._day, self._spent, self._told = self._today(), 0.0, False
            if self._daily is not None and self._spent + usd > self._daily:
                if not self._told:
                    log.warning("Claude's budget of $%.2f for today is used up", self._daily)
                    self._told = True
                raise BudgetSpent(f"Claude's budget of ${self._daily:.2f} for today is used up")
            self._spent += usd
        return Hold(self, usd)

    def _add(self, usd: float) -> None:
        with self._lock:
            # A call that began before midnight gives back money of the day before.
            self._spent = max(0.0, self._spent + usd)


claude = Budget()

__all__ = ["Budget", "BudgetSpent", "Hold", "claude"]
