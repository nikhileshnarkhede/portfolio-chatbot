"""
call_booking.py - find a time for a call and book it in the owner's calendar.

No model is involved: what a visitor types is read here with patterns, and their
name and address never reach the model provider or `runs/`.

The calendar sits behind a small script in the owner's Google account
(`integrations/google-calendar/`). It says which times are free and books one,
and enforces the hours, the notice and the daily limit
itself. The address and key of that script come from the environment or Streamlit
secrets (`BOOKING_SCRIPT_URL`, `BOOKING_SCRIPT_KEY`), never from config.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from email.message import EmailMessage
from email.utils import formataddr
from zoneinfo import ZoneInfo

SCRIPT_URL_ENV = "BOOKING_SCRIPT_URL"
SCRIPT_KEY_ENV = "BOOKING_SCRIPT_KEY"
SCRIPT_URL_PREFIX = "https://script.google.com/"
TIMEOUT_SECONDS = 45
MEET_PREFIX = "https://meet.google.com/"
MAX_NAME = 60


class BookingRefused(Exception):
    """The script said no. `reason` is "taken", "address", "limit" or "meet"."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------- the calendar ----------

@dataclass(frozen=True)
class Openings:
    starts: tuple[datetime, ...]
    minutes: int
    timezone: ZoneInfo


def ask_script(url: str, payload: dict) -> dict:
    """One request to the script. `question_store.py` uses it too."""
    if not url.startswith(SCRIPT_URL_PREFIX):
        raise ValueError(f"{SCRIPT_URL_ENV} must start with {SCRIPT_URL_PREFIX}")
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        answer = json.loads(response.read())
    reason = answer.get("error")
    if reason in ("taken", "address", "limit", "meet"):
        raise BookingRefused(reason)
    if reason:
        raise RuntimeError(f"booking script: {reason}")
    return answer


def openings(url: str, key: str) -> Openings:
    answer = ask_script(url, {"key": key, "action": "free"})
    zone = ZoneInfo(answer["timezone"])
    return Openings(tuple(datetime.fromtimestamp(s, zone) for s in answer["free"]),
                    int(answer["minutes"]), zone)


def book(url: str, key: str, start: datetime, name: str, email: str) -> str:
    """Book it. Returns the Google Meet link."""
    answer = ask_script(url, {"key": key, "action": "book", "start": int(start.timestamp()),
                              "name": name, "email": email})
    meet = str(answer.get("meet", ""))
    return meet if re.fullmatch(re.escape(MEET_PREFIX) + r"[a-z-]+", meet) else ""


def code_message(code: str, minutes: int, sender_name: str, sender: str, reply_to: str,
                 recipient: str, purpose: str = "book a call") -> EmailMessage:
    """Proves the address is the visitor's. Nothing they typed is in it, so it
    can't carry somebody's message to a stranger."""
    message = EmailMessage()
    message["Subject"] = f"{code} is your code to {purpose}"
    message["From"] = formataddr((sender_name, sender))
    message["Reply-To"] = reply_to
    message["To"] = recipient
    message.set_content(f"Your code is {code}\n\n"
                        f"Type it in the chat with {sender_name}'s AI clone to {purpose}. "
                        f"It works for {minutes} minutes.\n\n"
                        "If you didn't ask for this, you can ignore this email.")
    return message


def owner_notice(name: str, email: str, start: datetime, meet: str, sender: str,
                 recipient: str) -> EmailMessage:
    """Tells the owner. Google only writes to the guest."""
    message = EmailMessage()
    message["Subject"] = f"New call booked: {say(start)}"
    message["From"] = sender
    message["To"] = recipient
    message["Reply-To"] = email
    message.set_content(f"{name} ({email}) booked a call through your chatbot.\n\n"
                        f"{say(start)}, {zone_name(start)}\n\n"
                        + (f"Google Meet: {meet}\n\n" if meet else "")
                        + "It is in your Google Calendar.")
    return message


# ---------- what the visitor typed ----------

@dataclass(frozen=True)
class Wish:
    """A time as far as it was given. `part` is morning, afternoon or evening."""
    day: date | None = None
    at: time | None = None
    part: str | None = None
    zone: tzinfo | None = None

    def __bool__(self) -> bool:
        return bool(self.day or self.at or self.part)


_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_PARTS = {"morning": (0, 12), "afternoon": (12, 17), "evening": (17, 24)}
_ZONES = {
    **dict.fromkeys(("pacific", "pt", "pst", "pdt"), "America/Los_Angeles"),
    **dict.fromkeys(("mountain", "mt", "mst", "mdt"), "America/Denver"),
    **dict.fromkeys(("central", "ct", "cst", "cdt"), "America/Chicago"),
    **dict.fromkeys(("eastern", "et", "est", "edt"), "America/New_York"),
    **dict.fromkeys(("utc", "gmt"), "UTC"), **dict.fromkeys(("bst", "uk"), "Europe/London"),
    **dict.fromkeys(("cet", "cest"), "Europe/Paris"), "ist": "Asia/Kolkata",
}
_WEEKDAY = re.compile(r"\b(?:(this|next)\s+)?(mon|tue|wed|thu|fri|sat|sun)"
                      r"(?:day|s|sday|nesday|r|rs|rsday|urday)?\b", re.IGNORECASE)
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_MONTH_DAY = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*(?::|am|pm))",
                        re.IGNORECASE)
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b", re.IGNORECASE)
_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(?:20)?\d{2})?\b")
_ISO = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")
#: The microphone writes half past eleven as "11.30 a.m.".
_CLOCK = re.compile(r"(?<!\d\.)\b(\d{1,2})(?:[:.]([0-5]\d))?\s*([ap])\.?m\b", re.IGNORECASE)
_CLOCK_24 = re.compile(r"(?:\b|(?P<dot>\b(?:at|around|by)\s+))([01]?\d|2[0-3])(?(dot)[:.]|:)([0-5]\d)\b",
                       re.IGNORECASE)
_BARE_HOUR = re.compile(r"\b(?:at|around|by)\s+(\d{1,2})\b(?!\s*[/:-])|^\W*(\d{1,2})\W*$",
                        re.IGNORECASE)
_ZONE = re.compile(rf"\b({'|'.join(_ZONES)})\b", re.IGNORECASE)


def understand(text: str, now: datetime) -> Wish:
    """Read a day and a time. `now` is in the visitor's time zone."""
    at = _time_in(text)
    zone = _ZONE.search(text)
    part = next((p for p in _PARTS if re.search(rf"\b{p}\b", text, re.IGNORECASE)), None)
    named = ZoneInfo(_ZONES[zone.group(1).lower()]) if zone else None
    today = now.astimezone(named).date() if named else now.date()
    return Wish(_day_in(text, today), at, part if at is None else None, named)


def _time_in(text: str) -> time | None:
    if found := _CLOCK.search(text):
        hour = int(found[1])
        if 1 <= hour <= 12:
            return time(hour % 12 + (12 if found[3].lower() == "p" else 0), int(found[2] or 0))
    if re.search(r"\b(?:noon|midday)\b", text, re.IGNORECASE):
        return time(12)
    if found := _CLOCK_24.search(text):
        return time(_daytime(int(found[2]), found[2]), int(found[3]))
    if found := _BARE_HOUR.search(text):
        hour = int(found[1] or found[2])
        if hour <= 23:
            return time(_daytime(hour))
    return None


def _daytime(hour: int, written: str = "") -> int:
    """`at 3` means the afternoon. The visitor sees the full time before booking."""
    return hour + 12 if 1 <= hour <= 7 and not written.startswith("0") else hour


def _day_in(text: str, today: date) -> date | None:
    try:
        if found := _ISO.search(text):
            return date(int(found[1]), int(found[2]), int(found[3]))
        if found := _MONTH_DAY.search(text):
            return _coming(_month(found[1]), int(found[2]), today)
        if found := _DAY_MONTH.search(text):
            return _coming(_month(found[2]), int(found[1]), today)
        if found := _NUMERIC.search(text):
            return _coming(int(found[1]), int(found[2]), today)
    except ValueError:
        return None   # 31 February, or 25/12 written the other way round
    if re.search(r"\bday after tomorrow\b", text, re.IGNORECASE):
        return today + timedelta(days=2)
    if re.search(r"\b(?:tomorrow|tmrw|tmr)\b", text, re.IGNORECASE):
        return today + timedelta(days=1)
    if re.search(r"\b(?:today|tonight)\b", text, re.IGNORECASE):
        return today
    if re.search(r"\bnext week\b", text, re.IGNORECASE):
        return today + timedelta(days=7 - today.weekday())
    if found := _WEEKDAY.search(text):
        wanted = next(i for i, d in enumerate(_DAYS) if d.startswith(found[2].lower()))
        ahead = (wanted - today.weekday()) % 7
        if (found[1] or "").lower() == "next":
            # The one in next week, counting weeks from Monday.
            ahead = 7 - today.weekday() + wanted
        return today + timedelta(days=ahead)
    return None


def _month(name: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(name.lower()))


def _coming(month: int, day: int, today: date) -> date:
    this_year = date(today.year, month, day)
    return this_year if this_year >= today else date(today.year + 1, month, day)


_NAME_LEAD = re.compile(r"^\W*(?:(?:hi|hello|hey|sure|ok|okay|yes)\b[\s,!.]*)*"
                        r"(?:(?:my name is|my name's|name is|name|i am|i'm|this is|it's|it is)\b"
                        r"[\s:]*)?", re.IGNORECASE)
_NAME_TAIL = re.compile(r"\b(?:(?:and|with)\s+)?(?:my\s+)?(?:e-?mail|address)\b.*$|\b(?:and|at)\s*$",
                        re.IGNORECASE)

#: A short question instead of a name means the visitor moved on.
_NOT_A_NAME = re.compile(r"(?:tell|show|what|which|who|how|why|when|where|can|could|do|does|did|"
                         r"are|is|book|schedule|set|use|send|explain|describe|list|summari[sz]e|give|let)\b", re.IGNORECASE)


def find_name(text: str, address: str | None = None) -> str | None:
    """The visitor's name, once the address is taken out. None if unclear."""
    if address:
        text = re.sub(rf"[<(]?{re.escape(address)}[>)]?", " ", text, flags=re.IGNORECASE)
    text = _NAME_LEAD.sub("", " ".join(text.replace("\u2019", "'").split()), count=1)
    text = _NAME_TAIL.sub("", text).strip(" ,.;:|-")
    ok = (not _NOT_A_NAME.match(text) and 0 < len(text) <= MAX_NAME and len(text.split()) <= 5
          and all(c.isalpha() or c in " .'-" for c in text) and any(c.isalpha() for c in text))
    return text if ok else None


# ---------- matching the two ----------

def match(wish: Wish, free: Openings, zone: tzinfo, shown: int) -> tuple[datetime | None,
                                                                        list[datetime]]:
    """The opening that was asked for, or None and the nearest ones instead."""
    zone = wish.zone or zone
    starts = [s.astimezone(zone) for s in free.starts]
    low, high = _PARTS.get(wish.part or "", (0, 24))
    pool = [s for s in starts if low <= s.hour < high]

    if wish.day:
        same_day = [s for s in pool if s.date() == wish.day]
        if wish.at:
            exact = next((s for s in same_day if s.time() == wish.at), None)
            if exact:
                return exact, []
            same_day.sort(key=lambda s: abs(_minutes(s.time()) - _minutes(wish.at)))
            if same_day:
                return None, sorted(same_day[:shown])
        if same_day:
            return None, _spread(same_day, shown)
        pool = [s for s in pool if s.date() > wish.day] or pool
    if wish.at:
        return None, [s for s in pool if s.time() == wish.at][:shown]
    days = list(dict.fromkeys(s.date() for s in pool))[:3]
    each = max(1, shown // 3)
    return None, [s for d in days for s in _spread([s for s in pool if s.date() == d], each)]


def _minutes(at: time) -> int:
    return at.hour * 60 + at.minute


def _spread(items: list[datetime], count: int) -> list[datetime]:
    """A few from across the whole range, first and last included."""
    if len(items) <= count:
        return items
    if count == 1:
        return items[:1]
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def say(start: datetime) -> str:
    """`Fri, Jan 1, 3:00 PM`. `understand` reads this back."""
    return f"{start:%a, %b} {start.day}, {start.hour % 12 or 12}:{start:%M %p}"


def zone_name(start: datetime) -> str:
    """`Pacific Time`, or the city when the zone has no familiar name."""
    key = getattr(start.tzinfo, "key", "UTC")
    known = {"America/Los_Angeles": "Pacific Time", "America/Denver": "Mountain Time",
             "America/Chicago": "Central Time", "America/New_York": "Eastern Time",
             "Asia/Kolkata": "India time", "Asia/Calcutta": "India time", "UTC": "UTC"}
    return known.get(key) or f"{key.rsplit('/', 1)[-1].replace('_', ' ')} time"


__all__ = ["BookingRefused", "Openings", "SCRIPT_KEY_ENV", "SCRIPT_URL_ENV", "Wish", "book",
           "code_message", "find_name", "match", "openings", "owner_notice", "say", "understand", "zone_name"]
