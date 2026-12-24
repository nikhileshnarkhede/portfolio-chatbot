"""
booking.py - book a call with the real person, inside the conversation.

The clone asks for a time, checks the calendar, asks who is calling, repeats it
all and books on a yes. These turns are answered here and never reach the graph,
so a name or address is not sent to the model provider, `runs/` or the question
report.

Without a connected calendar, or when it can't be reached, the clone gives the
link of the booking page instead. Without that link there is nothing to show.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from portfolio_chatbot import call_booking, resume_mail
from portfolio_chatbot.config import AppConfig
from ui.components import report

KIND = "booking"
#: Free times are asked for again after this long. Booking always checks afresh.
FRESH_SECONDS = 60
OPTIONS_SHOWN = 6
MAX_PER_VISIT = 2
YES, CHANGE = "Yes, book it", "Pick another time"

log = logging.getLogger(__name__)

_MEETING = r"(?:call|meeting|interview|chat|time|slot|appointment)"
_BETWEEN = (r"(?:(?:a|an|the|your|some|me|us|in|for|quick|short|brief|intro|introductory|phone|"
            r"video|zoom|teams|screening|technical|first|\d+|min|mins|minute|minutes)[\s-]+)*")
_REQUEST = re.compile(
    rf"\b(?:book|schedule|arrange|set\s+up)\s+{_BETWEEN}{_MEETING}\b"
    r"(?!\s+(?:app|bot|system|tool|assistant|series|center|centre|scheduler)\b)"
    rf"|\b(?:hop|jump|get)\s+on\s+{_BETWEEN}call\b"
    rf"|\bavailable\s+for\s+{_BETWEEN}{_MEETING}\b"
    r"|\bwhen\s+are\s+you\s+(?:free|available)\s+(?:to\s+(?:talk|chat|meet)|for\s)",
    re.IGNORECASE)
#: "How did you schedule meetings?" is about the past, not a request.
_PAST = re.compile(r"\b(?:did|have)\s+you\b", re.IGNORECASE)


#: Only with a day or time next to it. "Are you available to start?" is about a job.
_FREE_THEN = re.compile(r"\bare\s+you\s+(?:free|available)\b(?!\s+to\s+(?:start|join|work|relocate))"
                        r"|\bbook\s+(?:me|it|you)\b", re.IGNORECASE)
_YES = re.compile(r"^\W*(?:yes|yep|yeah|sure|ok|okay|correct|confirm(?:ed)?|perfect|book it|"
                  r"go ahead|sounds good|looks good)\b", re.IGNORECASE)
_STOP = re.compile(r"^\W*(?:no\s+thanks?|never\s*mind|cancel|stop|forget it)\b", re.IGNORECASE)
_NO = re.compile(r"^\W*(?:no|nope|change|pick another|another time|different time)\b", re.IGNORECASE)

_NAMES = re.compile(r"\bname(?:'s| is)\b", re.IGNORECASE)


def is_request(text: str) -> bool:
    if _PAST.search(text):
        return False
    return bool(_REQUEST.search(text)) or bool(
        _FREE_THEN.search(text) and call_booking.understand(text, datetime.now()))


def available(cfg: AppConfig) -> bool:
    return bool(cfg.ui.booking and cfg.ui.booking.url)


def _connected() -> bool:
    return bool(os.environ.get(call_booking.SCRIPT_URL_ENV)
                and os.environ.get(call_booking.SCRIPT_KEY_ENV))


def link(cfg: AppConfig, css_class: str) -> str:
    """The button as HTML, or nothing. A new tab, because the portfolio shows
    this app in a small window."""
    if not available(cfg):
        return ""
    return (f'<a class="{css_class}" href="{escape(cfg.ui.booking.url)}" target="_blank" '
            f'rel="noopener">{escape(cfg.ui.booking.label)}</a>')


# ---------- where the exchange stands ----------

def _state() -> dict:
    return st.session_state.get("booking") or {}


def in_progress() -> bool:
    return bool(_state())


def forget() -> None:
    st.session_state.booking = None


def caption() -> str | None:
    """What the message box asks for right now."""
    return {"time": "Type a day and time, like Friday at 3 PM",
            "who": "Type your name and email address",
            "confirm": "Type yes, or another time"}.get(_state().get("stage"))


def options() -> list[str]:
    """Suggested replies for this step."""
    return list(_state().get("options", []))


def handles(cfg: AppConfig, text: str) -> bool:
    """Is this message part of booking a call, rather than a question?"""
    if not available(cfg):
        return False
    if is_request(text) or (in_progress() and _STOP.search(text)):
        return True
    stage = _state().get("stage")
    if stage is None or text.rstrip().endswith("?") and not _wish(text):
        return False
    if stage == "time" and "@" in text:
        return True   # an address must not go to the model, whatever the order
    if stage == "who":
        address = resume_mail.find_address(text)
        return ("@" in text or bool(call_booking.find_name(text, address)) or bool(_wish(text)))
    if stage == "confirm" and ("@" in text or _NAMES.search(text) or _YES.search(text) or _NO.search(text)):
        return True
    return bool(_wish(text))


def _zone() -> ZoneInfo:
    """The visitor's time zone, as their browser reports it."""
    if named := _state().get("zone"):
        return named
    try:
        return ZoneInfo(st.context.timezone)
    except Exception:   # not reported, or a name this machine doesn't know
        return ZoneInfo("America/Los_Angeles")


def _wish(text: str) -> call_booking.Wish:
    return call_booking.understand(text, datetime.now(_zone()))


# ---------- the turns ----------

def reply(cfg: AppConfig, text: str) -> None:
    """Answer one turn of the exchange and add it to the transcript."""
    st.session_state.transcript.append({"role": "user", "content": text, "kind": KIND})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
        status = st.empty()
        if _connected():
            status.markdown('<p class="clone-thinking">Checking my calendar</p>',
                            unsafe_allow_html=True)
        answer = _answer(cfg, text)
        status.markdown(answer)
    st.session_state.transcript.append({"role": "assistant", "content": answer, "kind": KIND})


def _link_line(cfg: AppConfig) -> str:
    return f"[{cfg.ui.booking.label}]({cfg.ui.booking.url})"


def _answer(cfg: AppConfig, text: str) -> str:
    if not _connected():
        return f"{cfg.ui.booking.reply}\n\n{_link_line(cfg)}"
    if in_progress() and _STOP.search(text):
        forget()
        return "No problem, nothing was booked. Ask me anything else."
    if st.session_state.get("calls_booked", 0) >= MAX_PER_VISIT:
        forget()
        return f"To book more calls, please use my calendar page.\n\n{_link_line(cfg)}"

    state, wish = _state(), _wish(text)
    try:
        if state.get("stage") == "confirm" and _YES.search(text) and not wish:
            return _book(cfg, state)
        about_them = "@" in text or _NAMES.search(text) or state.get("stage") == "who"
        if about_them and ("@" in text or not wish) and state and not (wish and wish.day):
            return _who(text, state)
        if "@" in text:
            _who(text, state)
            state = _state()
        return _when(cfg, wish, state)
    except call_booking.BookingRefused as refused:
        return _refused(cfg, refused.reason, state)
    except Exception as exc:
        # The type only: the text of an error can hold the script's address.
        log.error("Booking failed: %s", type(exc).__name__)
        forget()
        return ("I couldn't finish that in the chat just now. If you were confirming a call, "
                "check your inbox for an invitation first. Otherwise you can pick a time here."
                f"\n\n{_link_line(cfg)}")


def _openings(fresh: bool = False) -> call_booking.Openings:
    saved = st.session_state.get("openings")
    if fresh or not saved or time.monotonic() - saved[0] > FRESH_SECONDS:
        found = call_booking.openings(os.environ[call_booking.SCRIPT_URL_ENV].strip(),
                                      os.environ[call_booking.SCRIPT_KEY_ENV].strip())
        saved = st.session_state.openings = (time.monotonic(), found)
    return saved[1]


def _when(cfg: AppConfig, wish: call_booking.Wish, state: dict, fresh: bool = False) -> str:
    zone = wish.zone or _zone()
    free = _openings(fresh)
    if not free.starts:
        forget()
        return f"I have no free times in the chat right now.\n\n{_link_line(cfg)}"
    start, near = call_booking.match(wish, free, zone, OPTIONS_SHOWN)
    keep = {"zone": zone, "name": state.get("name"), "email": state.get("email")}
    if start:
        st.session_state.booking = {**keep, "stage": "who", "start": start}
        return _ask_who_or_confirm()

    shown = [call_booking.say(s) for s in near]
    st.session_state.booking = {**keep, "stage": "time", "options": shown}
    where = call_booking.zone_name(datetime.now(zone))
    if wish.day and wish.at:
        said = call_booking.say(datetime.combine(wish.day, wish.at, zone))
        return f"I can't do {said}. These times are free ({where}). You can also type another one."
    if wish.day and all(s.date() != wish.day for s in near):
        return (f"Nothing is free that day. These are the closest times ({where}). "
                "You can also type another one.")
    if wish:
        return f"These times are free ({where}). Pick one, or type another."
    return (f"Happy to. Calls are {free.minutes} minutes on Google Meet. What day and time suits "
            f"you? Here are some free times ({where}), or type your own, like \"Friday at 3 PM\".")


def _when_line(start: datetime) -> str:
    line = f"{call_booking.say(start)}, {call_booking.zone_name(start)}"
    here = start.astimezone(_openings().timezone)
    if here.utcoffset() != start.utcoffset():
        line += f" ({call_booking.say(here)} for me)"
    return line


def _who(text: str, state: dict) -> str:
    address = resume_mail.find_address(text)
    if "@" in text and not address:
        return ("I need one complete email address, like name@company.com. "
                "Could you type it again?")
    name = call_booking.find_name(text, address)
    if state.get("name") and not _NAMES.search(text):
        name = None   # "use jane@acme.com instead" corrects the address only
    st.session_state.booking = {**state, "name": name or state.get("name"),
                                "email": address or state.get("email")}
    if not state.get("start"):
        return "Thanks, I've noted that. Which day and time suits you?"
    return _ask_who_or_confirm()


def _ask_who_or_confirm() -> str:
    state = _state()
    line = _when_line(state["start"])
    if not state.get("name") and not state.get("email"):
        return (f"{line} is free. What's your name and email address? "
                "I'll only use them for this call.")
    if not state.get("email"):
        return f"Thanks, {state['name']}. What email address should the invitation go to?"
    if not state.get("name"):
        return "Thanks. And what's your name?"
    st.session_state.booking = {**state, "stage": "confirm", "options": [YES, CHANGE]}
    return (f"Shall I book this?\n\n**{line}**\n\n"
            f"{state['name']}, {state['email']}")


def _book(cfg: AppConfig, state: dict) -> str:
    start, name, email = state["start"], state["name"], state["email"]
    line = _when_line(start)
    call_booking.book(os.environ[call_booking.SCRIPT_URL_ENV].strip(),
                      os.environ[call_booking.SCRIPT_KEY_ENV].strip(), start, name, email)
    st.session_state.calls_booked = st.session_state.get("calls_booked", 0) + 1
    _tell_owner(cfg, name, email, start.astimezone(_openings().timezone))
    st.session_state.openings = None
    forget()
    return (f"Booked: **{line}**.\n\nGoogle is sending the invitation with the Meet link to "
            f"{email}. If you don't see it in a few minutes, please check spam.")


def _refused(cfg: AppConfig, reason: str, state: dict) -> str:
    if reason == "taken":
        try:
            again = _when(cfg, call_booking.Wish(day=state["start"].date()), state, fresh=True)
        except Exception as exc:
            log.error("Booking failed: %s", type(exc).__name__)
            again = _link_line(cfg)
        return f"Sorry, somebody just took that time. {again}"
    forget()
    if reason == "address":
        return ("That address already booked a call today, so please check its inbox for the "
                f"invitation. For another one, use my calendar page.\n\n{_link_line(cfg)}")
    return f"I can't book more calls in the chat today. Please pick a time here.\n\n{_link_line(cfg)}"


def _tell_owner(cfg: AppConfig, name: str, email: str, start: datetime) -> None:
    """Best effort: the call is already in the calendar."""
    settings = cfg.ui.question_report or cfg.ui.resume_email
    if not (settings and report.can_send(cfg)):
        return
    user = os.environ[resume_mail.SMTP_USER_ENV].strip()
    try:
        resume_mail.send(call_booking.owner_notice(name, email, start, user, cfg.ui.contact.email),
                         settings.smtp_host, settings.smtp_port, user,
                         os.environ[resume_mail.SMTP_PASSWORD_ENV])
    except Exception as exc:
        log.error("Booking notice failed: %s", type(exc).__name__)


__all__ = ["CHANGE", "KIND", "YES", "available", "caption", "forget", "handles", "in_progress",
           "is_request", "link", "options", "reply"]
