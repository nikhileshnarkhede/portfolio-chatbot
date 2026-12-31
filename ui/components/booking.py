"""
booking.py - book a call with the real person, inside the conversation.

The clone asks for a time, checks the calendar, asks who is calling and emails
them a code. Typing the code back books the call, always on Google Meet. An
address proven once in a visit needs only a yes. These turns are answered here and never reach the graph,
so a name or address is not sent to the model provider, `runs/` or the question
report.

Without a connected calendar and a sending account, or when it can't be reached, the clone gives the
link of the booking page instead. Without that link there is nothing to show.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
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
YES, CHANGE, RESEND = "Yes, book it", "Pick another time", "Send a new code"

#: Code emails share Gmail's daily limit with the resume, and must not be a way
#: to fill a stranger's inbox.
CODE_MINUTES = 10
CODE_TRIES = 5
CODES_PER_VISIT = 4
CODES_PER_ADDRESS = 3
CODES_PER_DAY = 40
MEET_ONLY = "My calls are on Google Meet only."
NOT_BOOKED = ("Nothing is booked in this chat yet, so no invitation was sent from here. If you booked "
              "earlier, look for a Google Calendar email, also in spam.")

log = logging.getLogger(__name__)

_MEETING = r"(?:call|meet|meeting|interview|chat|time|slot|appointment)"
_START = r"\s+to\s+(?:start|join|work|relocate)"
_BETWEEN = (r"(?:(?:a|an|the|your|some|me|us|in|for|quick|short|brief|intro|introductory|phone|"
            r"video|zoom|teams|skype|webex|whatsapp|facetime|google|meet|screening|technical|first|\d+|min|mins|minute|minutes)[\s-]+)*")
_REQUEST = re.compile(
    # Also "shedule" and "schemt", but not "scheduled" or "scheduling".
    r"\b(?:book|arrange|set\s+up|(?!\w+(?:ed|ing|er)\b)(?:sch[ed]|shed)[a-z]+)\s+"
    rf"{_BETWEEN}{_MEETING}\b"
    r"(?!\s+(?:app|bot|system|tool|assistant|series|center|centre|scheduler)\b)"
    rf"|\b(?:hop|jump|get)\s+on\s+{_BETWEEN}call\b"
    rf"|\b(?:can|could|shall)\s+we\s+(?:do|have)\s+{_BETWEEN}(?:call|meeting|interview)\b"
    r"|\b(?:can|could|will|would)\s+you\s+(?:call|phone|ring)\s+me\b"
    rf"|\bavailable\s+for\s+{_BETWEEN}{_MEETING}\b"
    r"|\bwhen\s+are\s+you\s+(?:free|available)\s+(?:to\s+(?:talk|chat|meet)|for\s)"
    rf"|\bwhen\s+(?:are\s+you|you\s+are|you.?re)\s+free\b(?!{_START})"
    r"|\b(?:want|like|love|need|wanna)\s+(?:to\s+)?(?:meet(?:\s+with)?|(?:talk|speak)\s+(?:to|with)"
    r"|chat\s+with)\s+(?:you|him|her|them)\b"
    r"|\b(?:can|could|shall)\s+(?:we\s+meet|i\s+(?:meet|(?:talk|speak)\s+(?:to|with)|chat\s+with)"
    r"\s+you)\b"
    r"|\blet.?s\s+(?:meet|(?:talk|chat)(?!\s+about))\b",
    re.IGNORECASE)
#: What the microphone makes of "book a call": "look a call", "book a car".
_MISHEARD = re.compile(
    r"\b(?:(?:look|brook|hook|buck|cook|booker)\s+(?:an?\s+)?call"
    r"|(?:book|schedule)\s+an?\s+(?:car|cold|cole?|coal|goal|caul|core))\b", re.IGNORECASE)
#: "How did you schedule meetings?" is about the past, not a request.
_PAST = re.compile(r"\b(?:did|have)\s+you\b", re.IGNORECASE)


#: Only with a day or time next to it. "Are you available to start?" is about a job.
_FREE_THEN = re.compile(rf"\bare\s+you\s+(?:free|available)\b(?!{_START})"
                        r"|\bbook\s+(?:me|it|you)\b", re.IGNORECASE)
#: "Today 7pm book": one of these words beside a time on the clock.
_CALL_WORD = re.compile(r"\b(?:book|call|meet|meeting|interview|appointment)\b", re.IGNORECASE)
_CLOCK = re.compile(r"\d\s*[ap]\.?m\b|\b\d{1,2}:\d{2}\b|\b(?:noon|midday)\b", re.IGNORECASE)
#: A day and a time and little else is an answer to "when", also after a detour.
_ONLY_A_TIME_WORDS = 6
#: "Is it booked?" and "I got no invite". The model can't know, so it must not answer.
_ABOUT_BOOKING = re.compile(
    r"\b(?:invi?te?|invitation|meet|meeting|call)\s+link\b"
    r"|\b(?:receiv\w*|get|got|gotten|send|sent|resend|see|where)\b.{0,30}\b(?:invi?te?|invitation)\b"
    r"|\b(?:invi?te?|invitation)\b.{0,30}\b(?:receiv\w*|arriv\w*|come|came|sent)\b"
    r"|\b(?:is|was|did)\s+(?:(?:the|my|our|this)\s+)?(?:booking|call|meeting|appointment|it)\s+"
    r"(?:done|booked|confirmed|scheduled|go\s+through)\b", re.IGNORECASE)
#: Nothing but "done" or "ok do it": the visitor thinks this step is finished.
_GO_ON = r"(?:yes|ok|okay|sure|done|confirm(?:ed)?|do|book|check|send|it|now|please|then)"
_NUDGE = re.compile(rf"\W*{_GO_ON}(?:\W+{_GO_ON})*\W*", re.IGNORECASE)
_YES = re.compile(r"^\W*(?:yes|yep|yeah|sure|ok|okay|correct|confirm(?:ed)?|perfect|book it|do it|"
                  r"go ahead|sounds good|looks good)\b", re.IGNORECASE)
_STOP = re.compile(r"^\W*(?:no\s+thanks?|never\s*mind|cancel|stop|forget it)\b", re.IGNORECASE)
_NO = re.compile(r"^\W*(?:no|nope|change|pick another|another time|different time)\b", re.IGNORECASE)

#: Any other way to talk. Asked for in the middle of booking, it must not reach
#: the model, which could agree to it.
_OTHER_WAY = re.compile(
    r"\b(?:zoom|skype|webex|whats\s?app|face\s?time|in[\s-]person|(?:call|phone|ring)\s+me"
    r"|(?:a|by|on|over|use|using|via|microsoft|ms)\s+(?:quick\s+|short\s+)?"
    r"(?:the\s+)?(?:teams|phone|slack|discord|telegram))\b", re.IGNORECASE)
_CODE = re.compile(r"(?<!\d)\d{3}[\s-]?\d{3}(?!\d)")
_NEW_CODE = re.compile(
    r"\b(?:new|another|the|my|a|any)\s+code\b|\bre-?send\b|\bsend\s+(?:it\s+)?again\b"
    r"|\b(?:didn.?t|did\s+not|haven.?t|not)\s+(?:get|got|receive|received|arrive)",
    re.IGNORECASE)
_NAMES = re.compile(r"\bname(?:'s| is)\b", re.IGNORECASE)


def is_request(text: str) -> bool:
    if _PAST.search(text):
        return False
    if _REQUEST.search(text) or _MISHEARD.search(text):
        return True
    wish = call_booking.understand(text, datetime.now())
    if _CALL_WORD.search(text) and _CLOCK.search(text):
        return True
    only_a_time = wish.day and wish.at and len(text.split()) <= _ONLY_A_TIME_WORDS
    return bool(only_a_time or _FREE_THEN.search(text) and wish)


def available(cfg: AppConfig) -> bool:
    return bool(cfg.ui.booking and cfg.ui.booking.url)


def _connected(cfg: AppConfig) -> bool:
    """A calendar to book in, and an account to email the code from."""
    return bool(os.environ.get(call_booking.SCRIPT_URL_ENV)
                and os.environ.get(call_booking.SCRIPT_KEY_ENV)
                and _mail_settings(cfg) and report.can_send(cfg))


def _mail_settings(cfg: AppConfig):
    return cfg.ui.question_report or cfg.ui.resume_email


def _send(cfg: AppConfig, message) -> None:
    settings = _mail_settings(cfg)
    resume_mail.send(message, settings.smtp_host, settings.smtp_port,
                     os.environ[resume_mail.SMTP_USER_ENV].strip(),
                     os.environ[resume_mail.SMTP_PASSWORD_ENV])


@st.cache_resource(show_spinner=False)
def _code_limiter() -> resume_mail.SendLimiter:
    """One counter for every visitor, kept until the app restarts."""
    return resume_mail.SendLimiter(CODES_PER_DAY, per_address=CODES_PER_ADDRESS)


#: What a click on the button asks in the chat.
OPENING = "Can we book a call?"
#: The button is a link inside HTML, which Streamlit can't listen to. This hands
#: its click to a hidden Streamlit button. Without that button, or without
#: JavaScript, the link opens the booking page.
_CLICK_SCRIPT = """<script>
if (!window.callButton) {
  window.callButton = true;
  document.addEventListener('click', (event) => {
    const link = event.target.closest('a.person-call, a.ask-call');
    const start = document.querySelector('.st-key-start_booking button:not([disabled])');
    if (!link || !start) return;
    event.preventDefault();
    link.closest('details')?.removeAttribute('open');
    start.click();
  });
}
</script>"""


def start_in_chat(cfg: AppConfig, on_click) -> None:
    """Let the Book a call links start here, where the address gets checked."""
    if available(cfg) and _connected(cfg):
        with st.container(key="start_booking"):
            st.button(OPENING, key="start_booking_button", on_click=on_click, args=(OPENING,))
            st.html(_CLICK_SCRIPT, unsafe_allow_javascript=True)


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
    st.session_state.booking_code = None


def caption() -> str | None:
    """What the message box asks for right now."""
    return {"time": "Type a day and time, like Friday at 3 PM",
            "who": "Type your name and email address",
            "code": "Type the 6-digit code from the email",
            "confirm": "Type yes, or another time"}.get(_state().get("stage"))


def options() -> list[str]:
    """Suggested replies for this step."""
    return list(_state().get("options", []))


def handles(cfg: AppConfig, text: str) -> bool:
    """Is this message part of booking a call, rather than a question?"""
    if not available(cfg):
        return False
    if (is_request(text) or _ABOUT_BOOKING.search(text)
            or in_progress() and (_STOP.search(text) or _NUDGE.fullmatch(text))):
        return True
    stage = _state().get("stage")
    if stage and _OTHER_WAY.search(text):
        return True
    if stage == "code" and (_CODE.search(text) or _NEW_CODE.search(text)):
        return True
    if stage is None or text.rstrip().endswith("?") and not _wish(text):
        return False
    if stage == "time" and "@" in text:
        return True   # an address must not go to the model, whatever the order
    if stage == "who":
        address = resume_mail.find_address(text)
        return ("@" in text or bool(call_booking.find_name(text, address)) or bool(_wish(text)))
    if stage in ("confirm", "code") and (
            "@" in text or any(p.search(text) for p in (_NAMES, _YES, _NO))):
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
        if _connected(cfg):
            status.markdown('<p class="clone-thinking">Checking my calendar</p>',
                            unsafe_allow_html=True)
        answer = _answer(cfg, text)
        status.markdown(answer)
    st.session_state.transcript.append({"role": "assistant", "content": answer, "kind": KIND})


def _link_line(cfg: AppConfig) -> str:
    return f"[{cfg.ui.booking.label}]({cfg.ui.booking.url})"


def _answer(cfg: AppConfig, text: str) -> str:
    answer = _step(cfg, text)
    other = _OTHER_WAY.search(text) and "@" not in text and not answer.startswith("Booked")
    return f"{MEET_ONLY} {answer}" if other else answer


def _step(cfg: AppConfig, text: str) -> str:
    if not _connected(cfg):
        return f"{cfg.ui.booking.reply}\n\n{_link_line(cfg)}"
    if in_progress() and _STOP.search(text):
        forget()
        return "No problem, nothing was booked. Ask me anything else."
    if _ABOUT_BOOKING.search(text) and not in_progress() and not is_request(text):
        if last := st.session_state.get("last_call"):
            return last
    if st.session_state.get("calls_booked", 0) >= MAX_PER_VISIT:
        forget()
        return f"To book more calls, please use my calendar page.\n\n{_link_line(cfg)}"

    state, wish = _state(), _wish(text)
    try:
        if state.get("stage") == "code" and "@" not in text:
            if typed := _CODE.search(text):
                return _check_code(cfg, typed.group(0), state)
            if _NEW_CODE.search(text):
                return _ask_who_or_confirm(cfg, new_code=True)
            if (_YES.search(text) or _NUDGE.fullmatch(text)) and not wish:
                return _ask_who_or_confirm(cfg)
        if state.get("start") and _OTHER_WAY.search(text) and "@" not in text and not wish:
            return _ask_who_or_confirm(cfg)
        if _ABOUT_BOOKING.search(text) and "@" not in text and not wish:
            if state.get("start"):
                return f"It isn't booked yet. {_ask_who_or_confirm(cfg)}"
            return f"{NOT_BOOKED} {_when(cfg, wish, state)}"
        if state.get("stage") == "confirm" and _YES.search(text) and not wish:
            return _book(cfg, state)
        if state.get("start") and _NUDGE.fullmatch(text):
            return _ask_who_or_confirm(cfg)
        about_them = "@" in text or _NAMES.search(text) or state.get("stage") == "who"
        if about_them and ("@" in text or not wish) and state and not (wish and wish.day):
            return _who(cfg, text, state)
        if "@" in text:
            _who(cfg, text, state)
            state = _state()
        return _when(cfg, wish, state)
    except resume_mail.BadAddress:
        st.session_state.booking = {**_state(), "stage": "who", "email": None, "options": []}
        return "The mail server didn't accept that address. Could you check it and type it again?"
    except resume_mail.LimitReached:
        forget()
        return ("I can't email more codes right now. You can pick a time on my calendar page."
                f"\n\n{_link_line(cfg)}")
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
        return _ask_who_or_confirm(cfg)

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


def _who(cfg: AppConfig, text: str, state: dict) -> str:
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
    return _ask_who_or_confirm(cfg)


def _ask_who_or_confirm(cfg: AppConfig, new_code: bool = False) -> str:
    """Ask for whatever is still missing: the name, the address, its code or a yes."""
    state = _state()
    line = _when_line(state["start"])
    if not state.get("name") and not state.get("email"):
        return (f"{line} is free. What's your name and email address? "
                "I'll only use them for this call.")
    if not state.get("email"):
        return f"Thanks, {state['name']}. What email address should the invitation go to?"
    if not state.get("name"):
        return "Thanks. And what's your name?"
    details = f"**{line}**, on Google Meet\n\n{state['name']}, {state['email']}"
    if state["email"] in st.session_state.get("proven", ()):
        st.session_state.booking = {**state, "stage": "confirm", "options": [YES, CHANGE]}
        return f"Shall I book this?\n\n{details}"

    sent = st.session_state.get("booking_code")
    if new_code or not sent or sent["email"] != state["email"] or _expired(sent):
        _email_code(cfg, state["email"])
    st.session_state.booking = {**state, "stage": "code", "options": [RESEND, CHANGE]}
    return (f"{details}\n\nI emailed a 6-digit code to {state['email']}. Type it here and the "
            "call is booked. If you don't see it, please check spam.")


def _expired(sent: dict) -> bool:
    return time.monotonic() - sent["at"] > CODE_MINUTES * 60


def _email_code(cfg: AppConfig, email: str) -> None:
    count = st.session_state.get("codes_sent", 0)
    if count >= CODES_PER_VISIT:
        raise resume_mail.LimitReached("visit")
    _code_limiter().reserve(email)
    code, contact = f"{secrets.randbelow(10**6):06}", cfg.ui.contact
    try:
        _send(cfg, call_booking.code_message(
            code, CODE_MINUTES, contact.name, os.environ[resume_mail.SMTP_USER_ENV].strip(),
            contact.email, email))
    except Exception:
        _code_limiter().release(email)
        raise
    st.session_state.codes_sent = count + 1
    st.session_state.booking_code = {"email": email, "code": code, "at": time.monotonic(),
                                     "tries": 0}


def _check_code(cfg: AppConfig, typed: str, state: dict) -> str:
    sent = st.session_state.get("booking_code")
    if not sent or sent["email"] != state["email"] or _expired(sent):
        return f"That code has expired. Choose \"{RESEND}\" and I'll email another one."
    if sent["tries"] >= CODE_TRIES:
        return (f"That's too many tries with this code. Choose \"{RESEND}\" and I'll email "
                "another one.")
    sent["tries"] += 1
    if not hmac.compare_digest(re.sub(r"\D", "", typed), sent["code"]):
        return "That isn't the code I sent. Could you check the newest email and type it again?"
    st.session_state.booking_code = None
    st.session_state.proven = {*st.session_state.get("proven", ()), state["email"]}
    return _book(cfg, state)


def _book(cfg: AppConfig, state: dict) -> str:
    start, name, email = state["start"], state["name"], state["email"]
    line = _when_line(start)
    meet = call_booking.book(os.environ[call_booking.SCRIPT_URL_ENV].strip(),
                             os.environ[call_booking.SCRIPT_KEY_ENV].strip(), start, name, email)
    st.session_state.calls_booked = st.session_state.get("calls_booked", 0) + 1
    _tell_owner(cfg, name, email, start.astimezone(_openings().timezone), meet)
    st.session_state.openings = None
    forget()
    where = f"\n\nGoogle Meet: [{meet.removeprefix('https://')}]({meet})" if meet else ""
    st.session_state.last_call = (
        f"Your call is booked: **{line}**.{where}\n\nThe invitation went to {email}. If you don't "
        "see it, please check spam for an email from Google Calendar.")
    return (f"Booked: **{line}**.{where}\n\nGoogle is sending the invitation with the Meet link "
            f"to {email}. If you don't see it in a few minutes, please check spam.")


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
    if reason == "meet":
        return ("Google didn't give me a Meet link just now, so nothing is booked. Please try again "
                f"in a few minutes, or pick a time here.\n\n{_link_line(cfg)}")
    return f"I can't book more calls in the chat today. Please pick a time here.\n\n{_link_line(cfg)}"


def _tell_owner(cfg: AppConfig, name: str, email: str, start: datetime, meet: str) -> None:
    """Best effort: the call is already in the calendar."""
    user = os.environ[resume_mail.SMTP_USER_ENV].strip()
    try:
        _send(cfg, call_booking.owner_notice(name, email, start, meet, user, cfg.ui.contact.email))
    except Exception as exc:
        log.error("Booking notice failed: %s", type(exc).__name__)


__all__ = ["CHANGE", "KIND", "RESEND", "YES", "available", "caption", "forget", "handles", "in_progress",
           "is_request", "link", "options", "reply",
           "start_in_chat"]
