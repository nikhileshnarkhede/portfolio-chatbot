"""
codes.py - prove that an address is the visitor's, with a code sent to it.

Booking a call and keeping a conversation both need this, so an address proven for
one is proven for the other, for the rest of the visit.
"""

from __future__ import annotations

import hmac
import os
import re
import secrets
import time

import streamlit as st

from portfolio_chatbot import call_booking, resume_mail
from portfolio_chatbot.config import AppConfig

RESEND = "Send a new code"
#: Code emails share Gmail's daily limit with the resume, and must not be a way
#: to fill a stranger's inbox.
CODE_MINUTES = 10
CODE_TRIES = 5
CODES_PER_VISIT = 4
CODES_PER_ADDRESS = 3
CODES_PER_DAY = 80

CODE = re.compile(r"(?<!\d)\d{3}[\s-]?\d{3}(?!\d)")
NEW_CODE = re.compile(
    r"\b(?:new|another|the|my|a|any)\s+code\b|\bre-?send\b|\bsend\s+(?:it\s+)?again\b"
    r"|\b(?:didn.?t|did\s+not|haven.?t|not)\s+(?:get|got|receive|received|arrive)",
    re.IGNORECASE)


@st.cache_resource(show_spinner=False)
def _limiter() -> resume_mail.SendLimiter:
    """One counter for every visitor, kept until the app restarts."""
    return resume_mail.SendLimiter(CODES_PER_DAY, per_address=CODES_PER_ADDRESS)


def mail_settings(cfg: AppConfig):
    return cfg.ui.question_report or cfg.ui.resume_email


def send_mail(cfg: AppConfig, message) -> None:
    settings = mail_settings(cfg)
    resume_mail.send(message, settings.smtp_host, settings.smtp_port,
                     os.environ[resume_mail.SMTP_USER_ENV].strip(),
                     os.environ[resume_mail.SMTP_PASSWORD_ENV])


def _expired(sent: dict) -> bool:
    return time.monotonic() - sent["at"] > CODE_MINUTES * 60


def proven(email: str) -> bool:
    return email in st.session_state.get("proven", ())


def waiting(email: str) -> bool:
    """Is a code for this address out that still works?"""
    sent = st.session_state.get("email_code")
    return bool(sent and sent["email"] == email and not _expired(sent))


def forget() -> None:
    st.session_state.email_code = None


def send(cfg: AppConfig, email: str, purpose: str) -> None:
    """Raises `LimitReached`, `BadAddress`, or whatever the mail server raised."""
    count = st.session_state.get("codes_sent", 0)
    if count >= CODES_PER_VISIT:
        raise resume_mail.LimitReached("visit")
    _limiter().reserve(email)
    code, contact = f"{secrets.randbelow(10**6):06}", cfg.ui.contact
    try:
        send_mail(cfg, call_booking.code_message(
            code, CODE_MINUTES, contact.name, os.environ[resume_mail.SMTP_USER_ENV].strip(),
            contact.email, email, purpose))
    except Exception:
        _limiter().release(email)
        raise
    st.session_state.codes_sent = count + 1
    st.session_state.email_code = {"email": email, "code": code, "at": time.monotonic(), "tries": 0}


def trouble_with(typed: str, email: str) -> str | None:
    """What is wrong with the code. None proves the address."""
    sent = st.session_state.get("email_code")
    if not sent or sent["email"] != email or _expired(sent):
        return f"That code has expired. Choose \"{RESEND}\" and I'll email another one."
    if sent["tries"] >= CODE_TRIES:
        return (f"That's too many tries with this code. Choose \"{RESEND}\" and I'll email "
                "another one.")
    sent["tries"] += 1
    if not hmac.compare_digest(re.sub(r"\D", "", typed), sent["code"]):
        return "That isn't the code I sent. Could you check the newest email and type it again?"
    forget()
    st.session_state.proven = {*st.session_state.get("proven", ()), email}
    return None


__all__ = ["CODE", "NEW_CODE", "RESEND", "forget", "mail_settings", "proven", "send", "send_mail",
           "trouble_with", "waiting"]
