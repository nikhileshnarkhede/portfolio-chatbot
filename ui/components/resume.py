"""
resume.py - the clone asks for an email address and sends the resume there.

It happens in the conversation: the visitor asks, the clone asks where to, the
visitor types an address. These turns are answered here and never reach the
graph, so an address is not sent to the model provider or written to `runs/`.

The offer is hidden until the feature can work, meaning the resume file is in
the repository and a sending account is in secrets. Somebody who asks anyway is
told where to write.
"""

from __future__ import annotations

import logging
import os

import streamlit as st

from portfolio_chatbot import resume_mail
from portfolio_chatbot.config import PROJECT_ROOT, AppConfig

#: Marks these turns in the transcript, so the rest of the page can tell a
#: typed address from a question about the resume.
KIND = "resume"

log = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _limiter(per_day: int) -> resume_mail.SendLimiter:
    """One counter for every visitor, kept until the app restarts."""
    return resume_mail.SendLimiter(per_day)


def available(cfg: AppConfig) -> bool:
    settings = cfg.ui.resume_email
    return bool(settings and os.environ.get(resume_mail.SMTP_USER_ENV)
                and os.environ.get(resume_mail.SMTP_PASSWORD_ENV)
                and (PROJECT_ROOT / settings.file).is_file())


def awaiting_address() -> bool:
    return bool(st.session_state.get("resume_awaiting"))


def offer(cfg: AppConfig) -> str | None:
    """The suggested question that asks for the resume, until it has been sent."""
    if not available(cfg) or st.session_state.get("resume_sent"):
        return None
    return cfg.ui.resume_email.offer


def handles(cfg: AppConfig, text: str) -> bool:
    """Is this message part of sending the resume, rather than a question?"""
    if not cfg.ui.resume_email:
        return False
    if resume_mail.is_request(text):
        return True
    # After "which address?", anything with an @ is an attempt at one. Anything
    # else means the visitor moved on, and the clone answers it as usual.
    return awaiting_address() and "@" in text


def forget_request() -> None:
    st.session_state.resume_awaiting = False


def reply(cfg: AppConfig, text: str) -> None:
    """Answer one turn of the exchange and add it to the transcript."""
    st.session_state.transcript.append({"role": "user", "content": text, "kind": KIND})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
        status = st.empty()
        address = resume_mail.find_address(text)
        if not available(cfg):
            contact = cfg.ui.contact.email
            answer = ("I can't email my resume from this page right now. "
                      + (f"Write to {contact} and I'll send it to you." if contact else
                         "Please ask me through one of my links."))
        elif address:
            status.markdown('<p class="clone-thinking">Sending my resume</p>',
                            unsafe_allow_html=True)
            answer = _send(cfg, address)
        else:
            st.session_state.resume_awaiting = True
            answer = ("I need one complete email address, like name@company.com. "
                      "Could you type it again?" if "@" in text else
                      "Happy to. What email address should I send it to? "
                      "I'll only use it for this one email.")
        status.markdown(answer)
    st.session_state.transcript.append({"role": "assistant", "content": answer, "kind": KIND})


def _send(cfg: AppConfig, address: str) -> str:
    """Send within the limits. Returns what the clone says about it."""
    settings, contact = cfg.ui.resume_email, cfg.ui.contact
    user = os.environ[resume_mail.SMTP_USER_ENV].strip()
    direct = f" You can also reach me at {contact.email}." if contact.email else ""
    limiter = _limiter(settings.max_per_day)
    st.session_state.resume_awaiting = False

    try:
        if st.session_state.get("resume_sent", 0) >= settings.max_per_visit:
            raise resume_mail.LimitReached("visit")
        limiter.reserve(address)
    except resume_mail.LimitReached as limit:
        if limit.kind == "address":
            return ("My resume already went to that address today. "
                    f"If it isn't in the inbox, please check spam.{direct}")
        return f"I've sent as many copies as I can for now.{direct}"

    try:
        message = resume_mail.build_message(
            settings, PROJECT_ROOT / settings.file, contact.name, user,
            contact.email or user, address)
        resume_mail.send(message, settings.smtp_host, settings.smtp_port, user,
                         os.environ[resume_mail.SMTP_PASSWORD_ENV])
    except resume_mail.BadAddress:
        limiter.release(address)
        st.session_state.resume_awaiting = True
        return "The mail server didn't accept that address. Could you check it and type it again?"
    except Exception as exc:
        # The type only: an SMTP error can quote the visitor's address.
        log.error("Resume email failed: %s", type(exc).__name__)
        limiter.release(address)
        return f"Sorry, the email didn't go out. Please try again in a few minutes.{direct}"

    st.session_state.resume_sent = st.session_state.get("resume_sent", 0) + 1
    return (f"Done. My resume is on its way to {address}. "
            "If you don't see it in a few minutes, please check spam.")


__all__ = ["KIND", "available", "awaiting_address", "forget_request", "handles", "offer", "reply"]
