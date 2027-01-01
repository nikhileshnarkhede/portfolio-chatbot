"""
learning.py - keep questions, answers and votes for the owner to learn from.

Off without the Google script, or with a copy of it that has no log yet.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, time
from zoneinfo import ZoneInfo

import streamlit as st

from portfolio_chatbot import learning_log, question_report, resume_mail
from portfolio_chatbot.config import AppConfig
from portfolio_chatbot.owner_script import LOG, OwnerScript
from ui.components import owner

log = logging.getLogger(__name__)


def configured(cfg: AppConfig) -> bool:
    """May answers be kept? Visitors are told so, even before the script is reached."""
    return bool(cfg.ui.learning_log and owner.script())


def available(cfg: AppConfig) -> bool:
    return configured(cfg) and owner.can(LOG)


@st.cache_resource(show_spinner=False)
def _log(_script: OwnerScript) -> learning_log.LearningLog:
    return learning_log.LearningLog(_script)


def record(cfg: AppConfig, question: str, final, outcome: str) -> str | None:
    """Keep one answer. Returns its id, for the vote."""
    if not available(cfg):
        return None
    entry_id, contact = uuid.uuid4().hex, cfg.ui.contact.email
    _log(owner.script()).record(entry_id, datetime.now(ZoneInfo("UTC")), learning_log.Row(
        "", st.session_state.thread_id,
        learning_log.without_contacts(" ".join(question.split()), contact)[:question_report.MAX_CHARS],
        learning_log.without_contacts(final.get("answer", ""), contact),
        (final.get("route") or {}).get("rule_name") or "other", outcome))
    return entry_id


def _voted(key: str, message: dict) -> None:
    message["vote"] = st.session_state.get(key)
    if message["vote"] is not None:
        _log(owner.script()).vote(message["log_id"],
                                  learning_log.YES if message["vote"] else learning_log.NO)


def ask(cfg: AppConfig) -> None:
    """Under the latest answer: was it any good?"""
    transcript = st.session_state.transcript
    message = transcript[-1] if transcript else {}
    if not message.get("log_id") or not available(cfg):
        return
    key = f"vote_{message['log_id']}"
    with st.container(key="vote", horizontal=True, vertical_alignment="center"):
        st.markdown(f'<p class="vote-ask">{cfg.ui.learning_log.ask}</p>', unsafe_allow_html=True)
        st.feedback("thumbs", key=key, on_change=_voted, args=(key, message))


def send_weekly(cfg: AppConfig, script: OwnerScript | None) -> None:
    """Called after the daily report. Trouble here waits for the next evening."""
    settings, report = cfg.ui.learning_log, cfg.ui.question_report
    if not (settings and report and script):
        return
    user = os.environ[resume_mail.SMTP_USER_ENV].strip()

    def deliver(rows: list[learning_log.Row]) -> None:
        resume_mail.send(learning_log.weekly_email(rows, user, cfg.ui.contact.email),
                         report.smtp_host, report.smtp_port, user,
                         os.environ[resume_mail.SMTP_PASSWORD_ENV])

    try:
        script.check()
        if script.can(LOG):
            learning_log.send_if_due(
                script, datetime.now(ZoneInfo(report.timezone)), settings.weekly_on,
                time.fromisoformat(report.send_at), deliver)
    except Exception as exc:
        log.error("Weekly email failed: %s", type(exc).__name__)


__all__ = ["ask", "available", "configured", "record", "send_weekly"]
