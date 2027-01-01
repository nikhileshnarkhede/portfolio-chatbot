"""
report.py - hand each finished question to the report that is emailed to the owner.

Off until a sending account is in secrets, the same one that emails the resume.
"""

from __future__ import annotations

import os
from datetime import time
from zoneinfo import ZoneInfo

import streamlit as st

from portfolio_chatbot import call_booking, question_report, resume_mail
from portfolio_chatbot.config import AppConfig
from portfolio_chatbot.question_store import ScriptStore
from ui.components import learning, owner


def can_send(cfg: AppConfig) -> bool:
    """Is there an account to send from and an owner to write to?"""
    return bool(cfg.ui.contact.email
                and os.environ.get(resume_mail.SMTP_USER_ENV)
                and os.environ.get(resume_mail.SMTP_PASSWORD_ENV))


def available(cfg: AppConfig) -> bool:
    return bool(cfg.ui.question_report) and can_send(cfg)


@st.cache_resource(show_spinner=False, on_release=lambda log: log.close())
def _log(recipient: str, at: str, zone: str, host: str, port: int,
         _cfg: AppConfig) -> question_report.QuestionLog:
    """One log for every visitor, kept until the app restarts."""
    def deliver(batch: question_report.Batch) -> None:
        user = os.environ[resume_mail.SMTP_USER_ENV].strip()
        resume_mail.send(question_report.build_message(batch, user, recipient), host, port,
                         user, os.environ[resume_mail.SMTP_PASSWORD_ENV])
        learning.send_weekly(_cfg, script)

    script = owner.script()
    url = os.environ.get(call_booking.SCRIPT_URL_ENV, "").strip()
    key = os.environ.get(call_booking.SCRIPT_KEY_ENV, "").strip()
    store = ScriptStore(url, key) if url and key else None
    return question_report.QuestionLog(deliver, time.fromisoformat(at), ZoneInfo(zone), store)


def _current(cfg: AppConfig) -> question_report.QuestionLog:
    settings = cfg.ui.question_report
    return _log(cfg.ui.contact.email, settings.send_at, settings.timezone,
                settings.smtp_host, settings.smtp_port, cfg)


def start(cfg: AppConfig) -> None:
    """Start the daily clock. Any visit does, so a quiet day is reported too."""
    if available(cfg):
        _current(cfg)


def outcome_of(final) -> str:
    if final.get("error"):
        return question_report.FAILED
    if question_report.is_unanswered(final.get("answer", "")):
        return question_report.UNANSWERED
    return question_report.ANSWERED


def record(cfg: AppConfig, question: str, final) -> None:
    if available(cfg):
        _current(cfg).record(st.session_state.thread_id, question, outcome_of(final))


__all__ = ["available", "can_send", "outcome_of", "record", "start"]
