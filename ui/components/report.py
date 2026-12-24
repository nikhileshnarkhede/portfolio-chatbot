"""
report.py - hand each finished question to the report that is emailed to the owner.

Off until a sending account is in secrets, the same one that emails the resume.
"""

from __future__ import annotations

import os

import streamlit as st

from portfolio_chatbot import question_report, resume_mail
from portfolio_chatbot.config import AppConfig


def can_send(cfg: AppConfig) -> bool:
    """Is there an account to send from and an owner to write to?"""
    return bool(cfg.ui.contact.email
                and os.environ.get(resume_mail.SMTP_USER_ENV)
                and os.environ.get(resume_mail.SMTP_PASSWORD_ENV))


def available(cfg: AppConfig) -> bool:
    return bool(cfg.ui.question_report) and can_send(cfg)


@st.cache_resource(show_spinner=False)
def _log(recipient: str, hours: float, host: str, port: int) -> question_report.QuestionLog:
    """One log for every visitor, kept until the app restarts."""
    def deliver(batch: question_report.Batch) -> None:
        user = os.environ[resume_mail.SMTP_USER_ENV].strip()
        resume_mail.send(question_report.build_message(batch, user, recipient), host, port,
                         user, os.environ[resume_mail.SMTP_PASSWORD_ENV])

    return question_report.QuestionLog(deliver, hours * 3600)


def record(cfg: AppConfig, question: str, final) -> None:
    if not available(cfg):
        return
    if final.get("error"):
        outcome = question_report.FAILED
    elif question_report.is_unanswered(final.get("answer", "")):
        outcome = question_report.UNANSWERED
    else:
        outcome = question_report.ANSWERED
    settings = cfg.ui.question_report
    _log(cfg.ui.contact.email, settings.send_after_hours, settings.smtp_host,
         settings.smtp_port).record(st.session_state.thread_id, question, outcome)


__all__ = ["available", "can_send", "record"]
