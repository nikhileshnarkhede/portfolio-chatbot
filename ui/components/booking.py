"""
booking.py - point a visitor to the page where they can pick a time.

The scheduling service reads the calendar and shows only free times. This app
holds nothing but the public link, and shows nothing until there is one.
Asking for a call in the chat is answered here and never reaches the model.
"""

from __future__ import annotations

import re
from html import escape

import streamlit as st

from portfolio_chatbot.config import AppConfig

KIND = "booking"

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


def is_request(text: str) -> bool:
    return bool(_REQUEST.search(text)) and not _PAST.search(text)


def available(cfg: AppConfig) -> bool:
    return bool(cfg.ui.booking and cfg.ui.booking.url)


def link(cfg: AppConfig, css_class: str) -> str:
    """The button as HTML, or nothing. A new tab, because the portfolio shows
    this app in a small window."""
    if not available(cfg):
        return ""
    return (f'<a class="{css_class}" href="{escape(cfg.ui.booking.url)}" target="_blank" '
            f'rel="noopener">{escape(cfg.ui.booking.label)}</a>')


def handles(cfg: AppConfig, text: str) -> bool:
    return available(cfg) and is_request(text)


def reply(cfg: AppConfig, text: str) -> None:
    answer = f"{cfg.ui.booking.reply}\n\n[{cfg.ui.booking.label}]({cfg.ui.booking.url})"
    st.session_state.transcript.append({"role": "user", "content": text, "kind": KIND})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
        st.markdown(answer)
    st.session_state.transcript.append({"role": "assistant", "content": answer, "kind": KIND})


__all__ = ["KIND", "available", "handles", "is_request", "link", "reply"]
