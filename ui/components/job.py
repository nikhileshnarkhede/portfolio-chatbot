"""
job.py - the clone asks what the visitor is hiring for.

Two short questions at most: the position, then what matters for it. A pasted
job description skips the second. Everything here is config text and plain
rules; the model is called once, for the match itself.

Nobody has to answer. Any ordinary question ends it.
"""

from __future__ import annotations

import streamlit as st

from portfolio_chatbot import job_posting
from portfolio_chatbot.config import AppConfig
from ui.components import booking, resume

#: Marks these turns, so the page can tell them from a question.
KIND = "job"

_POSITION, _PRIORITY = "position", "priority"


def _stage() -> str | None:
    return st.session_state.get("job_stage")


def in_progress() -> bool:
    return bool(_stage())


def forget() -> None:
    st.session_state.job_stage = None


def caption() -> str | None:
    return {_POSITION: "Type the position, or paste the job description",
            _PRIORITY: "What matters most for this role"}.get(_stage())


def options(cfg: AppConfig) -> list[str]:
    settings = cfg.ui.job_match
    return [settings.just_looking if _stage() == _POSITION else settings.skip]


def handles(cfg: AppConfig, text: str) -> bool:
    """Is this message about the job to fill, rather than a question?"""
    settings = cfg.ui.job_match
    if not settings:
        return False
    if text == settings.offer or job_posting.is_posting(text):
        return True
    if resume.handles(cfg, text) or booking.handles(cfg, text):
        return False
    if job_posting.hiring_for(text) is not None:
        return True
    if in_progress():
        return text in options(cfg) or not job_posting.is_question(text)
    # The greeting asks for a position, so a first message can be just that.
    return not st.session_state.transcript and job_posting.is_title(text)


def reply(cfg: AppConfig, text: str) -> str | None:
    """Take one turn. Returns the job once there is enough to compare."""
    settings, stage = cfg.ui.job_match, _stage()

    if job_posting.is_posting(text):
        forget()
        return text[:settings.max_chars]

    if stage == _PRIORITY and job_posting.hiring_for(text) is None and text != settings.offer:
        forget()
        position = st.session_state.job_position
        if text == settings.skip:
            return position
        return f"{position}\nWhat matters most: {text}"[:settings.max_chars]

    if text == settings.just_looking:
        forget()
        _say(cfg, text, settings.just_looking_reply)
        return None

    named = job_posting.hiring_for(text)
    position = "" if text == settings.offer else text if named is None else named
    if not position:
        st.session_state.job_stage = _POSITION
        _say(cfg, text, settings.ask_position)
        return None
    if not job_posting.is_short(position):
        forget()
        return position[:settings.max_chars]
    st.session_state.job_position = position
    st.session_state.job_stage = _PRIORITY
    _say(cfg, text, settings.ask_priority)
    return None


def _say(cfg: AppConfig, text: str, answer: str) -> None:
    for role, content in (("user", text), ("assistant", answer)):
        st.session_state.transcript.append({"role": role, "content": content, "kind": KIND})
        with st.chat_message(role, avatar=cfg.ui.assistant_avatar if role == "assistant" else None):
            st.markdown(content)


__all__ = ["KIND", "caption", "forget", "handles", "in_progress", "options", "reply"]
