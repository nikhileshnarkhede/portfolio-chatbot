"""
visitor.py - this visit's note about the visitor (`portfolio_chatbot/visitor.py`).
"""

from __future__ import annotations

import streamlit as st

from portfolio_chatbot.visitor import Visitor


def note() -> Visitor:
    if "visitor" not in st.session_state:
        st.session_state.visitor = Visitor()
    found = st.session_state.visitor
    # Set by the parts of the page that do these things.
    found.call_booked = bool(st.session_state.get("calls_booked"))
    found.resume_sent = bool(st.session_state.get("resume_sent"))
    return found


def known_job() -> str | None:
    """The job from their last visit, until they name one in this visit."""
    found = note()
    return found.job() or None if found.last_visit and not st.session_state.get("job_named") else None


__all__ = ["known_job", "note"]
