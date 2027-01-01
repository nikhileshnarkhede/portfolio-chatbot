"""
owner.py - the script in the owner's Google account, one for every visitor.
"""

from __future__ import annotations

import os

import streamlit as st

from portfolio_chatbot import call_booking
from portfolio_chatbot.owner_script import OwnerScript


@st.cache_resource(show_spinner=False)
def _script(url: str, key: str) -> OwnerScript:
    return OwnerScript(url, key)


def script() -> OwnerScript | None:
    url = os.environ.get(call_booking.SCRIPT_URL_ENV, "").strip()
    key = os.environ.get(call_booking.SCRIPT_KEY_ENV, "").strip()
    return _script(url, key) if url and key else None


def can(feature: str) -> bool:
    found = script()
    return bool(found and found.can(feature))


__all__ = ["can", "script"]
