"""
header.py - everything around the conversation.

The page has two sides. The light one is the person: who they are, the facts a
recruiter screens for, and how to reach them. It stays put while the
conversation moves, so none of that has to be asked for or scrolled back to.
The dark one is the clone.

On a wide screen the person is a panel on the left. Below that width, and
inside the portfolio's chat window, it folds into one bar at the top. Both are
drawn on every run and `ui/styles.css` shows the one that fits, because the
script never learns how wide the browser is.

Every string and URL comes from `config.ui`, so the details are editable
without touching Python.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from portfolio_chatbot.config import AppConfig
from ui.components import booking

STYLES = Path(__file__).resolve().parents[1] / "styles.css"


@st.cache_data(show_spinner=False)
def _css(mtime_ns: int) -> str:
    """The stylesheet, read again whenever the file changes.

    `mtime_ns` is only a cache key. It must not start with an underscore:
    Streamlit leaves such arguments out of the key, and a deploy would go on
    serving the previous styles until the app is rebooted.
    """
    return STYLES.read_text(encoding="utf-8")


def inject_styles() -> None:
    st.markdown(f"<style>{_css(STYLES.stat().st_mtime_ns)}</style>", unsafe_allow_html=True)


def _details(cfg: AppConfig) -> str:
    """Facts, contact and links: the same block in the panel and in the bar."""
    contact = cfg.ui.contact

    facts = "".join(f"<div><dt>{escape(f.label)}</dt><dd>{escape(f.value)}</dd></div>"
                    for f in contact.facts)
    lines = contact.meta[:-1] if contact.email else contact.meta
    email = (f'<a class="person-email" href="mailto:{escape(contact.email)}">'
             f"Email {escape(contact.name.split()[0])}</a>" if contact.email else "")
    address = f"<span>{escape(contact.email)}</span>" if contact.email else ""
    meta = "".join(f"<span>{escape(line)}</span>" for line in lines)
    links = "".join(f'<a href="{escape(link.url)}" target="_blank" rel="noopener">'
                    f"{escape(link.label)}</a>" for link in contact.links)

    # Contact comes first: a laptop window is often too short for the whole
    # panel, and the way to reach the person must not be the part that is cut.
    call = booking.link(cfg, "person-call")
    return (f'{email}{call}<div class="person-meta">{address}{meta}</div>'
            f'<div class="person-links">{links}</div>'
            f'<dl class="person-facts">{facts}</dl>')


def person(cfg: AppConfig) -> None:
    """The real person, as a side panel and as a bar for narrow screens."""
    name = escape(cfg.ui.contact.name)
    details = _details(cfg)
    embedded = " is-embedded" if st.context.is_embedded else ""

    st.markdown(
        f'<aside class="person-panel" aria-label="About {name}">'
        f'<p class="person-name">{name}</p>'
        f'<p class="person-role">{escape(cfg.ui.tagline)}</p>'
        f"{details}</aside>"
        f'<details class="person-bar{embedded}"><summary>'
        f'<span class="person-bar-name">{name}</span>'
        f'<span class="person-bar-label">Facts and contact</span></summary>'
        f'<div class="person-bar-body">{details}</div></details>',
        unsafe_allow_html=True,
    )


def opening(cfg: AppConfig, notice: str = "") -> None:
    """The clone introduces itself and says what it is before anything else."""
    with st.container(key="opening"):
        st.markdown(f'<img class="clone-face" src="{escape(cfg.ui.assistant_avatar)}" alt="">',
                    unsafe_allow_html=True)
        st.title(cfg.ui.heading, anchor=False)
        if cfg.ui.greeting:
            st.markdown(f'<p class="clone-greeting">{escape(cfg.ui.greeting)}</p>',
                        unsafe_allow_html=True)
        if notice:
            st.markdown(f'<p class="clone-notice">{escape(notice)}</p>', unsafe_allow_html=True)


__all__ = ["inject_styles", "person", "opening"]
