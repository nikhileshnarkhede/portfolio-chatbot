"""
voice.py - ask by speaking, and hear the answer.

A recording becomes text here and then goes the way of a typed question. The
visitor sees that text as their own message, so a misheard word is visible.
Somebody who spoke hears the answer at once; somebody who typed gets a button.
`ui/voice.js` sends the recording after a pause, and stops an answer that is
being read when somebody starts to speak.

Either half can be missing (no build for this machine, no Hugging Face token)
and the chatbot is then the same without it.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st

from portfolio_chatbot import voice
from portfolio_chatbot.config import AppConfig

SCRIPT = Path(__file__).resolve().parents[1] / "voice.js"

log = logging.getLogger(__name__)

NOT_HEARD = "I didn't catch that. Try again, or type your question."
NOT_SPOKEN = "I can't speak right now. The answer is in the text above."


@st.cache_resource(show_spinner=False)
def _listener() -> voice.Listener:
    return voice.Listener()


@st.cache_resource(show_spinner=False)
def _speaker(name: str, own_voice: str) -> voice.Speaker:
    return voice.Speaker(name, own_voice)


def can_listen(cfg: AppConfig) -> bool:
    return bool(cfg.ui.voice and voice.library_path())


def can_speak(cfg: AppConfig) -> bool:
    return bool(cfg.ui.voice and os.environ.get(voice.HF_TOKEN_ENV)
                and not st.session_state.get("voice_failed"))


def notice(cfg: AppConfig) -> str:
    return cfg.ui.voice.notice if can_listen(cfg) else ""


def add_script(cfg: AppConfig) -> None:
    """Put `ui/voice.js` on the page: it notices a pause and plays long answers."""
    settings = cfg.ui.voice
    script = (SCRIPT.read_text(encoding="utf-8")
              .replace("__PAUSE_MS__", str(round(settings.pause_seconds * 1000)))
              .replace("__MAX_MS__", str(settings.max_seconds * 1000)))
    with st.container(key="voice_script"):
        st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)


def hear(cfg: AppConfig, recording) -> str | None:
    """The question in a recording, or None after telling the visitor why not."""
    settings = cfg.ui.voice
    try:
        with st.spinner("Listening"):
            samples = voice.read_recording(recording.getvalue(), settings.max_seconds)
            text = _listener().transcribe(samples, settings.vocabulary)
    except Exception:
        log.exception("Could not transcribe a recording")
        text = ""
    if not text:
        st.toast(NOT_HEARD)
        return None
    st.session_state.voice_reply = True
    return text


def _say(cfg: AppConfig, message: dict) -> None:
    """Read one message aloud and keep the audio there. Only the latest has any.

    A long answer starts to play before all of it is made. Each clip below
    begins at the beginning and holds more than the one before. The page shows
    only the first player; `ui/voice.js` moves it on to the longest clip.
    """
    transcript = st.session_state.transcript
    clip = b""
    try:
        speaker = _speaker(cfg.ui.voice.speaker, os.environ.get(voice.VOICE_REPO_ENV, ""))
        message["own_voice"] = speaker.is_own
        clips = speaker.speak(voice.speakable(message["content"]))
        with st.spinner("Preparing the voice"):
            clip = next(clips, b"")
        # Streamlit starts the same sound only once a visit, and some answers repeat
        # word for word. Empty bytes at the end, which players skip, tell them apart.
        if clip:
            _label(cfg, message)
            st.audio(clip + bytes(len(transcript)), format="audio/mpeg", autoplay=True)
        for clip in clips:
            st.audio(clip, format="audio/mpeg")
    except Exception:
        # Usually the token, or terms nobody accepted. Trying again costs a wait each time.
        log.exception("Could not speak an answer")
        st.session_state.voice_failed = True
        st.caption(NOT_SPOKEN)
        return
    for earlier in transcript:
        earlier.pop("audio", None)
    message["audio"] = clip


def _label(cfg: AppConfig, message: dict) -> None:
    """Nobody should take the copied voice for a recording of the person."""
    if message.get("own_voice"):
        st.caption(cfg.ui.voice.own_voice_label)


def player(cfg: AppConfig) -> None:
    """Under the latest answer: its audio, or the button that makes it."""
    transcript = st.session_state.transcript
    if not transcript or transcript[-1]["role"] != "assistant" or not can_speak(cfg):
        return
    message = transcript[-1]
    with st.container(key="voice_player"):
        if "audio" in message:
            if message["audio"]:
                _label(cfg, message)
                st.audio(message["audio"], format="audio/mpeg")
            return
        wanted = st.session_state.pop("voice_reply", False)
        slot = st.empty()
        if wanted or slot.button(cfg.ui.voice.listen, key=f"listen_{len(transcript)}",
                                 icon=":material/volume_up:"):
            with slot.container():
                _say(cfg, message)


__all__ = ["add_script", "can_listen", "can_speak", "hear", "notice", "player"]
