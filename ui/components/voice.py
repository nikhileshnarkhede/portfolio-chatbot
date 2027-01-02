"""
voice.py - ask by speaking, and hear the answer.

A recording becomes text here and then goes the way of a typed question. The
visitor sees that text as their own message, so a misheard word is visible.
Somebody who spoke hears the answer at once; somebody who typed gets a button.
`ui/voice.js` sends the recording after a pause, and stops an answer that is
being read when somebody starts to speak. With the "Live interview" switch on,
`ui/live.js` keeps the microphone open and the two take turns without a click,
on a screen of its own (`ui/live_screen.js`).

Either half can be missing (no build for this machine, no Hugging Face token)
and the chatbot is then the same without it.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from collections.abc import Iterator
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from portfolio_chatbot import voice
from portfolio_chatbot.config import AppConfig

UI = Path(__file__).resolve().parents[1]
SCRIPT = UI / "voice.js"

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


def _nothing() -> None:
    """Streamlit wants a callback for each value a component sends."""


def _keep_said() -> None:
    """Callbacks run before the page is drawn, so the switch can show the outcome."""
    st.session_state.live_said = st.session_state.live_interview.said


def _switch(cfg: AppConfig, hold: bool) -> bool:
    """Draw the switch. True while it is on."""
    settings, state = cfg.ui.voice, st.session_state
    # Known for sure once it has spoken. Before that, what the owner set up.
    own_voice = state.get("own_voice", bool(os.environ.get(voice.VOICE_REPO_ENV)))
    with st.bottom:
        return bool(st.components.v2.component(
            "live_interview",
            html=f"""<div class="live"><button type="button" role="switch" aria-checked="false">
                <span class="track"><span class="knob"></span></span>{escape(settings.live)}</button>
                <p role="status"></p></div>
                <dialog aria-labelledby="who">
                <div><h2 id="who" tabindex="-1" autofocus>{escape(cfg.ui.contact.name.split()[0])}'s AI clone</h2>
                <p class="voice-label">{escape(settings.own_voice_label) if own_voice else ""}</p></div>
                <canvas aria-hidden="true"></canvas>
                <div class="said"><p class="words"></p><div class="links"></div></div>
                <p class="screen-status" role="status"></p>
                <div class="controls"><button type="button" class="toggle-words">Hide words</button>
                <button type="button" class="end">End interview</button></div></dialog>""",
            css=(UI / "live.css").read_text(encoding="utf-8"),
            js="\n".join((UI / name).read_text(encoding="utf-8")
                         for name in ("live.js", "live_screen.js")),
        )(key="live_interview",
          data={"hold": hold, "pause_ms": round(settings.live_pause_seconds * 1000),
                "max_ms": settings.max_seconds * 1000,
                "turns": state.get("live_turns", 0), "ignored": state.get("live_ignored", 0)},
          on_live_change=_nothing, on_said_change=_keep_said).live)


def converse(cfg: AppConfig, hold: bool) -> str | None:
    """Draw the live interview switch. The question, if one was just asked through it.

    `hold` keeps the microphone out of it while something has to be typed.
    """
    state = st.session_state
    said, was_on = state.pop("live_said", None), state.get("live", False)
    state.live = False
    if not (cfg.ui.voice and cfg.ui.voice.live and can_listen(cfg) and can_speak(cfg)):
        return None
    question = None
    if said and not hold:
        state.live_turns = state.get("live_turns", 0) + 1
        question = _question_in(cfg, said)
    state.live = _switch(cfg, hold)
    if was_on and not state.live and not question:
        _leave()
    if was_on != state.live and not question:
        # Moving the switch runs the app again, which cuts off an answer being made.
        question = _carry_on()
    return question


def _leave() -> None:
    """The interview is over, so what is not said yet is only written."""
    state = st.session_state
    state.pop("voice_reply", None)
    if state.transcript and _unsaid(state.transcript[-1]):
        state.transcript[-1]["dropped"] = True


def _question_in(cfg: AppConfig, said: dict) -> str | None:
    """What to answer after the visitor spoke, if anything."""
    state = st.session_state
    last = state.transcript[-1] if state.transcript else {}
    text = _understand(cfg, said.get("audio", ""))
    cut_off = _unanswered(last)
    over = bool(cut_off or _unsaid(last) or said.get("over"))
    echo = over and not cut_off and last and voice.is_echo(text, voice.speakable(last["content"]))
    if not text or echo or over and voice.is_filler(text):
        state.live_ignored = state.get("live_ignored", 0) + 1
        return _carry_on()
    if over and voice.is_stop(text):
        state.pop("voice_reply", None)
        last["dropped"] = True
        return None
    if cut_off:
        # A pause in the middle of a question: this is the rest of it.
        text = f"{state.transcript.pop()['content']} {text}"
    return text


def _understand(cfg: AppConfig, audio: str) -> str:
    settings = cfg.ui.voice
    try:
        samples = voice.read_recording(base64.b64decode(audio), settings.max_seconds)
        # A second of silence first: without it the model misses some short remarks.
        samples = np.concatenate([np.zeros(voice.LISTEN_RATE, dtype=np.float32), samples])
        return _listener().transcribe(samples, settings.vocabulary)
    except Exception:
        log.exception("Could not transcribe live speech")
        return ""


def _unanswered(message: dict) -> bool:
    """A question whose answer was cut off. Not an address, a code or a job posting."""
    return message.get("role") == "user" and not {"kind", "label", "dropped"} & message.keys()


def _unsaid(message: dict) -> bool:
    """An answer that is not read to the end yet, and should be."""
    return (message.get("role") == "assistant" and not {"audio", "dropped"} & message.keys()
            and ("pieces" in message or bool(st.session_state.get("voice_reply"))))


def _carry_on() -> str | None:
    """Nothing was asked, so go on with what this run of the app cut off."""
    transcript = st.session_state.transcript
    last = transcript[-1] if transcript else {}
    if _unanswered(last):
        return transcript.pop()["content"]
    if _unsaid(last):
        st.session_state.voice_reply = True
    return None


def _say(cfg: AppConfig, message: dict) -> None:
    """Read one message aloud and keep the audio there. Only the latest has any.

    A long answer starts to play before all of it is made. Each clip below
    begins at the beginning and holds more than the one before. The page shows
    only the first player; `ui/voice.js` moves it on to the longest clip.

    Audio that is there already is drawn the same way in the same place: when the
    app runs again during an answer, the browser then keeps the player going.
    """
    transcript = st.session_state.transcript
    tick = st.empty().empty   # any call to Streamlit lets a new question in
    kept: list[bytes] = []
    try:
        clips = iter(message["audio"]) if "audio" in message else _make(cfg, message, tick)
        with st.spinner("Preparing the voice"):
            kept += filter(None, [next(clips, b"")])
        # Streamlit starts the same sound only once a visit, and some answers repeat
        # word for word. Empty bytes at the end, which players skip, tell them apart.
        if kept:
            _label(cfg, message)
            st.audio(kept[0] + bytes(len(transcript)), format="audio/mpeg", autoplay=True)
            _captions(message)
        for clip in clips:
            st.audio(clip, format="audio/mpeg")
            _captions(message)
            kept[1:] = [clip]
    except Exception:
        # Usually the token, or terms nobody accepted. Trying again costs a wait each time.
        log.exception("Could not speak an answer")
        st.session_state.voice_failed = True
        st.caption(NOT_SPOKEN)
        return
    spoken = message.get("spoken", [])
    for earlier in transcript:
        for key in ("audio", "pieces", "made", "spoken"):
            earlier.pop(key, None)
    message["audio"], message["spoken"] = kept, spoken


def _captions(message: dict) -> None:
    """What is being said and how loud, unseen, for the live interview's screen."""
    spoken = escape(json.dumps(message.get("spoken", [])), quote=False)
    st.html(f'<div class="spoken-words">{spoken}</div>')


def _make(cfg: AppConfig, message: dict, tick) -> Iterator[bytes]:
    """The clips of an answer. What an interrupted run made is used again."""
    speaker = _speaker(cfg.ui.voice.speaker, os.environ.get(voice.VOICE_REPO_ENV, ""))
    message["own_voice"] = st.session_state.own_voice = speaker.is_own
    if "pieces" not in message:
        first = {"first": voice.FIRST_PART_LIVE} if st.session_state.get("live") else {}
        message["pieces"] = list(voice.parts(voice.speakable(message["content"]), **first))
        message["made"] = []
    for clip in speaker.speak(message["pieces"], message["made"], tick):
        message["spoken"] = [(part, voice.levels(sound)) for part, sound
                             in zip(message["pieces"], message["made"])]
        yield clip


def _label(cfg: AppConfig, message: dict) -> None:
    """Nobody should take the copied voice for a recording of the person."""
    if message.get("own_voice"):
        st.caption(cfg.ui.voice.own_voice_label)


def _wanted() -> None:
    st.session_state.voice_reply = True


def player(cfg: AppConfig) -> None:
    """Under the latest answer: its audio, or the button that makes it."""
    transcript = st.session_state.transcript
    if not transcript or transcript[-1]["role"] != "assistant" or not can_speak(cfg):
        return
    message = transcript[-1]
    with st.container(key="voice_player"):
        if st.session_state.pop("voice_reply", False) or "audio" in message:
            _say(cfg, message)
        else:
            st.button(cfg.ui.voice.listen, key=f"listen_{len(transcript)}",
                      icon=":material/volume_up:", on_click=_wanted)


__all__ = ["add_script", "can_listen", "can_speak", "converse", "hear", "notice", "player"]
