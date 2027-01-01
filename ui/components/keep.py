"""
keep.py - let a visitor take the conversation with them.

Two things, each only when they ask for it: an email with a copy of the chat, and
being known next time. For that their address and the whole chat are kept, in a
spreadsheet of their own in the owner's Drive, and they are told so before they
agree. One code sent to their address covers both. Coming back, and having it all
deleted, work the same way: nobody opens or deletes anything by typing somebody
else's address.

These turns are answered here and never reach the graph, so an address is not
sent to the model provider, `runs/`, the question report or the learning log.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from portfolio_chatbot import chat_copy, resume_mail
from portfolio_chatbot.config import PROJECT_ROOT, AppConfig
from portfolio_chatbot.llm.fallback import run_with_fallback
from portfolio_chatbot.llm.provider import build_llm
from portfolio_chatbot.owner_script import REMEMBER, OwnerScript
from portfolio_chatbot.prompts.loader import keep_intent_prompt
from portfolio_chatbot.visitor import Visitor
from ui.components import booking, codes, owner, report, resume, visitor

KIND = "keep"
COPY, SAVE, OPEN, FORGET = "copy", "save", "open", "forget"
COPIES_PER_VISIT = 2
COPIES_PER_ADDRESS = 3
COPIES_PER_DAY = 100
#: A longer message is not a request to send the chat.
MAX_MEANT = 200
#: What the offer's button asks in the chat.
ASK_COPY = "Email me a copy of this chat"
ASK_SAVE = "remember me for next time"

log = logging.getLogger(__name__)

#: Also "conversion" and "conservation", as the microphone writes it. Not "chat app".
_CHAT = (r"(?:(?:chats?|(?:dis)?conversations?|conversions?|conservations?|transcripts?|discussions?|interview)"
         r"(?!\s+(?:app|apps|bot|bots|system|tool|project|assistant|agent|answers?|questions?|invite|model)\b))")
_SEND = (r"(?:e[\s-]?mail|send|mail|forward|share|give|get|have|save|download|export|want|need|like)")
#: What may stand between "send" and "conversation". A closed list, so that "send
#: me details about your chat project" stays a question.
_FILLER = (r"(?:(?:me|us|over|a|an|the|this|that|these|those|our|my|all|whole|full|entire|complete|copy|"
           r"copies|transcript|summary|record|history|text|pdf|of|from|with|and|to|email|inbox|"
           r"questions?|answers?|q\s?&\s?a|last|recent|current|please)\s+)")
_THIS = r"(?:this|that|these|those|the|our|my|whole|full|entire|copy|transcript|all)"
_BACK = r"(?:yesterday|before|earlier|last\s+(?:time|week|month|night)|the\s+other\s+day)"
_ASK = r"(?:(?:hey|hi|ok|okay|and|please|can|could|will|would|you|i|want|need|like|i['’]?d|to)[\s,]+)*"
_WANTS = {
    COPY: re.compile(
        rf"\b{_SEND}\s+{_FILLER}*{_THIS}\s+{_FILLER}*{_CHAT}\b"
        rf"|\b(?:copy|transcript)\s+of\s+{_FILLER}*{_CHAT}\b"
        r"|\bcopy\s+of\s+(?:all\s+(?:of\s+)?)?(?:this|everything)\W*$"
        r"|\b(?:e[\s-]?mail|send|mail|forward)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:these|those|this|the|our|my)\s+"
        r"(?:questions?|answers?|messages?|q\s?&\s?a)\b"
        r"|\b(?:e[\s-]?mail|send|mail|forward)\s+(?:all\s+(?:of\s+)?)?(?:this|everything)\s+to\s+"
        r"(?:me|my\s+(?:e-?mail|inbox))\b"
        r"|\b(?:e[\s-]?mail|send)\s+me\s+(?:all\s+of\s+)?(?:this|everything(?:\s+we\s+\w+.*)?)\W*$",
        re.IGNORECASE),
    OPEN: re.compile(
        r"\bi(?:['’]?ve|\s+have)?\s+(?:been|was)\s+here\s+(?:already|" + _BACK + r")\b"
        r"|\b(?:we|i)(?:['’]?ve|\s+have)?\s+(?:already\s+)?(?:talked|spoke|spoken|chatted|met)"
        r"(?:\s+(?:to|with)\s+you)?\s+" + _BACK + r"\b"
        r"|\bdo\s+you\s+(?:still\s+)?(?:remember|recogni[sz]e|know)\s+(?:me|who\s+i\s+am|our\s+\w+)\b"
        rf"|\bwhere\s+we\s+left\s+off\b|\bcontinue\s+(?:our|my)\s+(?:last|previous|earlier)\s+{_CHAT}",
        re.IGNORECASE),
    SAVE: re.compile(
        rf"^\W*{_ASK}(?:remember|memori[sz]e)\s+(?:me|who\s+i\s+am|(?:this|our)\s+{_CHAT}"
        r"|(?:this|it|that|everything|my\s+\w+)\s+for\s+(?:the\s+)?next\s+time)\b"
        r"|\b(?:save|keep)\s+(?:this|it|that|everything|my\s+\w+|our\s+\w+)\s+for\s+(?:the\s+)?next\s+time\b"
        rf"|\band\s+remember\s+me\b", re.IGNORECASE),
    FORGET: re.compile(
        rf"^\W*{_ASK}(?:forget\s+(?:about\s+|everything\s+about\s+)?me\b"
        r"|(?:delete|remove|erase)\s+(?:my|the)\s+(?:note|data|info|information|details)\b)",
        re.IGNORECASE),
}
#: Worth asking the model about, when no pattern above fits.
_HINT = re.compile(
    r"\be[\s-]?mail|\bmail\b|\bsend|\bforward\b|\bcopy\b|\btranscript|\bsave\b|\bdownload|\bremember"
    r"|\bmemori[sz]e|\brecogni[sz]e|\bforget|\bdelete|\berase|\w*convers\w*|\bchat\b|\bnext\s+time\b"
    r"|\blast\s+time\b|\bhere\s+before\b", re.IGNORECASE)
#: Agreeing to be remembered, when no code is left to type.
AGREE = "Yes, remember me"
_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|ya|sure|ok|okay|please|do|go ahead|fine|i agree|remember me|"
                  r"that['’]?s|it['’]?s|is|all right|alright|\W)+$", re.IGNORECASE)
_STOP = re.compile(r"^\W*(?:no\s+thanks?|never\s*mind|cancel|stop|forget it)\b", re.IGNORECASE)


@dataclass
class Keeping:
    """A remembered visitor's spreadsheet, as far as this visit has filled it."""
    note_id: str
    rows: int = 0
    gone: bool = False


@st.cache_resource(show_spinner=False)
def _writer() -> ThreadPoolExecutor:
    """One thing after another, so that rows stay in order and no visitor waits."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="keep")


@st.cache_resource(show_spinner=False)
def _copies() -> resume_mail.SendLimiter:
    """One counter for every visitor, kept until the app restarts."""
    return resume_mail.SendLimiter(COPIES_PER_DAY, per_address=COPIES_PER_ADDRESS)


def can_copy(cfg: AppConfig) -> bool:
    return bool(cfg.ui.keep_chat and report.can_send(cfg) and codes.mail_settings(cfg))


def can_remember(cfg: AppConfig) -> bool:
    return can_copy(cfg) and owner.can(REMEMBER)


def _state() -> dict:
    return st.session_state.get("keep") or {}


def in_progress() -> bool:
    return bool(_state())


def forget() -> None:
    st.session_state.keep = None


def caption() -> str | None:
    return {"who": "Type your email address",
            "code": "Type the 6-digit code from the email",
            "agree": "Say yes, or no thanks"}.get(_state().get("stage"))


def options() -> list[str]:
    return {"code": [codes.RESEND], "agree": [AGREE, "No thanks"]}.get(_state().get("stage"), [])


def _wants(text: str) -> set[str]:
    found = {want for want, pattern in _WANTS.items() if pattern.search(text)}
    return found - {SAVE} if OPEN in found else found


def _meant(cfg: AppConfig, text: str) -> set[str]:
    """What an unusual or misheard message asks for, as the model reads it.

    Patterns can't list every way to say this, least of all what a microphone
    makes of it. One short call, and only when a word hints at it. Never for a
    message with an address in it.
    """
    if (not _HINT.search(text) or "@" in text or len(text) > MAX_MEANT or not can_copy(cfg)
            or resume.handles(cfg, text) or booking.handles(cfg, text)
            or text in {q for rule in cfg.ui.follow_ups for q in rule.questions}
            or text in {a.question for a in cfg.ui.quick_actions}):
        return set()

    def call(model: str):
        return build_llm(cfg, model).invoke(keep_intent_prompt(cfg).format(question=text))

    try:
        word = run_with_fallback(cfg, call).text.strip(" .*\n").lower()
    except Exception:   # no key, or every model is busy: answer it as a question
        return set()
    return {word} if word in _WANTS else set()


def _asks(cfg: AppConfig, text: str) -> set[str]:
    """`handles` and `reply` both ask, so the answer for a message is kept."""
    last = st.session_state.get("keep_asked")
    if not last or last[0] != text:
        last = st.session_state.keep_asked = (text, _wants(text) or _meant(cfg, text))
    return last[1]


def _agrees(text: str) -> bool:
    return _state().get("stage") == "agree" and bool(_YES.search(text))


def handles(cfg: AppConfig, text: str) -> bool:
    """Is this message about keeping the chat, rather than a question?"""
    if not cfg.ui.keep_chat:
        return False
    if in_progress() and ("@" in text or _STOP.search(text) or _agrees(text) or _state()["stage"] == "code"
                          and (codes.CODE.search(text) or codes.NEW_CODE.search(text))):
        return True
    return bool(_asks(cfg, text))


# ---------- what the page offers ----------

def _questions() -> int:
    return sum(m["role"] == "user" and "kind" not in m for m in st.session_state.transcript)


def _begin() -> None:
    picked = [ask for key, ask in (("keep_copy", ASK_COPY), ("keep_save", ASK_SAVE))
              if st.session_state.get(key)]
    if picked:
        st.session_state.keep_told = bool(st.session_state.get("keep_save"))
        asked = " and ".join(picked)
        st.session_state.pending_question = asked[0].upper() + asked[1:]


def _dismiss() -> None:
    st.session_state.keep_offered = True


def offer(cfg: AppConfig) -> None:
    """After a few questions: take this with you? Once, and easy to wave away."""
    settings = cfg.ui.keep_chat
    if (not can_copy(cfg) or st.session_state.get("keep_offered")
            or _questions() < settings.after_questions):
        return
    with st.form("keep_offer", border=False):
        st.markdown(f'<p class="keep-ask">{escape(settings.offer)}</p>', unsafe_allow_html=True)
        st.checkbox(settings.copy_label, key="keep_copy")
        if can_remember(cfg):
            st.checkbox(settings.remember_label, key="keep_save")
            st.markdown(f'<p class="keep-note">{escape(settings.remember_note)}</p>',
                        unsafe_allow_html=True)
        with st.container(horizontal=True):
            st.form_submit_button("Continue", on_click=_begin)
            st.form_submit_button("No thanks", on_click=_dismiss)


def returning(cfg: AppConfig) -> str | None:
    """The first screen's button for somebody who was here before."""
    return cfg.ui.keep_chat.returning if can_remember(cfg) else None


# ---------- the turns ----------

def reply(cfg: AppConfig, text: str) -> None:
    """Answer one turn of the exchange and add it to the transcript."""
    st.session_state.transcript.append({"role": "user", "content": text, "kind": KIND})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
        status = st.empty()
        status.markdown('<p class="clone-thinking">One moment</p>', unsafe_allow_html=True)
        answer = _answer(cfg, text)
        status.markdown(answer)
    st.session_state.transcript.append({"role": "assistant", "content": answer, "kind": KIND})


def _answer(cfg: AppConfig, text: str) -> str:
    step = in_progress() and ("@" in text or _STOP.search(text) or codes.NEW_CODE.search(text))
    wants = set() if _agrees(text) else _wants(text) if step else _asks(cfg, text)
    if not wants and _STOP.search(text):
        forget()
        return "No problem. Ask me anything else."
    if wants:
        if not can_copy(cfg):
            forget()
            return "I can't do that on this page right now. You can still ask me anything."
        if wants - {COPY} and not can_remember(cfg):
            log.warning("Remembering is off: %s", "the Google script is an older version or was not "
                        "reached" if owner.script() else "BOOKING_SCRIPT_URL or BOOKING_SCRIPT_KEY is missing")
            if COPY not in wants:
                forget()
                return ("I can't remember visitors right now. I can email you a copy of this "
                        "chat instead: just say \"email me this chat\".")
            wants = {COPY}
        if COPY in wants and not chat_copy.turns(st.session_state.transcript):
            return "There is nothing to send yet. Ask me something first."
        st.session_state.keep = {"wants": wants, "stage": "who", "email": None}
    try:
        return _step(cfg, text)
    except resume_mail.BadAddress:
        st.session_state.keep = {**_state(), "stage": "who", "email": None}
        return "The mail server didn't accept that address. Could you check it and type it again?"
    except resume_mail.LimitReached:
        forget()
        return "I can't send more emails to that address right now. Please try again tomorrow."
    except Exception as exc:
        # The type only: an SMTP error can quote the visitor's address.
        log.error("Keeping a chat failed: %s", type(exc).__name__)
        forget()
        return "Sorry, that didn't work just now. Please try again in a few minutes."


def _step(cfg: AppConfig, text: str) -> str:
    state = _state()
    address = resume_mail.find_address(text)
    if "@" in text and not address:
        return "I need one complete email address, like name@company.com. Could you type it again?"
    if state["wants"] == {FORGET} and not address and st.session_state.get("keeping"):
        return _finish(cfg, "")   # proven earlier in this visit
    if not address and not state["email"]:
        address = next(iter(st.session_state.get("proven", ())), None)
    if address:
        state = st.session_state.keep = {**state, "email": address}
    if not state["email"]:
        return " ".join(filter(None, (_ask_address(state["wants"]), _told(cfg))))
    if codes.proven(state["email"]):
        # Nothing is kept before they have read what.
        told = not _agrees(text) and _told(cfg)
        if told:
            st.session_state.keep = {**state, "stage": "agree"}
            return f"Happy to. {told} Is that all right?"
        return _finish(cfg, state["email"])

    typed = None if address else codes.CODE.search(text)
    if state["stage"] == "code" and typed:
        return codes.trouble_with(typed.group(0), state["email"]) or _finish(cfg, state["email"])
    if not codes.waiting(state["email"]) or codes.NEW_CODE.search(text):
        codes.send(cfg, state["email"], _purpose(state["wants"]))
    st.session_state.keep = {**state, "stage": "code"}
    return (f"I emailed a 6-digit code to {state['email']}, to check that it's yours. Type it here. "
            "If you don't see it, please check spam." + (f"\n\n{told}" if (told := _told(cfg)) else ""))


def _told(cfg: AppConfig) -> str:
    """What remembering keeps, for somebody who asks for it and hasn't read it yet."""
    if SAVE not in _state()["wants"] or st.session_state.get("keep_told"):
        return ""
    st.session_state.keep_told = True
    return cfg.ui.keep_chat.remember_note


def _ask_address(wants: set[str]) -> str:
    if OPEN in wants:
        return "Good to have you back. Which email address did you use last time?"
    if FORGET in wants:
        return "Sure. Which email address did you use? I'll send it a code, then delete everything I kept."
    if SAVE not in wants:
        return "Happy to. What email address should I send it to?"
    return "Happy to. What's your email address?"


def _purpose(wants: set[str]) -> str:
    return ("find your last chat" if OPEN in wants else "delete your data" if FORGET in wants
            else "keep your chat")


def _finish(cfg: AppConfig, email: str) -> str:
    wants = _state()["wants"]
    forget()
    if wants & {COPY, SAVE}:
        st.session_state.keep_offered = True
    said = []
    if COPY in wants:
        said.append(_send_copy(cfg, email))
    if FORGET in wants:
        said.append(_unremember(email))
    elif SAVE in wants:
        said.append(_remember(email))
    elif OPEN in wants:
        said.append(_recall(email))
    return "\n\n".join(said)


def _send_copy(cfg: AppConfig, email: str) -> str:
    settings, contact, mail = cfg.ui.keep_chat, cfg.ui.contact, cfg.ui.resume_email
    if st.session_state.get("copies_sent", 0) >= COPIES_PER_VISIT:
        return "I've already sent you this chat. If it isn't in the inbox, please check spam."
    try:
        _copies().reserve(email)
    except resume_mail.LimitReached:
        return "I can't email more copies today."
    attached = (PROJECT_ROOT / mail.file, mail.attachment_name) if resume.available(cfg) else None
    outro = ["My resume is attached."] if attached else []
    if cfg.ui.booking and cfg.ui.booking.url:
        outro.append(f"{cfg.ui.booking.label}: {cfg.ui.booking.url}")
    outro += [f"Portfolio: {cfg.ui.portfolio_url}", "", *settings.footer]
    user = os.environ[resume_mail.SMTP_USER_ENV].strip()
    try:
        codes.send_mail(cfg, chat_copy.build_message(
            st.session_state.transcript, settings.subject, settings.intro, outro, contact.name,
            user, contact.email or user, email, attached))
    except Exception as exc:
        log.error("Copy of the chat failed: %s", type(exc).__name__)
        _copies().release(email)
        return "Sorry, the copy didn't go out. Please ask again in a few minutes."
    st.session_state.copies_sent = st.session_state.get("copies_sent", 0) + 1
    return (f"Done. A copy of this chat{' and my resume are' if attached else ' is'} on the way to "
            f"{email}. If you don't see it in a few minutes, please check spam.")


def _remember(email: str) -> str:
    script, note = owner.script(), visitor.note()
    keeping = st.session_state.get("keeping")
    note_id = script.note_id(email)
    if not keeping or keeping.gone or keeping.note_id != note_id:
        keeping = Keeping(note_id)
    try:
        _writer().submit(_write, script, keeping, note.saved(), _rows(), email).result()
    except Exception as exc:
        log.error("Visitor not saved: %s", type(exc).__name__)
        return "Sorry, I couldn't save that just now. Please ask again in a few minutes."
    st.session_state.keeping = keeping
    what = note.in_words()
    return ((f"I'll remember that {what}." if what else "I'll remember you.")
            + " Our chat is saved, and I'll keep adding to it while we talk. Next time, say \"I've been "
              "here before\". To have all of it deleted, say \"forget me\".")


def _rows() -> list[tuple[str, str, float]]:
    return chat_copy.rows(st.session_state.transcript)


def _write(script: OwnerScript, keeping: Keeping, note: dict, rows: list[tuple[str, str, float]],
           email: str = "") -> None:
    """What isn't in their spreadsheet yet, also when the last try failed."""
    if keeping.gone:
        return
    if script.remember(keeping.note_id, note, rows[keeping.rows:], email):
        keeping.rows = len(rows)
    else:   # deleted from another window, or by the owner
        keeping.gone = True


def _recall(email: str) -> str:
    script = owner.script()
    note_id = script.note_id(email)
    found = script.recall(note_id)
    if not found:
        return ("I don't have anything for that address. It may have expired, or it was another one. "
                "We can simply start fresh: what would you like to know?")
    kept, saved = found
    day = datetime.fromtimestamp(saved, _zone())
    last = f"{day:%b} {day.day}, {day.year}"
    before, now = Visitor.from_saved(kept, last), visitor.note()
    # What they told me in this visit is newer.
    st.session_state.visitor = Visitor(
        now.role or before.role, now.company or before.company, now.needs or before.needs,
        list(dict.fromkeys([*before.topics, *now.topics])),
        list(dict.fromkeys([*before.subjects, *now.subjects])), last_visit=last)
    st.session_state.keeping = Keeping(note_id)
    st.session_state.keep_offered = True
    what = before.in_words()
    return (f"Welcome back. When we spoke on {last}, " + (f"{what}." if what else "we had just started.")
            + " I'll add today's chat to the one I kept; say \"forget me\" to delete it all."
              " Where would you like to pick up?")


def _unremember(email: str) -> str:
    script, keeping = owner.script(), st.session_state.get("keeping")
    script.unremember(script.note_id(email) if email else keeping.note_id)
    st.session_state.keeping = None
    visitor.note().last_visit = ""
    return "Done. If I had kept anything under your address, all of it is deleted."


def _zone() -> ZoneInfo:
    try:
        return ZoneInfo(st.context.timezone)
    except Exception:   # not reported, or a name this machine doesn't know
        return ZoneInfo("America/Los_Angeles")


def update() -> None:
    """After an answer: add it to the spreadsheet of somebody who asked for one."""
    keeping = st.session_state.get("keeping")
    script = owner.script()
    if not keeping or keeping.gone or not script:
        return
    job = _writer().submit(_write, script, keeping, visitor.note().saved(), _rows())
    job.add_done_callback(lambda done: done.exception() and log.error(
        "Chat not saved: %s", type(done.exception()).__name__))


__all__ = ["KIND", "caption", "can_copy", "can_remember", "forget", "handles", "in_progress", "offer",
           "options", "reply", "returning", "update"]
