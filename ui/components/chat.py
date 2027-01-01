"""
chat.py - message rendering and the streaming turn.

Two things here are worth knowing.

**The UI keeps its own message list.** `st.session_state.transcript` is what the
user sees; the graph's checkpointer holds the model's working history. They
diverge on purpose: summarization trims the graph's `messages` down to the last
few turns, and the person reading the page should not watch their conversation
disappear because the token budget needed trimming.

**Streaming goes through the graph, not around it.** The callback is passed via
`config["configurable"]["on_chunk"]`, so tokens render live while the exact same
node code path runs that an eval run uses. The alternative - calling the LLM
directly from the UI for streaming - is how the original ended up with the
pipeline duplicated inside the render loop.
"""

from __future__ import annotations

import html
import re
import time
from urllib.parse import quote, urlencode

import streamlit as st

from portfolio_chatbot import job_posting, proof, question_report
from portfolio_chatbot.config import AppConfig
from portfolio_chatbot.graph import run_turn
from ui.components import booking, keep, learning, report, visitor, voice

CURSOR = "▌"
FOLLOW_UPS_SHOWN = 3
_LINE_BREAK_TAG = re.compile(r"\s*<br\s*/?>\s*", re.IGNORECASE)


def init_state() -> None:
    st.session_state.setdefault("transcript", [])
    st.session_state.setdefault("pending_question", None)
    st.session_state.setdefault("last_state", None)
    st.session_state.setdefault("turn_count", 0)


def reset(thread_id: str) -> None:
    st.session_state.transcript = []
    st.session_state.last_state = None
    st.session_state.pending_question = None
    st.session_state.turn_count = 0
    st.session_state.resume_awaiting = False
    st.session_state.booking = None
    st.session_state.job_stage = None
    for key in ("keep", "keep_offered", "visitor", "job_named", "keeping", "keep_told"):
        st.session_state.pop(key, None)
    st.session_state.thread_id = thread_id


def ask_next(question: str) -> None:
    st.session_state.pending_question = question


def _question_button(label: str, question: str, key: str) -> None:
    """A button that asks `question`.

    The click is recorded with `on_click`, which Streamlit runs BEFORE the
    script reruns. Setting `pending_question` from the button's return value
    instead happened after `take_question` had already run on that rerun, so
    the question was only picked up on the next interaction - every button
    needed two clicks.
    """
    st.button(label, key=key, width="stretch",
              on_click=ask_next, args=(question,))


def quick_actions(cfg: AppConfig, resume_offer: str | None = None,
                  returning: str | None = None) -> None:
    """Starter questions, grouped in the order an interview usually runs."""
    if cfg.ui.job_match:
        with st.container(key="starters_job"):
            st.markdown(f'<h2 class="starter-group">{html.escape(cfg.ui.job_match.group)}</h2>',
                        unsafe_allow_html=True)
            _question_button(cfg.ui.job_match.offer, cfg.ui.job_match.offer, "starter_job_0")
            if returning:
                _question_button(returning, returning, "starter_back_0")

    groups: dict[str, list] = {}
    for action in cfg.ui.quick_actions:
        groups.setdefault(action.group, []).append(action)

    for g, (name, actions) in enumerate(groups.items()):
        with st.container(key=f"starters_{g}"):
            if name:
                st.markdown(f'<h2 class="starter-group">{html.escape(name)}</h2>',
                            unsafe_allow_html=True)
            for i, action in enumerate(actions):
                _question_button(action.label, action.question, f"starter_{g}_{i}")

    if resume_offer:
        with st.container(key="starters_resume"):
            st.markdown('<h2 class="starter-group">Resume</h2>', unsafe_allow_html=True)
            _question_button(resume_offer, resume_offer, "starter_resume_0")


def follow_up_questions(cfg: AppConfig, route: str | None, asked: list[str]) -> list[str]:
    """What to offer next: this topic's follow-ups, then unused starters.

    Pure config lookup on the route the graph already chose. It never calls the
    model, so suggestions cost no tokens and cannot promise an answer that the
    resume does not hold.
    """
    rules = cfg.ui.follow_ups
    match = (next((r for r in rules if route and route in r.after), None)
             or next((r for r in rules if not r.after), None))
    pool = (match.questions if match else []) + [a.question for a in cfg.ui.quick_actions]
    seen = {q.strip().lower() for q in asked}
    fresh = [q for q in dict.fromkeys(pool) if q.strip().lower() not in seen]
    return fresh[:FOLLOW_UPS_SHOWN]


def out_of_answers(cfg: AppConfig) -> bool:
    """Has this visitor had as many answers as one visit gets?"""
    limits = cfg.ui.limits
    return bool(limits and st.session_state.turn_count >= limits.answers_per_visit)


def next_steps(cfg: AppConfig, resume_offer: str | None = None) -> None:
    """Under the latest answer: where to go next, or the real person."""
    transcript = st.session_state.transcript
    if not transcript or transcript[-1]["role"] != "assistant":
        return

    # Turns about the resume or a call are not questions: one can be an address.
    # A job is asked about by its short label, not by the whole posting.
    asked = [m.get("label", m["content"]) for m in transcript
             if m["role"] == "user" and "kind" not in m]
    route = ((st.session_state.last_state or {}).get("route") or {}).get("rule_name")

    with st.container(key="next_steps"):
        for i, question in enumerate([] if out_of_answers(cfg)
                                     else follow_up_questions(cfg, route, asked)):
            _question_button(question, question, f"next_{len(asked)}_{i}")
        if resume_offer:
            _question_button(resume_offer, resume_offer, f"next_{len(asked)}_resume")
        if cfg.ui.contact.email and asked:
            query = urlencode({
                "subject": "A question from your AI clone",
                "body": f'I asked your AI clone: "{asked[-1]}"\n\n',
            }, quote_via=quote)
            call = booking.link(cfg, "ask-call")
            href = html.escape(f"mailto:{cfg.ui.contact.email}?{query}")
            st.markdown(f'<p class="ask-person">Want it from the real me? '
                        f'<a href="{href}">Email this question</a>'
                        f'{call and " or "}{call}</p>',
                        unsafe_allow_html=True)


def replies(options: list[str]) -> None:
    """Suggested replies while the clone waits for something other than a question."""
    turn = len(st.session_state.transcript)
    with st.container(key="next_steps"):
        for i, option in enumerate(options):
            _question_button(option, option, f"reply_{turn}_{i}")


def readable(answer: str) -> str:
    """The answer as drawn on the page.

    Models put `<br>` inside table cells. Raw HTML is escaped here, as it has
    to be for model output, so the tag would show as text. Display only: the
    transcript and the logged run keep what the model wrote.
    """
    return _LINE_BREAK_TAG.sub(" ", answer)


def _show_proof(items: list[proof.Proof]) -> None:
    if not items:
        return
    links = "".join(
        f'<li><a href="{html.escape(p.url)}" target="_blank" rel="noopener">'
        f'{html.escape(p.label)}</a> <span>{html.escape(p.kind)}</span></li>' for p in items)
    st.markdown(f'<div class="proof"><p>See the proof</p><ul>{links}</ul></div>',
                unsafe_allow_html=True)


def _proof_for(cfg: AppConfig, question: str, final) -> list[proof.Proof]:
    text = final["answer"]
    if not cfg.ui.show_proof or final.get("error") or question_report.is_unanswered(text):
        return []
    return proof.find(question, text, cfg)


def render_history(cfg: AppConfig) -> None:
    for message in st.session_state.transcript:
        avatar = cfg.ui.assistant_avatar if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(readable(message["content"]) if message["role"] == "assistant"
                        else message["content"])
            _show_proof(message.get("proof", []))


def take_question(cfg: AppConfig, caption: str | None = None, speak: bool = True) -> str | None:
    """Whatever the user asked this rerun: typed, spoken, or a suggested question."""
    spoken = voice.converse(cfg, hold=not speak)
    if speak and voice.can_listen(cfg):
        said = st.chat_input(caption or cfg.ui.caption, accept_audio=True, max_upload_size=10)
        # A plain string is what Streamlit's test harness sends.
        typed = said if isinstance(said, str) else said and said.text
        if said and not typed and said.audio:
            typed = voice.hear(cfg, said.audio)
    else:
        typed = st.chat_input(caption or cfg.ui.caption)
    asked = typed or spoken
    if not asked:
        asked, st.session_state.pending_question = st.session_state.pending_question, None
    if asked and st.session_state.get("live"):
        st.session_state.voice_reply = True
    return asked


def _excerpt(text: str, limit: int = 400) -> str:
    """The start of a pasted job description. The visitor knows the rest."""
    text = text if len(text) <= limit else text[:limit].rstrip() + "…"
    return re.sub(r"\s*\n\s*", "  \n", text.strip()).replace("\n- ", "\n• ").replace("\n* ", "\n• ")


def answer(cfg: AppConfig, question: str, thread_id: str, job: str | None = None) -> None:
    """Run one turn, streaming into the page.

    With `job`, the turn compares that job with the resume. The page shows what
    the visitor typed; the history and the report get the job's short label.
    """
    shown = {"role": "user", "content": _excerpt(question) if job else question, "at": time.time()}
    if job:
        question = shown["label"] = job_posting.label(job)
    st.session_state.transcript.append(shown)
    known = visitor.note()
    if job:
        known.hears_job(job, cfg)
        st.session_state.job_named = True
    else:
        known.hears(question)
    with st.chat_message("user"):
        st.markdown(shown["content"])

    if out_of_answers(cfg):
        reply = cfg.ui.limits.reply
        with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
            st.markdown(reply)
        st.session_state.transcript.append({"role": "assistant", "content": reply})
        return

    with st.chat_message("assistant", avatar=cfg.ui.assistant_avatar):
        status = st.empty()
        placeholder = st.empty()
        buffer: list[str] = []
        delay = cfg.ui.stream_delay

        doing = "Comparing the job with my resume" if job else "Checking my resume"
        status.markdown(f'<p class="clone-thinking">{doing}</p>', unsafe_allow_html=True)

        def on_chunk(piece: str) -> None:
            # Clear the status on the FIRST token, not when the turn finishes.
            # `st.spinner` wraps a whole block, so it used to sit there spinning
            # while the answer was already streaming underneath it - the reply
            # was visibly arriving and the page still said "Thinking". Perceived
            # latency is time-to-first-token, and this makes the UI report that
            # number instead of the total.
            if not buffer:
                status.empty()
            buffer.append(piece)
            placeholder.markdown(readable("".join(buffer)) + CURSOR)
            if delay:
                time.sleep(delay)

        final = run_turn(cfg, question, thread_id=thread_id, on_chunk=on_chunk, job=job,
                         known_job=None if job else visitor.known_job(), visitor=known.for_prompt())
        status.empty()   # non-streaming mode never fires on_chunk
        # For the app's log. The backup steps in without a word, so this is how
        # the owner sees who is answering. Never the question.
        print(f"answered by {final.get('model_used') or 'no model'}", flush=True)

        # Render the SANITIZED answer, not the streamed buffer. The buffer is
        # raw model output; the guard runs after generation, so a forged link
        # can be visible mid-stream and must not survive the final paint.
        placeholder.markdown(readable(final["answer"]))

        if final.get("error"):
            _failure_notice(final)
        items = _proof_for(cfg, question, final)
        _show_proof(items)

    message = {"role": "assistant", "content": final["answer"], "proof": items}
    st.session_state.transcript.append(message)
    report.record(cfg, question, final)
    message["log_id"] = learning.record(cfg, question, final, report.outcome_of(final))
    if not final.get("error"):
        known.hears_answer(final["answer"], (final.get("route") or {}).get("rule_name"), cfg)
        keep.update()
    st.session_state.last_state = final
    st.session_state.turn_count += 1

    if cfg.ui.show_debug:
        _field_rating(cfg, question, final)


def _failure_notice(final) -> None:
    """Say which failure this was, rather than assuming the common one.

    This used to hardcode "every model is at capacity" for ANY error, which
    contradicted the reply the graph had already written directly above it -
    `generate` distinguishes rate limits from everything else and only says
    "rate limits" when `is_rate_limited` agreed. So the page could show a
    generic failure message and a rate-limit explanation at the same time, and
    the explanation was the wrong one.

    Guessing costs real time here. "At capacity" means wait; a rejected key or
    a decommissioned model means the wait will never end.
    """
    from portfolio_chatbot.llm.fallback import is_rate_limited

    error = str(final.get("error") or "")
    attempts = final.get("model_attempts") or []
    lowered = error.lower()

    if is_rate_limited(error):
        st.warning(
            f"Rate limited on every model tried ({len(attempts)}). "
            "This one does clear on its own - try again in a few minutes."
        )
    elif "401" in error or "invalid api key" in lowered or "authentication" in lowered:
        st.error(
            "The API key was rejected. It is reaching the app, so this is the "
            "key itself rather than a missing one — check for surrounding "
            "quotes or a stray newline if it came from a `.env` file."
        )
    elif "404" in error or "does not exist" in lowered or "decommission" in lowered:
        st.error(
            "The provider does not recognise one of the models in `llm.model_chain`. "
            "Model IDs get retired; check the chain against "
            "https://console.groq.com/docs/models and "
            "https://platform.claude.com/docs/en/about-claude/models/overview."
        )
    else:
        st.error("The answer could not be generated. The details are below.")

    if error:
        with st.expander("What went wrong"):
            st.code(error, language="text")
            if attempts:
                st.caption("Models tried, in order: "
                           + ", ".join(a.get("model", "?") for a in attempts))


def _field_rating(cfg: AppConfig, question: str, final) -> None:
    """Inline 0-10 rating, debug mode only.

    Logged separately from the reference-set ratings and never counted toward a
    gate: you can see which config produced this answer, so it is not blind. Its
    value is as a source of NEW reference questions - a field rating of 3 is a
    case the golden set is missing.
    """
    from eval import ratings as ratings_mod

    with st.expander("Rate this answer", expanded=False):
        score = st.slider("0-10", 0, 10, 7, key=f"fr_{st.session_state.turn_count}")
        st.caption(ratings_mod.rubric_for(score))
        note = st.text_input("Note", key=f"frn_{st.session_state.turn_count}")
        if st.button("Save rating", key=f"frb_{st.session_state.turn_count}"):
            ratings_mod.save_field_rating(
                question, final.get("answer", ""), score, cfg.run_fingerprint, note)
            st.success("Logged. Field ratings inform the reference set; "
                       "they never gate a release.")


__all__ = ["init_state", "reset", "ask_next", "quick_actions", "follow_up_questions", "next_steps",
           "readable", "render_history", "replies", "take_question", "answer"]
