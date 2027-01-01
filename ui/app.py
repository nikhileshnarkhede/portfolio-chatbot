"""
app.py - the Streamlit entry point.

    streamlit run ui/app.py

Deliberately thin. It loads config, wires secrets into the environment, draws
the chrome, and hands each question to the compiled graph. There is no
retrieval logic, no prompt text, and no model call in this file or anywhere
under `ui/` - that separation is what lets an eval run exercise the identical
pipeline with no display attached.

The original app.py was 1129 lines with all six concerns interleaved. This is
the same product with the pipeline lifted out.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st

# `streamlit run ui/app.py` puts the SCRIPT'S directory (ui/) on sys.path - not
# the project root, and not the working directory. So both the project root
# (for `ui.components`) and src/ (for `portfolio_chatbot`) have to be added
# here, before any first-party import.
_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(_ROOT), str(_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from portfolio_chatbot.call_booking import SCRIPT_KEY_ENV, SCRIPT_URL_ENV  # noqa: E402
from portfolio_chatbot.config import load_config  # noqa: E402
from portfolio_chatbot.llm import budget  # noqa: E402
from portfolio_chatbot.llm.provider import (  # noqa: E402
    API_KEY_ENV,
    API_KEY_FILE_ENV,
    CLAUDE_KEY_ENV,
    resolve_api_key,
    resolve_claude_key,
)
from portfolio_chatbot.resume_mail import SMTP_PASSWORD_ENV, SMTP_USER_ENV  # noqa: E402
from portfolio_chatbot.voice import HF_TOKEN_ENV, VOICE_REPO_ENV  # noqa: E402
from ui.components import (  # noqa: E402
    booking,
    chat,
    debug_panel,
    header,
    job,
    keep,
    learning,
    report,
    resume,
    sidebar_controls,
    voice,
)


def _secret(name: str, default: str | None = None) -> str | None:
    """Read one Streamlit secret, tolerating the absence of secrets.toml.

    `st.secrets` RAISES `StreamlitSecretNotFoundError` when no secrets file
    exists - it does not return empty. Without this guard the app dies on the
    first line for anyone who has not created the file yet, which is exactly
    the person who most needs to see the "add your API key" message.
    """
    try:
        value = st.secrets.get(name, None)
    except Exception:
        value = None
    # Environment fallback so `python scripts/serve.py --experiment X` works
    # without writing the choice into secrets.toml.
    return value if value is not None else os.environ.get(name, default)


def _load_secrets() -> bool:
    """Move Streamlit secrets into the environment.

    `llm/provider.py` reads `GROQ_API_KEY` from the environment so the CLI
    entrypoints and the app share one code path, and so the key never lands in
    the resolved config that gets written into `runs/`.

    secrets.toml wins when present, then `resolve_api_key()` covers the rest -
    the env var, `GROQ_API_KEY_FILE`, and a mounted secret file. Without that
    second call the page would report "no key configured" while sitting on a
    perfectly good key file.
    """
    key = _secret(API_KEY_ENV, "") or resolve_api_key()
    if key:
        os.environ[API_KEY_ENV] = str(key).strip()
    # Optional: Claude, the account that sends email, the script that books calls,
    # the token that downloads the voice, and where your own voice is.
    for name in (CLAUDE_KEY_ENV, SMTP_USER_ENV, SMTP_PASSWORD_ENV, SCRIPT_URL_ENV,
                 SCRIPT_KEY_ENV, HF_TOKEN_ENV, VOICE_REPO_ENV):
        value = _secret(name)
        if value:
            os.environ[name] = str(value)
    return bool(os.environ.get(API_KEY_ENV) or resolve_claude_key())


def _missing_key_notice() -> None:
    """What somebody sees when no key reached the app.

    Written for a stranger with their own Groq key, because that is who reads
    it: the three steps, in order, with nothing to work out. The routes that
    keep the key out of a shell history are in the expander below, not in the
    way of somebody who just wants the app running.
    """
    st.error("No Groq API key configured.")
    st.markdown(
        "This chatbot needs a **Groq API key** — it's free, and it stays yours. "
        "The key is read at startup and is never committed or logged."
    )

    st.markdown("**1.** Get a key at [console.groq.com/keys]"
                "(https://console.groq.com/keys) — it starts with `gsk_`.")
    st.markdown("**2.** Put it in `.streamlit/secrets.toml`:")
    st.code(f'{API_KEY_ENV} = "gsk_your_actual_key"', language="toml")
    st.markdown("**3.** Restart the app:")
    st.code("streamlit run ui/app.py", language="bash")

    st.markdown(f"To answer with Claude instead, add `{CLAUDE_KEY_ENV}` in the same place. "
                "It is billed per question, and Groq stays the backup.")

    with st.expander("Other ways to pass the key"):
        st.markdown("**An environment variable**, which the CLI entrypoints "
                    "(`scripts/ingest.py`, `scripts/run_eval.py`) read too:")
        st.code(
            f"# macOS / Linux\nexport {API_KEY_ENV}=gsk_...\n\n"
            f"# Windows PowerShell\n$env:{API_KEY_ENV} = \"gsk_...\"",
            language="bash",
        )
        st.markdown("**A key file**, so the key is never in your shell history "
                    "or in the environment of every process you launch:")
        st.code(
            f"# macOS / Linux\nexport {API_KEY_FILE_ENV}=/path/to/groq_api_key.txt\n\n"
            f"# Windows PowerShell\n$env:{API_KEY_FILE_ENV} = \"C:\\keys\\groq_api_key.txt\"",
            language="bash",
        )
        st.markdown(
            "Copy `secrets/groq_api_key.txt.example` to start from a template. "
            "The file can hold a bare key, `GROQ_API_KEY=...`, or a quoted "
            "value, with comments and blank lines around it — all three parse. "
            "A template left unedited resolves to *no key*, so you get this "
            "page rather than a 401 claiming your key is invalid."
        )
        st.markdown(
            "**On Streamlit Community Cloud**, put the key in the app's own "
            "Secrets settings rather than in the repository."
        )


@st.cache_resource(show_spinner=False)
def _build_index(fingerprint: str, _cfg) -> bool:
    """Build the index if this deployment has not got one. True if usable.

    `data/index/` is gitignored - it is derived data, and one directory per
    experiment fingerprint adds up fast - so a fresh Streamlit Cloud deploy
    arrives with the resume but no vectors, and there is no build hook to run
    `scripts/ingest.py` in. Building on first use is what closes that gap.

    Committing the index instead would look like the cheaper fix and mostly is
    not: the app has to embed the QUESTION on every turn, so MiniLM is
    downloaded either way. Shipping vectors would save embedding 61 chunks -
    seconds - while making derived data a thing that can drift from the resume
    it was built from.

    Cached on the FINGERPRINT, not on the config object: it is the identity of
    the index, so a config change rebuilds and a rerun does not. `_cfg` is
    underscore-prefixed so Streamlit does not try to hash a pydantic model.
    """
    from portfolio_chatbot.ingestion.build_index import build

    with st.spinner("Building the search index — first run only, about a minute…"):
        try:
            report = build(_cfg)
        except Exception as exc:
            st.error(f"Could not build the index for `{fingerprint}`.")
            st.code(str(exc), language="text")
            st.caption("Locally, `python scripts/ingest.py` does the same thing "
                       "with the full error.")
            return False

    if not report.skipped:
        st.success(f"Indexed {report.n_chunks} sections from the resume.")
    return True


def main() -> None:
    base = load_config(_secret("EXPERIMENT"))

    st.set_page_config(page_title=base.ui.page_title, page_icon=base.ui.page_icon,
                       layout="centered")
    header.inject_styles()

    chat.init_state()
    st.session_state.setdefault("thread_id", uuid.uuid4().hex[:12])

    cfg = base
    if base.ui.show_experiment_switcher:
        cfg, changed = sidebar_controls.render(base)
        if changed:
            chat.reset(uuid.uuid4().hex[:12])
            st.rerun()

    header.person(cfg)
    if cfg.ui.voice:
        voice.add_script(cfg)

    has_key = _load_secrets()
    budget.claude.set_daily(cfg.ui.limits.claude_usd_per_day if cfg.ui.limits else None)
    report.start(cfg)

    if not cfg.index_path.exists() and not _build_index(cfg.index_fingerprint, cfg):
        return

    # Read the question BEFORE drawing the first screen, so it disappears on the
    # same rerun that answers the first question rather than lingering above
    # the reply until the next interaction. `st.chat_input` is pinned to
    # the bottom of the page by Streamlit regardless of call order.
    question = chat.take_question(
        cfg, "Type your email address" if resume.awaiting_address()
        else job.caption() or booking.caption() or keep.caption(),
        # Addresses and codes are typed: one misheard letter sends them elsewhere.
        speak=not (resume.awaiting_address() or booking.in_progress() or keep.in_progress()))

    # Four fixed slots. Streamlit leaves the previous run's elements on the
    # page until this run ends, so without them the old suggestions would hang
    # under the answer for as long as it takes to write.
    first_screen = st.empty()
    conversation = st.container()
    # Emptied only for a new question: an emptied player would stop speaking.
    spoken = st.empty() if question else st.container()
    suggestions = st.empty()

    if not question and not st.session_state.transcript:
        with first_screen.container():
            asked = (cfg.ui.learning_log.notice if learning.configured(cfg)
                     else cfg.ui.question_report.notice if report.available(cfg) else "")
            header.opening(cfg, " ".join(filter(None, (asked, voice.notice(cfg)))))
            chat.quick_actions(cfg, resume.offer(cfg), keep.returning(cfg))

    with conversation:
        chat.render_history(cfg)

    # First, because a pasted job description can mention a resume or a call.
    if question and job.handles(cfg, question):
        resume.forget_request()
        booking.forget()
        keep.forget()
        with conversation:
            described = job.reply(cfg, question)
            if described and has_key:
                chat.answer(cfg, question, st.session_state.thread_id, job=described)
        if has_key or not described:
            st.rerun()   # the message box asks for something else now
        with conversation:
            _missing_key_notice()
        return

    if question and job.in_progress():
        # They moved on instead.
        job.forget()
        chat.ask_next(question)
        st.rerun()

    # Before the resume and a call, which are also asked for with "email me" and
    # an address.
    if question and keep.handles(cfg, question):
        resume.forget_request()
        booking.forget()
        with conversation:
            keep.reply(cfg, question)
        st.rerun()   # the message box asks for something else now

    if question and keep.in_progress():
        keep.forget()
        chat.ask_next(question)
        st.rerun()

    if question and resume.handles(cfg, question):
        booking.forget()
        with conversation:
            resume.reply(cfg, question)
        # The message box was drawn before this turn. Draw it again, so it asks
        # for the address, or for a question once the resume is on its way.
        st.rerun()

    if question and resume.awaiting_address():
        # They moved on instead. Same reason: start over with the usual box.
        resume.forget_request()
        chat.ask_next(question)
        st.rerun()

    if question and booking.handles(cfg, question):
        with conversation:
            booking.reply(cfg, question)
        st.rerun()   # the message box asks for something else now

    if question and booking.in_progress():
        booking.forget()
        chat.ask_next(question)
        st.rerun()

    if question:
        with conversation:
            if not has_key:
                _missing_key_notice()
            else:
                chat.answer(cfg, question, st.session_state.thread_id)

    with suggestions.container():
        learning.ask(cfg)
        if job.in_progress():
            chat.replies(job.options(cfg))
        elif booking.in_progress():
            chat.replies(booking.options())
        elif keep.in_progress():
            chat.replies(keep.options())
        elif not resume.awaiting_address():
            chat.next_steps(cfg, resume.offer(cfg))
            keep.offer(cfg)
    booking.start_in_chat(cfg, chat.ask_next)
    # Last, because a long answer takes a while to say and nothing should wait for it.
    with spoken.container() if question else spoken:
        voice.player(cfg)

    if st.session_state.get("show_debug", cfg.ui.show_debug):
        st.divider()
        st.subheader("Last turn")
        debug_panel.render(cfg, st.session_state.last_state)


if __name__ == "__main__":
    main()
