"""
Tests for the Streamlit app, via Streamlit's own AppTest harness.

These run the real script in-process, so they catch the class of failure that
never shows up in a unit test: an exception during page render, which Streamlit
displays as a stack trace where the app should be.

One such bug was found this way. `st.secrets.get()` RAISES
`StreamlitSecretNotFoundError` when no `secrets.toml` exists rather than
returning a default, so the app died on its first line for exactly the person
who most needed to see the "add your API key" message.
`test_app_renders_without_a_secrets_file` is the guard.

These are slower than the rest of the suite (each one boots a Streamlit script
run). Deselect them with `-m "not ui"` while iterating on the pipeline.
"""

from __future__ import annotations

import os
import shutil

import pytest

pytest.importorskip("streamlit")

from langchain_core.messages import AIMessage  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from portfolio_chatbot.config import PROJECT_ROOT  # noqa: E402

pytestmark = pytest.mark.ui

APP = str(PROJECT_ROOT / "ui" / "app.py")
ALLOWED = "https://github.com/nikhileshnarkhede"
FORGED = "https://evil.example.com"


class FakeLLM:
    def invoke(self, _p):
        return AIMessage(content="earlier turns")

    def stream(self, _p):
        for word in ["I built ", "projects. ", f"See [GitHub]({ALLOWED}) ", f"and [x]({FORGED})."]:
            yield AIMessage(content=word)


@pytest.fixture
def app(cfg, fake_index, monkeypatch):
    """The real app, with a fake index and a fake model."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    for module in ("generate", "summarize"):
        monkeypatch.setattr(f"portfolio_chatbot.nodes.{module}.build_llm",
                            lambda c, model=None: FakeLLM())
    from portfolio_chatbot import graph
    graph.clear_cache()
    return AppTest.from_file(APP, default_timeout=120)


@pytest.fixture
def no_secrets(monkeypatch):
    """Silence BOTH key sources: the environment and secrets.toml."""
    import streamlit.runtime.secrets as st_secrets

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(st_secrets.Secrets, "get",
                        lambda self, key, default=None: None, raising=False)


def test_app_renders_when_secrets_lookup_raises(app, monkeypatch):
    """REGRESSION: st.secrets.get() RAISES when no secrets.toml exists.

    Simulated rather than relying on the file being absent, so the test means
    the same thing on a machine that has one.
    """
    import streamlit.runtime.secrets as st_secrets

    def boom(self, *a, **k):
        raise st_secrets.StreamlitSecretNotFoundError("No secrets found")

    monkeypatch.setattr(st_secrets.Secrets, "get", boom, raising=False)
    app.run()
    assert not app.exception, [str(e.value) for e in app.exception]


def test_page_shows_title_and_starter_buttons(app, cfg):
    app.run()
    assert app.title[0].value == cfg.ui.heading
    assert [b.label for b in app.button] == [cfg.ui.job_match.offer, *(a.label for a in cfg.ui.quick_actions)]


def test_a_question_produces_a_sanitized_answer(app):
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()

    assert not app.exception, [str(e.value) for e in app.exception]
    assert len(app.chat_message) == 2

    reply = " ".join(str(m.value) for m in app.chat_message[-1].markdown)
    assert FORGED not in reply, "the guard must run before the final paint"
    assert ALLOWED in reply


def test_the_log_names_the_model_that_answered(app, cfg, capfd):
    app.run().chat_input[0].set_value("Tell me about your certifications").run()
    out = capfd.readouterr().out
    assert f"answered by {cfg.llm.primary_model}" in out and "certifications" not in out


def test_follow_ups_replace_the_starters_once_a_question_is_asked(app, cfg):
    app.run()
    app.chat_input[0].set_value("Tell me about your projects").run()

    projects = next(r for r in cfg.ui.follow_ups if "projects" in r.after)
    assert [b.label for b in app.button] == projects.questions
    assert not app.title, "the opening belongs to the first screen only"


def test_a_suggested_question_is_asked_on_the_first_click(app):
    app.run()
    app.button[1].click().run()
    assert len(app.chat_message) == 2
    app.button[0].click().run()
    assert len(app.chat_message) == 4


def test_follow_ups_skip_what_was_already_asked(cfg):
    from ui.components.chat import FOLLOW_UPS_SHOWN, follow_up_questions

    first = follow_up_questions(cfg, "projects", [])
    then = follow_up_questions(cfg, "projects", [first[0].upper()])
    assert first[0] not in then
    assert len(then) == FOLLOW_UPS_SHOWN, "topped up from the starters"


def test_follow_ups_fall_back_to_starters_without_rules(cfg):
    from ui.components.chat import follow_up_questions

    bare = cfg.model_copy(update={"ui": cfg.ui.model_copy(update={"follow_ups": []})})
    assert follow_up_questions(bare, "skills", []) == [
        a.question for a in cfg.ui.quick_actions][:3]


#: Where each suggested question has to land to find its evidence. Routing is by
#: keyword, first match wins, so a harmless rewording can send one to the wrong
#: part of the resume: "open source tools" goes to skills.
EXPECTED_ROUTES = {
    "Tell me about yourself.": "interview",
    "What are you looking for next?": "interview",
    "What is your current role, and what came before it?": "current_role",
    "What are your strongest technical skills?": "skills",
    "Which projects have you built with LLMs?": "projects",
    "What did your arXiv paper on calibration find?": "research",
    "What did you do in your internships?": "experience",
    "What would people who recommend you say about you?": "recommendations",
    "Which open source projects have you published?": "projects",
    "How did you build this chatbot?": "projects",
    "Which certifications do you hold in generative AI?": "certifications",
    "How did your research improve 3D printing?": "research",
    "What is the hardest technical problem you have solved?": "interview",
    "When can you start, and would you relocate?": "interview",
    "Which project are you proudest of?": "interview",
    "Why did you move from mechanical engineering to machine learning?": "interview",
    "Tell me about a time something went wrong.": "interview",
}


def test_every_suggested_question_reaches_its_topic(cfg, runnable_config):
    from portfolio_chatbot.nodes.route import route

    suggested = {a.question for a in cfg.ui.quick_actions}
    suggested |= {q for rule in cfg.ui.follow_ups for q in rule.questions}
    landed = {q: route({"question": q}, runnable_config)["route"]["rule_name"]
              for q in suggested}
    assert landed == EXPECTED_ROUTES


def test_a_changed_stylesheet_is_served_without_a_reboot(monkeypatch, tmp_path):
    """REGRESSION: the cache key was ignored, so a deploy kept the old styles."""
    from ui.components import header

    sheet = tmp_path / "styles.css"
    monkeypatch.setattr(header, "STYLES", sheet)
    sheet.write_text("old", encoding="utf-8")
    assert header._css(1) == "old"
    sheet.write_text("new", encoding="utf-8")
    assert header._css(2) == "new"


def test_line_break_tags_do_not_show_as_text():
    from ui.components.chat import readable

    assert readable("| Code <br> Page<BR/>Demo |") == "| Code Page Demo |"


def test_person_details_are_escaped_and_carry_the_email(cfg):
    from ui.components.header import _details

    fact = cfg.ui.contact.facts[0].model_copy(update={"value": "<b>R&D</b>"})
    contact = cfg.ui.contact.model_copy(update={"facts": [fact]})
    ui = cfg.ui.model_copy(update={"contact": contact})
    markup = _details(cfg.model_copy(update={"ui": ui}))
    assert "&lt;b&gt;R&amp;D&lt;/b&gt;" in markup
    assert f"mailto:{contact.email}" in markup


def test_missing_api_key_shows_a_message_not_a_crash(cfg, fake_index, no_secrets):
    """Both key sources must be silenced, not just the environment.

    An earlier version only deleted GROQ_API_KEY from the environment. That
    passed on a machine with no secrets.toml and failed on every machine that
    had one, because the app reads the key from secrets and puts it BACK into
    the environment. A test whose result depends on whether the developer has
    configured their own credentials is not testing the app.
    """
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert any("API key" in str(e.value) for e in at.error)


def test_app_runs_under_streamlits_own_sys_path(tmp_path):
    """REGRESSION: `streamlit run ui/app.py` puts ui/ on sys.path, NOT the root.

    This shipped broken once with a green suite, because pytest.ini had `.` on
    the path and the app never had to bootstrap its own. Run in a subprocess,
    from a different working directory, with only the script's own directory
    visible - which is what Streamlit actually does.
    """
    import subprocess
    import sys as _sys

    script = f"""
import sys, os
sys.path = [p for p in sys.path if p not in ('', os.getcwd())]
sys.path.insert(0, r{str(PROJECT_ROOT / 'ui')!r})
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(r{APP!r}, default_timeout=90)
at.run()
print("EXCEPTIONS", len(at.exception))
for e in at.exception:
    print("DETAIL", str(e.value)[:200])
"""
    result = subprocess.run(
        [_sys.executable, "-c", script], cwd=str(tmp_path),
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "PYTHONPATH": "", "GROQ_API_KEY": "test-key"},
    )
    assert "EXCEPTIONS 0" in result.stdout, result.stdout + result.stderr


def test_a_missing_index_is_built_rather_than_reported(cfg, monkeypatch, tmp_path):
    """REGRESSION: a fresh Streamlit Cloud deploy has no index, and no way to
    build one.

    `data/index/` is gitignored - it is derived data - so the first deploy came
    up with the resume present, the vectors absent, and a dead-end error saying
    "run python scripts/ingest.py" on a host where nobody can run anything. The
    app has to build it itself.

    The build is faked here: the real one downloads MiniLM, and this suite runs
    offline. What is under test is the WIRING - that a missing index reaches
    the builder instead of an error and a `return`.
    """
    import streamlit as st

    from portfolio_chatbot.ingestion import build_index

    st.cache_resource.clear()
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    built: list[str] = []

    def fake_build(config, **kwargs):
        built.append(config.index_fingerprint)
        config.index_path.mkdir(parents=True, exist_ok=True)

        class Report:
            skipped = False
            n_chunks = 61
        return Report()

    monkeypatch.setattr(build_index, "build", fake_build)

    index_dir = cfg.index_path
    existed = index_dir.exists()
    if existed:
        pytest.skip("an index already exists here; this covers the empty case")

    try:
        result = AppTest.from_file(APP, default_timeout=120).run()
        assert built == [cfg.index_fingerprint], "the app never asked for a build"
        assert not result.exception
        # It got PAST the index guard: the chat input only renders below it.
        assert result.chat_input, "the app stopped instead of continuing"
    finally:
        st.cache_resource.clear()
        shutil.rmtree(index_dir, ignore_errors=True)
