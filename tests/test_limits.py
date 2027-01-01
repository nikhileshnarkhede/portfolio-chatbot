"""How much one visitor, and one day, may use."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from portfolio_chatbot.config import load_config
from portfolio_chatbot.llm import budget
from portfolio_chatbot.llm.fallback import AllModelsFailed, run_with_fallback
from tests.test_voice import FakeSpeaker, app, live  # noqa: F401 - fixtures

CLAUDE, GROQ = "claude-haiku-5-5", "openai/gpt-oss-20b"


def _answer(tokens_out=1_000_000):
    """One that costs $0.50 by default."""
    return lambda model: AIMessage(content=f"from {model}", usage_metadata={
        "input_tokens": 0, "output_tokens": tokens_out, "total_tokens": tokens_out})


# ---------- the day's budget ----------

def test_groq_answers_once_the_budget_is_used_up(cfg):
    budget.claude.set_daily(1.0)
    used = [run_with_fallback(cfg, _answer()).model_used for _ in range(4)]
    assert used == [CLAUDE, CLAUDE, GROQ, GROQ]


def test_ordinary_answers_fit_many_times_in_the_default_budget(cfg):
    budget.claude.set_daily(cfg.ui.limits.claude_usd_per_day)
    assert {run_with_fallback(cfg, _answer(1_400)).model_used for _ in range(1000)} == {CLAUDE}


def test_without_a_budget_nothing_is_limited(cfg):
    assert {run_with_fallback(cfg, _answer()).model_used for _ in range(5)} == {CLAUDE}


def test_an_answer_that_is_cut_off_is_counted_at_its_most(cfg):
    class Interrupted(BaseException):
        """As Streamlit does when the visitor asks something else."""

    def stream(model):
        yield "I built"
        raise Interrupted

    budget.claude.set_daily(0.0105)   # room for two calls at their most
    with pytest.raises(Interrupted):
        run_with_fallback(cfg, stream)
    assert run_with_fallback(cfg, _answer(1)).model_used == CLAUDE
    with pytest.raises(Interrupted):
        run_with_fallback(cfg, stream)
    assert run_with_fallback(cfg, _answer(1)).model_used == GROQ


@pytest.mark.parametrize("status, left", [(529, True), (None, False)])
def test_only_a_refused_request_is_known_to_be_free(cfg, status, left):
    def call(model):
        if model == CLAUDE:
            error = RuntimeError("overloaded" if status else "timed out")
            error.status_code = status
            raise error
        return "ok"

    budget.claude.set_daily(0.006)
    assert run_with_fallback(cfg, call).model_used == GROQ
    assert (run_with_fallback(cfg, _answer(1)).model_used == CLAUDE) is left


def test_the_budget_starts_again_the_next_day():
    day = SimpleNamespace(now=date(2027, 1, 1))
    b = budget.Budget(lambda: day.now)
    b.set_daily(1.0)
    yesterday = b.hold(0.9)
    with pytest.raises(budget.BudgetSpent):
        b.hold(0.2)
    day.now = date(2027, 1, 2)
    b.hold(0.9)
    yesterday.settle(0)   # finishes after midnight
    b.hold(0.9)
    with pytest.raises(budget.BudgetSpent):
        b.hold(0.2)


def test_no_money_and_no_other_model_says_so(cfg):
    only = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"model_chain": [CLAUDE]})})
    budget.claude.set_daily(0.001)
    with pytest.raises(AllModelsFailed, match="budget"):
        run_with_fallback(only, _answer())


def test_a_budget_for_an_unpriced_model_is_rejected():
    with pytest.raises(ValueError, match="llm.pricing"):
        load_config(overrides=['llm.model_chain=["claude-new-1"]', "llm.careful_model=null"])


# ---------- one visit ----------

ui = pytest.mark.ui


@ui
def test_the_last_question_gets_a_kind_reply_and_ways_to_reach_me(app, cfg, monkeypatch):  # noqa: F811
    from ui.components import chat

    app.run()
    app.session_state.turn_count = cfg.ui.limits.answers_per_visit - 1
    app.chat_input[0].set_value("Tell me about your projects").run()
    assert app.session_state.transcript[-1]["content"] == "I built **projects**."
    assert not [b for b in app.button if b.key and b.key.startswith("next_1_") and "resume" not in b.key]

    def never(*_, **__):
        raise AssertionError("the model was asked")

    monkeypatch.setattr(chat, "run_turn", never)
    app.chat_input[0].set_value("And your papers?").run()
    assert not app.exception
    assert app.session_state.transcript[-1]["content"] == cfg.ui.limits.reply
    links = " ".join(str(m.value) for m in app.markdown)
    assert "Email this question" in links and cfg.ui.booking.url in links


@ui
def test_a_call_can_still_be_booked_after_the_limit(app, cfg):  # noqa: F811
    app.run()
    app.session_state.turn_count = cfg.ui.limits.answers_per_visit
    app.chat_input[0].set_value("I want to book a call").run()
    assert not app.exception
    assert app.session_state.transcript[-1]["content"] != cfg.ui.limits.reply


@ui
def test_a_long_live_interview_does_not_reach_the_limit_through_noise(live, cfg):  # noqa: F811
    for n in range(3):
        live(f"What did you build in year {n}?")
        live("", over=True)
        live("Mm-hmm.", over=True)
    assert live.app.session_state.turn_count == 3


@ui
def test_the_limit_is_spoken_in_a_live_interview(live, cfg):  # noqa: F811
    live.app.session_state.turn_count = cfg.ui.limits.answers_per_visit
    live("What did you build?")
    assert FakeSpeaker.said[-1].startswith("You've asked me a lot of great questions")
