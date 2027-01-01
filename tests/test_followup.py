"""
Tests for writing a follow-up out in full before the search.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from portfolio_chatbot import followup
from portfolio_chatbot.config import load_config
from portfolio_chatbot.graph import clear_cache, run_turn


@pytest.mark.parametrize("question", [
    "Tell me more about that one", "And the others?", "What did you do there?", "Why?",
    "How long did it take?", "What about your education?", "Tell me about the first", "In production?",
])
def test_these_lean_on_the_conversation(question):
    assert followup.points_back(question)


def test_ordinary_and_suggested_questions_cost_no_extra_call(cfg, models):
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id="f0")
    for offered in ("What is your current role, and what came before it?", "How did you build this chatbot?"):
        assert followup.points_back(offered)
        run_turn(cfg, offered, thread_id="f0")
    assert not models["rewrite"]
    assert not followup.points_back("Are there any projects with computer vision?")


@pytest.mark.parametrize("wrote, kept", [
    ("\"What is TrustGate?\"\n", "What is TrustGate?"), ("", None), ("I built it.\nIt was fun.", None),
    ("x" * 400, None),
])
def test_only_one_question_is_used(wrote, kept):
    assert followup.usable(wrote) == kept


@pytest.fixture
def models(monkeypatch, fake_index):
    """Records prompts. `says` is what the rewriter writes, or an error."""
    seen = {"rewrite": [], "answer": [], "says": "Tell me more about TrustGate"}

    class Model:
        def __init__(self, kind):
            self.kind = kind

        def invoke(self, prompt):
            seen[self.kind].append(prompt)
            if isinstance(seen["says"], Exception):
                raise seen["says"]
            return AIMessage(content=seen["says"])

        def stream(self, prompt):
            seen["answer"].append(prompt)
            yield AIMessage(content="I built TrustGate.")

    monkeypatch.setattr("portfolio_chatbot.llm.provider.build_llm", lambda *_a: Model("rewrite"))
    monkeypatch.setattr("portfolio_chatbot.nodes.generate.build_llm", lambda *_a: Model("answer"))
    clear_cache()
    yield seen
    clear_cache()


def test_a_follow_up_is_searched_routed_and_answered_in_full(cfg, models):
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id="f1")
    assert not models["rewrite"], "nothing came before the first question"
    models["says"] = "What did you build in the TrustGate project?"
    final = run_turn(cfg, "what did you build there?", thread_id="f1")
    assert "I built TrustGate." in models["rewrite"][0]
    assert final["expanded_question"] == final["resolved_question"] == models["says"]
    assert final["question"] == "what did you build there?", "the report keeps their words"
    assert final["route"]["rule_name"] == "projects" and len(final["documents"]) <= cfg.retrieval.filtered.k
    assert f"Question: {models['says']}" in models["answer"][-1]
    later = run_turn(cfg, "Please describe everything about education", thread_id="f1")
    assert later["resolved_question"] == ""


def test_a_past_employer_in_a_follow_up_takes_the_careful_route(cfg, models):
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id="f2")
    models["says"] = "What did you do at Bajaj?"
    final = run_turn(cfg, "what did you do there?", thread_id="f2")
    assert final["route"]["rule_name"] in cfg.llm.careful_routes


def test_a_private_topic_is_still_private_when_it_is_only_pointed_at(cfg, models):
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id="f3")
    models["says"] = "Would you need visa sponsorship?"
    final = run_turn(cfg, "would you need that?", thread_id="f3")
    assert final["answer"] == cfg.safety.private_topics[0].reply


@pytest.mark.parametrize("trouble", [RuntimeError("down"), ""])
def test_when_the_rewrite_fails_the_question_is_asked_as_before(cfg, models, trouble):
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id=f"f4{trouble}")
    models["says"] = trouble
    final = run_turn(cfg, "tell me more about that one", thread_id=f"f4{trouble}")
    assert final["resolved_question"] == "" and final["answer"]


def test_it_can_be_turned_off(models):
    cfg = load_config(overrides=["retrieval.query_expansion.follow_ups=false"])
    run_turn(cfg, "Hello Nikhilesh, good morning", thread_id="f5")
    run_turn(cfg, "tell me more about that one", thread_id="f5")
    assert not models["rewrite"]
