"""
Tests for the note about the visitor.
"""

from __future__ import annotations

import pytest

from portfolio_chatbot.visitor import Visitor, company_in

POSTING = """Senior Machine Learning Engineer

About Acme Robotics

We are looking for an engineer to build perception models.
Requirements
- 5 years of experience with Python and PyTorch
- Experience with deploying models on AWS
- Must be a US citizen, no visa sponsorship
Nice to have: LangGraph, which our agents are built with every day."""


@pytest.mark.parametrize("text, company", [
    ("Hi, I'm Jane from Acme, tell me about your projects", "Acme"),
    ("I work at Blue River Technology.", "Blue River Technology"),
    ("We're hiring an ML engineer at Stripe", "Stripe"),
    ("Company: OpenRobotics", "OpenRobotics"),
    ("Acme is hiring a data scientist", "Acme"),
    ("I'm interested in your work at Bajaj", None),
    ("What did you do at Choir Corp?", None),
    ("I'm hiring for Senior ML Engineer", None),
    ("We are looking for a data scientist", None),
])
def test_company(text, company):
    assert company_in(text) == company


def test_a_posting_gives_role_company_and_needs_without_private_topics(cfg):
    visitor = Visitor()
    visitor.hears_job(POSTING, cfg)
    assert visitor.role == "Senior Machine Learning Engineer" and visitor.company == "Acme Robotics"
    assert any("PyTorch" in need for need in visitor.needs)
    assert "visa" not in visitor.for_prompt() and "citizen" not in str(visitor.saved())


def test_the_two_short_answers_give_role_and_need(cfg):
    visitor = Visitor(company="Acme")
    visitor.hears_job("ML engineer at Globex\nWhat matters most: PyTorch and MLOps", cfg)
    assert (visitor.role, visitor.company, visitor.needs) == ("ML engineer", "Globex", ["PyTorch and MLOps"])
    assert visitor.job() == "ML engineer\nWhat matters most: PyTorch and MLOps"


def test_what_was_told_already_is_noted_once(cfg):
    visitor = Visitor()
    for _ in range(2):
        visitor.hears_answer("I built TrustGate to audit models.", "skills", cfg)
    assert visitor.topics == ["TrustGate"] and visitor.subjects == ["skills"]
    assert "TrustGate" in visitor.for_prompt() and "TrustGate, skills" in visitor.in_words()


def test_nothing_known_is_nothing_said():
    assert Visitor().for_prompt() == Visitor().in_words() == ""


def test_a_saved_note_comes_back_and_holds_nothing_else(cfg):
    visitor = Visitor(call_booked=True, resume_sent=True)
    visitor.hears_job(POSTING, cfg)
    saved = visitor.saved()
    assert set(saved) == {"role", "company", "needs", "topics", "subjects"}
    back = Visitor.from_saved(saved, "Jan 1, 2027")
    assert back.saved() == saved and not back.call_booked and "came back" in back.for_prompt()
    Visitor.from_saved({}, "")
