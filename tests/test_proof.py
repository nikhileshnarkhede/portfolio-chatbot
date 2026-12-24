"""Tests for the links under an answer. Pure lookups in the resume, no model."""

from __future__ import annotations

import pytest

from portfolio_chatbot import proof


def _labels(question, answer, cfg):
    return [p.label for p in proof.find(question, answer, cfg)]


@pytest.mark.parametrize("answer, expected", [
    ("I built TrustGate to audit models.", "TrustGate"),
    ("- **Music genre classification** with CNNs", "Music Genre"),
    ("See [the paper](https://doi.org/10.1007/s12008-026-02637-y).", "Hybrid ML Workflow"),
    ("I hold Introduction to Subagents.", "Introduction to Subagents"),
])
def test_what_the_answer_names_is_linked(cfg, answer, expected):
    (label,) = _labels("x", answer, cfg)
    assert expected in label


def test_a_paper_links_to_the_paper(cfg):
    found = proof.find("x", "My paper is called Confident, Not Calibrated.", cfg)
    assert [(p.kind, p.url) for p in found] == [("Paper", "https://arxiv.org/abs/2612.00235")]


def test_a_skill_question_is_backed_by_projects_that_list_the_skill(cfg):
    found = proof.find("Do you know LangChain?", "Yes, I use it often.", cfg)
    assert found and {p.kind for p in found} == {"Uses LangChain"}
    raw = cfg.resume_path.read_text(encoding="utf-8")
    assert all(p.url in raw for p in found)


@pytest.mark.parametrize("answer", ["I studied at UMass Dartmouth.",
                                    "I want applied machine learning and deep learning roles."])
def test_general_answers_get_no_links(cfg, answer):
    assert _labels("What are you looking for?", answer, cfg) == []


def test_every_link_is_on_the_allowlist_and_the_list_stays_short(cfg):
    raw = cfg.resume_path.read_text(encoding="utf-8")
    allowed = {u.rstrip("/") for u in cfg.safety.url_allowlist.normalized}
    assert all(i.proof.url.rstrip("/") in allowed for i in proof._items(raw, cfg))
    assert len(proof.find("x", raw, cfg)) == proof.MAX_SHOWN
