"""
expand_query.py - widen the text used for ranking.

Three modes, from `retrieval.query_expansion.mode`:

``keyword_rules``  the original app.py behaviour: append domain terms when the
                   question matches a rule. Free, deterministic, no LLM call.
``llm``            rewrite the question with the model, using the
                   `query_expansion` prompt. Can resolve follow-up pronouns
                   ("tell me more about that one") into standalone queries,
                   which keyword rules fundamentally cannot. Costs a call and
                   adds a second place the model can go wrong.
``none``           passthrough. The control arm - worth running, because
                   expansion is widely assumed to help and that assumption is
                   exactly the sort of thing this project exists to check.

The expanded text is used for RANKING only. Routing reads the raw question.

With `retrieval.query_expansion.follow_ups`, a question that leans on the one
before it ("tell me more about that one") is first written out in full by the
model, in any mode. That text is `resolved_question`, and it stands in for the
question from there on: routing, search and the answer all need to know what
"that one" is.
"""

from __future__ import annotations

import time
from langchain_core.runnables import RunnableConfig
from .. import followup, private_topics
from ..config import AppConfig
from ..memory import history
from ..state import GraphState
from . import app_config


def _keyword_expand(question: str, cfg: AppConfig) -> tuple[str, str | None]:
    lowered = question.lower()
    for rule in cfg.retrieval.query_expansion.rules:
        if any(k in lowered for k in rule.keywords):
            return f"{question} {rule.append}", rule.append
    return question, None


def _offered(cfg: AppConfig) -> set[str]:
    """The questions on the buttons. They are all clear on their own."""
    return {a.question for a in cfg.ui.quick_actions} | {
        q for rule in cfg.ui.follow_ups for q in rule.questions}


def _resolve(state: GraphState, cfg: AppConfig) -> str | None:
    """The follow-up as a question of its own. None when it is one already."""
    question, earlier = state.get("question", ""), list(state.get("messages") or [])[:-1]
    if not (earlier or state.get("summary")) or not followup.points_back(question) or (
            question in _offered(cfg)):
        return None
    text = question.lower()
    # These already have their own way to an answer.
    if (private_topics.find(question, cfg)
            or any(k in text for r in cfg.retrieval.routing.routes if r.answer for k in r.keywords)
            or state.get("job") and any(k in text for k in cfg.retrieval.job_match.later)):
        return None

    from ..llm.fallback import run_with_fallback
    from ..llm.provider import build_llm
    from ..prompts.loader import followup_prompt

    rendered = followup_prompt(cfg).format(
        question=question,
        chat_history=history.for_prompt(earlier, state.get("summary", ""), cfg))

    def call(model: str):
        return build_llm(cfg, model).invoke(rendered)

    try:
        text = followup.usable(run_with_fallback(
            cfg, call, start_index=int(state.get("model_start_index", 0) or 0)).text)
    except Exception:   # the raw question is what we had before
        return None
    return text if text and text.lower() != question.strip().lower() else None


def _llm_expand(question: str, cfg: AppConfig) -> str:
    from ..llm.fallback import run_with_fallback
    from ..llm.provider import build_llm
    from ..prompts.loader import query_expansion_prompt

    rendered = query_expansion_prompt(cfg).format(question=question)

    def call(model: str):
        return build_llm(cfg, model).invoke(rendered)

    # A failed rewrite must not fail the turn - fall back to the raw question.
    try:
        return run_with_fallback(cfg, call).text.strip() or question
    except Exception:
        return question


def expand_query(state: GraphState, config: RunnableConfig) -> dict:
    cfg = app_config(config)
    started = time.perf_counter()
    question = state.get("question", "")
    qe = cfg.retrieval.query_expansion

    resolved = None if state.get("matching") or not qe.follow_ups else _resolve(state, cfg)

    if resolved:
        # It names its subject now. The rules' extra words would blur that.
        expanded, note = resolved, "follow-up written out"
    elif state.get("matching") or not qe.enabled or qe.mode == "none":
        expanded, note = question, "disabled"
    elif qe.mode == "keyword_rules":
        expanded, appended = _keyword_expand(question, cfg)
        note = f"+'{appended}'" if appended else "no rule matched"
    elif qe.mode == "llm":
        expanded = _llm_expand(question, cfg)
        note = "llm rewrite" if expanded != question else "llm rewrite (unchanged)"
    else:  # pragma: no cover - config validation catches this
        raise ValueError(f"Unknown query expansion mode: {qe.mode!r}")

    return {
        "resolved_question": resolved or "",
        "expanded_question": expanded,
        "timings": {"expand_query": round(time.perf_counter() - started, 4)},
        "trace": [f"expand: {note}"],
    }


__all__ = ["expand_query"]
