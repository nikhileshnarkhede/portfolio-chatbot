"""
route.py - question -> chunk_type filter.

Ports the `TYPE_ROUTES` table from app.py, now living in
`retrieval.routing.routes`. Rules are evaluated in config order and the first
keyword hit wins, so ordering is meaningful: "current job" must be checked
before the generic "job", or every question about a current role would be
answered from the whole employment history.

Routing runs on the RAW question, never the expanded one. That was a deliberate
choice in the original and it still holds: query expansion appends words like
"projects applications systems", which would make an expanded question about,
say, education match the projects rule instead.
`retrieval.routing.route_on` exposes the choice so the alternative can be
measured rather than argued about.

A follow-up that was written out in full is routed by that text: "what did you do
there?" has to reach the same route as the question it stands for.

Which rule fired is recorded even when nothing matched. The share of questions
falling through to MMR is a metric in its own right - it is how you notice a
routing-table edit quietly changing retrieval for questions you never tested.
"""

from __future__ import annotations

import time
from langchain_core.runnables import RunnableConfig
from ..state import GraphState, RouteDecision
from . import app_config


def _decision(matched: bool, rule=None, keyword=None, types=None, answer=None) -> RouteDecision:
    return RouteDecision(
        matched=matched, rule_name=rule, matched_keyword=keyword, answer=answer,
        chunk_types=list(types or []),
    )


def route(state: GraphState, config: RunnableConfig) -> dict:
    cfg = app_config(config)
    started = time.perf_counter()
    routing = cfg.retrieval.routing

    def done(decision: RouteDecision, note: str) -> dict:
        return {
            "route": decision,
            "timings": {"route": round(time.perf_counter() - started, 4)},
            "trace": [f"route: {note}"],
        }

    if state.get("matching"):
        return done(_decision(True, "job_match", types=cfg.retrieval.job_match.types), "job_match")

    if not routing.enabled:
        return done(_decision(False), "disabled")

    source = (state.get("expanded_question") if routing.route_on == "expanded_question"
              else state.get("resolved_question") or state.get("question")) or ""
    text = source.lower()

    # Interview answers come first in the table, so check them before the job.
    if state.get("job") and not any(k in text for r in routing.routes if r.answer for k in r.keywords):
        said = next((w for w in cfg.retrieval.job_match.later if w in text), None)
        if said:
            return done(_decision(True, "job", said, cfg.retrieval.job_match.types), f"job (on '{said}')")

    for rule in routing.routes:
        for keyword in rule.keywords:
            if keyword in text:
                return done(
                    _decision(True, rule.name, keyword, rule.types, rule.answer),
                    f"{rule.name} (on '{keyword}') -> {list(rule.types)}",
                )

    return done(_decision(False), "no match -> mmr")


__all__ = ["route"]
