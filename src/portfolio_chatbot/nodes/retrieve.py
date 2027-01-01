"""
retrieve.py - run the search and assemble the context block.

Thin by design: `tools/retriever_tool.py` does the work so it can be tested
without a graph. This node's job is to move data between the state and that
tool, and to record what actually happened.

Ranking uses the EXPANDED question; the chunk_type filter comes from the route
decision, which was made on the RAW question. Keeping those two inputs
separate is the whole reason both fields exist in the state.
"""

from __future__ import annotations

import re
import time

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from .. import job_posting
from ..state import GraphState
from ..tools import retriever_tool
from . import app_config


#: How many chunks of any type lead the results for a follow-up.
NEAREST = 4
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DATE = re.compile(r"(?:([a-z]{3})[a-z]*\s+)?(\d{4})")


def _ended(doc: Document) -> tuple[int, int, int, int]:
    """End, then start, of the job a chunk describes. No period sorts last."""
    period = str(doc.metadata.get("period") or "").lower()
    dates = [(int(y), _MONTHS.index(m) if m in _MONTHS else 0) for m, y in _DATE.findall(period)]
    if not dates:
        return (0, 0, 0, 0)
    return (*((9999, 0) if "present" in period else dates[-1]), *dates[0])


def retrieve(state: GraphState, config: RunnableConfig) -> dict:
    cfg = app_config(config)
    started = time.perf_counter()

    search_text = state.get("expanded_question") or state.get("question", "")
    route = state.get("route") or {}
    chunk_types = list(route.get("chunk_types") or [])

    if route.get("rule_name") in ("job_match", "job"):
        needs = [*job_posting.needs(state["job"]), *cfg.retrieval.job_match.always]
        docs, mode = retriever_tool.search_each(cfg, needs, chunk_types)
    else:
        docs, mode = retriever_tool.search(cfg, search_text, chunk_types)
        careful = route.get("rule_name") in cfg.llm.careful_routes
        if state.get("resolved_question") and mode == "filtered" and not careful:
            # "Which tools did you use in X?" goes to skills by its keyword, but it
            # is about X. Lead with what is closest whatever its type.
            near, _ = retriever_tool.search(cfg, search_text, None)
            docs = list({d.page_content: d for d in [*near[:NEAREST], *docs]}.values())
            docs = docs[:cfg.retrieval.filtered.k]
        if route.get("rule_name") == "current_role":
            # "What came before it?" is about dates, which a search can't rank.
            docs = sorted(sorted(docs, key=lambda d: d.metadata.get("part", 0)), key=_ended, reverse=True)
    context, truncated = retriever_tool.format_context(docs, cfg)

    note = f"{len(docs)} docs via {mode}"
    if truncated:
        note += f", context clipped at {cfg.retrieval.context.max_context_chars}"

    return {
        "documents": docs,
        "retrieval_mode": mode,
        "context": context,
        "context_chars": len(context),
        "context_truncated": truncated,
        "timings": {"retrieve": round(time.perf_counter() - started, 4)},
        "trace": [f"retrieve: {note}"],
    }


__all__ = ["retrieve"]
