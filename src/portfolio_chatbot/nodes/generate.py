"""
generate.py - render the prompt, call the model, keep the raw output.

What this node writes is `draft_answer`, never `answer`. The distinction is
load-bearing: `sanitize` runs next and produces `answer`, and keeping both is
the only way to measure how often the model attempts a URL the allowlist has
to strip. A node that wrote straight to `answer` would destroy that evidence.

Failure is handled here rather than allowed to escape. If every model in the
chain fails, the turn still produces a usable reply and an `error` field - an
eval run over a hundred questions must not abort on question 43 because the
free tier ran dry, and the run log needs to record the failure as data.
"""

from __future__ import annotations

import time
from typing import Callable

from langchain_core.runnables import RunnableConfig

from ..llm.fallback import AllModelsFailed, run_with_fallback
from ..llm.provider import build_llm
from .. import interview, job_match, job_posting, private_topics
from ..memory import history
from ..prompts.loader import facts_prompt, job_match_prompt, system_prompt
from ..state import GraphState
from . import app_config

# The replies shown when the whole chain is exhausted live in config
# (`ui.rate_limited_reply`, `ui.failure_reply`), in the owner's voice - it is
# still their chatbot speaking, and a fork must not show someone else's email.


def generate(state: GraphState, config: RunnableConfig, *,
             on_chunk: Callable[[str], None] | None = None) -> dict:
    """Produce `draft_answer`.

    `on_chunk` renders tokens as they arrive. Inside a compiled graph a node is
    called as `node(state, config)`, so the UI passes its callback through
    `config["configurable"]["on_chunk"]` instead; the keyword argument is for
    calling this node directly. An eval run passes neither and takes exactly
    the same code path with no display attached.
    """
    cfg = app_config(config)
    started = time.perf_counter()

    if on_chunk is None and isinstance(config, dict):
        on_chunk = config.get("configurable", {}).get("on_chunk")

    matching, note_below = bool(state.get("matching")), ""
    question = state.get("resolved_question") or state.get("question", "")
    private = None if matching else private_topics.find(question, cfg)
    named = (state.get("route") or {}).get("answer")
    written = private.reply if private else interview.answer(named, cfg) if named else None
    if written:
        return {
            "draft_answer": written,
            "model_used": "",
            "error": None,
            "timings": {"generate": round(time.perf_counter() - started, 4)},
            "trace": [f"generate: {'private topic' if private else 'interview answer'}, no model"],
        }

    # Answers a recruiter acts on are built from resume lines the larger
    # models pick. Left to write them, they added things.
    careful = matching or (state.get("route") or {}).get("rule_name") in cfg.llm.careful_routes
    lines = job_match.evidence(state.get("documents") or [], cfg) if careful else []
    job, in_job = private_topics.remove(state.get("job") or "", cfg)
    if matching:
        resume = cfg.resume_path.read_text(encoding="utf-8")
        only_title = job_posting.is_short(job) and "\n" not in job
        rendered = job_match_prompt(cfg).format(context=job_match.numbered(lines),
                                                  job=job_match.numbered_job(job, only_title))

        def build(picked: str) -> str | None:
            return job_match.render(picked, lines, job, only_title, resume)

        if in_job and in_job.in_job:
            note_below = f"\n\n{in_job.in_job}"
    else:
        rendered = (facts_prompt(cfg) if careful else system_prompt(cfg)).format(
            context=job_match.numbered(lines) if careful else state.get("context", ""),
            question=question,
            chat_history=history.for_prompt(
                state.get("messages") or [], state.get("summary", ""), cfg, job,
                # Lines are picked for the question alone, not for what was told before.
                visitor="" if careful else state.get("visitor", ""),
            ),
        )

        def build(picked: str) -> str | None:
            return job_match.quoted(picked, lines)

    careful_cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(
        update={"temperature": cfg.llm.careful_temperature,
                "reasoning_effort": cfg.llm.careful_reasoning_effort})})

    def call(model: str):
        # Hand the raw chunks/message to the fallback rather than mapping to
        # .content here. Token usage rides on the message object, so extracting
        # text early would throw it away before it could be recorded - and the
        # loss would be silent, showing up only as usage_reported = 0.
        llm = build_llm(careful_cfg if careful else cfg, model)
        return llm.stream(rendered) if cfg.llm.streaming else llm.invoke(rendered)

    start_index = int(state.get("model_start_index", 0) or 0)

    try:
        if careful:   # it picks lines; nobody should watch that
            result = run_with_fallback(cfg, call, start_index=start_index, first=cfg.llm.careful_models,
                                       usable=lambda t: build(t) is not None)
        else:
            result = run_with_fallback(cfg, call, start_index=start_index, on_chunk=on_chunk)
    except AllModelsFailed as exc:
        reply = cfg.ui.rate_limited_reply if exc.rate_limited else cfg.ui.failure_reply
        return {
            "draft_answer": reply,
            "model_used": "",
            "model_attempts": exc.attempts,
            "error": str(exc)[:500],
            "timings": {"generate": round(time.perf_counter() - started, 4)},
            "trace": [f"generate: FAILED after {len(exc.attempts)} model(s)"],
        }

    text = build(result.text) if careful else result.text

    usage = result.usage(cfg)
    note = f"{result.model_used}"
    if result.fell_back:
        note += f" (fell back past {len(result.attempts) - 1})"
    if usage["available"]:
        note += f" [{usage['input_tokens']}+{usage['output_tokens']} tok]"

    return {
        "draft_answer": text + note_below,
        "token_usage": usage,
        "ttft_s": result.ttft_s,
        "model_used": result.model_used,
        "model_attempts": result.attempts,
        # Where a careful answer ended says nothing about the usual model.
        "model_start_index": int(state.get("model_start_index", 0) or 0) if careful
        else result.next_start_index,
        "error": None,
        "timings": {"generate": round(time.perf_counter() - started, 4)},
        "trace": [f"generate: {note}"],
    }


__all__ = ["generate"]
