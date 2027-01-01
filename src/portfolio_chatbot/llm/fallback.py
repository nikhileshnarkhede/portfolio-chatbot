"""
fallback.py - the rate-limit fallback chain, isolated and testable.

Groq's free tier gives every model its own RPM/RPD/TPM/TPD quota, so a
429 on the primary is not "we are out of capacity", it is "try the next
model". The original app.py handled this inline inside the Streamlit render
loop, which meant the logic could only be exercised by actually hitting a rate
limit in a browser.

Here it is a pure function over a callable. `run_with_fallback` takes
`fn(model_name) -> Iterable[str] | str`, walks the model chain, and returns
everything the eval layer needs to reconstruct what happened:

* the text
* one `ModelAttempt` per model tried, in order, including the failures
* which model actually produced the answer
* where the next turn should start, so an exhausted primary is not re-hit
  every single turn

Streaming and non-streaming share this path. Pass `on_chunk` to render tokens
live (the UI does); omit it and the chunks are simply accumulated (eval does).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..config import AppConfig
from ..state import ModelAttempt, TokenUsage
from . import budget
from .provider import CLAUDE_MAX_TOKENS, MissingAPIKey, provider_of

log = logging.getLogger(__name__)

#: Substrings that mark a rate-limit rejection rather than a real failure.
RATE_LIMIT_MARKERS = ("rate_limit", "rate limit", "429", "too many requests")


def is_rate_limited(error: BaseException | str) -> bool:
    msg = str(error).lower()
    return any(m in msg for m in RATE_LIMIT_MARKERS)


def is_missing_model(error: BaseException | str) -> bool:
    """The provider has retired this model, or the key may not use it."""
    msg = str(error).lower()
    return any(m in msg for m in ("model_not_found", "model_decommissioned"))


class AllModelsFailed(RuntimeError):
    """Every model in the chain failed. Carries the per-model attempts."""

    def __init__(self, attempts: list[ModelAttempt], last_error: BaseException | None):
        self.attempts = attempts
        self.last_error = last_error
        self.rate_limited = bool(last_error) and is_rate_limited(last_error)
        tried = ", ".join(a["model"] for a in attempts) or "none"
        super().__init__(f"All models failed ({tried}). Last error: {last_error}")


def content_of(piece: Any) -> str:
    """Text out of a chunk, a message, or a plain string.

    `str(chunk)` returns the object's REPR, not its text - so a naive fallback
    silently accumulates "content='' additional_kwargs={}..." into the answer.
    Some providers also return content as a list of typed blocks rather than a
    string; both shapes are handled here so callers can hand this function raw
    provider objects and get text back.
    """
    if isinstance(piece, str):
        return piece
    content = getattr(piece, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return "" if content is None else str(content)


class UnusableReply(RuntimeError):
    """The model answered, but with nothing the caller can use. Reasoning models
    do this when they spend the whole output limit before the first word."""


def _is_single(produced: Any) -> bool:
    """True for a lone string or message, false for a stream of chunks."""
    return isinstance(produced, str) or hasattr(produced, "content")


def _refused(piece: Any) -> bool:
    """Claude's safety check stopped the answer, perhaps partway through."""
    return (getattr(piece, "response_metadata", None) or {}).get("stop_reason") == "refusal"


def harvest_usage(piece: Any) -> tuple[int, int] | None:
    """Pull (input_tokens, output_tokens) off a message or chunk, if present.

    Providers differ on where usage appears. LangChain normalizes it onto
    `usage_metadata`, but only populates it when the provider actually sends it -
    Groq attaches it to the FINAL streaming chunk, and some versions omit it
    entirely. Returning None (rather than zeros) keeps "not reported" separable
    from "no tokens used".
    """
    usage = getattr(piece, "usage_metadata", None)
    if not usage:
        return None
    try:
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    except (AttributeError, TypeError, ValueError):
        return None


def _price(cfg: AppConfig, model: str, tokens_in: int, tokens_out: int) -> float:
    """What a call costs in USD, from `llm.pricing`."""
    rate_in, rate_out = cfg.llm.rate_for(model)
    return (tokens_in * rate_in + tokens_out * rate_out) / 1_000_000


#: More than the longest prompt here: a job match, with the resume lines and the posting.
MOST_INPUT_TOKENS = 12_000


def _set_aside(cfg: AppConfig, model: str) -> budget.Hold | None:
    """The most this call can cost, taken from the day's budget. Only Claude has one."""
    if provider_of(model) != "claude":
        return None
    return budget.claude.hold(
        _price(cfg, model, MOST_INPUT_TOKENS, cfg.llm.max_tokens or CLAUDE_MAX_TOKENS))


@dataclass
class FallbackResult:
    text: str
    model_used: str
    attempts: list[ModelAttempt] = field(default_factory=list)
    next_start_index: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usage_available: bool = False
    ttft_s: float | None = None

    @property
    def fell_back(self) -> bool:
        return len(self.attempts) > 1

    def usage(self, cfg: AppConfig) -> TokenUsage:
        """Token counts plus cost, priced from `llm.pricing`."""
        cost = _price(cfg, self.model_used, self.input_tokens, self.output_tokens)
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
            cost_usd=round(cost, 6),
            available=self.usage_available,
        )


def _attempt_order(cfg: AppConfig, start_index: int, first: Sequence[str] = ()) -> list[int]:
    """Model indices to try: `first`, then where we last succeeded, wrapping around."""
    n = len(cfg.llm.model_chain)
    start = start_index % n if n else 0
    ahead = [cfg.llm.model_chain.index(model) for model in first]
    rest = list(range(start, n)) + list(range(0, start))
    return ahead + [i for i in rest if i not in ahead]


def run_with_fallback(
    cfg: AppConfig,
    fn: Callable[[str], Iterable[str] | str],
    *,
    start_index: int = 0,
    first: Sequence[str] = (),
    on_chunk: Callable[[str], None] | None = None,
    usable: Callable[[str], bool] = lambda text: bool(text.strip()),
) -> FallbackResult:
    """Run `fn` against the model chain until one succeeds.

    A rate-limit error, a retired model, or a reply that is not `usable`, moves
    to the next model.
    Any other error gives up on that provider - retrying a bad API key on three
    more of its models just burns quota. Another provider still gets its turn, so
    a Claude account that is out of credit, or down, falls back to Groq.
    A provider with no key, or with no money left for today, is passed over and is
    not recorded as an attempt.
    """
    attempts: list[ModelAttempt] = []
    last_error: BaseException | None = None
    no_key: MissingAPIKey | None = None
    spent: budget.BudgetSpent | None = None
    given_up: set[str] = set()

    for index in _attempt_order(cfg, start_index, first):
        model = cfg.llm.model_chain[index]
        if provider_of(model) in given_up:
            continue
        started = time.perf_counter()
        buffer: list[str] = []

        tokens_in = tokens_out = 0
        saw_usage = refused = False
        first_content_at: float | None = None
        held: budget.Hold | None = None

        try:
            held = _set_aside(cfg, model)
            produced = fn(model)
            if _is_single(produced):
                # Non-streaming: nothing is visible until the whole answer
                # arrives, so time-to-first-token IS total latency. Recorded
                # rather than left null, because that equality is the honest
                # answer to "how long before the user sees something".
                first_content_at = time.perf_counter()
                reported = harvest_usage(produced)
                if reported:
                    tokens_in, tokens_out = reported
                    saw_usage = True
                refused = _refused(produced)
                text = content_of(produced)
                buffer.append(text)
                if on_chunk:
                    on_chunk(text)
            else:
                for piece in produced:
                    reported = harvest_usage(piece)
                    if reported:
                        # Usage normally arrives once, on the final chunk. Summing
                        # rather than assigning keeps it correct if a provider
                        # emits it incrementally instead.
                        tokens_in += reported[0]
                        tokens_out += reported[1]
                        saw_usage = True
                    refused = refused or _refused(piece)
                    text = content_of(piece)
                    # First NON-EMPTY chunk. Providers commonly emit an empty
                    # role-only chunk first; counting it would flatter TTFT by
                    # measuring a packet the reader cannot see.
                    if first_content_at is None and text.strip():
                        first_content_at = time.perf_counter()
                    buffer.append(text)
                    if on_chunk:
                        on_chunk(text)

            if held and saw_usage:
                held.settle(_price(cfg, model, tokens_in, tokens_out))
            if refused or not usable("".join(buffer)):
                raise UnusableReply(f"{model} sent no usable reply after {tokens_out} output tokens")

            ttft = round(first_content_at - started, 3) if first_content_at else None
            attempts.append(ModelAttempt(
                model=model, ok=True, rate_limited=False, error=None,
                latency_s=round(time.perf_counter() - started, 3),
                input_tokens=tokens_in, output_tokens=tokens_out, ttft_s=ttft,
            ))
            return FallbackResult(
                text="".join(buffer), model_used=model,
                attempts=attempts, next_start_index=index if cfg.llm.remember_working_model else 0,
                input_tokens=tokens_in, output_tokens=tokens_out, usage_available=saw_usage,
                ttft_s=ttft,
            )

        except MissingAPIKey as exc:
            no_key = exc
            given_up.add(provider_of(model))
            if held:
                held.settle(0)

        except budget.BudgetSpent as exc:
            spent = exc
            given_up.add(provider_of(model))

        except Exception as exc:  # noqa: BLE001 - deliberately broad; recorded below
            last_error = exc
            # Turned away with an error status: not billed. After a timeout it may be.
            if held and not buffer and getattr(exc, "status_code", None):
                held.settle(0)
            limited = is_rate_limited(exc)
            attempts.append(ModelAttempt(
                model=model, ok=False, rate_limited=limited, error=str(exc)[:300],
                latency_s=round(time.perf_counter() - started, 3),
                input_tokens=tokens_in, output_tokens=tokens_out, ttft_s=None,
            ))
            if not (limited or is_missing_model(exc) or isinstance(exc, UnusableReply)):
                given_up.add(provider_of(model))
            log.warning("%s failed: %s", model, str(exc)[:300])
            if not cfg.llm.fallback_on_rate_limit:
                break

    raise AllModelsFailed(attempts, last_error or spent or no_key)


__all__ = [
    "run_with_fallback", "FallbackResult", "AllModelsFailed", "UnusableReply",
    "is_rate_limited", "is_missing_model", "harvest_usage", "content_of", "RATE_LIMIT_MARKERS",
]
