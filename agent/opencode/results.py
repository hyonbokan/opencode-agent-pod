"""What one ``opencode serve`` session reports back: how it ended and what it produced."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class SessionEnd(StrEnum):
    """How one session stopped — the single fact a result carries about its ending."""

    REPLIED = "replied"  # the daemon returned a final message, however the model itself finished
    TIMED_OUT = "timed_out"
    # The daemon stopped answering health probes mid-run, distinct from a plain wall-clock timeout
    # where it is still responsive. Callers can recycle the daemon and retry on this signal alone.
    WEDGED = "wedged"
    OVER_BUDGET = "over_budget"
    TURNS_EXHAUSTED = "turns_exhausted"
    TRANSPORT_LOST = "transport_lost"  # the daemon went away under the session


class WrapUpReason(StrEnum):
    """Which limit made a run ask its sessions to wrap up."""

    BUDGET = "budget"
    TURNS = "turns"
    TIME = "time"


class TokenUsage(BaseModel):
    """Tokens summed over a run's model steps; a field stays None until some step reported it."""

    input: int | None = None
    output: int | None = None
    reasoning: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    total: int | None = None

    @classmethod
    def from_step(cls, tokens: Any) -> TokenUsage | None:
        """Read one step's opencode token breakdown, or None when the step carries none."""
        if not isinstance(tokens, dict):
            return None
        cache = tokens.get("cache")
        cache = cache if isinstance(cache, dict) else {}
        return cls(
            input=_count(tokens.get("input")),
            output=_count(tokens.get("output")),
            reasoning=_count(tokens.get("reasoning")),
            cache_read=_count(cache.get("read")),
            cache_write=_count(cache.get("write")),
            total=_count(tokens.get("total")),
        )

    def plus(self, other: TokenUsage | None) -> TokenUsage:
        """This usage and another added field by field."""
        if other is None:
            return self.model_copy()
        return TokenUsage(
            **{
                name: _add(getattr(self, name), getattr(other, name))
                for name in TokenUsage.model_fields
            }
        )

    @property
    def any_spent(self) -> bool:
        """Whether any token count is above zero."""
        return any(getattr(self, name) for name in TokenUsage.model_fields)


def add_usage(running: TokenUsage | None, more: TokenUsage | None) -> TokenUsage | None:
    """Two usages added together; None only when both are."""
    if running is None:
        return more.model_copy() if more is not None else None
    return running.plus(more)


@dataclass
class DriverResult:
    parsed: ParsedRun
    returncode: int | None
    duration_ms: int
    end: SessionEnd = SessionEnd.REPLIED
    subagent_cost_usd: float = 0.0  # the part of the run's spend made by subagent steps
    subagent_usage: TokenUsage | None = None  # the part of the run's tokens used by subagent steps
    # The opencode session this run used. A wedged run's session outlives the dead daemon (opencode's
    # store is daemon-independent), so the runner can continue it on a fresh daemon.
    session_id: str | None = None
    wrap_up_reason: WrapUpReason | None = None


@dataclass
class ParsedRun:
    """The information the runner needs, reconstructed from the event stream."""

    text: str = ""
    structured: Any | None = None  # structured output from the run (validated by the caller)
    cost_usd: float | None = None  # None when no spend was observed, distinct from a $0 run
    usage: TokenUsage | None = None  # None when no step was observed
    num_turns: int | None = None  # None when no step was observed
    error: str | None = None
    finish: str | None = None  # the final message's finish reason; "stop" means the model concluded
    # Whether cost_usd is the session's whole spend rather than this run's own. Set only when the
    # live stream gave nothing and the session's aggregate was read instead — on a resumed session
    # that aggregate already covers the earlier attempts, so the caller must not add them again.
    cost_is_session_total: bool = False
    # The provider failed the call after opencode's own retries, so another model could still answer
    provider_failed: bool = False


def _count(value: Any) -> int | None:
    # bool is an int subclass but never a token count
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _add(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return left + right
