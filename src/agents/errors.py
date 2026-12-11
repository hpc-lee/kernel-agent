"""Typed execution failures shared by the business and adapter layers.

The existing exception hierarchy is preserved (callers catch specific
subclasses); ``kind`` makes the failure classes explicit and keeps the
repair loop from re-sniffing exception messages.
"""
from __future__ import annotations

from enum import Enum

__all__ = [
    "FailureKind",
    "Failure",
    "FeedbackError",
    "LintError",
    "CompileError",
    "ExecutionError",
    "NumericsError",
    "ProtocolError",
    "StabilityError",
    "ContractError",
    "NetworkError",
    "NcuError",
    "ServiceUnavailableAbort",
    "classify_failure",
]


class FailureKind(str, Enum):
    LINT = "lint"
    COMPILE = "compile"
    HANG = "hang"
    NUMERICS = "numerics"
    RUNTIME = "runtime"
    PROTOCOL = "protocol"
    STABILITY = "stability"
    CONTRACT = "contract"
    # The lint/compile service could not be reached. Not a property of the
    # candidate code and never a reason to ask the model for a repair.
    NETWORK = "network"


class Failure(Exception):
    """Base class for a classified execution failure."""

    kind: FailureKind

    def __init__(self, feedback: str, logging_message: str | None = None):
        self.feedback = feedback
        self.logging_message = feedback if logging_message is None else logging_message
        super().__init__(feedback)

    @property
    def report(self) -> str:
        return self.feedback


class FeedbackError(Failure):
    """Base for errors whose text is fed back to the LLM."""


class LintError(FeedbackError):
    kind = FailureKind.LINT


class CompileError(FeedbackError):
    kind = FailureKind.COMPILE


class ExecutionError(FeedbackError):
    kind = FailureKind.RUNTIME


class NumericsError(FeedbackError):
    kind = FailureKind.NUMERICS


class ProtocolError(FeedbackError):
    kind = FailureKind.PROTOCOL


class StabilityError(FeedbackError):
    kind = FailureKind.STABILITY


class ContractError(FeedbackError):
    """The candidate violates a static full-value-range contract."""

    kind = FailureKind.CONTRACT


class NetworkError(RuntimeError):
    """The lint/compile service failed before it could judge the candidate.

    Covers connection failures, client timeouts, and HTTP infrastructure
    responses (408/422/429/5xx, or a 4xx whose body is not a compiler
    diagnostic). Deliberately not a ``FeedbackError``: the candidate was
    never judged, so its text must not be fed back as a code defect.
    """

    kind = FailureKind.NETWORK

    def __init__(self, message: str, reason: str = "connection"):
        # Machine-readable sub-reason (connection, client-timeout,
        # service-5xx, service-timeout, ...) surfaced in logs/error events.
        self.reason = reason
        super().__init__(message)


class NcuError(RuntimeError):
    """NCU collection failed; callers must not degrade to code-only diagnosis."""


class ServiceUnavailableAbort(Exception):
    """The shared service is unavailable; abort the entire training run.

    Unlike an ordinary operator failure (which only returns False for that
    operator), every operator uses the same compile/GPU service: once it is
    down, continuing cannot succeed.
    """

    def __init__(self, message: str):
        super().__init__(message)


_HANG_MARKERS = ("timeout", "timed out", "time-out", "hang", "deadlock")


def classify_failure(error: BaseException) -> FailureKind:
    """Map an exception to one of the failure kinds."""
    msg = str(error).lower()
    if isinstance(error, NetworkError):
        return FailureKind.NETWORK
    if isinstance(error, ExecutionError) and any(m in msg for m in _HANG_MARKERS):
        return FailureKind.HANG
    if isinstance(error, Failure):
        kind = getattr(error, "kind", None)
        if kind is not None:
            return kind
    if isinstance(error, LintError) or "lint failed" in msg:
        return FailureKind.LINT
    if (
        isinstance(error, NumericsError)
        or "numerics" in msg
        or "verification failed" in msg
    ):
        return FailureKind.NUMERICS
    if any(m in msg for m in _HANG_MARKERS):
        return FailureKind.HANG
    if (
        isinstance(error, ExecutionError)
        or "execution failed" in msg
        or "cuda error" in msg
        or "illegal memory" in msg
    ):
        return FailureKind.RUNTIME
    return FailureKind.COMPILE
