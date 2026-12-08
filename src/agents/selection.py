"""Measurement, routing, diagnosis, strategy selection, generation, repair."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import artifacts
from .adapters import compile_cu, lint_cu
from .errors import (
    ContractError,
    FailureKind,
    FeedbackError,
    NcuError,
    NetworkError,
)
from .mechanical_fixes import lint_with_mechanical_fixes
from .execution import (
    KernelEvaluator,
    classify_error,
    classify_failure,
    extract_error_report,
    harness_float_dtype,
    narrow_float_tokens,
    repair_guidance,
)
from .knowledge import KnowledgeBase, Route
from .llm import (
    ChatModel,
    NoResponseError,
    ParseError,
    parse_block,
    parse_code_fence,
    parse_field,
    parse_operator_type,
)
from .prompts import (
    commit_rule_text,
    extract_host_launch_function,
    build_bottleneck_prompt,
    build_early_stop_prompt,
    build_generation_prompt,
    build_launcher_prompt,
    build_reformat_prompt,
    build_repair_prompt,
    build_technique_prompt,
)
from .profiling import KernelProfiler
from .protocol import find_kernel_names
from .saturation import check_saturation

__all__ = [
    "LAUNCHER_ROUTE_SHARE",
    "MAX_FIX_ATTEMPTS",
    "MAX_REPAIR_CALLS",
    "NO_LAUNCHER_BOTTLENECK",
    "TOP_K_COVERAGE_THRESHOLD",
    "Measurement",
    "Diagnosis",
    "EarlyStopDecision",
    "TechniqueChoice",
    "Validation",
    "match_name",
    "detail_kernel_names",
    "measure_and_route",
    "diagnose",
    "choose_technique",
    "generate",
    "repair_until_valid",
    "should_stop_early",
    "commit_rule_text",
    "bare_launcher",
    "menu_entries",
    "tier",
    "TIER_FRESH",
    "TIER_TRIED",
    "TIER_COMMITTED",
    "TECHNIQUE_IMPLEMENT_FAILURE_LIMIT",
    "operator_type_hint",
    "saturation_settled",
    "repair_stop_text",
    "stopped_on_llm_fault",
]

LAUNCHER_ROUTE_SHARE = 0.20
# Ten LLM repair calls, plus the final validation that is not repaired.
MAX_REPAIR_CALLS = 10
MAX_FIX_ATTEMPTS = MAX_REPAIR_CALLS + 1
NO_LAUNCHER_BOTTLENECK = "no_launcher_bottleneck"
TOP_K_COVERAGE_THRESHOLD = 0.80
# A direction that fails to produce a valid candidate this many times in a row
# is treated as a harness/selection fault, not a bad candidate.
DIRECTION_FAILURE_LIMIT = 3
# Tiers, not a blacklist. A technique is demoted once it has produced a
# correct kernel on this version and measured no gain; it stays selectable
# because the next code version can change the answer. Nothing is ever
# removed for failing to compile: a compile error says the implementation was
# wrong, not that the idea is -- in this project's history a technique failed
# six times and then committed a 63x kernel on the seventh.
TIER_FRESH = 0      # never produced a correct kernel here
TIER_TRIED = 1      # correct, measured, no commit
TIER_COMMITTED = 2  # correct and committed

# A fresh entry that keeps failing to produce any kernel is still demoted, so
# a technique the model cannot implement stops crowding out the rest.
TECHNIQUE_IMPLEMENT_FAILURE_LIMIT = 4
# A bottleneck that is re-diagnosed this many times with no commit forces the
# next diagnosis to switch categories.
BOTTLENECK_SWITCH_LIMIT = 3
# Identical consecutive error reports tolerated inside one repair loop.
REPEAT_ERROR_LIMIT = 2
EMPTY_RESPONSE_FALLBACK = "no LLM answer"
UNPARSED_FALLBACK = "unparsed answer"
VERIFICATION_WARNING = (
    "VERIFICATION WARNING: this driver reports 'passed' for a kernel that "
    "writes no output. Numerics cannot reject a wrong kernel on this "
    "operator, so every speedup measured here is UNVERIFIED. Do not exploit "
    "the tolerance, skip outputs, or narrow the computation."
)

# Reference calls in the driver that identify an operator whose math has a
# tensor-core formulation. Read off the driver rather than the model's answer:
# the lane check has to be computed before the diagnosis exists.
_TENSOR_REFERENCE_CALLS = {
    "matmul": "gemm",
    "mm": "gemm",
    "bmm": "gemm",
    "einsum": "gemm",
    "addmm": "gemm",
    "baddbmm": "gemm",
    "conv1d": "conv",
    "conv2d": "conv",
    "conv3d": "conv",
    "conv_transpose1d": "conv",
    "conv_transpose2d": "conv",
    "conv_transpose3d": "conv",
}


def operator_type_hint(driver_code: str) -> str:
    """Best-effort operator type from the driver's reference call, or "".

    Only used to decide whether an idle tensor pipe is a missing lane. The
    model still names the type; this is the deterministic half of the check.
    """
    for match in re.finditer(r"(?:torch|at)::(\w+)\s*\(", driver_code or ""):
        found = _TENSOR_REFERENCE_CALLS.get(match.group(1).lower())
        if found:
            return found
    return ""


def _driver_dtype(driver_code: str) -> str:
    """Precision bucket from the declared dtype.

    The harness template mentions every dtype it can validate (``kb_poison``
    branches on kFloat16 / kFloat32 / kFloat64), so scanning for the first
    token that appears always finds kFloat16. The tensor's actual type is the
    one in the TensorOptions chain.
    """
    match = re.search(
        r"TensorOptions\(\)\s*\.dtype\(torch::(\w+)\)", driver_code or ""
    )
    if not match:
        return "fp32"
    return {
        "kFloat16": "fp16",
        "kHalf": "fp16",
        "kBFloat16": "bf16",
    }.get(match.group(1), "fp32")


def saturation_settled(
    ncu_summary: str, driver_code: str, operator_type: str = ""
) -> bool:
    """True when the profile alone settles the ceiling question.

    A kernel already at a hard ceiling with no removable blocker needs no
    further exploration to establish it; one whose utilization measures waste
    does. The step floor is waived only in the first case.
    """
    try:
        verdict = check_saturation(
            ncu_summary, _driver_dtype(driver_code), operator_type
        )
    except Exception:
        return False
    return verdict.saturated and not verdict.blockers


def _with_verification_warning(evidence: str, warning: str) -> str:
    if not warning:
        return evidence or ""
    return f"{warning}\n{evidence}" if evidence else warning


def _require_answer(text: str, purpose: str) -> str:
    """Treat an empty LLM reply as a fault, not as a silent fallback.

    The real client already raises NoResponseError; this also covers fakes and
    any transport that returns text without content.
    """
    if not (text or "").strip():
        exc = NoResponseError(f"LLM {purpose} response was empty")
        exc.kb_stop = "empty-response"
        raise exc
    return text


def _log_unparsed(
    folder: Path, *, step: int, stage: str, purpose: str, text: str
) -> None:
    """Record a non-empty LLM reply that carried no usable selection field."""
    artifacts.log_error(
        folder,
        step=step,
        attempt=None,
        stage=stage,
        error_kind="llm",
        error_type=f"LLM {purpose} answer could not be parsed",
        raw_error=(text or "")[:500],
        report="the reply did not contain a usable selection field",
    )


@dataclass
class EarlyStopDecision:
    """The early-stop verdict plus the evidence behind it.

    ``stop`` is the action the caller may take; ``model_stop`` is what the
    model said. They differ when a low-confidence STOP is overridden or when
    the agent defers a medium-confidence stop for a grace period.
    """

    stop: bool
    confidence: str = "unknown"
    resource: str = "unknown"
    reason: str = ""
    model_stop: bool = False
    skipped: str = ""
    deferred: bool = False

    def __bool__(self) -> bool:
        return self.stop


@dataclass
class Measurement:
    e2e_ms: float
    kernel_ms: float
    non_kernel_ms: float
    share: float
    durations: dict
    top_kernel: Optional[str]
    route: Route
    ncu_summary: str
    probe_ok: bool
    evidence: str
    ncu_kernels: tuple[str, ...] = ()


@dataclass
class Diagnosis:
    bottleneck: str
    route: Route
    reason: str
    operator_type: Optional[str]
    evidence: str
    ncu_summary: str
    target_kernel: Optional[str] = None
    # Set when the choice came from a deterministic fallback, not the model.
    fallback: str = ""


@dataclass
class TechniqueChoice:
    name: str
    kind: str
    reason: str
    generation_excerpt: str
    # Set when the choice came from a deterministic fallback, not the model.
    fallback: str = ""


@dataclass
class Validation:
    code: str
    binary_path: Path
    e2e_ms: float
    attempt: int
    first_error: str = ""


def _normalize_token(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", (value or "").lower())


def match_name(candidates: list[str], name: Optional[str]) -> Optional[str]:
    """Match an LLM-returned name to a canonical candidate name."""
    if not name:
        return None
    name = name.strip().strip("`\"'")
    if not name:
        return None
    variants = [name, _normalize_token(name)]
    if name.split():
        variants.append(_normalize_token(name.split()[0].strip(":,;.")))
    normalized = {_normalize_token(candidate): candidate for candidate in candidates}
    for variant in variants:
        if variant in candidates:
            return variant
        if variant in normalized:
            return normalized[variant]
    return None


def menu_entries(
    kb: KnowledgeBase,
    bottleneck: str,
    gpu_sm: str = "",
    exclude=(),
    history=None,
):
    """Selectable (techniques, combinations) under one bottleneck.

    Drops only what cannot be selected at all: entries the target GPU cannot
    run, and entries in ``exclude`` (already used on the current code
    version). Nothing is dropped for having failed before -- a technique that
    already produced a correct kernel is demoted, not removed, because the
    menu it came from is the only one this bottleneck offers. Ordering by
    ``tier`` puts the untried entries first.
    """
    blocked = set(exclude)

    def usable(name: str) -> bool:
        if name in blocked:
            return False
        if history:
            attempts, commits, failures = history.get(name, (0, 0, 0))
            if (
                not attempts
                and not commits
                and failures >= TECHNIQUE_IMPLEMENT_FAILURE_LIMIT
            ):
                return False
        return True

    techniques = []
    seen = set()
    for technique in kb.techniques_for(bottleneck, gpu_sm):
        if technique.name in seen or not usable(technique.name):
            continue
        seen.add(technique.name)
        techniques.append(technique)
    techniques.sort(key=lambda t: tier(t.name, history))
    combinations = [
        combination
        for combination in kb.combinations_for(bottleneck, gpu_sm)
        if usable(combination.name)
    ]
    combinations.sort(key=lambda c: tier(c.name, history))
    return techniques, combinations


def tier(name: str, history) -> int:
    """How much this entry has already been tried on this operator.

    Lower is preferred. Only a correct kernel counts as a try: a compile or
    numerics failure leaves the entry in TIER_FRESH, because the idea has not
    been tested yet, only the implementation.
    """
    if not history:
        return TIER_FRESH
    attempts, commits, _ = history.get(name, (0, 0, 0))
    if commits:
        return TIER_COMMITTED
    if attempts:
        return TIER_TRIED
    return TIER_FRESH


_BEFORE_LAUNCH = ("cudaMalloc", "cudaFree", "cudaMemcpy", "cudaMemset")
_AROUND_LAUNCH = (
    "cudaStream",
    "cudaEvent",
    "cudaDeviceSynchronize",
    "cudaHostAlloc",
    "cudaFuncSetAttribute",
    "cuTensorMapEncode",
    "cudaLaunch",
)


def bare_launcher(code: str) -> bool:
    """True when the launch path is one bare kernel launch with no host work.

    That shape cannot have a launcher-side bottleneck: the non-kernel share is
    fixed harness/benchmark overhead. The check only skips a pointless LLM
    question - the kernel route is entered directly.
    """
    host = extract_host_launch_function(code)
    if not host or host.count("<<<") != 1:
        return False
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", host, flags=re.S)
    body = body[body.find("{") :]
    if any(token in body for token in _BEFORE_LAUNCH + _AROUND_LAUNCH):
        return False
    # A helper called from the launch path can hide cudaMalloc/stream setup.
    # Only a single launch plus harmless error/print calls is "bare".
    calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))
    # ``const dim3 grid(...)`` / ``const dim3 block(...)`` construct the launch
    # configuration; the initializer looks like a call but is a declaration.
    # Every seed in level1-oneshape uses this form.
    declared = set(
        re.findall(
            r"\b(?:dim3|unsigned|u?int\d*_t|size_t|auto|float|double|int"
            r"|long|short|char|bool)\s+([A-Za-z_]\w*)\s*[=({\[,;]",
            body,
        )
    )
    allowed = {
        "cudaGetLastError",
        "cudaPeekAtLastError",
        "cudaDeviceSynchronize",
        "cudaGetErrorString",
        "printf",
        "fprintf",
        "if",
        "for",
        "while",
        "switch",
        "return",
        "sizeof",
        "decltype",
        "static_cast",
        "reinterpret_cast",
        "const_cast",
        "dynamic_cast",
    }
    return not (calls - allowed - declared)


_REPAIR_STOP_TEXT = {
    "budget": "the repair budget was used up",
    "repeated-error": "it kept failing with the same error",
    "llm-error": "the repair request itself failed",
    "empty-response": "the repair reply was empty",
    "step-budget": "the step's LLM time budget was exhausted",
    "parse-error": "the repair reply contained no code block",
    "network-error": "the lint/compile service failed before judging the candidate",
}


def tag_repair_stop(exc: BaseException, attempts: int, reason: str) -> None:
    """Record on the exception why the repair loop stopped, for the log.

    An LLM reply that was empty or fully truncated already carries a more
    specific tag; keep it instead of overwriting it with the generic one.
    """
    exc.kb_attempts = attempts
    if not getattr(exc, "kb_stop", ""):
        exc.kb_stop = reason


def stopped_on_llm_fault(exc: BaseException) -> bool:
    """True when the repair loop ended because the LLM or service failed.

    The candidate then never got its repairs, so the stop says nothing about
    whether the technique can be made to work. ``network-error`` belongs here:
    the lint/compile service failed before judging the code.
    """
    return getattr(exc, "kb_stop", "") in (
        "llm-error",
        "parse-error",
        "empty-response",
        "step-budget",
        "network-error",
    )


def direction_error_type(exc: BaseException) -> str:
    """Human-readable failure type for the diagnosis/technique phase.

    That phase never compiles a candidate, so reusing the candidate error
    classifier would label an LLM timeout as a compilation error.
    """
    stop = getattr(exc, "kb_stop", "")
    if stop == "step-budget":
        return (
            "LLM DIRECTION REQUEST TIMED OUT "
            "(the step's LLM budget was exhausted)"
        )
    if stop == "empty-response":
        return "LLM DIRECTION REQUEST RETURNED NO ANSWER"
    if stop in ("llm-error", "parse-error"):
        return "LLM DIRECTION REQUEST FAILED"
    return f"DIRECTION SELECTION FAILED ({type(exc).__name__})"


def repair_stop_text(exc: BaseException, phase: str = "repair") -> str:
    """One clause describing how a generate/repair failure ended.

    The repair loop can stop for four different reasons, not only when the
    budget runs out, so the log must not claim exhaustion unconditionally.
    """
    if phase == "direction":
        stop = getattr(exc, "kb_stop", "")
        if stop == "step-budget":
            return (
                "no direction chosen: the step's LLM time budget was "
                "exhausted"
            )
        if stop == "empty-response":
            return "no direction chosen: the LLM answer was empty"
        if stop in ("llm-error", "parse-error"):
            return "no direction chosen: the LLM direction request failed"
        return "no direction chosen: the direction request failed"
    if phase == "generate":
        if getattr(exc, "kb_stop", "") == "step-budget":
            return (
                "the step's LLM time budget was exhausted before any "
                "candidate was validated"
            )
        return "generation failed before any candidate was validated"
    attempts = getattr(exc, "kb_attempts", None)
    label = _REPAIR_STOP_TEXT.get(getattr(exc, "kb_stop", ""))
    if label is None:
        # Not raised by the repair loop's own stop paths (for example a write
        # error before the first validation): do not invent a reason.
        return "no valid candidate was produced"
    if attempts is None:
        return f"no valid candidate ({label})"
    plural = "attempt" if attempts == 1 else "attempts"
    return f"no valid candidate after {attempts} {plural} ({label})"


def _clean_kernel_token(name: str) -> str:
    """Reduce an NCU-displayed kernel name to the source name."""
    value = (name or "").strip()
    if "<unnamed>::" in value:
        value = value.rsplit("<unnamed>::", 1)[-1]
    if value.startswith("void "):
        value = value[len("void "):].strip()
    return value.split("<", 1)[0].strip()


def detail_kernel_names(
    top1: Optional[str], source_names: list[str]
) -> Optional[list[str]]:
    """Map an NCU duration key to the source kernel name used by ``ncu -k``.

    Duration keys often carry ``void <unnamed>::name<``; NCU's ``-k`` filter
    matches the source name (e.g. ``name``) much more reliably.
    """
    if not source_names:
        return None
    if not top1:
        return list(source_names)
    for name in source_names:
        if name.lower() in top1.lower():
            return [name]
    return None


async def measure_and_route(
    *,
    current_code: str,
    current_e2e: float,
    folder: Path,
    driver_path: Path,
    ncu_driver_path: Optional[Path],
    gpu_sm: str,
    profiler: KernelProfiler,
    logger,
    force_kernel: bool = False,
) -> Measurement:
    """Step-start duration probe, launcher/kernel routing, top-1 detail."""
    step_input = artifacts.write_step_input(folder, current_code)
    profile_driver = ncu_driver_path or driver_path
    binary_path = await compile_cu(
        profile_driver,
        step_input,
        gpu_sm,
        timeout=600,
        job_name=f"{step_input} (step-start)",
        inject_stress=False,
    )

    if ncu_driver_path is None:
        logger.warning(
            f"ncu_driver.cpp not found next to {driver_path}; profiling driver.cpp"
        )

    try:
        durations = await profiler.profile_kernel_durations(binary_path, step_input)
        if not durations:
            raise NcuError(
                f"NCU duration probe returned no kernel durations for {step_input}"
            )

        kernel_ms = sum(durations.values())
        non_kernel_ms = max(0.0, current_e2e - kernel_ms)
        share = non_kernel_ms / current_e2e if current_e2e > 0 else 0.0
        top_sorted = sorted(durations, key=durations.get, reverse=True)

        top1 = None
        ncu_summary = ""
        ncu_kernels: list[str] = []
        if share > LAUNCHER_ROUTE_SHARE and not force_kernel:
            route = Route.LAUNCHER
        else:
            route = Route.KERNEL
            top1 = top_sorted[0]
            try:
                source_names = find_kernel_names(step_input)
            except Exception as exc:
                raise NcuError(
                    f"cannot parse source kernel names from {step_input}: {exc}"
                ) from exc

            coverage = durations[top1] / kernel_ms if kernel_ms else 0.0
            selected = (
                top_sorted[:2]
                if coverage < TOP_K_COVERAGE_THRESHOLD and len(top_sorted) > 1
                else [top1]
            )
            profiles: list[tuple[str, str]] = []
            for rank, name in enumerate(selected, 1):
                filter_names = detail_kernel_names(name, source_names)
                if filter_names is None:
                    message = (
                        f"cannot map NCU kernel {name!r} to source kernel names "
                        f"{source_names!r} for {step_input}"
                    )
                    if rank == 1:
                        raise NcuError(message)
                    logger.warning(message + "; skipping secondary kernel")
                    continue
                ncu_name = filter_names[0]
                if ncu_name in ncu_kernels:
                    continue
                try:
                    summary, _ = await profiler.profile_details(
                        binary_path,
                        step_input,
                        kernel_names=filter_names,
                        durations=durations,
                    )
                except Exception as exc:
                    if rank == 1:
                        raise
                    logger.warning(
                        f"NCU detail failed for secondary kernel {name!r}: {exc}; "
                        "continuing with the primary kernel"
                    )
                    continue
                ncu_kernels.append(ncu_name)
                kernel_share = (
                    100.0 * durations[name] / kernel_ms if kernel_ms else 0.0
                )
                profiles.append(
                    (
                        f"NCU PROFILE — KERNEL {rank}: {ncu_name} "
                        f"({kernel_share:.1f}% of kernel time)",
                        summary,
                    )
                )
            if len(profiles) > 1:
                ncu_summary = "\n\n".join(
                    f"{header}\n{summary}" for header, summary in profiles
                )
            elif profiles:
                ncu_summary = profiles[0][1]
            else:
                ncu_summary = ""

        evidence = (
            f"- Route: {route.value}\n"
            f"- e2e: {current_e2e:.6f} ms\n"
            f"- kernel (NCU): {kernel_ms:.6f} ms\n"
            f"- non-kernel: {non_kernel_ms:.6f} ms ({share * 100:.1f}% of e2e)\n"
        )
        if top1 is not None:
            coverage = durations[top1] / kernel_ms if kernel_ms else 0.0
            evidence += (
                f"- top-1 kernel: {top1} ({durations[top1]:.6f} ms, "
                f"{coverage * 100:.1f}% of kernel time)\n"
            )
        if kernel_ms > 0:
            evidence += "- kernel duration split:\n"
            for name in top_sorted:
                pct = 100.0 * durations[name] / kernel_ms
                evidence += (
                    f"  - {name}: {durations[name]:.6f} ms "
                    f"({pct:.1f}% of kernel time)\n"
                )
    finally:
        Path(binary_path).unlink(missing_ok=True)

    return Measurement(
        e2e_ms=current_e2e,
        kernel_ms=kernel_ms,
        non_kernel_ms=non_kernel_ms,
        share=share,
        durations=durations,
        top_kernel=top1,
        route=route,
        ncu_summary=ncu_summary,
        probe_ok=True,
        evidence=evidence,
        ncu_kernels=tuple(ncu_kernels),
    )


async def diagnose(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    measurement: Measurement,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    model: str = "",
    history: str = "",
    exclude=None,
    verification_warning: str = "",
    deadline: float | None = None,
) -> Diagnosis:
    """Ask the LLM for one bottleneck, with deterministic fallback.

    ``exclude`` maps category name -> reason; those categories are removed
    from the menu and cannot be returned. ``verification_warning`` is
    prepended to the evidence shown to the model (empty when verification is
    sound); the Measurement object itself is not mutated.
    """
    exclude = dict(exclude or {})
    evidence = _with_verification_warning(
        measurement.evidence, verification_warning
    )
    if measurement.route == Route.KERNEL and not (
        measurement.ncu_summary or ""
    ).strip():
        raise NcuError(
            "detailed NCU profile is required for kernel bottleneck diagnosis"
        )
    if measurement.route == Route.LAUNCHER:
        prompt = build_launcher_prompt(
            kb,
            code=code,
            driver_code=driver_code,
            gpu_info=gpu_info,
            evidence=evidence,
            history=history,
            exclude=exclude,
        )
    else:
        operator_hint = operator_type_hint(driver_code)
        lane_text = ""
        if operator_hint:
            lane_text = check_saturation(
                measurement.ncu_summary or "",
                _driver_dtype(driver_code),
                operator_hint,
            ).render()
        prompt = build_bottleneck_prompt(
            kb,
            code=code,
            driver_code=driver_code,
            gpu_info=gpu_info,
            ncu_summary=measurement.ncu_summary,
            evidence=evidence,
            ncu_kernels=measurement.ncu_kernels,
            history=history,
            exclude=exclude,
            saturation=lane_text,
        )

    candidates = kb.bottlenecks_for_route(measurement.route)
    names = [
        bottleneck.name
        for bottleneck in candidates
        if bottleneck.name not in exclude
    ]
    if not names:
        raise RuntimeError(f"no bottleneck candidates for route {measurement.route}")

    target_default = (
        measurement.ncu_kernels[0] if measurement.ncu_kernels else None
    )
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="diagnose", deadline=deadline
        )
        _require_answer(text, "diagnosis")
    except Exception as exc:
        logger.warning(f"LLM bottleneck selection failed: {exc}")
        artifacts.log_error(
            folder,
            step=step,
            attempt=None,
            stage="diagnose_llm",
            error_kind="llm",
            error_type="LLM diagnosis request failed or returned no answer",
            raw_error=str(exc),
            report=extract_error_report(exc),
        )
        return Diagnosis(
            bottleneck=names[0],
            route=measurement.route,
            reason=f"LLM diagnosis failed: {exc}",
            operator_type=None,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            target_kernel=target_default,
            fallback=EMPTY_RESPONSE_FALLBACK,
        )

    selected = parse_field(text, "SELECTED_BOTTLENECK") or parse_field(
        text, "BOTTLENECK"
    )
    operator_type = parse_operator_type(text)
    reason = parse_field(text, "REASON") or ""

    target_raw = parse_field(text, "TARGET_KERNEL")
    target_kernel = target_default
    if measurement.ncu_kernels:
        matched_target = match_name(
            list(measurement.ncu_kernels), target_raw
        ) or match_name(
            list(measurement.ncu_kernels),
            _clean_kernel_token(target_raw or ""),
        )
        if matched_target is not None:
            target_kernel = matched_target
        elif target_raw:
            logger.warning(
                f"LLM target kernel {target_raw!r} is not in "
                f"{measurement.ncu_kernels!r}; using {target_default!r}"
            )

    proposed = (parse_field(text, "PROPOSED_BOTTLENECK") or "").strip()
    if proposed:
        artifacts.save_proposal(
            folder,
            "bottlenecks",
            {
                "name": proposed,
                "reason": parse_field(text, "PROPOSAL_REASON") or reason,
                "route": measurement.route.value,
                "evidence": measurement.evidence,
                "code_head": code[:4000],
            },
            model,
        )
        logger.info(
            f"Saved proposed bottleneck: {proposed} "
            "(recorded only; not used in this run)"
        )

    if (
        measurement.route == Route.LAUNCHER
        and selected
        and _normalize_token(selected)
        in ("nolauncherbottleneck", "nolauncherfix", "nolauncher")
    ):
        return Diagnosis(
            bottleneck=NO_LAUNCHER_BOTTLENECK,
            route=measurement.route,
            reason=reason or "No launcher-side bottleneck applies.",
            operator_type=operator_type,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
        )

    matched = match_name(names, selected)

    if matched:
        return Diagnosis(
            bottleneck=matched,
            route=measurement.route,
            reason=reason,
            operator_type=operator_type,
            evidence=measurement.evidence,
            ncu_summary=measurement.ncu_summary,
            target_kernel=target_kernel,
        )

    _log_unparsed(
        folder,
        step=step,
        stage="diagnose_llm",
        purpose="diagnosis",
        text=text,
    )
    logger.warning(
        f"LLM bottleneck {selected!r} is missing or not in the routed menu; "
        f"using {names[0]}"
    )
    return Diagnosis(
        bottleneck=names[0],
        route=measurement.route,
        reason=reason,
        operator_type=operator_type,
        evidence=measurement.evidence,
        ncu_summary=measurement.ncu_summary,
        target_kernel=target_kernel,
        fallback=UNPARSED_FALLBACK,
    )


async def choose_technique(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    diagnosis: Diagnosis,
    measurement: Measurement,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    model: str = "",
    previous_technique: str = "",
    gpu_sm: str = "",
    history=None,
    exclude=(),
    verification_warning: str = "",
    deadline: float | None = None,
    family: str = "",
    failure_notes: str = "",
) -> Optional[TechniqueChoice]:
    """Pick one technique or combination; None means the menu is exhausted.

    ``exclude`` holds the entries already tried on the current code version:
    the code has not changed since, so re-running them repeats the experiment.
    They are removed from the menu, not merely discouraged. ``family`` selects
    an optional operator-family playbook for the prompt.
    """
    evidence = _with_verification_warning(
        measurement.evidence, verification_warning
    )
    info = kb.bottleneck(diagnosis.bottleneck)
    playbook = kb.playbook(family)
    blocked = set(exclude)
    if previous_technique:
        blocked.add(previous_technique)
    techniques, combinations = menu_entries(
        kb, info.name, gpu_sm, exclude=blocked, history=history
    )
    if not techniques and not combinations:
        return None

    prompt = build_technique_prompt(
        kb,
        bottleneck=info.name,
        operator_type=diagnosis.operator_type or "other",
        code=code,
        driver_code=driver_code,
        gpu_info=gpu_info,
        ncu_summary=measurement.ncu_summary,
        evidence=evidence,
        target_kernel=diagnosis.target_kernel or "",
        previous_technique=previous_technique,
        history=history,
        techniques=techniques,
        combinations=combinations,
        playbook=playbook.text if playbook else "",
        failure_notes=failure_notes,
    )

    fallback = ""
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="technique", deadline=deadline
        )
        _require_answer(text, "technique")
    except Exception as exc:
        logger.warning(f"LLM technique selection failed: {exc}")
        artifacts.log_error(
            folder,
            step=step,
            attempt=None,
            stage="technique_llm",
            error_kind="llm",
            error_type="LLM technique request failed or returned no answer",
            raw_error=str(exc),
            report=extract_error_report(exc),
        )
        text = ""
        fallback = EMPTY_RESPONSE_FALLBACK

    reason = parse_field(text, "REASON") or ""
    selected = parse_field(text, "SELECTED_OPTIMIZATION")

    proposed = (parse_field(text, "PROPOSED_STRATEGY") or "").strip()
    if proposed:
        description = (
            parse_field(text, "PROPOSED_STRATEGY_DESCRIPTION")
            or f"Apply the proposed strategy '{proposed}'."
        )
        artifacts.save_proposal(
            folder,
            "strategies",
            {
                "name": proposed,
                "description": description,
                "bottleneck": diagnosis.bottleneck,
                "route": diagnosis.route.value,
                "evidence": measurement.evidence,
                "code_head": code[:4000],
            },
            model,
        )
        logger.info(
            f"Saved proposed strategy: {proposed} "
            "(recorded only; not used in this run)"
        )

    matched = match_name([technique.name for technique in techniques], selected)
    if matched:
        description = next(
            t.description for t in techniques if t.name == matched
        )
        doc = kb.strategy_doc(matched)
        return TechniqueChoice(
            name=matched,
            kind="single",
            reason=reason,
            generation_excerpt=(
                doc.generation_excerpt if doc else description
            ),
            fallback=fallback,
        )

    combination_name = match_name(
        [combination.name for combination in combinations], selected
    )
    if combination_name:
        doc = kb.combination_doc(combination_name)
        return TechniqueChoice(
            name=combination_name,
            kind="combination",
            reason=reason,
            generation_excerpt=(
                doc.generation_excerpt if doc else ""
            ),
            fallback=fallback,
        )

    if not fallback:
        _log_unparsed(
            folder,
            step=step,
            stage="technique_llm",
            purpose="technique",
            text=text,
        )
        fallback = UNPARSED_FALLBACK
    logger.warning(
        f"LLM selected unknown or repeated technique {selected!r}; "
        "using deterministic fallback"
    )

    def never_tried(name: str) -> bool:
        return not history or not history.get(name, (0, 0, 0))[:2]

    pool = [
        (t.name, "single", kb.strategy_doc(t.name)) for t in techniques
    ] + [
        (c.name, "combination", kb.combination_doc(c.name))
        for c in combinations
    ]
    pool.sort(key=lambda item: (not never_tried(item[0]), item[1] != "single"))
    name, kind, doc = pool[0]
    fallback_desc = next(
        (t.description for t in techniques if t.name == name), ""
    )
    return TechniqueChoice(
        name=name,
        kind=kind,
        reason=reason,
        generation_excerpt=(doc.generation_excerpt if doc else fallback_desc),
        fallback=fallback,
    )


async def generate(
    *,
    kb: KnowledgeBase,
    chat: ChatModel,
    diagnosis: Diagnosis,
    measurement: Measurement,
    choice: TechniqueChoice,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    logger,
    commit_rule: str = "",
    verification_warning: str = "",
    deadline: float | None = None,
) -> str:
    """Generate one candidate; one format retry is not a repair attempt."""
    prompt = build_generation_prompt(
        kb,
        bottleneck=diagnosis.bottleneck,
        route=diagnosis.route.value,
        evidence=_with_verification_warning(
            diagnosis.evidence, verification_warning
        ),
        technique_name=choice.name,
        generation_excerpt=choice.generation_excerpt,
        code=code,
        driver_code=driver_code,
        gpu_info=gpu_info,
        ncu_summary=measurement.ncu_summary,
        target_kernel=diagnosis.target_kernel or "",
        diagnosis_reason=diagnosis.reason,
        selection_reason=choice.reason,
        commit_rule=commit_rule,
    )
    text = await chat.complete(
        prompt.text, step=step, purpose="generate", deadline=deadline
    )
    _require_answer(text, "generation")
    try:
        return parse_code_fence(text)
    except ParseError:
        logger.warning(
            "Generation response had no code block; sending one format retry"
        )
    reformat = build_reformat_prompt(
        code=code,
        previous_response=text,
        technique_name=choice.name,
        target_kernel=diagnosis.target_kernel or "",
        driver_code=driver_code,
    )
    text = await chat.complete(
        reformat.text, step=step, purpose="reformat", deadline=deadline
    )
    _require_answer(text, "reformat")
    try:
        return parse_code_fence(text)
    except ParseError as exc:
        raise FeedbackError(str(exc)) from exc


async def should_stop_early(
    *,
    chat: ChatModel,
    measurement: Measurement,
    code: str,
    driver_code: str,
    gpu_info: str,
    initial_e2e: float,
    current_e2e: float,
    version_count: int,
    step: int,
    logger,
    steps_since_commit: int = 0,
    commit_gate: float | None = None,
    recent_results: str = "",
    verification_warning: str = "",
    deadline: float | None = None,
    unexplored_routes: str = "",
    operator_type: str = "",
) -> EarlyStopDecision:
    """Ask the model whether the current kernel is at its practical ceiling."""
    if measurement.route != Route.KERNEL:
        logger.info("Early-stop check skipped: non-kernel route.")
        return EarlyStopDecision(
            stop=False,
            confidence="skipped",
            skipped="non-kernel route",
        )
    if not (measurement.ncu_summary or "").strip():
        logger.warning("Early-stop check skipped: empty NCU profile.")
        return EarlyStopDecision(
            stop=False,
            confidence="skipped",
            skipped="empty NCU profile",
        )

    verdict = check_saturation(
        measurement.ncu_summary or "",
        _driver_dtype(driver_code),
        operator_type,
    )
    prompt = build_early_stop_prompt(
        code=code,
        driver_code=driver_code,
        gpu_info=gpu_info,
        evidence=_with_verification_warning(
            measurement.evidence, verification_warning
        ),
        ncu_summary=measurement.ncu_summary,
        initial_e2e=initial_e2e,
        current_e2e=current_e2e,
        version_count=version_count,
        step=step,
        ncu_kernels=measurement.ncu_kernels,
        steps_since_commit=steps_since_commit,
        commit_gate=commit_gate,
        recent_results=recent_results,
        unexplored_routes=unexplored_routes,
        saturation=verdict.render(),
    )
    try:
        text = await chat.complete(
            prompt.text, step=step, purpose="early_stop", deadline=deadline
        )
    except Exception as exc:
        logger.warning(
            f"Early-stop request failed: {exc}; continuing optimization."
        )
        return EarlyStopDecision(
            stop=False,
            confidence="error",
            skipped=f"request failed: {exc}",
        )

    stop_value = (parse_field(text, "STOP") or "").strip().lower()
    stop = stop_value in ("true", "yes", "1")
    confidence = (parse_field(text, "CONFIDENCE") or "unknown").strip().lower()
    resource = parse_field(text, "LIMITING_RESOURCE") or "unknown"
    reason = parse_block(text, "REASON") or ""

    if stop and confidence == "low":
        logger.warning(
            "Early-stop model returned STOP=true with low confidence; "
            "continuing optimization."
        )
        return EarlyStopDecision(
            stop=False,
            confidence=confidence,
            resource=resource,
            reason=reason,
            model_stop=True,
            skipped="low confidence",
        )
    if stop:
        logger.info(
            f"Early stop at step {step} "
            f"(confidence={confidence}, resource={resource}): {reason}"
        )
    else:
        logger.info(
            f"Early stop declined at step {step} "
            f"(confidence={confidence}, resource={resource}): {reason}"
        )
    return EarlyStopDecision(
        stop=stop,
        confidence=confidence,
        resource=resource,
        reason=reason,
        model_stop=stop,
    )


async def repair_until_valid(
    *,
    evaluator: KernelEvaluator,
    chat: ChatModel,
    kb: KnowledgeBase,
    driver_path: Path,
    gpu_sm: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    folder: Path,
    step: int,
    bottleneck,
    technique,
    logger,
    route: str = "",
    target_kernel: str = "",
    max_attempts: int = MAX_FIX_ATTEMPTS,
    deadline: float | None = None,
) -> Validation:
    """Lint + compile + run + numerics + stability, repairing on failure.

    A report identical to the previous attempt's means the repair changed
    nothing observable; after ``REPEAT_ERROR_LIMIT`` such repeats the loop
    stops instead of spending the rest of the budget on the same defect.
    """
    first_error = ""
    last_report = None
    repeats = 0
    for attempt in range(1, max_attempts + 1):
        current = artifacts.write_current(folder, code)
        failed_stage = "contract"
        try:
            narrow = narrow_float_tokens(code, driver_code)
            if narrow:
                dtype = harness_float_dtype(driver_code) or "wider-float"
                raise ContractError(
                    f"The harness dtype is {dtype}, but the kernel uses "
                    "narrower floating-point constructs: "
                    + ", ".join(narrow)
                    + f". A {dtype} operator must be correct for every "
                    "finite input; fp16/fp8 have a narrower exponent range, "
                    "bf16 keeps fp32's exponent but only 7 mantissa bits, "
                    "and all of them are exponent-unsafe for fp64. Keep the "
                    "harness dtype; a TF32-based fp32 path is allowed only "
                    "if it meets the harness tolerance over the full value "
                    "range."
                )
            failed_stage = "lint"
            lint_start = time.monotonic()
            try:
                lint_outcome = await lint_with_mechanical_fixes(
                    driver_path=driver_path,
                    path=current,
                    code=code,
                    gpu_sm=gpu_sm,
                    job_name=f"{current} (lint)",
                    folder=folder,
                    lint=lint_cu,
                )
            except Exception as exc:
                artifacts.log_check(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="lint",
                    success=False,
                    elapsed_s=time.monotonic() - lint_start,
                    error_type=classify_failure(exc).value,
                )
                raise
            # /lint is advisory (front-end only, no ptxas): mechanical fixes
            # are deterministic and a still-failing lint is passed through to
            # /compile, whose diagnostics are authoritative. It never triggers
            # an LLM repair.
            code = lint_outcome.code
            current = lint_outcome.path
            artifacts.log_check(
                folder,
                step=step,
                attempt=attempt,
                stage="lint",
                success=True,
                elapsed_s=time.monotonic() - lint_start,
                error_type=None if lint_outcome.passed else "lint-advisory",
            )
            if lint_outcome.fixes:
                logger.info(
                    f"Step {step}: applied deterministic lint fixes: "
                    + ", ".join(lint_outcome.fixes)
                )
            if not lint_outcome.passed:
                logger.warning(
                    f"Step {step}: lint still rejects the candidate after "
                    f"{len(lint_outcome.fixes)} mechanical fix(es); passing "
                    "it through to /compile for the authoritative error: "
                    f"{lint_outcome.report[:300]}"
                )

            failed_stage = "evaluate"
            evaluate_start = time.monotonic()
            try:
                binary_path = await evaluator.compile_and_validate(current)
            except Exception as exc:
                artifacts.log_check(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="evaluate",
                    success=False,
                    elapsed_s=time.monotonic() - evaluate_start,
                    error_type=classify_failure(exc).value,
                )
                raise
            artifacts.log_check(
                folder,
                step=step,
                attempt=attempt,
                stage="evaluate",
                success=True,
                elapsed_s=time.monotonic() - evaluate_start,
            )
            return Validation(
                code=code,
                binary_path=Path(binary_path),
                e2e_ms=getattr(evaluator, "last_e2e_ms", 0.0),
                attempt=attempt,
                first_error=first_error,
            )
        except Exception as exc:
            report = extract_error_report(exc)
            error_type = classify_error(exc)
            failure_kind = classify_failure(exc)
            first_error = first_error or f"{failure_kind.value}: {report[:300]}"
            repeats = repeats + 1 if report == last_report else 0
            last_report = report
            artifacts.log_error(
                folder,
                step=step,
                attempt=attempt,
                stage=failed_stage,
                error_kind=failure_kind.value,
                error_type=error_type,
                raw_error=str(exc),
                report=report,
                code=code,
                reason=getattr(exc, "reason", None),
            )
            artifacts.log_step(
                folder,
                step=step,
                bottleneck=bottleneck,
                technique=technique,
                success=False,
                message=f"step {step}: {error_type}",
                retry=attempt - 1,
                retry_max=max(0, max_attempts - 1),
            )
            if failure_kind == FailureKind.LINT:
                # Safety net: /lint is handled before evaluation and is
                # advisory only. A LintError reaching the repair loop is a
                # bug; it must never buy an LLM call.
                logger.error(
                    f"Step {step}: unexpected LintError escaped the advisory "
                    "lint stage; not requesting a repair."
                )
                tag_repair_stop(exc, attempt, "lint-advisory")
                raise
            if isinstance(exc, NetworkError) or getattr(
                exc, "kb_stop", ""
            ) == "network-error":
                # The service was never reached: no code was judged, so this
                # must not consume a repair attempt or ask the model to fix a
                # syntax error that was never reported.
                logger.warning(
                    f"Step {step}: lint/compile service failed before judging "
                    f"the candidate (reason={getattr(exc, 'reason', 'connection')}); "
                    "abandoning this step without a repair request."
                )
                tag_repair_stop(exc, attempt, "network-error")
                raise
            if attempt >= max_attempts:
                tag_repair_stop(exc, attempt, "budget")
                raise
            if repeats >= REPEAT_ERROR_LIMIT:
                logger.warning(
                    f"Step {step}: the same error repeated {repeats + 1} "
                    "times; abandoning this candidate."
                )
                tag_repair_stop(exc, attempt, "repeated-error")
                raise
            logger.warning(
                f"Step {step}: validation failed ({error_type}); "
                f"requesting repair: {report}"
            )
            pitfalls = kb.match_pitfall(report, kind=failure_kind)
            prompt = build_repair_prompt(
                error_type=error_type,
                error_report=report,
                code=code,
                driver_code=driver_code,
                gpu_info=gpu_info,
                attempt=attempt,
                defect_guidance=repair_guidance(
                    error_type, attempt, code, report
                ),
                error_kind=failure_kind.value,
                pitfalls=pitfalls,
                max_attempts=max(1, max_attempts - 1),
                route=route,
                target_kernel=target_kernel,
            )
            try:
                text = await chat.complete(
                    prompt.text,
                    step=step,
                    purpose="repair",
                    attempt=attempt,
                    deadline=deadline,
                )
            except Exception as repair_exc:
                artifacts.log_error(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="repair_llm",
                    error_kind="llm",
                    error_type="LLM repair request failed",
                    raw_error=str(repair_exc),
                    report=extract_error_report(repair_exc),
                    code=code,
                )
                tag_repair_stop(repair_exc, attempt, "llm-error")
                raise
            try:
                code = parse_code_fence(text)
            except ParseError as parse_exc:
                artifacts.log_error(
                    folder,
                    step=step,
                    attempt=attempt,
                    stage="repair_parse",
                    error_kind="llm",
                    error_type="LLM repair response missing code block",
                    raw_error=text,
                    report=str(parse_exc),
                    code=code,
                )
                error = FeedbackError(str(parse_exc))
                tag_repair_stop(error, attempt, "parse-error")
                raise error from parse_exc
    raise RuntimeError("unreachable")

