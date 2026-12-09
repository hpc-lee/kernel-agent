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
    parse_code_fence,
    parse_field,
    parse_operator_type,
)
from .prompts import (
    commit_rule_text,
    extract_host_launch_function,
    build_bottleneck_prompt,
    build_generation_prompt,
    build_launcher_prompt,
    build_reformat_prompt,
    build_repair_prompt,
    build_technique_prompt,
)
from .profiling import KernelProfiler, clean_kernel_name
from .protocol import find_kernel_names
from .profile_digest import digest_profile

__all__ = [
    "LAUNCHER_ROUTE_SHARE",
    "MAX_FIX_ATTEMPTS",
    "MAX_REPAIR_CALLS",
    "NO_LAUNCHER_BOTTLENECK",
    "TOP_K_COVERAGE_THRESHOLD",
    "Measurement",
    "Diagnosis",
    "TechniqueChoice",
    "Validation",
    "match_name",
    "detail_kernel_names",
    "detail_filter_candidates",
    "is_deterministic_ncu_failure",
    "measure_and_route",
    "diagnose",
    "choose_technique",
    "generate",
    "repair_until_valid",
    "commit_rule_text",
    "bare_launcher",
    "menu_entries",
    "operator_type_hint",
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
# Consecutive NCU collection failures tolerated before the operator is
# abandoned. NCU failing is an instrumentation problem, not a judgement on the
# direction.
NCU_FAILURE_LIMIT = 20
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
):
    """Every entry mounted under one bottleneck that this GPU can run.

    The only filter is the architecture whitelist; usage history is not a
    gate and is reported to the model in the prompt instead. Entries are
    returned in knowledge-base order.
    """
    techniques = []
    seen = set()
    for technique in kb.techniques_for(bottleneck, gpu_sm):
        if technique.name in seen:
            continue
        seen.add(technique.name)
        techniques.append(technique)
    combinations = list(kb.combinations_for(bottleneck, gpu_sm))
    return techniques, combinations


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


def detail_kernel_names(
    top1: Optional[str], source_names: list[str]
) -> Optional[list[str]]:
    """Map an NCU duration key to the kernel name used by ``ncu -k``.

    The duration key is ground truth: it names a kernel the device actually
    executed. Prefer an exact match of the cleaned measured name in the
    source list; when the source scan missed that kernel, return the cleaned
    measured name unchanged. Substring matching is only a last resort for a
    key that cannot be cleaned.
    """
    if not top1:
        return list(source_names) if source_names else None
    measured = clean_kernel_name(top1)
    for name in source_names:
        if name == measured:
            return [name]
    if measured:
        return [measured]
    for name in source_names:
        if name.lower() in top1.lower():
            return [name]
    return None


_DETERMINISTIC_NCU_FAILURES = (
    "profiled no kernels",
    "failed to parse ncu duration csv",
    "failed to parse ncu details csv",
)


def is_deterministic_ncu_failure(message: str) -> bool:
    """True when another kernel filter cannot make this NCU failure succeed."""
    text = (message or "").lower()
    return any(marker in text for marker in _DETERMINISTIC_NCU_FAILURES)


def detail_filter_candidates(
    duration_key: str, source_names: list[str], durations: dict
) -> list[list[str]]:
    """``-k`` candidate lists for one duration key, most reliable first.

    The duration key names the kernel the device actually executed; the
    source mapping covers symbols the source scan can name (e.g. CUTLASS);
    the last-resort ``regex:`` filter covers every key holding at least 1%
    of the total duration, so one detail pass does not mix in tiny kernels.
    When fewer than two keys reach 1%, the top three keys are used instead.
    Identical candidate lists are dropped so a failure is not retried.
    """
    candidates: list[list[str]] = []
    cleaned = clean_kernel_name(duration_key)
    if cleaned:
        candidates.append([cleaned])
    mapped = detail_kernel_names(duration_key, source_names)
    if mapped:
        candidates.append(list(mapped))
    ordered = sorted(durations, key=durations.get, reverse=True)
    if ordered:
        total = sum(max(0.0, value) for value in durations.values())
        shared = (
            [
                key
                for key in ordered
                if max(0.0, durations[key]) / total >= 0.01
            ]
            if total > 0
            else []
        )
        selected_keys = shared if len(shared) >= 2 else ordered[:3]
        all_cleaned: list[str] = []
        for key in selected_keys:
            value = clean_kernel_name(key)
            if value and value not in all_cleaned:
                all_cleaned.append(value)
        if all_cleaned:
            candidates.append(all_cleaned)
    unique: list[list[str]] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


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
        primary_kernel: str | None = None
        ncu_summary = ""
        ncu_kernels: list[str] = []
        profiles: list[tuple[str, str]] = []
        if share > LAUNCHER_ROUTE_SHARE and not force_kernel:
            route = Route.LAUNCHER
        else:
            route = Route.KERNEL
            top1 = top_sorted[0]
            # The binary-symbol list was already read for the probe; reuse it.
            source_names = list(
                getattr(profiler, "last_kernel_names", []) or []
            )
            if not source_names:
                try:
                    source_names = find_kernel_names(step_input)
                except Exception as exc:
                    raise NcuError(
                        f"cannot parse source kernel names from "
                        f"{step_input}: {exc}"
                    ) from exc

            coverage = durations[top1] / kernel_ms if kernel_ms else 0.0
            selected = (
                top_sorted[:2]
                if coverage < TOP_K_COVERAGE_THRESHOLD and len(top_sorted) > 1
                else [top1]
            )
            profiled_names: set[str] = set()
            for rank, name in enumerate(selected, 1):
                candidates = detail_filter_candidates(
                    name, source_names, durations
                )
                profile: tuple[str, list[str]] | None = None
                tried: list[list[str]] = []
                last_error: Exception | None = None
                already_profiled = False
                for candidate in candidates:
                    ncu_name = candidate[0]
                    if any(
                        clean_kernel_name(value) in profiled_names
                        for value in candidate
                    ):
                        already_profiled = True
                        break
                    try:
                        summary, matched_names = await profiler.profile_details(
                            binary_path,
                            step_input,
                            kernel_names=candidate,
                            durations=durations,
                        )
                    except Exception as exc:
                        tried.append(candidate)
                        last_error = exc
                        if is_deterministic_ncu_failure(str(exc)):
                            continue
                        if rank == 1:
                            raise
                        break
                    collected_names = list(matched_names) or [ncu_name]
                    profiled_names.update(
                        clean_kernel_name(value)
                        for value in collected_names
                    )
                    matched = collected_names[0]
                    filter_text = (
                        candidate[0]
                        if len(candidate) == 1
                        else "regex:" + "|".join(candidate)
                    )
                    logger.info(
                        f"NCU detail: key={name!r} -> -k {filter_text} "
                        f"-> matched {matched}"
                    )
                    if len(collected_names) > 1:
                        logger.info(
                            "NCU detail: also collected "
                            + ", ".join(collected_names[1:])
                        )
                    profile = (summary, collected_names)
                    break
                if already_profiled:
                    continue
                if profile is None:
                    if rank == 1:
                        logger.warning(
                            f"NCU detail unavailable for kernel {name!r} in "
                            f"{step_input}; tried -k candidates {tried!r}; "
                            "trying the next selected kernel if any "
                            f"({last_error})"
                        )
                    else:
                        logger.warning(
                            f"NCU detail failed for secondary kernel "
                            f"{name!r}: {last_error}; continuing with the "
                            "primary kernel"
                        )
                    continue
                summary, collected_names = profile
                matched_name = collected_names[0]
                if primary_kernel is None:
                    primary_kernel = matched_name
                ncu_kernels.append(matched_name)
                wanted = clean_kernel_name(matched_name)
                covered = sum(
                    max(0.0, value)
                    for key, value in durations.items()
                    if clean_kernel_name(key) == wanted
                )
                kernel_share = (
                    100.0 * covered / kernel_ms if kernel_ms else 0.0
                )
                profiles.append(
                    (
                        f"NCU PROFILE — KERNEL {rank}: {matched_name} "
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

        def _covered_ms(kernel: str) -> float:
            wanted = clean_kernel_name(kernel)
            return sum(
                max(0.0, value)
                for key, value in durations.items()
                if clean_kernel_name(key) == wanted
            )

        top_kernel_name = (
            primary_kernel if primary_kernel is not None else top1
        )
        evidence = (
            f"- Route: {route.value}\n"
            f"- e2e: {current_e2e:.6f} ms\n"
            f"- kernel (NCU): {kernel_ms:.6f} ms\n"
            f"- non-kernel: {non_kernel_ms:.6f} ms ({share * 100:.1f}% of e2e)\n"
        )
        if top_kernel_name is not None:
            matched_ms = _covered_ms(top_kernel_name)
            matched_pct = (
                100.0 * matched_ms / kernel_ms if kernel_ms else 0.0
            )
            if (
                top1 is not None
                and clean_kernel_name(top_kernel_name)
                != clean_kernel_name(top1)
            ):
                top1_ms = _covered_ms(top1)
                top1_pct = 100.0 * top1_ms / kernel_ms if kernel_ms else 0.0
                evidence += (
                    f"- top-1 kernel (duration): {top1} "
                    f"({top1_ms:.6f} ms, {top1_pct:.1f}% of kernel time)\n"
                    f"- profiled kernel (detail): {top_kernel_name} "
                    f"({matched_ms:.6f} ms, {matched_pct:.1f}% of kernel "
                    "time)\n"
                )
            else:
                evidence += (
                    f"- top-1 kernel: {top_kernel_name} "
                    f"({matched_ms:.6f} ms, {matched_pct:.1f}% of kernel "
                    "time)\n"
                )
        if kernel_ms > 0:
            evidence += "- kernel duration split:\n"
            for name in top_sorted:
                pct = 100.0 * durations[name] / kernel_ms
                evidence += (
                    f"  - {name}: {durations[name]:.6f} ms "
                    f"({pct:.1f}% of kernel time)\n"
                )
        if route == Route.KERNEL and not profiles:
            evidence += (
                "- NCU detail: unavailable "
                "(kernel name filter matched nothing)\n"
            )
    finally:
        Path(binary_path).unlink(missing_ok=True)

    return Measurement(
        e2e_ms=current_e2e,
        kernel_ms=kernel_ms,
        non_kernel_ms=non_kernel_ms,
        share=share,
        durations=durations,
        top_kernel=top_kernel_name,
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
    verification_warning: str = "",
    deadline: float | None = None,
) -> Diagnosis:
    """Ask the LLM for one bottleneck, with deterministic fallback.

    ``verification_warning`` is prepended to the evidence shown to the model
    (empty when verification is sound); the Measurement object itself is not
    mutated.
    """
    evidence = _with_verification_warning(
        measurement.evidence, verification_warning
    )
    if measurement.route == Route.KERNEL and not (
        measurement.ncu_summary or ""
    ).strip():
        logger.warning(
            "NCU detail is unavailable for this kernel route; diagnosing "
            "from the duration split and the code."
        )
        if "- NCU detail: unavailable" not in evidence:
            if evidence and not evidence.endswith("\n"):
                evidence += "\n"
            evidence += (
                "- NCU detail: unavailable "
                "(kernel name filter matched nothing)\n"
            )
    if measurement.route == Route.LAUNCHER:
        prompt = build_launcher_prompt(
            kb,
            code=code,
            driver_code=driver_code,
            gpu_info=gpu_info,
            evidence=evidence,
            history=history,
        )
    else:
        operator_hint = operator_type_hint(driver_code)
        digest = ""
        if operator_hint:
            digest = digest_profile(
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
            profiler_digest=digest,
        )

    candidates = kb.bottlenecks_for_route(measurement.route)
    names = [bottleneck.name for bottleneck in candidates]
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
            clean_kernel_name(target_raw or ""),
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
    tried_on_version=(),
    verification_warning: str = "",
    deadline: float | None = None,
    family: str = "",
    failure_notes: str = "",
) -> Optional[TechniqueChoice]:
    """Pick one technique or combination.

    None means no entry under this bottleneck survives the GPU filter.
    ``history`` and ``tried_on_version`` are usage statistics passed to the
    prompt as soft guidance; no entry is filtered for having been tried.
    ``family`` selects an optional operator-family playbook for the prompt.
    """
    evidence = _with_verification_warning(
        measurement.evidence, verification_warning
    )
    info = kb.bottleneck(diagnosis.bottleneck)
    playbook = kb.playbook(family)
    techniques, combinations = menu_entries(kb, info.name, gpu_sm)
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
        tried_on_version=tried_on_version,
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
    except ParseError as exc:
        format_issue = str(exc)
        logger.warning(
            "Generation response failed the code-block format check; "
            "sending one format retry"
        )
    reformat = build_reformat_prompt(
        code=code,
        previous_response=text,
        technique_name=choice.name,
        target_kernel=diagnosis.target_kernel or "",
        driver_code=driver_code,
        format_issue=format_issue,
    )
    text = await chat.complete(
        reformat.text,
        step=step,
        purpose="reformat",
        deadline=deadline,
        format_issue=format_issue,
    )
    _require_answer(text, "reformat")
    try:
        return parse_code_fence(text)
    except ParseError as exc:
        raise FeedbackError(str(exc)) from exc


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
                # A repair may legitimately return only the changed region;
                # the harness rejects a missing entry point at compile time.
                code = parse_code_fence(text, require_entry=False)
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
                reformat = build_reformat_prompt(
                    code=code,
                    previous_response=text,
                    technique_name=technique,
                    target_kernel=target_kernel,
                    driver_code=driver_code,
                    format_issue=str(parse_exc),
                )
                text = await chat.complete(
                    reformat.text,
                    step=step,
                    purpose="reformat",
                    attempt=attempt,
                    deadline=deadline,
                    format_issue=str(parse_exc),
                )
                try:
                    code = parse_code_fence(text, require_entry=False)
                except ParseError as retry_exc:
                    artifacts.log_error(
                        folder,
                        step=step,
                        attempt=attempt,
                        stage="repair_parse_retry",
                        error_kind="llm",
                        error_type=(
                            "LLM repair response missing code block after "
                            "one format retry"
                        ),
                        raw_error=text,
                        report=str(retry_exc),
                        code=code,
                    )
                    error = FeedbackError(str(retry_exc))
                    tag_repair_stop(error, attempt, "parse-error")
                    raise error from retry_exc
    raise RuntimeError("unreachable")

