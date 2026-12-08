"""Prompt construction for the five single-shape requests.

Every builder returns a ``Prompt`` with named sections. The injection table
below is the structural contract: generation never receives pitfalls;
repair never receives strategy text, diagnosis, NCU, history, or anti-cheat
constraints. Menus are rendered here, not in the knowledge layer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .knowledge import (
    Bottleneck,
    KnowledgeBase,
    Route,
)

__all__ = [
    "PromptSection",
    "Prompt",
    "InjectionPolicy",
    "POLICIES",
    "build_bottleneck_prompt",
    "build_launcher_prompt",
    "build_technique_prompt",
    "build_generation_prompt",
    "build_repair_prompt",
    "build_reformat_prompt",
    "render_bottleneck_menu",
    "render_strategy_menu",
    "render_combination_menu",
    "render_strong_signatures",
    "extract_harness_contract",
    "build_early_stop_prompt",
    "extract_host_launch_function",
]


@dataclass(frozen=True)
class PromptSection:
    name: str
    text: str


@dataclass(frozen=True)
class Prompt:
    name: str
    sections: tuple[PromptSection, ...]
    text: str
    char_count: int


@dataclass(frozen=True)
class InjectionPolicy:
    strategy: Literal["none", "selection", "generation"]
    include_ncu: bool
    include_cheating: bool
    include_pitfalls: bool
    include_repair_contract: bool


POLICIES = {
    "bottleneck_kernel": InjectionPolicy(
        "none", True, False, False, False
    ),
    "bottleneck_launcher": InjectionPolicy(
        "none", False, False, False, False
    ),
    "technique": InjectionPolicy("selection", True, False, False, False),
    "generation": InjectionPolicy("generation", True, True, False, False),
    "repair": InjectionPolicy("none", False, False, True, True),
    "reformat": InjectionPolicy("none", False, False, False, False),
}


def _section(name: str, text: str) -> PromptSection | None:
    text = (text or "").strip()
    return PromptSection(name, text) if text else None


def _make_prompt(name: str, sections) -> Prompt:
    kept = tuple(section for section in sections if section is not None)
    text = "\n\n".join(f"{section.name}:\n{section.text}" for section in kept)
    return Prompt(name=name, sections=kept, text=text, char_count=len(text))


def _indent(text: str, spaces: int = 6) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line.strip() else line for line in text.splitlines())


# ---------------------------------------------------------------------------
# Menu and measured-stat rendering
# ---------------------------------------------------------------------------
_DIAGNOSIS_HEADINGS = {
    "code": (
        "CODE-REVIEW CATEGORIES (decide from the source; NCU is not required):"
    ),
    "code+ncu": (
        "CODE + NCU CATEGORIES (cite the source pattern and the specific NCU "
        "metric):"
    ),
    "ncu": (
        "NCU-REQUIRED CATEGORIES (quote the specific metrics; do not select "
        "these when the NCU profile is empty or does not show them):"
    ),
}


def _render_bottleneck_lines(bottlenecks) -> list[str]:
    lines = []
    for bottleneck in bottlenecks:
        lines.append(f"- {bottleneck.name}: {bottleneck.definition}")
        if bottleneck.profiler_signals:
            lines.append(
                "  profiler signals / code evidence: "
                f"{bottleneck.profiler_signals}"
            )
    return lines


def render_bottleneck_menu(
    kb: KnowledgeBase, route: Route | str, exclude=()
) -> str:
    route = Route(route)
    bottlenecks = [
        b for b in kb.bottlenecks_for_route(route) if b.name not in exclude
    ]
    if route == Route.LAUNCHER:
        lines = ["LAUNCHER-SIDE CATEGORIES (host-side call path):"]
        lines.extend(_render_bottleneck_lines(bottlenecks))
        return "\n".join(lines)

    groups: dict[str, list[Bottleneck]] = {}
    for bottleneck in bottlenecks:
        groups.setdefault(bottleneck.diagnosis_method, []).append(bottleneck)
    order = [m for m in ("code", "code+ncu", "ncu") if m in groups]
    order += sorted(m for m in groups if m not in _DIAGNOSIS_HEADINGS)
    sections = []
    for method in order:
        heading = _DIAGNOSIS_HEADINGS.get(
            method, f"{method.upper()} CATEGORIES (method: {method}):"
        )
        sections.append(
            heading + "\n" + "\n".join(_render_bottleneck_lines(groups[method]))
        )
    return "\n\n".join(sections)


def _short_strategy_excerpt(doc) -> str:
    """Selection-stage summary: Overview + full Applicable Scenarios."""
    if doc is None:
        return ""
    parts = []
    overview = (doc.sections.get("Overview") or "").strip()
    applicable = (doc.sections.get("Applicable Scenarios") or "").strip()
    if overview:
        parts.append(overview)
    if applicable:
        parts.append("Applicable Scenarios:\n" + applicable)
    return "\n".join(parts).strip()


def _short_combination_excerpt(doc) -> str:
    """Selection-stage summary: Overview without its members line, plus scenarios."""
    if doc is None:
        return ""
    overview_lines = [
        line
        for line in (doc.sections.get("Overview") or "").splitlines()
        if "members (in application order)" not in line.lower()
    ]
    overview = "\n".join(overview_lines).strip()
    applicable = (doc.sections.get("Applicable Scenarios") or "").strip()
    parts = []
    if overview:
        parts.append(overview)
    if applicable:
        parts.append("Applicable Scenarios:\n" + applicable)
    return "\n".join(parts).strip()


def render_history_line(history, name: str) -> str:
    """Per-operator outcome record for one menu entry.

    ``attempted`` counts implementations that compiled and passed numerics --
    the idea was actually tested. ``failed`` counts attempts that never got
    that far, which says nothing about the idea, so the two are reported
    separately and never summed into a single "tried" verdict.
    """
    if not history:
        return " this operator: never implemented"
    attempts, commits, fails = history.get(name, (0, 0, 0))
    if not attempts and not fails:
        return " this operator: never implemented"
    parts = [f" this operator: implemented {attempts}x", f"committed {commits}x"]
    if fails:
        parts.append(
            f"{fails}x did not compile/pass (no verdict on the idea)"
        )
    return ", ".join(parts)


def render_history(history, candidates) -> str:
    """Implemented / not-yet-implemented split, so ``tried`` means tested."""
    if not history:
        return ""
    tried = []
    fresh = []
    for name in candidates:
        attempts, commits, fails = history.get(name, (0, 0, 0))
        if attempts:
            tried.append(
                f"{name} (implemented {attempts}x, committed {commits}x)"
            )
        else:
            fresh.append(name)
    lines = []
    if tried:
        lines.append(
            "Already implemented on this operator (measurements exist, so a "
            "repeat on unchanged code reproduces the same number): "
            + "; ".join(tried)
        )
    if fresh:
        lines.append("Never implemented on this operator: " + ", ".join(fresh))
    return "\n".join(lines)


def render_strategy_menu(kb: KnowledgeBase, techniques, history=None) -> str:
    """Render the given technique entries (already screened by the caller)."""
    lines = []
    for technique in techniques:
        lines.append(f"  - {technique.name}: {technique.description}")
        lines.append(render_history_line(history, technique.name))
        doc = kb.strategy_doc(technique.name)
        short = _short_strategy_excerpt(doc)
        if short:
            lines.append("    Applicability:")
            lines.append(_indent(short))
    return "\n".join(lines)


def render_combination_menu(combinations, history=None) -> str:
    """Render the given combination recipes (already screened by the caller)."""
    lines = []
    for combination in combinations:
        lines.append(
            f"  - {combination.name}: "
            f"{' -> '.join(combination.members)}"
        )
        lines.append(render_history_line(history, combination.name))
        short = _short_combination_excerpt(combination)
        if short:
            lines.append("    Applicability:")
            lines.append(_indent(short))
    return "\n".join(lines)


def render_strong_signatures(kb: KnowledgeBase) -> str:
    """Compact historical high-recall NCU signatures, with trust tiers."""
    rules = kb.bind_rules()
    if not rules:
        return ""
    lines = [
        "STRONG SIGNATURES (check before the category menu):",
        "  source: historical company experiments on H100/sm_90a. Use these "
        "rules as priors, weighing their two parts differently:",
        "  - The mechanism behind a rule follows from the memory hierarchy "
        "and transfers across GPUs. For example, a kernel already saturating "
        "DRAM cannot gain much from more compute, whatever the card; treat "
        "the mechanism as strong.",
        "  - The numeric threshold and recall were calibrated on H100. The "
        "direction usually carries over, but near the boundary re-verify "
        "against this target's own measured ratios before treating the "
        "signature as decisive.",
    ]
    for rule in rules:
        recall_text = (rule.recall or "").strip()
        label = (
            "high-recall on H100"
            if recall_text.startswith("99")
            else "candidate"
        )
        lines.append(
            f"- {rule.rule} [{label}]: IF {rule.threshold} THEN "
            f"{rule.verdict} (historical H100 recall {rule.recall})."
        )
    return "\n".join(lines)


_LAUNCH_DECL_RE = re.compile(
    r"void\s+launch_gpu_implementation\s*\([^;]*?\)\s*;", re.S
)
_DTYPE_RE = re.compile(r"\b(?:torch|at)::(k[A-Za-z0-9_]+)")
_SHAPE_RE = re.compile(r"\{([^{}]+)\}")
_CONST_STMT_RE = re.compile(
    r"(?m)^\s*(?:const\s+)?(?:constexpr\s+)?"
    r"(?:int|int64_t|size_t|unsigned|std::size_t)\s+\w+\s*=\s*[^;]+;"
)
_REFERENCE_RE = re.compile(
    r"\b(?:torch|at)::(?:matmul|mm|bmm|add|sub|mul|div|softmax|"
    r"log_softmax|relu|sigmoid|tanh|norm|sum|mean|transpose|permute|"
    r"conv1d|conv2d|conv3d|max_pool\w*|avg_pool\w*|layer_norm)\b"
)
_TOLERANCE_RE = re.compile(r"\b(?:allclose|rtol|atol|maxdiff|tolerance)\b", re.I)
_TIMING_RE = re.compile(
    r"\b(?:cudaEvent\w*|BENCH_LINE|chrono|bench\w*|warmup|iterations|"
    r"repeat\w*|cudaDeviceSynchronize|cudaStreamSynchronize)\b",
    re.I,
)
_OUTPUT_ALLOC_RE = re.compile(r"\b(?:zeros_like|empty_like|torch::zeros|torch::empty)\b")
_LAUNCH_CALL_RE = re.compile(r"\blaunch_gpu_implementation\s*\(")


def _contract_lines(lines, limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line or line in seen:
            continue
        if line.startswith(("#include", "using namespace", "//")):
            continue
        seen.add(line)
        out.append(line[:300])
        if len(out) >= limit:
            break
    return out


def _bullet_block(lines: list[str]) -> str:
    return "\n".join(f"  - {line}" for line in lines)


def _function_body(text: str, name: str) -> str:
    """Body of the first definition of ``name(...) { ... }`` in *text*.

    Prefer a return type before the name so ``verify(...)`` calls in
    ``main``/``if`` conditions are not mistaken for the definition.
    """
    pattern = re.compile(
        rf"(?<![\w.])(?:bool|void|double|float|int|auto|[\w:<>]+)\s+"
        rf"{re.escape(name)}\s*\("
    )
    for match in pattern.finditer(text):
        if re.match(
            r"\s*(?:return|if|while|for|switch|else|do|case)\b",
            match.group(0),
        ):
            continue
        close = _scan_balanced(text, match.end() - 1, "(", ")")
        if close < 0:
            continue
        brace = text.find("{", close)
        if brace < 0:
            continue
        between = text[close + 1 : brace].strip()
        if between and not re.fullmatch(
            r"(?:const|noexcept|override|final|\s)*", between
        ):
            continue
        end = _scan_balanced(text, brace, "{", "}")
        if end > 0:
            return text[brace + 1 : end]
    return ""


def _distinct_launch_calls(text: str) -> set:
    """Distinct launch statements in *text* (whitespace-normalized)."""
    calls = set()
    for match in _LAUNCH_CALL_RE.finditer(text):
        start = match.start()
        close = _scan_balanced(text, match.end() - 1, "(", ")")
        if close < 0:
            continue
        statement = re.sub(r"\s+", " ", text[start : close + 1]).strip()
        calls.add(statement)
    return calls


def extract_harness_contract(driver_code: str) -> str:
    """Extract the kernel-relevant contract from driver.cpp.

    The full driver is deliberately not embedded in prompts: it contains
    random input generation, reference scaffolding, validation printing, and
    benchmark code that are not part of the kernel contract.
    """
    text = driver_code or ""
    lines = [line.strip() for line in text.splitlines()]

    entry_match = _LAUNCH_DECL_RE.search(text)
    entry = (
        re.sub(r"\s+", " ", entry_match.group(0)).strip()
        if entry_match
        else "not found"
    )

    dtypes = []
    for name in _DTYPE_RE.findall(text):
        if (
            name.startswith(("kFloat", "kBFloat", "kHalf", "kDouble"))
            or name in ("kInt", "kLong", "kInt8", "kUInt8", "kBool")
        ) and name not in dtypes:
            dtypes.append(name)

    verify_body = _function_body(text, "verify")
    bench_body = _function_body(text, "bench")
    input_pattern = re.compile(
        r"auto\s+\w+\s*=\s*[^;]*?"
        r"\b(?:input\s*\(|torch::(?:randn|rand)\s*\()[^;]*;",
        re.S,
    )
    inputs = [
        re.sub(r"\s+", " ", match.group(0)).strip()
        for match in input_pattern.finditer(verify_body)
    ]
    constants = [
        re.sub(r"\s+", " ", match.group(0)).strip()
        for match in _CONST_STMT_RE.finditer(text)
        if not re.search(r"\bmid\b|\btimes\b|\bpassed\b", match.group(0))
    ]
    output_alloc = [line for line in lines if _OUTPUT_ALLOC_RE.search(line)]
    reference = [line for line in lines if _REFERENCE_RE.search(line)]
    tolerance = [line for line in lines if _TOLERANCE_RE.search(line)]
    if not tolerance:
        tolerance = [line for line in constants if "kTol" in line]
    timing = [
        line for line in constants
        if re.search(r"\b(kWarmup|kTrials)\b", line)
    ]
    timed_launches = len(_distinct_launch_calls(bench_body))
    launch_count = timed_launches or max(
        0, len(_LAUNCH_CALL_RE.findall(text)) - (1 if entry_match else 0)
    )

    parts = [
        "HARNESS CONTRACT (extracted from driver.cpp; the driver is fixed):",
        f"- Entry: {entry}",
    ]
    if dtypes:
        parts.append("- Dtypes: " + ", ".join(dtypes))
    inputs = _contract_lines(inputs, limit=6)
    if inputs:
        parts.append(
            "- Input construction (in verify(); shapes and dtypes, not a "
            "value-range promise):\n" + _bullet_block(inputs)
        )
    constants = _contract_lines(constants)
    if constants:
        parts.append("- Shape/constant setup:\n" + _bullet_block(constants))
    output_alloc = _contract_lines(output_alloc)
    if output_alloc:
        parts.append("- Output allocation:\n" + _bullet_block(output_alloc))
    reference = _contract_lines(reference, limit=5)
    if reference:
        parts.append("- Reference semantics:\n" + _bullet_block(reference))
    tolerance = _contract_lines(tolerance, limit=3)
    if tolerance:
        parts.append(
            "- Tolerance / validation:\n" + _bullet_block(tolerance)
        )
    parts.append(f"- Kernel launches per timed call: {launch_count}")
    timing = _contract_lines(timing, limit=3)
    if timing:
        parts.append("- Benchmark protocol:\n" + _bullet_block(timing))
    return "\n".join(parts)


def _harness_contract_text(driver_code: str) -> str:
    return extract_harness_contract(driver_code)


def _kernel_text(code: str, title: str = "CURRENT KERNEL (complete file)") -> str:
    return f"{title}:\n```cuda\n{code}\n```"


_NCU_SIGNAL_KEY = (
    "- lg_throttle high: LSU/L1 queue pressure. Use lsu_wavefront_bound when "
    "L1TEX global/local wavefronts or sectors-per-request show transaction "
    "inefficiency; otherwise consider memory_latency_bound.\n"
    "- mio_throttle high: shared-memory, special-math, or branch queue "
    "pressure; check bank conflicts and the shared-memory path "
    "(memory_bank_conflicts or shared_memory_bandwidth_saturated).\n"
    "- math_pipe_throttle high: a math pipe is saturated; "
    "compute_throughput_saturated.\n"
    "- no_instruction high: instruction fetch / I-cache; use "
    "instruction_cache_bound unless the grid is smaller than one wave "
    "(then insufficient_parallelism is also plausible).\n"
    "- imc_miss high: constant-cache misses; use instruction_cache_bound when "
    "the hot path reads __constant__, otherwise memory_latency_bound.\n"
    "- membar high: device-scope memory fences / cache invalidation; use "
    "memory_fence_bound, not synchronization_bound (which is a CTA barrier).\n"
    "- drain high: stores pending at kernel exit; memory_bandwidth_saturated "
    "or a tail/wave effect.\n"
    "- branch_resolving high: branch/PC overhead; thread_divergence_high.\n"
    "- L2 atomic sectors high: atomic contention; use atomic_contention.\n"
    "- Local memory load/store sectors or instructions high: register spills; "
    "use local_memory_spill."
)


def build_bottleneck_prompt(
    kb: KnowledgeBase,
    *,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    evidence: str = "",
    ncu_kernels: tuple[str, ...] = (),
    history: str = "",
    exclude=None,
    saturation: str = "",
) -> Prompt:
    """Kernel-route bottleneck diagnosis (STEP 1 code, STEP 2 NCU).

    ``exclude`` maps category name -> reason; those categories are left out
    of the menu and listed with the reason instead.  ``saturation`` is the
    deterministic lane/saturation check; an empty string drops the section.
    """
    exclude = dict(exclude or {})
    excluded_text = "\n".join(
        f"- {name}: {reason}" for name, reason in sorted(exclude.items())
    )
    if len(ncu_kernels) > 1:
        target_text = (
            "The NCU profiles above are separate and belong to different "
            f"kernels: {', '.join(ncu_kernels)}.\n"
            "Do NOT merge or average their metrics. First choose TARGET_KERNEL "
            "from this list. Then diagnose SELECTED_BOTTLENECK using only that "
            "kernel's profile. Use the other profile only to justify the "
            "target choice."
        )
    elif ncu_kernels:
        target_text = f"The target kernel is {ncu_kernels[0]}."
    else:
        target_text = ""
    sections = [
        _section(
            "ROLE",
            "You are a GPU performance analyst diagnosing a KERNEL bottleneck. "
            "The kernel dominates end-to-end time; a detailed NCU profile of "
            "the most time-consuming kernel is always provided.",
        ),
        _section(
            "STEP 1 — READ THE CODE FIRST",
            "Before trusting any metric, look for high-level inefficiency, "
            "instruction-mix problems, and thread divergence in the source. "
            "If the code itself explains the cost (work that need not exist, "
            "an obviously wrong instruction mix, a divergent hot path), "
            "diagnose from the code and cite the exact pattern.",
        ),
        _section(
            "STEP 2 — IF THE CODE IS CLEAN, DIAGNOSE WITH NCU",
            "If the source is clean, use the NCU metrics below. Identify the "
            "dominant stall or saturation signal that explains the measured "
            "kernel time. Do not choose an NCU-required category if its "
            "requested metrics were not collected.",
        ),
        _section(
            "OPERATOR TYPE",
            "Classify the operator as exactly one of: gemm, conv, elementwise, "
            "reduction, scan, transpose, other. State it in OPERATOR_TYPE; it "
            "is used when selecting an optimization strategy.",
        ),
        _section(
            "OPERATOR-TYPE DIRECTION",
            "The type is a guide, not a filter - every category stays "
            "selectable.\n"
            "- gemm / conv: when the profile is memory- or issue-busy without "
            "tensor cores in use, compute_throughput_saturated is the usual "
            "primary direction; busy memory is often just the not-yet-tensor-"
            "core state.\n"
            "- elementwise / data movement: DRAM / L2 / L1 bandwidth "
            "categories are the primary direction.\n"
            "- reduction: look at the second stage - too few blocks for the "
            "final combine, atomics or synchronization, the second pass of a "
            "two-pass implementation.\n"
            "- scan: the challenge is exposing parallelism (a serial "
            "per-thread recurrence), not bandwidth or compute throughput.\n"
            "- transpose: memory_latency_bound and layout/coalescing "
            "categories dominate.\n"
            "- other: diagnose from the code and the NCU numbers alone.",
        ),
        _section("DIAGNOSIS HISTORY", history),
        _section("MEASURED EVIDENCE", evidence),
        _section("NCU PROFILE", f"```\n{ncu_summary}\n```"),
        _section("NCU SIGNAL KEY", _NCU_SIGNAL_KEY),
        _section("SATURATION CHECK", saturation),
        _section("TARGET SELECTION", target_text),
        _section("STRONG SIGNATURES", render_strong_signatures(kb)),
        _section(
            "PROPOSAL",
            "If no menu category fits, you may propose a new bottleneck in "
            "PROPOSED_BOTTLENECK with PROPOSAL_REASON. The proposal is recorded "
            "for knowledge-base review only and is NOT used in this run; "
            "SELECTED_BOTTLENECK must still be the closest existing menu "
            "category.",
        ),
        _section("CURRENT KERNEL CODE", _kernel_text(code)),
        _section("TEST HARNESS CONTRACT", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "NOT SELECTABLE THIS STEP",
            (
                "These categories are removed from the menu for the current "
                "code version; pick the best-supported remaining category:\n"
                + excluded_text
            )
            if excluded_text
            else "",
        ),
        _section(
            "AVAILABLE BOTTLENECK CATEGORIES",
            render_bottleneck_menu(kb, Route.KERNEL, exclude=exclude),
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "TARGET_KERNEL: <kernel name from the NCU profiles>\n"
            "OPERATOR_TYPE: <gemm|conv|elementwise|reduction|scan|transpose|other>\n"
            "SELECTED_BOTTLENECK: <existing menu category>\n"
            "PROPOSED_BOTTLENECK: <optional new name or empty>\n"
            "PROPOSAL_REASON: <required if a proposal is given>\n"
            "REASON: <2-4 sentences citing the code pattern and/or NCU metric>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary.",
        ),
    ]
    return _make_prompt("bottleneck_kernel", sections)


_LAUNCHER_GPU_SECTIONS = ("Overview", "Key Specifications", "Hardware Notes")
_REPAIR_GPU_SECTIONS = (
    "Overview",
    "Architecture Limits",
    "SM Architecture Details",
    "Hardware Notes",
)
_EARLY_STOP_GPU_SECTIONS = (
    "Overview",
    "Key Specifications",
    "Performance",
    "Architecture Limits",
    "SM Architecture Details",
    "Hardware Notes",
)


def _select_markdown_sections(text: str, names) -> str:
    """Keep only the requested ``##`` sections, preserving document order."""
    if not text:
        return ""
    wanted = set(names)
    selected: list[str] = []
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
        if current in wanted:
            selected.append(line)
    result = "\n".join(selected).strip()
    return result or text


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _scan_balanced(text: str, start: int, opener: str, closer: str) -> int:
    """Return the matching closer index, skipping comments and strings."""
    depth = 0
    i = start
    state = "code"
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if state == "line":
            if ch == "\n":
                state = "code"
            i += 1
            continue
        if state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
            else:
                i += 1
            continue
        if state == "string":
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                state = "code"
            i += 1
            continue
        if state == "char":
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                state = "code"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            state = "line"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block"
            i += 2
            continue
        if ch == '"':
            state = "string"
            i += 1
            continue
        if ch == "'":
            state = "char"
            i += 1
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_host_launch_function(code: str) -> str:
    """Extract the ``launch_gpu_implementation`` definition from init.cu."""
    if not code:
        return ""
    token = "launch_gpu_implementation"
    search = 0
    while True:
        idx = code.find(token, search)
        if idx < 0:
            return ""
        after_idx = idx + len(token)
        before = code[idx - 1] if idx else ""
        after = code[after_idx] if after_idx < len(code) else ""
        if _is_ident_char(before) or _is_ident_char(after):
            search = after_idx
            continue

        paren = after_idx
        while paren < len(code) and code[paren].isspace():
            paren += 1
        if paren >= len(code) or code[paren] != "(":
            search = after_idx
            continue
        close_paren = _scan_balanced(code, paren, "(", ")")
        if close_paren < 0:
            return ""

        brace = close_paren + 1
        while brace < len(code) and code[brace].isspace():
            brace += 1
        if brace >= len(code) or code[brace] != "{":
            search = close_paren + 1
            continue
        close_brace = _scan_balanced(code, brace, "{", "}")
        if close_brace < 0:
            return ""

        start = code.rfind("\n", 0, idx) + 1
        return code[start : close_brace + 1].strip()


def build_launcher_prompt(
    kb: KnowledgeBase,
    *,
    code: str,
    driver_code: str,
    gpu_info: str,
    evidence: str = "",
    history: str = "",
    exclude=None,
) -> Prompt:
    """Launcher-route diagnosis: measured split + host launch path."""
    exclude = dict(exclude or {})
    launcher = {
        b.name: b
        for b in kb.bottlenecks_for_route(Route.LAUNCHER)
        if b.name not in exclude
    }
    category_a = launcher.get("transfer_bandwidth_limited")
    category_b = launcher.get("api_overhead_dominant")
    excluded_text = "\n".join(
        f"- {name}: {reason}" for name, reason in sorted(exclude.items())
    )
    available = sorted(launcher)
    choices = "|".join(available + ["no_launcher_bottleneck"])

    split = evidence or "- (measured split not provided)"
    split = split.replace("kernel (NCU)", "kernel")
    split = split.replace(
        "- Route: launcher",
        "- Route: launcher (non-kernel share > 20%)",
    )
    if "- Route:" not in split:
        split = "- Route: launcher (non-kernel share > 20%)\n" + split

    host_code = extract_host_launch_function(code)
    if host_code:
        host_text = (
            "Host-side launch path extracted from init.cu; kernel bodies and "
            "helper definitions are omitted. Inspect setup, allocations, "
            "copies, synchronization, and launch calls:\n"
            f"```cuda\n{host_code}\n```"
        )
    else:
        host_text = (
            "Could not isolate launch_gpu_implementation; inspect the full "
            f"file:\n```cuda\n{code}\n```"
        )

    gpu_text = _select_markdown_sections(gpu_info, _LAUNCHER_GPU_SECTIONS)
    sections = [
        _section(
            "ROLE",
            "You are a GPU performance analyst diagnosing HOST-SIDE overhead. "
            "The kernel accounts for a small share of end-to-end time, so the "
            "optimization target is the launcher / host call path, not the "
            "kernel.",
        ),
        _section("MEASURED TIME SPLIT", split),
        _section("DIAGNOSIS HISTORY", history),
        _section(
            "CATEGORY A — TRANSFER_BANDWIDTH_LIMITED",
            "\n".join(_render_bottleneck_lines([category_a]))
            if category_a
            else (
                "- transfer_bandwidth_limited: host/device transfer is the "
                "dominant non-kernel cost."
                if "transfer_bandwidth_limited" not in exclude
                else ""
            ),
        ),
        _section(
            "CATEGORY B — API_OVERHEAD_DOMINANT",
            "\n".join(_render_bottleneck_lines([category_b]))
            if category_b
            else (
                "- api_overhead_dominant: launch/API/setup overhead is the "
                "dominant non-kernel cost."
                if "api_overhead_dominant" not in exclude
                else ""
            ),
        ),
        _section(
            "NOT SELECTABLE THIS STEP",
            (
                "These categories are removed from the menu for the current "
                "code version; pick the best-supported remaining category:\n"
                + excluded_text
            )
            if excluded_text
            else "",
        ),
        _section(
            "NO LAUNCHER BOTTLENECK",
            "If neither category fits - for example, the non-kernel time is "
            "fixed harness/benchmark overhead, or the host wrapper only "
            "performs one bare kernel launch with no setup, transfers, "
            "allocations, or synchronization - respond with "
            "BOTTLENECK: no_launcher_bottleneck. The system will then "
            "diagnose the kernel instead.",
        ),
        _section(
            "LAUNCHER-SIDE NOTE",
            "Launcher-side fixes are riskier than kernel-side fixes. After "
            "two failed launcher attempts, prefer a one-shot structural fix "
            "(CUDA Graph capture, static launch config, cached tensor maps) "
            "over further small edits.",
        ),
        _section(
            "PROPOSAL",
            "If neither category fits and no_launcher_bottleneck is not "
            "appropriate, you may propose a new launcher bottleneck in "
            "PROPOSED_BOTTLENECK with PROPOSAL_REASON. The proposal is "
            "recorded for knowledge-base review only and is NOT used in this "
            "run; BOTTLENECK must still be an existing category or "
            "no_launcher_bottleneck.",
        ),
        _section("HOST LAUNCH PATH", host_text),
        _section(
            "TEST HARNESS CONTRACT",
            _harness_contract_text(driver_code),
        ),
        _section(
            "TARGET GPU",
            f"```\n{gpu_text}\n```" if gpu_text else "",
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            f"BOTTLENECK: <{choices}>\n"
            "PROPOSED_BOTTLENECK: <optional new name or empty>\n"
            "PROPOSAL_REASON: <required if a proposal is given>\n"
            "OPERATOR: <gemm|conv|elementwise|reduction|scan|transpose|other>\n"
            "REASON: <2-4 sentences citing the measured split and host code>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary.",
        ),
    ]
    return _make_prompt("bottleneck_launcher", sections)


def build_technique_prompt(
    kb: KnowledgeBase,
    *,
    bottleneck: str,
    operator_type: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    evidence: str = "",
    target_kernel: str = "",
    previous_technique: str = "",
    history=None,
    techniques=None,
    combinations=None,
    playbook: str = "",
    failure_notes: str = "",
) -> Prompt:
    """Strategy selection within one diagnosed bottleneck.

    ``techniques`` / ``combinations`` are the selectable entries; the caller
    screens them (architecture, already tried on this code, repeated
    failures). Left as None, every entry mounted under the bottleneck is shown.
    """
    info = kb.bottleneck(bottleneck)
    if techniques is None:
        techniques = [
            t for t in kb.techniques_for(bottleneck)
            if t.name != previous_technique
        ]
    if combinations is None:
        combinations = [
            c for c in kb.combinations_for(bottleneck)
            if c.name != previous_technique
        ]
    strategy_text = render_strategy_menu(kb, techniques, history=history)
    combination_text = render_combination_menu(combinations, history=history)
    menu_names = [t.name for t in techniques] + [c.name for c in combinations]
    sections = [
        _section(
            "ROLE",
            "You are choosing ONE optimization strategy for a CUDA operator. "
            "The diagnosis has already been made; pick the single most "
            "promising entry from the strategy menu.",
        ),
        _section(
            "BOTTLENECK",
            f"- Bottleneck: {info.name}\n"
            f"- Definition: {info.definition}\n"
            f"- Route: {info.route.value}\n"
            f"- Target kernel: {target_kernel or 'unknown'}\n"
            f"- Operator type: {operator_type or 'unknown'}",
        ),
        _section("MEASURED EVIDENCE", evidence),
        _section(
            "OPERATOR FAMILY PLAYBOOK",
            (
                "Family-level guidance for this operator. It is advisory: the "
                "menu below and the current evidence decide.\n\n" + playbook
            )
            if playbook
            else "",
        ),
        _section(
            "NCU PROFILE",
            f"```\n{ncu_summary}\n```" if ncu_summary else "",
        ),
        _section("CURRENT KERNEL CODE", _kernel_text(code)),
        _section("TEST HARNESS CONTRACT", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "PREVIOUS STRATEGY",
            (
                f"The previous step selected `{previous_technique}`. Do NOT "
                "select it again; choose a different listed entry."
                if previous_technique
                else ""
            ),
        ),
        _section(
            "PER-OPERATOR HISTORY",
            render_history(history, menu_names),
        ),
        _section(
            "AVAILABLE OPTIMIZATIONS",
            (
                "Strategies that target this bottleneck:\n" + strategy_text
            )
            if strategy_text
            else "",
        ),
        _section(
            "COMBINED OPTIMIZATIONS",
            (
                "Multi-technique recipes, equal candidates:\n"
                + combination_text
            )
            if combination_text
            else "",
        ),
        _section(
            "PAST ATTEMPT FAILURES ON THIS OPERATOR",
            (
                "These attempts did not produce a runnable kernel. That is a "
                "fact about an implementation, not a verdict on the idea, so "
                "the entries remain selectable -- but do not repeat the same "
                "mistake:\n" + failure_notes
            )
            if failure_notes
            else "",
        ),
        _section(
            "PICK ONLY FROM MENUS",
            "You MUST select exactly ONE entry listed in AVAILABLE "
            "OPTIMIZATIONS or COMBINED OPTIMIZATIONS. Unlisted strategies are "
            "not selectable in this run. Return the name exactly as listed.\n\n"
            "Selection priority:\n"
            "1. Applicability conditions match the current code and NCU "
            "evidence. A technique whose scenarios do not match loses to one "
            "whose scenarios match.\n"
            "2. PREFER A NEVER-IMPLEMENTED ENTRY when applicability is equal. "
            "An entry listed as implemented already produced a measurement on "
            "this operator; repeating it on unchanged code reproduces the "
            "same number.\n"
            "3. An attempt that failed to compile or failed numerics is NOT a "
            "reason to avoid an entry. That failure was in an implementation, "
            "not in the idea, and the entry stays a normal candidate.\n"
            "4. Otherwise prefer a single technique over a combination.\n\n"
            "If no listed entry is ideal, select the closest existing entry. "
            "You may also propose a new strategy in PROPOSED_STRATEGY with "
            "PROPOSED_STRATEGY_DESCRIPTION; the proposal is recorded for "
            "knowledge-base review only and is NOT used in this run.",
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "SELECTED_OPTIMIZATION: <existing menu entry>\n"
            "PROPOSED_STRATEGY: <optional new strategy name or empty>\n"
            "PROPOSED_STRATEGY_DESCRIPTION: <required if a proposal is given>\n"
            "REASON: <2-4 sentences tying the choice to the evidence>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary.",
        ),
    ]
    return _make_prompt("technique", sections)


def _modification_scope(route: str, target_kernel: str) -> str:
    """State exactly where the generated change is allowed to land."""
    if route == "launcher":
        return (
            "Scope: launcher / host-side call path.\n"
            "Modify the host launch/setup code inside "
            "launch_gpu_implementation.\n"
            "Do NOT optimize kernel internals unless the selected strategy "
            "explicitly requires kernel changes."
        )
    if target_kernel:
        return (
            f"Scope: kernel `{target_kernel}`.\n"
            f"Modify kernel `{target_kernel}` and its device helpers.\n"
            "Keep other kernels and the host launch path unchanged unless the "
            "selected strategy explicitly requires it."
        )
    if route == "kernel":
        return (
            "Scope: kernel body.\n"
            "Modify the kernel implementation; do not modify the driver or "
            "test harness."
        )
    return (
        "Scope: current init.cu.\n"
        "Fix the current kernel file; do not modify the driver or test "
        "harness."
    )


def commit_rule_text() -> str:
    """The measured gate the candidate must clear (fixed config value)."""
    from ..config import config

    threshold = getattr(config, "COMMIT_SPEEDUP_THRESHOLD", 1.05)
    return (
        f"The harness benchmarks the whole launch_gpu_implementation() call "
        f"and commits this candidate only if it is more than {threshold:g}x "
        f"FASTER than the current version. A change that is neutral or slower "
        f"is discarded. Spend the change where it can produce a measurable "
        f"win on the timed call (including the launcher path when the timed "
        f"call includes copies or extra launches)."
    )


def build_generation_prompt(
    kb: KnowledgeBase,
    *,
    bottleneck: str,
    route: str,
    evidence: str,
    technique_name: str,
    generation_excerpt: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    ncu_summary: str = "",
    target_kernel: str = "",
    diagnosis_reason: str = "",
    selection_reason: str = "",
    commit_rule: str = "",
) -> Prompt:
    """Generate one candidate. Strategy-matched anti-cheat is injected."""
    cheating = kb.match_cheating(technique_name)
    sections = [
        _section(
            "ROLE",
            "You are an expert CUDA optimization engineer. Apply exactly the "
            "following optimization strategy to the current kernel. The "
            "diagnosis and measured evidence tell you what to optimize; the "
            "strategy document tells you how.",
        ),
        _section(
            "DIAGNOSIS",
            f"- Bottleneck: {bottleneck}\n"
            f"- Route: {route}\n"
            + (f"- Target kernel: {target_kernel}\n" if target_kernel else "")
            + (f"- Why this bottleneck: {diagnosis_reason}\n" if diagnosis_reason else "")
            + (f"- Why this technique: {selection_reason}\n" if selection_reason else "")
            + f"\nMEASURED EVIDENCE:\n{evidence or '- (not provided)'}",
        ),
        _section("COMMIT RULE", commit_rule),
        _section(
            "MODIFICATION SCOPE",
            _modification_scope(route, target_kernel),
        ),
        _section(
            "APPLY THIS TECHNIQUE",
            f"OPTIMIZATION STRATEGY: {technique_name}\n\n{generation_excerpt}",
        ),
        _section(
            "EXAMPLE WARNING",
            (
                "Any code example inside the technique document is a "
                "WHOLE-KERNEL illustration for context only — adapt only the "
                "technique's idea to this file; do not copy example "
                "scaffolding (entry functions, harness setup) into the file."
                if "## Code Example" in generation_excerpt
                else ""
            ),
        ),
        _section(
            "PARAMETERIZE FOR THIS OPERATOR",
            "Choose block size, tile depth, unroll factor and launch geometry "
            "for THIS operator's dimensions and precision, not for a generic "
            "example.",
        ),
        _section(
            "MEASURED-EXAMPLE SCOPE",
            "Speedup numbers quoted inside the technique document were "
            "measured on the hardware and run named there, often a different "
            "GPU. Their magnitude does not transfer; the mechanism and "
            "direction usually do. Use them to pick the mechanism and avoid "
            "correctness pitfalls, not to predict this target's speedup, and "
            "do not discard a technique only because its quoted number came "
            "from other hardware; the harness measurement on this GPU "
            "decides.",
        ),
        _section(
            "NCU PROFILE",
            f"```\n{ncu_summary}\n```" if ncu_summary else "",
        ),
        _section("CURRENT KERNEL", _kernel_text(code)),
        _section("TEST HARNESS", _harness_contract_text(driver_code)),
        _section(
            "TARGET GPU",
            f"```\n{gpu_info}\n```" if gpu_info else "",
        ),
        _section(
            "CODE CONTRACT",
            "HARD CONSTRAINTS:\n"
            "- Keep the exact launch_gpu_implementation signature and "
            "parameter types.\n"
            "- Return the COMPLETE kernel file in one ```cuda code block, no "
            "extra text.\n"
            "- Do not modify the driver or the test harness.\n"
            "- Preserve the exact input/output dtype, accumulation precision, "
            "and tolerance defined by driver.cpp; do not assume fp32 or a "
            "fixed tolerance.\n"
            "- The kernel must stay correct over the dtype's FULL value range, "
            "not just the values this driver happens to generate. Do not infer "
            "an input range or distribution from the test inputs.\n"
            "- Do not take shortcuts that pass the tolerance without computing "
            "the function for arbitrary values: expected-value constants, "
            "sampling/subsampling of reduction inputs, size-threshold "
            "zero-fill, fabricated inf/NaN, and moving work to a private "
            "stream outside the timed window.\n"
            "- fp32 harness: fp16/fp8 have a narrower exponent range and "
            "overflow/underflow outside fp32's range; bf16 keeps fp32's "
            "exponent but has only 7 mantissa bits, so it cannot guarantee the "
            "harness tolerance for every finite input. This agent rejects "
            "fp16/bf16/fp8 operands here. Keep the harness dtype.\n"
            "- fp64 harness: fp16/bf16/fp8/tf32 all have a narrower exponent "
            "range than fp64; keep fp64.\n"
            "- fp32 tensor-core path: TF32 keeps fp32's exponent but loses "
            "mantissa bits, so it is allowed only if it meets the harness "
            "tolerance over the full value range. A compensated hi/lo TF32 "
            "split (the '3xTF32' big/small form: hi=TF32(x), "
            "lo=TF32(x-hi), three MMAs) is one valid way to recover precision; "
            "use the TF32 tensor-core ISA available on the target GPU "
            "(mma.sync on sm_80+, wgmma on sm_90a, tcgen05 on sm_100+) and "
            "verify tolerance.\n"
            "- Apply only changes motivated by the strategy and measured "
            "evidence; keep unrelated code intact.\n"
            "- Put kernel, __device__ and template definitions at file scope, "
            "outside launch_gpu_implementation.",
        ),
        _section(
            "LIBRARY BAN",
            "HARD CONSTRAINTS:\n"
            "- Implement the operator yourself in CUDA. Do NOT include "
            "torch/ATen headers or call torch::/at:: APIs.\n"
            "- Do NOT call cuBLAS, cuDNN, cuSPARSE, cuFFT, CUTLASS, CUB, "
            "Thrust, NCCL, or any vendor library.\n"
            "- Do NOT wrap the driver's reference implementation.\n"
            "- Only the CUDA runtime, the C++ standard library, compiler "
            "intrinsics, and inline PTX are allowed.",
        ),
        _section("ANTI-CHEAT", cheating),
        _section(
            "RESPONSE FORMAT",
            "Respond with ONLY one complete ```cuda code block — nothing else, "
            "no explanations.",
        ),
    ]
    return _make_prompt("generation", sections)


def build_early_stop_prompt(
    *,
    code: str,
    driver_code: str,
    gpu_info: str,
    evidence: str,
    ncu_summary: str,
    initial_e2e: float,
    current_e2e: float,
    version_count: int,
    step: int,
    ncu_kernels: tuple[str, ...] = (),
    steps_since_commit: int = 0,
    commit_gate: float | None = None,
    recent_results: str = "",
    saturation: str = "",
    unexplored_routes: str = "",
) -> Prompt:
    """Decide whether the current kernel is at its practical ceiling.

    ``saturation`` is the deterministic lane/saturation verdict and
    ``unexplored_routes`` lists menu routes with remaining entries; either
    empty string drops its section entirely.
    """
    if commit_gate is None:
        from ..config import config

        commit_gate = float(
            getattr(config, "COMMIT_SPEEDUP_THRESHOLD", 1.05)
        )
    speedup = initial_e2e / current_e2e if current_e2e > 0 else 0.0
    targets = ", ".join(ncu_kernels) if ncu_kernels else "unknown"
    gpu_text = _select_markdown_sections(
        gpu_info, _EARLY_STOP_GPU_SECTIONS
    )
    sections = [
        _section(
            "ROLE",
            "You are deciding whether to stop optimizing the current kernel. "
            "Do not propose new optimizations. Decide whether the current code "
            "is already at its practical hardware ceiling and further "
            "iterations are unlikely to produce meaningful speedup.",
        ),
        _section(
            "CURRENT PERFORMANCE",
            f"- V0 e2e: {initial_e2e:.6f} ms\n"
            f"- Current e2e: {current_e2e:.6f} ms\n"
            f"- Speedup vs V0: {speedup:.3f}x\n"
            f"- Committed versions: {version_count}\n"
            f"- Optimization step: {step}\n"
            f"- Steps since the last commit: {steps_since_commit}\n"
            f"- Commit gate: a candidate is committed only when it is more "
            f"than {commit_gate:g}x faster than the current version\n"
            f"- Profiled kernels: {targets}",
        ),
        _section(
            "RECENT EXPERIMENTS ON THIS VERSION",
            (
                "Candidates from the latest steps that were correct but did "
                "not clear the commit gate, so the code was not replaced (a "
                "small measured gain can be a slow direction or timing "
                "noise):\n" + recent_results
            )
            if recent_results
            else "",
        ),
        _section("MEASURED EVIDENCE", evidence),
        _section("NCU PROFILE", f"```\n{ncu_summary}\n```"),
        _section("SATURATION CHECK", saturation),
        _section("UNEXPLORED ROUTES", unexplored_routes),
        _section("CURRENT KERNEL", _kernel_text(code)),
        _section(
            "HARNESS CONTRACT",
            _harness_contract_text(driver_code),
        ),
        _section(
            "TARGET GPU",
            f"```\n{gpu_text}\n```" if gpu_text else "",
        ),
        _section(
            "STOP CRITERIA",
            "1. Identify the dominant limiting resource from the NCU profile: "
            "compute/SM, tensor/FMA pipe, DRAM, memory-SOL, shared memory, "
            "L2, latency/stalls, occupancy, or synchronization.\n"
            "2. Judge whether that dominant resource is at its practical "
            "ceiling for this operator pattern and GPU, using utilization, "
            "remaining stalls, occupancy, waves, and secondary limits.\n"
            "3. Check the current code for remaining algorithmic, "
            "memory-traffic, or fusion headroom.\n"
            "4. STOP true only when the dominant resource is close to its "
            "practical ceiling AND no meaningful code-level headroom remains.\n"
            "5. Do not require a fixed percentage of theoretical peak; "
            "practical ceilings differ by operator and GPU.\n"
            "6. If uncertain, STOP false.",
        ),
        _section(
            "RESPONSE FORMAT",
            "Respond STRICTLY in this format (no other text):\n"
            "STOP: <true|false>\n"
            "LIMITING_RESOURCE: <compute|tensor|DRAM|memory-SOL|shared|L2|"
            "latency|occupancy|sync|none>\n"
            "UTILIZATION: <metric name and value>\n"
            "REMAINING_STALLS: <main stall and value, or none>\n"
            "ALGORITHMIC_HEADROOM: <none|small|medium|large>\n"
            "REASON: <2-4 sentences>\n"
            "CONFIDENCE: <high|medium|low>\n"
            "Use exactly these keys, one per line; no markdown fences or "
            "extra commentary.",
        ),
    ]
    return _make_prompt("early_stop", sections)


def _repair_scope(route: str, target_kernel: str) -> str:
    """State where the defect may be fixed; repair must not optimize."""
    if route == "launcher":
        return (
            "Scope: launcher / host-side call path.\n"
            "Fix the defect in the host launch/setup code inside "
            "launch_gpu_implementation.\n"
            "Do NOT optimize kernel internals unless the defect requires it."
        )
    if target_kernel:
        return (
            f"Scope: kernel `{target_kernel}`.\n"
            f"Fix the defect in kernel `{target_kernel}` and its device "
            "helpers.\n"
            "Do NOT rewrite or optimize unrelated code; keep other kernels "
            "and the host launch path unchanged unless the defect requires it."
        )
    if route == "kernel":
        return (
            "Scope: kernel body.\n"
            "Fix the defect in the kernel; do not modify the driver or test "
            "harness."
        )
    return (
        "Scope: current init.cu.\n"
        "Fix the defect in the seed; do not modify the driver or test harness."
    )


def build_repair_prompt(
    *,
    error_type: str,
    error_report: str,
    code: str,
    driver_code: str,
    gpu_info: str,
    attempt: int,
    defect_guidance: str,
    error_kind: str = "",
    pitfalls: str = "",
    max_attempts: int = 10,
    route: str = "",
    target_kernel: str = "",
) -> Prompt:
    """Repair one failing candidate.

    The signature deliberately has no strategy, bottleneck, NCU, history, or
    anti-cheat parameter: those cannot leak into the repair prompt. Route and
    target kernel only define the allowed modification scope.
    """
    repair_contract = (
        "Your job is to fix the defect ONLY:\n"
        "- Do NOT rewrite, restructure, or 'improve' the implementation.\n"
        "- Do NOT revert optimizations to a simpler, unoptimized version just "
        "to make it compile or pass.\n"
        "- Do NOT change WHAT the kernel computes to clear a numerics error: "
        "the output must stay the exact function of the input values for "
        "arbitrary values. Banned shortcuts that can still pass the accuracy "
        "check: expected-value constants, sampling/subsampling of reduction "
        "inputs, size-threshold zero-fill, fabricated inf/NaN, and moving work "
        "to a private stream outside the timed window. Fix the real defect "
        "instead.\n"
        "- Do NOT include torch/ATen headers or call torch::/at:: APIs, and "
        "do NOT call cuBLAS, cuDNN, cuSPARSE, cuFFT, CUTLASS, CUB, Thrust, "
        "NCCL, or any vendor library. Use only the CUDA runtime, the C++ "
        "standard library, compiler intrinsics, and inline PTX.\n"
        "- Change the minimum necessary to clear the error and pass "
        "validation. The rest of the code is presumed correct — leave it "
        "byte-for-byte identical where it is not implicated in the error.\n"
        "- Budget your analysis: reason about the code directly, settle on the "
        "most probable defect, fix it, and answer. Do NOT hand-simulate every "
        "thread/block interleaving or enumerate every alternative hypothesis. "
        "Keep the thinking short so the full corrected code fits the output "
        "limit."
    )
    sections = [
        _section(
            "ROLE",
            "You are an expert CUDA kernel optimization engineer. A kernel you "
            "are working on needs a correction — this is a normal part of the "
            "iterative optimization process. Everything you need to produce "
            "the corrected version is provided below.",
        ),
        _section(
            "ERROR TYPE",
            f"{error_type} — repair attempt {attempt}/{max_attempts}",
        ),
        _section("ERROR KIND", error_kind),
        _section("ERROR REPORT", f"```\n{error_report}\n```"),
        _section(
            "REPAIR SCOPE",
            _repair_scope(route, target_kernel),
        ),
    ]
    if "NUMERICS" in (error_type or "").upper():
        sections.append(
            _section(
                "DRIVER OUTPUT FORMAT",
                "The driver reports numerical failures as:\n"
                "FAIL <case> maxdiff=<x>\n"
                "failed: <passed>/<total> checks\n"
                "`case` identifies the shape and check that failed and "
                "`maxdiff` is its maximum absolute difference. In the "
                "summary line the first number is the count of checks that "
                "PASSED, so `failed: 1/4` means three checks failed.",
            )
        )
    sections.extend(
        [
            _section(
                "EXECUTION HARNESS / CONTRACT",
                "This is the fixed test side; DO NOT modify it. It provides "
                "the extracted kernel-relevant contract; fields not present "
                "in driver.cpp are omitted:\n"
                f"{_harness_contract_text(driver_code)}",
            ),
            _section(
                "CURRENT KERNEL IMPLEMENTATION",
                f"```cuda\n{code}\n```",
            ),
            _section(
                "TARGET GPU",
                (
                    f"```\n{_select_markdown_sections(gpu_info, _REPAIR_GPU_SECTIONS)}\n```"
                    if gpu_info
                    else ""
                ),
            ),
            _section("REPAIR CONTRACT", repair_contract),
            _section("DEFECT GUIDANCE", defect_guidance),
            _section(
                "CANDIDATE CODE PITFALLS",
                (
                    (
                        "Auto-matched from the error text"
                        + (
                            f" for failure kind `{error_kind}`"
                            if error_kind
                            else ""
                        )
                        + "; verify before applying."
                        f"\n\n{pitfalls}"
                    )
                    if pitfalls
                    else ""
                ),
            ),
            _section(
                "RESPONSE FORMAT",
                "Respond with ONLY the corrected, complete init.cu code in one "
                "```cuda code block — nothing else, no explanations. Keep "
                "comments minimal: at most one short line per non-obvious "
                "algorithm point; no file headers, no banner lines.",
            ),
        ]
    )
    return _make_prompt("repair", sections)


def _clip_text(text: str, max_chars: int = 12000) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    marker = "\n... (truncated) ...\n"
    keep = max_chars - len(marker)
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def build_reformat_prompt(
    *,
    code: str,
    previous_response: str = "",
    technique_name: str = "",
    target_kernel: str = "",
    driver_code: str = "",
) -> Prompt:
    """Ask for one complete code block; this is not a repair attempt."""
    intro = (
        "RESPONSE FORMAT RETRY: Your previous reply did not contain one "
        "complete ```cuda code block. Nothing was compiled or validated; "
        "there is no new error to fix. Preserve the optimization you already "
        "applied."
    )
    sections = [
        _section("ROLE", intro),
        _section(
            "PREVIOUS RESPONSE",
            _clip_text(previous_response) if previous_response else "",
        ),
        _section(
            "TECHNIQUE",
            f"Technique: {technique_name}" if technique_name else "",
        ),
        _section(
            "TARGET KERNEL",
            target_kernel,
        ),
        _section(
            "HARNESS CONTRACT",
            _harness_contract_text(driver_code) if driver_code else "",
        ),
        _section("CURRENT KERNEL", _kernel_text(code)),
        _section(
            "LIBRARY BAN",
            "Preserve the kernel-only constraint: do NOT use torch/ATen, "
            "cuBLAS, cuDNN, cuSPARSE, cuFFT, CUTLASS, CUB, Thrust, NCCL, or "
            "any vendor library. Use plain CUDA, the C++ standard library, "
            "intrinsics, and inline PTX.",
        ),
        _section(
            "RESPONSE FORMAT",
            "Return the COMPLETE kernel code in exactly one ```cuda code "
            "block — nothing else, no explanations. Use the previous response "
            "as the intended code when possible; do not discard the "
            "optimization you already applied. Keep the "
            "launch_gpu_implementation signature byte-for-byte identical to "
            "the harness contract.",
        ),
    ]
    return _make_prompt("reformat", sections)



