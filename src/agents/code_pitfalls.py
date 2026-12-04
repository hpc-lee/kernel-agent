"""Structured CUDA code pitfalls matched on demand to prompts.

The twelve entries are distilled from ``cuda_code_pitfalls.md`` (observed
LLM code-quality failures). Each entry carries the compiler/runtime error
text, the wrong pattern and the correct pattern.

Two matchers drive injection:

* :func:`pitfalls_for_error` - repair prompts: match the error report text.
* :func:`pitfalls_for_technique` - generation prompts: match the selected
  strategy's known failure surface (TMA, wgmma, pipelines, vectorization...).

Only matched entries are rendered; the full twelve-entry document is never
pasted into a prompt.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

Pitfall = Tuple[str, str, str, str, str]
# (id, title, error excerpt, wrong pattern, correct pattern)
ALL_PITFALLS: List[Pitfall] = [
    (
        "1",
        "Variable-length arrays in __shared__ memory",
        'error: expression must have a constant value / a variable length '
        "array cannot have static storage duration",
        "__shared__ float sA[M_TILE][K_pad] where K_pad is computed from a "
        "kernel argument (const int from runtime is NOT a constant expression).",
        "Use constexpr/#define/template tile sizes, or extern __shared__ with "
        "the byte size passed at launch.",
    ),
    (
        "2",
        "Invented or nonexistent types and helpers",
        'error: identifier "half4" is undefined / "mbarrier_t" is undefined / '
        "undeclared macro",
        "half8/half4/make_half4, lowercase mbarrier_t, __ldg on a user struct "
        "or bool, undefined operator macro such as GROUPNORM_EPS.",
        "Use only real vector types (half2 is the largest half vector); "
        "__ldg supports built-in scalars/vectors only; use __mbarrier_t "
        "(cuda_pipeline.h) or cuda::barrier<cuda::thread_scope_block>; define "
        "macros before use. For a real CUDA name that is undefined, add the "
        "missing #include instead of renaming it.",
    ),
    (
        "3",
        "wmma fragment / namespace misuse",
        'error: name followed by "::" must be a class or namespace name / '
        'incomplete type "nvcuda::wmma::fragment<...>"',
        "wmma::fragment<...> without `using namespace nvcuda;`.",
        "Add `using namespace nvcuda;` or fully qualify "
        "nvcuda::wmma::fragment<...>. load_matrix_sync(matrix_a/b) takes no "
        "layout argument; only accumulator load and store_matrix_sync take "
        "wmma::layout_t.",
    ),
    (
        "4",
        "static_cast / spelling typos",
        'error: identifier "static_cast_cast" is undefined',
        "static_cast_cast<...>, reinterpret_case<...>.",
        "static_cast / dynamic_cast / const_cast / reinterpret_cast only.",
    ),
    (
        "5",
        "Invented mbarrier / pipeline / barrier API names",
        'error: identifier "__mbarrier_wait" is undefined / namespace "cuda" '
        'has no member "barrier_init" / "pipeline_shared_state"',
        "Mixing the legacy intrinsic family with the libcu++ class family, or "
        "using cuda_pipeline.h for cuda::pipeline classes.",
        "Legacy: #include <cuda_pipeline.h>, __mbarrier_init/_arrive/"
        "_test_wait, __pipeline_*; libcu++: #include <cuda/barrier>, "
        "#include <cuda/pipeline>, init(&bar, count), bar.arrive()/wait(), "
        "cuda::make_pipeline(group, &state).",
    ),
    (
        "6",
        "Inline-PTX operand-constraint mistakes",
        'error: asm operand type size(8) does not match constraint \'r\' / '
        "an asm operand must be an integral constant expression",
        'Passing a 64-bit shared address under "r", or a runtime int under "n"; '
        "adapting a cvt form by guesswork.",
        'uint32_t saddr = __cvta_generic_to_shared(ptr); use "r"(saddr) and '
        '"l"(gmem); make wait distances template parameters used with "n"(N); '
        'copy the exact cvt/wgmma operand shape from the PTX ISA table.',
    ),
    (
        "7",
        "min/max overload ambiguity and mixed-type ternaries",
        'error: cannot determine which instance of overloaded function "min" '
        "is intended / operands to the ?: operator have different types",
        "min<int64_t>(...), min(desired_blocks, num_tiles) with mixed widths, "
        "cond ? __float2half(x) : 0.0f.",
        "CUDA min/max are non-template overloads: cast BOTH operands to the "
        "same type. Convert both ternary arms explicitly "
        "(__float2half_rn(x) : __float2half_rn(0.0f)).",
    ),
    (
        "8",
        "Wrong API arity or wrong operand",
        "error: too few arguments in function call / no operator[] matches "
        'these operands / no instance of overloaded function "__ldg"',
        "cuda::device::barrier_arrive_tx(bar, 128) (needs three args), "
        "indexing a scalar, __ldg on bool or a custom struct.",
        "Mirror the exact header signature; barrier_arrive_tx takes "
        "(bar, arrive_count_update, transaction_count_update); index only "
        "pointers/arrays; use a plain dereference for custom load types.",
    ),
    (
        "9",
        "Resource limits that surface at ptxas time",
        "ptxas error: uses too much shared data / uses too many registers",
        "Requesting more stages/tiles than fit; >48 KB static shared memory; "
        "register demand above the launch-bounds budget.",
        "Compute stages x BM x BN x sizeof(T) first; reduce stages/tile size "
        "or move to dynamic shared memory; issue cudaFuncSetAttribute("
        "MaxDynamicSharedMemorySize) before launch; tune __launch_bounds__.",
    ),
    (
        "10",
        "Runtime launch/loader failures that masquerade as compile errors",
        "CUDA error: invalid argument / misaligned address / no kernel image "
        "is available / illegal memory access / unspecified launch failure / "
        "illegal instruction",
        "Dynamic smem >48 KB without the opt-in; CUtensorMap passed by plain "
        "value; launch geometry out of limits; 16-byte vector access at a "
        "non-16-byte address; vector tail guard idx < count instead of "
        "idx + VEC <= count; reading a past kernel's asynchronous fault.",
        "Call cudaFuncSetAttribute before the first launch; declare TMA "
        "descriptors const __grid_constant__ CUtensorMap (or pass by pointer); "
        "keep grid/block/cluster within limits; guard vector paths with "
        "alignment + vec_count = count/VEC and a scalar tail; run "
        "compute-sanitizer to localize unspecified launch failures.",
    ),
    (
        "11",
        "Hand-rolled inter-block barriers deadlock under repetition",
        "Timeout / hang; passes call 1 and hangs on a later call",
        "Spin-waiting on an atomicAdd arrival counter across blocks in a plain "
        "launch - co-residency is not guaranteed.",
        "Use a two-kernel split (partials -> reduce/apply, stream order), or "
        "__syncthreads-style intra-block coordination; grid.sync() requires "
        "cudaLaunchCooperativeKernel and a one-wave grid.",
    ),
    (
        "12",
        "wgmma.mma_async operand-signature violations",
        "error: Arguments mismatch for instruction 'wgmma.mma_async' / "
        "Illegal instruction types specified ... shape '.m64n8k16'",
        "f16 form missing the final two transpose immediates; copying the f16 "
        "tail onto tf32; tf32 written at k16; d-list length not N/2; "
        "descriptors passed as 32-bit 'r'.",
        "f16/bf16: m64nNk16, d-list N/2, tail = p + scale-d/a/b + two trans "
        "immediates (7 groups). tf32: m64nNk8, tail = p + scale-d/a/b (5 "
        "groups). Descriptors are 64-bit 'l'; scale immediates are 1 or -1.",
    ),
]

_BY_ID = {p[0]: p for p in ALL_PITFALLS}

_ERROR_TRIGGERS = {
    "1": [r"expression must have a constant value", r"variable length array"],
    "2": [
        r'identifier ".*(half4|half8|mbarrier_t|make_half4).*" is undefined',
        r"undeclared identifier",
        r"was not declared in this scope",
    ],
    "3": [r"name followed by", r"incomplete type.*wmma", r"\bwmma\b"],
    "4": [r"static_cast_cast", r"reinterpret_case", r"\bcast_cast\b"],
    "5": [
        r"__mbarrier_wait",
        r"barrier_init",
        r"pipeline_shared_state",
        r'namespace "cuda" has no member',
    ],
    "6": [
        r"asm operand",
        r"integral constant expression",
        r"arguments mismatch for instruction 'cvt'",
        r"size\(8\) does not match",
    ],
    "7": [
        r"cannot determine which instance of overloaded function",
        r"operands to the \?: operator",
    ],
    "8": [
        r"too few arguments",
        r"no operator\[\] matches",
        r'no instance of overloaded function "__ldg"',
    ],
    "9": [r"uses too much shared data", r"uses too many registers"],
    "10": [
        r"invalid argument",
        r"misaligned address",
        r"no kernel image",
        r"illegal memory access",
        r"unspecified launch failure",
        r"illegal instruction",
        r"failed to find kernels",
        r"undefined reference to symbol",
    ],
    "11": [r"timed out", r"timeout", r"\bhang\b", r"deadlock"],
    "12": [r"wgmma", r"arguments mismatch for instruction 'wgmma"],
}

_TECHNIQUE_TRIGGERS = [
    (r"tma|tensor_map|multicast|cluster", ["6", "10"]),
    (r"wgmma|tcgen05|warp_specialization|mma_sync", ["12", "10", "5"]),
    (r"cp_async|pipeline|mbarrier|async_pipeline|memory_compute_overlap", ["5", "6", "9"]),
    (r"vectori|bank_conflict|coalesc|contiguous|simd|stream_compaction", ["10"]),
    (r"shared_memory|dynamic_smem|dynamic_shared", ["1", "9"]),
    (r"wmma|register_tiling|tensor_core|ampere_3xtf32", ["3", "12", "9"]),
    (r"persistent|grid_size|workload_balancing", ["10", "11"]),
    (r"reduction|scan|atomic", ["10", "11"]),
    (r"launch_bounds|setmaxnreg|register_pressure", ["9"]),
]


def _render_one(pitfall: Pitfall) -> str:
    pid, title, errors, wrong, correct = pitfall
    return (
        f"Pitfall {pid} - {title}\n"
        f"  Observed error: {errors}\n"
        f"  Wrong: {wrong}\n"
        f"  Correct: {correct}"
    )


def _render(pitfalls: List[Pitfall], heading: str) -> str:
    if not pitfalls:
        return ""
    return heading + "\n" + "\n".join(_render_one(p) for p in pitfalls)


def pitfalls_for_error(error_msg: str, technique: str = "") -> str:
    """Pitfalls matched from the error text (falls back to the technique map)."""
    text = (error_msg or "").lower()
    hits = [
        pid
        for pid, patterns in _ERROR_TRIGGERS.items()
        if any(re.search(pattern, text, re.I) for pattern in patterns)
    ]
    if not hits:
        return _render(
            [_BY_ID[pid] for pid in _technique_ids(technique)],
            "RELEVANT CODE PITFALLS (matched from the selected strategy):",
        )
    return _render(
        [_BY_ID[pid] for pid in hits[:3]],
        "RELEVANT CODE PITFALLS (matched from the error report):",
    )


def pitfalls_for_technique(technique: str) -> str:
    """Pitfalls matched from the selected strategy's failure surface."""
    return _render(
        [_BY_ID[pid] for pid in _technique_ids(technique)],
        "RELEVANT CODE PITFALLS (known failure surface of this strategy):",
    )


def _technique_ids(technique: str) -> List[str]:
    name = (technique or "").lower()
    ids: List[str] = []
    for pattern, pitfall_ids in _TECHNIQUE_TRIGGERS:
        if re.search(pattern, name):
            for pid in pitfall_ids:
                if pid not in ids:
                    ids.append(pid)
    return ids[:3]


def all_pitfall_titles() -> List[str]:
    """The structured twelve-entry list (ids + titles), for tests/inspection."""
    return [f"{pid}: {title}" for pid, title, *_ in ALL_PITFALLS]
