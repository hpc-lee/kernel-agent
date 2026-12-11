# CuTe failure patterns

Version-independent symptoms observed while compiling CuTe kernels on the
test hosts.  Each entry is matched against the compiler/runtime text and is
injected into the repair prompt with its cause and fix.

### 1. gemm has no matching overload
- Match: no instance of overloaded function\s+"cute::gemm"
- Cause: gemm received tensors at the wrong partition level (a raw pointer, the whole tensor, or an already-partitioned fragment instead of the per-thread views the TiledMMA expects).
- Fix: Build the TiledMMA, form the per-thread shared-memory views with partition_A/partition_B, size the accumulator with partition_C, then pass those partitioned tensors to CuTe's gemm.
- Evidence: H100 + CUTLASS 3.5.1 / CUDA 12.9, company-side compile log (2026-12-11).

### 2. Class-template atom written as a bare name
- Match: argument list for class template\s+"cute::SM
- Cause: A class-template atom was written without its template arguments; the declaration has no usable default for them.
- Fix: Use the constructible form from the card or header, for example SM90_...<GMMA::Major::K, GMMA::Major::K>{} or Name<>{}; check [header:line].
- Evidence: H100/CUTLASS 3.5.1 run; the same shape is checked by cute_guard's template rule.

### 3. Atom identifier is undefined
- Match: identifier\s+"SM[^"]*"\s+is undefined
- Cause: The atom name is misspelled or belongs to a family the installed headers do not declare.
- Fix: Use an exact name from the runtime card/index; the card's family note lists the families this host actually declares.
- Evidence: H100/CUTLASS 3.5.1 and 4.9 runs (2026-12-11).

### 4. GMMA descriptor on a non-rank-2 tensor
- Match: GMMA Descriptors can only be constructed on rank-2 tensors
- Cause: The shared-memory tensor handed to the GMMA atom has rank other than 2 (often the full stage-major tensor instead of a 2-D slice).
- Fix: Slice the stage first so the atom sees a rank-2 smem tensor; keep the stage dimension outside the MMA operand.
- Evidence: H100/CUTLASS 3.5.1 run; descriptor construction in cute/arch/mma_sm90_gmma.hpp.

### 5. SM120 has no MMA for the requested types
- Match: No MMA matches SM120
- Cause: The SM120 main template has no specialization for the requested operand types; the generic form is not a fallback.
- Fix: Use an SM120 specialization that exists in the installed headers, or keep the mma.sync/PTX path for those types.
- Evidence: CUTLASS 4.9 mma_sm120.hpp; A40 host extraction and real compile (2026-12-11).

### 6. Unknown UMMA format
- Match: Unknown type for UMMAFormat
- Cause: An SM100 UMMA atom was instantiated with an A/B element type the format traits do not recognize.
- Fix: Use a supported element type for that atom (for example tfloat32_t for TF32, half_t or bfloat16_t for F16/BF16) and pass the matching major modes.
- Evidence: CUTLASS 4.9 SM100 UMMA traits; A40 host extraction (2026-12-11).

### 7. Device-only helper called from the host pass
- Match: calling a __device__ function
- Cause: The host pass called a device-only helper (for example partition_fragment_A/make_fragment_A in older CUTLASS) while instantiating the CuTe mainloop.
- Fix: Keep the host pass to the partition_A -> partition_fragment_C -> gemm skeleton; construct device-only fragments inside the kernel, or use a form that is host-callable in the installed version.
- Evidence: CUTLASS 3.5-3.8 host/device mismatch, H100 run (2026-12-11).

### 8. Cascading error-type argument
- Match: argument types are:\s*\(<error-type>\)
- Cause: A cascading diagnostic: an earlier template or type error made this argument <error-type>, so the call has no valid overload.
- Fix: Fix the first error in the report, not this downstream one; recompile after repairing the type or template name.
- Evidence: H100/CUTLASS 3.5.1 nvcc error report (2026-12-11).

### 9. A partitioned tensor is partitioned again
- Match: size<0>\(atensor\)[\s\S]*LayoutA_TV
- Cause: A tensor that was already partitioned is fed to make_fragment_A again; the fragment layout expects the unpartitioned operand shape.
- Fix: Pass the partitioned operand once; do not call make_fragment_A/partition_fragment_A on a view that has already been partitioned.
- Evidence: CUTLASS 3.5.1 host pass, H100 compile log (2026-12-11).

### 10. Async copy read without a barrier
- Match: \bdata race\b|__syncthreads
- Kind: runtime
- Cause: A consumer reads shared memory after an asynchronous copy without waiting on the copy's completion or barrier.
- Fix: Wait on the cp.async/mbarrier completion and synchronize the consumer warps before reading the staged tile; place one barrier per stage, not one after the loop.
- Evidence: Runtime symptom (compute-sanitizer/racecheck); treated as runtime, not as a compile error.
