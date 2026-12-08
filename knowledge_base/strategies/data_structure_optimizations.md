# data_structure_optimizations

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth / memory access efficiency / global memory coalescing

## Principle

Data structures determine memory access patterns, and memory bandwidth is usually the primary
bottleneck of CUDA kernels. Optimizing the data structure can greatly improve memory efficiency:

- **AoS → SoA (Array of Structures → Structure of Arrays)**: with AoS, each thread accesses one field
  of a struct, so the access stride across threads equals the struct size (usually far larger than
  4/8/16 bytes), which fails the coalescing requirement. SoA stores each field in its own array, so
  threads in a warp access contiguous addresses and achieve perfect coalescing.
- **Sparse matrix format conversion (CSR → ELLPACK/CSR5/COO, etc.)**: CSR is inefficient for matrices
  with highly variable row lengths (one thread per row causes load imbalance). ELLPACK pads every row to
  the same length and stores it as a regular 2D array, which suits warp-level parallel access. Hybrid
  formats such as CSR5 keep high throughput even with irregular row lengths.
- **Bucketing**: partition data into multiple buckets by key; each bucket is stored contiguously, which
  reduces random accesses, improves cache locality, and eases later sorting/reduction operations.
- **Bit packing / low-precision storage**: store data in smaller types (e.g., bool → bitmask, float →
  half/int8 quantization), directly reducing memory traffic.
- **Lookup tables (LUT)**: replace expensive transcendental functions with table lookup + interpolation,
  trading space for time. When the function domain is bounded and precision requirements are loose,
  table lookup is faster than `__sinf`, `__expf`, etc.

What these optimizations have in common: they change how data is laid out or represented in memory so
that the hardware memory system (coalescing, caches, bandwidth) is used more effectively.

## Applicable Scenarios

- The kernel is memory-bandwidth-bound (NCU shows high DRAM utilization and low Compute utilization)
- Custom struct arrays (AoS) are used, and each thread reads different fields of the struct
- Sparse matrix computation uses CSR, but row lengths are extremely uneven
- Data types are larger than necessary (e.g., float for bool, int for 8-bit data)
- Transcendental functions over the same domain are computed repeatedly and can be pre-stored in a table
- Irregular memory access patterns with lots of random accesses

## Implementation Notes

1. **Identify the bottleneck data structure**: use NCU's `Memory Workload Analysis`, `gld_throughput`,
   and `gst_throughput` to determine which array is the bandwidth bottleneck. Check how far
   `dram__bytes_read.sum.per_second` is from the peak.
2. **AoS → SoA conversion**:

   ```c
   // AoS (inefficient)
   struct Particle { float x, y, z, vx, vy, vz; };
   Particle particles[N];
   // SoA (efficient)
   float x[N], y[N], z[N], vx[N], vy[N], vz[N];
   ```

   After conversion, when each thread accesses `x[i]`, threads in a warp access contiguous addresses,
   achieving 32-byte/128-byte coalesced accesses.

3. **Sparse matrix format selection**:
   - Most rows have a similar nonzero count → ELLPACK
   - Very different row lengths → CSR (with warp-level row splitting) or CSR5/HYB
   - Extremely sparse and irregular → COO (assign threads per nonzero element)
   - Use a tuned kernel or a sparse library for the chosen format, including the
     format-conversion cost

4. **Bit packing**:
   - bool arrays → `uint32_t` bitmasks (32 bools per word)
   - Quantized data where 8 bits suffice → `int8_t` / `uint8_t`
   - Floats where half precision suffices → `half` / `__nv_bfloat16`
   - Note: packed data must be unpacked before compute; weigh the unpacking cost against the
     bandwidth savings

5. **Lookup table construction**:
   - Use `__constant__` memory for small LUTs (< 64 KB), leveraging the constant cache
   - Use `__restrict__`-marked global memory arrays for large LUTs, relying on the L2 cache
   - Interpolation: nearest neighbor, linear, quadratic (trade-off between precision and cost)

6. **Bucketing**: rearrange the data with a key-value radix sort or a custom bucketing kernel so that
   similar data is stored contiguously.

## Code Example

```cuda
// Example: AoS → SoA optimization for particle updates
// Before: AoS layout; each thread reads one Particle; accesses are not coalesced
struct ParticleAoS { float x, y, z, vx, vy, vz; };
__global__ void update_particles_aos(ParticleAoS* p, int N, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // The stride of p[i].x across consecutive threads is sizeof(ParticleAoS)=24 bytes,
        // so the number of gld requests is 24/4 = 6x that of the SoA layout
        p[i].x += p[i].vx * dt;
        p[i].y += p[i].vy * dt;
        p[i].z += p[i].vz * dt;
    }
}

// After: SoA layout; each field is its own array; accesses fully coalesce
__global__ void update_particles_soa(float* x, float* y, float* z,
                                     const float* vx, const float* vy, const float* vz,
                                     int N, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // The stride of x[i] across consecutive threads is 4 bytes; one 128-byte cache line
        // serves 32 threads
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
    }
}

// Example: lookup table replacing sinf (low-precision scenarios)
__constant__ float sin_lut[1024];  // precomputed sin values over 0~2π

__device__ float sin_lookup(float x) {
    const float inv_2pi = 1024.0f / (2.0f * 3.141592653589793f);
    int idx = (int)(x * inv_2pi) & 1023;  // wrap around to [0, 1023]
    return sin_lut[idx];
}
```

## Caveats

- AoS → SoA changes the code organization and may reduce readability; consider wrapping the SoA pointer
  sets in a struct
- Sparse matrix format conversion itself has overhead; not worth it if the matrix is used only once;
  suitable when the same matrix is computed many times
- Bit packing has precision loss; confirm the error bounds meet the business requirements
- Lookup tables consume memory; LUT size scales linearly with precision, and an overly large table adds
  bandwidth pressure instead
- A constant-memory LUT goes through the constant cache; it is most efficient when all threads read the
  same address (broadcast); divergent indices degrade it to ordinary global memory access
- Bucketing needs extra temporary storage and sorting/scanning overhead; suitable when bucketing
  significantly accelerates the subsequent computation

## Runtime Pitfalls

- **SoA migration leaves one stale field** — part of the code still updates the original AoS struct while the hot kernel reads the SoA arrays, so results are stale with no CUDA error. Fix/check: remove the AoS path entirely or update both under one ownership rule, and add a per-field reference test.
- **ELLPACK padding slots read as real columns** — padded entries at the end of short rows hold uninitialized column indices, so the kernel gathers from arbitrary addresses and can raise `cudaErrorIllegalAddress` (700). Fix/check: initialize padding with a sentinel and skip entries whose column is invalid.
- **Bucket offsets computed in 32-bit arithmetic** — a prefix sum over a large element count overflows and yields negative or wrapped offsets, sending writes before the buffer start with `cudaErrorIllegalAddress` (700) or corrupting neighboring buckets. Fix/check: compute offsets with 64-bit types and validate the total count before scattering.
- **Constant LUT read with divergent indices** — each lane hits a different table entry, the constant cache serializes the requests, and the kernel runs slower than the transcendental it replaced, with no error. Fix/check: use a global-memory LUT through `__ldg` when indices diverge, and keep `__constant__` only when the warp broadcast pattern holds.
- **LUT index truncates negative angles** — `(int)(x * inv_2pi)` truncates toward zero, so any negative input within one period maps to the first cell and returns the value for angle zero instead of the wrapped angle. Fix/check: reduce with `fmodf` or add a full period before scaling, and test negative inputs.
- **Bit-packed negative values unpacked without sign extension** — `int8_t` payloads widened as unsigned produce large positive values, silently corrupting the compute. Fix/check: unpack through the signed type or an explicit cast, and test with negative payloads.

## References

- CUDA C++ Best Practices Guide §10.2 "Device Memory Spaces" (memory spaces and access efficiency)
- CUDA C++ Programming Guide §6.2.2 "Device Memory" and §8.3.2 "Device Memory Accesses" (global memory coalescing)
- CUDA C++ Programming Guide §6.2.4 "Shared Memory" (shared memory bank conflicts and data layout)
- cuSPARSE Documentation (sparse matrix formats: CSR, CSC, COO, ELL, HYB, etc.)
- Thrust Documentation (`sort_by_key`, `copy_if`, and other bucketing/rearrangement primitives)
- Source anchor: CUDA C++ Best Practices Guide §10.2 "Device Memory Spaces". CUTLASS/CuTe implements the corresponding structure in `include/cute/layout.hpp`.
