# data_layout_transformation

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory bandwidth (bandwidth wasted when the access pattern does not match the data layout)

## Principle

Efficient global memory access on GPUs depends on threads in a warp accessing contiguous, aligned
addresses (memory coalescing). When the storage layout of the data does not match the kernel's access
pattern, memory efficiency is extremely low even if the algorithm itself is correct.

Common layout-access mismatches:
- **AoS vs SoA**: with AoS (Array of Structures), accesses to a single field are non-contiguous across
  a warp — the stride equals the struct size; with SoA (Structure of Arrays), each field is stored
  contiguously in its own array, so single-field accesses coalesce perfectly
- **Row-major vs column-major**: a matrix stored row-major but accessed column-major (or vice versa)
  gives a warp stride equal to the row length — coalescing is nearly impossible
- **Tensor formats**: NCHW vs NHWC in deep learning; the HWIO layout of convolution kernels suits
  different operators differently
- **Transposed weights**: in matrix multiplication, choose a transposed or non-transposed layout based
  on the access direction of A/B (e.g., whether the GEMM API expects row-major or column-major operands)

Data layout transformation rearranges the storage order of the data before (or during) kernel
execution so that the access pattern on the hot path matches the storage layout, achieving the best
coalescing efficiency and bandwidth utilization.

## Applicable Scenarios

- The kernel's memory access pattern does not match the data layout, resulting in low coalescing ratios
- AoS layout but the kernel processes field by field (e.g., point clouds, particle systems)
- Matrices accessed column-wise (transposed access)
- In deep learning, operators access tensor dimensions in an order different from the storage order
- Multi-field data where each kernel only uses one or two fields
- The algorithm is already tuned for compute efficiency, but NCU shows low sector utilization

## Implementation Notes

1. **Analyze the access pattern**: determine the most frequent memory access direction on the hot path
   (which dimension corresponds to consecutive threads in a warp)
2. **Choose the layout**: make the contiguous access direction correspond to the contiguously stored
   dimension of the data
3. **AoS → SoA conversion**:
   - Convert `struct Particle { float x, y, z; }; Particle arr[N]`
     to `float x[N], y[N], z[N]`
   - Advantages: single-field access coalesces perfectly; fields can be loaded selectively
   - Disadvantages: cross-field operations need multiple addressing operations; less intuitive than AoS
4. **Matrix transpose**:
   - Transpose the matrix in advance so the hot path accesses rows
   - Alternatively, swap loops/index order at the algorithm level to avoid a physical transpose
5. **Tensor format selection**:
   - NCHW: channels contiguous, suitable for channel-wise operations
   - NHWC: pixels/spatial dimensions contiguous, well suited for convolution inputs — it is the default
     in one framework's default (other frameworks may default to NCHW)
   - Choose the format that matches the access pattern of the dominant operators
6. **Hybrid layout**: for very large structs, keep hot fields in SoA form and cold fields in AoS form
7. **Evaluate the conversion cost**: layout conversion itself needs extra memory and compute; make sure
   the benefit outweighs the conversion cost (usually worth it only when the kernel is called many times)

## Code Example

```cuda
// ========== AoS layout (inefficient) ==========
struct PointAoS {
    float x, y, z;
};
__global__ void scale_x_aoS(PointAoS* points, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Address difference within a warp = sizeof(PointAoS) = 12 bytes; not coalesced
    if (i < n) points[i].x *= s;
}

// ========== SoA layout (efficient) ==========
struct PointsSoA {
    float* x;
    float* y;
    float* z;
};
__global__ void scale_x_soa(PointsSoA points, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Addresses are contiguous within a warp; perfectly coalesced
    if (i < n) points.x[i] *= s;
}

// ========== Matrix transpose layout optimization ==========
// Before: C = A * B, where B is stored column-major and accesses do not coalesce
// After: transpose B to B^T in advance (row-major); the kernel accesses rows
__global__ void matmul_with_Bt(float* C, const float* A, const float* Bt,
                               int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // Note: A[row, k] and Bt[col, k] are both row-major accesses; perfectly coalesced
    float sum = 0.0f;
    if (row < M && col < N) {
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * Bt[col * K + k];
        }
        C[row * N + col] = sum;
    }
}

// ========== NCHW → NHWC conversion (host side) ==========
// NCHW: [N, C, H, W] → NHWC: [N, H, W, C]
// After conversion, the innermost dimension of spatial operations (e.g., convolution)
// is a contiguous block of pixels
void convert_nchw_to_nhwc(float* out, const float* in,
                          int N, int C, int H, int W) {
    for (int n = 0; n < N; n++)
    for (int h = 0; h < H; h++)
    for (int w = 0; w < W; w++)
    for (int c = 0; c < C; c++) {
        out[((n * H + h) * W + w) * C + c] =
            in[((n * C + c) * H + h) * W + w];
    }
}
```

## Caveats

- **Conversion cost**: layout conversion needs extra memory bandwidth and compute. If the kernel runs
  only once, the conversion overhead may exceed the benefit; do a cost-benefit analysis
- **API compatibility**: changing the data layout may affect upstream/downstream interfaces; agree on
  the convention with all parties
- **Partial conversion**: only hot fields need conversion, not all the data
- **Relation to tiling**: layout optimization solves the global-memory coalescing problem; tiling solves
  the data-reuse problem. The two are usually combined.
- **Transpose vs algorithm adjustment**: sometimes no physical transpose is needed — just adjust the
  loop order or index computation so the access direction matches the storage direction (loop
  interchange). Prefer the algorithm-level adjustment.
- **Multi-dimensional array layouts**: layout optimization for 3D/4D arrays is more complex; find the
  dimension that corresponds to the innermost loop and place it in the most contiguous storage position
- **Packed vs padded**: alignment padding affects the stride and therefore coalescing efficiency;
  consider alignment requirements when designing the layout
- **Format evolution**: deep learning frameworks commonly expose options such as
  `channels_last` to switch layouts; use them directly

## Runtime Pitfalls

- **Producer and consumer disagree on layout** — after converting one side to SoA or NHWC, a path still indexes the old AoS or NCHW stride; the kernel runs cleanly and writes plausible but wrong values. Fix/check: pass one stride/layout descriptor to producer and consumer and compare every element against a reference on a small shape.
- **Transpose grid does not cover a non-square matrix** — using one dimension for both grid extents without ceil-division and bounds checks leaves the last tile reading and writing past the allocation, raising `cudaErrorIllegalAddress` (700). Fix/check: size the grid with ceil-division on both dimensions and predicate the store, or use a tiled transpose that handles the remainder.
- **In-place transpose of a non-square array** — swapping elements in the same buffer overwrites values that other threads have not read yet, producing a silently corrupted matrix or an out-of-range index. Fix/check: transpose into a separate destination, or use a tiled in-place algorithm with the required synchronization.
- **Padded pitch not carried into the consumer** — the producer allocates padded rows but the consumer still computes `row * cols`, so reads drift into the wrong row and eventually past the allocation with `cudaErrorIllegalAddress` (700). Fix/check: store the pitch alongside the pointer and use it in every index computation.
- **Conversion cost paid on every call** — converting the layout on each invocation moves the bandwidth cost onto the hot path, so the tuned kernel is slower than the original with no error. Fix/check: convert once and reuse the buffer, or fuse the conversion into the producer, and benchmark the end-to-end path rather than the consumer alone.
- **Vectorized load after a partial layout change** — a `float4` access into a field array aligned only to `float` raises `cudaErrorMisalignedAddress` (716). Fix/check: align each field array and each row to the vector width, and fall back to scalar loads where alignment cannot be guaranteed.

## References

- CUDA C++ Best Practices Guide §10 "Memory Optimizations"
- NVIDIA Developer Blog: "CUDA Pro Tip: Optimized Filtering with Warp-Affine GPU"
- "Programming Massively Parallel Processors" §5.4 "Memory Coalescing"
- cuDNN Developer Guide: Tensor Formats and Performance
- PyTorch Documentation: `torch.channels_last` memory format
- Source anchor: CUDA C++ Best Practices Guide §10 "Memory Optimizations". CUTLASS/CuTe implements the corresponding structure in `include/cute/layout.hpp`.
