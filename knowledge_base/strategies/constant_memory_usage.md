# constant_memory_usage

## Overview
- Target architecture: all
- Applicable SM: all
- Bottleneck type: memory latency / broadcast-style read-only access

## Principle

Constant memory is a special read-only memory region on the GPU (up to 64 KB). The data physically
resides in global memory but is read through a dedicated **constant cache**. The constant cache is
designed for **efficient broadcast access**:

- When all threads of a warp read the **same address** of constant memory at the same time, only one
  cache access is needed and the result is broadcast to all 32 threads of the warp — a 32x improvement
  in bandwidth efficiency
- There is one constant cache per SM with very low latency (close to registers), making it suitable for
  kernel parameters, lookup tables, configuration constants, and other data read by all threads
- Constant memory addresses can be resolved at compile time (via `__constant__` variable declarations),
  enabling extra compiler optimizations (constant folding, preloading)

The advantage of constant memory comes entirely from **broadcast behavior within a warp**. If threads
in a warp access different addresses in constant memory, the access degenerates into multiple serialized
requests and can be slower than ordinary global memory.

## Applicable Scenarios

- **Kernel parameters / configuration constants**: all threads read the same parameters (matrix
  dimensions, scale factors, thresholds, etc.) — typical uniform access
- **Small lookup tables (LUT)**: all threads use the same table, and the table size is much smaller
  than 64 KB
- **Coefficients / weights**: convolution kernels, filter coefficients, and other small data shared by
  all threads
- Warp access patterns are **uniform (same address)** or highly convergent
- Small data volume (usually < 16 KB, leaving headroom for other uses)

## Implementation Notes

1. **Declare `__constant__` variables**: declare them at global scope; they are automatically allocated
   in the constant memory space. The size is fixed at compile time and cannot exceed 64 KB.
2. **Initialize on the host**: use `cudaMemcpyToSymbol` to copy data from the host to constant memory.
   This must complete before the kernel launches.
3. **Access directly in the kernel**: access it like an ordinary global variable; the compiler
   automatically uses the constant cache path.
4. **Dynamic constants**: to change constant values at runtime, call `cudaMemcpyToSymbol` again
   (this introduces synchronization overhead between kernels; avoid frequent updates).
5. **Multiple constant sets**: declare multiple `__constant__` arrays for different configurations,
   or dynamically update the same symbol with `cudaMemcpyToSymbol`.

## Code Example

```cuda
// Example 1: store the convolution kernel in constant memory (shared by all threads)
#include <cuda_runtime.h>

#define MAX_KERNEL_SIZE 15

// Declare constant memory variables (size fixed at compile time)
__constant__ float c_conv_kernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];
__constant__ int c_kernel_radius;

// Host side: copy the convolution kernel to constant memory
void setup_constant_memory(const float* h_kernel, int radius) {
    cudaMemcpyToSymbol(c_conv_kernel, h_kernel,
                       (2 * radius + 1) * (2 * radius + 1) * sizeof(float));
    cudaMemcpyToSymbol(c_kernel_radius, &radius, sizeof(int));
}

__global__ void convolve_const(float* out, const float* in,
                               int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    // Read the kernel radius (all threads in the warp read the same address → broadcast)
    int r = c_kernel_radius;
    float sum = 0.0f;

    // Kernel coefficients are read from constant memory — each convolution window position
    // corresponds to the same kernel coefficient address.
    // Threads in a warp have different x/y, but the kernel address for each (dy, dx) is the same
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            int iy = min(max(y + dy, 0), height - 1);
            int ix = min(max(x + dx, 0), width - 1);
            // Constant memory access: all threads in the warp read the same address
            // of c_conv_kernel[...] simultaneously
            float k = c_conv_kernel[(dy + r) * (2 * r + 1) + (dx + r)];
            sum += in[iy * width + ix] * k;
        }
    }
    out[y * width + x] = sum;
}

// Example 2: __constant__ vs ordinary kernel parameters
// Method A: passed as kernel parameters (occupies registers; one copy per thread)
__global__ void kernel_with_params(float scale, float bias, float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) data[idx] = data[idx] * scale + bias;
}

// Method B: placed in constant memory (goes through the constant cache, broadcast access)
__constant__ float c_scale;
__constant__ float c_bias;

__global__ void kernel_with_const(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) data[idx] = data[idx] * c_scale + c_bias;
}
// For a few parameters (e.g., 2 floats) the two methods differ little;
// for structs, arrays, and other larger uniform data, constant memory has a clear advantage
```

## Caveats

- **Size limit (64 KB)**: the total constant memory is only 64 KB. Do not put large lookup tables here;
  use texture memory or `__ldg()` on global memory instead.
- **Fast only when broadcast, slow when divergent**: the constant cache's efficiency relies entirely on
  uniform access within a warp. If threads access different addresses (e.g., each thread looks up a
  different table entry), it degenerates into 32 serialized accesses and can be slower than ordinary
  global memory.
- **Read-only**: constant memory can only be read from the device side. To modify it, use
  `cudaMemcpyToSymbol` from the host.
- **`cudaMemcpyToSymbol` overhead**: modifying constant memory involves device synchronization; do not
  call it frequently in a loop. If it must be updated every frame, consider ordinary global memory +
  `__ldg()` instead.
- **Comparison with `__restrict__` + `__ldg`**:
  - Uniform access, small data: constant memory is better (broadcast + low latency)
  - Non-uniform read-only access, large data: `__ldg()` is better
- **Compiler optimizations**: nvcc may automatically promote read-only kernel parameters to constant
  accesses. But declaring `__constant__` explicitly guarantees the constant cache path.
- **Multi-GPU note**: constant memory is per-device; on multi-GPU systems each GPU must be set up separately.

## Runtime Pitfalls

- **Symbol copy fails or targets the wrong variable** — cudaMemcpyToSymbol with a mismatched name/type (different translation unit, mangled name) returns cudaErrorInvalidSymbol (13), and the kernel then reads zeros from constant memory. Fix/check: check the return code, reference the symbol directly instead of by string, and initialize per device.
- **Copy exceeds the constant space** — copying a large LUT into a __constant__ symbol fails with cudaErrorInvalidValue (1) (or overflows the symbol), leaving lookups reading uninitialized coefficients. Fix/check: bound the copy with sizeof(c_symbol) and move large tables to global memory + __ldg.
- **Divergent constant reads** — indexing a __constant__ array by threadIdx or per-thread data turns the broadcast into serialized constant-cache requests (no error, only a slowdown). Fix/check: keep constant accesses warp-uniform; use global/read-only cache for per-thread lookups.
- **Symbol updated while in use** — calling cudaMemcpyToSymbol while kernels on other streams still read the constant delivers a mix of old and new values, making output nondeterministic. Fix/check: update constants only between phases with explicit stream/device synchronization, or use the Async variant on an ordered stream.
- **Second GPU left uninitialized** — constant memory is per-device, so running the same kernel on another GPU without repeating the symbol copy silently uses zeros. Fix/check: run the setup once per device after cudaSetDevice.
- **Type/size mismatch in the copy** — copying float bytes into an int/struct __constant__ symbol compiles but leaves misread values; there is no runtime type check. Fix/check: copy sizeof(destination symbol) bytes and assert the host element type matches.

## References

- CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses" (Constant Memory)
- CUDA C++ Best Practices Guide §10.2.6 "Constant Memory"
- CUDA Runtime API: `cudaMemcpyToSymbol`, `cudaGetSymbolAddress`
- Source anchor: CUDA C++ Programming Guide §8.3.2 "Device Memory Accesses".
