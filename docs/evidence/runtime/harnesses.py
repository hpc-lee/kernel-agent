"""Per-document drivers for the runtime Code Example checks.

Key format: ``"strategy:<name>"`` or ``"combination:<name>"``.  The value is
the body appended after the verbatim example; it must define ``int main()``.
Only documents whose example actually executes on sm_86 get an entry.
"""
from __future__ import annotations

HARNESSES: dict[str, str] = {}

HARNESSES["strategy:block_reduction_pattern"] = r'''
int main() {
    const int N = 1 << 20, block = 1024, grid = 32;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 7) - 3);

    float *d_in = nullptr, *d_out = nullptr, *d_out2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, grid * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    reduction_kernel<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_out[32];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, grid * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int tid = 0; tid < block; ++tid)
            for (int i = b * block + tid; i < N; i += grid * block)
                ref += h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[b]));
    }
    report_maxdiff("block_reduction_1024", maxdiff, 0.5);

    // The same template must also work when the launch uses fewer threads.
    const int block2 = 256;
    reduction_kernel<<<grid, block2>>>(d_out2, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out2, grid * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int tid = 0; tid < block2; ++tid)
            for (int i = b * block2 + tid; i < N; i += grid * block2)
                ref += h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[b]));
    }
    report_maxdiff("block_reduction_256", maxdiff, 0.5);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_out2); std::free(h_in);
    return finish_check();
}
'''

HARNESSES["strategy:atomic_optimization"] = r'''
int main() {
    const int N = 1 << 16, bins = 256, block = 256, grid = 64;
    float* h_data = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_data[i] = (float)((i * 37) % bins);

    float* d_hist = nullptr;
    float* d_data = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, bins * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_hist, 0, bins * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice));

    histogram_kernel<<<grid, block>>>(d_hist, d_data, N, 0.0f, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_hist[256];
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, bins * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int b = 0; b < bins; ++b) {
        int ref = 0;
        for (int i = 0; i < N; ++i)
            if ((int)h_data[i] == b) ++ref;
        maxdiff = std::fmax(maxdiff, std::fabs((double)ref - (double)h_hist[b]));
    }
    report_maxdiff("atomic_histogram", maxdiff, 0.0);

    // Out-of-range values: the warp must stay converged, and the invalid
    // lanes must contribute nothing.
    for (int i = 0; i < N; ++i) h_data[i] = (float)((i * 37) % 40 - 10);
    CUDA_CHECK(cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, bins * sizeof(float)));
    histogram_kernel<<<grid, block>>>(d_hist, d_data, N, 0.0f, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, bins * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int b = 0; b < bins; ++b) {
        int ref = 0;
        for (int i = 0; i < N; ++i)
            if ((int)h_data[i] == b) ++ref;
        maxdiff = std::fmax(maxdiff, std::fabs((double)ref - (double)h_hist[b]));
    }
    report_maxdiff("atomic_histogram_oob", maxdiff, 0.0);
    cudaFree(d_hist); cudaFree(d_data); std::free(h_data);
    return finish_check();
}
'''

HARNESSES["strategy:vectorized_memory_access"] = r'''
int main() {
    const int n = 1000, block = 256, grid = 4;
    const float alpha = 2.5f;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = 0.5f * (float)i - 3.0f;

    float *d_in = nullptr, *d_scalar = nullptr, *d_vec = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scalar, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vec, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    scale_kernel<<<grid, block>>>(d_scalar, d_in, alpha, n);
    scale_vectorized<<<grid, block>>>(d_vec, d_in, alpha, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h_scalar = (float*)std::malloc(n * sizeof(float));
    float* h_vec = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_scalar, d_scalar, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vec, d_vec, n * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = alpha * h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_scalar[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_vec[i]));
    }
    report_maxdiff("vectorized_scale", maxdiff, 1e-5);
    cudaFree(d_in); cudaFree(d_scalar); cudaFree(d_vec);
    std::free(h_in); std::free(h_scalar); std::free(h_vec);
    return finish_check();
}
'''

HARNESSES["strategy:stream_compaction"] = r'''
int main() {
    const int n = 1000, block = 256, grid = 4;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 7) % 11 - 5);

    float *d_in = nullptr, *d_out = nullptr;
    int* d_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));

    compact_positive<<<grid, block>>>(d_in, d_out, d_count, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_count = 0;
    CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

    int ref_count = 0;
    for (int i = 0; i < n; ++i) ref_count += h_in[i] > 0.0f;
    if (h_count != ref_count) g_fail = 1;
    std::printf("count: got=%d ref=%d %s\n", h_count, ref_count,
                h_count == ref_count ? "OK" : "BAD");

    double maxdiff = 0.0;
    if (h_count == ref_count) {
        int compared = 0;
        int* used = (int*)std::calloc(n, sizeof(int));
        for (int i = 0; i < h_count; ++i) {
            int found = 0;
            for (int j = 0; j < n; ++j) {
                if (!used[j] && h_in[j] > 0.0f && h_out[i] == h_in[j]) {
                    used[j] = 1; found = 1; break;
                }
            }
            if (!found) maxdiff = 1e30;
            ++compared;
        }
        std::free(used);
        std::printf("compared=%d\n", compared);
    }
    report_maxdiff("stream_compaction", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_count);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:double_buffering"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 13) % 17 - 8) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 11) % 19 - 9) * 0.125f;

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(32, 32);
    dim3 grid(N / 32, M / 32);
    gemm_double_buffer<<<grid, block>>>(dC, dA, dB, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("double_buffered_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:async_pipeline_sync_reduction"] = r'''
int main() {
    const int num_tiles = 4;
    const int n = num_tiles * TILE;
    const int block = 256;
    const int consumers = block - PRODUCERS;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i % 17) - 8);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, consumers * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    pipelined_sum<<<1, block>>>(d_in, d_out, num_tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float* h_out = (float*)std::malloc(consumers * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, consumers * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int t = 0; t < consumers; ++t) {
        double ref = 0.0;
        for (int tile = 0; tile < num_tiles; ++tile)
            for (int i = t; i < TILE; i += consumers)
                ref += h_in[tile * TILE + i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[t]));
    }
    report_maxdiff("pipelined_sum", maxdiff, 1e-4);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:mma_sync_instructions"] = r'''
int main() {
    const int M = 16, N = 8, K = 32;
    half* hA = (half*)std::malloc(M * K * sizeof(half));
    half* hB = (half*)std::malloc(N * K * sizeof(half));
    for (int i = 0; i < M * K; ++i) hA[i] = __float2half((float)((i * 5) % 7 - 3));
    for (int i = 0; i < N * K; ++i) hB[i] = __float2half((float)((i * 3) % 5 - 2));

    half *dA = nullptr, *dB = nullptr;
    float* dD = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dB, N * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dD, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, N * K * sizeof(half), cudaMemcpyHostToDevice));

    mma_m16n8k16<<<1, 32>>>(dA, dB, dD, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float* hD = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hD, dD, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += (double)__half2float(hA[m * K + k]) *
                       (double)__half2float(hB[n * K + k]);
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hD[m * N + n]));
        }
    report_maxdiff("mma_m16n8k16", maxdiff, 0.0);
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
    std::free(hA); std::free(hB); std::free(hD);
    return finish_check();
}
'''

HARNESSES["strategy:algorithmic_optimization"] = r'''
int main() {
    const int n = 11, k = 3;  // odd output length exercises the scalar tail
    float hx[11] = {0.5f, -1.0f, 2.0f, 0.25f, -0.75f,
                    1.5f, -2.5f, 0.0f, 3.0f, -0.5f, 1.25f};
    float hw[3] = {0.25f, -0.5f, 0.75f};

    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dw, k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, (n - k + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw, k * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dy, 0, (n - k + 1) * sizeof(float)));

    conv1d_f2k3<<<1, 32>>>(dx, dw, dy, n, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float hy[9];
    CUDA_CHECK(cudaMemcpy(hy, dy, (n - k + 1) * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n - k + 1; ++i) {
        double ref = 0.0;
        for (int j = 0; j < k; ++j) ref += (double)hx[i + j] * hw[j];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hy[i]));
    }
    report_maxdiff("winograd_f2k3", maxdiff, 1e-6);
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    return finish_check();
}
'''

HARNESSES["strategy:warp_reduction_pattern"] = r'''
int main() {
    const int N = 1 << 16, block = 256, grid = 8;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 5) - 2);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    block_sum_reduction<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_out[8];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, grid * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int tid = 0; tid < block; ++tid)
            for (int i = b * block + tid; i < N; i += grid * block)
                ref += h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[b]));
    }
    report_maxdiff("warp_block_reduction", maxdiff, 0.5);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in);
    return finish_check();
}
'''

HARNESSES["combination:two_stage_reduction"] = r'''
int main() {
    const int N = 1 << 16, block = 256, grid = 8;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 9) - 4);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    block_reduce_two_stage<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_out[8];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, grid * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int tid = 0; tid < block; ++tid)
            for (int i = b * block + tid; i < N; i += grid * block)
                ref += h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[b]));
    }
    report_maxdiff("two_stage_reduction", maxdiff, 0.5);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in);
    return finish_check();
}
'''

HARNESSES["strategy:broadcast_optimization"] = r'''
__global__ void harness_shared_broadcast(float* out) {
    __shared__ float smem[64];
    const int t = threadIdx.x;
    for (int i = t; i < 64; i += 32) smem[i] = (float)i;
    __syncwarp();
    out[t] = shared_broadcast(smem, 5, 7);
}

int main() {
    const int N = 1000;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 3) - 1);

    float *d_in = nullptr, *d_sum = nullptr, *d_bcast = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bcast, 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    block_reduce_no_conflict<<<1, 256>>>(d_sum, d_in, N);
    harness_shared_broadcast<<<1, 32>>>(d_bcast);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_sum = 0.0f, h_bcast[32];
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bcast, d_bcast, 32 * sizeof(float), cudaMemcpyDeviceToHost));

    double ref = 0.0;
    for (int i = 0; i < N; ++i) ref += h_in[i];
    report_maxdiff("block_sum", std::fabs(ref - (double)h_sum), 0.5);
    double bcast_diff = 0.0;
    for (int i = 0; i < 32; ++i)
        bcast_diff = std::fmax(bcast_diff, std::fabs(h_bcast[i] - 5.0f));
    report_maxdiff("shared_broadcast", bcast_diff, 0.0);
    cudaFree(d_in); cudaFree(d_sum); cudaFree(d_bcast); std::free(h_in);
    return finish_check();
}
'''

HARNESSES["strategy:warp_level_primitives"] = r'''
__global__ void harness_warp_scan(int* out, const int* in) {
    out[threadIdx.x] = warp_scan_exclusive(in[threadIdx.x]);
}

__global__ void harness_compact(int* out, const int* in) {
    const int lane = threadIdx.x & 31;
    bool pred = (in[lane] % 3) == 0;
    out[lane] = compact_index_in_warp(pred);
}

int main() {
    const int N = 4096, block = 256, grid = 4;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 11) - 5);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    block_reduce_sum<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_out[4];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, grid * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int tid = 0; tid < block; ++tid)
            for (int i = b * block + tid; i < N; i += grid * block)
                ref += h_in[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[b]));
    }
    report_maxdiff("block_reduce_sum", maxdiff, 0.5);

    int h_seed[32], h_scan[32], h_compact[32];
    for (int i = 0; i < 32; ++i) h_seed[i] = i + 1;
    int *d_seed = nullptr, *d_scan = nullptr, *d_compact = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seed, 32 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scan, 32 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_compact, 32 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_seed, h_seed, 32 * sizeof(int), cudaMemcpyHostToDevice));
    harness_warp_scan<<<1, 32>>>(d_scan, d_seed);
    harness_compact<<<1, 32>>>(d_compact, d_seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_scan, d_scan, 32 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_compact, d_compact, 32 * sizeof(int), cudaMemcpyDeviceToHost));

    double scan_diff = 0.0, compact_diff = 0.0;
    int rank = 0;
    for (int lane = 0; lane < 32; ++lane) {
        int ref_scan = lane * (lane + 1) / 2;
        scan_diff = std::fmax(scan_diff, std::fabs((double)ref_scan - h_scan[lane]));
        int ref_compact = ((h_seed[lane] % 3) == 0) ? rank : -1;
        compact_diff = std::fmax(compact_diff,
                                 std::fabs((double)ref_compact - h_compact[lane]));
        if ((h_seed[lane] % 3) == 0) ++rank;
    }
    report_maxdiff("warp_scan", scan_diff, 0.0);
    report_maxdiff("compact_index", compact_diff, 0.0);

    const int E = 1024;
    float* h_edata = (float*)std::malloc(E * sizeof(float));
    for (int i = 0; i < E; ++i) h_edata[i] = (float)(i % 7);
    float* d_edata = nullptr;
    CUDA_CHECK(cudaMalloc(&d_edata, E * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_edata, h_edata, E * sizeof(float), cudaMemcpyHostToDevice));
    early_exit_kernel<<<4, 256>>>(d_edata, E, 1000.0f);
    early_exit_kernel<<<4, 256>>>(d_edata, E, 0.5f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("early_exit: launched OK\n");

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_seed); cudaFree(d_scan);
    cudaFree(d_compact); cudaFree(d_edata);
    std::free(h_in); std::free(h_edata);
    return finish_check();
}
'''

HARNESSES["strategy:warp_level_synchronization"] = r'''
__global__ void harness_reduce_block(float* out, const float* in, int N) {
    float v = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) v += in[i];
    float r = reduce_block(v);
    if (threadIdx.x == 0) out[0] = r;
}

__global__ void harness_reduce_warp(float* out, const float* in) {
    float r = reduce_warp(in[threadIdx.x]);
    if (threadIdx.x == 0) out[0] = r;
}

__global__ void harness_reduce_cg(float* out, const float* in) {
    out[threadIdx.x] = reduce_warp_cg(in[threadIdx.x]);
}

int main() {
    const int N = 1000, block = 256;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i % 9) - 4);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    harness_reduce_block<<<1, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    double ref = 0.0;
    for (int i = 0; i < N; ++i) ref += h_in[i];
    report_maxdiff("reduce_block", std::fabs(ref - (double)h_sum), 0.5);

    float h32[32];
    for (int i = 0; i < 32; ++i) h32[i] = (float)(i + 1);
    float *d32 = nullptr, *d32out = nullptr, *d32cg = nullptr;
    CUDA_CHECK(cudaMalloc(&d32, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d32out, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d32cg, 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d32, h32, 32 * sizeof(float), cudaMemcpyHostToDevice));
    harness_reduce_warp<<<1, 32>>>(d32out, d32);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h32sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h32sum, d32out, sizeof(float), cudaMemcpyDeviceToHost));
    report_maxdiff("reduce_warp", std::fabs(528.0 - (double)h32sum), 0.0);

    harness_reduce_cg<<<1, 32>>>(d32cg, d32);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float hcg[32];
    CUDA_CHECK(cudaMemcpy(hcg, d32cg, 32 * sizeof(float), cudaMemcpyDeviceToHost));
    double cg_diff = 0.0;
    for (int i = 0; i < 32; ++i)
        cg_diff = std::fmax(cg_diff, std::fabs(hcg[i] - 528.0f));
    report_maxdiff("reduce_warp_cg", cg_diff, 0.0);

    const int E = 256;
    float* h_e = (float*)std::malloc(E * sizeof(float));
    for (int i = 0; i < E; ++i) h_e[i] = (float)(i % 13);
    float* d_e = nullptr;
    CUDA_CHECK(cudaMalloc(&d_e, E * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_e, h_e, E * sizeof(float), cudaMemcpyHostToDevice));
    warp_sync_example<<<1, 256, E * sizeof(float)>>>(d_e, E);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_eout[256];
    CUDA_CHECK(cudaMemcpy(h_eout, d_e, E * sizeof(float), cudaMemcpyDeviceToHost));
    double ws_diff = 0.0;
    for (int i = 0; i < E; ++i) {
        int warp = i / 32, lane = i % 32;
        double refv = h_e[warp * 32 + (31 - lane)];
        ws_diff = std::fmax(ws_diff, std::fabs(refv - (double)h_eout[i]));
    }
    report_maxdiff("warp_sync_example", ws_diff, 0.0);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d32); cudaFree(d32out);
    cudaFree(d32cg); cudaFree(d_e);
    std::free(h_in); std::free(h_e);
    return finish_check();
}
'''

HARNESSES["strategy:reduce_synchronization_frequency"] = r'''
int main() {
    const int M = 16, N = 16, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 7) % 13 - 6) * 0.25f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 5) % 17 - 8) * 0.25f;

    float *dA = nullptr, *dB = nullptr, *dC1 = nullptr, *dC2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC1, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC2, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));

    gemm_tiled_ktile<16><<<1, NT>>>(dA, dB, dC1, N, K);
    gemm_tiled_ktile<64><<<1, NT>>>(dA, dB, dC2, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float* hC1 = (float*)std::malloc(M * N * sizeof(float));
    float* hC2 = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC1, dC1, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hC2, dC2, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC1[r * N + c]));
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC2[r * N + c]));
        }
    report_maxdiff("ktile16_vs_ktile64", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC1); cudaFree(dC2);
    std::free(hA); std::free(hB); std::free(hC1); std::free(hC2);
    return finish_check();
}
'''

HARNESSES["combination:contiguous_tensor_reduction"] = r'''
int main() {
    const int outer = 8, inner = 1024, block = 256;
    float* h_src = (float*)std::malloc(outer * inner * sizeof(float));
    for (int i = 0; i < outer * inner; ++i)
        h_src[i] = (float)((i % 7) - 3);

    float *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, outer * inner * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst, outer * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, outer * inner * sizeof(float),
                          cudaMemcpyHostToDevice));

    dim3 grid(1, outer, 1);
    dim3 blk(block, 1, 1);
    reduce_contiguous<<<grid, blk>>>(d_src, d_dst, inner, outer);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_dst[8];
    CUDA_CHECK(cudaMemcpy(h_dst, d_dst, outer * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int o = 0; o < outer; ++o) {
        double ref = 0.0;
        for (int i = 0; i < inner; ++i) ref += h_src[o * inner + i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_dst[o]));
    }
    report_maxdiff("contiguous_reduction", maxdiff, 0.5);
    cudaFree(d_src); cudaFree(d_dst); std::free(h_src);
    return finish_check();
}
'''

HARNESSES["combination:fence_light_sync"] = r'''
int main() {
    const int n = 2048, grid = 8, block = 256;
    float* h_out = (float*)std::malloc(n * sizeof(float));
    float* h_flag = (float*)std::malloc(grid * sizeof(float));
    for (int i = 0; i < n; ++i) h_out[i] = 0.0f;
    for (int i = 0; i < grid; ++i) h_flag[i] = 0.0f;

    float *d_out = nullptr, *d_flag = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flag, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_out, h_out, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flag, h_flag, grid * sizeof(float), cudaMemcpyHostToDevice));

    publish_each<<<grid, block>>>(d_out, d_flag, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_flag, d_flag, grid * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) diff = std::fmax(diff, std::fabs(h_out[i] - 1.0f));
    for (int i = 0; i < grid; ++i) diff = std::fmax(diff, std::fabs(h_flag[i] - 1.0f));
    report_maxdiff("publish_each", diff, 0.0);

    CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_flag, 0, grid * sizeof(float)));
    publish_tile<<<grid, block>>>(d_out, d_flag, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_flag, d_flag, grid * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i) diff = std::fmax(diff, std::fabs(h_out[i] - 1.0f));
    for (int i = 0; i < grid; ++i) diff = std::fmax(diff, std::fabs(h_flag[i] - 1.0f));
    report_maxdiff("publish_tile", diff, 0.0);

    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i % 7) - 3);
    float *d_in = nullptr, *d_warp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_warp, grid * (block / 32) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    warp_handoff<<<grid, block>>>(d_warp, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_warp[64];
    CUDA_CHECK(cudaMemcpy(h_warp, d_warp, grid * (block / 32) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int b = 0; b < grid; ++b)
        for (int w = 0; w < block / 32; ++w) {
            double ref = 0.0;
            for (int l = 0; l < 32; ++l) ref += h_in[b * block + w * 32 + l];
            diff = std::fmax(diff, std::fabs(ref - (double)h_warp[b * (block / 32) + w]));
        }
    report_maxdiff("warp_handoff", diff, 0.5);

    cudaFree(d_out); cudaFree(d_flag); cudaFree(d_in); cudaFree(d_warp);
    std::free(h_out); std::free(h_flag); std::free(h_in);
    return finish_check();
}
'''

HARNESSES["combination:instruction_footprint_trim"] = r'''
int main() {
    const int n = 4096, block = 256, grid = 16;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    float* h_out1 = (float*)std::malloc(n * sizeof(float));
    float* h_out2 = (float*)std::malloc(n * sizeof(float));
    int* h_idx = (int*)std::malloc(n * sizeof(int));
    float h_coeff[256];
    for (int i = 0; i < n; ++i) {
        h_in[i] = 0.25f * (float)(i % 17) - 1.0f;
        h_idx[i] = (i * 13) % 256;
    }
    for (int i = 0; i < 256; ++i) h_coeff[i] = (float)(i % 7) * 0.5f;

    float *d_in = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    int* d_idx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx, n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_coeff, h_coeff, sizeof(h_coeff)));

    trimmed_pass<<<grid, block>>>(d_out1, d_in, d_idx, n);
    trimmed_grid_stride<<<grid, block>>>(d_out2, d_in, d_idx, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out1, d_out1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out2, d_out2, n * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = (double)h_in[i] * h_in[i] + 1.0;
        ref *= h_coeff[h_idx[i] & 255];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out1[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out2[i]));
    }
    report_maxdiff("trimmed_pass", maxdiff, 1e-4);
    cudaFree(d_in); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_idx);
    std::free(h_in); std::free(h_out1); std::free(h_out2); std::free(h_idx);
    return finish_check();
}
'''

HARNESSES["combination:divergence_instruction_balance"] = r'''
int main() {
    const int n4 = 1000, block = 256, grid = 4;
    float* h_in = (float*)std::malloc(n4 * 4 * sizeof(float));
    for (int i = 0; i < n4 * 4; ++i) h_in[i] = (float)(i % 19) - 9.0f;

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n4 * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n4 * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n4 * 4 * sizeof(float), cudaMemcpyHostToDevice));

    relu4<<<grid, block>>>((const float4*)d_in, (float4*)d_out, n4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n4 * 4 * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n4 * 4 * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n4 * 4; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(std::fmax(h_in[i], 0.0f) - h_out[i]));
    report_maxdiff("relu4", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["combination:occupancy_codesign"] = r'''
int main() {
    const int n = 1000, block = 256, grid = 4;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)(i % 23) * 0.5f - 2.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    const size_t bytes = block * sizeof(float);
    occupancy_kernel<<<grid, block, bytes>>>(d_out, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_in[i] - h_out[i]));
    report_maxdiff("occupancy_kernel", maxdiff, 1e-6);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["combination:spill_free_kernel"] = r'''
int main() {
    const int n = 4096, block = 256, grid = 16, shift = 2;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 7) % 23 - 11);
    float *d_in = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    spilled_window<<<grid, block>>>(d_out1, d_in, n, shift);
    spill_free_window<<<grid, block>>>(d_out2, d_in, n, shift);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out1 = (float*)std::malloc(n * sizeof(float));
    float* h_out2 = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out1, d_out1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out2, d_out2, n * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        int sel = (i >> shift) & 15;
        double ref = h_in[(i + sel) % n];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out1[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out2[i]));
    }
    report_maxdiff("spill_free_window", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out1); cudaFree(d_out2);
    std::free(h_in); std::free(h_out1); std::free(h_out2);
    return finish_check();
}
'''

HARNESSES["combination:latency_chain_break"] = r'''
int main() {
    const int N = 1 << 16, block = 256, grid = 8;
    const int threads = block * grid;
    float* h_a = (float*)std::malloc(N * sizeof(float));
    float* h_b = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        h_a[i] = (float)((i * 3) % 11 - 5);
        h_b[i] = (float)((i * 7) % 13 - 6);
    }
    float *d_a = nullptr, *d_b = nullptr, *d1 = nullptr, *d2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d1, threads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d2, threads * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));

    dot_serial<<<grid, block>>>(d1, d_a, d_b, N);
    dot_four_way<<<grid, block>>>(d2, d_a, d_b, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h1 = (float*)std::malloc(threads * sizeof(float));
    float* h2 = (float*)std::malloc(threads * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h1, d1, threads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h2, d2, threads * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int t = 0; t < threads; ++t) {
        double ref = 0.0;
        for (int i = t; i < N; i += threads) ref += (double)h_a[i] * h_b[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h1[t]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h2[t]));
    }
    report_maxdiff("latency_chain", maxdiff, 0.5);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d1); cudaFree(d2);
    std::free(h_a); std::free(h_b); std::free(h1); std::free(h2);
    return finish_check();
}
'''

HARNESSES["strategy:bank_conflict_padding"] = r'''
int main() {
    const int N = 64;
    float* h_in = (float*)std::malloc(N * N * sizeof(float));
    for (int i = 0; i < N * N; ++i) h_in[i] = (float)(i % 97) * 0.25f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(32, 32);
    dim3 grid(N / 32, N / 32);
    transpose_padded<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            maxdiff = std::fmax(maxdiff,
                                std::fabs((double)h_in[c * N + r] - h_out[r * N + c]));
    report_maxdiff("transpose_padded", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:access_pattern_swizzling"] = r'''
int main() {
    const int N = 64;
    float* h_in = (float*)std::malloc(N * N * sizeof(float));
    for (int i = 0; i < N * N; ++i) h_in[i] = (float)(i % 89) * 0.5f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(32, 32);
    dim3 grid(N / 32, N / 32);
    transpose_swizzled<<<grid, block>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            maxdiff = std::fmax(maxdiff,
                                std::fabs((double)h_in[c * N + r] - h_out[r * N + c]));
    report_maxdiff("transpose_swizzled", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:cache_aware_algorithms"] = r'''
int main() {
    const int R = 128, C = 64;
    float* h_a = (float*)std::malloc(R * C * sizeof(float));
    for (int i = 0; i < R * C; ++i) h_a[i] = 0.0f;
    float* d_a = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, R * C * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, R * C * sizeof(float), cudaMemcpyHostToDevice));

    bad_traversal<<<1, R>>>(d_a, R, C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_a, d_a, R * C * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < R * C; ++i) diff = std::fmax(diff, std::fabs(h_a[i] - 1.0f));
    report_maxdiff("bad_traversal", diff, 0.0);

    CUDA_CHECK(cudaMemset(d_a, 0, R * C * sizeof(float)));
    good_traversal<<<1, C>>>(d_a, R, C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_a, d_a, R * C * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < R * C; ++i) diff = std::fmax(diff, std::fabs(h_a[i] - 1.0f));
    report_maxdiff("good_traversal", diff, 0.0);

    const int n = 1000;
    float* h_b = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_b[i] = (float)(i % 7) * 0.25f;
    float *d_b = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    float *d_a1 = nullptr, *d_a2 = nullptr, *d_c1 = nullptr, *d_c2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a2, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c2, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice));
    two_loops<<<4, 256>>>(d_a1, d_b, d_c1, n);
    fused_loop<<<4, 256>>>(d_a2, d_b, d_c2, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_a1 = (float*)std::malloc(n * sizeof(float));
    float* h_a2 = (float*)std::malloc(n * sizeof(float));
    float* h_c1 = (float*)std::malloc(n * sizeof(float));
    float* h_c2 = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_a1, d_a1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_a2, d_a2, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c1, d_c1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c2, d_c2, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(h_a1[i] - 2.0f * h_b[i]));
        diff = std::fmax(diff, std::fabs(h_a2[i] - 2.0f * h_b[i]));
        diff = std::fmax(diff, std::fabs(h_c1[i] - (h_b[i] + 1.0f)));
        diff = std::fmax(diff, std::fabs(h_c2[i] - (h_b[i] + 1.0f)));
    }
    report_maxdiff("loop_fusion", diff, 0.0);

    const int N = 64;
    float* h_in = (float*)std::malloc(N * N * sizeof(float));
    for (int i = 0; i < N * N; ++i) h_in[i] = (float)(i % 31);
    float *d_in = nullptr, *d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * N * sizeof(float), cudaMemcpyHostToDevice));
    dim3 tb(32, 32);
    dim3 tg(N / 32, N / 32);
    transpose_tiled<<<tg, tb>>>(d_tr, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_tr = (float*)std::malloc(N * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_tr, d_tr, N * N * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            diff = std::fmax(diff, std::fabs((double)h_in[c * N + r] - h_tr[r * N + c]));
    report_maxdiff("transpose_tiled", diff, 0.0);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out1); cudaFree(d_out2);
    cudaFree(d_a1); cudaFree(d_a2); cudaFree(d_c1); cudaFree(d_c2);
    cudaFree(d_in); cudaFree(d_tr);
    std::free(h_a); std::free(h_b); std::free(h_a1); std::free(h_a2);
    std::free(h_c1); std::free(h_c2); std::free(h_in); std::free(h_tr);
    return finish_check();
}
'''

HARNESSES["strategy:data_layout_transformation"] = r'''
int main() {
    const int n = 1000;
    PointAoS* h_pts = (PointAoS*)std::malloc(n * sizeof(PointAoS));
    for (int i = 0; i < n; ++i) h_pts[i] = PointAoS{(float)i, (float)(i + 1), (float)(i + 2)};
    PointAoS* d_pts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pts, n * sizeof(PointAoS)));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts, n * sizeof(PointAoS), cudaMemcpyHostToDevice));
    scale_x_aoS<<<4, 256>>>(d_pts, 2.0f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_pts, d_pts, n * sizeof(PointAoS), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(h_pts[i].x - 2.0f * (float)i));
        diff = std::fmax(diff, std::fabs(h_pts[i].y - (float)(i + 1)));
        diff = std::fmax(diff, std::fabs(h_pts[i].z - (float)(i + 2)));
    }
    report_maxdiff("scale_x_aos", diff, 0.0);

    float *hx = (float*)std::malloc(n * sizeof(float));
    float *hy = (float*)std::malloc(n * sizeof(float));
    float *hz = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) { hx[i] = (float)i; hy[i] = (float)(i + 1); hz[i] = (float)(i + 2); }
    float *dx = nullptr, *dy = nullptr, *dz = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dz, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dz, hz, n * sizeof(float), cudaMemcpyHostToDevice));
    PointsSoA soa{dx, dy, dz};
    scale_x_soa<<<4, 256>>>(soa, 2.0f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hx, dx, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(hx[i] - 2.0f * (float)i));
    report_maxdiff("scale_x_soa", diff, 0.0);

    const int M = 16, N = 16, K = 16;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    float* hBt = (float*)std::malloc(N * K * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 3) % 7 - 3);
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 5) % 11 - 5);
    for (int k = 0; k < K; ++k)
        for (int col = 0; col < N; ++col)
            hBt[col * K + k] = hB[k * N + col];
    float *dA = nullptr, *dBt = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dBt, N * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBt, hBt, N * K * sizeof(float), cudaMemcpyHostToDevice));
    dim3 blk(16, 16);
    matmul_with_Bt<<<dim3(1, 1), blk>>>(dC, dA, dBt, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            diff = std::fmax(diff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("matmul_with_Bt", diff, 0.0);

    const int NN = 2, CC = 3, HH = 4, WW = 5;
    float* h_nchw = (float*)std::malloc(NN * CC * HH * WW * sizeof(float));
    for (int i = 0; i < NN * CC * HH * WW; ++i) h_nchw[i] = (float)i;
    float* h_nhwc = (float*)std::malloc(NN * CC * HH * WW * sizeof(float));
    convert_nchw_to_nhwc(h_nhwc, h_nchw, NN, CC, HH, WW);
    diff = 0.0;
    for (int n = 0; n < NN; ++n)
        for (int h = 0; h < HH; ++h)
            for (int w = 0; w < WW; ++w)
                for (int c = 0; c < CC; ++c) {
                    double ref = h_nchw[((n * CC + c) * HH + h) * WW + w];
                    diff = std::fmax(diff, std::fabs(ref - h_nhwc[((n * HH + h) * WW + w) * CC + c]));
                }
    report_maxdiff("nchw_to_nhwc", diff, 0.0);

    cudaFree(d_pts); cudaFree(dx); cudaFree(dy); cudaFree(dz);
    cudaFree(dA); cudaFree(dBt); cudaFree(dC);
    std::free(h_pts); std::free(hx); std::free(hy); std::free(hz);
    std::free(hA); std::free(hB); std::free(hBt); std::free(hC);
    std::free(h_nchw); std::free(h_nhwc);
    return finish_check();
}
'''

HARNESSES["strategy:data_structure_optimizations"] = r'''
__global__ void harness_sin_lookup(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sin_lookup(in[i]);
}

int main() {
    const int n = 1000;
    const float dt = 0.5f;
    ParticleAoS* h_aos = (ParticleAoS*)std::malloc(n * sizeof(ParticleAoS));
    float *hx = (float*)std::malloc(n * sizeof(float));
    float *hy = (float*)std::malloc(n * sizeof(float));
    float *hz = (float*)std::malloc(n * sizeof(float));
    float *hvx = (float*)std::malloc(n * sizeof(float));
    float *hvy = (float*)std::malloc(n * sizeof(float));
    float *hvz = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        h_aos[i] = ParticleAoS{(float)i, (float)(i + 1), (float)(i + 2),
                               (float)(i % 5), (float)(i % 7), (float)(i % 11)};
        hx[i] = (float)i; hy[i] = (float)(i + 1); hz[i] = (float)(i + 2);
        hvx[i] = (float)(i % 5); hvy[i] = (float)(i % 7); hvz[i] = (float)(i % 11);
    }
    ParticleAoS* d_aos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_aos, n * sizeof(ParticleAoS)));
    CUDA_CHECK(cudaMemcpy(d_aos, h_aos, n * sizeof(ParticleAoS), cudaMemcpyHostToDevice));
    update_particles_aos<<<4, 256>>>(d_aos, n, dt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_aos, d_aos, n * sizeof(ParticleAoS), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(h_aos[i].x - (hx[i] + hvx[i] * dt)));
        diff = std::fmax(diff, std::fabs(h_aos[i].y - (hy[i] + hvy[i] * dt)));
        diff = std::fmax(diff, std::fabs(h_aos[i].z - (hz[i] + hvz[i] * dt)));
    }
    report_maxdiff("update_particles_aos", diff, 0.0);

    float *dx = nullptr, *dy = nullptr, *dz = nullptr;
    float *dvx = nullptr, *dvy = nullptr, *dvz = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dz, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dvx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dvy, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dvz, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dz, hz, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvx, hvx, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvy, hvy, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvz, hvz, n * sizeof(float), cudaMemcpyHostToDevice));
    update_particles_soa<<<4, 256>>>(dx, dy, dz, dvx, dvy, dvz, n, dt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hx, dx, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hz, dz, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(hx[i] - ((float)i + hvx[i] * dt)));
        diff = std::fmax(diff, std::fabs(hy[i] - ((float)(i + 1) + hvy[i] * dt)));
        diff = std::fmax(diff, std::fabs(hz[i] - ((float)(i + 2) + hvz[i] * dt)));
    }
    report_maxdiff("update_particles_soa", diff, 0.0);

    float h_lut[1024];
    for (int i = 0; i < 1024; ++i)
        h_lut[i] = std::sin(2.0 * 3.141592653589793 * i / 1024.0);
    CUDA_CHECK(cudaMemcpyToSymbol(sin_lut, h_lut, sizeof(h_lut)));
    const int NS = 32;
    float h_sx[NS], h_so[NS];
    for (int i = 0; i < NS; ++i) h_sx[i] = 0.1f + 3.0f * i / NS;
    float *d_sx = nullptr, *d_so = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sx, NS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_so, NS * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_sx, h_sx, NS * sizeof(float), cudaMemcpyHostToDevice));
    harness_sin_lookup<<<1, 32>>>(d_so, d_sx, NS);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_so, d_so, NS * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    const float inv_2pi = 1024.0f / (2.0f * 3.141592653589793f);
    for (int i = 0; i < NS; ++i) {
        int idx = (int)(h_sx[i] * inv_2pi) & 1023;
        diff = std::fmax(diff, std::fabs(h_so[i] - h_lut[idx]));
    }
    report_maxdiff("sin_lookup", diff, 0.0);

    cudaFree(d_aos); cudaFree(dx); cudaFree(dy); cudaFree(dz);
    cudaFree(dvx); cudaFree(dvy); cudaFree(dvz);
    cudaFree(d_sx); cudaFree(d_so);
    std::free(h_aos); std::free(hx); std::free(hy); std::free(hz);
    std::free(hvx); std::free(hvy); std::free(hvz);
    return finish_check();
}
'''

HARNESSES["strategy:data_compression"] = r'''
int main() {
    const int rows = 64, cols = 64, nnz = rows * 3;
    int* h_row = (int*)std::malloc((rows + 1) * sizeof(int));
    int* h_col = (int*)std::malloc(nnz * sizeof(int));
    float* h_val = (float*)std::malloc(nnz * sizeof(float));
    float* h_x = (float*)std::malloc(cols * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        h_row[r] = 3 * r;
        h_col[3 * r + 0] = (r + 1) % cols;
        h_col[3 * r + 1] = (r + 7) % cols;
        h_col[3 * r + 2] = (r + 13) % cols;
        h_val[3 * r + 0] = 1.0f + (float)(r % 5);
        h_val[3 * r + 1] = 0.5f * (float)(r % 7);
        h_val[3 * r + 2] = -0.25f * (float)(r % 3);
    }
    h_row[rows] = nnz;
    for (int c = 0; c < cols; ++c) h_x[c] = 0.5f * (float)c - 4.0f;

    int *d_row = nullptr, *d_col = nullptr;
    float *d_val = nullptr, *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row, (rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_val, nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_row, h_row, (rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, h_col, nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val, nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, cols * sizeof(float), cudaMemcpyHostToDevice));

    csr_spmv<<<(rows + 7) / 8, 256>>>(d_val, d_col, d_row, d_x, d_y, rows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_y = (float*)std::malloc(rows * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_y, d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int r = 0; r < rows; ++r) {
        double ref = 0.0;
        for (int k = h_row[r]; k < h_row[r + 1]; ++k)
            ref += (double)h_val[k] * h_x[h_col[k]];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_y[r]));
    }
    report_maxdiff("csr_spmv", maxdiff, 1e-5);
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);
    std::free(h_row); std::free(h_col); std::free(h_val); std::free(h_x); std::free(h_y);
    return finish_check();
}
'''

HARNESSES["strategy:compression_techniques"] = r'''
int main() {
    const int n4 = 256, n2 = 512;
    float* h_in = (float*)std::malloc(n4 * 4 * sizeof(float));
    float* h_out = (float*)std::malloc(n2 * 2 * sizeof(float));
    for (int i = 0; i < n4 * 4; ++i) h_in[i] = (float)(i % 29) * 0.25f - 3.0f;

    float4* d_in = nullptr;
    half2* d_h = nullptr;
    float2* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n4 * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_h, 2 * n4 * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&d_out, n2 * sizeof(float2)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n4 * 4 * sizeof(float), cudaMemcpyHostToDevice));

    quantize_fp16<<<1, 256>>>(d_in, d_h, n4);
    scale_fp16<<<2, 256>>>(d_h, d_out, n2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n2 * 2 * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n4; ++i) {
        float2 lo = __half22float2(__floats2half2_rn(h_in[4 * i + 0], h_in[4 * i + 1]));
        float2 hi = __half22float2(__floats2half2_rn(h_in[4 * i + 2], h_in[4 * i + 3]));
        maxdiff = std::fmax(maxdiff, std::fabs((lo.x * 2.0f + 1.0f) - h_out[4 * i + 0]));
        maxdiff = std::fmax(maxdiff, std::fabs((lo.y * 2.0f + 1.0f) - h_out[4 * i + 1]));
        maxdiff = std::fmax(maxdiff, std::fabs((hi.x * 2.0f + 1.0f) - h_out[4 * i + 2]));
        maxdiff = std::fmax(maxdiff, std::fabs((hi.y * 2.0f + 1.0f) - h_out[4 * i + 3]));
    }
    report_maxdiff("fp16_compression", maxdiff, 1e-5);
    cudaFree(d_in); cudaFree(d_h); cudaFree(d_out);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:temporal_locality_optimization"] = r'''
int main() {
    const int n = 1000;
    float *h_b = (float*)std::malloc(n * sizeof(float));
    float *h_c = (float*)std::malloc(n * sizeof(float));
    float *h_a = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        h_a[i] = (float)(i % 13) * 0.5f;
        h_b[i] = (float)(i % 7) * 0.25f;
        h_c[i] = (float)(i % 5) - 2.0f;
    }
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    float *d_o1 = nullptr, *d_o2 = nullptr, *d_o1b = nullptr, *d_o2b = nullptr;
    float *d_f1 = nullptr, *d_f2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o2, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o1b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o2b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f2, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, n * sizeof(float), cudaMemcpyHostToDevice));

    two_loops_bad<<<4, 256>>>(d_o1, d_o2, d_a, d_b, d_c, n);
    two_loops_bad_2<<<4, 256>>>(d_o1b, d_o2b, d_a, d_c, n);
    fused_loop_good<<<4, 256>>>(d_f1, d_f2, d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_o1 = (float*)std::malloc(n * sizeof(float));
    float* h_o2 = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_o1, d_o1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o2, d_o2b, n * sizeof(float), cudaMemcpyDeviceToHost));
    float* h_f1 = (float*)std::malloc(n * sizeof(float));
    float* h_f2 = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_f1, d_f1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_f2, d_f2, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(h_o1[i] - h_a[i] * h_b[i]));
        diff = std::fmax(diff, std::fabs(h_o2[i] - (h_a[i] + h_c[i])));
        diff = std::fmax(diff, std::fabs(h_f1[i] - h_a[i] * h_b[i]));
        diff = std::fmax(diff, std::fabs(h_f2[i] - (h_a[i] + h_c[i])));
    }
    report_maxdiff("temporal_loop_fusion", diff, 1e-6);

    const int N = 256;
    float* h_data = (float*)std::malloc((size_t)N * N * sizeof(float));
    float* h_w = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N * N; ++i) h_data[i] = (float)(i % 17) * 0.125f;
    for (int i = 0; i < N; ++i) h_w[i] = (float)(i % 9) - 4.0f;
    float *d_data = nullptr, *d_w = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_data, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s1, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s2, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, (size_t)N * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, N * sizeof(float), cudaMemcpyHostToDevice));
    no_temp_locality<<<1, N>>>(d_s1, d_data, d_w, N);
    with_temp_locality<<<1, N>>>(d_s2, d_data, d_w, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_s1 = (float*)std::malloc(N * sizeof(float));
    float* h_s2 = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_s1, d_s1, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2, d_s2, N * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int r = 0; r < N; ++r) {
        double ref = 0.0;
        for (int i = 0; i < N; ++i) ref += (double)h_data[r * N + i] * h_w[i];
        diff = std::fmax(diff, std::fabs(ref - (double)h_s1[r]));
        diff = std::fmax(diff, std::fabs(ref - (double)h_s2[r]));
    }
    report_maxdiff("weight_register_cache", diff, 1e-3);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); cudaFree(d_o1); cudaFree(d_o2);
    cudaFree(d_o1b); cudaFree(d_o2b); cudaFree(d_f1); cudaFree(d_f2);
    cudaFree(d_data); cudaFree(d_w); cudaFree(d_s1); cudaFree(d_s2);
    std::free(h_b); std::free(h_c); std::free(h_a); std::free(h_o1); std::free(h_o2);
    std::free(h_f1); std::free(h_f2); std::free(h_data); std::free(h_w);
    std::free(h_s1); std::free(h_s2);
    return finish_check();
}
'''

HARNESSES["strategy:workload_restructuring"] = r'''
__global__ void harness_sum_col(float* out, const float* m, int M, int N) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = sum_column_major(m, M, N);
}
__global__ void harness_sum_row(float* out, const float* m, int M, int N) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = sum_row_major(m, M, N);
}

int main() {
    const int N = 1000;
    const float dt = 0.25f;
    ParticleAoS* h_aos = (ParticleAoS*)std::malloc(N * sizeof(ParticleAoS));
    for (int i = 0; i < N; ++i)
        h_aos[i] = ParticleAoS{(float)i, (float)(i + 1), (float)(i + 2),
                               (float)(i % 5), (float)(i % 7), 2.0f * (float)(i % 3),
                               1.0f + (float)(i % 4)};
    ParticleAoS* d_aos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_aos, N * sizeof(ParticleAoS)));
    CUDA_CHECK(cudaMemcpy(d_aos, h_aos, N * sizeof(ParticleAoS), cudaMemcpyHostToDevice));
    aos_kernel<<<4, 256>>>(d_aos, N, dt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_aos, d_aos, N * sizeof(ParticleAoS), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < N; ++i) {
        diff = std::fmax(diff, std::fabs(h_aos[i].x - ((float)i + (float)(i % 5) * dt)));
        diff = std::fmax(diff, std::fabs(h_aos[i].y - ((float)(i + 1) + (float)(i % 7) * dt)));
    }
    report_maxdiff("aos_kernel", diff, 0.0);

    float *hx = (float*)std::malloc(N * sizeof(float));
    float *hy = (float*)std::malloc(N * sizeof(float));
    float *hz = (float*)std::malloc(N * sizeof(float));
    float *hvx = (float*)std::malloc(N * sizeof(float));
    float *hvy = (float*)std::malloc(N * sizeof(float));
    float *hvz = (float*)std::malloc(N * sizeof(float));
    float *hmass = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        hx[i] = (float)i; hy[i] = (float)(i + 1); hz[i] = (float)(i + 2);
        hvx[i] = (float)(i % 5); hvy[i] = (float)(i % 7);
        hvz[i] = 2.0f * (float)(i % 3); hmass[i] = 1.0f + (float)(i % 4);
    }
    ParticlesSoA soa{hx, hy, hz, hvx, hvy, hvz, hmass};
    CUDA_CHECK(cudaMalloc(&soa.x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.z, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.vx, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.vy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.vz, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&soa.mass, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(soa.x, hx, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.y, hy, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.z, hz, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.vx, hvx, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.vy, hvy, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.vz, hvz, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(soa.mass, hmass, N * sizeof(float), cudaMemcpyHostToDevice));
    soa_kernel<<<4, 256>>>(soa, N, dt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hx, soa.x, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy, soa.y, N * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < N; ++i) {
        diff = std::fmax(diff, std::fabs(hx[i] - ((float)i + hvx[i] * dt)));
        diff = std::fmax(diff, std::fabs(hy[i] - ((float)(i + 1) + hvy[i] * dt)));
    }
    report_maxdiff("soa_kernel", diff, 0.0);

    const int M = 64, NN = 64;
    float* h_in = (float*)std::malloc(M * NN * sizeof(float));
    for (int i = 0; i < M * NN; ++i) h_in[i] = (float)(i % 37);
    float *d_in = nullptr, *d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, M * NN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr, M * NN * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, M * NN * sizeof(float), cudaMemcpyHostToDevice));
    dim3 block(32, 32);
    dim3 grid(NN / 32, M / 32);
    transpose_shared<<<grid, block>>>(d_tr, d_in, M, NN);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_tr = (float*)std::malloc(M * NN * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_tr, d_tr, M * NN * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < NN; ++c)
            diff = std::fmax(diff, std::fabs((double)h_in[c * NN + r] - h_tr[r * NN + c]));
    report_maxdiff("transpose_shared", diff, 0.0);

    const int K = 16;
    float* h_m = (float*)std::malloc(K * K * sizeof(float));
    for (int i = 0; i < K * K; ++i) h_m[i] = (float)((i * 3) % 11 - 5);
    float *d_m = nullptr, *d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_m, K * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_m, h_m, K * K * sizeof(float), cudaMemcpyHostToDevice));
    harness_sum_col<<<1, 1>>>(d_s, d_m, K, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_col_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_col_sum, d_s, sizeof(float), cudaMemcpyDeviceToHost));
    harness_sum_row<<<1, 1>>>(d_s, d_m, K, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_row_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_row_sum, d_s, sizeof(float), cudaMemcpyDeviceToHost));
    double ref = 0.0;
    for (int i = 0; i < K * K; ++i) ref += h_m[i];
    report_maxdiff("sum_column_major", std::fabs(ref - (double)h_col_sum), 1e-4);
    report_maxdiff("sum_row_major", std::fabs(ref - (double)h_row_sum), 1e-4);

    cudaFree(d_aos); cudaFree(soa.x); cudaFree(soa.y); cudaFree(soa.z);
    cudaFree(soa.vx); cudaFree(soa.vy); cudaFree(soa.vz); cudaFree(soa.mass);
    cudaFree(d_in); cudaFree(d_tr); cudaFree(d_m); cudaFree(d_s);
    std::free(h_aos); std::free(hx); std::free(hy); std::free(hz);
    std::free(hvx); std::free(hvy); std::free(hvz); std::free(hmass);
    std::free(h_in); std::free(h_tr); std::free(h_m);
    return finish_check();
}
'''

HARNESSES["strategy:thread_coarsening"] = r'''
int main() {
    const int N = 1 << 16;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)((i * 7) % 23 - 11);
    float *d_in = nullptr, *d_o = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_o, 0xff, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_c, 0xff, N * sizeof(float)));

    stencil_original<<<(N + 255) / 256, 256>>>(d_o, d_in, N);
    launch_stencil(d_c, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_o = (float*)std::malloc(N * sizeof(float));
    float* h_c = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_o, d_o, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 1; i < N - 1; ++i) {
        double ref = ((double)h_in[i - 1] + h_in[i] + h_in[i + 1]) / 3.0;
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_o[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_c[i]));
    }
    report_maxdiff("stencil_coarsening", maxdiff, 1e-6);
    cudaFree(d_in); cudaFree(d_o); cudaFree(d_c);
    std::free(h_in); std::free(h_o); std::free(h_c);
    return finish_check();
}
'''

HARNESSES["strategy:prefetching_strategies"] = r'''
int main() {
    const int N = 1000;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)(i % 19) - 9.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    prefetch_demo<<<4, 256>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_in[i] + 1.0 - h_out[i]));
    report_maxdiff("prefetch_demo", maxdiff, 0.0);

    const int M = 256, NN = 256;
    float* h_A = (float*)std::malloc(M * NN * sizeof(float));
    float* h_x = (float*)std::malloc(NN * sizeof(float));
    for (int i = 0; i < M * NN; ++i) h_A[i] = (float)((i * 5) % 13 - 6) * 0.25f;
    for (int i = 0; i < NN; ++i) h_x[i] = (float)(i % 7) - 3.0f;
    float *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, M * NN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, NN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, M * NN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, NN * sizeof(float), cudaMemcpyHostToDevice));
    tiled_prefetch<<<M / 128, 128>>>(d_y, d_A, d_x, NN);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_y = (float*)std::malloc(M * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_y, d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int r = 0; r < M; ++r) {
        double ref = 0.0;
        for (int k = 0; k < NN; ++k) ref += (double)h_A[r * NN + k] * h_x[k];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_y[r]));
    }
    report_maxdiff("tiled_prefetch", maxdiff, 1e-3);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    std::free(h_in); std::free(h_out); std::free(h_A); std::free(h_x); std::free(h_y);
    return finish_check();
}
'''

HARNESSES["strategy:memory_layout_permutation"] = r'''
int main() {
    const int n = 1000;
    Particle* h_p = (Particle*)std::malloc(n * sizeof(Particle));
    for (int i = 0; i < n; ++i)
        h_p[i] = Particle{(float)i, (float)(i + 1), (float)(i + 2), (float)(i + 3)};
    Particle* d_p = nullptr;
    float *dx = nullptr, *dy = nullptr, *dz = nullptr, *dw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(Particle)));
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dz, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dw, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_p, h_p, n * sizeof(Particle), cudaMemcpyHostToDevice));
    aos_to_soa<<<4, 256>>>(d_p, dx, dy, dz, dw, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float *hx = (float*)std::malloc(n * sizeof(float));
    float *hy = (float*)std::malloc(n * sizeof(float));
    float *hz = (float*)std::malloc(n * sizeof(float));
    float *hw = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hx, dx, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hz, dz, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw, dw, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        maxdiff = std::fmax(maxdiff, std::fabs(hx[i] - (float)i));
        maxdiff = std::fmax(maxdiff, std::fabs(hy[i] - (float)(i + 1)));
        maxdiff = std::fmax(maxdiff, std::fabs(hz[i] - (float)(i + 2)));
        maxdiff = std::fmax(maxdiff, std::fabs(hw[i] - (float)(i + 3)));
    }
    report_maxdiff("aos_to_soa", maxdiff, 0.0);

    Particle* d_p2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p2, n * sizeof(Particle)));
    soa_to_aos<<<4, 256>>>(dx, dy, dz, dw, d_p2, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    Particle* h_p2 = (Particle*)std::malloc(n * sizeof(Particle));
    CUDA_CHECK(cudaMemcpy(h_p2, d_p2, n * sizeof(Particle), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        maxdiff = std::fmax(maxdiff, std::fabs(h_p2[i].x - (float)i));
        maxdiff = std::fmax(maxdiff, std::fabs(h_p2[i].y - (float)(i + 1)));
        maxdiff = std::fmax(maxdiff, std::fabs(h_p2[i].z - (float)(i + 2)));
        maxdiff = std::fmax(maxdiff, std::fabs(h_p2[i].w - (float)(i + 3)));
    }
    report_maxdiff("soa_to_aos", maxdiff, 0.0);

    const int rows = 64, cols = 64;
    float* h_src = (float*)std::malloc(rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; ++i) h_src[i] = (float)(i % 41);
    float *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst, rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, rows * cols * sizeof(float),
                          cudaMemcpyHostToDevice));
    dim3 block(32, 32);
    dim3 grid(cols / 32, rows / 32);
    transpose_tiled<<<grid, block>>>(d_src, d_dst, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_dst = (float*)std::malloc(rows * cols * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_dst, d_dst, rows * cols * sizeof(float),
                          cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            maxdiff = std::fmax(maxdiff,
                                std::fabs((double)h_src[c * cols + r] -
                                          h_dst[c * rows + r]));
    report_maxdiff("transpose_tiled_column_major", maxdiff, 0.0);

    cudaFree(d_p); cudaFree(dx); cudaFree(dy); cudaFree(dz); cudaFree(dw);
    cudaFree(d_p2); cudaFree(d_src); cudaFree(d_dst);
    std::free(h_p); std::free(hx); std::free(hy); std::free(hz); std::free(hw);
    std::free(h_p2); std::free(h_src); std::free(h_dst);
    return finish_check();
}
'''

HARNESSES["strategy:shared_memory_reuse"] = r'''
int main() {
    const int n = 1024, block = 256, grid = 4;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 7) % 17 - 8);
    float *d_in = nullptr, *d_out = nullptr, *d_sums = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sums, grid * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    transform_then_reduce<<<grid, block, block * sizeof(float)>>>(
        d_in, d_out, d_sums, n, 2.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    float h_sums[4];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sums, d_sums, grid * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_in[i] - h_out[i]));
    report_maxdiff("transform_stage", maxdiff, 0.0);
    maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double ref = 0.0;
        for (int i = 0; i < block; ++i) ref += 2.0 * h_in[b * block + i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_sums[b]));
    }
    report_maxdiff("reused_smem_reduction", maxdiff, 1e-4);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_sums);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:cp_async_pipelining"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 13) % 17 - 8) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 11) % 19 - 9) * 0.125f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 grid(N / BN, M / BM);
    gemm_cp_async_pipeline<<<grid, NT>>>(dA, dB, dC, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("cp_async_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:multi_stage_software_pipeline"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 7) % 23 - 11) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 5) % 29 - 14) * 0.125f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    dim3 grid(N / BN, M / BM);
    gemm_multistage_pipeline<<<grid, NT>>>(dA, dB, dC, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("multistage_pipeline_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:memory_compute_overlap"] = r'''
int main() {
    const int n = 8192;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i % 37) - 18) * 0.25f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    const int n_tiles = n / TILE;
    const int grid = (n_tiles + TILES_PER_BLOCK - 1) / TILES_PER_BLOCK;
    overlap_transform<<<grid, THREADS>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(h_in[i] * h_in[i] + 1.0 - h_out[i]));
    report_maxdiff("overlap_transform", maxdiff, 1e-4);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["combination:cache_blocking_prefetch"] = r'''
int main() {
    const int n = 2048, tiles_per_block = 8, block = 256;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 5) % 31 - 15) * 0.125f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    stencil_blocked<<<1, block>>>(d_in, d_out, n, tiles_per_block);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = 0.0;
        for (int k = -HALO; k <= HALO; ++k) {
            int j = i + k;
            ref += (j >= 0 && j < n) ? h_in[j] : 0.0;
        }
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[i]));
    }
    report_maxdiff("blocked_stencil", maxdiff, 1e-6);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:register_blocking"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 3) % 13 - 6) * 0.25f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 7) % 17 - 8) * 0.25f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    dim3 block(TILE_N / TN, TILE_M / TM);
    dim3 grid(N / TILE_N, M / TILE_M);
    gemm_regblock<<<grid, block>>>(dC, dA, dB, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("register_blocking_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:hierarchical_tiling"] = r'''
int main() {
    const int M = 128, N = 128, K = 128;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 3) % 11 - 5) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 5) % 13 - 6) * 0.125f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    hierarchical_gemm<<<dim3(N / BN, M / BM), 256>>>(dC, dA, dB, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("hierarchical_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:shared_memory_tiling"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 7) % 19 - 9) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 3) % 17 - 8) * 0.125f;
    float *dA = nullptr, *dB = nullptr, *dC1 = nullptr, *dC2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC1, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC2, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    matmul_tiled<<<dim3(N / TILE_SIZE, M / TILE_SIZE), dim3(TILE_SIZE, TILE_SIZE)>>>(
        dC1, dA, dB, M, N, K);
    matmul_naive<<<dim3(N / 16, M / 16), dim3(16, 16)>>>(dC2, dA, dB, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC1 = (float*)std::malloc(M * N * sizeof(float));
    float* hC2 = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC1, dC1, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hC2, dC2, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC1[r * N + c]));
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC2[r * N + c]));
        }
    report_maxdiff("smem_tiled_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC1); cudaFree(dC2);
    std::free(hA); std::free(hB); std::free(hC1); std::free(hC2);
    return finish_check();
}
'''

HARNESSES["strategy:dynamic_shared_memory"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 9) % 23 - 11) * 0.125f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 7) % 29 - 14) * 0.125f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    launch_tiled_matmul(dC, dA, dB, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("dynamic_smem_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:fused_operations"] = r'''
int main() {
    const int N = 1000;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)(i % 31) * 0.25f - 3.0f;
    float *d_in = nullptr, *d_t1 = nullptr, *d_t2 = nullptr, *d_out = nullptr;
    float *d_fused = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t1, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t2, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fused, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    scale_kernel<<<4, 256>>>(d_t1, d_in, 2.0f, N);
    bias_kernel<<<4, 256>>>(d_t2, d_t1, 0.5f, N);
    relu_kernel<<<4, 256>>>(d_out, d_t2, N);
    fused_scale_bias_relu<<<4, 256>>>(d_fused, d_in, 2.0f, 0.5f, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * sizeof(float));
    float* h_fused = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fused, d_fused, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i) {
        double ref = std::fmax(h_in[i] * 2.0f + 0.5f, 0.0f);
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_fused[i]));
    }
    report_maxdiff("elementwise_fusion", maxdiff, 0.0);

    const int LN = 1000, BLOCK = 256;
    float* h_x = (float*)std::malloc(LN * sizeof(float));
    float* h_g = (float*)std::malloc(LN * sizeof(float));
    float* h_b = (float*)std::malloc(LN * sizeof(float));
    for (int i = 0; i < LN; ++i) {
        h_x[i] = 0.5f * (float)(i % 17) - 2.0f;
        h_g[i] = 1.0f + 0.01f * (float)(i % 5);
        h_b[i] = 0.1f * (float)(i % 3);
    }
    float *d_x = nullptr, *d_g = nullptr, *d_b = nullptr, *d_ln = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, LN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, LN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, LN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ln, LN * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, LN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g, LN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, LN * sizeof(float), cudaMemcpyHostToDevice));
    fused_layernorm<BLOCK><<<1, BLOCK>>>(d_ln, d_x, d_g, d_b, LN, 1e-5f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_ln = (float*)std::malloc(LN * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_ln, d_ln, LN * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0.0, sum_sq = 0.0;
    for (int i = 0; i < LN; ++i) { sum += h_x[i]; sum_sq += (double)h_x[i] * h_x[i]; }
    double mean = sum / LN;
    double var = sum_sq / LN - mean * mean;
    double inv_std = 1.0 / std::sqrt(var + 1e-5);
    maxdiff = 0.0;
    for (int i = 0; i < LN; ++i) {
        double ref = (h_x[i] - mean) * inv_std * h_g[i] + h_b[i];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_ln[i]));
    }
    report_maxdiff("fused_layernorm", maxdiff, 1e-4);

    cudaFree(d_in); cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_out); cudaFree(d_fused);
    cudaFree(d_x); cudaFree(d_g); cudaFree(d_b); cudaFree(d_ln);
    std::free(h_in); std::free(h_out); std::free(h_fused);
    std::free(h_x); std::free(h_g); std::free(h_b); std::free(h_ln);
    return finish_check();
}
'''

HARNESSES["strategy:loop_fusion_optimization"] = r'''
int main() {
    const int N = 1000;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)(i % 23) * 0.25f - 2.0f;
    float *d_in = nullptr, *d_t1 = nullptr, *d_t2 = nullptr, *d_out = nullptr;
    float *d_fused = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t1, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t2, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fused, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    scale_kernel<<<4, 256>>>(d_t1, d_in, 2.0f, N);
    bias_kernel<<<4, 256>>>(d_t2, d_t1, 0.5f, N);
    relu_kernel<<<4, 256>>>(d_out, d_t2, N);
    fused_scale_bias_relu<<<4, 256>>>(d_fused, d_in, 2.0f, 0.5f, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * sizeof(float));
    float* h_fused = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fused, d_fused, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i) {
        double ref = std::fmax(h_in[i] * 2.0f + 0.5f, 0.0f);
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[i]));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_fused[i]));
    }
    report_maxdiff("loop_fusion_elementwise", maxdiff, 0.0);

    const int RN = 8192, block = 256, grid = RN / (block * 8);
    float* h_r = (float*)std::malloc(RN * sizeof(float));
    for (int i = 0; i < RN; ++i) h_r[i] = (float)((i * 5) % 37 - 18) * 0.25f;
    float *d_r = nullptr, *d_rout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_r, RN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rout, RN * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_r, h_r, RN * sizeof(float), cudaMemcpyHostToDevice));
    fused_reduce_normalize<<<grid, block>>>(d_rout, d_r, RN);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_rout = (float*)std::malloc(RN * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_rout, d_rout, RN * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int b = 0; b < grid; ++b) {
        double sum = 0.0;
        for (int i = 0; i < block * 8; ++i) sum += h_r[b * block * 8 + i];
        double mean = sum / (block * 8);
        for (int i = 0; i < block * 8; ++i)
            maxdiff = std::fmax(maxdiff,
                                std::fabs((h_r[b * block * 8 + i] - mean) -
                                          (double)h_rout[b * block * 8 + i]));
    }
    report_maxdiff("fused_reduce_normalize", maxdiff, 1e-5);

    cudaFree(d_in); cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_out); cudaFree(d_fused);
    cudaFree(d_r); cudaFree(d_rout);
    std::free(h_in); std::free(h_out); std::free(h_fused);
    std::free(h_r); std::free(h_rout);
    return finish_check();
}
'''

HARNESSES["strategy:loop_unrolling"] = r'''
int main() {
    const int N = 1024;
    float* h_in = (float*)std::malloc(8 * N * sizeof(float));
    for (int i = 0; i < 8 * N; ++i) h_in[i] = (float)((i * 3) % 19 - 9);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, 8 * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, 8 * N * sizeof(float), cudaMemcpyHostToDevice));
    small_loop_kernel<<<4, 256>>>(d_out, d_in, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i) {
        double ref = 0.0;
        for (int k = 0; k < 8; ++k) ref += h_in[i + k * N];
        maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_out[i]));
    }
    report_maxdiff("small_loop_unroll", maxdiff, 1e-6);

    const int UN = 4096;
    float* h_u = (float*)std::malloc(UN * sizeof(float));
    for (int i = 0; i < UN; ++i) h_u[i] = (float)((i * 11) % 43 - 21) * 0.125f;
    float *d_u = nullptr, *d_uo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, UN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_uo, UN * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_u, h_u, UN * sizeof(float), cudaMemcpyHostToDevice));
    unrolled_memcpy<<<4, 256>>>(d_uo, d_u, UN);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_uo = (float*)std::malloc(UN * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_uo, d_uo, UN * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < UN; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_u[i] - h_uo[i]));
    report_maxdiff("unrolled_memcpy", maxdiff, 0.0);

    const int H = 16, W = 16;
    float* h_img = (float*)std::malloc(H * W * sizeof(float));
    float h_k[9] = {0.5f, -0.25f, 0.125f, 1.0f, -1.0f, 0.25f, 0.75f, -0.5f, 0.125f};
    for (int i = 0; i < H * W; ++i) h_img[i] = (float)(i % 17) - 8.0f;
    float *d_img = nullptr, *d_k = nullptr, *d_conv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, H * W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, H * W * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, H * W * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k, 9 * sizeof(float), cudaMemcpyHostToDevice));
    conv2d_kernel<3><<<dim3(1, H), W>>>(d_conv, d_img, d_k, H, W);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_conv = (float*)std::malloc(H * W * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_conv, d_conv, H * W * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            double ref = 0.0;
            for (int ki = 0; ki < 3; ++ki)
                for (int kj = 0; kj < 3; ++kj) {
                    int inr = r + ki - 1, inc = c + kj - 1;
                    if (inr >= 0 && inr < H && inc >= 0 && inc < W)
                        ref += (double)h_img[inr * W + inc] * h_k[ki * 3 + kj];
                }
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)h_conv[r * W + c]));
        }
    report_maxdiff("conv2d_unrolled", maxdiff, 1e-5);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_u); cudaFree(d_uo);
    cudaFree(d_img); cudaFree(d_k); cudaFree(d_conv);
    std::free(h_in); std::free(h_out); std::free(h_u); std::free(h_uo);
    std::free(h_img); std::free(h_conv);
    return finish_check();
}
'''

HARNESSES["strategy:algorithmic_changes"] = r'''
int main() {
    const int n = 256;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i % 9) - 4);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    warp_inclusive_scan<<<1, 256>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int w = 0; w < n / 32; ++w) {
        double acc = 0.0;
        for (int l = 0; l < 32; ++l) {
            acc += h_in[w * 32 + l];
            maxdiff = std::fmax(maxdiff,
                                std::fabs(acc - (double)h_out[w * 32 + l]));
        }
    }
    report_maxdiff("warp_inclusive_scan", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:mathematical_transformation"] = r'''
__global__ void harness_poly(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        out[0] = poly_eval(0.5f, 1.0f, 2.0f, 3.0f, 4.0f);
}
__global__ void harness_diff(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        out[0] = diff_of_squares(3.5f, 1.25f);
}

int main() {
    const int n = 1000;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)(i % 29) * 0.25f - 3.0f;
    float *d_in = nullptr, *d_out = nullptr, *d_small = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_small, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    normalize_transform<<<4, 256>>>(d_out, d_in, 0.5f, 4.0f, 1e-5f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double inv_std = 1.0 / std::sqrt(4.0 + 1e-5);
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff,
                            std::fabs((h_in[i] - 0.5) * inv_std - h_out[i]));
    report_maxdiff("normalize_transform", maxdiff, 1e-6);

    fast_sin_kernel<<<4, 256>>>(d_out, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff,
                            std::fabs(std::sin((double)h_in[i]) - h_out[i]));
    report_maxdiff("fast_sin_kernel", maxdiff, 1e-4);

    harness_poly<<<1, 1>>>(d_small);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_poly = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_poly, d_small, sizeof(float), cudaMemcpyDeviceToHost));
    double ref_poly = ((1.0 * 0.5 + 2.0) * 0.5 + 3.0) * 0.5 + 4.0;
    report_maxdiff("poly_eval", std::fabs(ref_poly - h_poly), 1e-6);

    harness_diff<<<1, 1>>>(d_small);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_diff = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_diff, d_small, sizeof(float), cudaMemcpyDeviceToHost));
    report_maxdiff("diff_of_squares",
                   std::fabs((3.5 - 1.25) * (3.5 + 1.25) - h_diff), 1e-6);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_small);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:fast_math_optimization"] = r'''
__global__ void harness_softmax(float* out, const float* in, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) softmax_fast((float*)in, out, n);
}
__global__ void harness_rsqrt(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = rsqrt_example(2.0f);
}

int main() {
    const int n = 64;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = 0.25f * (float)(i % 13) - 1.5f;
    float *d_in = nullptr, *d_out = nullptr, *d_one = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_one, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    harness_softmax<<<1, 1>>>(d_out, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double mx = h_in[0];
    for (int i = 1; i < n; ++i) mx = std::fmax(mx, h_in[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp(h_in[i] - mx);
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff,
                            std::fabs(std::exp(h_in[i] - mx) / sum - h_out[i]));
    report_maxdiff("softmax_fast", maxdiff, 1e-5);

    harness_rsqrt<<<1, 1>>>(d_one);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_rsqrt = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_rsqrt, d_one, sizeof(float), cudaMemcpyDeviceToHost));
    report_maxdiff("rsqrt_example", std::fabs(1.0 / std::sqrt(2.0) - h_rsqrt), 1e-6);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_one);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:instruction_level_parallelism"] = r'''
__global__ void harness_dots(float* out, const float* a, const float* b, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = dot_serial(a, b, n);
        out[1] = dot_ilp4(a, b, n);
    }
}

int main() {
    const int n = 1024;
    float* h_a = (float*)std::malloc(n * sizeof(float));
    float* h_b = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        h_a[i] = (float)((i * 3) % 11 - 5);
        h_b[i] = (float)((i * 7) % 13 - 6);
    }
    float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, 2 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice));
    harness_dots<<<1, 1>>>(d_out, d_a, d_b, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_out[2];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    double ref = 0.0;
    for (int i = 0; i < n; ++i) ref += (double)h_a[i] * h_b[i];
    report_maxdiff("dot_serial", std::fabs(ref - (double)h_out[0]), 0.5);
    report_maxdiff("dot_ilp4", std::fabs(ref - (double)h_out[1]), 0.5);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    std::free(h_a); std::free(h_b);
    return finish_check();
}
'''

HARNESSES["strategy:instruction_scheduling_optimization"] = r'''
int main() {
    const int n = 1000;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = 0.25f + 3.5f * (float)(i % 17) / 16.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    fast_math_kernel<<<4, 256>>>(d_out, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = h_in[i];
        double ref = std::sin(x) + std::exp(x * std::sqrt(x));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - h_out[i]));
    }
    report_maxdiff("fast_math_kernel", maxdiff, 1e-3);

    fma_kernel<<<4, 256>>>(d_out, d_in, d_in, 0.5f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(h_in[i] * h_in[i] + 0.5 - h_out[i]));
    report_maxdiff("fma_kernel", maxdiff, 1e-6);

    const int N = 4096;
    float* h_i4 = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_i4[i] = 0.01f * (float)(i % 31);
    float *d_i4 = nullptr, *d_o4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_i4, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o4, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_i4, h_i4, N * sizeof(float), cudaMemcpyHostToDevice));
    ilp_kernel<<<1, 256>>>(d_o4, d_i4, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_o4 = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_o4, d_o4, N * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < N; ++i)
        maxdiff = std::fmax(maxdiff,
                            std::fabs(std::exp(2.0 * h_i4[i] + 1.0) - h_o4[i]));
    report_maxdiff("ilp_kernel", maxdiff, 1e-4);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_i4); cudaFree(d_o4);
    std::free(h_in); std::free(h_out); std::free(h_i4); std::free(h_o4);
    return finish_check();
}
'''

HARNESSES["strategy:specialized_instruction_usage"] = r'''
__global__ void harness_bits(int* out, unsigned int* in) {
    int t = threadIdx.x;
    out[6 * t + 0] = count_bits_bad(in[t]);
    out[6 * t + 1] = count_bits_good(in[t]);
    out[6 * t + 2] = log2_floor(in[t]);
    out[6 * t + 3] = (int)warp_prefix_sum((float)t);
    out[6 * t + 4] = (int)clamp_bad((float)t - 8.0f, 0.0f, 10.0f);
    out[6 * t + 5] = (int)clamp_good((float)t - 8.0f, 0.0f, 10.0f);
}
__global__ void harness_flip(float* out, float* in) {
    out[threadIdx.x] = flip_sign_bit(in[threadIdx.x]);
}

int main() {
    unsigned int h_in[32];
    for (int i = 0; i < 32; ++i) h_in[i] = (unsigned int)(i + 1);
    unsigned int* d_in = nullptr; int* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, 32 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_out, 32 * 6 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, 32 * sizeof(unsigned int), cudaMemcpyHostToDevice));
    harness_bits<<<1, 32>>>(d_out, d_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_out[32 * 6];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 32 * 6 * sizeof(int), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int t = 0; t < 32; ++t) {
        int ref_bits = 0;
        unsigned int v = h_in[t];
        while (v) { ref_bits += v & 1u; v >>= 1; }
        int ref_log = 31 - __builtin_clz(h_in[t]);
        diff = std::fmax(diff, std::fabs((double)ref_bits - h_out[6 * t + 0]));
        diff = std::fmax(diff, std::fabs((double)ref_bits - h_out[6 * t + 1]));
        diff = std::fmax(diff, std::fabs((double)ref_log - h_out[6 * t + 2]));
        diff = std::fmax(diff, std::fabs((double)(t * (t + 1) / 2) - h_out[6 * t + 3]));
        double cref = std::fmin(std::fmax((double)t - 8.0, 0.0), 10.0);
        diff = std::fmax(diff, std::fabs(cref - h_out[6 * t + 4]));
        diff = std::fmax(diff, std::fabs(cref - h_out[6 * t + 5]));
    }
    report_maxdiff("specialized_bits", diff, 0.0);

    float h_f[32];
    for (int i = 0; i < 32; ++i) h_f[i] = 0.5f * (float)i - 3.0f;
    float *d_f = nullptr, *d_fo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fo, 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_f, h_f, 32 * sizeof(float), cudaMemcpyHostToDevice));
    harness_flip<<<1, 32>>>(d_fo, d_f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_fo[32];
    CUDA_CHECK(cudaMemcpy(h_fo, d_fo, 32 * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < 32; ++i) diff = std::fmax(diff, std::fabs(-h_f[i] - h_fo[i]));
    report_maxdiff("flip_sign_bit", diff, 0.0);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_f); cudaFree(d_fo);
    return finish_check();
}
'''

HARNESSES["strategy:variable_scoping_optimization"] = r'''
__global__ void harness_small_array(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = small_array_as_scalars(0.5f);
}

int main() {
    const int n = 1000;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = 0.25f * (float)(i % 17) - 2.0f;
    float *d_in = nullptr, *d_out = nullptr, *d_one = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_one, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    scoped_pipeline<<<4, 256>>>(d_out, d_in, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = (h_in[i] - 0.5) * 2.0;
        double sig = 1.0 / (1.0 + std::exp(-v));
        maxdiff = std::fmax(maxdiff, std::fabs(sig * 2.0 - 1.0 - h_out[i]));
    }
    report_maxdiff("scoped_pipeline", maxdiff, 1e-5);

    const_restrict_example<<<4, 256>>>(d_out, d_in, 3.0f, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < n; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(3.0 * h_in[i] - h_out[i]));
    report_maxdiff("const_restrict", maxdiff, 0.0);

    shared_constants<<<4, 256>>>(d_out, d_in, n, 1.0f, 2.0f, 3.0f, 4.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = (h_in[i] * 1.0 + 2.0) * 3.0 + 4.0;
        maxdiff = std::fmax(maxdiff, std::fabs(ref - h_out[i]));
    }
    report_maxdiff("shared_constants", maxdiff, 1e-6);

    harness_small_array<<<1, 1>>>(d_one);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_small = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_small, d_one, sizeof(float), cudaMemcpyDeviceToHost));
    double x = 0.5;
    double ref_small = 1.0 + 2.0 * x + 3.0 * x * x + 4.0 * x * x * x;
    report_maxdiff("small_array_as_scalars", std::fabs(ref_small - h_small), 1e-6);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_one);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:SIMD_operations"] = r'''
int main() {
    const int N2 = 500;
    half2* h_a = (half2*)std::malloc(N2 * sizeof(half2));
    half2* h_b = (half2*)std::malloc(N2 * sizeof(half2));
    half2* h_c = (half2*)std::malloc(N2 * sizeof(half2));
    half2* h_o = (half2*)std::malloc(N2 * sizeof(half2));
    for (int i = 0; i < N2; ++i) {
        h_a[i] = __floats2half2_rn((float)(i % 11) * 0.25f, (float)(i % 7) * 0.5f);
        h_b[i] = __floats2half2_rn((float)(i % 5) - 2.0f, (float)(i % 3) - 1.0f);
        h_c[i] = __floats2half2_rn(1.0f, -0.5f);
    }
    half2 *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, N2 * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&d_b, N2 * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&d_c, N2 * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&d_o, N2 * sizeof(half2)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N2 * sizeof(half2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N2 * sizeof(half2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c, N2 * sizeof(half2), cudaMemcpyHostToDevice));
    half2_fma_kernel<<<2, 256>>>(d_o, d_a, d_b, d_c, N2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_o, d_o, N2 * sizeof(half2), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N2; ++i) {
        float2 a = __half22float2(h_a[i]);
        float2 b = __half22float2(h_b[i]);
        float2 c = __half22float2(h_c[i]);
        float2 o = __half22float2(h_o[i]);
        maxdiff = std::fmax(maxdiff, std::fabs((double)__half2float(__float2half_rn(a.x * b.x + c.x)) - o.x));
        maxdiff = std::fmax(maxdiff, std::fabs((double)__half2float(__float2half_rn(a.y * b.y + c.y)) - o.y));
    }
    report_maxdiff("half2_fma", maxdiff, 0.0);

    const int N = 1000;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    float* h_out = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = (float)(i % 13) * 0.25f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    float4_scale_kernel<<<4, 256>>>(d_out, d_in, 2.0f, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < N; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_in[i] - h_out[i]));
    report_maxdiff("float4_scale", maxdiff, 0.0);

    half* h_ha = (half*)std::malloc(N * sizeof(half));
    half* h_hb = (half*)std::malloc(N * sizeof(half));
    half* h_ho = (half*)std::malloc(N * sizeof(half));
    for (int i = 0; i < N; ++i) {
        h_ha[i] = __float2half_rn((float)(i % 9) * 0.25f);
        h_hb[i] = __float2half_rn((float)(i % 5) - 2.0f);
    }
    half *d_ha = nullptr, *d_hb = nullptr, *d_ho = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ha, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_hb, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ho, N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_ha, h_ha, N * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hb, h_hb, N * sizeof(half), cudaMemcpyHostToDevice));
    scalar_to_half2_vectorized<<<4, 256>>>(d_ho, d_ha, d_hb, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ho, d_ho, N * sizeof(half), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < N; ++i) {
        double ref = __half2float(__float2half_rn(__half2float(h_ha[i]) + __half2float(h_hb[i])));
        maxdiff = std::fmax(maxdiff, std::fabs(ref - __half2float(h_ho[i])));
    }
    report_maxdiff("scalar_to_half2", maxdiff, 0.0);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); cudaFree(d_o);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_ha); cudaFree(d_hb); cudaFree(d_ho);
    std::free(h_a); std::free(h_b); std::free(h_c); std::free(h_o);
    std::free(h_in); std::free(h_out); std::free(h_ha); std::free(h_hb); std::free(h_ho);
    return finish_check();
}
'''

HARNESSES["strategy:branch_reduction_techniques"] = r'''
__global__ void harness_activate(float* out, const float* in, int type, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = activate_lut(in[i], (ActFunc)type);
}
__global__ void harness_abs_sign(float* fout, int* iout, const float* in) {
    int t = threadIdx.x;
    fout[t] = fast_abs(in[t]);
    iout[t] = sign_of((int)in[t]);
}
__global__ void harness_cell(int* out, int x, int y, int z, int nx, int ny) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = get_cell_index(x, y, z, nx, ny);
}

int main() {
    const int n = 100;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = 0.25f * (float)(i % 17) - 2.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    double maxdiff = 0.0;
    for (int type = 0; type < 4; ++type) {
        harness_activate<<<1, 128>>>(d_out, d_in, type, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        float* h_out = (float*)std::malloc(n * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            double x = h_in[i], ref = x;
            if (type == 0) ref = std::fmax(x, 0.0);
            else if (type == 1) ref = 1.0 / (1.0 + std::exp(-x));
            else if (type == 2) ref = std::tanh(x);
            else ref = x > 0.0 ? x : 0.01 * x;
            maxdiff = std::fmax(maxdiff, std::fabs(ref - h_out[i]));
        }
        std::free(h_out);
    }
    report_maxdiff("activate_lut", maxdiff, 1e-5);

    float h_f[32];
    for (int i = 0; i < 32; ++i) h_f[i] = 0.5f * (float)i - 8.0f;
    float* d_f = nullptr; int* d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s, 32 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_f, h_f, 32 * sizeof(float), cudaMemcpyHostToDevice));
    harness_abs_sign<<<1, 32>>>(d_f, d_s, d_f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("abs_sign: launched\n");

    const int N = 1000, nbins = 10;
    float* h_data = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_data[i] = (float)((i % 17) - 5);
    float* d_data = nullptr; int* d_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, nbins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, nbins * sizeof(int)));
    histogram_atomic<<<4, 256>>>(d_hist, d_data, N, 0.0f, 1.0f, nbins);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_hist[10];
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, nbins * sizeof(int), cudaMemcpyDeviceToHost));
    int ref_hist[10] = {0};
    for (int i = 0; i < N; ++i) {
        int bin = (int)((h_data[i] - 0.0f) / 1.0f);
        bin = bin < 0 ? 0 : (bin > nbins - 1 ? nbins - 1 : bin);
        ++ref_hist[bin];
    }
    maxdiff = 0.0;
    for (int b = 0; b < nbins; ++b)
        maxdiff = std::fmax(maxdiff, std::fabs((double)ref_hist[b] - h_hist[b]));
    report_maxdiff("histogram_atomic_clamp", maxdiff, 0.0);

    int* d_cell = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cell, sizeof(int)));
    harness_cell<<<1, 1>>>(d_cell, 5, 3, 12, 8, 6);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_cell = 0;
    CUDA_CHECK(cudaMemcpy(&h_cell, d_cell, sizeof(int), cudaMemcpyDeviceToHost));
    int x = 5, y = 3, z = 12;
    x = x < 0 ? 0 : (x > 7 ? 7 : x);
    y = y < 0 ? 0 : (y > 5 ? 5 : y);
    z = z < 0 ? 0 : (z > 10 ? 10 : z);
    report_maxdiff("get_cell_index", std::fabs((double)(z * 8 * 6 + y * 8 + x) - h_cell), 0.0);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_f); cudaFree(d_s);
    cudaFree(d_data); cudaFree(d_hist); cudaFree(d_cell);
    std::free(h_in); std::free(h_data);
    return finish_check();
}
'''

HARNESSES["strategy:fma_conversion"] = r'''
__global__ void harness_ptx(float* out, float a, float b, float c) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = fma_ptx(a, b, c);
}
__global__ void harness_gemm_inner(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float acc[8][8] = {0};
        float A[8][4], B[4][8];
        for (int i = 0; i < 8; ++i)
            for (int k = 0; k < 4; ++k) A[i][k] = (float)((i + 2 * k) % 7) - 3.0f;
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 8; ++j) B[k][j] = (float)((k + 3 * j) % 5) - 2.0f;
        gemm_inner(acc, A, B, 0, 4);
        double s = 0.0;
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) s += acc[i][j];
        out[0] = (float)s;
    }
}

int main() {
    const int n = 1024;
    float* h_a = (float*)std::malloc(n * sizeof(float));
    float* h_b = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        h_a[i] = (float)((i * 3) % 11 - 5);
        h_b[i] = (float)((i * 7) % 13 - 6);
    }
    double ref = 0.0;
    for (int i = 0; i < n; ++i) ref += (double)h_a[i] * h_b[i];
    double maxdiff = std::fabs(ref - (double)dot_naive(h_a, h_b, n));
    maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)dot_fma(h_a, h_b, n)));
    maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)dot_explicit_fma(h_a, h_b, n)));
    report_maxdiff("dot_fma_host", maxdiff, 0.5);

    float* d_small = nullptr;
    CUDA_CHECK(cudaMalloc(&d_small, sizeof(float)));
    harness_ptx<<<1, 1>>>(d_small, 3.0f, 4.0f, 5.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_ptx = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_ptx, d_small, sizeof(float), cudaMemcpyDeviceToHost));
    report_maxdiff("fma_ptx", std::fabs(17.0 - h_ptx), 0.0);

    harness_gemm_inner<<<1, 1>>>(d_small);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_inner = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_inner, d_small, sizeof(float), cudaMemcpyDeviceToHost));
    double inner_ref = 0.0;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            double a = (float)((i + 2 * 0) % 7) - 3.0;
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) {
                double av = (double)(float)((i + 2 * k) % 7) - 3.0;
                double bv = (double)(float)((k + 3 * j) % 5) - 2.0;
                acc += av * bv;
            }
            (void)a;
            inner_ref += acc;
        }
    report_maxdiff("gemm_inner", std::fabs(inner_ref - h_inner), 1e-4);

    cudaFree(d_small); std::free(h_a); std::free(h_b);
    return finish_check();
}
'''

HARNESSES["strategy:grid_size_optimization"] = r'''
int main() {
    const int N = 1 << 16;
    float* h = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h[i] = (float)((i * 7) % 17 - 8);
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, N * sizeof(float), cudaMemcpyHostToDevice));
    launch_my_kernel(d, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h, d, N * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("block_size=%d\n", get_optimal_block_size((void*)my_kernel));
    double diff = 0.0;
    for (int i = 0; i < N; ++i) {
        float orig = (float)((i * 7) % 17 - 8);
        diff = std::fmax(diff, std::fabs(2.0 * orig - h[i]));
    }
    report_maxdiff("grid_size_optimization", diff, 0.0);
    cudaFree(d); std::free(h);
    return finish_check();
}
'''

HARNESSES["strategy:integer_arithmetic_optimization"] = r'''
__global__ void harness_count_bits(int* out, unsigned int* in) {
    out[threadIdx.x] = count_bits(in[threadIdx.x]);
}

int main() {
    const int rows = 8, cols = 128, total = rows * cols;
    float* h_in = (float*)std::malloc(total * sizeof(float));
    for (int i = 0; i < total; ++i) h_in[i] = (float)(i % 23);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, total * sizeof(float), cudaMemcpyHostToDevice));
    index_calc_kernel<<<4, 256>>>(d_out, d_in, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(total * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < total; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * h_in[i] - h_out[i]));
    report_maxdiff("index_calc", diff, 0.0);

    const int n = 1000;
    float* h_p = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_p[i] = (float)(i % 19);
    float *d_p = nullptr, *d_po = nullptr;
    CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_p, h_p, n * sizeof(float), cudaMemcpyHostToDevice));
    pointer_inc_kernel<<<4, 256>>>(d_po, d_p, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_p, d_po, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * (float)(i % 19) - h_p[i]));
    report_maxdiff("pointer_inc", diff, 0.0);

    unsigned int h_bits[32];
    for (int i = 0; i < 32; ++i) h_bits[i] = (unsigned int)(0x9e3779b9u * (i + 1));
    unsigned int* d_bits = nullptr; int* d_bcout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bits, 32 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_bcout, 32 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_bits, h_bits, 32 * sizeof(unsigned int), cudaMemcpyHostToDevice));
    harness_count_bits<<<1, 32>>>(d_bcout, d_bits);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_bcout[32];
    CUDA_CHECK(cudaMemcpy(h_bcout, d_bcout, 32 * sizeof(int), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < 32; ++i) {
        int ref = 0; unsigned int v = h_bits[i];
        while (v) { ref += v & 1u; v >>= 1; }
        diff = std::fmax(diff, std::fabs((double)ref - h_bcout[i]));
    }
    report_maxdiff("count_bits", diff, 0.0);

    const int N = 1000;
    float* h_base = (float*)std::malloc(4096 * sizeof(float));
    for (int i = 0; i < 4096; ++i) h_base[i] = 0.0f;
    float* d_base = nullptr;
    CUDA_CHECK(cudaMalloc(&d_base, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_base, h_base, 4096 * sizeof(float), cudaMemcpyHostToDevice));
    addr_fold_kernel<<<4, 256>>>(d_base, 0, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_base, d_base, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < N; ++i)
        diff = std::fmax(diff, std::fabs(1.0 - h_base[i * 4]));
    report_maxdiff("addr_fold", diff, 0.0);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_p); cudaFree(d_po);
    cudaFree(d_bits); cudaFree(d_bcout); cudaFree(d_base);
    std::free(h_in); std::free(h_out); std::free(h_p); std::free(h_base);
    return finish_check();
}
'''

HARNESSES["strategy:l2_cache_persistence"] = r'''
int main() {
    const int n = 1024;
    float* weights = nullptr;
    CUDA_CHECK(cudaMallocManaged(&weights, n * sizeof(float)));
    for (int i = 0; i < n; ++i) weights[i] = (float)i;
    optimize_weights_for_l2(weights, n * sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    std::printf("mem_advise: OK\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    setup_persistent_l2_window(stream, weights, n * sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    std::printf("l2_window: OK\n");

    float* hA = (float*)std::malloc(n * sizeof(float));
    float* hB = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) { hA[i] = (float)(i % 7); hB[i] = (float)(i % 5); }
    float *dA = nullptr, *dB = nullptr, *dO = nullptr, *dL = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dL, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, n * sizeof(float), cudaMemcpyHostToDevice));
    kernel_with_const_restrict<<<4, 256>>>(dO, dA, dB, n);
    kernel_with_ldg<<<4, 256>>>(dL, dA, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hO = (float*)std::malloc(n * sizeof(float));
    float* hL = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hL, dL, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(hA[i] * hB[i] - hO[i]));
        diff = std::fmax(diff, std::fabs(2.0 * hA[i] - hL[i]));
    }
    report_maxdiff("read_only_paths", diff, 0.0);
    cudaFree(weights); cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dL);
    cudaStreamDestroy(stream);
    std::free(hA); std::free(hB); std::free(hO); std::free(hL);
    return finish_check();
}
'''

HARNESSES["strategy:occupancy_api_tuning"] = r'''
__global__ void probe_kernel(int N) {
    if (N < 0) std::printf("probe\n");
}

int main() {
    launch_with_optimal_block_size((void*)probe_kernel, 1024);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("occupancy launch: OK\n");
    return finish_check();
}
'''

HARNESSES["strategy:pipeline_parallelism"] = r'''
int main() {
    const int total = 4096;
    float* h_in = (float*)std::malloc(total * sizeof(float));
    float* h_out = (float*)std::malloc(total * sizeof(float));
    for (int i = 0; i < total; ++i) h_in[i] = 0.01f * (float)(i % 97);
    pipeline_process(h_in, h_out, total);
    CUDA_CHECK(cudaGetLastError());
    double maxdiff = 0.0;
    for (int i = 0; i < total; ++i) {
        double ref = std::sin((double)h_in[i]) * std::cos((double)h_in[i]);
        maxdiff = std::fmax(maxdiff, std::fabs(ref - h_out[i]));
    }
    report_maxdiff("pipeline_process", maxdiff, 1e-5);
    std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:predicated_execution"] = r'''
__global__ void harness_pred(float* out, const float* in) {
    int t = threadIdx.x;
    out[4 * t + 0] = relu_branch(in[t]);
    out[4 * t + 1] = relu_predicated(in[t]);
    float a = in[t], b = in[31 - t];
    compare_swap(a, b, true);
    out[4 * t + 2] = a;
    out[4 * t + 3] = blend(in[t], in[(t + 7) & 31], 0.5f);
}

int main() {
    float h_in[32];
    for (int i = 0; i < 32; ++i) h_in[i] = 0.5f * (float)i - 8.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, 32 * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, 32 * sizeof(float), cudaMemcpyHostToDevice));
    harness_pred<<<1, 32>>>(d_out, d_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_out[32 * 4];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 32 * 4 * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int t = 0; t < 32; ++t) {
        diff = std::fmax(diff, std::fabs(std::fmax(h_in[t], 0.0f) - h_out[4 * t + 0]));
        diff = std::fmax(diff, std::fabs(std::fmax(h_in[t], 0.0f) - h_out[4 * t + 1]));
        float a = h_in[t], b = h_in[31 - t];
        float mn = std::fmin(a, b);
        diff = std::fmax(diff, std::fabs(mn - h_out[4 * t + 2]));
        double ref = h_in[t] * 0.5 + h_in[(t + 7) & 31] * 0.5;
        diff = std::fmax(diff, std::fabs(ref - h_out[4 * t + 3]));
    }
    report_maxdiff("predicated_helpers", diff, 1e-6);

    const int H = 8, W = 16;
    float* h_img = (float*)std::malloc(H * W * sizeof(float));
    for (int i = 0; i < H * W; ++i) h_img[i] = (float)(i % 13);
    float *d_img = nullptr, *d_clip = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, H * W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_clip, H * W * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, H * W * sizeof(float), cudaMemcpyHostToDevice));
    clip_kernel<<<dim3(1, H), W>>>(d_clip, d_img, H, W);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_clip = (float*)std::malloc(H * W * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_clip, d_clip, H * W * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < H * W; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * h_img[i] - h_clip[i]));
    report_maxdiff("clip_kernel", diff, 0.0);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_img); cudaFree(d_clip);
    std::free(h_img); std::free(h_clip);
    return finish_check();
}
'''

HARNESSES["strategy:read_only_cache_optimization"] = r'''
int main() {
    const int n = 1000;
    float* hA = (float*)std::malloc(n * sizeof(float));
    float* hB = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) { hA[i] = (float)(i % 7) * 0.5f; hB[i] = (float)(i % 5) - 2.0f; }
    float *dA = nullptr, *dB = nullptr, *dO = nullptr, *dL = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dL, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, n * sizeof(float), cudaMemcpyHostToDevice));
    vector_multiply<<<4, 256>>>(dO, dA, dB, n);
    explicit_ldg_kernel<<<4, 256>>>(dL, dA, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hO = (float*)std::malloc(n * sizeof(float));
    float* hL = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hL, dL, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i) {
        diff = std::fmax(diff, std::fabs(hA[i] * hB[i] - hO[i]));
        diff = std::fmax(diff, std::fabs(hA[i] * hA[i] - hL[i]));
    }
    report_maxdiff("read_only_kernels", diff, 0.0);

    const int n4 = 256;
    float4* h_v = (float4*)std::malloc(n4 * sizeof(float4));
    for (int i = 0; i < n4; ++i) h_v[i] = make_float4((float)i, (float)(i + 1), (float)(i + 2), (float)(i + 3));
    float4 *d_v = nullptr, *d_vo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_v, n4 * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_vo, n4 * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, n4 * sizeof(float4), cudaMemcpyHostToDevice));
    vector4_ldg_kernel<<<1, 256>>>(d_vo, d_v, n4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float4* h_vo = (float4*)std::malloc(n4 * sizeof(float4));
    CUDA_CHECK(cudaMemcpy(h_vo, d_vo, n4 * sizeof(float4), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n4; ++i) {
        diff = std::fmax(diff, std::fabs(2.0 * h_v[i].x - h_vo[i].x));
        diff = std::fmax(diff, std::fabs(2.0 * h_v[i].y - h_vo[i].y));
        diff = std::fmax(diff, std::fabs(2.0 * h_v[i].z - h_vo[i].z));
        diff = std::fmax(diff, std::fabs(2.0 * h_v[i].w - h_vo[i].w));
    }
    report_maxdiff("vector4_ldg", diff, 0.0);

    const int W = 64, H = 64;
    float* h_img = (float*)std::malloc(W * H * sizeof(float));
    for (int i = 0; i < W * H; ++i) h_img[i] = (float)(i % 31) * 0.25f;
    float *d_img = nullptr, *d_tout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, W * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tout, W * H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, W * H * sizeof(float), cudaMemcpyHostToDevice));
    cudaTextureObject_t tex = 0;
    setup_texture(d_img, W, H, &tex);
    CUDA_CHECK(cudaGetLastError());
    texture_interpolate_kernel<<<dim3(4, 4), dim3(16, 16)>>>(d_tout, tex, W, H, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_tout = (float*)std::malloc(W * H * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_tout, d_tout, W * H * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < W * H; ++i)
        diff = std::fmax(diff, std::fabs(h_img[i] - h_tout[i]));
    report_maxdiff("texture_interpolate", diff, 1e-6);

    float h_w[256];
    for (int i = 0; i < 256; ++i) h_w[i] = 1.0f + 0.01f * (float)i;
    CUDA_CHECK(cudaMemcpyToSymbol(c_weights, h_w, sizeof(h_w)));
    constant_cache_kernel<<<16, 256>>>(d_tout, d_img, W * H);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_tout, d_tout, W * H * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < W * H; ++i)
        diff = std::fmax(diff, std::fabs(h_img[i] * h_w[i % 256] - h_tout[i]));
    report_maxdiff("constant_cache", diff, 1e-5);

    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dL);
    cudaFree(d_v); cudaFree(d_vo); cudaFree(d_img); cudaFree(d_tout);
    cudaDestroyTextureObject(tex);
    std::free(hA); std::free(hB); std::free(hO); std::free(hL);
    std::free(h_v); std::free(h_vo); std::free(h_img); std::free(h_tout);
    return finish_check();
}
'''

HARNESSES["strategy:redundant_access_elimination"] = r'''
int main() {
    const int n = 1000;
    float* hA = (float*)std::malloc(n * sizeof(float));
    float* hB = (float*)std::malloc(10 * sizeof(float));
    float* hO = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) hA[i] = (float)(i % 13);
    for (int i = 0; i < 10; ++i) hB[i] = (float)(i % 5) - 2.0f;
    memset(hO, 0, n * sizeof(float));
    float *dA = nullptr, *dB = nullptr, *dO = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, 10 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dO, 0, n * sizeof(float)));
    bad_kernel<<<4, 256>>>(dO, dA, dB, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    double sumB = 0.0;
    for (int k = 0; k < 10; ++k) sumB += hB[k];
    double diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(hA[i] * sumB - hO[i]));
    report_maxdiff("bad_kernel", diff, 1e-5);

    CUDA_CHECK(cudaMemset(dO, 0, n * sizeof(float)));
    good_kernel<<<4, 256>>>(dO, dA, dB, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(hA[i] * sumB - hO[i]));
    report_maxdiff("good_kernel", diff, 1e-5);

    float h_params[8];
    for (int i = 0; i < 8; ++i) h_params[i] = (float)(i + 1);
    float* d_params = nullptr;
    CUDA_CHECK(cudaMalloc(&d_params, 8 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_params, h_params, 8 * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < n; ++i) hO[i] = (float)i;
    CUDA_CHECK(cudaMemcpy(dO, hO, n * sizeof(float), cudaMemcpyHostToDevice));
    broadcast_param_kernel<<<4, 256>>>(dO, d_params, 3, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs((double)i * h_params[3] - hO[i]));
    report_maxdiff("broadcast_param", diff, 0.0);

    read_only_kernel<<<4, 256>>>(dO, dA, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * hA[i] - hO[i]));
    report_maxdiff("read_only_kernel", diff, 0.0);

    const int table = 64;
    float h_table[64];
    for (int i = 0; i < table; ++i) h_table[i] = 0.5f * (float)i;
    float* d_table = nullptr;
    CUDA_CHECK(cudaMalloc(&d_table, table * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_table, h_table, table * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < n; ++i) hO[i] = (float)(i % table);
    CUDA_CHECK(cudaMemcpy(dO, hO, n * sizeof(float), cudaMemcpyHostToDevice));
    shared_param_kernel<<<4, 256>>>(dO, d_table, table, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, n * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = (double)(i % table) + h_table[(i % table)];
        diff = std::fmax(diff, std::fabs(ref - hO[i]));
    }
    report_maxdiff("shared_param", diff, 0.0);

    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(d_params); cudaFree(d_table);
    std::free(hA); std::free(hB); std::free(hO);
    return finish_check();
}
'''

HARNESSES["strategy:redundant_computation_elimination"] = r'''
int main() {
    const int n = 1000;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)(i % 29) * 0.25f - 3.0f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    normalize_kernel<<<4, 256>>>(d_out, d_in, n, 0.5f, 4.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs((h_in[i] - 0.5) / 4.0 - h_out[i]));
    report_maxdiff("normalize_kernel", diff, 1e-6);

    const int H = 4, W = 5, C = 6;
    float* h_img = (float*)std::malloc(H * W * C * sizeof(float));
    for (int i = 0; i < H * W * C; ++i) h_img[i] = (float)(i % 17);
    float *d_img = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, H * W * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, H * W * C * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, H * W * C * sizeof(float), cudaMemcpyHostToDevice));
    conv_index_kernel<<<dim3(W, H), C>>>(d_o, d_img, H, W, C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_o = (float*)std::malloc(H * W * C * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_o, d_o, H * W * C * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < H * W * C; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * h_img[i] - h_o[i]));
    report_maxdiff("conv_index_kernel", diff, 0.0);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_img); cudaFree(d_o);
    std::free(h_in); std::free(h_out); std::free(h_img); std::free(h_o);
    return finish_check();
}
'''

HARNESSES["strategy:tensor_core_utilization"] = r'''
__global__ void harness_wmma_f16(const half* A, const half* B, float* C) {
    __shared__ half sA[256], sB[256];
    __shared__ float sC[256];
    int t = threadIdx.x;
    for (int i = t; i < 256; i += 32) { sA[i] = A[i]; sB[i] = B[i]; }
    __syncthreads();
    warp_gemm_16x16x16_f16(sA, sB, sC);
    __syncthreads();
    for (int i = t; i < 256; i += 32) C[i] = sC[i];
}

int main() {
    half* hA = (half*)std::malloc(256 * sizeof(half));
    half* hB = (half*)std::malloc(256 * sizeof(half));
    for (int i = 0; i < 256; ++i) {
        hA[i] = __float2half_rn((float)((i * 3) % 7) - 3.0f);
        hB[i] = __float2half_rn((float)((i * 5) % 9) - 4.0f);
    }
    half *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, 256 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dB, 256 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dC, 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, 256 * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, 256 * sizeof(half), cudaMemcpyHostToDevice));
    harness_wmma_f16<<<1, 32>>>(dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(256 * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            double ref = 0.0;
            for (int k = 0; k < 16; ++k)
                ref += (double)__half2float(hA[r * 16 + k]) *
                       (double)__half2float(hB[k * 16 + c]);
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * 16 + c]));
        }
    report_maxdiff("wmma_f16_gemm", maxdiff, 0.5);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:tensor_core_precision_tuning"] = r'''
__global__ void harness_tf32(const float* A, const float* B, float* C) {
    __shared__ float sA[256], sB[256], sC[256];
    int t = threadIdx.x;
    for (int i = t; i < 256; i += 32) { sA[i] = A[i]; sB[i] = B[i]; }
    __syncthreads();
    tf32_warp_gemm(sA, sB, sC);
    __syncthreads();
    for (int i = t; i < 256; i += 32) C[i] = sC[i];
}
__global__ void harness_bf16(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __nv_bfloat16 a = __float2bfloat16_rn(1.5f);
        __nv_bfloat16 b = __float2bfloat16_rn(-2.0f);
        out[0] = __bfloat162float(bf16_fma(a, b, 0.25f));
    }
}

int main() {
    float* hA = (float*)std::malloc(256 * sizeof(float));
    float* hB = (float*)std::malloc(256 * sizeof(float));
    for (int i = 0; i < 256; ++i) { hA[i] = 0.0f; hB[i] = 0.0f; }
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 8; ++k) hA[r * 16 + k] = 0.25f * (float)((r + k) % 5 - 2);
    for (int c = 0; c < 16; ++c)
        for (int k = 0; k < 8; ++k) hB[c * 16 + k] = 0.25f * (float)((c + 2 * k) % 7 - 3);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr, *d_one = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_one, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, 256 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, 256 * sizeof(float), cudaMemcpyHostToDevice));
    harness_tf32<<<1, 32>>>(dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(256 * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            double ref = 0.0;
            for (int k = 0; k < 8; ++k)
                ref += (double)hA[r * 16 + k] * (double)hB[c * 16 + k];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * 16 + c]));
        }
    report_maxdiff("tf32_wmma", maxdiff, 1e-2);

    harness_bf16<<<1, 1>>>(d_one);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_bf = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_bf, d_one, sizeof(float), cudaMemcpyDeviceToHost));
    report_maxdiff("bf16_fma", std::fabs(-2.75 - h_bf), 1e-2);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(d_one);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:texture_memory_usage"] = r'''
int main() {
    const int W = 64, H = 64;
    float* h_img = (float*)std::malloc(W * H * sizeof(float));
    for (int i = 0; i < W * H; ++i) h_img[i] = (float)(i % 37) * 0.25f;
    float *d_img = nullptr, *d_out = nullptr, *d_ldg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img, W * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, W * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ldg, W * H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, W * H * sizeof(float), cudaMemcpyHostToDevice));
    cudaTextureObject_t tex = create_texture(d_img, W, H);
    CUDA_CHECK(cudaGetLastError());
    box_filter_tex<<<dim3(4, 4), dim3(16, 16)>>>(d_out, tex, W, H);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(W * H * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, W * H * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double s = 0.0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = x + dx < 0 ? 0 : (x + dx >= W ? W - 1 : x + dx);
                    int yy = y + dy < 0 ? 0 : (y + dy >= H ? H - 1 : y + dy);
                    s += h_img[yy * W + xx];
                }
            maxdiff = std::fmax(maxdiff, std::fabs(s / 9.0 - h_out[y * W + x]));
        }
    report_maxdiff("box_filter_tex", maxdiff, 1e-5);

    ldg_demo<<<16, 256>>>(d_ldg, d_img, W * H);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_ldg = (float*)std::malloc(W * H * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_ldg, d_ldg, W * H * sizeof(float), cudaMemcpyDeviceToHost));
    maxdiff = 0.0;
    for (int i = 0; i < W * H; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * h_img[i] - h_ldg[i]));
    report_maxdiff("ldg_demo", maxdiff, 0.0);
    cudaDestroyTextureObject(tex);
    cudaFree(d_img); cudaFree(d_out); cudaFree(d_ldg);
    std::free(h_img); std::free(h_out); std::free(h_ldg);
    return finish_check();
}
'''

HARNESSES["strategy:unified_memory_optimization"] = r'''
int main() {
    unified_memory_optimized(1024);
    CUDA_CHECK(cudaGetLastError());
    std::printf("unified_memory: launched\n");
    return finish_check();
}
'''

HARNESSES["strategy:workload_balancing"] = r'''
int main() {
    const int n = 1 << 16, block = 256;
    const int num_blocks = (n + block - 1) / block;
    float* h_in = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 7) % 23 - 11);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    int zero = 0;
    CUDA_CHECK(cudaMemcpyToSymbol(g_next_block, &zero, sizeof(int)));
    dynamic_workload_kernel<<<16, block>>>(d_in, d_out, num_blocks, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < n; ++i)
        diff = std::fmax(diff, std::fabs(2.0 * h_in[i] - h_out[i]));
    report_maxdiff("dynamic_workload", diff, 0.0);

    const int N = 1000;
    float* h_s = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_s[i] = (float)((i * 3) % 17 - 8);
    float *d_s = nullptr, *d_so = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_so, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_s, h_s, N * sizeof(float), cudaMemcpyHostToDevice));
    balanced_stencil<<<4, 256>>>(d_so, d_s, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_sout = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_sout, d_so, N * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 1; i < N - 1; ++i) {
        double ref = ((double)h_s[i - 1] + h_s[i] + h_s[i + 1]) / 3.0;
        diff = std::fmax(diff, std::fabs(ref - h_sout[i]));
    }
    report_maxdiff("balanced_stencil", diff, 1e-6);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_s); cudaFree(d_so);
    std::free(h_in); std::free(h_out); std::free(h_s); std::free(h_sout);
    return finish_check();
}
'''

HARNESSES["combination:api_overhead_stack"] = r'''
int main() {
    const int N = 1 << 16;
    float* h_in = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_in[i] = 0.01f * (float)(i % 97) - 0.5f;
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
    run_captured_pipeline(d_out, d_in, N, 2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_out = (float*)std::malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i)
        maxdiff = std::fmax(maxdiff,
                            std::fabs(std::fmax(h_in[i] * 2.0f + 0.5f, 0.0f) - h_out[i]));
    report_maxdiff("captured_pipeline", maxdiff, 0.0);
    cudaFree(d_in); cudaFree(d_out); std::free(h_in); std::free(h_out);
    return finish_check();
}
'''

HARNESSES["strategy:tail_effect_mitigation"] = r'''
int main() {
    const int N1 = 65536;
    float* h1 = (float*)std::malloc(N1 * sizeof(float));
    for (int i = 0; i < N1; ++i) h1[i] = (float)((i * 7) % 23 - 11);
    float* d1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d1, N1 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d1, h1, N1 * sizeof(float), cudaMemcpyHostToDevice));
    grid_stride_kernel<<<64, 256>>>(d1, N1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h1, d1, N1 * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0.0;
    for (int i = 0; i < N1; ++i) {
        float orig = (float)((i * 7) % 23 - 11);
        diff = std::fmax(diff, std::fabs(2.0 * orig + 1.0 - h1[i]));
    }
    report_maxdiff("grid_stride_tail", diff, 0.0);

    int* d_counter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(int)));
    grid_stride_kernel<<<64, 256>>>(d1, 0);  // no-op, keep d1 as source
    dynamic_schedule_kernel<<<16, 256>>>(d1, N1, d_counter);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h1, d1, N1 * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < N1; ++i) {
        float orig = (float)((i * 7) % 23 - 11);
        diff = std::fmax(diff, std::fabs(2.0 * (2.0 * orig + 1.0) - h1[i]));
    }
    report_maxdiff("dynamic_schedule_tail", diff, 0.0);

    const int N2 = 100000;
    float* h2 = (float*)std::malloc(N2 * sizeof(float));
    for (int i = 0; i < N2; ++i) h2[i] = (float)((i * 5) % 17 - 8);
    float* d2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d2, N2 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d2, h2, N2 * sizeof(float), cudaMemcpyHostToDevice));
    launch_with_tail(d2, N2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h2, d2, N2 * sizeof(float), cudaMemcpyDeviceToHost));
    diff = 0.0;
    for (int i = 0; i < N2; ++i) {
        float orig = (float)((i * 5) % 17 - 8);
        diff = std::fmax(diff, std::fabs(2.0 * orig + 1.0 - h2[i]));
    }
    report_maxdiff("main_plus_tail", diff, 0.0);

    cudaFree(d1); cudaFree(d2); cudaFree(d_counter);
    std::free(h1); std::free(h2);
    return finish_check();
}
'''

HARNESSES["combination:wave_quantization_fix"] = r'''
int main() {
    const int N = 1000000;
    float* h = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h[i] = (float)((i * 7) % 31);
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, N * sizeof(float), cudaMemcpyHostToDevice));
    launch_wave_aligned(d, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h, d, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i) {
        float orig = (float)((i * 7) % 31);
        maxdiff = std::fmax(maxdiff, std::fabs(2.0 * orig + 1.0 - h[i]));
    }
    report_maxdiff("wave_aligned", maxdiff, 0.0);
    cudaFree(d); std::free(h);
    return finish_check();
}
'''

HARNESSES["strategy:adaptive_block_sizing"] = r'''
int main() {
    const int n = 100000;
    float* h = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h[i] = (float)((i * 7) % 23 - 11);
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));

    LaunchCfg cfg = pick_launch(scale_kernel, n, 0);
    std::printf("block=%d grid=%d smem=%zu\n", cfg.block, cfg.grid, cfg.smem);
    scale_kernel<<<cfg.grid, cfg.block>>>(d, n, 3.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost));

    double maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        float orig = (float)((i * 7) % 23 - 11);
        maxdiff = std::fmax(maxdiff, std::fabs(3.0 * orig - h[i]));
    }
    report_maxdiff("adaptive_launch", maxdiff, 0.0);
    cudaFree(d); std::free(h);
    return finish_check();
}
'''

HARNESSES["strategy:shared_memory_blocking"] = r'''
int main() {
    const int M = 64, N = 64, K = 64;
    float* hA = (float*)std::malloc(M * K * sizeof(float));
    float* hB = (float*)std::malloc(K * N * sizeof(float));
    for (int i = 0; i < M * K; ++i) hA[i] = (float)((i * 3) % 13 - 6) * 0.25f;
    for (int i = 0; i < K * N; ++i) hB[i] = (float)((i * 5) % 17 - 8) * 0.25f;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
    gemm_tiled<<<dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE),
                 dim3(TILE, TILE)>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float* hC = (float*)std::malloc(M * N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double)hA[r * K + k] * hB[k * N + c];
            maxdiff = std::fmax(maxdiff, std::fabs(ref - (double)hC[r * N + c]));
        }
    report_maxdiff("smem_blocking_gemm", maxdiff, 1e-3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return finish_check();
}
'''

HARNESSES["strategy:cooperative_groups"] = r'''
int main() {
    const int N = 1024;
    float* h_u = (float*)std::malloc(N * sizeof(float));
    float* h_f = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        h_u[i] = std::sin(0.01f * (float)i) + 0.1f * (float)(i % 7);
        h_f[i] = 0.01f * (float)(i % 11);
    }
    float *d_u = nullptr, *d_f = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_u, h_u, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f, h_f, N * sizeof(float), cudaMemcpyHostToDevice));

    const float h = 0.1f;
    const int iters = 3;
    launch_poisson(d_u, d_f, N, h, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_u, d_u, N * sizeof(float), cudaMemcpyDeviceToHost));

    float* cur = (float*)std::malloc(N * sizeof(float));
    float* nxt = (float*)std::malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) cur[i] = std::sin(0.01f * (float)i) + 0.1f * (float)(i % 7);
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < N; ++i) nxt[i] = cur[i];
        for (int i = 1; i < N - 1; ++i)
            nxt[i] = (cur[i - 1] + cur[i + 1] + h * h * h_f[i]) * 0.5f;
        float* tmp = cur; cur = nxt; nxt = tmp;
    }
    double maxdiff = 0.0;
    for (int i = 0; i < N; ++i)
        maxdiff = std::fmax(maxdiff, std::fabs((double)cur[i] - h_u[i]));
    report_maxdiff("poisson_jacobi", maxdiff, 1e-4);
    cudaFree(d_u); cudaFree(d_f);
    std::free(h_u); std::free(h_f); std::free(cur); std::free(nxt);
    return finish_check();
}
'''
