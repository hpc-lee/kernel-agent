#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the CUDA implementation
void launch_gpu_implementation(
    void* output,           // Output tensor pointer, shape (N, N), fp16, CUDA
    void* input_A,          // Input A tensor pointer, shape (N, N), fp16, CUDA
    void* input_B,          // Input B tensor pointer, shape (N, N), fp16, CUDA
    int64_t N               // Matrix size
);

int main() {
    torch::Dtype dtype = torch::kHalf;
    torch::Device device(torch::kCUDA);

    const int64_t N = 4096;

    // Generate upper triangular input matrices on GPU
    torch::Tensor A = torch::triu(torch::randn({N, N}, torch::TensorOptions().dtype(dtype).device(device)));
    torch::Tensor B = torch::triu(torch::randn({N, N}, torch::TensorOptions().dtype(dtype).device(device)));

    // Reference output using libtorch: C_ref = triu(matmul(A, B))
    torch::Tensor C_ref = torch::triu(torch::matmul(A, B));

    // Allocate output tensor for CUDA kernel and fill with a value that will never match the reference
    torch::Tensor C_cuda = torch::full({N, N}, -7777.0, torch::TensorOptions().dtype(dtype).device(device));

    // Synchronize before calling the kernel (just in case)
    torch::cuda::synchronize();

    // Launch the CUDA implementation
    launch_gpu_implementation(
        C_cuda.data_ptr(),    // output
        A.data_ptr(),         // input_A
        B.data_ptr(),         // input_B
        N                     // size
    );

    // Synchronize after kernel launch to ensure all operations are completed
    torch::cuda::synchronize();

    // Compare outputs using torch::allclose (rtol=1e-1, atol=1e-1 for fp16)
    bool passed = torch::allclose(C_cuda, C_ref, /*rtol=*/1e-1, /*atol=*/1e-1);

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
        // Optionally print max absolute difference for debugging
        auto max_diff = (C_cuda - C_ref).abs().max().item<float>();
        std::cout << "Max absolute difference: " << max_diff << std::endl;
    }

    return 0;
}