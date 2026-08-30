#include <torch/torch.h>
#include <cuda_runtime.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the CUDA kernel launcher
void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t N
);

int main() {
    // Set default dtype to float16
    torch::Dtype default_dtype = torch::kFloat16;
    int64_t N = 2048;

    // Allocate inputs on GPU with float16 dtype
    torch::Tensor A = torch::randn({N, N}, torch::TensorOptions().dtype(default_dtype).device(torch::kCUDA));
    torch::Tensor B = torch::randn({N, N}, torch::TensorOptions().dtype(default_dtype).device(torch::kCUDA));

    // Reference implementation using libtorch
    torch::Tensor ref_output = torch::matmul(A, B);

    // Allocate output tensor for GPU implementation
    torch::Tensor gpu_output = torch::zeros_like(ref_output);

    // Launch the custom CUDA kernel
    launch_gpu_implementation(
        gpu_output.data_ptr(),
        A.data_ptr(),
        B.data_ptr(),
        N
    );

    // Compare outputs using torch::allclose with rtol=1e-1, atol=1e-1 for fp16
    bool passed = torch::allclose(gpu_output, ref_output, /*rtol=*/1e-1, /*atol=*/1e-1);

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
