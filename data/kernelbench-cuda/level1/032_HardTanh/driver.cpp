#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the GPU implementation
void launch_gpu_implementation(void* output, void* input, int64_t batch_size, int64_t dim);

// Main test code
int main() {
    // Set device and dtype
    torch::Device device(torch::kCUDA);
    torch::Dtype dtype = torch::kFloat16;

    // Model parameters
    constexpr int64_t batch_size = 16;
    constexpr int64_t dim = 16384;

    // Generate random input on GPU with fp16 dtype
    torch::Tensor x = torch::randn({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference implementation using libtorch
    torch::Tensor ref_output = torch::nn::functional::hardtanh(x, 
        torch::nn::functional::HardtanhFuncOptions().min_val(-1.0).max_val(1.0)
    );

    // Allocate output tensor for CUDA kernel
    torch::Tensor gpu_output = torch::empty_like(ref_output);

    // Launch custom CUDA kernel (passing pointers)
    launch_gpu_implementation(
        gpu_output.data_ptr(), 
        x.data_ptr(), 
        batch_size, 
        dim
    );

    // Compare outputs using torch::allclose with rtol=1e-1, atol=1e-1 for fp16
    bool passed = torch::allclose(
        gpu_output, ref_output, /*rtol=*/1e-1, /*atol=*/1e-1
    );

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
