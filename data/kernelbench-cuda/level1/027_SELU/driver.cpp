#include <torch/torch.h>
#include <ATen/ATen.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the launch_gpu_implementation function
void launch_gpu_implementation(void* output, void* input, int64_t batch_size, int64_t dim);

int main() {
    // Set device to CUDA
    torch::Device device(torch::kCUDA);

    // Input dimensions
    const int64_t batch_size = 16;
    const int64_t dim = 16384;

    // Create input tensor on GPU with fp16
    torch::Tensor x = torch::randn({batch_size, dim}, torch::dtype(torch::kHalf).device(device));

    // Reference implementation using libtorch (SELU activation)
    torch::Tensor ref_output = torch::selu(x);

    // Allocate output tensor for CUDA implementation
    torch::Tensor gpu_output = torch::empty_like(ref_output);

    // Launch CUDA implementation
    launch_gpu_implementation(
        gpu_output.data_ptr<at::Half>(),
        x.data_ptr<at::Half>(),
        batch_size,
        dim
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
