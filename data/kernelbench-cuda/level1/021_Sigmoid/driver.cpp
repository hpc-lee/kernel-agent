#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the CUDA kernel launch function
void launch_gpu_implementation(
    void* output,           // Output tensor (float16, GPU memory)
    void* input,            // Input tensor (float16, GPU memory)
    int64_t batch_size,     // Batch size
    int64_t dim             // Dimension
);

int main() {
    // Set the default dtype to float16 for all tensors
    torch::Dtype dtype = torch::kFloat16;
    torch::Device device(torch::kCUDA);

    // Model parameters
    const int64_t batch_size = 16;
    const int64_t dim = 16384;

    // Generate random input tensor on GPU with float16 dtype
    torch::Tensor input = torch::randn({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference implementation using libtorch
    torch::Tensor ref_output = torch::sigmoid(input);

    // Allocate output tensor for CUDA kernel
    torch::Tensor output = torch::empty({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Launch the CUDA kernel implementation
    launch_gpu_implementation(
        output.data_ptr(),    // void* output
        input.data_ptr(),     // void* input
        batch_size,
        dim
    );

    // Compare outputs using torch::allclose with fp16 tolerances
    bool passed = torch::allclose(output, ref_output, /*rtol=*/1e-1, /*atol=*/1e-1);

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
