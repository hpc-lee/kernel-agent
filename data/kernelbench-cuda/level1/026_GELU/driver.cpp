#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the GPU implementation of GELU.
// The inputs and outputs are raw pointers to GPU memory (float16).
void launch_gpu_implementation(
    void* output,         // Output tensor (float16), shape: [batch_size, dim]
    void* input,          // Input tensor (float16), shape: [batch_size, dim]
    int64_t batch_size,   // Batch size (16)
    int64_t dim           // Feature dimension (16384)
);

int main() {
    // Set device to CUDA
    torch::Device device(torch::kCUDA);

    // Data type: float16
    torch::Dtype dtype = torch::kFloat16;
    float rtol = 1e-1f, atol = 1e-1f;

    int64_t batch_size = 16;
    int64_t dim = 16384;

    // Generate input tensor on CUDA with float16
    torch::Tensor input = torch::randn({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference output using libtorch GELU
    torch::Tensor ref_output = torch::nn::functional::gelu(input);

    // Allocate output tensor for GPU kernel (float16, CUDA)
    torch::Tensor output = torch::empty_like(ref_output);

    // Call GPU implementation (pass raw pointers)
    launch_gpu_implementation(
        output.data_ptr<void>(),
        input.data_ptr<void>(),
        batch_size,
        dim
    );

    // Compare outputs
    bool is_close = torch::allclose(output, ref_output, rtol, atol);

    if (is_close) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
