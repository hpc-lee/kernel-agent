#include <torch/torch.h>
#include <iostream>
#include <vector>
#include "cuda_model.cuh"

// Declaration for GPU implementation
void launch_gpu_implementation(
    void* output, 
    void* input, 
    int64_t batch_size, 
    int64_t dim
);

int main() {
    // Set device and dtype
    torch::Device device(torch::kCUDA);
    torch::Dtype dtype = torch::kFloat16;

    // Problem dimensions
    int64_t batch_size = 16;
    int64_t dim = 16384;

    // Generate input tensor on GPU with fp16 type
    torch::Tensor x = torch::randn({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference output using torch::relu
    torch::Tensor ref_output = torch::relu(x);

    // Allocate output tensor for CUDA kernel
    torch::Tensor output = torch::empty_like(ref_output);

    // Call the CUDA kernel (pass raw pointers)
    launch_gpu_implementation(
        output.data_ptr(),              // output
        x.data_ptr(),                   // input
        batch_size,
        dim
    );

    // Compare output with reference using torch::allclose (rtol/atol = 1e-1 for fp16)
    bool is_close = torch::allclose(
        output, ref_output, /*rtol=*/1e-1, /*atol=*/1e-1
    );

    if (is_close) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
