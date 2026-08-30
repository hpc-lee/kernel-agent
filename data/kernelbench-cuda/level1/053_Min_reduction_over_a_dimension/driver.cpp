#include <torch/torch.h>
#include <iostream>
#include <vector>
#include "cuda_model.cuh"

// Declaration for the GPU implementation
void launch_gpu_implementation(
    void* output,
    void* input,
    int64_t dim,
    int64_t batch_size,
    int64_t dim1,
    int64_t dim2
);

int main() {
    // Set the default dtype to float16 (Half)
    torch::Dtype dtype = torch::kFloat16;

    // Model parameters
    int64_t batch_size = 16;
    int64_t dim1 = 256;
    int64_t dim2 = 256;
    int64_t reduce_dim = 1; // Example, change as needed

    // Create input on GPU
    torch::Tensor input = torch::randn({batch_size, dim1, dim2}, torch::TensorOptions().dtype(dtype).device(torch::kCUDA));

    // Reference output using libtorch (min reduction over the specified dimension)
    torch::Tensor ref_output = std::get<0>(torch::min(input, /*dim=*/reduce_dim));

    // Prepare output tensor for GPU kernel (same shape as ref_output)
    torch::Tensor gpu_output = torch::empty_like(ref_output, torch::TensorOptions().device(torch::kCUDA));

    // Call GPU implementation
    launch_gpu_implementation(
        gpu_output.data_ptr(),
        input.data_ptr(),
        reduce_dim,
        batch_size,
        dim1,
        dim2
    );

    // Compare outputs using torch::allclose with rtol/atol for fp16
    bool passed = torch::allclose(
        gpu_output, ref_output,
        /*rtol=*/1e-1, /*atol=*/1e-1
    );

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
