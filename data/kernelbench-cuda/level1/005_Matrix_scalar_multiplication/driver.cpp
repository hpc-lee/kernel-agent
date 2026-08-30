#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration of the GPU implementation
void launch_gpu_implementation(
    void* output,
    void* input,
    float s,
    int64_t M,
    int64_t N
);

int main() {
    // Set the default dtype to float16 for all tensors
    torch::Dtype dtype = torch::kFloat16;
    torch::Device device(torch::kCUDA);

    // Model parameters
    const int64_t M = 16384;
    const int64_t N = 4096;
    const float s = 3.14f;

    // Generate random input on GPU with fp16
    torch::Tensor A = torch::randn({M, N}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference output using libtorch (on GPU)
    torch::Tensor ref_output = A * s; // (M, N) * scalar

    // Output tensor for GPU kernel
    torch::Tensor gpu_output = torch::empty_like(ref_output);

    // Call the GPU implementation
    launch_gpu_implementation(
        gpu_output.data_ptr(),    // output
        A.data_ptr(),             // input
        s,                        // scalar
        M,                        // rows
        N                         // cols
    );

    // Compare results
    double rtol = 1e-1, atol = 1e-1; // fp16 tolerance
    bool passed = torch::allclose(gpu_output, ref_output, rtol, atol);

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
