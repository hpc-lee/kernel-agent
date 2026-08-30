#include <torch/torch.h>
#include <iostream>
#include "cuda_model.cuh"

// Declaration for the GPU implementation
void launch_gpu_implementation(void* output, void* input, int64_t batch_size, int64_t dim);

// Helper function for L1 normalization (reference implementation)
torch::Tensor l1_normalize(const torch::Tensor& x) {
    // x: [batch_size, dim]
    // L1 norm along dim=1
    return x / torch::sum(torch::abs(x), /*dim=*/1, /*keepdim=*/true);
}

int main() {
    // Set the default dtype to float16 for all tensors
    torch::Dtype dtype = torch::kFloat16;
    torch::Device device(torch::kCUDA);

    // Model input dimensions
    const int64_t batch_size = 16;
    const int64_t dim = 16384;

    // Generate input tensor on GPU with float16 dtype
    torch::Tensor x = torch::randn({batch_size, dim}, torch::TensorOptions().dtype(dtype).device(device));

    // Reference output using libtorch (L1 normalization)
    torch::Tensor ref_output = l1_normalize(x);

    // Allocate tensor for GPU implementation output
    torch::Tensor gpu_output = torch::empty_like(ref_output);

    // Call the GPU implementation (pass pointers to device data)
    launch_gpu_implementation(
        gpu_output.data_ptr(),         // output
        x.data_ptr(),                  // input
        batch_size,
        dim
    );

    // Compare outputs using torch::allclose (rtol, atol depend on dtype)
    double rtol = 1e-1;
    double atol = 1e-1;

    bool passed = torch::allclose(gpu_output, ref_output, rtol, atol);

    if (passed) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
