#include "cuda_model.cuh"
#include <torch/torch.h>
#include <iostream>

void launch_gpu_implementation(void* output, void* input, int in_channels, int out_channels, int kernel_size, int stride, int padding, void* weight, void* bias);

int main() {
    // Configuration parameters
    const int batch_size = 16;
    const int in_channels = 3;
    const int out_channels = 16;
    const int D = 16, H = 32, W = 32;
    const int kernel_size = 3;
    const int stride = 1;
    const int padding = 0;

    // Create input tensor on GPU with fp16
    auto input = torch::randn({batch_size, in_channels, D, H, W}, 
                             torch::dtype(torch::kFloat16).device(torch::kCUDA));

    // Create reference model
    auto conv = torch::nn::Conv3d(
        torch::nn::Conv3dOptions(in_channels, out_channels, kernel_size)
            .stride(stride)
            .padding(padding)
    );
    conv->to(torch::kCUDA, torch::kFloat16);

    // Run reference implementation
    auto x = conv->forward(input);
    x = torch::mish(x);
    auto reference_output = torch::tanh(x);

    // Prepare output tensor for CUDA implementation
    auto output_cuda = torch::empty_like(reference_output);

    // Get raw pointers to tensor data
    void* input_ptr = input.data_ptr<torch::Half>();
    void* output_ptr = output_cuda.data_ptr<torch::Half>();
    void* weight_ptr = conv->weight.data_ptr<torch::Half>();
    void* bias_ptr = conv->bias.data_ptr<torch::Half>();

    // Launch CUDA kernel implementation
    launch_gpu_implementation(output_ptr, input_ptr, in_channels, out_channels, 
                             kernel_size, stride, padding, weight_ptr, bias_ptr);

    // Verify results with fp16 tolerance
    if (torch::allclose(reference_output, output_cuda, /*rtol=*/1e-1, /*atol=*/1e-1)) {
        std::cout << "passed" << std::endl;
    } else {
        std::cout << "failed" << std::endl;
    }

    return 0;
}
