#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void rope_inv_freq_kernel(float rope_theta, float* __restrict__ inv_freq) {
    int tid = threadIdx.x;
    if (tid < 64) {
        float exponent = static_cast<float>(tid * 2) / 128.0f;
        inv_freq[tid] = 1.0f / powf(rope_theta, exponent);
    }
}

torch::Tensor run(float rope_theta) {
    const int half_head_dim = 64;

    auto options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(torch::kCUDA);
    
    torch::Tensor inv_freq = torch::empty({half_head_dim}, options);

    rope_inv_freq_kernel<<<1, half_head_dim>>>(rope_theta, inv_freq.data_ptr<float>());

    return inv_freq;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}