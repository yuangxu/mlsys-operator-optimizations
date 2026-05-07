#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tuple>

__global__ void fused_cos_sin_kernel(
    const float* __restrict__ freqs,
    __nv_bfloat16* __restrict__ cos_out,
    __nv_bfloat16* __restrict__ sin_out,
    float attention_scaling,
    int total_input_elements,
    int half_head_dim
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < total_input_elements; i += stride) {
        int token_idx = i / half_head_dim;
        int freq_idx = i % half_head_dim;
        float f = freqs[i];
        float s, c;
        sincosf(f, &s, &c);
        c *= attention_scaling;
        s *= attention_scaling;
        __nv_bfloat16 b_c = __float2bfloat16(c);
        __nv_bfloat16 b_s = __float2bfloat16(s);
        int out_idx1 = token_idx * (half_head_dim * 2) + freq_idx;
        int out_idx2 = out_idx1 + half_head_dim;
        cos_out[out_idx1] = b_c;
        sin_out[out_idx1] = b_s;
        
        cos_out[out_idx2] = b_c;
        sin_out[out_idx2] = b_s;
    }
}

std::tuple<torch::Tensor, torch::Tensor> run(torch::Tensor freqs, float attention_scaling) {
    int batch_size = freqs.size(0);
    int seq_len = freqs.size(1);
    int half_head_dim = freqs.size(2);
    int head_dim = half_head_dim * 2;
    int total_input_elements = batch_size * seq_len * half_head_dim;

    auto options = torch::TensorOptions()
        .dtype(torch::kBFloat16)
        .device(freqs.device());
    
    torch::Tensor cos_out = torch::empty({batch_size, seq_len, head_dim}, options);
    torch::Tensor sin_out = torch::empty({batch_size, seq_len, head_dim}, options);

    int threads = 256;
    int blocks = (total_input_elements + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;

    fused_cos_sin_kernel<<<blocks, threads>>>(
        freqs.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(cos_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(sin_out.data_ptr<at::BFloat16>()),
        attention_scaling,
        total_input_elements,
        half_head_dim
    );

    return std::make_tuple(cos_out, sin_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}