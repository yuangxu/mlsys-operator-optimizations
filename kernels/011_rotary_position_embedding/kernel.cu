#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__global__ void rope_llama3_kernel(
    const int64_t* __restrict__ position_ids,
    const float* __restrict__ inv_freq,
    const float attention_scaling,
    __nv_bfloat162* __restrict__ out,
    const int batch_size,
    const int seq_len,
    const int head_dim
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;

    if (d < head_dim) {
        int half_head_dim = head_dim >> 1;
        int half_d = (d < half_head_dim) ? d : (d - half_head_dim);

        int64_t pos = position_ids[b * seq_len + s];
        float freq = inv_freq[half_d] * static_cast<float>(pos);

        float sin_val, cos_val;
        sincosf(freq, &sin_val, &cos_val);

        cos_val *= attention_scaling;
        sin_val *= attention_scaling;

        float2 res_f2 = make_float2(cos_val, sin_val);
        __nv_bfloat162 res_bf162 = __float22bfloat162_rn(res_f2);

        int64_t out_idx = (static_cast<int64_t>(b) * seq_len + s) * head_dim + d;
        out[out_idx] = res_bf162;
    }
}

torch::Tensor run(
    torch::Tensor position_ids,
    torch::Tensor inv_freq,
    float attention_scaling
) {
    int batch_size = position_ids.size(0);
    int seq_len = position_ids.size(1);
    int half_head_dim = inv_freq.size(0);
    int head_dim = half_head_dim * 2;

    auto options = torch::TensorOptions()
        .dtype(torch::kBFloat16)
        .device(position_ids.device());
    torch::Tensor cos_sin = torch::empty({batch_size, seq_len, head_dim, 2}, options);

    dim3 threads(head_dim);
    dim3 blocks(seq_len, batch_size);

    rope_llama3_kernel<<<blocks, threads>>>(
        position_ids.data_ptr<int64_t>(),
        inv_freq.data_ptr<float>(),
        attention_scaling,
        reinterpret_cast<__nv_bfloat162*>(cos_sin.data_ptr<at::BFloat16>()),
        batch_size,
        seq_len,
        head_dim
    );

    return cos_sin;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}