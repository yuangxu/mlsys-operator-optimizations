#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_bias_gelu_float4_kernel(float4* __restrict__ out, const float4* __restrict__ bias, int total_vecs, int N_vecs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_vecs) {
        int col_vec = idx % N_vecs;
        
        float4 v = out[idx];
        float4 b = bias[col_vec];

        float v0 = v.x + b.x;
        float v1 = v.y + b.y;
        float v2 = v.z + b.z;
        float v3 = v.w + b.w;

        const float c1 = 0.7978845608028654f;
        const float c2 = 0.044715f;

        float inner0 = c1 * (v0 + c2 * v0 * v0 * v0);
        float inner1 = c1 * (v1 + c2 * v1 * v1 * v1);
        float inner2 = c1 * (v2 + c2 * v2 * v2 * v2);
        float inner3 = c1 * (v3 + c2 * v3 * v3 * v3);

        v.x = 0.5f * v0 * (1.0f + tanhf(inner0));
        v.y = 0.5f * v1 * (1.0f + tanhf(inner1));
        v.z = 0.5f * v2 * (1.0f + tanhf(inner2));
        v.w = 0.5f * v3 * (1.0f + tanhf(inner3));

        out[idx] = v;
    }
}

torch::Tensor run(
    torch::Tensor hidden_states,
    torch::Tensor fc1_weight,
    torch::Tensor fc1_bias,
    torch::Tensor fc2_weight,
    torch::Tensor fc2_bias) {
    
    auto x1 = at::linear(hidden_states, fc1_weight);

    int batch_size = hidden_states.size(0);
    int seq_len = hidden_states.size(1);
    int mlp_hidden_dim = fc1_weight.size(0);

    int M = batch_size * seq_len;
    int N_vecs = mlp_hidden_dim / 4;
    int total_vecs = M * N_vecs;

    int threads = 256;
    int blocks = (total_vecs + threads - 1) / threads;

    fused_bias_gelu_float4_kernel<<<blocks, threads>>>(
        reinterpret_cast<float4*>(x1.data_ptr<float>()),
        reinterpret_cast<const float4*>(fc1_bias.data_ptr<float>()),
        total_vecs, N_vecs
    );

    auto output = at::linear(x1, fc2_weight, fc2_bias);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}