#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

__global__ void fused_gelu_mul_float4_kernel(const float4* __restrict__ gate, float4* __restrict__ up_out, int total_vecs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_vecs) {
        float4 g_vec = gate[idx];
        float4 u_vec = up_out[idx];

        __nv_bfloat162* g_half2 = reinterpret_cast<__nv_bfloat162*>(&g_vec);
        __nv_bfloat162* u_half2 = reinterpret_cast<__nv_bfloat162*>(&u_vec);

        float4 out_vec;
        __nv_bfloat162* out_half2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);

        const float c1 = 0.7978845608028654f;
        const float c2 = 0.044715f;

        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 g_f2 = __bfloat1622float2(g_half2[i]);
            float2 u_f2 = __bfloat1622float2(u_half2[i]);

            float g_x = g_f2.x;
            float g_y = g_f2.y;

            float inner_x = c1 * (g_x + c2 * g_x * g_x * g_x);
            float inner_y = c1 * (g_y + c2 * g_y * g_y * g_y);

            float act_x = 0.5f * g_x * (1.0f + tanhf(inner_x));
            float act_y = 0.5f * g_y * (1.0f + tanhf(inner_y));

            float out_x = act_x * u_f2.x;
            float out_y = act_y * u_f2.y;

            out_half2[i] = __floats2bfloat162_rn(out_x, out_y);
        }

        up_out[idx] = out_vec;
    }
}

torch::Tensor run(
    torch::Tensor x, 
    torch::Tensor gate_proj, 
    torch::Tensor up_proj
) {
    auto gate_out = at::linear(x, gate_proj);
    auto up_out = at::linear(x, up_proj);

    int batch_size = x.size(0);
    int seq_len = x.size(1);
    int intermediate_size = gate_proj.size(0);

    int total_elements = batch_size * seq_len * intermediate_size;
    int total_vecs = total_elements / 8;

    int threads = 256;
    int blocks = (total_vecs + threads - 1) / threads;

    fused_gelu_mul_float4_kernel<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(gate_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<float4*>(up_out.data_ptr<at::BFloat16>()),
        total_vecs
    );

    return up_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "Fused Gate and Up Projection with SwiGLU");
}