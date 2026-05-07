#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tuple>

__inline__ __device__ float blockReduceSum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / 32)) ? shared[lane] : 0.0f;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset /= 2)
            val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void fused_rmsnorm_backward_kernel(
    const __nv_bfloat16* __restrict__ grad_output,
    const float* __restrict__ normalized,
    const float* __restrict__ rstd,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ grad_hidden_states,
    __nv_bfloat16* __restrict__ grad_residual,
    float* __restrict__ grad_weight,
    int M,
    int hidden_size
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int iters = (hidden_size + blockDim.x - 1) / blockDim.x;

    float local_sum = 0.0f;
    
    float go_cache[16];
    float nv_cache[16];
    float wv_cache[16];

    int row_offset = row * hidden_size;

    #pragma unroll
    for (int k = 0; k < iters; ++k) {
        int col = k * blockDim.x + tid;
        if (col < hidden_size) {
            float go = __bfloat162float(grad_output[row_offset + col]);
            float nv = normalized[row_offset + col];
            float wv = weight[col];

            go_cache[k] = go;
            nv_cache[k] = nv;
            wv_cache[k] = wv;

            float gn = go * wv;
            local_sum += gn * nv;

            atomicAdd(&grad_weight[col], go * nv);
        }
    }

    float block_sum = blockReduceSum(local_sum);
    __shared__ float smem_mean;
    if (tid == 0) {
        smem_mean = block_sum / hidden_size;
    }
    __syncthreads();

    float mean = smem_mean;
    float rstd_val = rstd[row];

    #pragma unroll
    for (int k = 0; k < iters; ++k) {
        int col = k * blockDim.x + tid;
        if (col < hidden_size) {
            float go = go_cache[k];
            float nv = nv_cache[k];
            float wv = wv_cache[k];

            float gn = go * wv;
            float gx = rstd_val * (gn - mean * nv);

            __nv_bfloat16 gx_bf16 = __float2bfloat16(gx);
            grad_hidden_states[row_offset + col] = gx_bf16;
            grad_residual[row_offset + col] = gx_bf16;
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> run(
    torch::Tensor grad_output, 
    torch::Tensor x, 
    torch::Tensor normalized, 
    torch::Tensor rstd, 
    torch::Tensor weight
) {
    int batch_size = grad_output.size(0);
    int seq_len = grad_output.size(1);
    int hidden_size = grad_output.size(2);
    int M = batch_size * seq_len;

    auto options_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(grad_output.device());
    auto options_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(grad_output.device());

    torch::Tensor grad_hidden_states = torch::empty({batch_size, seq_len, hidden_size}, options_bf16);
    torch::Tensor grad_residual = torch::empty({batch_size, seq_len, hidden_size}, options_bf16);
    torch::Tensor grad_weight = torch::zeros({hidden_size}, options_f32);

    int threads = 256;
    int blocks = M;

    fused_rmsnorm_backward_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(grad_output.data_ptr<at::BFloat16>()),
        normalized.data_ptr<float>(),
        rstd.data_ptr<float>(),
        weight.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(grad_hidden_states.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(grad_residual.data_ptr<at::BFloat16>()),
        grad_weight.data_ptr<float>(),
        M,
        hidden_size
    );

    return std::make_tuple(grad_hidden_states, grad_residual, grad_weight);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}