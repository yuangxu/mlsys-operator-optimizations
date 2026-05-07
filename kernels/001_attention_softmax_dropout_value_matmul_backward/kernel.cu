#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tuple>

__global__ void dropout_softmax_backward_kernel_fp32(
    const float* __restrict__ grad_attn_weights_dropped,
    const __nv_bfloat16* __restrict__ attn_weights,
    const bool* __restrict__ dropout_mask,
    __nv_bfloat16* __restrict__ grad_attn_scores,
    float dropout_scale,
    int K,
    int total_rows
) {
    int row = blockIdx.x;
    if (row >= total_rows) return;

    int tid = threadIdx.x;
    int warp_size = 32;

    const float* grad_awd_row = grad_attn_weights_dropped + row * K;
    const __nv_bfloat16* aw_row = attn_weights + row * K;
    const bool* mask_row = dropout_mask + row * K;
    __nv_bfloat16* grad_as_row = grad_attn_scores + row * K;

    float local_sum = 0.0f;

    for (int i = tid; i < K; i += blockDim.x) {
        float g_awd = grad_awd_row[i];
        float aw = __bfloat162float(aw_row[i]);
        bool m = mask_row[i];

        float g_aw = g_awd;
        if (dropout_scale > 0.0f) {
            g_aw = m ? (g_awd * dropout_scale) : 0.0f;
        }

        local_sum += g_aw * aw;
    }

    __shared__ float shared_sum[32];
    int lane = tid % warp_size;
    int wid = tid / warp_size;

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    if (lane == 0) {
        shared_sum[wid] = local_sum;
    }
    __syncthreads();

    local_sum = (tid < (blockDim.x / warp_size)) ? shared_sum[lane] : 0.0f;

    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
        }
    }
    __syncthreads();

    if (tid == 0) {
        shared_sum[0] = local_sum;
    }
    __syncthreads();

    float total_sum = shared_sum[0];

    for (int i = tid; i < K; i += blockDim.x) {
        float g_awd = grad_awd_row[i];
        float aw = __bfloat162float(aw_row[i]);
        bool m = mask_row[i];

        float g_aw = g_awd;
        if (dropout_scale > 0.0f) {
            g_aw = m ? (g_awd * dropout_scale) : 0.0f;
        }

        float grad_as = aw * (g_aw - total_sum);
        grad_as_row[i] = __float2bfloat16(grad_as);
    }
}

std::tuple<torch::Tensor, torch::Tensor> run(
    torch::Tensor grad_attn_output,
    torch::Tensor attn_weights,
    torch::Tensor attn_weights_dropped,
    torch::Tensor value_states,
    torch::Tensor dropout_mask,
    float attention_dropout
) {
    int batch_size = grad_attn_output.size(0);
    int seq_len_q = grad_attn_output.size(1);
    int num_attention_heads = grad_attn_output.size(2);
    int head_dim = grad_attn_output.size(3);

    int num_key_value_heads = value_states.size(1);
    int seq_len_kv = value_states.size(2);
    int num_key_value_groups = num_attention_heads / num_key_value_heads;

    auto vs_expanded = value_states;
    if (num_key_value_groups > 1) {
        vs_expanded = value_states.unsqueeze(2).expand(
            {batch_size, num_key_value_heads, num_key_value_groups, seq_len_kv, head_dim}
        ).reshape({batch_size, num_attention_heads, seq_len_kv, head_dim});
    }

    auto grad_attn_output_f32 = grad_attn_output.transpose(1, 2).to(torch::kFloat32); 
    auto vs_expanded_f32 = vs_expanded.to(torch::kFloat32).transpose(-2, -1);         

    auto grad_attn_weights_dropped = at::matmul(grad_attn_output_f32, vs_expanded_f32).contiguous();

    auto grad_attn_scores = torch::empty_like(attn_weights, at::MemoryFormat::Contiguous);
    auto attn_weights_c = attn_weights.contiguous();
    auto dropout_mask_c = dropout_mask.contiguous();

    float dropout_scale = attention_dropout > 0.0f ? (1.0f / (1.0f - attention_dropout)) : 0.0f;
    int total_rows = batch_size * num_attention_heads * seq_len_q;
    int K_dim = seq_len_kv;

    int threads = 256;
    int blocks = total_rows;

    dropout_softmax_backward_kernel_fp32<<<blocks, threads>>>(
        grad_attn_weights_dropped.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(attn_weights_c.data_ptr<at::BFloat16>()),
        dropout_mask_c.data_ptr<bool>(),
        reinterpret_cast<__nv_bfloat16*>(grad_attn_scores.data_ptr<at::BFloat16>()),
        dropout_scale,
        K_dim,
        total_rows
    );

    auto attn_weights_dropped_f32 = attn_weights_dropped.to(torch::kFloat32).transpose(-2, -1);
    auto grad_v_expanded_f32 = at::matmul(attn_weights_dropped_f32, grad_attn_output_f32);

    torch::Tensor grad_value_states;
    if (num_key_value_groups > 1) {
        grad_value_states = grad_v_expanded_f32.reshape(
            {batch_size, num_key_value_heads, num_key_value_groups, seq_len_kv, head_dim}
        ).sum(2);
    } else {
        grad_value_states = grad_v_expanded_f32;
    }
    
    grad_value_states = grad_value_states.to(torch::kBFloat16);

    return std::make_tuple(grad_attn_scores, grad_value_states);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}