#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__global__ void fused_post_norm_residual_kernel(
    const __nv_bfloat16* __restrict__ sublayer_output,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    float eps,
    int hidden_size
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    int offset = row * hidden_size + tid * 8;
    int w_offset = tid * 8;

    float sum_sq = 0.0f;
    float vals[8];

    if (w_offset < hidden_size) {
        float4 s_out_f4 = reinterpret_cast<const float4*>(sublayer_output + offset)[0];
        __nv_bfloat162* s_out_bf162 = reinterpret_cast<__nv_bfloat162*>(&s_out_f4);

        #pragma unroll
        for(int i = 0; i < 4; i++) {
            float2 f2 = __bfloat1622float2(s_out_bf162[i]);
            vals[i*2]   = f2.x;
            vals[i*2+1] = f2.y;
            sum_sq += f2.x * f2.x + f2.y * f2.y;
        }
    }

    float warp_sum = sum_sq;
    #pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        warp_sum += __shfl_xor_sync(0xffffffff, warp_sum, mask);
    }

    __shared__ float shared_sum[16];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) {
        shared_sum[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane_id < 16) ? shared_sum[lane_id] : 0.0f;
        #pragma unroll
        for (int mask = 8; mask > 0; mask /= 2) {
            block_sum += __shfl_xor_sync(0xffffffff, block_sum, mask);
        }
        if (lane_id == 0) {
            shared_sum[0] = block_sum;
        }
    }
    __syncthreads();

    float rsqrt_var = rsqrtf((shared_sum[0] / static_cast<float>(hidden_size)) + eps);

    if (w_offset < hidden_size) {
        float4 res_f4 = reinterpret_cast<const float4*>(residual + offset)[0];
        __nv_bfloat162* res_bf162 = reinterpret_cast<__nv_bfloat162*>(&res_f4);

        float4 w_f4 = reinterpret_cast<const float4*>(weight + w_offset)[0];
        __nv_bfloat162* w_bf162 = reinterpret_cast<__nv_bfloat162*>(&w_f4);

        float4 out_f4;
        __nv_bfloat162* out_bf162 = reinterpret_cast<__nv_bfloat162*>(&out_f4);

        #pragma unroll
        for(int i = 0; i < 4; i++) {
            float2 r_f2 = __bfloat1622float2(res_bf162[i]);
            float2 w_f2 = __bfloat1622float2(w_bf162[i]);

            float out_x = r_f2.x + (vals[i*2] * rsqrt_var * w_f2.x);
            float out_y = r_f2.y + (vals[i*2+1] * rsqrt_var * w_f2.y);

            out_bf162[i] = __floats2bfloat162_rn(out_x, out_y);
        }

        reinterpret_cast<float4*>(output + offset)[0] = out_f4;
    }
}

torch::Tensor run(
    torch::Tensor sublayer_output, 
    torch::Tensor residual, 
    torch::Tensor weight, 
    float eps
) {
    int batch_size = sublayer_output.size(0);
    int seq_len = sublayer_output.size(1);
    int hidden_size = sublayer_output.size(2);

    auto output = torch::empty_like(residual);

    int rows = batch_size * seq_len;
    dim3 grid(rows);
    dim3 block(512);

    fused_post_norm_residual_kernel<<<grid, block>>>(
        reinterpret_cast<const __nv_bfloat16*>(sublayer_output.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        eps,
        hidden_size
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}