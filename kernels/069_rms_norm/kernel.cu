#include <torch/extension.h>
#include <cuda_bf16.h>

__global__ void rms_norm_fused_l2_vectorized_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    float eps,
    __nv_bfloat16* __restrict__ output,
    int hidden_size)
{
    const int offset = blockIdx.x * hidden_size;
    extern __shared__ float sdata[];

    float sum_sq = 0.0f;

    if (hidden_size % 8 == 0) {
        const float4* h_ptr = reinterpret_cast<const float4*>(hidden_states + offset);
        const float4* r_ptr = reinterpret_cast<const float4*>(residual + offset);
        int num_vec = hidden_size / 8;

        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            float4 h_v = h_ptr[i];
            float4 r_v = r_ptr[i];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h_v);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_v);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 h_f = __bfloat1622float2(h2[j]);
                float2 r_f = __bfloat1622float2(r2[j]);
                float x0 = h_f.x + r_f.x;
                float x1 = h_f.y + r_f.y;
                sum_sq += x0 * x0 + x1 * x1;
            }
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            float h = __bfloat162float(hidden_states[offset + i]);
            float r = __bfloat162float(residual[offset + i]);
            float x = h + r;
            sum_sq += x * x;
        }
    }

    unsigned int mask = 0xffffffff;
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        sum_sq += __shfl_down_sync(mask, sum_sq, step);
    }

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        sdata[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane_id < (blockDim.x / 32)) ? sdata[lane_id] : 0.0f;
        #pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            sum_sq += __shfl_down_sync(mask, sum_sq, step);
        }
        if (lane_id == 0) {
            sdata[0] = sum_sq;
        }
    }
    __syncthreads();

    float variance = sdata[0] / hidden_size;
    float inv_rms = rsqrtf(variance + eps);

    if (hidden_size % 8 == 0) {
        const float4* h_ptr = reinterpret_cast<const float4*>(hidden_states + offset);
        const float4* r_ptr = reinterpret_cast<const float4*>(residual + offset);
        const float4* w_ptr = reinterpret_cast<const float4*>(weight);
        float4* out_ptr = reinterpret_cast<float4*>(output + offset);
        int num_vec = hidden_size / 8;

        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            float4 h_v = h_ptr[i];
            float4 r_v = r_ptr[i];
            float4 w_v = w_ptr[i];
            float4 out_v;

            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h_v);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_v);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_v);
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_v);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 h_f = __bfloat1622float2(h2[j]);
                float2 r_f = __bfloat1622float2(r2[j]);
                float2 w_f = __bfloat1622float2(w2[j]);
                float x0 = h_f.x + r_f.x;
                float x1 = h_f.y + r_f.y;
                float norm0 = x0 * inv_rms * w_f.x;
                float norm1 = x1 * inv_rms * w_f.y;
                out2[j] = __floats2bfloat162_rn(norm0, norm1);
            }

            out_ptr[i] = out_v;
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            float h = __bfloat162float(hidden_states[offset + i]);
            float r = __bfloat162float(residual[offset + i]);
            float w = __bfloat162float(weight[i]);

            float x = h + r;
            float normalized = x * inv_rms;
            float out_val = normalized * w;
            output[offset + i] = __float2bfloat16_rn(out_val);
        }
    }
}

void run(torch::Tensor hidden_states,
         torch::Tensor residual,
         torch::Tensor weight,
         float eps,
         torch::Tensor output)
{
    int64_t batch_size = hidden_states.size(0);
    int64_t seq_len = hidden_states.size(1);
    int64_t hidden_size = hidden_states.size(2);

    int num_rows = batch_size * seq_len;
    int num_threads = 256;

    dim3 grid(num_rows);
    dim3 block(num_threads);
    size_t shared_mem = (num_threads / 32) * sizeof(float);

    rms_norm_fused_l2_vectorized_kernel<<<grid, block, shared_mem>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        eps,
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        (int)hidden_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}