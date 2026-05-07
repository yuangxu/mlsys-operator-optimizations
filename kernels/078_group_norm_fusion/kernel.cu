#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// GroupNorm NCHW, block per (n, group).

__device__ float block_reduce_sum(float val, float* __restrict__ shared) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        val += __shfl_down_sync(mask, val, step);
    }
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();
    const int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0 && lane < num_warps) {
        val = shared[lane];
    } else if (warp_id == 0) {
        val = 0.f;
    }
    if (warp_id == 0) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            val += __shfl_down_sync(mask, val, step);
        }
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

__global__ void group_norm_fusion_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    float eps,
    __nv_bfloat16* __restrict__ out,
    const int N,
    const int C,
    const int H,
    const int W,
    const int num_groups
) {
    extern __shared__ float shared_red[];

    const int n = blockIdx.x;
    const int g = blockIdx.y;
    const int gc = C / num_groups;
    const int HW = H * W;
    const int elements = gc * HW;

    float sum_val = 0.f;
    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        const int c_in_g = i / HW;
        const int hw_lin = i % HW;
        const int hh = hw_lin / W;
        const int ww = hw_lin % W;
        const int c = g * gc + c_in_g;
        const int idx =
            n * (C * H * W) + c * HW + hh * W + ww;
        sum_val += __bfloat162float(x[idx]);
    }

    const float total_sum = block_reduce_sum(sum_val, shared_red);
    const float inv_count = 1.f / static_cast<float>(elements);
    const float mean = total_sum * inv_count;

    float sum_sq = 0.f;
    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        const int c_in_g = i / HW;
        const int hw_lin = i % HW;
        const int hh = hw_lin / W;
        const int ww = hw_lin % W;
        const int c = g * gc + c_in_g;
        const int idx =
            n * (C * H * W) + c * HW + hh * W + ww;
        const float v = __bfloat162float(x[idx]) - mean;
        sum_sq += v * v;
    }

    const float total_var = block_reduce_sum(sum_sq, shared_red);
    const float var = total_var * inv_count;
    const float inv_std = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < elements; i += blockDim.x) {
        const int c_in_g = i / HW;
        const int hw_lin = i % HW;
        const int hh = hw_lin / W;
        const int ww = hw_lin % W;
        const int c = g * gc + c_in_g;
        const int idx =
            n * (C * H * W) + c * HW + hh * W + ww;
        const float xv = __bfloat162float(x[idx]);
        const float gn = (xv - mean) * inv_std;
        const float gcf = __bfloat162float(gamma[c]);
        const float bcf = __bfloat162float(beta[c]);
        const float y = gn * gcf + bcf;
        out[idx] = __float2bfloat16_rn(y);
    }
}

void run(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t num_groups,
    float eps,
    torch::Tensor out
) {
    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int G = static_cast<int>(num_groups);

    const int threads = 256;
    const size_t shared_bytes = 32 * sizeof(float);

    dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(G));
    dim3 block(threads);

    group_norm_fusion_kernel<<<grid, block, shared_bytes>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr<at::BFloat16>()),
        eps,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<int>(N),
        static_cast<int>(C),
        static_cast<int>(H),
        static_cast<int>(W),
        G);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
