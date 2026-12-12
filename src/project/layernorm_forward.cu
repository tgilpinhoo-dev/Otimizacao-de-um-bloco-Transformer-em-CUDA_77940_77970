// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cstdlib>
#include <iostream>
#include "project.h"

constexpr int layernorm_block_size = 128;

void layernorm_forward_stream_v2(float* out, const float* inp, const float* weight,
                                 const float* bias, int rows, int C, float eps, cudaStream_t stream);

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) { 
int r = blockIdx.x * blockDim.x + threadIdx.x;

if (r < rows) {
    float mean = 0.0f;

    for (int c = 0; c < C; c++) {
        mean += inp[r * C + c];
    }

    mean /= C;

    float var = 0.0f;

    for (int c = 0; c < C; c++) {
        float diff = inp[r * C + c] - mean;
        var += diff * diff;
    }

    var /= C;

    float inv_std = 1.0f / sqrtf(var + eps);

    for (int c = 0; c < C; c++) {
        float x = inp[r * C + c];

        out[r * C + c] =
            (x - mean) * inv_std * weight[c] + bias[c];
    }
}
}



// V2: one block cooperates on the mean and variance of each row.
__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,
                                                   const float* weight, const float* bias,
                                                   int C, float eps) {
    constexpr int block_size = layernorm_block_size;
    __shared__ float partial[block_size];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    int base = row * C;
    float sum = 0.0f;
    for (int c = tid; c < C; c += block_size) sum += inp[base + c];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float mean = partial[0] / C;
    // All threads must read the mean before any thread overwrites partial[0].
    __syncthreads();
    float variance_sum = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float diff = inp[base + c] - mean;
        variance_sum += diff * diff;
    }
    partial[tid] = variance_sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float inv_std = 1.0f / sqrtf(partial[0] / C + eps);
    for (int c = tid; c < C; c += block_size) {
        out[base + c] = (inp[base + c] - mean) * inv_std * weight[c] + bias[c];
    }
}

void layernorm_forward_stream_v2(float* out, const float* inp, const float* weight,
                                 const float* bias, int rows, int C, float eps, cudaStream_t stream) {
    if (rows > 0 && C > 0)
        layernorm_forward_kernel_v2<<<rows, layernorm_block_size, 0, stream>>>(out, inp, weight, bias, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

__device__ static float layernorm_warp_sum(float value) {
    for (int delta = 16; delta > 0; delta /= 2)
        value += __shfl_down_sync(0xffffffffu, value, delta);
    return value;
}

// V3: shuffle within each warp, then combine warp totals in shared memory.
__global__ static void layernorm_forward_kernel_v3(float* out, const float* inp,
                                                    const float* weight, const float* bias,
                                                    int C, float eps) {
    constexpr int block_size = layernorm_block_size;
    constexpr int num_warps = block_size / 32;
    __shared__ float warp_totals[num_warps];
    __shared__ float row_mean, row_inv_std;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    int base = blockIdx.x * C;
    float sum = 0.0f;
    for (int c = tid; c < C; c += block_size) sum += inp[base + c];
    sum = layernorm_warp_sum(sum);
    if (lane == 0) warp_totals[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < num_warps ? warp_totals[lane] : 0.0f;
        total = layernorm_warp_sum(total);
        if (lane == 0) row_mean = total / C;
    }
    __syncthreads();
    float mean = row_mean;
    float var_sum = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float diff = inp[base + c] - mean;
        var_sum += diff * diff;
    }
    var_sum = layernorm_warp_sum(var_sum);
    if (lane == 0) warp_totals[warp] = var_sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < num_warps ? warp_totals[lane] : 0.0f;
        total = layernorm_warp_sum(total);
        if (lane == 0) row_inv_std = 1.0f / sqrtf(total / C + eps);
    }
    __syncthreads();
    float inv_std = row_inv_std;
    for (int c = tid; c < C; c += block_size)
        out[base + c] = (inp[base + c] - mean) * inv_std * weight[c] + bias[c];
}

// V4: one independent warp per row; four rows share a 128-thread block.
__global__ static void layernorm_forward_kernel_v4(float* out, const float* inp,
                                                    const float* weight, const float* bias,
                                                    int rows, int C, float eps) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return; // the entire warp takes this branch together
    int base = row * C;
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32) sum += inp[base + c];
    sum = layernorm_warp_sum(sum);
    float mean = __shfl_sync(0xffffffffu, sum, 0) / C;
    float variance_sum = 0.0f;
    for (int c = lane; c < C; c += 32) {
        float delta = inp[base + c] - mean;
        variance_sum += delta * delta;
    }
    variance_sum = layernorm_warp_sum(variance_sum);
    float inv_std = 1.0f / sqrtf(__shfl_sync(0xffffffffu, variance_sum, 0) / C + eps);
    for (int c = lane; c < C; c += 32)
        out[base + c] = (inp[base + c] - mean) * inv_std * weight[c] + bias[c];
}

// V5: one block per row, using CUB for both cooperative reductions.
__global__ static void layernorm_forward_kernel_v5(float* out, const float* inp,
                                                    const float* weight, const float* bias,
                                                    int C, float eps) {
    using Reduce = cub::BlockReduce<float, layernorm_block_size>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float mean, inv_std;
    int tid = threadIdx.x;
    int base = blockIdx.x * C;
    float sum = 0.0f;
    for (int c = tid; c < C; c += layernorm_block_size) sum += inp[base + c];
    float total = Reduce(storage).Sum(sum);
    if (tid == 0) mean = total / C;
    __syncthreads(); // broadcast mean and allow reuse of the CUB storage
    float variance = 0.0f;
    for (int c = tid; c < C; c += layernorm_block_size) {
        float delta = inp[base + c] - mean;
        variance += delta * delta;
    }
    total = Reduce(storage).Sum(variance);
    if (tid == 0) inv_std = rsqrtf(total / C + eps);
    __syncthreads();
    for (int c = tid; c < C; c += layernorm_block_size)
        out[base + c] = (inp[base + c] - mean) * inv_std * weight[c] + bias[c];
}

void layernorm_forward_stream_v4(float* out, const float* inp, const float* weight,
                                 const float* bias, int rows, int C, float eps, cudaStream_t stream) {
    if (rows > 0 && C > 0)
        layernorm_forward_kernel_v4<<<(rows + 3) / 4, 128, 0, stream>>>(out, inp, weight, bias, rows, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            if (rows > 0 && C > 0) {
                layernorm_forward_kernel_v2<<<rows, layernorm_block_size>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            }
            break;
        }

        case 3: {
            if (rows > 0 && C > 0) {
                layernorm_forward_kernel_v3<<<rows, layernorm_block_size>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            }
            break;
        }

        case 4: {
            if (rows > 0 && C > 0)
                layernorm_forward_kernel_v4<<<(rows + 3) / 4, 128>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 5: {
            if (rows > 0 && C > 0)
                layernorm_forward_kernel_v5<<<rows, layernorm_block_size>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

