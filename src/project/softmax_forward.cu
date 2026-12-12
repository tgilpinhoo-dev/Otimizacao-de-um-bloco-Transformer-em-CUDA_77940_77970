// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <cfloat>
#include <iostream>
#include "project.h"


__global__ static void softmax_forward_kernel(
    float* out, const float* inp, int rows, int C
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;

    if (r < rows) {
        float max_value = inp[r * C];

        for (int c = 1; c < C; c++) {
            float value = inp[r * C + c];

            if (value > max_value) {
                max_value = value;
            }
        }

        float sum = 0.0f;

        for (int c = 0; c < C; c++) {
            float value = expf(inp[r * C + c] - max_value);
            out[r * C + c] = value;
            sum += value;
        }

        for (int c = 0; c < C; c++) {
            out[r * C + c] /= sum;
        }
    }
}

// V2: one block per row, cooperative max and sum reductions.
__global__ static void softmax_forward_kernel_v2(float* out, const float* inp, int C) {
    constexpr int block_size = 128;
    __shared__ float partial[block_size];
    int tid = threadIdx.x;
    int base = blockIdx.x * C;
    float local_max = -FLT_MAX;
    for (int c = tid; c < C; c += block_size) local_max = fmaxf(local_max, inp[base + c]);
    partial[tid] = local_max;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    float row_max = partial[0];
    __syncthreads(); // Everyone reads the maximum before partial[0] is reused.
    float sum = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float value = expf(inp[base + c] - row_max);
        out[base + c] = value;
        sum += value;
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float total = partial[0];
    for (int c = tid; c < C; c += block_size) out[base + c] /= total;
}

// V3: merge online (maximum, scaled sum) pairs; reread input to emit output.
__global__ static void softmax_forward_kernel_v3(float* out, const float* inp, int C) {
    constexpr int block_size = 128;
    __shared__ float maxima[block_size];
    __shared__ float sums[block_size];
    int tid = threadIdx.x;
    int base = blockIdx.x * C;
    float m = -FLT_MAX, d = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float x = inp[base + c];
        float next = fmaxf(m, x);
        d = d * expf(m - next) + expf(x - next);
        m = next;
    }
    maxima[tid] = m;
    sums[tid] = d;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            float m1 = maxima[tid], m2 = maxima[tid + stride];
            float d1 = sums[tid], d2 = sums[tid + stride];
            float combined = fmaxf(m1, m2);
            sums[tid] = d1 * expf(m1 - combined) + d2 * expf(m2 - combined);
            maxima[tid] = combined;
        }
        __syncthreads();
    }
    float row_max = maxima[0], row_sum = sums[0];
    for (int c = tid; c < C; c += block_size)
        out[base + c] = expf(inp[base + c] - row_max) / row_sum;
}

// V4: online pairs reduced within warps, then combined across the four warps.
__global__ static void softmax_forward_kernel_v4(float* out, const float* inp, int C) {
    __shared__ float warp_max[4], warp_sum[4];
    __shared__ float row_max, row_sum;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int base = blockIdx.x * C;
    float m = -FLT_MAX, d = 0.0f;
    for (int c = tid; c < C; c += 128) {
        float x = inp[base + c];
        float next = fmaxf(m, x);
        d = d * expf(m - next) + expf(x - next);
        m = next;
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        float other_m = __shfl_down_sync(0xffffffffu, m, delta);
        float other_d = __shfl_down_sync(0xffffffffu, d, delta);
        if (lane + delta < 32) {
            float next = fmaxf(m, other_m);
            d = d * expf(m - next) + other_d * expf(other_m - next);
            m = next;
        }
    }
    if (lane == 0) { warp_max[warp] = m; warp_sum[warp] = d; }
    __syncthreads();
    if (tid == 0) {
        m = warp_max[0]; d = warp_sum[0];
        for (int w = 1; w < 4; ++w) {
            float next = fmaxf(m, warp_max[w]);
            d = d * expf(m - next) + warp_sum[w] * expf(warp_max[w] - next);
            m = next;
        }
        row_max = m; row_sum = d;
    }
    __syncthreads();
    for (int c = tid; c < C; c += 128) out[base + c] = expf(inp[base + c] - row_max) / row_sum;
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            if (rows > 0 && C > 0) softmax_forward_kernel_v2<<<rows, 128>>>(d_out, d_inp, C);
            break;
        }

        case 3: {
            if (rows > 0 && C > 0) softmax_forward_kernel_v3<<<rows, 128>>>(d_out, d_inp, C);
            break;
        }

        case 4: {
            if (rows > 0 && C > 0) softmax_forward_kernel_v4<<<rows, 128>>>(d_out, d_inp, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
