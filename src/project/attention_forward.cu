// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence


__global__ static void attention_forward_kernel(
    float* out, const float* q, const float* k,
    const float* v, int B, int T, int NH, int HS
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * NH * T;

    if (idx >= total) {
        return;
    }

    int t = idx % T;
    int h = (idx / T) % NH;
    int b = idx / (T * NH);

    int C = NH * HS;
    float scale = 1.0f / sqrtf((float)HS);

    float scores[MAX_T];

    const float* qt = q + (b * T + t) * C + h * HS;

    float max_value = -1e30f;

    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt = k + (b * T + t2) * C + h * HS;

        float dot = 0.0f;

        for (int s = 0; s < HS; s++) {
            dot += qt[s] * kt[s];
        }

        dot *= scale;
        scores[t2] = dot;

        if (dot > max_value) {
            max_value = dot;
        }
    }

    float sum = 0.0f;

    for (int t2 = 0; t2 <= t; t2++) {
        scores[t2] = expf(scores[t2] - max_value);
        sum += scores[t2];
    }

    for (int t2 = 0; t2 <= t; t2++) {
        scores[t2] /= sum;
    }

    float* ot = out + (b * T + t) * C + h * HS;

    for (int s = 0; s < HS; s++) {
        ot[s] = 0.0f;
    }

    for (int t2 = 0; t2 <= t; t2++) {
        const float* vt = v + (b * T + t2) * C + h * HS;
        float weight = scores[t2];

        for (int s = 0; s < HS; s++) {
            ot[s] += weight * vt[s];
        }
    }
}


#define TILE_SIZE 32

__global__ static void attention_forward_kernel_v2(
    float* out, const float* q, const float* k,
    const float* v, int B, int T, int NH, int HS
) {
    int b = blockIdx.x;
    int h = blockIdx.y;

    int tid = threadIdx.x;
    int t = blockIdx.z * TILE_SIZE + tid;

    int C = NH * HS;
    float scale = 1.0f / sqrtf((float)HS);

    extern __shared__ float tile[];

    float scores[MAX_T];

    const float* qt = nullptr;

    if (t < T) {
        qt = q + (b * T + t) * C + h * HS;
    }

    float max_value = -1e30f;

    for (int start = 0;
     start < T && start < (blockIdx.z + 1) * TILE_SIZE;
     start += TILE_SIZE) {
        for (int i = tid; i < TILE_SIZE * HS; i += blockDim.x) {
            int local_pos = i / HS;
            int s = i % HS;
            int t2 = start + local_pos;

            if (t2 < T) {
                tile[i] = k[(b * T + t2) * C + h * HS + s];
            } else {
                tile[i] = 0.0f;
            }
        }

        __syncthreads();

        if (t < T) {
            for (int j = 0; j < TILE_SIZE; j++) {
                int t2 = start + j;

                if (t2 < T && t2 <= t) {
                    float dot = 0.0f;

                    for (int s = 0; s < HS; s++) {
                        dot += qt[s] * tile[j * HS + s];
                    }

                    dot *= scale;
                    scores[t2] = dot;

                    if (dot > max_value) {
                        max_value = dot;
                    }
                }
            }
        }

        __syncthreads();
    }

    if (t < T) {
        float sum = 0.0f;

        for (int t2 = 0; t2 <= t; t2++) {
            scores[t2] = expf(scores[t2] - max_value);
            sum += scores[t2];
        }

        for (int t2 = 0; t2 <= t; t2++) {
            scores[t2] /= sum;
        }

        float* ot = out + (b * T + t) * C + h * HS;

        for (int s = 0; s < HS; s++) {
            ot[s] = 0.0f;
        }
    }

    for (int start = 0;
     start < T && start < (blockIdx.z + 1) * TILE_SIZE;
     start += TILE_SIZE) {
        for (int i = tid; i < TILE_SIZE * HS; i += blockDim.x) {
            int local_pos = i / HS;
            int s = i % HS;
            int t2 = start + local_pos;

            if (t2 < T) {
                tile[i] = v[(b * T + t2) * C + h * HS + s];
            } else {
                tile[i] = 0.0f;
            }
        }

        __syncthreads();

        if (t < T) {
            float* ot = out + (b * T + t) * C + h * HS;

            for (int j = 0; j < TILE_SIZE; j++) {
                int t2 = start + j;

                if (t2 < T && t2 <= t) {
                    float weight = scores[t2];

                    for (int s = 0; s < HS; s++) {
                        ot[s] += weight * tile[j * HS + s];
                    }
                }
            }
        }

        __syncthreads();
    }
}


// V3: four independent warps per block, one warp per query.
__global__ static void attention_forward_kernel_v3(
    float* out, const float* q, const float* k, const float* v,
    int T, int NH, int HS, int total_queries) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int query = blockIdx.x * 4 + warp;
    if (query >= total_queries) return;
    const int t = query % T;
    const int h = (query / T) % NH;
    const int b = query / (T * NH);
    const int C = NH * HS;
    const int qbase = (b * T + t) * C + h * HS;
    const float scale = rsqrtf(float(HS));
    __shared__ float all_scores[4][MAX_T];
    float* scores = all_scores[warp];

    for (int t2 = 0; t2 <= t; ++t2) {
        const int kbase = (b * T + t2) * C + h * HS;
        float dot = 0.0f;
        for (int s = lane; s < HS; s += 32) dot += q[qbase + s] * k[kbase + s];
        for (int delta = 16; delta > 0; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) scores[t2] = dot * scale;
    }
    __syncwarp();
    if (lane == 0) {
        float maximum = scores[0];
        for (int i = 1; i <= t; ++i) maximum = fmaxf(maximum, scores[i]);
        float total = 0.0f;
        for (int i = 0; i <= t; ++i) {
            scores[i] = expf(scores[i] - maximum);
            total += scores[i];
        }
        for (int i = 0; i <= t; ++i) scores[i] /= total;
    }
    __syncwarp();
    for (int s = lane; s < HS; s += 32) {
        float value = 0.0f;
        for (int t2 = 0; t2 <= t; ++t2) {
            int vbase = (b * T + t2) * C + h * HS;
            value += scores[t2] * v[vbase + s];
        }
        out[qbase + s] = value;
    }
}

// V4: parallel warp reductions for the row maximum and exponential sum.
__global__ static void attention_forward_kernel_v4(
    float* out, const float* q, const float* k, const float* v,
    int T, int NH, int HS, int total_queries, int row_stride) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int query = blockIdx.x * 4 + warp;
    if (query >= total_queries) return;
    const int t = query % T, h = (query / T) % NH, b = query / (T * NH);
    const int C = NH * HS, qbase = (b * T + t) * row_stride + h * HS;
    const int outbase = (b * T + t) * C + h * HS;
    const float scale = rsqrtf(float(HS));
    __shared__ float all_scores[4][MAX_T];
    float* scores = all_scores[warp];
    for (int t2 = 0; t2 <= t; ++t2) {
        int kbase = (b * T + t2) * row_stride + h * HS;
        float dot = 0.0f;
        for (int s = lane; s < HS; s += 32) dot += q[qbase + s] * k[kbase + s];
        for (int delta = 16; delta > 0; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) scores[t2] = dot * scale;
    }
    __syncwarp();
    float maximum = -CUDART_INF_F;
    for (int i = lane; i <= t; i += 32) maximum = fmaxf(maximum, scores[i]);
    for (int delta = 16; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, delta));
    maximum = __shfl_sync(0xffffffffu, maximum, 0);
    float sum = 0.0f;
    for (int i = lane; i <= t; i += 32) {
        float e = expf(scores[i] - maximum);
        scores[i] = e;
        sum += e;
    }
    for (int delta = 16; delta > 0; delta /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    for (int i = lane; i <= t; i += 32) scores[i] /= sum;
    __syncwarp();
    for (int s = lane; s < HS; s += 32) {
        float value = 0.0f;
        for (int t2 = 0; t2 <= t; ++t2)
            value += scores[t2] * v[(b * T + t2) * row_stride + h * HS + s];
        out[outbase + s] = value;
    }
}

// V5: online softmax and weighted value accumulation, one query per warp.
__global__ static void attention_forward_kernel_v5(
    float* out, const float* q, const float* k, const float* v,
    int T, int NH, int HS, int total_queries) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int query = blockIdx.x * 4 + warp;
    if (query >= total_queries) return;
    const int t = query % T, h = (query / T) % NH, b = query / (T * NH);
    const int C = NH * HS, qbase = (b * T + t) * C + h * HS;
    const float scale = rsqrtf(float(HS));
    extern __shared__ float accumulators[];
    float* accum = accumulators + warp * HS;
    for (int s = lane; s < HS; s += 32) accum[s] = 0.0f;
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    for (int t2 = 0; t2 <= t; ++t2) {
        int base = (b * T + t2) * C + h * HS;
        float dot = 0.0f;
        for (int s = lane; s < HS; s += 32) dot += q[qbase + s] * k[base + s];
        for (int delta = 16; delta > 0; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        float next_max = fmaxf(maximum, score);
        float old_scale = expf(maximum - next_max);
        float new_scale = expf(score - next_max);
        denominator = denominator * old_scale + new_scale;
        for (int s = lane; s < HS; s += 32)
            accum[s] = accum[s] * old_scale + new_scale * v[base + s];
        maximum = next_max;
    }
    for (int s = lane; s < HS; s += 32) out[qbase + s] = accum[s] / denominator;
}

// V6: 4 query warps share K/V tiles; online normalization keeps two output
// channels per lane in registers. Specialized for HS=64.
template<int KTILE>
__global__ static void attention_forward_kernel_v6(
    float* out, const float* q, const float* k, const float* v,
    int T, int NH, int row_stride) {
    constexpr int HS = 64;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int b = blockIdx.z, h = blockIdx.y;
    const int t = blockIdx.x * 4 + warp;
    const int last_query = min(int(blockIdx.x * 4 + 3), T - 1);
    const int C = NH * HS;
    const bool active = t < T;
    const int qbase = (b * T + t) * row_stride + h * HS;
    const int outbase = (b * T + t) * C + h * HS;
    float q0 = active ? q[qbase + lane] : 0.0f;
    float q1 = active ? q[qbase + lane + 32] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    __shared__ float keys[KTILE][HS];
    __shared__ float values[KTILE][HS];

    for (int start = 0; start <= last_query; start += KTILE) {
        for (int i = threadIdx.x; i < KTILE * HS; i += blockDim.x) {
            int position = start + i / HS, channel = i % HS;
            int base = (b * T + position) * row_stride + h * HS + channel;
            keys[i / HS][channel] = position < T ? k[base] : 0.0f;
            values[i / HS][channel] = position < T ? v[base] : 0.0f;
        }
        __syncthreads();
        if (active) {
            for (int j = 0; j < KTILE && start + j <= t; ++j) {
                float dot = q0 * keys[j][lane] + q1 * keys[j][lane + 32];
                for (int delta = 16; delta > 0; delta /= 2)
                    dot += __shfl_down_sync(0xffffffffu, dot, delta);
                float score = __shfl_sync(0xffffffffu, dot, 0) * 0.125f;
                float next_max = fmaxf(maximum, score);
                float alpha = expf(maximum - next_max);
                float beta = expf(score - next_max);
                denominator = denominator * alpha + beta;
                acc0 = acc0 * alpha + beta * values[j][lane];
                acc1 = acc1 * alpha + beta * values[j][lane + 32];
                maximum = next_max;
            }
        }
        __syncthreads();
    }
    if (active) {
        out[outbase + lane] = acc0 / denominator;
        out[outbase + lane + 32] = acc1 / denominator;
    }
}

void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    const int total = B * NH * T;
    const int block = 128;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        case 2: {
            dim3 threads(TILE_SIZE);
            dim3 blocks(B, NH, (T + TILE_SIZE - 1) / TILE_SIZE);

            size_t shared_bytes = TILE_SIZE * HS * sizeof(float);

             attention_forward_kernel_v2<<<blocks, threads, shared_bytes>>>(
                 d_out, d_q, d_k, d_v, B, T, NH, HS
            );
            break;
    }
        case 3:
            if (total > 0 && HS > 0)
                attention_forward_kernel_v3<<<(total + 3) / 4, 128>>>(d_out, d_q, d_k, d_v, T, NH, HS, total);
            break;
        case 4:
            if (total > 0 && HS > 0)
                attention_forward_kernel_v4<<<(total + 3) / 4, 128>>>(d_out, d_q, d_k, d_v, T, NH, HS, total, NH * HS);
            break;
        case 5:
            if (total > 0 && HS > 0) {
                if (HS <= 1024) {
                    size_t shared_bytes = size_t(4) * HS * sizeof(float);
                    attention_forward_kernel_v5<<<(total + 3) / 4, 128, shared_bytes>>>(d_out, d_q, d_k, d_v, T, NH, HS, total);
                } else {
                    attention_forward_kernel_v4<<<(total + 3) / 4, 128>>>(d_out, d_q, d_k, d_v, T, NH, HS, total, NH * HS);
                }
            }
            break;
        case 6:
            if (total > 0 && HS > 0) {
                if (HS == 64) {
                    dim3 grid6((T + 3) / 4, NH, B);
                    attention_forward_kernel_v6<16><<<grid6, 128>>>(d_out, d_q, d_k, d_v, T, NH, NH * HS);
                } else {
                    attention_forward_kernel_v4<<<(total + 3) / 4, 128>>>(d_out, d_q, d_k, d_v, T, NH, HS, total, NH * HS);
                }
            }
            break;
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Pipeline helper: input is [B*T, 3*C], with Q, K, V slices in each row.
void attention_forward_interleaved(float* out, const float* qkv,
                                   int B, int T, int NH, int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward_interleaved: T exceeds MAX_T" << std::endl;
        std::exit(1);
    }
    const int C = NH * HS, total = B * T * NH;
    if (total > 0 && HS > 0)
        attention_forward_kernel_v4<<<(total + 3) / 4, 128>>>(out, qkv, qkv + C, qkv + 2 * C, T, NH, HS, total, 3 * C);
    CUDA_CHECK(cudaGetLastError());
}

void attention_forward_interleaved_v6(float* out, const float* qkv,
                                      int B, int T, int NH, int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward_interleaved_v6: T exceeds MAX_T" << std::endl;
        std::exit(1);
    }
    if (B <= 0 || T <= 0 || NH <= 0 || HS <= 0) return;
    const int C = NH * HS;
    if (HS == 64) {
        dim3 grid6((T + 3) / 4, NH, B);
        attention_forward_kernel_v6<16><<<grid6, 128>>>(out, qkv, qkv + C, qkv + 2 * C, T, NH, 3 * C);
    } else {
        attention_forward_interleaved(out, qkv, B, T, NH, HS);
    }
    CUDA_CHECK(cudaGetLastError());
}

void attention_forward_interleaved_stream(float* out, const float* qkv,
                                          int B, int T, int NH, int HS, cudaStream_t stream) {
    if (T > MAX_T) {
        std::cerr << "attention_forward_interleaved_stream: T exceeds MAX_T" << std::endl;
        std::exit(1);
    }
    const int C = NH * HS, total = B * T * NH;
    if (total > 0 && HS > 0)
        attention_forward_kernel_v4<<<(total + 3) / 4, 128, 0, stream>>>(out, qkv, qkv + C, qkv + 2 * C, T, NH, HS, total, 3 * C);
    CUDA_CHECK(cudaGetLastError());
}

void attention_forward_interleaved_stream_v6(float* out, const float* qkv,
                                             int B, int T, int NH, int HS, cudaStream_t stream) {
    if (T > MAX_T) { std::cerr << "attention_forward_interleaved_stream_v6: T exceeds MAX_T" << std::endl; std::exit(1); }
    if (B <= 0 || T <= 0 || NH <= 0 || HS <= 0) return;
    if (HS != 64) { attention_forward_interleaved_stream(out, qkv, B, T, NH, HS, stream); return; }
    const int C = NH * HS;
    dim3 grid((T + 3) / 4, NH, B);
    attention_forward_kernel_v6<16><<<grid, 128, 0, stream>>>(out, qkv, qkv + C, qkv + 2 * C, T, NH, 3 * C);
    CUDA_CHECK(cudaGetLastError());
}

