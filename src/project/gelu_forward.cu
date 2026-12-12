
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include "project.h"

__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) { 
    int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i < N) {
    float x = inp[i];
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;

    out[i] = 0.5f * x *
             (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
    }
}

__device__ static float gelu_v2_value(float x) {
    constexpr float scale = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(scale * (x + 0.044715f * x * x * x)));
}

__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, int N) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    int i = group * 4;
    if (i + 3 < N) {
        float4 x = reinterpret_cast<const float4*>(inp)[group];
        float4 y = make_float4(gelu_v2_value(x.x), gelu_v2_value(x.y),
                               gelu_v2_value(x.z), gelu_v2_value(x.w));
        reinterpret_cast<float4*>(out)[group] = y;
    } else {
        for (int j = i; j < N; ++j) out[j] = gelu_v2_value(inp[j]);
    }
}

void gelu_forward_stream_v2(float* out, const float* inp, int N, cudaStream_t stream) {
    if (N <= 0) return;
    constexpr int block = 256;
    const auto addresses = reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(inp);
    if (addresses % alignof(float4) != 0)
        gelu_forward_kernel<<<(N + block - 1) / block, block, 0, stream>>>(out, inp, N);
    else {
        int groups = N / 4 + (N % 4 != 0);
        gelu_forward_kernel_v2<<<(groups + block - 1) / block, block, 0, stream>>>(out, inp, N);
    }
    CUDA_CHECK(cudaGetLastError());
}

// V3: fast exponential approximation of tanh; use |z| to avoid overflow.
__device__ static float gelu_v3_value(float x) {
    constexpr float scale = 0.7978845608028654f;
    float z = scale * (x + 0.044715f * x * x * x);
    float e = __expf(-2.0f * fabsf(z));
    float t = copysignf((1.0f - e) / (1.0f + e), z);
    return 0.5f * x * (1.0f + t);
}

__global__ static void gelu_forward_kernel_v3(float* out, const float* inp, int N) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    int i = group * 4;
    if (i + 3 < N) {
        float4 x = reinterpret_cast<const float4*>(inp)[group];
        float4 y = make_float4(gelu_v3_value(x.x), gelu_v3_value(x.y),
                               gelu_v3_value(x.z), gelu_v3_value(x.w));
        reinterpret_cast<float4*>(out)[group] = y;
    } else {
        for (int j = i; j < N; ++j) out[j] = gelu_v3_value(inp[j]);
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    if (N <= 0) return;
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;

        case 2: {
            const auto addresses = reinterpret_cast<std::uintptr_t>(d_out) |
                                   reinterpret_cast<std::uintptr_t>(d_inp);
            if (addresses % alignof(float4) != 0) {
                gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            } else {
                int groups = N / 4 + (N % 4 != 0);
                int grid_v2 = (groups + block - 1) / block;
                gelu_forward_kernel_v2<<<grid_v2, block>>>(d_out, d_inp, N);
            }
            break;
        }

        case 3: {
            const auto addresses = reinterpret_cast<std::uintptr_t>(d_out) |
                                   reinterpret_cast<std::uintptr_t>(d_inp);
            if (addresses % alignof(float4) != 0) {
                gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            } else {
                int groups = N / 4 + (N % 4 != 0);
                int grid_v3 = (groups + block - 1) / block;
                gelu_forward_kernel_v3<<<grid_v3, block>>>(d_out, d_inp, N);
            }
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
