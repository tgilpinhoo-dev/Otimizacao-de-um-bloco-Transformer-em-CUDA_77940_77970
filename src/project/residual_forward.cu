
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include "project.h"

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) { 
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        out[i] = a[i] + b[i];
    }
}

__global__ static void residual_forward_kernel_v2(float* out, const float* a, const float* b, int N) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    int i = group * 4;
    if (i + 3 < N) {
        float4 va = reinterpret_cast<const float4*>(a)[group];
        float4 vb = reinterpret_cast<const float4*>(b)[group];
        float4 result = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        reinterpret_cast<float4*>(out)[group] = result;
    } else {
        for (int j = i; j < N; ++j) out[j] = a[j] + b[j];
    }
}

void residual_forward_stream_v2(float* out, const float* a, const float* b, int N, cudaStream_t stream) {
    if (N <= 0) return;
    constexpr int block = 256;
    const auto addresses = reinterpret_cast<std::uintptr_t>(out) |
                           reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    if (addresses % alignof(float4) != 0)
        residual_forward_kernel<<<(N + block - 1) / block, block, 0, stream>>>(out, a, b, N);
    else {
        int groups = N / 4 + (N % 4 != 0);
        residual_forward_kernel_v2<<<(groups + block - 1) / block, block, 0, stream>>>(out, a, b, N);
    }
    CUDA_CHECK(cudaGetLastError());
}


// V3 experimental: three values per thread using CUDA's 12-byte float3.
__global__ static void residual_forward_kernel_v3(float* out, const float* a, const float* b, int N) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    int i = group * 3;
    if (i + 2 < N) {
        float3 x = reinterpret_cast<const float3*>(a)[group];
        float3 y = reinterpret_cast<const float3*>(b)[group];
        reinterpret_cast<float3*>(out)[group] = make_float3(x.x + y.x, x.y + y.y, x.z + y.z);
    } else {
        for (int j = i; j < N; ++j) out[j] = a[j] + b[j];
    }
}

// V4: aligned float2 accesses, with a scalar tail.
__global__ static void residual_forward_kernel_v4(float* out, const float* a, const float* b, int N) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int i = g * 2;
    if (i + 1 < N) {
        float2 x = reinterpret_cast<const float2*>(a)[g];
        float2 y = reinterpret_cast<const float2*>(b)[g];
        reinterpret_cast<float2*>(out)[g] = make_float2(x.x + y.x, x.y + y.y);
    } else if (i < N) out[i] = a[i] + b[i];
}

// V5: each thread handles four positions; adjacent threads access adjacent floats.
__global__ static void residual_forward_kernel_v5(float* out, const float* a, const float* b, int N) {
    int base = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = base + j * blockDim.x;
        if (i < N) out[i] = a[i] + b[i];
    }
}

template <int items>
__global__ static void residual_forward_kernel_scalar_multi(float* out, const float* a, const float* b, int N) {
    int base = blockIdx.x * blockDim.x * items + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = base + j * blockDim.x;
        if (i < N) out[i] = a[i] + b[i];
    }
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    if (N <= 0) return;
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;

        case 2: {
            const auto addresses = reinterpret_cast<std::uintptr_t>(d_out) |
                                   reinterpret_cast<std::uintptr_t>(d_a) |
                                   reinterpret_cast<std::uintptr_t>(d_b);
            if (addresses % alignof(float4) != 0) {
                residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            } else {
                int groups = N / 4 + (N % 4 != 0);
                int grid_v2 = (groups + block - 1) / block;
                residual_forward_kernel_v2<<<grid_v2, block>>>(d_out, d_a, d_b, N);
            }
            break;
        }

        case 3: {
            int groups = N / 3 + (N % 3 != 0);
            residual_forward_kernel_v3<<<(groups + block - 1) / block, block>>>(d_out, d_a, d_b, N);
            break;
        }

        case 4: {
            const auto addresses = reinterpret_cast<std::uintptr_t>(d_out) |
                                   reinterpret_cast<std::uintptr_t>(d_a) |
                                   reinterpret_cast<std::uintptr_t>(d_b);
            if (addresses % alignof(float2) != 0)
                residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            else {
                int groups = N / 2 + (N % 2 != 0);
                residual_forward_kernel_v4<<<(groups + block - 1) / block, block>>>(d_out, d_a, d_b, N);
            }
            break;
        }
        case 5: {
            int blocks = N / (block * 4) + (N % (block * 4) != 0);
            residual_forward_kernel_v5<<<blocks, block>>>(d_out, d_a, d_b, N);
            break;
        }

        case 6: {
            int blocks = N / (block * 2) + (N % (block * 2) != 0);
            residual_forward_kernel_scalar_multi<2><<<blocks, block>>>(d_out, d_a, d_b, N);
            break;
        }
        case 7: {
            int blocks = N / (block * 8) + (N % (block * 8) != 0);
            residual_forward_kernel_scalar_multi<8><<<blocks, block>>>(d_out, d_a, d_b, N);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
