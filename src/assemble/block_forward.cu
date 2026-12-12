// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [version] [gpu|cpu]
//   version  kernel version passed to every launcher (default 1);
//            0 selects mixed kernels; -1 reads QKV directly;
//            -2 additionally fuses the first residual and second LayerNorm
//            -3/-4/-5: GPU-resident batches on 2/4/1 streams
//            -6: pageable synchronous transfers; -7: pinned synchronous;
//            -8/-9/-10: pinned asynchronous transfers on 1/2/4 streams
//            -11/-12: pinned asynchronous 2/4 streams, enqueue copies first
//            -13: mixed kernels, direct QKV with Attention V6 and LayerNorm V4
//            -14/-15/-16: GPU-resident 1/2/4 streams with Attention V6 and LayerNorm V4, no fusion
//            -17: pinned synchronous; -18/-19/-20: pinned async 1/2/4 streams, staged, newer kernels
//            -21: -13 plus cuBLASLt GELU epilogue; -22: -13 plus fused residual+LayerNorm
//            -23/-24/-25/-26: full host request pinned sync / async 1/2/4 streams
//            -27: GPU-resident 1-stream newer kernels captured as a CUDA Graph
//            -28: full host request, pinned async 1 stream, H2D/compute/D2H captured in CUDA Graph
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"

// Pipeline-only helper; the supplied attention_forward signature is unchanged.
void attention_forward_interleaved(float* out, const float* qkv, int B, int T, int NH, int HS);
void attention_forward_interleaved_v6(float* out, const float* qkv, int B, int T, int NH, int HS);
void attention_forward_interleaved_stream(float*, const float*, int, int, int, int, cudaStream_t);
void layernorm_forward_stream_v2(float*, const float*, const float*, const float*, int, int, float, cudaStream_t);
void layernorm_forward_stream_v4(float*, const float*, const float*, const float*, int, int, float, cudaStream_t);
void attention_forward_interleaved_stream_v6(float*, const float*, int, int, int, int, cudaStream_t);
void linear_gelu_cublaslt(float*, const float*, const float*, int, int, int);
void gelu_forward_stream_v2(float*, const float*, int, cudaStream_t);
void residual_forward_stream_v2(float*, const float*, const float*, int, cudaStream_t);

static void check_runtime(cudaError_t status) {
    if (status != cudaSuccess) { std::cerr << "CUDA: " << cudaGetErrorString(status) << std::endl; std::exit(1); }
}
static void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) { std::cerr << "cuBLAS error: " << int(status) << std::endl; std::exit(1); }
}

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

// One block per row, retaining residual output for the later skip connection.
__global__ static void residual_layernorm_fused(
    float* residual, float* normalized, const float* a, const float* b,
    const float* weight, const float* bias, int C, float eps) {
    constexpr int block_size = 128;
    __shared__ float partial[block_size];
    int tid = threadIdx.x, base = blockIdx.x * C;
    float sum = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float x = a[base + c] + b[base + c];
        residual[base + c] = x;
        sum += x;
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float mean = partial[0] / C;
    __syncthreads();
    float var = 0.0f;
    for (int c = tid; c < C; c += block_size) {
        float diff = residual[base + c] - mean;
        var += diff * diff;
    }
    partial[tid] = var;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float inv_std = rsqrtf(partial[0] / C + eps);
    for (int c = tid; c < C; c += block_size)
        normalized[base + c] = (residual[base + c] - mean) * inv_std * weight[c] + bias[c];
}

// One forward pass on the GPU. Input and weights in `d` (device
// pointers); result left in b.resid2. Does not end with a device
// synchronization: callers must synchronize before reading the result.
static void gpu_forward(int version, cublasHandle_t cublas, const Params &d, const GpuBuffers &b) {
    const bool newer_single = version == -13 || version == -21 || version == -22;
    const int ln_version = newer_single ? 4 : (version <= 0 ? 2 : version);
    const int attention_version = version <= 0 ? 4 : version;
    const int residual_version = version <= 0 ? 2 : version;
    const int gelu_version = version <= 0 ? 2 : version;
    layernorm_forward(ln_version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
    // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
    // the three C-wide column slices out with a strided 2D device-to-device
    // copy (src pitch 3*C floats/row, dst pitch C floats/row).
    if (version != -1 && version != -2 && !newer_single) {
    CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    }
    if (newer_single) attention_forward_interleaved_v6(b.attn_out, b.qkv, B, T, NH, HS);
    else if (version == -1 || version == -2) attention_forward_interleaved(b.attn_out, b.qkv, B, T, NH, HS);
    else attention_forward(attention_version, b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    if (version == -2 || version == -22) {
        residual_layernorm_fused<<<ROWS, 128>>>(b.resid1, b.ln2_out, d.x, b.attn_proj_out, d.ln2_w, d.ln2_b, C, EPS);
        CUDA_CHECK(cudaGetLastError());
    } else {
        residual_forward(residual_version, b.resid1, d.x, b.attn_proj_out, ROWS * C);
        layernorm_forward(ln_version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    }
    if (version == -21) linear_gelu_cublaslt(b.gelu_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    else {
        linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
        gelu_forward(gelu_version, b.gelu_out, b.ffn1_out, ROWS * FFN);
    }
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

// Each stream owns a disjoint range of batch rows; model weights are read-only.
static void gpu_forward_chunk(int batch_start, int batch_count, cudaStream_t stream,
                              cublasHandle_t cublas, const Params &d, const GpuBuffers &b, bool newer = false) {
    const int row = batch_start * T, rows = batch_count * T;
    const int c_offset = row * C, ffn_offset = row * FFN, qkv_offset = row * 3 * C;
    if (newer) layernorm_forward_stream_v4(b.ln1_out + c_offset, d.x + c_offset, d.ln1_w, d.ln1_b, rows, C, EPS, stream);
    else layernorm_forward_stream_v2(b.ln1_out + c_offset, d.x + c_offset, d.ln1_w, d.ln1_b, rows, C, EPS, stream);
    linear_forward_cublas(cublas, b.qkv + qkv_offset, b.ln1_out + c_offset, d.qkv_w, rows, C, 3 * C);
    if (newer) attention_forward_interleaved_stream_v6(b.attn_out + c_offset, b.qkv + qkv_offset, batch_count, T, NH, HS, stream);
    else attention_forward_interleaved_stream(b.attn_out + c_offset, b.qkv + qkv_offset, batch_count, T, NH, HS, stream);
    linear_forward_cublas(cublas, b.attn_proj_out + c_offset, b.attn_out + c_offset, d.attn_proj_w, rows, C, C);
    if (newer) {
        residual_forward_stream_v2(b.resid1 + c_offset, d.x + c_offset, b.attn_proj_out + c_offset, rows * C, stream);
        layernorm_forward_stream_v4(b.ln2_out + c_offset, b.resid1 + c_offset, d.ln2_w, d.ln2_b, rows, C, EPS, stream);
    } else {
        residual_layernorm_fused<<<rows, 128, 0, stream>>>(b.resid1 + c_offset, b.ln2_out + c_offset,
            d.x + c_offset, b.attn_proj_out + c_offset, d.ln2_w, d.ln2_b, C, EPS);
        check_runtime(cudaGetLastError());
    }
    linear_forward_cublas(cublas, b.ffn1_out + ffn_offset, b.ln2_out + c_offset, d.ffn1_w, rows, C, FFN);
    gelu_forward_stream_v2(b.gelu_out + ffn_offset, b.ffn1_out + ffn_offset, rows * FFN, stream);
    linear_forward_cublas(cublas, b.ffn2_out + c_offset, b.gelu_out + ffn_offset, d.ffn2_w, rows, FFN, C);
    residual_forward_stream_v2(b.resid2 + c_offset, b.resid1 + c_offset, b.ffn2_out + c_offset, rows * C, stream);
}

static void run_streamed_pass(int count, const std::vector<cudaStream_t>& streams,
                              const std::vector<cublasHandle_t>& handles, const Params& d, const GpuBuffers& b, bool newer = false) {
    for (int i = 0; i < count; ++i) {
        int first = B * i / count, end = B * (i + 1) / count;
        gpu_forward_chunk(first, end - first, streams[i], handles[i], d, b, newer);
    }
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, const Params &h, float *out) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    GpuBuffers b = make_gpu_buffers();

    // Transfer-inclusive experiment: -6 pageable/sync, -7 pinned/sync,
    // -8/-9/-10 pinned/async with 1/2/4 streams. Weights stay on the GPU.
    if ((version <= -6 && version >= -12) || (version <= -17 && version >= -20) || (version <= -23 && version >= -26) || version == -28) {
        const bool graph_transfer = version == -28;
        const bool full_host = version <= -23;
        const bool newer = version <= -17;
        const bool async = full_host ? version <= -24 : newer ? version <= -18 : version <= -8;
        const bool staged = version == -11 || version == -12 || (newer && async);
        const bool pinned = version != -6;
        const int stream_count = (version == -9 || version == -11 || version == -19 || version == -25) ? 2 : (version == -10 || version == -12 || version == -20 || version == -26) ? 4 : 1;
        const size_t bytes = size_t(ROWS) * C * sizeof(float);
        float *host_in = h.x, *host_out = out, *pinned_in = nullptr, *pinned_out = nullptr;
        if (pinned) {
            auto alloc_start = std::chrono::steady_clock::now();
            check_runtime(cudaMallocHost(&pinned_in, bytes));
            check_runtime(cudaMallocHost(&pinned_out, bytes));
            auto alloc_end = std::chrono::steady_clock::now();
            if (full_host) std::printf("Pinned allocation (two buffers, total %zu bytes): %.4f ms\n", 2 * bytes, std::chrono::duration<double, std::milli>(alloc_end - alloc_start).count());
            std::copy_n(h.x, ROWS * C, pinned_in);
            host_in = pinned_in; host_out = pinned_out;
        }
        std::vector<cudaStream_t> streams(stream_count);
        std::vector<cublasHandle_t> handles(stream_count);
        for (int i = 0; i < stream_count; ++i) {
            check_runtime(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            check_blas(cublasCreate(&handles[i]));
            check_blas(cublasSetStream(handles[i], streams[i]));
        }
        cudaGraph_t transfer_graph = nullptr;
        cudaGraphExec_t transfer_graph_exec = nullptr;
        auto pass = [&]() {
            if (full_host) std::copy_n(h.x, ROWS * C, pinned_in);
            if (graph_transfer && transfer_graph_exec) {
                check_runtime(cudaGraphLaunch(transfer_graph_exec, streams[0]));
                check_runtime(cudaStreamSynchronize(streams[0]));
            } else if (!async) {
                check_runtime(cudaMemcpy(d.x, host_in, bytes, cudaMemcpyHostToDevice));
                gpu_forward_chunk(0, B, streams[0], handles[0], d, b, newer);
                check_runtime(cudaStreamSynchronize(streams[0]));
                check_runtime(cudaMemcpy(host_out, b.resid2, bytes, cudaMemcpyDeviceToHost));
            } else if (staged) {
                // Submit all H2D copies before any D2H to avoid queueing a
                // completed result ahead of another chunk's input transfer.
                for (int i = 0; i < stream_count; ++i) {
                    int first = B * i / stream_count, end = B * (i + 1) / stream_count;
                    size_t offset = size_t(first) * T * C;
                    size_t chunk_bytes = size_t(end - first) * T * C * sizeof(float);
                    check_runtime(cudaMemcpyAsync(d.x + offset, host_in + offset, chunk_bytes, cudaMemcpyHostToDevice, streams[i]));
                }
                for (int i = 0; i < stream_count; ++i) {
                    int first = B * i / stream_count, end = B * (i + 1) / stream_count;
                    gpu_forward_chunk(first, end - first, streams[i], handles[i], d, b, newer);
                }
                for (int i = 0; i < stream_count; ++i) {
                    int first = B * i / stream_count, end = B * (i + 1) / stream_count;
                    size_t offset = size_t(first) * T * C;
                    size_t chunk_bytes = size_t(end - first) * T * C * sizeof(float);
                    check_runtime(cudaMemcpyAsync(host_out + offset, b.resid2 + offset, chunk_bytes, cudaMemcpyDeviceToHost, streams[i]));
                }
                for (auto stream : streams) check_runtime(cudaStreamSynchronize(stream));
            } else {
                for (int i = 0; i < stream_count; ++i) {
                    int first = B * i / stream_count, end = B * (i + 1) / stream_count;
                    size_t offset = size_t(first) * T * C;
                    size_t chunk_bytes = size_t(end - first) * T * C * sizeof(float);
                    check_runtime(cudaMemcpyAsync(d.x + offset, host_in + offset, chunk_bytes, cudaMemcpyHostToDevice, streams[i]));
                    gpu_forward_chunk(first, end - first, streams[i], handles[i], d, b, newer);
                    check_runtime(cudaMemcpyAsync(host_out + offset, b.resid2 + offset, chunk_bytes, cudaMemcpyDeviceToHost, streams[i]));
                }
                for (auto stream : streams) check_runtime(cudaStreamSynchronize(stream));
            }
            if (full_host) std::copy_n(pinned_out, ROWS * C, out);
        };
        pass(); // untimed warm-up, including completion
        if (graph_transfer) {
            auto capture_start = std::chrono::steady_clock::now();
            check_runtime(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeGlobal));
            check_runtime(cudaMemcpyAsync(d.x, host_in, bytes, cudaMemcpyHostToDevice, streams[0]));
            gpu_forward_chunk(0, B, streams[0], handles[0], d, b, true);
            check_runtime(cudaMemcpyAsync(host_out, b.resid2, bytes, cudaMemcpyDeviceToHost, streams[0]));
            check_runtime(cudaStreamEndCapture(streams[0], &transfer_graph));
            check_runtime(cudaGraphInstantiate(&transfer_graph_exec, transfer_graph, nullptr, nullptr, 0));
            auto capture_end = std::chrono::steady_clock::now();
            std::printf("CUDA Graph capture and instantiate: %.4f ms (outside timed request)\n", std::chrono::duration<double, std::milli>(capture_end - capture_start).count());
            pass(); // graph warm-up, also outside the timed region
        }
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < GPU_REPS; ++i) pass();
        auto stop = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(stop - start).count() / GPU_REPS;
        std::printf("Transfer experiment (%s, %s, %d stream%s, %s): %.4f ms/request (avg over %d)\n",
                    pinned ? "pinned" : "pageable", async ? "async" : "sync", stream_count,
                    stream_count == 1 ? "" : "s", staged ? "staged" : "per-chunk", ms, GPU_REPS);
        if (full_host) std::puts("Timing includes CPU normal/pinned input and output copies; pinned allocations excluded.");
        if (pinned && !full_host) std::copy_n(pinned_out, ROWS * C, out);
        if (transfer_graph_exec) check_runtime(cudaGraphExecDestroy(transfer_graph_exec));
        if (transfer_graph) check_runtime(cudaGraphDestroy(transfer_graph));
        for (int i = 0; i < stream_count; ++i) {
            check_blas(cublasDestroy(handles[i]));
            check_runtime(cudaStreamDestroy(streams[i]));
        }
        if (pinned) { check_runtime(cudaFreeHost(pinned_in)); check_runtime(cudaFreeHost(pinned_out)); }
        free_gpu_buffers(b);
        float *params[] = {d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w, d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w};
        for (float* p : params) check_runtime(cudaFree(p));
        return;
    }

    if (version == -3 || version == -4 || version == -5 || version == -14 || version == -15 || version == -16 || version == -27) {
        const bool newer = version <= -14;
        const bool use_graph = version == -27;
        const int stream_count = (version == -3 || version == -15) ? 2 : (version == -4 || version == -16) ? 4 : 1;
        std::vector<cudaStream_t> streams(stream_count);
        std::vector<cublasHandle_t> handles(stream_count);
        std::vector<cudaEvent_t> done(stream_count);
        for (int i = 0; i < stream_count; ++i) {
            check_runtime(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            check_blas(cublasCreate(&handles[i]));
            check_blas(cublasSetStream(handles[i], streams[i]));
            check_runtime(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        }
        run_streamed_pass(stream_count, streams, handles, d, b, newer);
        check_runtime(cudaDeviceSynchronize());
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        if (use_graph) {
            auto graph_setup_start = std::chrono::steady_clock::now();
            check_runtime(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeGlobal));
            run_streamed_pass(stream_count, streams, handles, d, b, newer);
            check_runtime(cudaStreamEndCapture(streams[0], &graph));
            check_runtime(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            auto graph_setup_end = std::chrono::steady_clock::now();
            std::printf("CUDA Graph capture and instantiate: %.4f ms (outside timed forward)\n", std::chrono::duration<double, std::milli>(graph_setup_end - graph_setup_start).count());
            check_runtime(cudaGraphLaunch(graph_exec, streams[0]));
            check_runtime(cudaStreamSynchronize(streams[0]));
        }
        cudaEvent_t start, stop;
        check_runtime(cudaEventCreate(&start)); check_runtime(cudaEventCreate(&stop));
        check_runtime(cudaEventRecord(start, nullptr));
        for (auto stream : streams) check_runtime(cudaStreamWaitEvent(stream, start, 0));
        for (int i = 0; i < GPU_REPS; ++i) {
            if (use_graph) check_runtime(cudaGraphLaunch(graph_exec, streams[0]));
            else run_streamed_pass(stream_count, streams, handles, d, b, newer);
        }
        for (int i = 0; i < stream_count; ++i) {
            check_runtime(cudaEventRecord(done[i], streams[i]));
            check_runtime(cudaStreamWaitEvent(nullptr, done[i], 0));
        }
        check_runtime(cudaEventRecord(stop, nullptr)); check_runtime(cudaEventSynchronize(stop));
        float ms = 0; check_runtime(cudaEventElapsedTime(&ms, start, stop));
        std::printf("GPU (batch split, %d streams, %s%s): %.4f ms/forward pass (avg over %d)\n", stream_count, newer ? "LN4 attention6 unfused" : "LN2 attention4 fused", use_graph ? ", CUDA Graph" : "", ms / GPU_REPS, GPU_REPS);
        check_runtime(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));
        check_runtime(cudaEventDestroy(start)); check_runtime(cudaEventDestroy(stop));
        if (graph_exec) check_runtime(cudaGraphExecDestroy(graph_exec));
        if (graph) check_runtime(cudaGraphDestroy(graph));
        for (int i = 0; i < stream_count; ++i) {
            check_runtime(cudaEventDestroy(done[i])); check_blas(cublasDestroy(handles[i]));
            check_runtime(cudaStreamDestroy(streams[i]));
        }
        free_gpu_buffers(b);
        float *params[] = {d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w, d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w};
        for (float* p : params) check_runtime(cudaFree(p));
        return;
    }

    cublasHandle_t cublas;
    cublasCreate(&cublas);

    // Warm-up (untimed).
    gpu_forward(version, cublas, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward(version, cublas, d, b);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (version == -13) printf("GPU (mixed, direct QKV, Attention V6): %.4f ms/forward pass (avg over %d)\n", ms / GPU_REPS, GPU_REPS);
    else if (version == -2) printf("GPU (mixed, direct QKV, fused residual+LN): %.4f ms/forward pass (avg over %d)\n", ms / GPU_REPS, GPU_REPS);
    else if (version == -1) printf("GPU (mixed, direct QKV): %.4f ms/forward pass (avg over %d)\n", ms / GPU_REPS, GPU_REPS);
    else if (version == 0) printf("GPU (mixed: LN2 Attention4 Residual2 GELU2): %.4f ms/forward pass (avg over %d)\n", ms / GPU_REPS, GPU_REPS);
    else printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cublasDestroy(cublas);
    free_gpu_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [version] [gpu|cpu]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 3) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);

    // Keep the fixed seed from the supplied pipeline.
    constexpr unsigned int seed = 1234;
    std::printf("Input seed: %u\n", seed);
    std::srand(seed); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        for (int i = 0; i < ROWS * C; ++i) {
            if (!std::isfinite(gpu_out[i]) || !std::isfinite(ref_out[i])) {
                std::cerr << "Non-finite pipeline output at index " << i << std::endl;
                ok = 0;
                break;
            }
        }
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
