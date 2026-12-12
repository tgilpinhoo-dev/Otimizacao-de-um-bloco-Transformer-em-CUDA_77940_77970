#include <cstdio>
#include <cmath>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "finite_check.h"
#include "rng.h"
#include "reference.h"

void attention_forward_interleaved(float* out, const float* qkv, int B, int T, int NH, int HS);
void attention_forward_interleaved_v6(float* out, const float* qkv, int B, int T, int NH, int HS);

static void attention_forward_test(const int version) {
    constexpr int B = 8;
    constexpr int T = 128;
    constexpr int NH = 4;
    constexpr int HS = 64; // C = 256, matches the assignment's reference model
    constexpr int C = NH * HS;
    constexpr int N = B * T * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_q = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_k = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_v = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_q, N, -1.0f, 1.0f);
    fill_random(h_k, N, -1.0f, 1.0f);
    fill_random(h_v, N, -1.0f, 1.0f);
    attention_forward_cpu(h_ref, h_q, h_k, h_v, B, T, NH, HS);

    float *d_q, *d_k, *d_v, *d_out;
    CUDA_CHECK(cudaMalloc(&d_q, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, N * sizeof(float), cudaMemcpyHostToDevice));

    attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(tensor_is_finite(h_out, N));
    EXPECT_TRUE(tensor_is_finite(h_ref, N));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "attention_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 20;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_q); std::free(h_k); std::free(h_v); std::free(h_out); std::free(h_ref);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
}


TEST(AttentionForward, V1) {
    constexpr auto version = 1;
    attention_forward_test(version);
}
TEST(AttentionForward, V2) {
    constexpr auto version = 2;
    attention_forward_test(version);
}

TEST(AttentionForward, V3) {
    attention_forward_test(3);
}

TEST(AttentionForward, V4) {
    attention_forward_test(4);
}

TEST(AttentionForward, V5) {
    attention_forward_test(5);
}

TEST(AttentionForward, V6) {
    attention_forward_test(6);
}

TEST(AttentionForward, V6SmallSanitizer) {
    constexpr int B = 1, T = 17, NH = 1, HS = 64, N = B * T * NH * HS;
    std::vector<float> q(N), k(N), v(N), expected(N), actual(N);
    for (int i = 0; i < N; ++i) {
        q[i] = float((i * 13) % 29 - 14) / 14.0f;
        k[i] = float((i * 7) % 23 - 11) / 11.0f;
        v[i] = float((i * 5) % 19 - 9) / 9.0f;
    }
    attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(), B, T, NH, HS);
    float *dq, *dk, *dv, *dout;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dq, N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dk, N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dv, N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(dq, q.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(dk, k.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(dv, v.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    attention_forward(6, dout, dq, dk, dv, B, T, NH, HS);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), dout, N * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i) {
        ASSERT_TRUE(std::isfinite(actual[i]));
        EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "index " << i;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
}

TEST(AttentionForward, V3V4V5V6SizesAndCausality) {
    for (int version : {3, 4, 5, 6}) {
    for (int T : {1, 7, 15, 16, 17, 33, 128, 256}) for (int HS : {1, 17, 32, 64, 65}) {
        constexpr int B = 1, NH = 2;
        int n = B * T * NH * HS;
        std::vector<float> q(n), k(n), v(n), expected(n), actual(n), changed(n);
        for (int i = 0; i < n; ++i) {
            q[i] = float((i * 13) % 29 - 14) / 14.0f;
            k[i] = float((i * 7) % 23 - 11) / 11.0f;
            v[i] = float((i * 5) % 19 - 9) / 9.0f;
        }
        attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(), B, T, NH, HS);
        float *dq, *dk, *dv, *dout;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dq, n * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dk, n * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dv, n * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, n * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(dq, q.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(dk, k.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(dv, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        attention_forward(version, dout, dq, dk, dv, B, T, NH, HS);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            ASSERT_TRUE(std::isfinite(actual[i])) << "T=" << T << " HS=" << HS;
            EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "T=" << T << " HS=" << HS << " i=" << i;
        }
        if (T > 1) {
            for (int i = (T - 1) * NH * HS; i < n; ++i) { k[i] += 10.0f; v[i] -= 20.0f; }
            ASSERT_EQ(cudaSuccess, cudaMemcpy(dk, k.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            ASSERT_EQ(cudaSuccess, cudaMemcpy(dv, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            attention_forward(version, dout, dq, dk, dv, B, T, NH, HS);
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            ASSERT_EQ(cudaSuccess, cudaMemcpy(changed.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < (T - 1) * NH * HS; ++i) EXPECT_NEAR(changed[i], actual[i], 1e-6f);
        }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }
    }
}

TEST(AttentionForward, InterleavedQkvMatchesReference) {
    constexpr int B = 2, NH = 2;
    for (int T : {1, 7, 15, 16, 17, 33, 128, 256}) for (int HS : {1, 17, 64, 65}) {
        int C = NH * HS, n = B * T * C;
        std::vector<float> q(n), k(n), v(n), qkv(3 * n), expected(n), actual(n);
        for (int i = 0; i < n; ++i) {
            q[i] = float((i * 13) % 29 - 14) / 14.0f;
            k[i] = float((i * 7) % 23 - 11) / 11.0f;
            v[i] = float((i * 5) % 19 - 9) / 9.0f;
            int row = i / C, col = i % C;
            qkv[row * 3 * C + col] = q[i];
            qkv[row * 3 * C + C + col] = k[i];
            qkv[row * 3 * C + 2 * C + col] = v[i];
        }
        attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(), B, T, NH, HS);
        float *d_qkv, *d_out;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&d_qkv, qkv.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, actual.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(d_qkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int version : {4, 6}) {
            if (version == 4) attention_forward_interleaved(d_out, d_qkv, B, T, NH, HS);
            else attention_forward_interleaved_v6(d_out, d_qkv, B, T, NH, HS);
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                ASSERT_TRUE(std::isfinite(actual[i]));
                EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "V=" << version << " T=" << T << " HS=" << HS << " i=" << i;
            }
        }
        cudaFree(d_qkv); cudaFree(d_out);
    }
}
