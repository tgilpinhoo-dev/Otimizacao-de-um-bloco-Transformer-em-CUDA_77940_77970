#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

#include "project.h"
#include "finite_check.h"
#include "rng.h"
#include "reference.h"

static void layernorm_forward_test(const int version) {
    constexpr int B = 8, T = 128, C = 256; // matches the assignment's reference model (Section 4)
    constexpr int rows = B * T;
    constexpr int N = rows * C;
    constexpr float eps = 1e-5f;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_w = static_cast<float*>(std::malloc(C * sizeof(float)));
    auto* h_b = static_cast<float*>(std::malloc(C * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -2.0f, 2.0f);
    fill_random(h_w, C, 0.5f, 1.5f);
    fill_random(h_b, C, -0.5f, 0.5f);
    layernorm_forward_cpu(h_ref, h_inp, h_w, h_b, rows, C, eps);

    float *d_inp, *d_w, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, C * sizeof(float), cudaMemcpyHostToDevice));

    layernorm_forward(version, d_out, d_inp, d_w, d_b, rows, C, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(tensor_is_finite(h_out, N));
    EXPECT_TRUE(tensor_is_finite(h_ref, N));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "layernorm_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        layernorm_forward(version, d_out, d_inp, d_w, d_b, rows, C, eps);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_inp); std::free(h_w); std::free(h_b); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_w); cudaFree(d_b); cudaFree(d_out);
}


TEST(LayernormForward, V1) {
    constexpr auto version = 1;
    layernorm_forward_test(version);
}

TEST(LayernormForward, V2) {
    layernorm_forward_test(2);
}

TEST(LayernormForward, V3) {
    layernorm_forward_test(3);
}

TEST(LayernormForward, V4) {
    layernorm_forward_test(4);
}

TEST(LayernormForward, V5) {
    layernorm_forward_test(5);
}

TEST(LayernormForward, V2DifferentWidthsAndConstantRow) {
    constexpr int rows = 3;
    for (int c : {1, 7, 255, 256, 257, 513}) {
        std::vector<float> input(rows * c), weight(c), bias(c), expected(rows * c), actual(rows * c);
        for (int i = 0; i < rows * c; ++i) input[i] = i < c ? 2.0f : float((i * 13) % 31 - 15) / 7.0f;
        for (int i = 0; i < c; ++i) { weight[i] = 0.5f + float(i % 7) / 10.0f; bias[i] = float(i % 5) / 9.0f; }
        layernorm_forward_cpu(expected.data(), input.data(), weight.data(), bias.data(), rows, c, 1e-5f);
        float *di, *dw, *db, *dout;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&di, input.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dw, weight.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&db, bias.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, actual.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(di, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(dw, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(db, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int version : {2, 3, 4, 5}) {
            layernorm_forward(version, dout, di, dw, db, rows, c, 1e-5f);
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), dout, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < actual.size(); ++i) { EXPECT_TRUE(std::isfinite(actual[i])); EXPECT_NEAR(actual[i], expected[i], 1e-3f); }
        }
        cudaFree(di); cudaFree(dw); cudaFree(db); cudaFree(dout);
    }
}

// Diagnostic cases: compare against a double-precision calculation on the
// same float inputs. The official CPU difference is reported separately.
TEST(LayernormForward, NumericalStressDoubleReference) {
    constexpr int C = 256;
    constexpr float eps = 1e-5f;
    std::vector<float> input(C), weight(C, 1.0f), bias(C, 0.0f), cpu(C), actual(C);
    float *di, *dw, *db, *dout;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&di, C * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dw, C * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&db, C * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, C * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(dw, weight.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(db, bias.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    for (int test = 0; test < 5; ++test) {
        const char* names[] = {"ordinary", "constant", "offset_10000", "offset_100000", "small_variance"};
        for (int i = 0; i < C; ++i) {
            int k = (i * 13) % 31 - 15;
            input[i] = test == 0 ? k / 7.0f : test == 1 ? 2.0f : test == 2 ? 10000.0f + k * 0.1f : test == 3 ? 100000.0f + k * 0.1f : k * 0.0001f;
        }
        double mean = 0.0, variance = 0.0;
        for (float x : input) mean += double(x);
        mean /= C;
        for (float x : input) variance += (double(x) - mean) * (double(x) - mean);
        variance /= C;
        layernorm_forward_cpu(cpu.data(), input.data(), weight.data(), bias.data(), 1, C, eps);
        ASSERT_EQ(cudaSuccess, cudaMemcpy(di, input.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        for (int version : {1, 2, 3, 4, 5}) {
            layernorm_forward(version, dout, di, dw, db, 1, C, eps);
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), dout, C * sizeof(float), cudaMemcpyDeviceToHost));
            double max_cpu = 0.0, max_double = 0.0;
            for (int i = 0; i < C; ++i) {
                double expected = (double(input[i]) - mean) / std::sqrt(variance + double(eps));
                ASSERT_TRUE(std::isfinite(actual[i])) << names[test] << " version " << version;
                max_cpu = std::max(max_cpu, std::fabs(double(actual[i]) - double(cpu[i])));
                max_double = std::max(max_double, std::fabs(double(actual[i]) - expected));
            }
            std::printf("stress %s v%d: max CPU=%.9g (%s at 0.001), max double=%.9g\n", names[test], version, max_cpu, max_cpu <= 1e-3 ? "PASS" : "FAIL", max_double);
            // Diagnostic bound for these specific patterns, not the official CPU tolerance.
            EXPECT_LE(max_double, 0.002) << names[test] << " version " << version;
        }
    }
    cudaFree(di); cudaFree(dw); cudaFree(db); cudaFree(dout);
}
