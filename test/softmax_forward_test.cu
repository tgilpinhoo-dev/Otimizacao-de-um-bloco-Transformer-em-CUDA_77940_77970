#include <cstdio>
#include <cmath>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "finite_check.h"
#include "rng.h"
#include "reference.h"

static void softmax_forward_test(const int version) {
    constexpr int B = 8, T = 128, NH = 4; // matches the assignment's reference model (Section 4)
    constexpr int rows = B * NH * T;
    constexpr int C = T;
    constexpr int N = rows * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    softmax_forward_cpu(h_ref, h_inp, rows, C);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    softmax_forward(version, d_out, d_inp, rows, C);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(tensor_is_finite(h_out, N));
    EXPECT_TRUE(tensor_is_finite(h_ref, N));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "softmax_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 50;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        softmax_forward(version, d_out, d_inp, rows, C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_inp); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_out);
}


TEST(SoftmaxForward, V1) {
    constexpr auto version = 1;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V2) {
    softmax_forward_test(2);
}

TEST(SoftmaxForward, V3) {
    softmax_forward_test(3);
}

TEST(SoftmaxForward, V4) {
    softmax_forward_test(4);
}

TEST(SoftmaxForward, V2WidthsAndLargeValues) {
    constexpr int rows = 3;
    for (int c : {1, 7, 127, 128, 255, 256, 257, 513}) {
        std::vector<float> input(rows * c), expected(rows * c), actual(rows * c);
        for (int i = 0; i < rows * c; ++i) input[i] = i < c ? 1000.0f : float((i * 13) % 31 - 15) * 50.0f;
        softmax_forward_cpu(expected.data(), input.data(), rows, c);
        float *di, *dout;
        ASSERT_EQ(cudaSuccess, cudaMalloc(&di, input.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, actual.size() * sizeof(float)));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(di, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int version : {2, 3, 4}) {
        softmax_forward(version, dout, di, rows, c);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), dout, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int j = 0; j < c; ++j) {
                int i = r * c + j;
                EXPECT_TRUE(std::isfinite(actual[i]));
                EXPECT_GE(actual[i], 0.0f);
                EXPECT_NEAR(actual[i], expected[i], 1e-3f);
                sum += actual[i];
            }
            EXPECT_NEAR(sum, 1.0f, 1e-3f);
        }
        }
        cudaFree(di); cudaFree(dout);
    }
}

