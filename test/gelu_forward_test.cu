
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "finite_check.h"
#include "rng.h"
#include "reference.h"

static void gelue_test(const int version) {
    constexpr int N = 1 << 20; // 1M elements; big enough that timing isn't launch-overhead-dominated
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    gelu_forward_cpu(h_ref, h_inp, N);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    gelu_forward(version, d_out, d_inp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(tensor_is_finite(h_out, N));
    EXPECT_TRUE(tensor_is_finite(h_ref, N));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "gelu_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        gelu_forward(version, d_out, d_inp, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_inp); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_out);
}


TEST(Gelu, V1) {
    constexpr auto version = 1;
    gelue_test(version);
}

TEST(Gelu, V2) {
    gelue_test(2);
}

TEST(Gelu, V3) {
    gelue_test(3);
}

TEST(Gelu, V3AccuracyAndAlignment) {
    constexpr int n = 10001;
    std::vector<float> input(n + 1), expected(n), output(n + 1);
    for (int i = 0; i <= n; ++i) input[i] = -20.0f + 40.0f * i / n;
    float *di, *dout;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&di, input.size() * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, output.size() * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(di, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int offset : {0, 1}) {
        gelu_forward_cpu(expected.data(), input.data() + offset, n);
        gelu_forward(3, dout + offset, di + offset, n);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(output.data(), dout, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (int i = 0; i < n; ++i) {
            ASSERT_TRUE(std::isfinite(output[offset + i]));
            max_diff = fmaxf(max_diff, fabsf(output[offset + i] - expected[i]));
        }
        std::printf("GELU V3 offset=%d max abs diff=%.9g\n", offset, max_diff);
        EXPECT_LE(max_diff, 1e-3f);
    }
    cudaFree(di); cudaFree(dout);
}

TEST(Gelu, V2TailAndUnaligned) {
    constexpr int n = 7;
    const float input[n + 1] = {-3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 3.0f};
    float output[n + 1] = {};
    float expected[n + 1] = {};
    float *d_in, *d_out;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_in, sizeof(input)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, sizeof(output)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_in, input, sizeof(input), cudaMemcpyHostToDevice));
    for (int offset : {0, 1}) {
        gelu_forward_cpu(expected + offset, input + offset, n);
        gelu_forward(2, d_out + offset, d_in + offset, n);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(output, d_out, sizeof(output), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) EXPECT_NEAR(output[offset + i], expected[offset + i], 1e-3f);
    }
    cudaFree(d_in); cudaFree(d_out);
}
