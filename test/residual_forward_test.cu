#include <cstdio>
#include <cmath>
#include <gtest/gtest.h>

#include "project.h"
#include "finite_check.h"
#include <limits>
#include "rng.h"
#include "reference.h"

static void residual_forward_test(const int version) {
    constexpr int N = 1 << 20;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_a = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_b = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_a, N, -2.0f, 2.0f);
    fill_random(h_b, N, -2.0f, 2.0f);
    residual_forward_cpu(h_ref, h_a, h_b, N);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));

    residual_forward(version, d_out, d_a, d_b, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(tensor_is_finite(h_out, N));
    EXPECT_TRUE(tensor_is_finite(h_ref, N));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-4f, "residual_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        residual_forward(version, d_out, d_a, d_b, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_a); std::free(h_b); std::free(h_out); std::free(h_ref);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
}


TEST(ResidualForward, V1) {
    constexpr auto version = 1;
    residual_forward_test(version);
}

TEST(TensorValidation, RejectsNonFiniteValues) {
    const float valid[] = {0.0f, 1.0f, -2.0f};
    const float nan_value[] = {0.0f, std::numeric_limits<float>::quiet_NaN()};
    const float inf_value[] = {std::numeric_limits<float>::infinity()};
    EXPECT_TRUE(tensor_is_finite(valid, 3));
    EXPECT_FALSE(tensor_is_finite(nan_value, 2));
    EXPECT_FALSE(tensor_is_finite(inf_value, 1));
}

TEST(ResidualForward, V2) {
    constexpr auto version = 2;
    residual_forward_test(version);
}

TEST(ResidualForward, V3) {
    residual_forward_test(3);
}

TEST(ResidualForward, V4) { residual_forward_test(4); }
TEST(ResidualForward, V5) { residual_forward_test(5); }
TEST(ResidualForward, V6) { residual_forward_test(6); }
TEST(ResidualForward, V7) { residual_forward_test(7); }

TEST(ResidualForward, V3SizesAndOffsets) {
    constexpr int size = 1028;
    float a[size], b[size], out[size];
    for (int i = 0; i < size; ++i) { a[i] = float(i) * 0.25f; b[i] = float(i % 11) - 5.0f; }
    float *da, *db, *dout;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&da, sizeof(a)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&db, sizeof(b)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, sizeof(out)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    for (int version : {3, 4, 5, 6, 7}) for (int n : {1, 2, 3, 4, 7, 255, 256, 257, 1025}) for (int offset : {0, 1}) {
        ASSERT_EQ(cudaSuccess, cudaMemset(dout, 0, sizeof(out)));
        residual_forward(version, dout + offset, da + offset, db + offset, n);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(out, dout, sizeof(out), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) EXPECT_FLOAT_EQ(out[offset+i], a[offset+i] + b[offset+i]);
        EXPECT_FLOAT_EQ(out[offset+n], 0.0f);
        if (offset) EXPECT_FLOAT_EQ(out[0], 0.0f);
    }
    cudaFree(da); cudaFree(db); cudaFree(dout);
}

TEST(ResidualForward, V2TailAndUnaligned) {
    constexpr int n = 7;
    const float a[n + 1] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float b[n + 1] = {0, 7, 6, 5, 4, 3, 2, 1};
    float out[n + 1] = {};
    float *da, *db, *dout;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&da, sizeof(a)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&db, sizeof(b)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dout, sizeof(out)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    for (int offset : {0, 1}) {
        residual_forward(2, dout + offset, da + offset, db + offset, n);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(out, dout, sizeof(out), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) EXPECT_FLOAT_EQ(out[offset + i], a[offset + i] + b[offset + i]);
    }
    cudaFree(da); cudaFree(db); cudaFree(dout);
}

