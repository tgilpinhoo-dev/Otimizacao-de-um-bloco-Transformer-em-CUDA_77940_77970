#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <cublasLt.h>
#include <cuda_runtime.h>
#define CUBLAS_CHECK(call) do { cublasStatus_t st=(call); if(st!=CUBLAS_STATUS_SUCCESS) { std::cerr << "cuBLAS error: " << static_cast<int>(st) << std::endl; std::exit(1); } } while(0)
// Experimental fixed-shape FFN matmul with GELU epilogue. Descriptor setup and
// heuristic selection are cached before timed iterations by the warm-up pass.
void linear_gelu_cublaslt(float* y, const float* x, const float* W,
                          int rows, int in_features, int out_features) {
    struct Context {
        cublasLtHandle_t handle{}; cublasLtMatmulDesc_t op{};
        cublasLtMatrixLayout_t A{}, B{}, D{};
        cublasLtMatmulAlgo_t algo{}; void* workspace{};
        int rows{}, in{}, out{}; bool initialized = false;
    };
    static Context ctx;
    constexpr size_t workspace_size = 4 * 1024 * 1024;
    if (!ctx.initialized) {
        ctx.rows=rows; ctx.in=in_features; ctx.out=out_features;
        CUBLAS_CHECK(cublasLtCreate(&ctx.handle));
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&ctx.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans = CUBLAS_OP_T;
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_GELU;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(ctx.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(ctx.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&ctx.A, CUDA_R_32F, in_features, out_features, in_features));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&ctx.B, CUDA_R_32F, in_features, rows, in_features));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&ctx.D, CUDA_R_32F, out_features, rows, out_features));
        cublasLtMatmulPreference_t pref; CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));
        cublasLtMatmulHeuristicResult_t result{}; int count = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(ctx.handle, ctx.op, ctx.A, ctx.B, ctx.D, ctx.D, pref, 1, &result, &count));
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
        if (count == 0) { std::cerr << "No cuBLASLt GELU algorithm available" << std::endl; std::exit(1); }
        ctx.algo=result.algo;
        if (cudaMalloc(&ctx.workspace, workspace_size) != cudaSuccess) { std::cerr << "cuBLASLt workspace allocation failed" << std::endl; std::exit(1); }
        ctx.initialized=true;
    }
    if (rows != ctx.rows || in_features != ctx.in || out_features != ctx.out) { std::cerr << "cuBLASLt GELU shape changed" << std::endl; std::exit(1); }
    const float alpha=1.f, beta=0.f;
    CUBLAS_CHECK(cublasLtMatmul(ctx.handle, ctx.op, &alpha, W, ctx.A, x, ctx.B, &beta, y, ctx.D, y, ctx.D, &ctx.algo, ctx.workspace, workspace_size, nullptr));
}
