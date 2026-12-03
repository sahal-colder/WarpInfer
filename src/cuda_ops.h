#ifndef NV_CUDA_OPS_H
#define NV_CUDA_OPS_H
#include "nv_attention.h"
#ifdef __cplusplus
extern "C" {
#endif

cudaError_t nv_moe_route(mi_dtype dtype, const float *router, const void *x, int rows, int dim,
    int experts, int32_t *ids, float *weights, cudaStream_t stream);
cudaError_t nv_expert_gemv(mi_dtype dtype, const void *w, const void *x, void *y, int out, int in,
    int routes, const int32_t *ids, int shared_input, cudaStream_t stream);
cudaError_t nv_int8_gemv(mi_dtype dtype, const int8_t *w, const float *scales, const void *x,
    void *y, int out, int in, int rows, const int32_t *ids, int shared_input, cudaStream_t stream);
cudaError_t nv_embedding_int8(mi_dtype dtype, const int8_t *w, const float *scales,
    const int32_t *tokens, void *out, int rows, int dim, int vocab, int32_t *err, cudaStream_t stream);
cudaError_t nv_moe_add(mi_dtype dtype, void *x, const void *y, const float *weights,
    int rows, int dim, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
#endif
