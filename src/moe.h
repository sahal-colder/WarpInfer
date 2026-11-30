#ifndef NV_MOE_H
#define NV_MOE_H
#include <math.h>
#include <stdint.h>

#define NV_MAX_EXPERTS 32

#ifdef __CUDACC__
__host__ __device__
#endif
static inline void nv_moe_top2(const float *scores, int count, int32_t *ids, float *weights) {
    int first = 0, second = 1;
    if (scores[second] > scores[first]) { first = 1; second = 0; }
    for (int i = 2; i < count; i++) {
        if (scores[i] > scores[first]) { second = first; first = i; }
        else if (scores[i] > scores[second]) second = i;
    }
    ids[0] = first;
    ids[1] = second;
    /* Softmax over the selected pair equals softmax over all experts followed by renormalization. */
    float ratio = expf(scores[second] - scores[first]);
    weights[0] = 1.f / (1.f + ratio);
    weights[1] = ratio * weights[0];
}
#endif
