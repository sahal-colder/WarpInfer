#include "nv_cuda.h"
#include "../src/cuda_ops.h"
#include "../src/numeric.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status)); \
        exit(1); \
    } \
} while (0)

static void check_value(float actual, float expected, mi_dtype dtype) {
    float atol = dtype == MI_F32 ? 1e-4f : dtype == MI_F16 ? 3e-3f : 2e-2f;
    float rtol = dtype == MI_F32 ? 3e-4f : dtype == MI_F16 ? 8e-3f : 5e-2f;
    if (isfinite(actual) && fabsf(actual - expected) <= atol + rtol * fabsf(expected)) return;
    fprintf(stderr, "dtype %d: got %g, expected %g\n", dtype, actual, expected);
    exit(1);
}

static void compare_chunks(const char *root, const char *name, mi_dtype dtype, int same_precision) {
    const int page = 5, pages = 9;
    const int chunks[] = {5, 19, 1, 9, 7, 1};
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", root, name);
    NvModel m;
    NvCache reference;
    NvCuda g, serial;
    nv_model_load(&m, path);
    if (same_precision) nv_cuda_init(&serial, &m, pages, page, 1, dtype, 0);
    else nv_cache_init(&reference, &m.config, (NvOptions){pages, page, 1, 1, 0});
    nv_cuda_init(&g, &m, pages, page, 1, dtype, 1);
    nv_cuda_enable_flash_prefill(&g);

    int table[pages];
    for (int i = 0; i < pages; i++) table[i] = (i * 2 + 3) % pages;
    int start = 0;
    for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); i++) {
        int count = chunks[i], tokens[count];
        float *expected = NULL;
        for (int j = 0; j < count; j++) {
            tokens[j] = (7 + (start + j) * 17) % m.config.vocab_size;
            expected = same_precision ? nv_cuda_forward(&serial, table, tokens[j], start + j)
                : nv_forward(&m, &reference, table, tokens[j], start + j);
        }
        const float *actual = count == 1 ? nv_cuda_forward(&g, table, tokens[0], start)
            : nv_cuda_prefill(&g, table, tokens, start, count);
        for (int j = 0; j < m.config.vocab_size; j++) check_value(actual[j], expected[j], dtype);
        start += count;
    }
    assert(g.replay);

    int kv = m.config.dim / m.config.n_heads * m.config.n_kv_heads;
    size_t layer_elements = (size_t)page * 2 * kv;
    size_t bytes = m.config.n_layers * layer_elements * nv_bytes(dtype);
    void *host = nv_alloc(bytes, 1);
    void *expected_page = same_precision ? nv_alloc(bytes, 1) : NULL;
    for (int p = 0; p < pages; p++) {
        CHECK(cudaMemcpy(host, g.h_page_allocations[table[p]], bytes, cudaMemcpyDeviceToHost));
        if (same_precision) {
            CHECK(cudaMemcpy(expected_page, serial.h_page_allocations[table[p]], bytes, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < bytes / nv_bytes(dtype); j++)
                check_value(nv_unpack(host, j, dtype), nv_unpack(expected_page, j, dtype), dtype);
            continue;
        }
        for (int l = 0; l < m.config.n_layers; l++) {
            const float *k = nv_cache_key(&reference, table[p], l, 0);
            const float *v = nv_cache_value(&reference, table[p], l, 0);
            size_t offset = l * layer_elements;
            for (int j = 0; j < page * kv; j++) {
                check_value(nv_unpack(host, offset + j, dtype), k[j], dtype);
                check_value(nv_unpack(host, offset + page * kv + j, dtype), v[j], dtype);
            }
        }
    }
    printf("PASS %s dtype=%d chunk/Graph logits and physical KV slots vs %s\n",
        name, dtype, same_precision ? "same-dtype serial CUDA" : "CPU");
    free(host); free(expected_page);
    nv_cuda_free(&g);
    if (same_precision) nv_cuda_free(&serial);
    else nv_cache_free(&reference);
    nv_model_free(&m);
}

static void compare_scheduler(const char *root) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/moe.bin", root);
    NvModel m;
    NvEngine cpu, gpu;
    nv_model_load(&m, path);
    NvOptions options = {9, 5, 2, 24, 1};
    NvSampling greedy = {.temperature = 0, .top_p = 1, .ignore_eos = 1};
    nv_engine_init(&cpu, &m, options);
    nv_engine_init(&gpu, &m, options);
    assert(nv_engine_use_cuda(&gpu, MI_F32, 1));
    assert(nv_engine_use_flash_prefill(&gpu));

    int tokens[30];
    for (int i = 0; i < 30; i++) tokens[i] = 10 + i;
    for (int phase = 0; phase < 2; phase++) {
        int count = phase ? 30 : 22;
        assert(nv_engine_add(&cpu, tokens, count, 5, greedy) == phase);
        assert(nv_engine_add(&gpu, tokens, count, 5, greedy) == phase);
        while (nv_engine_step(&cpu)) {}
        while (nv_engine_step(&gpu)) {}
        assert(cpu.requests[phase]->status == NV_DONE && gpu.requests[phase]->status == NV_DONE);
        assert(!memcmp(cpu.requests[phase]->tokens, gpu.requests[phase]->tokens, (count + 5) * sizeof(int)));
    }
    assert(gpu.cache.hits == 20 && gpu.flash_prefill_tokens == 32);
    assert(cpu.forward_tokens == gpu.forward_tokens);
    puts("PASS MoE scheduler uses FlashAttention and reuses 20 prefix tokens");
    nv_engine_free(&gpu);
    nv_engine_free(&cpu);
    nv_model_free(&m);
}

static void check_routing(void) {
    const float router[] = {2,0,0,0, 0,3,0,0, 0,0,1,0, 0,0,0,4};
    const float x[] = {1,1,1,0, 0,0,1,1, 0,0,0,0};
    const int32_t expected[] = {1,0, 3,2, 0,1};
    const float gaps[] = {1.f, 3.f, 0.f};
    float *dr, *dx, *dw, weights[6];
    int32_t *di, ids[6];
    CHECK(cudaMalloc((void **)&dr, sizeof(router)));
    CHECK(cudaMalloc((void **)&dx, sizeof(x)));
    CHECK(cudaMalloc((void **)&dw, sizeof(weights)));
    CHECK(cudaMalloc((void **)&di, sizeof(ids)));
    CHECK(cudaMemcpy(dr, router, sizeof(router), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice));
    CHECK(nv_moe_route(MI_F32, dr, dx, 3, 4, 4, di, dw, 0));
    CHECK(cudaMemcpy(ids, di, sizeof(ids), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(weights, dw, sizeof(weights), cudaMemcpyDeviceToHost));
    assert(!memcmp(ids, expected, sizeof(ids)));
    for (int i = 0; i < 3; i++) {
        float top = 1.f / (1.f + expf(-gaps[i]));
        assert(fabsf(weights[2*i] - top) < 1e-6f && fabsf(weights[2*i+1] - (1.f - top)) < 1e-6f);
    }
    puts("PASS MoE expert IDs, normalized weights and ties");
    CHECK(cudaFree(dr)); CHECK(cudaFree(dx)); CHECK(cudaFree(dw)); CHECK(cudaFree(di));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check_routing();
    for (mi_dtype dtype = MI_F32; dtype <= MI_BF16; dtype++) {
        compare_chunks(argv[1], "gqa.bin", dtype, 0);
        compare_chunks(argv[1], "moe.bin", dtype, 0);
        compare_chunks(argv[1], "gqa.nvq", dtype, 0);
        compare_chunks(argv[1], "moe.nvq", dtype, 0);
    }
    compare_chunks(argv[1], "tail.nvq", MI_F32, 0);
    compare_chunks(argv[1], "perf.bin", MI_F32, 0);
    compare_chunks(argv[1], "perf.bin", MI_F16, 1);
    compare_scheduler(argv[1]);
    return 0;
}
