#include "nv.h"
#include "moe.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

void nv_fatal(const char *message) {
    fprintf(stderr, "nanovllm: %s\n", message);
    exit(EXIT_FAILURE);
}

void *nv_alloc(size_t count, size_t size) {
    if (size && count > SIZE_MAX / size) nv_fatal("allocation size overflow");
    void *p = calloc(count ? count : 1, size);
    if (!p) nv_fatal("out of memory");
    return p;
}

static const float *tensor(NvModel *m, size_t *offset, size_t a, size_t b, size_t c) {
    size_t available = (m->mapping_size - *offset) / sizeof(float);
    if (a > available / b / c) nv_fatal("truncated checkpoint or invalid dimensions");
    const float *p = (const float *)((const char *)m->mapping + *offset);
    *offset += a * b * c * sizeof(float);
    return p;
}

static NvMatrix matrix(NvModel *m, size_t *offset, size_t count, size_t rows, size_t cols, int int8) {
    if (!int8) return (NvMatrix){tensor(m, offset, count, rows, cols), NULL};
    size_t available = m->mapping_size - *offset;
    if (count > available / cols / rows) nv_fatal("truncated INT8 matrix");
    rows *= count;
    size_t bytes = rows * cols;
    size_t padding = (4 - bytes % 4) % 4;
    if (padding > available - bytes) nv_fatal("truncated INT8 matrix padding");
    const void *data = (const char *)m->mapping + *offset;
    *offset += bytes + padding;
    const float *scales = tensor(m, offset, rows, 1, 1);
    for (size_t i = 0; i < rows; i++)
        if (!isfinite(scales[i]) || scales[i] < 0) nv_fatal("invalid INT8 row scale");
    return (NvMatrix){data, scales};
}

void nv_model_load(NvModel *m, const char *path) {
    *m = (NvModel){0};

    const uint32_t endian = 1;
    if (*(const unsigned char *)&endian != 1 || sizeof(float) != 4 || sizeof(int) != 4)
        nv_fatal("requires little-endian 32-bit int/float host");
    int fd = open(path, O_RDONLY);
    if (fd < 0) nv_fatal("cannot open model; run python3 tools/download.py");
    struct stat st;

    if (fstat(fd, &st) || st.st_size < 28 || (uintmax_t)st.st_size > SIZE_MAX)
        nv_fatal("invalid checkpoint size");
    m->mapping_size = (size_t)st.st_size;

    m->mapping = mmap(NULL, m->mapping_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->mapping == MAP_FAILED) nv_fatal("cannot map checkpoint");

    const unsigned char *header = m->mapping;
    int nvm1 = memcmp(header, "NVM1", 4) == 0;
    int int8 = memcmp(header, "NVQ1", 4) == 0;
    int tagged = nvm1 || int8;
    size_t offset = tagged ? 44 : 28;
    if (m->mapping_size < offset) nv_fatal("truncated model header");
    memcpy(&m->config, header + (tagged ? 4 : 0), 28);
    m->rms_epsilon = 1e-5f;
    m->rope_theta = 10000.f;
    if (tagged) {
        memcpy(&m->experts, header + 32, 4);
        memcpy(&m->rms_epsilon, header + 36, 4);
        memcpy(&m->rope_theta, header + 40, 4);
        if ((nvm1 || m->experts != 0) && (m->experts < 2 || m->experts > NV_MAX_EXPERTS))
            nv_fatal("invalid MoE expert count");
        if (!isfinite(m->rms_epsilon) || m->rms_epsilon <= 0 || !isfinite(m->rope_theta) || m->rope_theta <= 0)
            nv_fatal("invalid RMSNorm or RoPE configuration");
    }
    NvConfig *p = &m->config;

    if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 || p->n_heads <= 0 ||
        p->n_kv_heads <= 0 || p->seq_len <= 0 || p->vocab_size == INT_MIN ||
        abs(p->vocab_size) < 259 || p->dim % p->n_heads ||
        (p->dim / p->n_heads) % 2 || p->n_heads % p->n_kv_heads)
        nv_fatal("invalid model config (expected legacy FP32, NVM1 or NVQ1)");

    int shared = p->vocab_size > 0;
    p->vocab_size = abs(p->vocab_size);

    size_t d = (size_t)p->dim, h = (size_t)p->hidden_dim, l = (size_t)p->n_layers;
    size_t kv = (d / (size_t)p->n_heads) * (size_t)p->n_kv_heads;
    NvWeights *w = &m->weights;

    w->embedding = matrix(m, &offset, 1, (size_t)p->vocab_size, d, int8);
    w->att_norm = tensor(m, &offset, l, d, 1);
    w->wq = matrix(m, &offset, l, d, d, int8);
    w->wk = matrix(m, &offset, l, kv, d, int8);
    w->wv = matrix(m, &offset, l, kv, d, int8);
    w->wo = matrix(m, &offset, l, d, d, int8);
    w->ffn_norm = tensor(m, &offset, l, d, 1);
    size_t expert_layers = l;
    if (m->experts) {
        w->router = tensor(m, &offset, l, (size_t)m->experts, d);
        expert_layers = l * (size_t)m->experts;
    }
    w->w1 = matrix(m, &offset, expert_layers, h, d, int8);
    w->w2 = matrix(m, &offset, expert_layers, d, h, int8);
    w->w3 = matrix(m, &offset, expert_layers, h, d, int8);
    w->final_norm = tensor(m, &offset, d, 1, 1);

    if (!tagged) (void)tensor(m, &offset, (size_t)p->seq_len, d / (size_t)p->n_heads, 1);

    w->classifier = shared ? w->embedding : matrix(m, &offset, 1, (size_t)p->vocab_size, d, int8);
    if (int8 && offset != m->mapping_size) nv_fatal("unexpected trailing bytes in INT8 checkpoint");

    m->x = nv_alloc(d, sizeof(float));
    m->xb = nv_alloc(d, sizeof(float));
    m->xb2 = nv_alloc(d, sizeof(float));
    m->q = nv_alloc(d, sizeof(float));
    m->hb = nv_alloc(h, sizeof(float));
    m->hb2 = nv_alloc(h, sizeof(float));
    m->att = nv_alloc((size_t)p->n_heads * (size_t)p->seq_len, sizeof(float));
    m->logits = nv_alloc((size_t)p->vocab_size, sizeof(float));
}

void nv_model_free(NvModel *m) {
    munmap(m->mapping, m->mapping_size);
    free(m->x); free(m->xb); free(m->xb2); free(m->q);
    free(m->hb); free(m->hb2); free(m->att); free(m->logits);

    *m = (NvModel){0};
}

static void rmsnorm(float *out, const float *x, const float *weight, int n, float epsilon) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum / (float)n + epsilon);
    for (int i = 0; i < n; i++) out[i] = weight[i] * (scale * x[i]);
}

void nv_softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void matmul(float *out, const float *x, const float *w, int in, int rows) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < rows; i++) {
        float sum = 0;
        for (int j = 0; j < in; j++) sum += w[(size_t)i * (size_t)in + (size_t)j] * x[j];
        out[i] = sum;
    }
}

static void project(float *out, const float *x, NvMatrix w, size_t row, int in, int rows) {
    if (!w.scales) {
        matmul(out, x, (const float *)w.data + row * in, in, rows);
        return;
    }
    const int8_t *data = (const int8_t *)w.data + row * in;
    const float *scales = w.scales + row;
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < rows; i++) {
        float sum = 0;
        const int8_t *weights = data + (size_t)i * in;
        for (int j = 0; j < in; j++) sum += weights[j] * x[j];
        out[i] = sum * scales[i];
    }
}

static void swiglu(NvModel *m, size_t expert, float *out) {
    int d = m->config.dim, h = m->config.hidden_dim;
    project(m->hb, m->xb, m->weights.w1, expert * h, d, h);
    project(m->hb2, m->xb, m->weights.w3, expert * h, d, h);
    for (int i = 0; i < h; i++) m->hb[i] = (m->hb[i] * (1.0f / (1.0f + expf(-m->hb[i])))) * m->hb2[i];
    project(out, m->hb, m->weights.w2, expert * d, h, d);
}

float *nv_forward(NvModel *m, NvCache *cache, const int *table, int token, int pos) {
    NvConfig *p = &m->config;
    NvWeights *w = &m->weights;
    int d = p->dim, hs = d / p->n_heads;
    int kv = hs * p->n_kv_heads, group = p->n_heads / p->n_kv_heads;

    if (w->embedding.scales) {
        const int8_t *row = (const int8_t *)w->embedding.data + (size_t)token * d;
        for (int i = 0; i < d; i++) m->x[i] = row[i] * w->embedding.scales[token];
    } else {
        memcpy(m->x, (const float *)w->embedding.data + (size_t)token * d, (size_t)d * sizeof(float));
    }
    for (int layer = 0; layer < p->n_layers; layer++) {
        size_t l = (size_t)layer;

        rmsnorm(m->xb, m->x, w->att_norm + l * (size_t)d, d, m->rms_epsilon);

        float *k = nv_cache_key(cache, table[pos / cache->block_size], layer, pos % cache->block_size);
        float *v = nv_cache_value(cache, table[pos / cache->block_size], layer, pos % cache->block_size);
        project(m->q, m->xb, w->wq, l * d, d, d);
        project(k, m->xb, w->wk, l * kv, d, kv);
        project(v, m->xb, w->wv, l * kv, d, kv);

        for (int i = 0; i < d; i += 2) {
            float angle = (float)pos / powf(m->rope_theta, (float)(i % hs) / (float)hs);
            float cs = cosf(angle), sn = sinf(angle), q0 = m->q[i], q1 = m->q[i + 1];
            m->q[i] = q0 * cs - q1 * sn;
            m->q[i + 1] = q0 * sn + q1 * cs;
            if (i < kv) {
                float k0 = k[i], k1 = k[i + 1];
                k[i] = k0 * cs - k1 * sn;
                k[i + 1] = k0 * sn + k1 * cs;
            }
        }

#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int head = 0; head < p->n_heads; head++) {
            float *q = m->q + head * hs;

            float *att = m->att + (size_t)head * (size_t)p->seq_len;

            for (int t = 0; t <= pos; t++) {
                const float *kt = nv_cache_key(cache, table[t / cache->block_size], layer,
                                               t % cache->block_size) + (head / group) * hs;
                float score = 0;
                for (int j = 0; j < hs; j++) score += q[j] * kt[j];

                att[t] = score / sqrtf((float)hs);
            }
            nv_softmax(att, pos + 1);

            float *out = m->xb + head * hs;
            memset(out, 0, (size_t)hs * sizeof(float));

            for (int t = 0; t <= pos; t++) {
                const float *vt = nv_cache_value(cache, table[t / cache->block_size], layer,
                                                 t % cache->block_size) + (head / group) * hs;
                for (int j = 0; j < hs; j++) out[j] += att[t] * vt[j];
            }
        }

        project(m->xb2, m->xb, w->wo, l * d, d, d);
        for (int i = 0; i < d; i++) m->x[i] += m->xb2[i];

        rmsnorm(m->xb, m->x, w->ffn_norm + l * (size_t)d, d, m->rms_epsilon);
        if (m->experts) {
            float scores[NV_MAX_EXPERTS], weights[2];
            int32_t ids[2];
            matmul(scores, m->xb, w->router + l * m->experts * d, d, m->experts);
            nv_moe_top2(scores, m->experts, ids, weights);
            for (int i = 0; i < 2; i++) {
                swiglu(m, l * m->experts + ids[i], m->xb2);
                for (int j = 0; j < d; j++) m->x[j] += weights[i] * m->xb2[j];
            }
        } else {
            swiglu(m, l, m->xb);
            for (int i = 0; i < d; i++) m->x[i] += m->xb[i];
        }
    }

    rmsnorm(m->x, m->x, w->final_norm, d, m->rms_epsilon);

    project(m->logits, m->x, w->classifier, 0, d, p->vocab_size);

    return m->logits;
}
