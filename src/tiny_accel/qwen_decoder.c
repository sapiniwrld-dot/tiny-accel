/* Multi-threaded KV-cache decoder for Qwen3.5 text models (macOS, Arm NEON).
 *
 * Up to MAX_BATCH consecutive tokens go through each layer together, so a
 * prompt reads and expands every weight once per batch, not once per token.
 * Results are identical for any batch size.
 *
 * Weights are NVFP4: 4-bit E2M1 floats with one E4M3 scale per 16 inputs.
 * Twice an E2M1 value is always one of 0, 1, 2, 3, 4, 6, 8, 12 (and its
 * negative), so a table lookup turns weights into exact int8 and the matmul
 * runs on SDOT. Activations are quantized to int8 with one scale per 16
 * values. The output head uses int8 weights with one scale per 16 inputs.
 *
 * The NVFP4 matrices are used in place, straight from the caller's (memory
 * mapped) model files, so they cost no private memory: the system can drop and
 * reload those pages without swapping. Only the output head is a copy.
 */
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "neon_math.h"

#define CONV 4 /* kernel size of the linear-attention convolution */
#define MAX_BATCH 32
/* Unpacked int8 weights: blocks of 4 output rows. For every group of 16
 * inputs a block holds 4 rows x 4 inputs per vector, then 4 fp16 scales. */
#define INT8_GROUP 72

typedef struct {
    int rows, cols;
    const uint8_t *codes, *scales; /* NVFP4, row-major, borrowed */
} Mat;

typedef struct {
    int full; /* 1: softmax attention, 0: gated delta net */
    Mat gate, up, down, qkv, z, out, q, k, v, o;
    float *norm1, *norm2, *qnorm, *knorm; /* RMSNorm multipliers */
    float *conv, *a, *b, *a_log, *dt_bias, *gnorm;
    float *state, *hist;  /* recurrent state; last CONV-1 qkv vectors */
    float16_t *kc, *vc;   /* [kv head][position][head_dim] */
} Layer;

typedef struct {
    int V, C, F, L, H, KV, D, RD;  /* RD: rotary dims */
    int GK, GV, GD;                /* delta net: key heads, value heads, dim */
    int T, pos;
    float eps, theta;
    const uint16_t *embed; /* bf16, borrowed from the caller */
    uint8_t *head; /* tied embedding, unpacked int8 */
    float *norm;
    Layer *layers;
    float *x, *h, *f1, *f2, *f3, *att;
    int8_t *q8;
    float *qs;
} Model;

static void *zalloc(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 128, bytes + 128)) abort();
    memset(p, 0, bytes + 128);
    return p;
}

static void parallel(int n, void (^body)(int)) {
    if (n == 1) {
        body(0);
        return;
    }
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t i) { body((int)i); });
}

/* ---------------------------------------------------------------- matmul */

/* One int8 scale per 16 values. n is a multiple of 16. */
static void quantize(const float *x, int n, int8_t *q, float *scale) {
    for (int g = 0; g < n / 16; g++, x += 16, q += 16) {
        float32x4_t v[4], m = vdupq_n_f32(0);
        for (int j = 0; j < 4; j++) {
            v[j] = vld1q_f32(x + 4 * j);
            m = vmaxq_f32(m, vabsq_f32(v[j]));
        }
        float amax = vmaxvq_f32(m);
        float s = amax > 1e-30f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
        int16x4_t h[4];
        for (int j = 0; j < 4; j++)
            h[j] = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[j], inv)));
        vst1q_s8(q, vcombine_s8(vqmovn_s16(vcombine_s16(h[0], h[1])),
                                vqmovn_s16(vcombine_s16(h[2], h[3]))));
        scale[g] = s;
    }
}

/* 16 inputs of 4 consecutive rows: doubled weights as int8, one row each. */
static inline void fp4_rows(const uint8_t *c, size_t row_bytes,
                            int8x16_t v[4]) {
    const int8x16_t tab = {0, 1, 2, 3, 4, 6, 8, 12,
                           0, -1, -2, -3, -4, -6, -8, -12};
    const uint8x16_t low = vdupq_n_u8(15);
    for (int i = 0; i < 4; i += 2, c += 2 * row_bytes) {
        uint8x16_t a = vcombine_u8(vld1_u8(c), vld1_u8(c + row_bytes));
        uint8x16_t lo = vandq_u8(a, low), hi = vshrq_n_u8(a, 4);
        v[i] = vqtbl1q_s8(tab, vzip1q_u8(lo, hi));
        v[i + 1] = vqtbl1q_s8(tab, vzip2q_u8(lo, hi));
    }
}

/* E4M3 scales of 4 consecutive rows, halved to undo the doubled weights. */
static inline float32x4_t fp4_scales(const uint8_t *s, size_t groups) {
    int32x4_t u = {(int8_t)s[0], (int8_t)s[groups], (int8_t)s[2 * groups],
                   (int8_t)s[3 * groups]};
    /* Line the fields up with fp32, then fix the exponent bias. */
    u = vandq_s32(vshlq_n_s32(u, 20), vdupq_n_s32((int)0x87F00000));
    return vmulq_n_f32(vreinterpretq_f32_s32(u), 0x1p119f);
}

/* y[0..3] for 4 rows and one token. */
static void fp4_single(const uint8_t *codes, const uint8_t *scales,
                       const int8_t *q, const float *qs, int groups,
                       float *y) {
    const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0);
    for (int g = 0; g < groups; g++) {
        int8x16_t v[4], x = vld1q_s8(q + 16 * g);
        fp4_rows(codes + 8 * g, (size_t)groups * 8, v);
        int32x4_t i = vpaddq_s32(
            vpaddq_s32(vdotq_s32(zero, v[0], x), vdotq_s32(zero, v[1], x)),
            vpaddq_s32(vdotq_s32(zero, v[2], x), vdotq_s32(zero, v[3], x)));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(i),
                        vmulq_n_f32(fp4_scales(scales + g, groups), qs[g]));
    }
    vst1q_f32(y, acc);
}

/* Unpack 4 rows once, for use with many tokens. */
static void fp4_unpack(const uint8_t *codes, const uint8_t *scales,
                       int groups, uint8_t *out) {
    for (int g = 0; g < groups; g++, out += INT8_GROUP) {
        int8x16_t v[4];
        fp4_rows(codes + 8 * g, (size_t)groups * 8, v);
        int32x4x2_t a = vzipq_s32(vreinterpretq_s32_s8(v[0]),
                                  vreinterpretq_s32_s8(v[2]));
        int32x4x2_t b = vzipq_s32(vreinterpretq_s32_s8(v[1]),
                                  vreinterpretq_s32_s8(v[3]));
        int32x4x2_t lo = vzipq_s32(a.val[0], b.val[0]);
        int32x4x2_t hi = vzipq_s32(a.val[1], b.val[1]);
        vst1q_s32((int32_t *)out, lo.val[0]);
        vst1q_s32((int32_t *)(out + 16), lo.val[1]);
        vst1q_s32((int32_t *)(out + 32), hi.val[0]);
        vst1q_s32((int32_t *)(out + 48), hi.val[1]);
        vst1_f16((float16_t *)(out + 64),
                 vcvt_f16_f32(fp4_scales(scales + g, groups)));
    }
}

/* One unpacked block times nt tokens. Token t reads q + t * cols and
 * qs + t * groups, and writes y[t * rows .. +3]. nt is a constant at every
 * call, so the token loops unroll. */
static inline __attribute__((always_inline)) void int8_kernel(
    const uint8_t *w, const int8_t *q, const float *qs, int groups, int nt,
    float *y, int rows) {
    const size_t cols = (size_t)groups * 16;
    float32x4_t acc[8];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0);
    for (int g = 0; g < groups; g++, q += 16, w += INT8_GROUP) {
        const int8_t *p = (const int8_t *)w;
        int8x16_t v0 = vld1q_s8(p), v1 = vld1q_s8(p + 16);
        int8x16_t v2 = vld1q_s8(p + 32), v3 = vld1q_s8(p + 48);
        float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(w + 64)));
        for (int t = 0; t < nt; t++) {
            int8x16_t x = vld1q_s8(q + t * cols);
            int32x4_t i = vdupq_n_s32(0);
            i = vdotq_laneq_s32(i, v0, x, 0);
            i = vdotq_laneq_s32(i, v1, x, 1);
            i = vdotq_laneq_s32(i, v2, x, 2);
            i = vdotq_laneq_s32(i, v3, x, 3);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(i),
                               vmulq_n_f32(ws, qs[(size_t)t * groups + g]));
        }
    }
    for (int t = 0; t < nt; t++) vst1q_f32(y + (size_t)t * rows, acc[t]);
}

#define INT8_BLOCK(NT)                                                      \
    static void int8_##NT(const uint8_t *w, const int8_t *q,                \
                          const float *qs, int groups, float *y, int rows) {\
        int8_kernel(w, q, qs, groups, NT, y, rows);                         \
    }
INT8_BLOCK(1) INT8_BLOCK(4) INT8_BLOCK(8)

/* y[t] = A x[t] for n tokens, stored one after another. */
static void matmul(Model *m, const Mat *a, const float *x, int n, float *y) {
    const int cols = a->cols, rows = a->rows, groups = cols / 16;
    const int blocks = rows / 4;
    const int per_task = 1 + 262144 / (cols * 4 * n); /* ~256k MACs each */
    int8_t *q8 = m->q8;
    float *qs = m->qs;
    parallel(n, ^(int t) {
        quantize(x + (size_t)t * cols, cols, q8 + (size_t)t * cols,
                 qs + (size_t)t * groups);
    });
    parallel((blocks + per_task - 1) / per_task, ^(int task) {
        uint8_t w[n > 1 ? groups * INT8_GROUP : 1];
        int end = (task + 1) * per_task;
        if (end > blocks) end = blocks;
        for (int b = task * per_task; b < end; b++) {
            const uint8_t *codes = a->codes + (size_t)b * 4 * groups * 8;
            const uint8_t *scales = a->scales + (size_t)b * 4 * groups;
            if (n == 1) {
                fp4_single(codes, scales, q8, qs, groups, y + 4 * b);
                continue;
            }
            fp4_unpack(codes, scales, groups, w);
            for (int t = 0, nt; t < n; t += nt) {
                nt = n - t >= 8 ? 8 : n - t >= 4 ? 4 : 1;
                (nt == 8 ? int8_8 : nt == 4 ? int8_4 : int8_1)(
                    w, q8 + (size_t)t * cols, qs + (size_t)t * groups,
                    groups, y + (size_t)t * rows + 4 * b, rows);
            }
        }
    });
}

/* The int8 output head, for one token. */
static void head_matvec(Model *m, const float *x, float *y) {
    const int groups = m->C / 16, blocks = m->V / 4;
    const int per_task = 1 + 262144 / (m->C * 4);
    int8_t *q8 = m->q8;
    float *qs = m->qs;
    quantize(x, m->C, q8, qs);
    parallel((blocks + per_task - 1) / per_task, ^(int task) {
        int end = (task + 1) * per_task;
        if (end > blocks) end = blocks;
        for (int b = task * per_task; b < end; b++)
            int8_1(m->head + (size_t)b * groups * INT8_GROUP, q8, qs, groups,
                   y + 4 * b, m->V);
    });
}

/* ------------------------------------------------------------ fp32 parts */

static inline float dot(const float *a, const float *b, int n) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0),
                        vdupq_n_f32(0)};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++)
            s[j] = vfmaq_f32(s[j], vld1q_f32(a + i + 4 * j),
                             vld1q_f32(b + i + 4 * j));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

static void rms_norm(const float *x, const float *g, int n, float eps,
                     float *y) {
    float s = 1.0f / sqrtf(dot(x, x, n) / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * s * g[i];
}

static inline float32x4_t sigmoid4(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1);
    return vdivq_f32(one, vaddq_f32(one, vexp(vnegq_f32(x))));
}

/* y *= silu(g) or y *= sigmoid(g) */
static void mul_silu(float *y, const float *g, int n) {
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(g + i);
        v = vmulq_f32(v, sigmoid4(v));
        vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), v));
    }
}

static void mul_sigmoid(float *y, const float *g, int n) {
    for (int i = 0; i < n; i += 4)
        vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i),
                                   sigmoid4(vld1q_f32(g + i))));
}

/* ---------------------------------------------------------- token mixers */

static void rotate(const Model *m, int pos, float *x) {
    const int h = m->RD / 2;
    for (int i = 0; i < h; i++) {
        float ang = pos * powf(m->theta, -(float)i / h);
        float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + h];
        x[i] = a * c - b * s;
        x[i + h] = b * c + a * s;
    }
}

/* One query head attending to the first len cached positions. */
static void attend(const Model *m, const float16_t *kc, const float16_t *vc,
                   const float *q, int len, float *att, float *o) {
    const int D = m->D;
    const float scale = 1.0f / sqrtf((float)D);
    float mx = -INFINITY, sum = 0;
    for (int t = 0; t < len; t++) {
        const float16_t *kt = kc + (size_t)t * D;
        float32x4_t a = vdupq_n_f32(0), b = a;
        for (int i = 0; i < D; i += 8) {
            float16x8_t kv = vld1q_f16(kt + i);
            a = vfmaq_f32(a, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kv)));
            b = vfmaq_f32(b, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kv));
        }
        att[t] = vaddvq_f32(vaddq_f32(a, b)) * scale;
        mx = fmaxf(mx, att[t]);
    }
    for (int t = 0; t < len; t++) sum += att[t] = expf(att[t] - mx);
    memset(o, 0, sizeof(float) * D);
    for (int t = 0; t < len; t++) {
        const float16_t *vt = vc + (size_t)t * D;
        float p = att[t] / sum;
        for (int i = 0; i < D; i++) o[i] += p * (float)vt[i];
    }
}

static void attention(Model *m, Layer *l, const float *x, int n, float *y) {
    const int D = m->D, H = m->H, KV = m->KV, T = m->T;
    float *q = m->f1, *k = m->f2, *v = m->f3, *o = m->f2;
    matmul(m, &l->k, x, n, k);
    matmul(m, &l->v, x, n, v);
    parallel(KV, ^(int h) {
        for (int t = 0; t < n; t++) {
            size_t from = ((size_t)t * KV + h) * D;
            size_t to = ((size_t)h * T + m->pos + t) * D;
            rms_norm(k + from, l->knorm, D, m->eps, k + from);
            rotate(m, m->pos + t, k + from);
            for (int i = 0; i < D; i++) {
                l->kc[to + i] = (float16_t)k[from + i];
                l->vc[to + i] = (float16_t)v[from + i];
            }
        }
    });
    matmul(m, &l->q, x, n, q); /* per head: query then output gate */
    parallel(H, ^(int h) {
        const size_t cache = (size_t)(h / (H / KV)) * T * D;
        for (int t = 0; t < n; t++) {
            float *qh = q + ((size_t)t * H + h) * 2 * D;
            float *oh = o + ((size_t)t * H + h) * D;
            rms_norm(qh, l->qnorm, D, m->eps, qh);
            rotate(m, m->pos + t, qh);
            /* Causal: later tokens of the batch are cached but not read. */
            attend(m, l->kc + cache, l->vc + cache, qh, m->pos + t + 1,
                   m->att + (size_t)h * T, oh);
            mul_sigmoid(oh, qh + D, D);
        }
    });
    matmul(m, &l->o, o, n, y);
}

/* Causal depthwise convolution + SiLU on channels [from, to), then keep the
 * last CONV-1 inputs for the next call. */
static void convolve(Layer *l, float *u, int n, int N, int from, int to) {
    float *h0 = l->hist, *h1 = h0 + N, *h2 = h1 + N;
    for (int t = 0; t < n; t++) {
        float *ut = u + (size_t)t * N;
        for (int i = from; i < to; i++) {
            const float *w = l->conv + CONV * i;
            float in = ut[i];
            ut[i] = w[0] * h0[i] + w[1] * h1[i] + w[2] * h2[i] + w[3] * in;
            h0[i] = h1[i], h1[i] = h2[i], h2[i] = in;
        }
        for (int i = from; i < to; i += 4) {
            float32x4_t v = vld1q_f32(ut + i);
            vst1q_f32(ut + i, vmulq_f32(v, sigmoid4(v)));
        }
    }
}

/* One token of one value head: update the state S, then read it with q. */
static void delta_head(const Model *m, const Layer *l, int h, const float *x,
                       const float *q, const float *k, const float *v,
                       float *S, float *o) {
    const int D = m->GD, C = m->C;
    float beta = 1.0f / (1.0f + expf(-dot(l->b + h * C, x, C)));
    float a = dot(l->a + h * C, x, C) + l->dt_bias[h];
    float soft = a > 0 ? a + log1pf(expf(-a)) : log1pf(expf(a));
    float decay = expf(-expf(l->a_log[h]) * soft);
    float delta[D];
    memset(delta, 0, sizeof delta);
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) delta[j] += k[i] * S[i * D + j];
    for (int j = 0; j < D; j++) delta[j] = (v[j] - decay * delta[j]) * beta;
    memset(o, 0, sizeof(float) * D);
    for (int i = 0; i < D; i++) {
        float *Si = S + i * D;
        for (int j = 0; j < D; j++) {
            Si[j] = Si[j] * decay + k[i] * delta[j];
            o[j] += q[i] * Si[j];
        }
    }
}

static void delta_net(Model *m, Layer *l, const float *x, int n, float *y) {
    const int D = m->GD, GK = m->GK, GV = m->GV, C = m->C;
    const int NK = GK * D, NV = GV * D, N = 2 * NK + NV, rep = GV / GK;
    float *u = m->f1, *z = m->f2, *o = m->f3;
    matmul(m, &l->qkv, x, n, u);
    matmul(m, &l->z, x, n, z);
    parallel(2 * GK + GV, ^(int h) {
        convolve(l, u, n, N, h * D, (h + 1) * D);
        if (h >= 2 * GK) return;
        for (int t = 0; t < n; t++) { /* unit-length queries and keys */
            float *p = u + (size_t)t * N + h * D;
            float s = 1.0f / sqrtf(dot(p, p, D) + 1e-6f);
            if (h < GK) s /= sqrtf((float)D);
            for (int i = 0; i < D; i++) p[i] *= s;
        }
    });
    parallel(GV, ^(int h) {
        for (int t = 0; t < n; t++) {
            const float *q = u + (size_t)t * N + (h / rep) * D;
            float *oh = o + (size_t)t * NV + h * D;
            delta_head(m, l, h, x + (size_t)t * C, q, q + NK,
                       u + (size_t)t * N + 2 * NK + h * D,
                       l->state + (size_t)h * D * D, oh);
            rms_norm(oh, l->gnorm, D, m->eps, oh);
            mul_silu(oh, z + (size_t)t * NV + h * D, D);
        }
    });
    matmul(m, &l->out, o, n, y);
}

/* ------------------------------------------------------------ public API */

Model *qw_new(const int *d, float eps, float theta, const uint16_t *embed) {
    Model *m = zalloc(sizeof(Model));
    m->V = d[0], m->C = d[1], m->F = d[2], m->L = d[3], m->H = d[4];
    m->KV = d[5], m->D = d[6], m->RD = d[7], m->GK = d[8], m->GV = d[9];
    m->GD = d[10], m->T = d[11];
    m->eps = eps, m->theta = theta, m->embed = embed;
    m->layers = zalloc(sizeof(Layer) * m->L);
    int qkv = (2 * m->GK + m->GV) * m->GD, wide = m->F;
    if (wide < qkv) wide = qkv;
    if (wide < 2 * m->H * m->D) wide = 2 * m->H * m->D;
    if (wide < m->C) wide = m->C;
    const size_t b = MAX_BATCH;
    m->x = zalloc(4 * b * m->C), m->h = zalloc(4 * b * m->C);
    m->f1 = zalloc(4 * b * wide), m->f2 = zalloc(4 * b * wide);
    m->f3 = zalloc(4 * b * wide);
    m->q8 = zalloc(b * wide), m->qs = zalloc(4 * b * wide / 16);
    m->att = zalloc(sizeof(float) * m->H * m->T);
    return m;
}

void qw_add_layer(Model *m, int i, int full) {
    Layer *l = &m->layers[i];
    l->full = full;
    if (full) {
        /* calloc: pages are only used once the context reaches them */
        size_t n = (size_t)m->KV * m->T * m->D;
        l->kc = calloc(n, sizeof(float16_t));
        l->vc = calloc(n, sizeof(float16_t));
        if (!l->kc || !l->vc) abort();
    } else {
        size_t n = (size_t)(2 * m->GK + m->GV) * m->GD;
        l->state = zalloc(sizeof(float) * m->GV * m->GD * m->GD);
        l->hist = zalloc(sizeof(float) * (CONV - 1) * n);
    }
}

static Mat *mat_slot(Layer *l, int which) {
    Mat *s[] = {&l->gate, &l->up, &l->down, &l->qkv, &l->z,
                &l->out,  &l->q,  &l->k,    &l->v,   &l->o};
    return s[which];
}

/* codes: rows x cols/2 bytes, low nibble first; scales: rows x cols/16.
 * Both are used in place and must outlive the model. */
void qw_set_fp4(Model *m, int layer, int which, int rows, int cols,
                const uint8_t *codes, const uint8_t *scales) {
    *mat_slot(&m->layers[layer], which) = (Mat){rows, cols, codes, scales};
}

static inline float bf16(uint16_t u) {
    uint32_t b = (uint32_t)u << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

/* Output head from the (tied) bf16 embedding, rounded to int8 groups. */
void qw_set_head(Model *m, const uint16_t *w) {
    const int groups = m->C / 16, cols = m->C;
    m->head = zalloc((size_t)m->V / 4 * groups * INT8_GROUP);
    parallel(m->V / 4, ^(int b) {
        uint8_t *p = m->head + (size_t)b * groups * INT8_GROUP;
        for (int g = 0; g < groups; g++, p += INT8_GROUP) {
            float16_t s[4];
            for (int r = 0; r < 4; r++) {
                const uint16_t *c = w + ((size_t)4 * b + r) * cols + g * 16;
                float amax = 0;
                for (int i = 0; i < 16; i++)
                    amax = fmaxf(amax, fabsf(bf16(c[i])));
                /* Round the scale first so codes match the stored value. */
                s[r] = (float16_t)(amax / 127.0f);
                float inv = s[r] > 0 ? 1.0f / (float)s[r] : 0;
                for (int i = 0; i < 16; i++) {
                    float q = rintf(bf16(c[i]) * inv);
                    q = fminf(fmaxf(q, -127), 127);
                    p[i / 4 * 16 + r * 4 + i % 4] = (uint8_t)(int8_t)q;
                }
            }
            memcpy(p + 64, s, sizeof s);
        }
    });
}

/* which: 0 norm1, 1 norm2, 2 qnorm, 3 knorm, 4 conv, 5 a, 6 b, 7 a_log,
 * 8 dt_bias, 9 gnorm, 10 final norm (layer ignored). */
void qw_set_f32(Model *m, int layer, int which, int n, const float *src) {
    Layer *l = &m->layers[layer];
    float **s[] = {&l->norm1, &l->norm2, &l->qnorm,   &l->knorm, &l->conv,
                   &l->a,     &l->b,     &l->a_log,   &l->dt_bias,
                   &l->gnorm, &m->norm};
    *s[which] = zalloc(sizeof(float) * n);
    memcpy(*s[which], src, sizeof(float) * n);
}

void qw_reset(Model *m) {
    m->pos = 0;
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        if (l->full) continue; /* stale KV entries are never read */
        size_t n = (size_t)(2 * m->GK + m->GV) * m->GD;
        memset(l->state, 0, sizeof(float) * m->GV * m->GD * m->GD);
        memset(l->hist, 0, sizeof(float) * (CONV - 1) * n);
    }
}

/* Feed n <= MAX_BATCH consecutive tokens. logits (V floats, for the last
 * token) may be NULL to skip the output head. */
static void forward(Model *m, const int32_t *tokens, int n, float *logits) {
    const int C = m->C, F = m->F;
    float *x = m->x, *h = m->h;
    for (int t = 0; t < n; t++) {
        const uint16_t *e = m->embed + (size_t)tokens[t] * C;
        for (int i = 0; i < C; i++) x[(size_t)t * C + i] = bf16(e[i]);
    }
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        for (int t = 0; t < n; t++)
            rms_norm(x + (size_t)t * C, l->norm1, C, m->eps, h + (size_t)t * C);
        (l->full ? attention : delta_net)(m, l, h, n, h);
        for (int t = 0; t < n; t++) {
            float *xt = x + (size_t)t * C, *ht = h + (size_t)t * C;
            for (int j = 0; j < C; j++) xt[j] += ht[j];
            rms_norm(xt, l->norm2, C, m->eps, ht);
        }
        matmul(m, &l->gate, h, n, m->f1);
        matmul(m, &l->up, h, n, m->f2);
        parallel(n, ^(int t) {
            mul_silu(m->f2 + (size_t)t * F, m->f1 + (size_t)t * F, F);
        });
        matmul(m, &l->down, m->f2, n, h);
        for (int j = 0; j < n * C; j++) x[j] += h[j];
    }
    m->pos += n;
    if (!logits) return;
    rms_norm(x + (size_t)(n - 1) * C, m->norm, C, m->eps, h);
    head_matvec(m, h, logits);
}

/* Feed n consecutive tokens; logits as for forward(). */
void qw_eval(Model *m, const int32_t *tokens, int n, float *logits) {
    for (int t = 0, b; t < n; t += b) {
        b = n - t < MAX_BATCH ? n - t : MAX_BATCH;
        forward(m, tokens + t, b, t + b == n ? logits : NULL);
    }
}

void qw_free(Model *m) {
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        free(l->norm1); free(l->norm2); free(l->qnorm); free(l->knorm);
        free(l->conv); free(l->a); free(l->b); free(l->a_log);
        free(l->dt_bias); free(l->gnorm); free(l->state); free(l->hist);
        free(l->kc); free(l->vc);
    }
    free(m->layers); free(m->head); free(m->norm);
    free(m->x); free(m->h); free(m->f1); free(m->f2); free(m->f3);
    free(m->att); free(m->q8); free(m->qs);
    free(m);
}
