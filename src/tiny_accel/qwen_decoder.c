/* Multi-threaded KV-cache decoder for Qwen3.5 text models (macOS, Arm NEON).
 *
 * Weights are NVFP4: 4-bit E2M1 floats with one E4M3 scale per 16 inputs.
 * Twice an E2M1 value is always one of 0, 1, 2, 3, 4, 6, 8, 12 (and its
 * negative), so a table lookup turns weights into exact int8 and the matmul
 * runs on SDOT. Activations are quantized to int8 with one scale per 16
 * values. The output head uses int8 weights with one scale per 16 inputs.
 *
 * Packed layout: 4 output rows per block. For every group of 16 inputs a
 * block holds the weights (4 rows x 4 inputs per vector) and then 4 fp16
 * scales.
 */
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "neon_math.h"

#define CONV 4 /* kernel size of the linear-attention convolution */
#define FP4_GROUP 40 /* bytes per block and group: 32 weights + 8 scales */
#define INT8_GROUP 72

typedef struct {
    int rows, cols;
    uint8_t *w;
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
    Mat head;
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

static inline float32x4_t group_scales(const uint8_t *p, float xs) {
    return vmulq_n_f32(vcvt_f32_f16(vld1_f16((const float16_t *)p)), xs);
}

/* y[0..3] for one block of 4 rows. */
static void fp4_block(const uint8_t *w, const int8_t *q, const float *qs,
                      int groups, float *y) {
    const int8x16_t tab = {0, 1, 2, 3, 4, 6, 8, 12,
                           0, -1, -2, -3, -4, -6, -8, -12};
    const uint8x16_t low = vdupq_n_u8(15);
    float32x4_t acc = vdupq_n_f32(0);
    for (int g = 0; g < groups; g++, w += FP4_GROUP, q += 16) {
        uint8x16_t a = vld1q_u8(w), b = vld1q_u8(w + 16);
        int8x16_t x = vld1q_s8(q);
        int32x4_t s = vdupq_n_s32(0);
        s = vdotq_laneq_s32(s, vqtbl1q_s8(tab, vandq_u8(a, low)), x, 0);
        s = vdotq_laneq_s32(s, vqtbl1q_s8(tab, vshrq_n_u8(a, 4)), x, 1);
        s = vdotq_laneq_s32(s, vqtbl1q_s8(tab, vandq_u8(b, low)), x, 2);
        s = vdotq_laneq_s32(s, vqtbl1q_s8(tab, vshrq_n_u8(b, 4)), x, 3);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(s), group_scales(w + 32, qs[g]));
    }
    vst1q_f32(y, vmulq_n_f32(acc, 0.5f)); /* undo the doubled weights */
}

static void int8_block(const uint8_t *w, const int8_t *q, const float *qs,
                       int groups, float *y) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int g = 0; g < groups; g++, w += INT8_GROUP, q += 16) {
        const int8_t *p = (const int8_t *)w;
        int8x16_t x = vld1q_s8(q);
        int32x4_t s = vdupq_n_s32(0);
        s = vdotq_laneq_s32(s, vld1q_s8(p), x, 0);
        s = vdotq_laneq_s32(s, vld1q_s8(p + 16), x, 1);
        s = vdotq_laneq_s32(s, vld1q_s8(p + 32), x, 2);
        s = vdotq_laneq_s32(s, vld1q_s8(p + 48), x, 3);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(s), group_scales(w + 64, qs[g]));
    }
    vst1q_f32(y, acc);
}

static void matvec(Model *m, const Mat *a, int is_int8, const float *x,
                   float *y) {
    const int groups = a->cols / 16, blocks = a->rows / 4;
    const size_t bytes = (size_t)groups * (is_int8 ? INT8_GROUP : FP4_GROUP);
    const int per_task = 1 + 262144 / (a->cols * 4); /* ~256k MACs each */
    int8_t *q8 = m->q8;
    float *qs = m->qs;
    quantize(x, a->cols, q8, qs);
    parallel((blocks + per_task - 1) / per_task, ^(int t) {
        int end = (t + 1) * per_task < blocks ? (t + 1) * per_task : blocks;
        for (int b = t * per_task; b < end; b++)
            (is_int8 ? int8_block : fp4_block)(a->w + b * bytes, q8, qs,
                                               groups, y + 4 * b);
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

static void rotate(const Model *m, float *x) {
    const int h = m->RD / 2;
    for (int i = 0; i < h; i++) {
        float ang = m->pos * powf(m->theta, -(float)i / h);
        float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + h];
        x[i] = a * c - b * s;
        x[i + h] = b * c + a * s;
    }
}

static void attention(Model *m, Layer *l, const float *x, float *y) {
    const int D = m->D, H = m->H, T = m->T, len = m->pos + 1;
    float *q = m->f1, *k = m->f2, *v = m->f3, *o = m->f2;
    matvec(m, &l->k, 0, x, k);
    matvec(m, &l->v, 0, x, v);
    for (int h = 0; h < m->KV; h++) {
        rms_norm(k + h * D, l->knorm, D, m->eps, k + h * D);
        rotate(m, k + h * D);
        size_t at = ((size_t)h * T + m->pos) * D;
        for (int i = 0; i < D; i++) {
            l->kc[at + i] = (float16_t)k[h * D + i];
            l->vc[at + i] = (float16_t)v[h * D + i];
        }
    }
    matvec(m, &l->q, 0, x, q); /* per head: query then output gate */
    parallel(H, ^(int h) {
        float *qh = q + 2 * h * D, *oh = o + h * D, *att = m->att + h * T;
        const size_t base = (size_t)(h / (H / m->KV)) * T * D;
        const float scale = 1.0f / sqrtf((float)D);
        rms_norm(qh, l->qnorm, D, m->eps, qh);
        rotate(m, qh);
        float mx = -INFINITY, sum = 0;
        for (int t = 0; t < len; t++) {
            const float16_t *kt = l->kc + base + (size_t)t * D;
            float32x4_t a = vdupq_n_f32(0), b = a;
            for (int i = 0; i < D; i += 8) {
                float16x8_t kv = vld1q_f16(kt + i);
                a = vfmaq_f32(a, vld1q_f32(qh + i),
                              vcvt_f32_f16(vget_low_f16(kv)));
                b = vfmaq_f32(b, vld1q_f32(qh + i + 4),
                              vcvt_high_f32_f16(kv));
            }
            att[t] = vaddvq_f32(vaddq_f32(a, b)) * scale;
            mx = fmaxf(mx, att[t]);
        }
        for (int t = 0; t < len; t++) sum += att[t] = expf(att[t] - mx);
        memset(oh, 0, sizeof(float) * D);
        for (int t = 0; t < len; t++) {
            const float16_t *vt = l->vc + base + (size_t)t * D;
            float p = att[t] / sum;
            for (int i = 0; i < D; i++) oh[i] += p * (float)vt[i];
        }
        mul_sigmoid(oh, qh + D, D);
    });
    matvec(m, &l->o, 0, o, y);
}

static void delta_net(Model *m, Layer *l, const float *x, float *y) {
    const int D = m->GD, NK = m->GK * D, NV = m->GV * D, N = 2 * NK + NV;
    const int rep = m->GV / m->GK, C = m->C;
    float *u = m->f1, *z = m->f2, *o = m->f3;
    matvec(m, &l->qkv, 0, x, u);
    matvec(m, &l->z, 0, x, z);
    /* Causal depthwise convolution + SiLU, in place. */
    float *h0 = l->hist, *h1 = h0 + N, *h2 = h1 + N;
    for (int i = 0; i < N; i++) {
        const float *w = l->conv + CONV * i;
        float in = u[i];
        u[i] = w[0] * h0[i] + w[1] * h1[i] + w[2] * h2[i] + w[3] * in;
        h0[i] = h1[i], h1[i] = h2[i], h2[i] = in;
    }
    for (int i = 0; i < N; i += 4) {
        float32x4_t v = vld1q_f32(u + i);
        vst1q_f32(u + i, vmulq_f32(v, sigmoid4(v)));
    }
    for (int h = 0; h < 2 * m->GK; h++) { /* unit-length queries and keys */
        float *p = u + h * D, s = 1.0f / sqrtf(dot(p, p, D) + 1e-6f);
        if (h < m->GK) s /= sqrtf((float)D);
        for (int i = 0; i < D; i++) p[i] *= s;
    }
    parallel(m->GV, ^(int h) {
        const float *q = u + (h / rep) * D, *k = q + NK;
        const float *v = u + 2 * NK + h * D;
        float *S = l->state + (size_t)h * D * D, *oh = o + h * D;
        float beta = 1.0f / (1.0f + expf(-dot(l->b + h * C, x, C)));
        float a = dot(l->a + h * C, x, C) + l->dt_bias[h];
        float soft = a > 0 ? a + log1pf(expf(-a)) : log1pf(expf(a));
        float decay = expf(-expf(l->a_log[h]) * soft);
        float delta[D];
        memset(delta, 0, sizeof delta);
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) delta[j] += k[i] * S[i * D + j];
        for (int j = 0; j < D; j++)
            delta[j] = (v[j] - decay * delta[j]) * beta;
        memset(oh, 0, sizeof(float) * D);
        for (int i = 0; i < D; i++) {
            float *Si = S + i * D;
            for (int j = 0; j < D; j++) {
                Si[j] = Si[j] * decay + k[i] * delta[j];
                oh[j] += q[i] * Si[j];
            }
        }
        rms_norm(oh, l->gnorm, D, m->eps, oh);
        mul_silu(oh, z + h * D, D);
    });
    matvec(m, &l->out, 0, o, y);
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
    m->x = zalloc(4 * m->C), m->h = zalloc(4 * m->C);
    m->f1 = zalloc(4 * wide), m->f2 = zalloc(4 * wide);
    m->f3 = zalloc(4 * wide), m->q8 = zalloc(wide), m->qs = zalloc(4 * wide);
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

static float fp8(uint8_t u) { /* E4M3 */
    int e = (u >> 3) & 15, f = u & 7;
    float v = e ? ldexpf(1 + f / 8.0f, e - 7) : ldexpf(f / 8.0f, -6);
    return u & 128 ? -v : v;
}

/* codes: rows x cols/2 bytes, low nibble first; scales: rows x cols/16. */
void qw_set_fp4(Model *m, int layer, int which, int rows, int cols,
                const uint8_t *codes, const uint8_t *scales) {
    Mat *a = mat_slot(&m->layers[layer], which);
    const int groups = cols / 16;
    a->rows = rows, a->cols = cols;
    a->w = zalloc((size_t)rows / 4 * groups * FP4_GROUP);
    parallel(rows / 4, ^(int b) {
        uint8_t *p = a->w + (size_t)b * groups * FP4_GROUP;
        for (int g = 0; g < groups; g++, p += FP4_GROUP) {
            float16_t s[4];
            for (int r = 0; r < 4; r++) {
                size_t row = (size_t)4 * b + r;
                const uint8_t *c = codes + row * cols / 2 + g * 8;
                s[r] = (float16_t)fp8(scales[row * groups + g]);
                for (int i = 0; i < 16; i++) {
                    uint8_t nib = i & 1 ? c[i / 2] >> 4 : c[i / 2] & 15;
                    /* inputs 0-3, 8-11: low nibbles; 4-7, 12-15: high */
                    p[i / 8 * 16 + r * 4 + i % 4] |= nib << (i & 4);
                }
            }
            memcpy(p + 32, s, sizeof s);
        }
    });
}

static inline float bf16(uint16_t u) {
    uint32_t b = (uint32_t)u << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

/* Output head from the (tied) bf16 embedding, rounded to int8 groups. */
void qw_set_head(Model *m, const uint16_t *w) {
    Mat *a = &m->head;
    const int groups = m->C / 16, cols = m->C;
    a->rows = m->V, a->cols = cols;
    a->w = zalloc((size_t)m->V / 4 * groups * INT8_GROUP);
    parallel(m->V / 4, ^(int b) {
        uint8_t *p = a->w + (size_t)b * groups * INT8_GROUP;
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

/* Feed one token. logits (V floats) may be NULL to skip the output head. */
void qw_step(Model *m, int token, float *logits) {
    const int C = m->C, F = m->F;
    const uint16_t *e = m->embed + (size_t)token * C;
    for (int i = 0; i < C; i++) m->x[i] = bf16(e[i]);
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        rms_norm(m->x, l->norm1, C, m->eps, m->h);
        (l->full ? attention : delta_net)(m, l, m->h, m->h);
        for (int j = 0; j < C; j++) m->x[j] += m->h[j];
        rms_norm(m->x, l->norm2, C, m->eps, m->h);
        matvec(m, &l->gate, 0, m->h, m->f1);
        matvec(m, &l->up, 0, m->h, m->f2);
        mul_silu(m->f2, m->f1, F);
        matvec(m, &l->down, 0, m->f2, m->h);
        for (int j = 0; j < C; j++) m->x[j] += m->h[j];
    }
    m->pos++;
    if (!logits) return;
    rms_norm(m->x, m->norm, C, m->eps, m->h);
    matvec(m, &m->head, 1, m->h, logits);
}

void qw_free(Model *m) {
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        for (int w = 0; w < 10; w++) free(mat_slot(l, w)->w);
        free(l->norm1); free(l->norm2); free(l->qnorm); free(l->knorm);
        free(l->conv); free(l->a); free(l->b); free(l->a_log);
        free(l->dt_bias); free(l->gnorm); free(l->state); free(l->hist);
        free(l->kc); free(l->vc);
    }
    free(m->layers); free(m->head.w); free(m->norm);
    free(m->x); free(m->h); free(m->f1); free(m->f2); free(m->f3);
    free(m->att); free(m->q8); free(m->qs);
    free(m);
}
