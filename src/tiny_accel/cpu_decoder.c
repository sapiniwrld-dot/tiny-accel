/* Single-thread int8 KV-cache decoder for the tiny GPT, using Arm NEON SDOT.
 *
 * Same quantization scheme as golden.Int8Ops: int8 x int8 -> int32 matmuls,
 * dynamic per-token activation scales, one K and one V scale per head and
 * token. LayerNorm, softmax and GELU stay fp32. Small float differences from
 * numpy are expected (reciprocal instead of division, polynomial exp).
 *
 * Matrix layout: outputs are grouped in blocks of 16. Inside a block, every
 * group of 4 inputs holds 16 x 4 bytes, so one SDOT-by-lane updates 4 outputs
 * with 4 inputs each. The KV cache is written directly in this layout, so it
 * never needs repacking. Static weights interleave the blocks of each kernel
 * call as well, so they are read as one sequential stream; that is faster
 * because they do not fit in L1.
 */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef __ARM_FEATURE_DOTPROD
#error "cpu_decoder.c needs an Arm CPU with the dot-product extension"
#endif

#define UP16(x) (((x) + 15) & ~15)

typedef struct {
    int K, N;
    int8_t *w;     /* packed weights */
    float *s, *b;  /* per-output scale and bias, padded to UP16(N) */
} Linear;

typedef struct {
    Linear qkv, proj, fc, out;
    float *ln1_g, *ln1_b, *ln2_g, *ln2_b;
    int8_t *kc, *vc;  /* packed caches, one matrix per head */
    float *ks, *vs;   /* scales, [head][token] */
} Layer;

typedef struct {
    int V, T, L, H, C, D;
    float *tok, *pos, *lnf_g, *lnf_b;
    Linear head;
    Layer *layers;
    float *x, *h, *f, *att;  /* scratch */
    int8_t *q8;
    int32_t *acc;
} Model;

static void *zalloc(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 128, bytes + 128)) abort();
    memset(p, 0, bytes + 128);
    return p;
}

static float *copyf(const float *src, int n) {
    float *p = zalloc(sizeof(float) * UP16(n));
    memcpy(p, src, sizeof(float) * n);
    return p;
}

/* ------------------------------------------------------------- int8 core */

static inline size_t pack_index(int k, int n, size_t block_bytes) {
    return (n / 16) * block_bytes + (k / 4) * 64 + (n % 16) * 4 + k % 4;
}

/* acc[n] = sum_k x[k] * W[k][n] for NB blocks of 16 outputs. */
#define KERNEL(NAME, NB)                                                    \
    static void NAME(const int8_t *x, int K, const int8_t *w,               \
                     size_t block_step, size_t group_step, int32_t *acc) {  \
        int32x4_t a[NB][4];                                                 \
        for (int b = 0; b < NB; b++)                                        \
            for (int j = 0; j < 4; j++) a[b][j] = vdupq_n_s32(0);           \
        for (int k = 0; k < K; k += 16) {                                   \
            int8x16_t xv = vld1q_s8(x + k);                                 \
            STEP(NB, 0) STEP(NB, 1) STEP(NB, 2) STEP(NB, 3)                 \
        }                                                                   \
        for (int b = 0; b < NB; b++)                                        \
            for (int j = 0; j < 4; j++)                                     \
                vst1q_s32(acc + 16 * b + 4 * j, a[b][j]);                   \
    }
#define STEP(NB, LANE)                                                      \
    for (int b = 0; b < NB; b++) {                                          \
        const int8_t *p = w + b * block_step + (k / 4 + LANE) * group_step; \
        a[b][0] = vdotq_laneq_s32(a[b][0], vld1q_s8(p), xv, LANE);          \
        a[b][1] = vdotq_laneq_s32(a[b][1], vld1q_s8(p + 16), xv, LANE);     \
        a[b][2] = vdotq_laneq_s32(a[b][2], vld1q_s8(p + 32), xv, LANE);     \
        a[b][3] = vdotq_laneq_s32(a[b][3], vld1q_s8(p + 48), xv, LANE);     \
    }
KERNEL(kernel64, 4)
KERNEL(kernel32, 2)
KERNEL(kernel16, 1)

static inline int blocks_per_call(int blocks) {
    return blocks >= 4 ? 4 : blocks >= 2 ? 2 : 1;
}

/* x must be zero-padded to UP16(K); acc must hold UP16(N) values.
 * interleaved: w was packed by pack_weights, not with pack_index. */
static void gemv(const int8_t *x, int K, int N, const int8_t *w,
                 size_t block_bytes, int interleaved, int32_t *acc) {
    int blocks = UP16(N) / 16;
    K = UP16(K);
    while (blocks > 0) {
        int nb = blocks_per_call(blocks);
        (nb == 4 ? kernel64 : nb == 2 ? kernel32 : kernel16)(
            x, K, w, interleaved ? 64 : block_bytes,
            interleaved ? 64 * nb : 64, acc);
        w += nb * block_bytes;
        acc += nb * 16;
        blocks -= nb;
    }
}

/* Pack (K, N) row-major weights with the blocks of each call interleaved. */
static int8_t *pack_weights(const int8_t *w, int K, int N) {
    size_t block = (size_t)UP16(K) * 16;
    int blocks = UP16(N) / 16;
    int8_t *out = zalloc(block * blocks);
    for (int b0 = 0; b0 < blocks;) {
        int nb = blocks_per_call(blocks - b0);
        int8_t *panel = out + b0 * block;
        for (int k = 0; k < K; k++)
            for (int n = b0 * 16; n < (b0 + nb) * 16 && n < N; n++)
                panel[(size_t)(k / 4) * nb * 64 + (n - b0 * 16) * 4 + k % 4] =
                    w[(size_t)k * N + n];
        b0 += nb;
    }
    return out;
}

/* Symmetric int8 quantization with one scale. Zero-pads q to UP16(n). */
static float quantize(const float *x, int n, int8_t *q) {
    float32x4_t m[4];
    for (int j = 0; j < 4; j++) m[j] = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        for (int j = 0; j < 4; j++)
            m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x + i + 4 * j)));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]),
                                      vmaxq_f32(m[2], m[3])));
    for (; i < n; i++) amax = fmaxf(amax, fabsf(x[i]));
    float scale = amax > 0 ? amax / 127.0f : 1.0f, inv = 1.0f / scale;
    for (i = 0; i + 16 <= n; i += 16) {
        int32x4_t v[4];
        for (int j = 0; j < 4; j++)
            v[j] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4 * j), inv));
        vst1q_s8(q + i, vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(v[0]), vqmovn_s32(v[1]))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(v[2]), vqmovn_s32(v[3])))));
    }
    if (i < n) {
        memset(q + i, 0, 16);
        for (; i < n; i++) q[i] = (int8_t)vcvtns_s32_f32(x[i] * inv);
    }
    return scale;
}

static void linear(Model *m, const Linear *l, const float *x, float *y) {
    float sx = quantize(x, l->K, m->q8);
    gemv(m->q8, l->K, l->N, l->w, (size_t)UP16(l->K) * 16, 1, m->acc);
    const int32_t *acc = m->acc;
    const float *s = l->s, *b = l->b;
    for (int n = 0; n < UP16(l->N); n += 4) {
        float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc + n)),
                                  vmulq_n_f32(vld1q_f32(s + n), sx));
        vst1q_f32(y + n, vaddq_f32(v, vld1q_f32(b + n)));
    }
}

/* ------------------------------------------------------------ fp32 parts */

/* exp(x), about 1e-7 relative error; inputs are clamped to [-87, 87]. */
static inline float32x4_t vexp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    float32x4_t r = vfmsq_n_f32(x, n, 0.693359375f);
    r = vfmsq_n_f32(r, n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.0f / 720);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)),
                              23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static void layer_norm(const float *x, const float *g, const float *b, int C,
                       float *y) {
    float32x4_t s = vdupq_n_f32(0), v = vdupq_n_f32(0);
    for (int i = 0; i < C; i += 4) s = vaddq_f32(s, vld1q_f32(x + i));
    float32x4_t mu = vdupq_n_f32(vaddvq_f32(s) / C);
    for (int i = 0; i < C; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(x + i), mu);
        v = vfmaq_f32(v, d, d);
    }
    float inv = 1.0f / sqrtf(vaddvq_f32(v) / C + 1e-5f);
    for (int i = 0; i < C; i += 4) {
        float32x4_t d = vmulq_n_f32(vsubq_f32(vld1q_f32(x + i), mu), inv);
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(b + i), d, vld1q_f32(g + i)));
    }
}

/* tanh-GELU: 0.5 x (1 + tanh(u)) == x / (1 + exp(-2u)). */
static void gelu(float *x, int n) {
    const float c = -2.0f * 0.7978845608f;
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t u = vfmaq_f32(v, vmulq_n_f32(vmulq_f32(v, v), 0.044715f),
                                  v);
        float32x4_t d = vaddq_f32(vdupq_n_f32(1), vexp(vmulq_n_f32(u, c)));
        vst1q_f32(x + i, vdivq_f32(v, d));
    }
}

/* att[t] = softmax(acc * s * ks)[t] * vs[t], for t < n. */
static void softmax_scaled(const int32_t *acc, float s, const float *ks,
                           const float *vs, int n, float *att) {
    int up = UP16(n);
    for (int t = 0; t < up; t += 4)
        vst1q_f32(att + t, vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc + t)),
                                     vmulq_n_f32(vld1q_f32(ks + t), s)));
    for (int t = n; t < up; t++) att[t] = -INFINITY;
    float32x4_t mx = vdupq_n_f32(-INFINITY), sum = vdupq_n_f32(0);
    for (int t = 0; t < up; t += 4) mx = vmaxq_f32(mx, vld1q_f32(att + t));
    mx = vdupq_n_f32(vmaxvq_f32(mx));
    for (int t = 0; t < up; t += 4) {
        float32x4_t e = vexp(vsubq_f32(vld1q_f32(att + t), mx));
        vst1q_f32(att + t, e);
        sum = vaddq_f32(sum, e);
    }
    float inv = 1.0f / vaddvq_f32(sum);
    for (int t = 0; t < up; t += 4)
        vst1q_f32(att + t, vmulq_f32(vld1q_f32(att + t),
                                     vmulq_n_f32(vld1q_f32(vs + t), inv)));
}

static void add(float *x, const float *y, int n) {
    for (int i = 0; i < n; i += 4)
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
}

/* ----------------------------------------------------------- decode step */

static void attention(Model *m, Layer *l, int pos) {
    const int D = m->D, C = m->C, len = pos + 1;
    const size_t kblock = (size_t)UP16(D) * 16;
    const size_t vblock = (size_t)UP16(m->T) * 16;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (int h = 0; h < m->H; h++) {
        const float *q = m->f + h * D, *k = q + C, *v = k + C;
        int8_t *kc = l->kc + h * kblock * (UP16(m->T) / 16);
        int8_t *vc = l->vc + h * vblock * (UP16(D) / 16);
        float *ks = l->ks + h * UP16(m->T), *vs = l->vs + h * UP16(m->T);

        ks[pos] = quantize(k, D, m->q8);
        for (int i = 0; i < D; i++) kc[pack_index(i, pos, kblock)] = m->q8[i];
        vs[pos] = quantize(v, D, m->q8);
        for (int i = 0; i < D; i++) vc[pack_index(pos, i, vblock)] = m->q8[i];

        float sq = quantize(q, D, m->q8);
        gemv(m->q8, D, len, kc, kblock, 0, m->acc);
        softmax_scaled(m->acc, sq * inv_sqrt_d, ks, vs, len, m->att);
        float sp = quantize(m->att, len, m->q8);
        gemv(m->q8, len, D, vc, vblock, 0, m->acc);
        for (int i = 0; i < D; i++) m->h[h * D + i] = m->acc[i] * sp;
    }
}

/* Runs one token at `pos`; tokens 0..pos-1 must have been run before it.
 * logits must hold UP16(V) floats. */
static void step(Model *m, int token, int pos, float *logits) {
    const int C = m->C;
    memcpy(m->x, m->tok + (size_t)token * C, sizeof(float) * C);
    add(m->x, m->pos + (size_t)pos * C, C);
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        layer_norm(m->x, l->ln1_g, l->ln1_b, C, m->h);
        linear(m, &l->qkv, m->h, m->f);
        attention(m, l, pos);
        linear(m, &l->proj, m->h, m->f);
        add(m->x, m->f, C);
        layer_norm(m->x, l->ln2_g, l->ln2_b, C, m->h);
        linear(m, &l->fc, m->h, m->f);
        gelu(m->f, 4 * C);
        linear(m, &l->out, m->f, m->h);
        add(m->x, m->h, C);
    }
    layer_norm(m->x, m->lnf_g, m->lnf_b, C, m->h);
    linear(m, &m->head, m->h, logits);
}

/* ------------------------------------------------------------ public API */

Model *ta_new(int V, int T, int L, int H, int C, const float *tok,
              const float *pos, const float *lnf_g, const float *lnf_b) {
    Model *m = zalloc(sizeof(Model));
    int widest = UP16(4 * C > T ? (4 * C > V ? 4 * C : V) : (T > V ? T : V));
    m->V = V, m->T = T, m->L = L, m->H = H, m->C = C, m->D = C / H;
    m->tok = copyf(tok, V * C);
    m->pos = copyf(pos, T * C);
    m->lnf_g = copyf(lnf_g, C);
    m->lnf_b = copyf(lnf_b, C);
    m->layers = zalloc(sizeof(Layer) * L);
    for (int i = 0; i < L; i++) {
        Layer *l = &m->layers[i];
        l->kc = zalloc((size_t)H * UP16(T) * UP16(m->D));
        l->vc = zalloc((size_t)H * UP16(T) * UP16(m->D));
        l->ks = zalloc(sizeof(float) * H * UP16(T));
        l->vs = zalloc(sizeof(float) * H * UP16(T));
    }
    m->x = zalloc(sizeof(float) * widest);
    m->h = zalloc(sizeof(float) * widest);
    m->f = zalloc(sizeof(float) * widest);
    m->att = zalloc(sizeof(float) * widest);
    m->acc = zalloc(sizeof(int32_t) * widest);
    m->q8 = zalloc(widest);
    return m;
}

void ta_set_norms(Model *m, int layer, const float *g1, const float *b1,
                  const float *g2, const float *b2) {
    Layer *l = &m->layers[layer];
    l->ln1_g = copyf(g1, m->C), l->ln1_b = copyf(b1, m->C);
    l->ln2_g = copyf(g2, m->C), l->ln2_b = copyf(b2, m->C);
}

/* which: 0 qkv, 1 proj, 2 fc, 3 out, 4 head (layer ignored).
 * w is (K, N) row-major int8, as in golden.Int8Ops.Wq. */
void ta_set_linear(Model *m, int layer, int which, int K, int N,
                   const int8_t *w, const float *s, const float *b) {
    Layer *y = &m->layers[layer];
    Linear *l = which == 0 ? &y->qkv : which == 1 ? &y->proj
              : which == 2 ? &y->fc : which == 3 ? &y->out : &m->head;
    l->K = K, l->N = N;
    l->w = pack_weights(w, K, N);
    l->s = copyf(s, N);
    l->b = copyf(b, N);
}

void ta_step(Model *m, int token, int pos, float *logits) {
    float *buf = zalloc(sizeof(float) * UP16(m->V));
    step(m, token, pos, buf);
    memcpy(logits, buf, sizeof(float) * m->V);
    free(buf);
}

/* Greedy decode of n tokens from an empty context, starting at `token`. */
void ta_generate(Model *m, int token, int n, int32_t *out) {
    float *logits = zalloc(sizeof(float) * UP16(m->V));
    for (int pos = 0; pos < n; pos++) {
        step(m, token, pos, logits);
        token = 0;
        for (int i = 1; i < m->V; i++)
            if (logits[i] > logits[token]) token = i;
        out[pos] = token;
    }
    free(logits);
}

static void free_linear(Linear *l) { free(l->w); free(l->s); free(l->b); }

void ta_free(Model *m) {
    for (int i = 0; i < m->L; i++) {
        Layer *l = &m->layers[i];
        free_linear(&l->qkv); free_linear(&l->proj);
        free_linear(&l->fc); free_linear(&l->out);
        free(l->ln1_g); free(l->ln1_b); free(l->ln2_g); free(l->ln2_b);
        free(l->kc); free(l->vc); free(l->ks); free(l->vs);
    }
    free_linear(&m->head);
    free(m->layers); free(m->tok); free(m->pos);
    free(m->lnf_g); free(m->lnf_b);
    free(m->x); free(m->h); free(m->f); free(m->att);
    free(m->acc); free(m->q8);
    free(m);
}
