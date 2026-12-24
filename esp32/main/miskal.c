// See miskal.h. Same maths as src/model.rs with the int8 kernels, laid out for a small dual-core chip:
//  - activations are channel-major [channel][frame], so slow PSRAM is always walked sequentially
//  - a weight row is unpacked to int8 once in SRAM and used for every frame; workers split the output rows
#include "miskal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "kernels.h"

enum { D = 512, H = 8, DK = 64, FF = 1024, CK = 15, CH = 128, V = 1024, NMEL = 80, NFFT = 512, HOP = 160, J = 256, TM = MK_MAX_TOK };
enum { KMAX = 1280 };

typedef struct { char name[36]; uint32_t type, n, k, group, off, soff, bytes; } entry;
typedef struct { int n, k, gs, type; const uint8_t *c; const float *s, *b; } lin;
typedef struct { lin w12, w3; } ffn;
typedef struct {
    const float *n1, *n2, *n3, *n4, *qn, *kn, *gate, *gateb, *dw, *dwb, *cn;
    ffn ff1, ff2;
    lin qkv, out, pw1, pw2;
} block;

static struct {
    const uint8_t *blob;
    const entry *e;
    int ne;
    mk_env env;
    block pre, core[2], coda;
    lin pw2, pw3, sout, head, emb, pp, ep, jo;
    const float *c1, *c1b, *d2, *d2b, *d3, *d3b, *loop, *film, *fbs, *sn, *hn, *rc, *rcb, *fb, *win;
    const char *voc[V];
    // big
    float *mel, *x, *e0, *y, *z, *g;
    // fast
    int8_t *xq;
    int8_t *row[MK_WORKERS];
    float *scr;       // SCR floats per worker: attention head / stem rings
    float *wk[MK_WORKERS];  // 3 * KMAX floats
    float sx[TM], am[MK_WORKERS][TM], cs[TM * DK / 2], sn_[TM * DK / 2], twr[256], twi[256];
    int16_t fb0[NMEL], fb1[NMEL];
    uint8_t rev[256];
} M;

enum { SCR = TM * DK * 3 + TM };

int64_t (*mk_clock)(void);
int64_t mk_time[5];
static int64_t now(void) { return mk_clock ? mk_clock() : 0; }

// ---------------- loading ----------------

static char errbuf[96];
static size_t ram_left;

static const entry *find(const char *name) {
    for (int i = 0; i < M.ne; i++)
        if (!strcmp(M.e[i].name, name)) return &M.e[i];
    snprintf(errbuf, sizeof errbuf, "missing tensor %s", name);
    return NULL;
}

static const uint8_t *place(const entry *e) {
    const uint8_t *src = M.blob + e->off;
    if (e->bytes > ram_left) return src;
    void *p = M.env.big(e->bytes);
    if (!p) return src;
    ram_left -= e->bytes;
    memcpy(p, src, e->bytes);
    return p;
}

static const float *vec(const char *p, const char *n) {
    char s[64];
    snprintf(s, sizeof s, "%s%s", p, n);
    const entry *e = find(s);
    return e ? (const float *)place(e) : NULL;
}

static lin mat(const char *p, const char *n, int bias) {
    char s[64];
    snprintf(s, sizeof s, "%s%s", p, n);
    lin l = {0};
    const entry *e = find(s);
    if (!e) return l;
    const uint8_t *d = place(e);
    l = (lin){e->n, e->k, e->group, e->type, d, (const float *)(d + (e->soff - e->off)), NULL};
    if (bias) {
        snprintf(s, sizeof s, "%s%s.bias", p, n);
        e = find(s);
        l.b = e ? (const float *)place(e) : NULL;
    }
    return l;
}

static block load_block(const char *p) {
    block b;
    b.n1 = vec(p, "n1"); b.n2 = vec(p, "n2"); b.n3 = vec(p, "n3"); b.n4 = vec(p, "n4");
    b.ff1.w12 = mat(p, "ff1.w12", 0); b.ff1.w3 = mat(p, "ff1.w3", 0);
    b.ff2.w12 = mat(p, "ff2.w12", 0); b.ff2.w3 = mat(p, "ff2.w3", 0);
    b.qkv = mat(p, "attn.qkv", 0); b.out = mat(p, "attn.out", 0);
    b.qn = vec(p, "attn.q_norm"); b.kn = vec(p, "attn.k_norm");
    b.gate = vec(p, "attn.gate"); b.gateb = vec(p, "attn.gate.bias");
    b.dw = vec(p, "conv.dw"); b.dwb = vec(p, "conv.dw.bias"); b.cn = vec(p, "conv.norm");
    b.pw1 = mat(p, "conv.pw1", 0); b.pw2 = mat(p, "conv.pw2", 0);
    return b;
}

static void serial(void (*fn)(void *, int, int, int), void *a, int n) { fn(a, 0, n, 0); }

int mk_init(const void *blob, const mk_env *env, const char **err) {
    *err = errbuf;
    errbuf[0] = 0;
    const uint32_t *h = blob;
    if (memcmp(blob, "MSK1", 4) || ((uintptr_t)blob & 15)) { *err = "not a miskal blob"; return -1; }
    M.blob = blob; M.ne = h[1]; M.e = (const entry *)(h + 4); M.env = *env;
    if (!M.env.parallel) M.env.parallel = serial;
    // buffers first: weights only get what the caller says is spare
    M.xq = env->fast(TM * FF);
    M.scr = env->fast(sizeof(float) * SCR * MK_WORKERS);
    M.mel = env->big(sizeof(float) * (TM * 8 + 8) * NMEL);
    M.x = env->big(sizeof(float) * D * TM); M.e0 = env->big(sizeof(float) * D * TM);
    M.y = env->big(sizeof(float) * D * TM); M.z = env->big(sizeof(float) * D * TM);
    M.g = env->big(sizeof(float) * 3 * D * TM);
    if (!M.xq || !M.scr || !M.mel || !M.x || !M.e0 || !M.y || !M.z || !M.g) { *err = "out of memory (buffers)"; return -1; }
    for (int w = 0; w < MK_WORKERS; w++) {
        M.row[w] = env->fast(KMAX);
        M.wk[w] = env->fast(sizeof(float) * 3 * KMAX);
        if (!M.row[w] || !M.wk[w]) { *err = "out of memory (scratch)"; return -1; }
    }
    ram_left = env->weight_ram;
    M.core[0] = load_block("core.0."); M.core[1] = load_block("core.1.");
    M.jo = mat("", "rnnt.out", 1);
    M.pre = load_block("prelude.0."); M.coda = load_block("coda.0.");
    M.head = mat("", "head", 1);
    M.loop = vec("", "loop_emb"); M.film = vec("", "core_film"); M.fbs = vec("", "fb_scale"); M.sn = vec("", "state_norm"); M.hn = vec("", "head_norm");
    M.c1 = vec("", "stem.conv1"); M.c1b = vec("", "stem.conv1.bias");
    M.d2 = vec("", "stem.dw2"); M.d2b = vec("", "stem.dw2.bias"); M.d3 = vec("", "stem.dw3"); M.d3b = vec("", "stem.dw3.bias");
    M.pw2 = mat("", "stem.pw2", 1); M.pw3 = mat("", "stem.pw3", 1); M.sout = mat("", "stem.out", 1);
    M.pp = mat("", "rnnt.pred_proj", 1); M.ep = mat("", "rnnt.enc_proj", 1); M.emb = mat("", "rnnt.emb", 0);
    M.rc = vec("", "rnnt.conv"); M.rcb = vec("", "rnnt.conv.bias");
    M.fb = vec("", "mel.fb"); M.win = vec("", "mel.win");
    const entry *ve = find("vocab");
    if (errbuf[0] || !ve) return -1;
    const char *p = (const char *)M.blob + ve->off;
    for (int i = 0; i < V; i++) { M.voc[i] = p; p += strlen(p) + 1; }
    kn_init();
    for (int m = 0; m < NMEL; m++) {
        int a = 0, b = 257;
        while (a < 257 && M.fb[m * 257 + a] == 0) a++;
        while (b > a && M.fb[m * 257 + b - 1] == 0) b--;
        M.fb0[m] = a; M.fb1[m] = b;
    }
    for (int i = 0; i < 256; i++) {
        M.twr[i] = cosf(-2 * (float)M_PI * i / NFFT); M.twi[i] = sinf(-2 * (float)M_PI * i / NFFT);
        int r = 0;
        for (int b = 0; b < 8; b++) r |= ((i >> b) & 1) << (7 - b);
        M.rev[i] = r;
    }
    for (int t = 0; t < TM; t++)
        for (int i = 0; i < DK / 2; i++) {
            float a = t / powf(10000.f, 2.f * i / DK);
            M.cs[t * DK / 2 + i] = cosf(a); M.sn_[t * DK / 2 + i] = sinf(a);
        }
    return 0;
}

// ---------------- matmul ----------------

// out[t] = dot(row o, x[t]) for T quantized frames (xq: T x k, step sx[t])
static void lin_row(const lin *l, int o, const int8_t *xq, const float *sx, int T, int8_t *row, float *out) {
    int k = l->k, gs = l->gs, ng = k / gs;
    if (l->type == 1) kn_unpack2(l->c + (size_t)o * (k / 4), row, k);
    else kn_unpack4(l->c + (size_t)o * (k / 2), row, k);
    const float *s = l->s + o * ng;
    float b = l->b ? l->b[o] : 0;
    if (ng == 1) {
        for (int t = 0; t < T; t++) out[t] = kn_dot8(row, xq + t * k, k) * s[0] * sx[t] + b;
    } else {
        for (int t = 0; t < T; t++) {
            float a = 0;
            for (int g = 0; g < ng; g++) a += s[g] * kn_dot8(row + g * gs, xq + t * k + g * gs, gs);
            out[t] = a * sx[t] + b;
        }
    }
}

// quantize one frame-major row
static float quant_row(const float *x, int k, int8_t *q) {
    float a = 0;
    for (int i = 0; i < k; i++) { float v = fabsf(x[i]); if (v > a) a = v; }
    if (!(a > 0)) { memset(q, 0, k); return 0; }
    float inv = 127.f / a;
    for (int i = 0; i < k; i++) q[i] = kn_round(x[i] * inv);
    return a / 127.f;
}

typedef struct { const lin *l; const float *m; int T, k; float inv[TM]; float *out; float scale; int add; } job;

static void quant_job(void *a, int lo, int hi, int w) {
    job *j = a;
    (void)w;
    lo *= 16; hi *= 16;
    for (int c = lo; c < hi; c++) {
        const float *r = j->m + c * j->T;
        int8_t *q = M.xq + c;
        for (int t = 0; t < j->T; t++, q += j->k) *q = kn_round(r[t] * j->inv[t]);
    }
}

// channel-major m [k][T] with known abs maxima (per worker in M.am) -> M.xq [T][k], M.sx
static void quant_cols(const float *m, int k, int T) {
    job j = {.m = m, .T = T, .k = k};
    for (int t = 0; t < T; t++) {
        float a = M.am[0][t];
        for (int w = 1; w < MK_WORKERS; w++) if (M.am[w][t] > a) a = M.am[w][t];
        j.inv[t] = a > 0 ? 127.f / a : 0;
        M.sx[t] = a / 127.f;
    }
    M.env.parallel(quant_job, &j, k / 16);
}

static void amax_clear(void) { memset(M.am, 0, sizeof M.am); }

static inline void amax_row(float *am, const float *r, int T) {
    for (int t = 0; t < T; t++) { float v = fabsf(r[t]); if (v > am[t]) am[t] = v; }
}

// out[o][t] (+)= scale * (W x)[o][t]
static void mm_job(void *a, int lo, int hi, int w) {
    job *j = a;
    float *r = M.wk[w];
    for (int o = lo; o < hi; o++) {
        lin_row(j->l, o, M.xq, M.sx, j->T, M.row[w], r);
        float *d = j->out + o * j->T;
        if (j->add) for (int t = 0; t < j->T; t++) d[t] += j->scale * r[t];
        else memcpy(d, r, sizeof(float) * j->T);
    }
}

static void mm(const lin *l, int T, float *out, float scale, int add) {
    job j = {.l = l, .T = T, .out = out, .scale = scale, .add = add};
    M.env.parallel(mm_job, &j, l->n);
}

// y = rmsnorm over channels (x) * w, optionally * fs + fb; leaves abs maxima in M.am
typedef struct { const float *x, *w, *fs, *fb; float *y; int T, silu; float r[TM]; float ss[MK_WORKERS][TM]; } njob;

static void ss_job(void *a, int lo, int hi, int w) {
    njob *j = a;
    float *s = j->ss[w];
    for (int c = lo; c < hi; c++) { const float *r = j->x + c * j->T; for (int t = 0; t < j->T; t++) s[t] += r[t] * r[t]; }
}

static void norm_job(void *a, int lo, int hi, int w) {
    njob *j = a;
    float *am = M.am[w];
    for (int c = lo; c < hi; c++) {
        const float *x = j->x + c * j->T;
        float *y = j->y + c * j->T, m = j->w[c], b = 0;
        if (j->fs) { m *= 1.f + j->fs[c]; b = j->fb[c]; }
        for (int t = 0; t < j->T; t++) {
            float v = x[t] * j->r[t] * m + b;
            if (j->silu) v = v / (1.f + kn_exp(-v));
            y[t] = v;
            v = fabsf(v);
            if (v > am[t]) am[t] = v;
        }
    }
}

static void norm(const float *x, const float *w, const float *film, int silu, int T, float *y) {
    njob j = {.x = x, .w = w, .fs = film, .fb = film ? film + D : NULL, .y = y, .T = T, .silu = silu};
    M.env.parallel(ss_job, &j, D);
    for (int t = 0; t < T; t++) {
        float s = 0;
        for (int i = 0; i < MK_WORKERS; i++) s += j.ss[i][t];
        j.r[t] = 1.f / sqrtf(s / D + 1e-6f);
    }
    amax_clear();
    M.env.parallel(norm_job, &j, D);
}

// ---------------- encoder block ----------------

typedef struct { const block *b; const lin *l; int T; float *gate; } bjob;

static void swiglu_job(void *a, int lo, int hi, int w) {
    bjob *j = a;
    int T = j->T;
    float *p = M.wk[w], *q = p + KMAX;
    for (int o = lo; o < hi; o++) {
        lin_row(j->l, o, M.xq, M.sx, T, M.row[w], p);
        lin_row(j->l, o + FF, M.xq, M.sx, T, M.row[w], q);
        float *g = M.g + o * T;
        for (int t = 0; t < T; t++) g[t] = p[t] / (1.f + kn_exp(-p[t])) * q[t];
        amax_row(M.am[w], g, T);
    }
}

static void ff(float *x, const float *nw, const float *film, const ffn *f, int T) {
    norm(x, nw, film, 0, T, M.y);
    quant_cols(M.y, D, T);
    bjob j = {.l = &f->w12, .T = T};
    amax_clear();
    M.env.parallel(swiglu_job, &j, FF);
    quant_cols(M.g, FF, T);
    mm(&f->w3, T, x, 0.5f, 1);
}

static void rms_rope(float *q, const float *w, int t, float scale) {
    float s = kn_dotf(q, q, DK);
    s = scale / sqrtf(s / DK + 1e-6f);
    const float *c = M.cs + t * DK / 2, *n = M.sn_ + t * DK / 2;
    for (int i = 0; i < DK / 2; i++) {
        float a = q[i] * s * w[i], b = q[i + DK / 2] * s * w[i + DK / 2];
        q[i] = a * c[i] - b * n[i];
        q[i + DK / 2] = a * n[i] + b * c[i];
    }
}

static void head_job(void *a, int lo, int hi, int w) {
    bjob *j = a;
    int T = j->T;
    float *q = M.scr + w * SCR, *k = q + TM * DK, *v = k + TM * DK, *p = v + TM * DK;
    for (int h = lo; h < hi; h++) {
        for (int c = 0; c < DK; c++) {
            const float *qs = M.g + (h * DK + c) * T, *ks = qs + D * T;
            for (int t = 0; t < T; t++) { q[t * DK + c] = qs[t]; k[t * DK + c] = ks[t]; }
            memcpy(v + c * T, qs + 2 * D * T, sizeof(float) * T);
        }
        for (int t = 0; t < T; t++) { rms_rope(q + t * DK, j->b->qn, t, 0.125f); rms_rope(k + t * DK, j->b->kn, t, 1.f); }
        for (int t = 0; t < T; t++) {
            float m = -1e30f, s = 0;
            for (int u = 0; u < T; u++) { p[u] = kn_dotf(q + t * DK, k + u * DK, DK); if (p[u] > m) m = p[u]; }
            for (int u = 0; u < T; u++) { p[u] = kn_exp(p[u] - m); s += p[u]; }
            s = j->gate[h * T + t] / s;
            for (int c = 0; c < DK; c++) {
                float o = kn_dotf(p, v + c * T, T) * s, ab = fabsf(o);
                M.z[(h * DK + c) * T + t] = o;
                if (ab > M.am[w][t]) M.am[w][t] = ab;
            }
        }
    }
}

static void attn(float *x, const block *b, const float *film, int T) {
    static float gate[H * TM];
    norm(x, b->n2, film, 0, T, M.y);
    quant_cols(M.y, D, T);
    mm(&b->qkv, T, M.g, 1, 0);
    for (int h = 0; h < H; h++)
        for (int t = 0; t < T; t++) gate[h * T + t] = b->gateb[h];
    for (int c = 0; c < D; c++)
        for (int h = 0; h < H; h++) {
            float w = b->gate[h * D + c];
            const float *y = M.y + c * T;
            for (int t = 0; t < T; t++) gate[h * T + t] += w * y[t];
        }
    for (int i = 0; i < H * T; i++) gate[i] = 1.f / (1.f + kn_exp(-gate[i]));
    bjob j = {.b = b, .T = T, .gate = gate};
    amax_clear();
    M.env.parallel(head_job, &j, H);
    quant_cols(M.z, D, T);
    mm(&b->out, T, x, 1, 1);
}

static void conv_job(void *a, int lo, int hi, int w) {
    bjob *j = a;
    int T = j->T;
    float *p = M.wk[w] + 8, *q = M.wk[w] + KMAX;  // p has CK / 2 zeros on both sides
    for (int o = lo; o < hi; o++) {
        lin_row(&j->b->pw1, o, M.xq, M.sx, T, M.row[w], p);
        lin_row(&j->b->pw1, o + D, M.xq, M.sx, T, M.row[w], q);
        for (int t = 0; t < T; t++) p[t] *= 1.f / (1.f + kn_exp(-q[t]));
        for (int i = 1; i <= CK / 2; i++) p[-i] = p[T - 1 + i] = 0;
        float *z = M.z + o * T;
        const float *k = j->b->dw + o * CK;
        float kl[CK];
        memcpy(kl, k, sizeof kl);
        for (int t = 0; t < T; t++) z[t] = j->b->dwb[o] + kn_dotf(kl, p + t - CK / 2, CK);
    }
}

static void run_block(const block *b, float *x, const float *film, int T) {
    // film: 4 sublayers x (scale, shift) x D
#define F(i) (film ? film + (i) * 2 * D : NULL)
    ff(x, b->n1, F(0), &b->ff1, T);
    attn(x, b, F(1), T);
    norm(x, b->n3, F(2), 0, T, M.y);
    quant_cols(M.y, D, T);
    bjob j = {.b = b, .T = T};
    M.env.parallel(conv_job, &j, D);
    norm(M.z, b->cn, NULL, 1, T, M.y);
    quant_cols(M.y, D, T);
    mm(&b->pw2, T, x, 1, 1);
    ff(x, b->n4, F(3), &b->ff2, T);
#undef F
}

// ---------------- front end ----------------

static void frame(const float *in, float *re, float *im, float *out) {
    for (int k = 0; k < 256; k++) { int j = M.rev[k]; re[j] = in[2 * k] * M.win[2 * k]; im[j] = in[2 * k + 1] * M.win[2 * k + 1]; }
    for (int len = 2; len <= 256; len *= 2) {
        int half = len / 2, st = NFFT / len;
        for (int s = 0; s < 256; s += len)
            for (int k = 0; k < half; k++) {
                float wr = M.twr[k * st], wi = M.twi[k * st];
                int a = s + k, b = a + half;
                float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
            }
    }
    float pw[257];
    pw[0] = (re[0] + im[0]) * (re[0] + im[0]);
    pw[256] = (re[0] - im[0]) * (re[0] - im[0]);
    for (int k = 1; k < 256; k++) {
        float ar = re[k], ai = im[k], br = re[256 - k], bi = im[256 - k];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi), or_ = 0.5f * (ai + bi), oi = 0.5f * (br - ar);
        float xr = er + M.twr[k] * or_ - M.twi[k] * oi, xi = ei + M.twr[k] * oi + M.twi[k] * or_;
        pw[k] = xr * xr + xi * xi;
    }
    for (int m = 0; m < NMEL; m++) {
        int a = M.fb0[m];
        out[m] = logf(kn_dotf(M.fb + m * 257 + a, pw + a, M.fb1[m] - a) + 5.960464477539063e-08f);
    }
}

typedef struct { const int16_t *pcm; int n; float gain; } mjob;

static void mel_job(void *a, int lo, int hi, int w) {
    mjob *j = a;
    float *in = M.wk[w], *re = in + NFFT, *im = re + 256;
    for (int t = lo; t < hi; t++) {
        int s = t * HOP - NFFT / 2;
        for (int i = 0; i < NFFT; i++) {
            int k = s + i;
            in[i] = k < 0 || k >= j->n ? 0 : (j->pcm[k] - (k ? 0.97f * j->pcm[k - 1] : 0)) * j->gain;
        }
        frame(in, re, im, M.mel + t * NMEL);
    }
}

// token-major layer for small batches
static void lin_tok(const lin *l, const float *x, int T, float *y) {
    float o[32];
    for (int t = 0; t < T; t++) M.sx[t] = quant_row(x + t * l->k, l->k, M.xq + t * l->k);
    for (int r = 0; r < l->n; r++) {
        lin_row(l, r, M.xq, M.sx, T, M.row[0], o);
        for (int t = 0; t < T; t++) y[t * l->n + r] = o[t];
    }
}

typedef struct { const float *in[3]; float *out; const float *w, *b; int fin, conv1; } sjob;

// one output frame of a 3x3 stride-2 convolution (time is causal); in[i] NULL = before the start
static void stem_conv(void *a, int lo, int hi, int w) {
    sjob *j = a;
    (void)w;
    for (int f = lo; f < hi; f++) {
        float *o = j->out + f * CH;
        memcpy(o, j->b, sizeof(float) * CH);
        for (int i = 0; i < 3; i++) {
            if (!j->in[i]) continue;
            for (int q = 0; q < 3; q++) {
                int fi = 2 * f + q - 1;
                if (fi < 0 || fi >= j->fin) continue;
                const float *k = j->w + i * 3 + q;
                if (j->conv1) { float v = j->in[i][fi]; for (int c = 0; c < CH; c++) o[c] += k[c * 9] * v; }
                else { const float *s = j->in[i] + fi * CH; for (int c = 0; c < CH; c++) o[c] += k[c * 9] * s[c]; }
            }
        }
        if (j->conv1) for (int c = 0; c < CH; c++) if (o[c] < 0) o[c] = 0;
    }
}

static void relu(float *x, int n) { for (int i = 0; i < n; i++) if (x[i] < 0) x[i] = 0; }

// M.mel -> M.x [D][T]
static void stem(int T) {
    // rings of the last 3 frames of layer 1 (40 x CH) and layer 2 (20 x CH), in the attention scratch
    float *r1 = M.scr, *r2 = r1 + 3 * 40 * CH, *tmp = r2 + 3 * 20 * CH;
    _Static_assert(3 * 60 * CH + 20 * CH <= SCR * MK_WORKERS, "stem scratch");
    float *l3 = M.wk[0], *y = M.g;
    int n1 = 0, n2 = 0;
    for (int t = 0; t < T; t++) {
        for (; n2 <= 2 * t; n2++) {
            for (; n1 <= 2 * n2; n1++) {
                sjob j = {.out = r1 + n1 % 3 * 40 * CH, .w = M.c1, .b = M.c1b, .fin = NMEL, .conv1 = 1};
                for (int i = 0; i < 3; i++) { int s = 2 * n1 + i - 2; j.in[i] = s < 0 ? NULL : M.mel + s * NMEL; }
                M.env.parallel(stem_conv, &j, 40);
            }
            sjob j = {.out = tmp, .w = M.d2, .b = M.d2b, .fin = 40};
            for (int i = 0; i < 3; i++) { int s = 2 * n2 + i - 2; j.in[i] = s < 0 ? NULL : r1 + s % 3 * 40 * CH; }
            M.env.parallel(stem_conv, &j, 20);
            float *o = r2 + n2 % 3 * 20 * CH;
            lin_tok(&M.pw2, tmp, 20, o);
            relu(o, 20 * CH);
        }
        sjob j = {.out = tmp, .w = M.d3, .b = M.d3b, .fin = 20};
        for (int i = 0; i < 3; i++) { int s = 2 * t + i - 2; j.in[i] = s < 0 ? NULL : r2 + s % 3 * 20 * CH; }
        M.env.parallel(stem_conv, &j, 10);
        lin_tok(&M.pw3, tmp, 10, l3);
        relu(l3, 10 * CH);
        for (int f = 0; f < 10; f++) for (int c = 0; c < CH; c++) y[t * 1280 + c * 10 + f] = l3[f * CH + c];
    }
    // the projection, in batches that fit xq
    enum { B = TM * FF / 1280 };
    static float sx[TM];
    for (int t0 = 0; t0 < T; t0 += B) {
        int n = T - t0 < B ? T - t0 : B;
        for (int t = 0; t < n; t++) sx[t] = quant_row(y + (t0 + t) * 1280, 1280, M.xq + t * 1280);
        memcpy(M.sx, sx, sizeof(float) * n);
        job j = {.l = &M.sout, .T = n, .out = M.z};
        M.env.parallel(mm_job, &j, D);
        for (int c = 0; c < D; c++) memcpy(M.x + c * T + t0, M.z + c * n, sizeof(float) * n);
    }
}

// ---------------- loop feedback and decoding ----------------

// M.y <- fb_scale * rmsnorm(softmax(head(norm(x))) @ head)
static void feedback(int T) {
    norm(M.x, M.hn, NULL, 0, T, M.y);
    quant_cols(M.y, D, T);
    mm(&M.head, T, M.g, 1, 0);
    static float m[TM], s[TM];
    for (int t = 0; t < T; t++) { m[t] = -1e30f; s[t] = 0; }
    for (int o = 0; o <= V; o++) for (int t = 0; t < T; t++) if (M.g[o * T + t] > m[t]) m[t] = M.g[o * T + t];
    for (int o = 0; o <= V; o++) for (int t = 0; t < T; t++) { float v = kn_exp(M.g[o * T + t] - m[t]); M.g[o * T + t] = v; s[t] += v; }
    for (int t = 0; t < T; t++) s[t] = 1.f / s[t];
    float *f = M.z, *w = M.wk[0];
    memset(f, 0, sizeof(float) * D * T);
    for (int o = 0; o <= V; o++) {
        int have = 0;
        for (int t = 0; t < T; t++) {
            float p = M.g[o * T + t] * s[t];
            if (p <= 1e-4f) continue;
            if (!have) {
                have = 1;
                kn_unpack4(M.head.c + o * (D / 2), M.row[0], D);
                for (int c = 0; c < D; c++) w[c] = M.row[0][c] * M.head.s[o * (D / 64) + c / 64];
            }
            float *d = f + t * D;
            for (int c = 0; c < D; c++) d[c] += p * w[c];
        }
    }
    // frame-major f -> normalized channel-major y
    for (int t = 0; t < T; t++) {
        float r = 1.f / sqrtf(kn_dotf(f + t * D, f + t * D, D) / D + 1e-6f);
        for (int c = 0; c < D; c++) M.y[c * T + t] = f[t * D + c] * r * M.fbs[c];
    }
}

static void mm1_job(void *a, int lo, int hi, int w) {
    job *j = a;
    for (int o = lo; o < hi; o++) lin_row(j->l, o, M.xq, M.sx, 1, M.row[w], j->out + o);
}

static void lin1(const lin *l, const float *x, float *y) {
    M.sx[0] = quant_row(x, l->k, M.xq);
    job j = {.l = l, .out = y};
    M.env.parallel(mm1_job, &j, l->n);
}

static void emb_row(int o, float *x) {
    kn_unpack4(M.emb.c + o * (J / 2), M.row[0], J);
    for (int c = 0; c < J; c++) x[c] = M.row[0][c] * M.emb.s[o * (J / 64) + c / 64];
}

static void predict(int c2, int c1, float *pp) {
    static float a[J], b[J], g[J];
    emb_row(c2, a); emb_row(c1, b);
    for (int o = 0; o < J; o++) {
        float s = M.rcb[o];
        for (int i = 0; i < 4; i++) { int c = o / 4 * 4 + i; const float *w = M.rc + (o * 4 + i) * 2; s += w[0] * a[c] + w[1] * b[c]; }
        g[o] = s > 0 ? s : 0;
    }
    lin1(&M.pp, g, pp);
}

int mk_transcribe(const int16_t *pcm, int n, float gain, int loops, char *out, int out_size) {
    if (n > MK_MAX_SAMPLES) n = MK_MAX_SAMPLES;
    out[0] = 0;
    if (n < HOP * 8) return 0;
    if (loops < 1) loops = 1;
    if (loops > 8) loops = 8;
    int64_t t0 = now(), t1;
    memset(mk_time, 0, sizeof mk_time);
#define LAP(i) (t1 = now(), mk_time[i] += t1 - t0, t0 = t1)
    int tm = n / HOP + 1, T = tm;
    for (int i = 0; i < 3; i++) T = (T - 1) / 2 + 1;
    mjob mj = {pcm, n, gain / 32768.f};
    M.env.parallel(mel_job, &mj, tm);
    LAP(0);
    stem(T);
    LAP(1);
    float *x = M.x, *e = M.e0;
    run_block(&M.pre, x, NULL, T);
    memcpy(e, x, sizeof(float) * D * T);
    LAP(2);
    for (int i = 0; i < loops; i++) {
        const float *le = M.loop + i * D;
        if (i == 0) {
            for (int c = 0; c < D; c++) for (int t = 0; t < T; t++) x[c * T + t] = e[c * T + t] + le[c];
        } else {
            feedback(T);
            float *nx = M.z;
            norm(x, M.sn, NULL, 0, T, nx);
            for (int c = 0; c < D; c++) for (int t = 0; t < T; t++) { int k = c * T + t; x[k] = nx[k] + e[k] + le[c] + M.y[k]; }
            LAP(3);
        }
        for (int b = 0; b < 2; b++) run_block(&M.core[b], x, M.film + (i * 2 + b) * 8 * D, T);
        LAP(2);
    }
    run_block(&M.coda, x, NULL, T);
    LAP(2);
    // greedy RNN-T, at most 3 symbols per frame, blank bias -0.5
    norm(x, M.hn, NULL, 0, T, M.y);
    quant_cols(M.y, D, T);
    mm(&M.ep, T, M.g, 1, 0);
    static float pp[J], h[J], lg[V + 1];
    int c1 = V, c2 = V, len = 0;
    predict(c2, c1, pp);
    for (int t = 0; t < T; t++)
        for (int u = 0; u < 3; u++) {
            for (int i = 0; i < J; i++) h[i] = tanhf(M.g[i * T + t] + pp[i]);
            lin1(&M.jo, h, lg);
            lg[V] -= 0.5f;
            int k = 0;
            for (int i = 1; i <= V; i++) if (lg[i] > lg[k]) k = i;
            if (k == V) break;
            const char *p = M.voc[k];
            if (!len && *p == ' ') p++;
            int m = strlen(p);
            if (len + m < out_size) { memcpy(out + len, p, m + 1); len += m; }
            c2 = c1; c1 = k;
            predict(c2, c1, pp);
        }
    LAP(4);
    return len;
}
