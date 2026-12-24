// miskal-en speech recognition in plain C: 16 kHz mono PCM in, text out. Portable; the ESP32-S3 build adds SIMD and a second core.
#pragma once
#include <stddef.h>
#include <stdint.h>

// Memory hooks. fast: internal SRAM (falls back to big). big: PSRAM. All allocations are 16-byte aligned and made in mk_init.
typedef struct {
    void *(*fast)(size_t n);
    void *(*big)(size_t n);
    // run fn(arg, lo, hi, worker) over [0, n) split between workers (at most MK_WORKERS); returns when all are done
    void (*parallel)(void (*fn)(void *, int, int, int), void *arg, int n);
    size_t weight_ram;  // bytes of `big` memory that weights may be copied to, most used first; the rest is read from the blob
} mk_env;

#define MK_WORKERS 2
#define MK_MAX_TOK 76  // 80 ms encoder frames in one window
#define MK_MAX_SAMPLES (MK_MAX_TOK * 1280 - 1280)

// 0 on success. The blob (tools/export_blob.py) must stay mapped and be 16-byte aligned.
int mk_init(const void *blob, const mk_env *env, const char **err);
// Decode one window (n <= MK_MAX_SAMPLES). loops: 1..8 passes of the core blocks. gain is applied to the samples. Returns strlen(out).
int mk_transcribe(const int16_t *pcm, int n, float gain, int loops, char *out, int out_size);
// Time of each phase of the last call, if mk_clock is set (microseconds): mel, stem, blocks, feedback, decode
extern int64_t (*mk_clock)(void);
extern int64_t mk_time[5];
