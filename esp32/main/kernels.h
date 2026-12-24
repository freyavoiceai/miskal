// Inner loops. Plain C everywhere, PIE SIMD (16 int8 products per instruction) on the ESP32-S3. All pointers 16-byte aligned for int8.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#include "esp_attr.h"
#else
#define DRAM_ATTR
#endif

static DRAM_ATTR uint32_t kn_l2[256];  // ternary byte -> 4 int8
static DRAM_ATTR uint16_t kn_l4[256];  // nibble pair -> 2 int8

static void kn_init(void) {
    for (int b = 0; b < 256; b++) {
        int8_t a[4] = {(b & 3) - 1, ((b >> 2) & 3) - 1, ((b >> 4) & 3) - 1, (b >> 6) - 1}, c[2] = {(b & 15) - 8, (b >> 4) - 8};
        memcpy(&kn_l2[b], a, 4);
        memcpy(&kn_l4[b], c, 2);
    }
}

static inline void kn_unpack2(const uint8_t *c, int8_t *r, int k) {
    uint32_t *o = (uint32_t *)r;
    const uint32_t *p = (const uint32_t *)c;
    for (int i = 0; i < k / 16; i++, o += 4) {
        uint32_t v = *p++;
        o[0] = kn_l2[v & 255]; o[1] = kn_l2[(v >> 8) & 255]; o[2] = kn_l2[(v >> 16) & 255]; o[3] = kn_l2[v >> 24];
    }
}

static inline void kn_unpack4(const uint8_t *c, int8_t *r, int k) {
    uint32_t *o = (uint32_t *)r;
    const uint32_t *p = (const uint32_t *)c;
    for (int i = 0; i < k / 8; i++, o += 2) {
        uint32_t v = *p++;
        o[0] = kn_l4[v & 255] | (uint32_t)kn_l4[(v >> 8) & 255] << 16;
        o[1] = kn_l4[(v >> 16) & 255] | (uint32_t)kn_l4[v >> 24] << 16;
    }
}

static inline int32_t kn_dot8(const int8_t *a, const int8_t *b, int n) {
#if CONFIG_IDF_TARGET_ESP32S3
    int32_t r;
    int c = n / 32 - 1;  // n is a multiple of 32
    __asm__ volatile(
        "ee.zero.accx\n"
        "ee.vld.128.ip q0, %[a], 16\n"
        "ee.vld.128.ip q1, %[b], 16\n"
        "loopnez %[c], 1f\n"
        "ee.vmulas.s8.accx.ld.ip q2, %[a], 16, q0, q1\n"
        "ee.vld.128.ip q1, %[b], 16\n"
        "ee.vmulas.s8.accx.ld.ip q0, %[a], 16, q2, q1\n"
        "ee.vld.128.ip q1, %[b], 16\n"
        "1:\n"
        "ee.vmulas.s8.accx.ld.ip q2, %[a], 16, q0, q1\n"
        "ee.vld.128.ip q1, %[b], 16\n"
        "ee.vmulas.s8.accx q2, q1\n"
        "movi %[r], 0\n"
        "ee.srs.accx %[r], %[r], 0\n"
        : [a] "+r"(a), [b] "+r"(b), [r] "=&r"(r)
        : [c] "r"(c)
        : "memory");
    return r;
#else
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline float kn_dotf(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
    for (; i < n; i++) s0 += a[i] * b[i];
    return s0 + s1 + (s2 + s3);
}

// nearest, ties to even
static inline int kn_round(float x) {
#ifdef __XTENSA__
    int r;
    __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x));
    return r;
#else
    return (int)lrintf(x);
#endif
}

static inline float kn_exp(float x) {
    if (x < -87.f) x = -87.f;
    if (x > 88.f) x = 88.f;
    int k = kn_round(x * 1.44269504f);
    float r = x - k * 0.693359375f + k * 2.12194440e-4f;
    float p = 1.9875691e-4f;
    p = p * r + 1.3981999e-3f; p = p * r + 8.333452e-3f; p = p * r + 4.1665796e-2f; p = p * r + 1.6666665e-1f; p = p * r + 0.5f;
    union { int32_t i; float f; } u = {.i = (k + 127) << 23};
    return (p * r * r + r + 1.f) * u.f;
}
