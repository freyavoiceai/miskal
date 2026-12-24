// Continuous speech to text on an ESP32-S3 (8 MB PSRAM, 16 MB flash). 16 kHz mono s16 audio arrives over USB, text goes back.
//   host -> chip   A5 5A <u16 bytes> <pcm>    0 bytes: end of stream, decode what is left
//   chip -> host   lines: "I info", "R ready", "P <text>" (partial), "F <start ms> <audio ms> <decode ms> <text>" (final),
//                  "D" (stream finished), "O <ms>" (audio lost: the decoder fell behind)
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "miskal.h"

#define LOOPS 2                      // passes of the core: 2 keeps up with speech; up to 8 is slower and slightly better
#define RING (1 << 18)               // samples kept while decoding (16 s); a power of two, so the counters may wrap
#define BLK 320                      // 20 ms
#define WIN_MAX (MK_MAX_SAMPLES / BLK * BLK)
#define END_BLKS 25                  // 500 ms of silence ends a segment
#define PRE_BLKS 10                  // audio kept before the first loud block

static int16_t *ring, *seg;
static volatile uint32_t wr;         // samples received (free running)
static volatile uint32_t rd;         // samples released by the decoder
static volatile bool eos;
static volatile uint32_t lost;       // samples dropped because the ring was full (free running)

static void say(const char *s) {
    char b[1100];
    int n = snprintf(b, sizeof b, "%s\n", s);
    usb_serial_jtag_write_bytes(b, n, pdMS_TO_TICKS(200));
}

// ---------------- second core ----------------

static TaskHandle_t helper;
static SemaphoreHandle_t done;
static struct { void (*fn)(void *, int, int, int); void *a; int lo, hi; } hj;

static void helper_task(void *x) {
    for (;;) { ulTaskNotifyTake(pdTRUE, portMAX_DELAY); hj.fn(hj.a, hj.lo, hj.hi, 1); xSemaphoreGive(done); }
}

static void parallel(void (*fn)(void *, int, int, int), void *a, int n) {
    int m = (n + 1) / 2;
    if (m < n) { hj.fn = fn; hj.a = a; hj.lo = m; hj.hi = n; xTaskNotifyGive(helper); }
    fn(a, 0, m, 0);
    if (m < n) xSemaphoreTake(done, portMAX_DELAY);
}

// ---------------- audio in ----------------

static void put(const int16_t *s, int n) {
    if (wr - rd + n > RING) { lost += n; return; }
    for (int i = 0; i < n; i++) ring[(wr + i) % RING] = s[i];
    wr += n;
}

static void rx_task(void *x) {
    static uint8_t b[1024];
    static int16_t pcm[1024];
    int st = 0, len = 0, got = 0;   // st: header bytes seen, 4 = in the payload
    for (;;) {
        int n = usb_serial_jtag_read_bytes(b, sizeof b, pdMS_TO_TICKS(500));
        if (!n) st = 0;             // the sender stopped, maybe inside a frame
        for (int i = 0; i < n;) {
            if (st < 4) {
                uint8_t c = b[i++];
                if (st == 0) st = c == 0xA5;
                else if (st == 1) st = c == 0x5A ? 2 : c == 0xA5;
                else if (st == 2) { len = c; st = 3; }
                else {
                    len |= c << 8; got = 0;
                    if (!len) { eos = true; st = 0; }
                    else st = len > sizeof pcm || len & 1 ? 0 : 4;
                }
            } else {
                int m = n - i < len - got ? n - i : len - got;
                memcpy((uint8_t *)pcm + got, b + i, m);
                got += m; i += m;
                if (got == len) { put(pcm, len / 2); st = 0; }
            }
        }
    }
}

// ---------------- segments ----------------

static float energy(uint32_t at) {   // mean square of one block, DC removed
    int64_t s = 0, q = 0;
    for (int i = 0; i < BLK; i++) { int v = ring[(at + i) % RING]; s += v; q += v * v; }
    float m = (float)s / BLK;
    return (float)q / BLK - m * m;
}

static int64_t clk(void) { return esp_timer_get_time(); }

static void decode(uint32_t from, int n, bool final) {
    static char text[1000], line[1080];
    double q = 0;
    for (int i = 0; i < n; i++) { seg[i] = ring[(from + i) % RING]; q += (double)seg[i] * seg[i]; }
    float rms = sqrt(q / n), gain = rms > 1 ? 3277.f / rms : 1;   // to -20 dBFS
    if (gain > 64) gain = 64;
    int64_t t = clk();
    mk_transcribe(seg, n, gain, LOOPS, text, sizeof text);
    int ms = (clk() - t) / 1000;
    if (final) snprintf(line, sizeof line, "F %lu %d %d %s", (unsigned long)(from / 16), n / 16, ms, text);
    else snprintf(line, sizeof line, "P %s", text);
    say(line);
    if (final) {
        snprintf(line, sizeof line, "I mel %d stem %d blocks %d feedback %d decode %d ms", (int)(mk_time[0] / 1000), (int)(mk_time[1] / 1000),
                 (int)(mk_time[2] / 1000), (int)(mk_time[3] / 1000), (int)(mk_time[4] / 1000));
        say(line);
    }
}

static void listen(void) {
    static float en[WIN_MAX / BLK + 1];
    float noise = 0;                 // noise level estimate (mean square)
    uint32_t reported = 0;           // part of `lost` the host knows about
    uint32_t pos = 0, start = 0;     // next block to look at; start of the segment (or of the pre-roll)
    int nb = 0, loud = 0, quiet = 0, partial = 0;   // blocks: in the segment, above the noise, silent at its end, at the last partial
    bool on = false;
    for (;;) {
        bool end = eos;              // read before wr: everything sent before the end mark is then visible
        if (wr - pos < BLK) {
            if (end) {
                if (on && loud >= 3) decode(start, pos - start, true);
                on = false; loud = quiet = nb = partial = 0; start = pos = rd = wr; noise = 0; eos = false;
                say("D");
            } else if (on && loud >= 10 && nb - partial >= 50) {   // caught up: show what we have so far, about once a second
                partial = nb;
                decode(start, pos - start, false);
            } else vTaskDelay(pdMS_TO_TICKS(5));
            uint32_t l = lost;
            if (l != reported) { char b[32]; snprintf(b, sizeof b, "O %lu", (unsigned long)((l - reported) / 16)); reported = l; say(b); }
            continue;
        }
        float e = energy(pos) + 1;
        pos += BLK;
        if (noise == 0) noise = fminf(e, 2500);
        else if (e < noise) noise = 0.7f * noise + 0.3f * e;
        else noise *= 1.004f;        // drifts up about 0.9 dB per second
        bool hot = e > 6 * noise && e > 60;
        if (!on) {
            if (pos - start > PRE_BLKS * BLK) start = pos - PRE_BLKS * BLK;
            rd = start;
            if (!hot) continue;
            on = true; nb = (pos - start) / BLK; loud = 1; quiet = 0; partial = 0;
            for (int i = 0; i < nb; i++) en[i] = energy(start + i * BLK);
            continue;
        }
        en[nb++] = e;
        if (hot) { loud++; quiet = 0; } else quiet++;
        if (quiet >= END_BLKS) {
            if (loud >= 5) decode(start, pos - start, true);
            on = false; start = pos; rd = start;
        } else if (nb * BLK >= WIN_MAX) {   // nonstop speech: cut at the quietest 100 ms of the last 40 %
            int best = nb * 6 / 10; float lo = INFINITY;
            for (int i = best; i + 5 <= nb; i++) { float s = en[i] + en[i + 1] + en[i + 2] + en[i + 3] + en[i + 4]; if (s < lo) { lo = s; best = i; } }
            int cut = best + 2;
            decode(start, cut * BLK, true);
            start += cut * BLK; rd = start; nb -= cut; partial = 0; loud = nb; quiet = 0;
            memmove(en, en + cut, nb * sizeof *en);
        }
    }
}

static void *fast(size_t n) {
    void *p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    return p ? p : heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
}
static void *big(size_t n) { return heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM); }

static void main_task(void *x) {
    char b[200];
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    const void *blob = NULL;
    const char *err = "no model partition";
    esp_partition_mmap_handle_t h;
    ring = big(RING * 2); seg = big(MK_MAX_SAMPLES * 2);
    // what mk_init needs in PSRAM besides weights, plus slack
    size_t spare = heap_caps_get_free_size(MALLOC_CAP_SPIRAM), need = 1450 * 1024;
    mk_env env = {fast, big, parallel, spare > need ? spare - need : 0};
    mk_clock = clk;
    int r = -1;
    if (ring && seg && p && esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &blob, &h) == ESP_OK) r = mk_init(blob, &env, &err);
    xTaskCreatePinnedToCore(rx_task, "rx", 4096, NULL, 10, NULL, 0);
    for (; r; vTaskDelay(1000)) { snprintf(b, sizeof b, "I error: %s", err); say(b); }
    snprintf(b, sizeof b, "I free: internal %u, psram %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    say(b);
    say("R miskal-en");
    listen();
}

void app_main(void) {
    usb_serial_jtag_driver_config_t c = {.tx_buffer_size = 2048, .rx_buffer_size = 8192};
    usb_serial_jtag_driver_install(&c);
    done = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(helper_task, "helper", 6144, NULL, 5, &helper, 1);
    xTaskCreatePinnedToCore(main_task, "stt", 12288, NULL, 5, NULL, 0);
}
