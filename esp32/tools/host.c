// Runs the ESP32 engine on this computer, to check it against the Rust engine.
//   gcc -O3 -march=native -Imain tools/host.c main/miskal.c -lm -o host
//   ./host miskal.bin LOOPS < list-of-raw-s16le-files        prints one line of text per file
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "miskal.h"
static void *al(size_t n) { return aligned_alloc(16, (n + 15) & ~(size_t)15); }
static void two(void (*fn)(void *, int, int, int), void *a, int n) { fn(a, n / 2, n, 1); fn(a, 0, n / 2, 0); }  // the split of the chip
static void *load(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); rewind(f);
    void *b = al(*n + 16);
    if (fread(b, 1, *n, f) != (size_t)*n) exit(1);
    fclose(f);
    return b;
}
int main(int c, char **v) {
    if (c != 3) return 2;
    long n;
    const char *err;
    mk_env e = {al, al, two, 1 << 23};
    if (mk_init(load(v[1], &n), &e, &err)) { fprintf(stderr, "%s\n", err); return 1; }
    char line[512], text[1024];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        int16_t *p = load(line, &n);
        mk_transcribe(p, n / 2, 1, atoi(v[2]), text, sizeof text);
        puts(text);
        free(p);
    }
}
