# miskal-en on an ESP32-S3

Continuous English speech to text on the chip itself. A computer only forwards microphone audio over USB (16 kHz mono) and prints
the text that comes back. The engine is a C port of the Rust int8 path (`main/miskal.c`) with SIMD kernels, using both cores.

Needs an **ESP32-S3 with 8 MB octal PSRAM and 16 MB flash** (N16R8), connected by its native USB port, and ESP-IDF 5.5.

```bash
pip install numpy zstandard constriction
python tools/export_blob.py miskal-en.lct2 spm-en-1024-v1.model miskal.bin      # `miskal download` prints the folder of both files
idf.py build
esptool --chip esp32s3 -b 921600 --after watchdog-reset write-flash --flash-mode dio --flash-size 16MB 0x0 build/bootloader/bootloader.bin \
    0x8000 build/partition_table/partition-table.bin 0x10000 build/miskal_esp32.bin 0x200000 miskal.bin
python tools/listen.py                  # default microphone; --mic NAME for another, --wav FILE for a recording, -v for timings (Linux)
```

If the board runs firmware that does not reset into the bootloader: hold BOOT, tap RESET, release BOOT, then flash. After that the chip stays in
download mode until a watchdog reset (the option above) or a press of RESET.

Measured on an ESP32-S3 (N16R8, 240 MHz): 5.5 s of speech decodes in 4.1 s (0.73 x real time), so text for a full segment appears about
4.5 s after speech stops; partial text is shown when the chip has caught up.

## How it works

- Weights are unpacked from the entropy-coded `.lct2` to 2 and 4 bits (8.7 MB) in their own flash partition, which is memory-mapped.
  At start the most used ones are copied to PSRAM; the rest is read from flash.
- Speech is cut at 500 ms of silence, or at the quietest point when a segment reaches 6 s, and scaled to -20 dBFS.
- Decoding: 2 loops of the core (`LOOPS` in `main/main.c`) and greedy RNN-T.

Word error rate of this engine on 73 LibriSpeech clips (8 minutes) cut into windows of at most 6 s, run on a computer: 11.7 % with
2 loops, 11.0 % with 4, 10.3 % with 8. The Rust engine with the same settings: 11.8 %, 10.9 %, 10.3 %.

`tools/host.c` builds the same engine for a computer, to check changes without a board (commands at the top of the file).
