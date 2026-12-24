#!/usr/bin/env python3
"""Stream a microphone (or WAV files) to the ESP32 over USB and print the text it sends back. Linux; needs only the Python
standard library, plus pactl and parec (pulseaudio-utils) for a microphone.

  python listen.py                          # the default microphone, until Ctrl-C
  python listen.py --mic webcam             # the first microphone with this in its name (see: pactl list short sources)
  python listen.py --wav a.wav b.wav        # 16 kHz mono 16-bit files, sent at the speed of speech
"""
import argparse, glob, os, select, struct, subprocess, sys, termios, threading, time, tty, wave

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--port'); p.add_argument('--mic'); p.add_argument('--wav', nargs='+'); p.add_argument('-v', action='store_true', help='timings')
a = p.parse_args()
port = a.port or next(iter(sorted(glob.glob('/dev/serial/by-id/*Espressif*'))), None) or sys.exit('no ESP32 found')
fd = os.open(port, os.O_RDWR | os.O_NOCTTY); tty.setraw(fd); termios.tcflush(fd, termios.TCIOFLUSH)
done, live = threading.Event(), sys.stdout.isatty()
CLEAR = '\r\033[K' if live else ''   # wipes the partial text


def reader():
    buf = b''
    while True:
        select.select([fd], [], [])
        d = os.read(fd, 4096)
        if not d: print('\nESP32 disconnected', file=sys.stderr); os._exit(1)
        buf += d
        *lines, buf = buf.split(b'\n')
        for l in lines:
            l = l.decode('utf-8', 'replace').rstrip('\r'); k, _, s = l.partition(' ')
            if k == 'P' and live: print(CLEAR + '\033[2m' + s[-(os.get_terminal_size().columns - 1):] + '\033[0m', end='', flush=True)
            elif k == 'F':
                at, ms, took, *t = s.split(' ', 3); t = t[0] if t else ''
                print(CLEAR, end='')
                if t or a.v: print(t + (f'   [{int(ms)/1000:.1f} s of audio in {int(took)/1000:.2f} s]' if a.v else ''), flush=True)
            elif k == 'O': print(f'{CLEAR}(lost {s} ms of audio: the ESP32 fell behind)', file=sys.stderr)
            elif k == 'D': done.set()
            elif k == 'I' and (a.v or 'error' in s): print(CLEAR + '# ' + s, file=sys.stderr)


def send(pcm):
    b = struct.pack('<HH', 0x5AA5, len(pcm)) + pcm
    while b: b = b[os.write(fd, b):]


def finish(seconds):
    """Mark the end of the audio and wait for the last text."""
    done.clear(); send(b'')
    return done.wait(seconds)


threading.Thread(target=reader, daemon=True).start()
rec = None
try:
    if a.wav:
        for f in a.wav:
            w = wave.open(f)
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2): sys.exit(f'{f}: need 16 kHz mono 16-bit')
            t, n = time.time(), 0
            while d := w.readframes(320):
                send(d); n += len(d) // 2; time.sleep(max(0, t + n / 16000 - time.time()))
            if not finish(60): sys.exit('no answer from the ESP32')
    else:
        src = '@DEFAULT_SOURCE@'
        if a.mic:
            names = [l.split()[1] for l in subprocess.check_output(['pactl', 'list', 'short', 'sources'], text=True).splitlines()]
            src = next((n for n in names if a.mic.lower() in n.lower() and '.monitor' not in n), None) or sys.exit(f'no microphone matches {a.mic!r}')
        rec = subprocess.Popen(['parec', '--device=' + src, '--rate=16000', '--channels=1', '--format=s16le', '--latency-msec=40'], stdout=subprocess.PIPE)
        print(f'listening to {src} (Ctrl-C to stop)', file=sys.stderr)
        while d := rec.stdout.read(640): send(d)
        sys.exit('the microphone stream ended')
except KeyboardInterrupt:
    if rec: rec.terminate()
    time.sleep(.6)   # a frame cut short by Ctrl-C is dropped by the chip after 500 ms
    finish(15); print()
finally:
    if rec: rec.terminate()
