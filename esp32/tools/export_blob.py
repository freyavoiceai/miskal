#!/usr/bin/env python3
"""Unpack a miskal .lct2 (LCT3) model + SentencePiece vocabulary into one flat blob the ESP32 can memory-map.

  python export_blob.py miskal-en.lct2 spm-en-1024-v1.model miskal.bin      (needs numpy, zstandard, constriction)

Ternary weights take 2 bits, int3 / int4 weights 4 bits. Every tensor starts on a 16-byte boundary. Layout:
  'MSK1' | u32 count | u32 total bytes | u32 0 | count x entry(64 bytes) | data
  entry: char name[36] | u32 type, n, k, group, off, scale_off, bytes   type 0 f32, 1 ternary, 2 int4, 3 raw bytes
"""
import json, math, struct, sys
import numpy as np, zstandard, constriction

unz = lambda b: zstandard.ZstdDecompressor().decompressobj().decompress(b)


def stream(codec, b):
    if codec == 'raw': return b
    b = unz(b)
    if codec == 'zstd': return b
    assert codec == 'planes-zstd', codec
    a = np.frombuffer(b, np.uint8).reshape(2, -1)
    return a.T.tobytes()


def codes(t, pay):
    b = pay[t['off']:t['off'] + t['len']]
    if t['codec'] == 'zstd': s = np.frombuffer(unz(b), np.uint8)
    else:
        c = np.asarray(t['counts'], np.float64) + 1
        m = constriction.stream.model.Categorical((c / c.sum()).astype(np.float32), perfect=False)
        s = constriction.stream.stack.AnsCoder(np.frombuffer(b, np.uint32).copy()).decode(m, t['n'])
    return s.astype(np.int16) - {'ternary': 1, 'int3': 3, 'int4': 7}[t['fmt']]


def mel_tables(c):
    sp, lm, ls = 200 / 3, 15.0, math.log(6.4) / 27
    to_mel = lambda f: lm + math.log(f / 1000) / ls if f >= 1000 else f / sp
    to_hz = lambda m: 1000 * math.exp(ls * (m - lm)) if m >= lm else sp * m
    nf, nm, sr = c['n_fft'], c['n_mels'], c['sample_rate']
    hz = np.array([to_hz(m) for m in np.linspace(0, to_mel(sr / 2), nm + 2)])
    f = np.linspace(0, sr / 2, nf // 2 + 1)
    fb = np.stack([np.maximum(0, np.minimum((f - hz[i]) / (hz[i + 1] - hz[i]), (hz[i + 2] - f) / (hz[i + 2] - hz[i + 1])))
                   * 2 / (hz[i + 2] - hz[i]) for i in range(nm)])
    w, win = c['win_length'], np.zeros(nf)
    win[(nf - w) // 2:(nf - w) // 2 + w] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(w) / (w - 1))
    return fb, win


def pieces(path):
    """SentencePiece protobuf -> [(piece, type)]"""
    b, out = open(path, 'rb').read(), []
    def var(b, i):
        v = s = 0
        while True:
            x = b[i]; i += 1; v |= (x & 127) << s; s += 7
            if x < 128: return v, i
    def fields(b):
        i = 0
        while i < len(b):
            key, i = var(b, i); wt = key & 7
            if wt == 0: v, i = var(b, i)
            elif wt == 2: n, i = var(b, i); v = b[i:i + n]; i += n
            else: n = {1: 8, 5: 4}[wt]; v = b[i:i + n]; i += n
            yield key >> 3, v
    for f, v in fields(b):
        if f == 1:
            d = dict(fields(v)); out.append((d.get(1, b''), d.get(3, 1)))
    return out


def main(src, spm, dst):
    blob = open(src, 'rb').read()
    assert blob[:4] == b'LCT3', 'expected an LCT3 file'
    hc, hl = struct.unpack('<BI', blob[4:9])
    H = json.loads(unz(blob[9:9 + hl]) if hc else blob[9:9 + hl]); pay = blob[9 + hl:]
    cfg = H['config']
    want = dict(vocab_size=1024, d_model=512, n_heads=8, ff_mult=2.0, macaron=True, conv_kernel=15, conv_causal=False, stem_channels=128,
                stem_downsample=3, n_prelude=1, n_core=2, n_coda=1, state_norm=True, post_norm=False, clean_loop0=True, loop_film=True,
                ctc_feedback=True, gated_attn=True, rnnt=True, pred_dim=256, joint_dim=256, factorized_lm=False, n_mels=80, n_fft=512)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    assert not bad, f'the ESP32 engine is fixed to the miskal-en shape; differs in {bad}'
    sc = H['scales']; scales = np.frombuffer(stream(sc['codec'], pay[sc['off']:sc['off'] + sc['len']]), np.uint8)
    T = []   # name, type, n, k, group, data, scales
    for t in H['tensors']:
        n = t['shape'][0]; k = t['n'] // n
        q = codes(t, pay); s = np.frombuffer(scales[t['soff']:t['soff'] + t['slen']].tobytes(), np.float16).astype('<f4').tobytes()
        assert k % 16 == 0
        if t['fmt'] == 'ternary':
            u = (q + 1).astype(np.uint8).reshape(-1, 4); d = u[:, 0] | u[:, 1] << 2 | u[:, 2] << 4 | u[:, 3] << 6; ty = 1
        else:
            u = (q + 8).astype(np.uint8).reshape(-1, 2); d = u[:, 0] | u[:, 1] << 4; ty = 2
        T.append((t['name'], ty, n, k, t['group'] or k, d.astype(np.uint8).tobytes(), s))
    sm = H['small']; a = np.frombuffer(stream(sm['codec'], pay[sm['off']:sm['off'] + sm['len']]), np.float16).astype('<f4'); o = 0
    for name, sh in zip(sm['names'], sm['shapes']):
        n = int(np.prod(sh)) if sh else 1
        T.append((name, 0, sh[0] if sh else 1, n // (sh[0] if sh else 1), 0, a[o:o + n].tobytes(), b'')); o += n
    fb, win = mel_tables(cfg)
    T.append(('mel.fb', 0, 80, 257, 0, fb.astype('<f4').tobytes(), b'')); T.append(('mel.win', 0, 512, 1, 0, win.astype('<f4').tobytes(), b''))
    voc = b''
    for p, ty in pieces(spm):   # control pieces decode to nothing, unknown to '?'
        p = b'' if ty == 3 else b'?' if ty == 2 else p.replace('\u2581'.encode(), b' ')
        assert ty != 6, 'byte pieces are not supported'
        voc += p + b'\0'
    T.append(('vocab', 3, 1, len(voc), 0, voc, b''))
    pos, ent, out = 16 + 64 * len(T), b'', b''
    for name, ty, n, k, g, d, s in T:
        nm = name.replace('.weight', '').encode(); assert len(nm) < 36, name
        d += b'\0' * (-len(d) % 16); s += b'\0' * (-len(s) % 16)
        ent += struct.pack('<36s7I', nm, ty, n, k, g, pos, pos + len(d) if s else 0, len(d) + len(s))
        out += d + s; pos += len(d) + len(s)
    open(dst, 'wb').write(struct.pack('<4sIII', b'MSK1', len(T), pos, 0) + ent + out)
    print(f'{dst}: {len(T)} tensors, {pos} bytes')


if __name__ == '__main__':
    if len(sys.argv) != 4: sys.exit(__doc__)
    main(*sys.argv[1:])
