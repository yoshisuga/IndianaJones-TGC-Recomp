#!/usr/bin/env python3
"""Turn a peek-<n> folder (src/render/rn_nan.m, RT_RN_PEEK) into PNGs and a stats file.

usage: peek.py PEEK_DIR [OUT_DIR]

Each .f32 file holds float4 per pixel (integer images: the raw bits). For each image this writes
<name>-rgb.png (channels x, y, z, each stretched over its own finite range; HDR colour as v / (1 + v)) and <name>-w.png (the
fourth channel), NaN pixels magenta and infinities cyan, and one stats line per channel to stats.txt.
"""
import array, math, os, struct, sys, zlib


def png(path, w, h, rows):
    raw = b''.join(b'\0' + bytes(r) for r in rows)
    def chunk(t, d):
        c = t + d
        return struct.pack('>I', len(d)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else src
    os.makedirs(out, exist_ok=True)
    meta = {}
    for line in open(os.path.join(src, 'index.txt')):
        if line.startswith('#'):
            continue
        p = line.split()
        meta[p[0]] = {'w': int(p[12].split('x')[0]), 'h': int(p[12].split('x')[1]), 'cls': int(p[14]), 'line': line.strip()}
    stats = open(os.path.join(out, 'stats.txt'), 'w')
    for name in sorted(meta):
        m = meta[name]
        w, h, cls = m['w'], m['h'], m['cls']
        data = array.array('f' if cls != 2 else 'I')
        with open(os.path.join(src, name), 'rb') as f:
            data.frombytes(f.read())
        stats.write(m['line'] + '\n')
        nch = 1 if cls == 1 else 4
        rng = []
        for c in range(4):
            vals = data[c::4]
            fin = [v for v in vals if not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))]
            nan = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
            inf = sum(1 for v in vals if isinstance(v, float) and math.isinf(v))
            zero = sum(1 for v in fin if v == 0)
            lo, hi = (min(fin), max(fin)) if fin else (0, 0)
            mean = sum(fin) / len(fin) if fin else 0
            rng.append((lo, hi))
            if c < nch:
                stats.write(f'  ch{c}: min {lo:.6g} max {hi:.6g} mean {mean:.6g} zero {zero} nan {nan} inf {inf}\n')
        base = os.path.join(out, name[:-4])
        for which, chans in (('rgb', (0, 1, 2) if nch == 4 else (0, 0, 0)), ('w', (3, 3, 3))):
            if which == 'w' and nch == 1:
                continue
            rows = []
            for y in range(h):
                row = bytearray(w * 3)
                for x in range(w):
                    i = (y * w + x) * 4
                    for k, c in enumerate(chans):
                        v = data[i + c]
                        if cls != 2 and math.isnan(v):
                            row[x * 3:x * 3 + 3] = b'\xff\x00\xff'; break
                        if cls != 2 and math.isinf(v):
                            row[x * 3:x * 3 + 3] = b'\x00\xff\xff'; break
                        lo, hi = rng[c]
                        if cls == 0 and hi > 4 and lo >= 0:   # (HDR colour: v / (1 + v), so one bright pixel does not darken the rest)
                            row[x * 3 + k] = int(255 * v / (1 + v))
                        else:
                            row[x * 3 + k] = int(255 * (v - lo) / (hi - lo)) if hi > lo else 0
                rows.append(row)
            png(f'{base}-{which}.png', w, h, rows)
    stats.close()


if __name__ == '__main__':
    main()
