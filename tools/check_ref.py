#!/usr/bin/env python3
"""Check a build against the reference outputs in tests/data (made on Linux by the CPU path).

    python3 tools/check_ref.py [--exe build/fd_cli] [--cpu] [--tol 2e-5]
    python3 tools/check_ref.py --make     # (re)write the references: Linux, CPU path, only when the algorithm changes
    python3 tools/check_ref.py --ae <FlomfyDenoise.aex | .plugin/Contents/MacOS/FlomfyDenoise> --host <ae_host_test>
                               [--bpc 32|16|8]   # the After Effects plugin, run by a stand-in for After Effects

The GPU path (CUDA or Metal) runs unless --cpu (FLOMFY_DENOISE_CPU=1). Every clip x setting must stay within
--tol of the reference: 1e-5 is what separates CUDA from the CPU on Linux; other compilers / GPUs land near.
Needs numpy only.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'tests', 'data')


def run(exe, clip, ref, s, cpu, out, ae=None):
    frames, amount, chroma, tol, shadow, detail, sharpen, size, halo = s
    env = dict(os.environ, FLOMFY_DENOISE_CPU='1' if cpu else '0')
    if ae:  # (plugin, bpc): exe is the stand-in host
        args = [exe, ae[0], clip, out, str(ref), str(ae[1])]
    else:
        args = [exe, clip, out, str(ref)]
    args += [str(frames), str(amount), str(chroma), str(tol), str(shadow)] + ([] if ae else ['0'])
    args += [str(detail), str(sharpen), str(size), str(halo)]
    r = subprocess.run(args, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit('fd_cli failed: %s\n%s' % (' '.join(args), r.stderr))
    return np.fromfile(out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build', 'fd_cli' + ('.exe' if os.name == 'nt' else '')))
    ap.add_argument('--cpu', action='store_true', help='force the CPU path')
    ap.add_argument('--tol', type=float, default=2e-5)
    ap.add_argument('--make', action='store_true', help='write the reference outputs (CPU path)')
    ap.add_argument('--ae', help='the After Effects plugin (run by --host)')
    ap.add_argument('--host', help='ae_host_test')
    ap.add_argument('--bpc', type=int, default=32, help='bits a channel handed to the After Effects plugin')
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(DATA, 'settings.json')))
    worst = 0.0
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'out.raw')
        for clip in cfg['clips']:
            for i, s in enumerate(cfg['settings']):
                ref_file = os.path.join(DATA, 'ref_%s_%d.raw' % (clip.split('.')[0], i))
                ae = (a.ae, a.bpc) if a.ae else None
                got = run(a.host if ae else a.exe, os.path.join(DATA, clip), cfg['ref'], s, a.cpu or a.make, out, ae)
                if a.make:
                    got.tofile(ref_file)
                    continue
                want = np.fromfile(ref_file, np.float32)
                ok_px = np.isfinite(got)
                if ae:  # the plugins mix the result over the plate: a NaN / inf pixel of the plate stays one
                    raw = np.fromfile(os.path.join(DATA, clip), np.float32)[3:].reshape(-1, want.size)[cfg['ref']]
                    ok_px |= ~np.isfinite(raw)
                finite = bool(ok_px.all())
                sel = np.isfinite(got)
                d = float(np.abs(got[sel] - want[sel]).max()) if finite else float('inf')
                worst = max(worst, d)
                ok = finite and d <= a.tol
                bad += not ok
                print('%-4s %-14s setting %d %s  max diff %.2e' % ('ok' if ok else 'FAIL', clip, i, s, d))
    if a.make:
        print('references written to', DATA)
        return 0
    print('%s: worst %.2e (tolerance %.0e)' % ('PASS' if not bad else 'FAIL', worst, a.tol))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
