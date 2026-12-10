# The After Effects plugin at 8 / 16 bits vs fd_cli on the same picture quantised the same way (After Effects:
# 0..255, 0..32768): at most one step apart. python ae_quant_check.py <fd_cli> <ae_host_test> <plugin> <tests/data>
import json, os, subprocess, sys, tempfile
import numpy as np
cli, host, aex, data = sys.argv[1:5]
cfg = json.load(open(os.path.join(data, 'settings.json')))
ref = cfg['ref']
env = dict(os.environ, FLOMFY_DENOISE_CPU='1')
worst = {}
with tempfile.TemporaryDirectory() as t:
    for bpc, q in ((16, 32768.0), (8, 255.0)):
        raw = np.fromfile(os.path.join(data, 'mini.raw'), np.float32)
        hdr, px = raw[:3].view(np.int32), raw[3:]
        qpx = (np.round(np.clip(px, 0, 1) * q) / q).astype(np.float32)
        clip = os.path.join(t, 'q.raw')
        with open(clip, 'wb') as f:
            f.write(hdr.tobytes()); f.write(qpx.tobytes())
        for i, s in enumerate(cfg['settings']):
            fr, am, ch, tol, sh, de, sp, sz, ha = map(str, s)
            a, b = os.path.join(t, 'a.raw'), os.path.join(t, 'b.raw')
            subprocess.run([cli, clip, a, str(ref), fr, am, ch, tol, sh, '0', de, sp, sz, ha], env=env, check=True,
                           capture_output=True)
            subprocess.run([host, aex, clip, b, str(ref), str(bpc), fr, am, ch, tol, sh, de, sp, sz, ha], env=env,
                           check=True, capture_output=True)
            want = np.round(np.clip(np.fromfile(a, np.float32), 0, 1) * q) / q  # as the plugin stores it
            got = np.fromfile(b, np.float32)
            d = np.abs(got - want)
            steps = d.max() * q
            worst[bpc] = max(worst.get(bpc, 0), steps)
            print('%2d bit setting %d: max diff %.1f steps, %.4f%% pixels off' % (bpc, i, steps, 100 * (d > 0.5 / q).mean()))
ok = all(v <= 1.0 + 1e-3 for v in worst.values())
print('PASS' if ok else 'FAIL', worst)
sys.exit(0 if ok else 1)
