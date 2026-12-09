# EXR frames from make_plate.py -> tests/data/mini.raw (the plate) and mini_hard.raw (0.02 lower, so the blacks
# go negative, and 8 NaN / +inf / -inf pixels a frame). Needs OpenImageIO and numpy.
#   python3 tests/synth/to_raw.py <dir with plate.####.exr>
import glob
import os
import sys

import numpy as np
import OpenImageIO as oiio

data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
fs = sorted(glob.glob(os.path.join(sys.argv[1], 'plate.*.exr')))
img = np.stack([oiio.ImageBuf(f).get_pixels(oiio.FLOAT)[..., :3] for f in fs]).astype(np.float32)
n, h, w, _ = img.shape


def save(name, a):
    with open(os.path.join(data, name), 'wb') as f:
        f.write(np.array([n, h, w], np.int32).tobytes())
        f.write(np.ascontiguousarray(a, np.float32).tobytes())


save('mini.raw', img)
hard = img - 0.02
rng = np.random.default_rng(0)
for i in range(n):
    ys, xs, cs = rng.integers(0, h, 8), rng.integers(0, w, 8), rng.integers(0, 3, 8)
    hard[i, ys, xs, cs] = np.array([np.nan, np.inf, -np.inf, np.nan, np.inf, -np.inf, np.nan, np.nan], np.float32)
save('mini_hard.raw', hard)
print('%d frames %dx%d, range %.3f..%.3f' % (n, w, h, img.min(), img.max()))
