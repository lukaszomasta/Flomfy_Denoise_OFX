"""Compare the plugin's test driver (fd_cli) with the Python node it was ported from (FlomfyComp Denoise).

    python tools/parity.py <Flomfy_Compositing_Pack folder> "<plate frames glob>" [--device cuda] [--full]
        [--cli build/fd_cli]

Reads the plate (any format OpenImageIO reads; at least 15 frames: frame 7 is denoised), writes clip.raw in
the current folder, and prints the largest and mean difference between the two for a set of settings. Without
--full a 1344 x 768 crop is used. Needs numpy, torch and OpenImageIO.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import OpenImageIO as oiio
import torch

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("pack", help="the Flomfy_Compositing_Pack folder")
ap.add_argument("plate", help='glob of the plate frames, e.g. "plate.*.exr"')
ap.add_argument("--device", default="cpu", help="torch device for the Python node (default cpu)")
ap.add_argument("--full", action="store_true", help="whole frames, not the crop")
ap.add_argument("--cli", default=os.path.join(os.path.dirname(__file__), "..", "build", "fd_cli"),
                help="the test driver (default build/fd_cli)")
a = ap.parse_args()

sys.path.insert(0, os.path.abspath(a.pack))
from flomfy_comp import denoise as D  # noqa: E402

D._device = lambda: torch.device(a.device)
fs = sorted(glob.glob(a.plate))
if len(fs) < 15:
    sys.exit(f"{len(fs)} frames match {a.plate!r}: need at least 15")
rd = lambda f: oiio.ImageBuf(f).get_pixels(oiio.FLOAT)[..., :3].astype(np.float32)  # noqa: E731
img = np.stack([rd(f) for f in fs])
if not a.full:
    img = np.ascontiguousarray(img[:, 700:1468, 1000:2344])
n, h, w, _ = img.shape
with open("clip.raw", "wb") as f:
    f.write(np.array([n, h, w], np.int32).tobytes())
    f.write(img.tobytes())
for args in [(7, 0.1, 1.5, 1.0, 0.0, 0, 0, 1, .1), (7, 1.0, 1.5, 1.0, 0.5, 0, 0, 1, .1), (0, 1.0, 1.5, 1.0, 0.0, 0, 0, 1, .1),
             (7, 1.0, 1.5, 1.0, 0.0, 1, 0, 1, .1), (7, 1.0, 1.5, 1.0, 0.0, 0, 1, 1, .1), (7, 0.0, 1.5, 1.0, 0.0, .5, .8, 2.5, 0),
             (0, 1.0, 1.5, 1.0, 0.0, 1, .5, 1, .1)]:
    fr, am, ch, tol, sh, de, sp, sz, ha = args
    t = time.time()
    py = D.denoise_frames(torch.from_numpy(img), fr, am, ch, tol, sh, only=7, detail=de, sharpen=sp,
                          sharpen_size=sz, halo=ha)[0].numpy()
    tp = time.time() - t
    r = subprocess.run([a.cli, "clip.raw", "out.raw", "7", str(fr), str(am), str(ch), str(tol), str(sh), "0",
                        str(de), str(sp), str(sz), str(ha)], capture_output=True, text=True)
    cc = np.fromfile("out.raw", np.float32).reshape(h, w, 3)
    d = np.abs(cc - py)
    src = img[7]
    print(args, "py %.2fs" % tp, r.stderr.strip(),
          "| max diff %.2e  mean diff %.2e  | removed rms py %.2e cpp %.2e"
          % (d.max(), d.mean(), np.sqrt(((py - src) ** 2).mean()), np.sqrt(((cc - src) ** 2).mean())))
