"""Tests for scripts/depth_map.py: model input sizes, the cutout fill (no cliff at the silhouette), the percentile range,
and (when the model is cached) a shaded ball on a backdrop must come out nearer than the backdrop at the same size.
Run: python scripts/test_depth_map.py  -> ALL PASS or an AssertionError."""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_map as dm  # noqa: E402


def test_model_size_multiples_of_14():
    for w, h in [(1080, 1920), (3840, 2160), (2324, 2160), (500, 500)]:
        W, H = dm.model_size(w, h)
        assert W % 14 == 0 and H % 14 == 0 and min(W, H) == 518, (w, h, W, H)
        assert abs(W / H - w / h) < 0.03


def test_fill_out_has_no_cliff():
    h, w = 120, 160
    yy, xx = np.mgrid[:h, :w]
    a = (((xx - 80) ** 2 + (yy - 60) ** 2) < 40 ** 2).astype(np.float32)
    d = np.where(a > 0, 0.4 + 0.004 * xx, 0.0).astype(np.float32)
    f = dm.fill_out(d, a)
    assert np.allclose(f[a > 0], d[a > 0])                 # inside untouched
    ring = (((xx - 80) ** 2 + (yy - 60) ** 2) < 44 ** 2) & (a == 0)
    assert np.abs(f[ring] - 0.72).max() < 0.25, "outside the silhouette must continue the edge values, not drop to 0"
    assert f.min() > 0.3


def test_normalise_percentiles():
    d = np.linspace(0, 1, 10000).reshape(100, 100).astype(np.float32)
    d[0, 0] = 50                                            # one hot pixel must not squash the range
    n, (lo, hi) = dm.normalise(d)
    assert n.max() == 1 and n.min() == 0 and hi < 1.5 and np.median(n) > 0.4


def test_model_ball_is_near():
    if not dm.MODEL.exists():
        print("  (model not cached: skipped the model test)")
        return
    h, w = 480, 360
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.sqrt((xx - 180) ** 2 + (yy - 260) ** 2) / 110
    nz = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    shade = np.clip(0.25 + 0.75 * (nz * 0.8 + (-(xx - 180) / 110) * 0.2 + (-(yy - 260) / 110) * 0.3), 0, 1)
    floor = 0.55 + 0.25 * (yy / h)
    img = np.where(r < 1, shade, floor)[..., None] * np.array([200, 120, 90]) * (r < 1)[..., None] + \
        np.where(r < 1, 0, floor)[..., None] * np.array([220, 220, 225])
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "ball.png"), os.path.join(d, "ball_d.png")
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(src)
        dm.still(src, out, log=lambda *a: None)
        dep = np.asarray(Image.open(out), np.float32)
        assert dep.shape == (h, w)
        assert dep[260, 180] > dep[20, 20] + 20, (dep[260, 180], dep[20, 20])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
