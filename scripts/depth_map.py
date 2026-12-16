"""Local monocular relative-depth estimation using Depth Anything V2 Small (ONNX).
Generate aligned grayscale depth maps from stills or frame sequences. Percentile
normalization, alpha-aware fill and temporal smoothing prepare depth maps for
2.5D motion graphics. Model files are excluded; DEPTH_MODEL can point to a local model.
"""
import argparse
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("DEPTH_MODEL") or ROOT / "assets" / "models" / "depth-anything-v2-small" / "model.onnx")
URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def fetch_model(log=print):
    if MODEL.exists() and MODEL.stat().st_size > 50_000_000:
        return MODEL
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading Depth Anything V2 Small (~99 MB) to {MODEL}")
    tmp = MODEL.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    tmp.replace(MODEL)
    return MODEL


def model_size(w, h, res=518):
    """Model input (W, H): the short side = res, the long side keeps the aspect, both multiples of 14 (ViT patches)."""
    s = res / min(w, h)
    r14 = lambda v: max(14, int(round(v / 14)) * 14)
    return r14(w * s), r14(h * s)


def fill_out(d, a):
    """Push-pull fill: values where a > 0.5 stay, the rest take a smooth blend of the nearest valid values. Used for a
    cutout, so the relief doesn't fall off a cliff at the product's silhouette (the mesh would smear the edge pixels)."""
    m = (a > 0.5).astype(np.float32)
    if m.all() or not m.any():
        return d
    levels, cur_d, cur_m = [], d * m, m
    while min(cur_d.shape) > 4:
        levels.append((cur_d, cur_m))
        h, w = cur_d.shape
        h2, w2 = h // 2 * 2, w // 2 * 2
        sd = cur_d[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).sum((1, 3))
        sm = cur_m[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).sum((1, 3))
        cur_d, cur_m = sd, sm
    est = np.where(cur_m > 0, cur_d / np.maximum(cur_m, 1e-6), (cur_d.sum() / max(cur_m.sum(), 1e-6)))
    for ld, lm in reversed(levels):
        h, w = ld.shape
        up = np.asarray(Image.fromarray(est.astype(np.float32)).resize((w, h), Image.BILINEAR))
        own = np.where(lm > 0, ld / np.maximum(lm, 1e-6), up)
        wgt = np.clip(lm, 0, 1)
        est = own * wgt + up * (1 - wgt)
    return np.where(m > 0, d, est).astype(np.float32)


def normalise(d, valid=None, lo_hi=None):
    """Map relative depth to 0..1 with the 2nd and 98th percentiles (of the valid pixels), so one hot pixel can't squash
    the whole range. Returns (map, (lo, hi))."""
    v = d[valid] if valid is not None and valid.any() else d.ravel()
    lo, hi = lo_hi or (float(np.percentile(v, 2)), float(np.percentile(v, 98)))
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32), (lo, hi)


class Depth:
    def __init__(self, res=518, log=print):
        import onnxruntime as ort
        provs = [p for p in ("CUDAExecutionProvider",) if p in ort.get_available_providers()]
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        self.s = ort.InferenceSession(str(fetch_model(log)), so, providers=provs + ["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name
        self.res = res

    def raw(self, rgb):
        """rgb uint8 (h, w, 3) -> relative inverse depth (h, w) float32 at the source size (bigger = nearer)."""
        h, w = rgb.shape[:2]
        W, H = model_size(w, h, self.res)
        x = np.asarray(Image.fromarray(rgb).resize((W, H), Image.BICUBIC), np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        d = self.s.run(None, {self.name: x})[0][0].astype(np.float32)
        return np.asarray(Image.fromarray(d).resize((w, h), Image.BICUBIC), np.float32)


def to_png(d, path, blur=1.5):
    im = Image.fromarray((np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8), "L")
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    im.save(path)


def still(src, out, res=518, blur=1.5, log=print):
    im = Image.open(src)
    alpha = np.asarray(im.getchannel("A"), np.float32) / 255.0 if "A" in im.getbands() else None
    rgb = np.asarray(im.convert("RGB"))
    t = time.time()
    d = Depth(res, log).raw(rgb)
    if alpha is not None:   # erode the silhouette a little: its rim pixels carry background depth (dark specks)
        k = max(2, round(min(alpha.shape) * 0.004))
        alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * k + 1)), np.float32) / 255
    valid = alpha > 0.5 if alpha is not None else None
    d, _ = normalise(d, valid)
    if alpha is not None:
        d = fill_out(d, alpha)
    to_png(d, out, blur)
    log(f"{out}: {rgb.shape[1]}x{rgb.shape[0]}, {time.time() - t:.1f} s")


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    num, den = out[2].split("/")
    return int(out[0]), int(out[1]), float(num) / float(den)


def video_frames(video, start=0.0, dur=None):
    w, h, fps = probe(video)
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video)] + (["-t", str(dur)] if dur else []) + \
          ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    i = 0
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        i += 1
        yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def pattern_frames(pat):
    m = re.search(r"%0(\d)d", pat)
    if not m:
        raise SystemExit(f"frame pattern needs %0Nd: {pat}")
    rx = re.compile("^" + re.escape(Path(pat).name).replace(re.escape(m.group(0)), r"(\d{%s})" % m.group(1)) + "$")
    folder = Path(pat).parent
    for f in sorted(folder.iterdir()):
        mm = rx.match(f.name)
        if mm:
            yield int(mm.group(1)), np.asarray(Image.open(f).convert("RGB"))


def sequence(frames, outdir, res=518, smooth=0.5, blur=1.5, log=print):
    """Frames -> outdir/d%04d.png. The range comes from the first frame and then follows slowly (so the relief doesn't
    breathe), and each map keeps `smooth` of the previous one (no flicker)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    net, prev, rng, n, t0 = None, None, None, 0, time.time()
    for i, rgb in frames:
        out = outdir / f"d{i:04d}.png"
        net = net or Depth(res, log)
        raw = net.raw(rgb)
        lo, hi = float(np.percentile(raw, 2)), float(np.percentile(raw, 98))
        rng = (lo, hi) if rng is None else (rng[0] * 0.9 + lo * 0.1, rng[1] * 0.9 + hi * 0.1)
        d, _ = normalise(raw, lo_hi=rng)
        if prev is not None and smooth > 0:
            d = prev * smooth + d * (1 - smooth)
        prev = d
        to_png(d, out, blur)
        n += 1
        if n % 10 == 0:
            log(f"{n} frames, {(time.time() - t0) / n:.2f} s each")
    log(f"{outdir}: {n} depth frames in {time.time() - t0:.0f} s")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--smooth", type=float, default=0.5)
    ap.add_argument("--blur", type=float, default=1.5)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=None)
    a = ap.parse_args(argv)
    if a.res % 14:
        raise SystemExit("--res must be a multiple of 14")
    if "%0" in a.src:
        return sequence(pattern_frames(a.src), a.out, a.res, a.smooth, a.blur)
    if Path(a.src).suffix.lower() in VIDEO:
        return sequence(video_frames(a.src, a.start, a.dur), a.out, a.res, a.smooth, a.blur)
    return still(a.src, a.out, a.res, a.blur)


if __name__ == "__main__":
    main()
