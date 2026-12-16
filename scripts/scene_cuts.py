"""Source-cut guard for every clip we cut from someone else's film (M244: one-frame flashes of the reviewer).

A review film cuts between shots (product, presenter, B-roll). If an excerpt's in or out point sits even one
frame across one of those cuts, the render shows a 1-2 frame flash of the other shot. Every builder must:
  1. find the source's own cuts (cuts()),
  2. keep each excerpt inside one source shot with a margin (safe_span()),
  3. scan the finished render for shots shorter than a few frames (short_shots(), FAIL if any).

CLI:
  python scripts/scene_cuts.py cuts  <video>                 -> cut times in seconds
  python scripts/scene_cuts.py span  <video> <in> <out>      -> the in/out kept inside one source shot
  python scripts/scene_cuts.py check <render> [--min 0.3]    -> exit 1 if any shot is shorter than --min s
"""
import argparse, functools, re, subprocess, sys

# FAIL code -> rule id in channels/face/docs/rules.yaml (checked both ways by scripts/test_rules.py).
FIX_CODES = {"flash": "FP-SHOT-LANDS"}

THRESH = 0.30   # ffmpeg scene score; product-film hard cuts score 0.4-1.0, caption swaps < 0.1
MARGIN = 0.12   # seconds kept clear of a source cut on each side (3 frames at 25 fps)


@functools.lru_cache(maxsize=None)
def cuts(video, thresh=THRESH):
    """Times (s) of hard cuts in a video, from ffmpeg's scene score on a small copy of each frame."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), "-an", "-vf",
                        f"scale=320:-2,select='gt(scene,{thresh})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True)
    return tuple(float(m) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr))


def safe_span(video, a, b, margin=MARGIN):
    """Clamp [a, b] to the source shot that holds most of it, `margin` s clear of its cuts.
    Returns (a2, b2, moved) where moved says whether the span had crossed a cut."""
    cs = cuts(str(video))
    edges = [0.0] + list(cs) + [float("inf")]
    best, best_len = (a, b), -1.0
    for lo, hi in zip(edges, edges[1:]):
        ov = min(b, hi) - max(a, lo)
        if ov > best_len:
            best_len = ov
            best = (max(a, lo + margin if lo > 0 else lo), min(b, hi - margin))
    moved = best[0] > a + 1e-6 or best[1] < b - 1e-6
    return best[0], best[1], moved


def short_shots(video, min_s=0.3, thresh=THRESH):
    """Shots in a render shorter than min_s, as (start, end) pairs. Any hit = a flash frame."""
    cs = cuts(str(video), thresh)
    return [(x, y) for x, y in zip(cs, cs[1:]) if y - x < min_s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cuts", "span", "check"])
    ap.add_argument("video")
    ap.add_argument("times", nargs="*", type=float)
    ap.add_argument("--min", type=float, default=0.3)
    o = ap.parse_args()
    if o.cmd == "cuts":
        print(" ".join(f"{t:.3f}" for t in cuts(o.video)))
    elif o.cmd == "span":
        a, b, moved = safe_span(o.video, *o.times)
        print(f"{a:.3f} {b:.3f}{'  (moved off a source cut)' if moved else ''}")
    else:
        bad = short_shots(o.video, o.min)
        for x, y in bad:
            print(f"FAIL flash: shot {x:.2f}-{y:.2f} s is {y - x:.2f} s")
        print("PASS no shot under %.2f s" % o.min if not bad else f"{len(bad)} flash shot(s)")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
