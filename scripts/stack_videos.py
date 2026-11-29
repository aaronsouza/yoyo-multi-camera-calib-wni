"""Show the three camera videos together in one 2x2 picture, to line up their clocks by eye.

Each video can be shifted with --skip CAMERA=SECONDS (seconds cut from the start of that video).
Example: if the files start at 12:30:57, 12:30:58 and 12:30:59, cut 2 s and 1 s from the first two:

    python scripts/stack_videos.py --skip cash=2 display=1 main=0            # watch, adjust live
    python scripts/stack_videos.py --skip cash=2 display=1 --save out/stacked.mp4 --duration 60

Live keys:  space pause/play   1/2/3 pick a camera   a/d shift it by -/+1 frame   A/D by -/+1 s
            j/l jump -/+10 s   p print the current shifts   q quit
The fourth tile prints each camera's shift and the time in each file, so you can read the
burned-in clocks side by side.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = {"cash": "Cash_Counter_20260412_full_part015.mp4",
          "display": "Display_View_20260412_full_part015.mp4",
          "main": "Main_Entry_20260412_full_part015.mp4"}
TILE = (960, 540)


def parse_skip(items):
    out = {k: 0.0 for k in VIDEOS}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in out:
            sys.exit(f"unknown camera {k!r}; use one of {', '.join(VIDEOS)}")
        out[k] = float(v)
    return out


class Cam:
    def __init__(self, name, path):
        self.name, self.cap = name, cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            sys.exit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos, self.last = -1, None

    def frame(self, i):
        """Frame i of this file (black outside the file); reads forward without seeking when it can."""
        if i < 0 or i >= self.n:
            return np.zeros((TILE[1], TILE[0], 3), np.uint8)
        if i != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.cap.read()
        self.pos = i if ok else -1
        if ok:
            self.last = cv2.resize(img, TILE, interpolation=cv2.INTER_AREA)
        return self.last if self.last is not None else np.zeros((TILE[1], TILE[0], 3), np.uint8)


def label(img, text, y=40, scale=1.0):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def compose(cams, skip_f, t, sel):
    tiles = []
    for k, c in cams.items():
        img = c.frame(t + skip_f[k]).copy()
        label(img, f"{k}  shift {skip_f[k] / c.fps:+.2f} s" + ("  <" if k == sel else ""), TILE[1] - 15)
        tiles.append(img)
    info = np.full((TILE[1], TILE[0], 3), 30, np.uint8)
    fps = next(iter(cams.values())).fps
    label(info, f"common time {t / fps:7.2f} s", 50)
    for j, (k, c) in enumerate(cams.items()):
        label(info, f"{k:8s} file time {(t + skip_f[k]) / c.fps:7.2f} s", 110 + 50 * j, 0.9)
    label(info, "space pause  1/2/3 pick  a/d frame  A/D sec", 420, 0.7)
    label(info, "j/l 10 s  p print  q quit", 460, 0.7)
    return np.vstack([np.hstack(tiles[:2]), np.hstack([tiles[2], info])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=ROOT / "videos", type=Path)
    ap.add_argument("--skip", nargs="*", metavar="CAMERA=SECONDS")
    ap.add_argument("--start", type=float, default=0.0, help="common start time, s")
    ap.add_argument("--duration", type=float, default=None, help="seconds to show/save (default: all)")
    ap.add_argument("--save", type=Path, help="write an .mp4 instead of showing a window")
    a = ap.parse_args()

    cams = {k: Cam(k, a.videos / f) for k, f in VIDEOS.items()}
    fps = next(iter(cams.values())).fps
    skip_f = {k: int(round(s * fps)) for k, s in parse_skip(a.skip).items()}
    t = int(round(a.start * fps))
    end = min(c.n - skip_f[k] for k, c in cams.items())
    if a.duration:
        end = min(end, t + int(round(a.duration * fps)))

    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(a.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * TILE[0], 2 * TILE[1]))
        for i in range(t, end):
            w.write(compose(cams, skip_f, i, None))
            if (i - t) % (10 * int(fps)) == 0:
                print(f"\r{(i - t) / fps:.0f} / {(end - t) / fps:.0f} s", end="", flush=True)
        w.release()
        print(f"\nsaved {a.save}")
        return

    sel, paused, names = "cash", False, list(cams)
    cv2.namedWindow("cameras", cv2.WINDOW_NORMAL)
    while t < end:
        cv2.imshow("cameras", compose(cams, skip_f, t, sel))
        k = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
        step = {ord("a"): -1, ord("d"): 1, ord("A"): -int(fps), ord("D"): int(fps)}
        if k == ord("q") or cv2.getWindowProperty("cameras", cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k == ord(" "):
            paused = not paused
        elif k in (ord("1"), ord("2"), ord("3")):
            sel = names[k - ord("1")]
        elif k in step:
            skip_f[sel] += step[k]
        elif k in (ord("j"), ord("l")):
            t = max(0, t + (-1 if k == ord("j") else 1) * 10 * int(fps))
        elif k == ord("p"):
            print("--skip " + " ".join(f"{n}={skip_f[n] / fps:.2f}" for n in names))
        if not paused:
            t += 1
    print("final: --skip " + " ".join(f"{n}={skip_f[n] / fps:.2f}" for n in names))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
