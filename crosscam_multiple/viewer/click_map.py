"""Click a floor point in any camera, see the same point in ALL the other cameras.

    python click_map.py --frames ../frames                  # <camera>.png / .jpg in that folder
    python click_map.py --videos path/to/videos --time 60   # <camera>.mp4 (or .avi/.mov/.mkv), same moment

File names must be the camera names of config.yaml (e.g. cash_counter.png).
Click anywhere (or hold the button and drag): a red dot marks your point, a cross the same floor point
in every camera that sees it; while dragging, every cross follows live.
The CLOSEST camera (largest local magnification of the pixel map; the clicked camera counts as x1.00, so
it wins when no other camera sees the point larger) gets a green box; press a to keep only its point.
Keys:  r = clear   a = all / closest only   s = save screenshot   q / Esc = quit
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosscam import CrossCam  # noqa: E402

RED, CYAN, WHITE, GREY, ORANGE = (40, 40, 230), (255, 220, 0), (255, 255, 255), (150, 150, 150), (0, 140, 255)
GREEN = (60, 220, 60)
PANEL_H, GAP = 40, 6
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def find(folder: Path, cam: str, exts):
    for e in exts:
        for f in (folder / f"{cam}{e}", folder / f"{cam}{e.upper()}"):
            if f.exists():
                return f
    return None


def load_frames(cams, frames_dir=None, videos_dir=None, t=0.0):
    out = {}
    for c in cams:
        if frames_dir:
            f = find(Path(frames_dir), c, IMAGE_EXT)
            im = cv2.imread(str(f), cv2.IMREAD_COLOR) if f else None
        else:
            f = find(Path(videos_dir), c, VIDEO_EXT)
            im = None
            if f:
                cap = cv2.VideoCapture(str(f))
                cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * t)
                ok, im = cap.read()
                cap.release()
                im = im if ok else None
        if im is None:
            print(f"warning: no frame for camera {c} (expected {c}.<ext> in the folder); skipped")
            continue
        out[c] = im
    if len(out) < 2:
        sys.exit("need frames for at least two cameras")
    return out


def screen_size():
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:  # noqa: BLE001
        return 1600, 900


class App:
    def __init__(self, cc: CrossCam, frames):
        self.cc = cc
        self.cams = list(frames)
        n = len(self.cams)
        w = max(f.shape[1] for f in frames.values())
        h = max(f.shape[0] for f in frames.values())
        sw, sh = screen_size()

        def scale(cols):
            rows = math.ceil(n / cols)
            return min(1.0, (0.98 * sw - GAP * cols) / (cols * w),
                       (0.90 * sh - 2 * PANEL_H - GAP * rows) / (rows * h))
        self.cols = max(range(1, n + 1), key=scale)      # grid that makes the camera views largest
        self.rows = math.ceil(n / self.cols)
        self.s = scale(self.cols)
        self.cw, self.ch = int(w * self.s), int(h * self.s)
        self.views = {c: cv2.resize(f, (int(f.shape[1] * self.s), int(f.shape[0] * self.s)),
                                    interpolation=cv2.INTER_AREA) for c, f in frames.items()}
        self.origin = {c: ((i % self.cols) * (self.cw + GAP), (i // self.cols) * (self.ch + GAP))
                       for i, c in enumerate(self.cams)}
        self.click = None            # (camera, (u, v)) original pixels
        self.results = {}            # camera -> (u, v, ok) or None (no homography)
        self.mag = {}                # camera -> magnification vs the clicked camera (seeing cameras only)
        self.closest = None          # camera that sees the clicked point largest (= nearest)
        self.show_all = True         # 'a' toggles: every mapped point vs only the closest ones
        self.drag = None             # camera being dragged in (left button held)
        self.name = "cross-camera mapping: " + ", ".join(self.cams)

    def cell(self, x, y):
        for c, (x0, y0) in self.origin.items():
            v = self.views[c]
            if x0 <= x < x0 + v.shape[1] and y0 <= y < y0 + v.shape[0]:
                return c, ((x - x0) / self.s, (y - y0) / self.s)
        return None, None

    def on_mouse(self, event, x, y, flags, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            c, p = self.cell(x, y)
            if c is None:
                return
            self.drag = c                        # press: start dragging in this camera
        elif event == cv2.EVENT_MOUSEMOVE and self.drag and (flags & cv2.EVENT_FLAG_LBUTTON):
            c = self.drag                        # drag: follow the mouse, kept inside the starting camera
            x0, y0 = self.origin[c]
            v = self.views[c]
            p = (min(max(x - x0, 0), v.shape[1] - 1) / self.s, min(max(y - y0, 0), v.shape[0] - 1) / self.s)
        else:
            if event == cv2.EVENT_LBUTTONUP:
                self.drag = None
            return
        self.update(c, p)

    def update(self, c, p):
        self.click = (c, p)
        self.results = {}
        for d in self.cams:
            if d == c:
                continue
            try:
                self.results[d] = self.cc.map_point(c, d, *p)
            except KeyError:
                self.results[d] = None           # no homography for this pair
        # rank the cameras that see the point (the clicked one included) by local magnification
        self.mag = {}                            # other cameras only: the clicked one never counts
        for d, r in self.results.items():
            if r is not None and r[2]:
                m = self.cc.magnification(c, d, *p)
                if np.isfinite(m) and m > 0:
                    self.mag[d] = m
        best = max(self.mag, key=self.mag.get) if self.mag else None
        # the clicked camera sees its own point at x1.00: if no other camera beats that, it is the closest
        self.closest = best if best is not None and self.mag[best] > 1.0 else c

    @staticmethod
    def text(img, t, org, col, size=0.6):
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, size, col, 1, cv2.LINE_AA)

    def draw(self):
        H = self.rows * (self.ch + GAP) + 2 * PANEL_H
        W = self.cols * (self.cw + GAP)
        canvas = np.zeros((H, W, 3), np.uint8)
        for c in self.cams:
            x0, y0 = self.origin[c]
            v = self.views[c]
            canvas[y0:y0 + v.shape[0], x0:x0 + v.shape[1]] = v
            self.text(canvas, c, (x0 + 10, y0 + 28), WHITE, 0.8)
        y_txt = self.rows * (self.ch + GAP) + 26
        info = "Click or drag a FLOOR point in any camera.   r = clear   s = save   q = quit"
        if self.click:
            c, p = self.click
            x0, y0 = self.origin[c]
            q = (int(round(x0 + p[0] * self.s)), int(round(y0 + p[1] * self.s)))
            cv2.circle(canvas, q, 7, RED, -1, cv2.LINE_AA)
            cv2.circle(canvas, q, 10, WHITE, 1, cv2.LINE_AA)
            self.text(canvas, f"clicked ({p[0]:.1f}, {p[1]:.1f})", (x0 + 10, y0 + 56), RED)
            if self.closest == c:                # no other camera sees the point larger than this one
                self.box(canvas, c)
                self.text(canvas, "CLOSEST (this camera)  x1.00", (x0 + 10, y0 + 84), GREEN)
            for d, r in self.results.items():
                dx, dy = self.origin[d]
                if r is not None and r[2] and d != self.closest and not self.show_all:
                    self.text(canvas, f"sees it, farther  x{self.mag.get(d, float('nan')):.2f}",
                              (dx + 10, dy + 56), GREY)
                    continue
                if d == self.closest:
                    self.box(canvas, d)
                    self.text(canvas, f"CLOSEST  x{self.mag[d]:.2f}", (dx + 10, dy + 84), GREEN)
                elif d in self.mag:
                    self.text(canvas, f"x{self.mag[d]:.2f}", (dx + 10, dy + 84), GREY)
                if r is None:
                    self.text(canvas, "no homography for this pair", (dx + 10, dy + 56), ORANGE)
                    continue
                u, v, ok = r
                if not ok:
                    self.text(canvas, f"outside this view ({u:.0f}, {v:.0f})", (dx + 10, dy + 56), ORANGE)
                    continue
                m = (int(round(dx + u * self.s)), int(round(dy + v * self.s)))
                col, k = (GREEN, 18) if d == self.closest else (CYAN, 13)
                for e in ((k, 0), (0, k)):
                    cv2.line(canvas, (m[0] - e[0], m[1] - e[1]), (m[0] + e[0], m[1] + e[1]), (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.line(canvas, (m[0] - e[0], m[1] - e[1]), (m[0] + e[0], m[1] + e[1]), col, 2, cv2.LINE_AA)
                self.text(canvas, f"mapped ({u:.1f}, {v:.1f})", (dx + 10, dy + 56), col)
            if self.closest == c:
                best = f"closest: {c} itself (the clicked camera)"
            else:
                u, v, _ = self.results[self.closest]
                best = f"closest: {self.closest} ({u:.1f}, {v:.1f})  x{self.mag[self.closest]:.2f}"
            rank = "  >  ".join(f"{d} x{m:.2f}" for d, m in
                                sorted({**self.mag, c: 1.0}.items(), key=lambda t: -t[1]))
            info = f"{c} ({p[0]:.1f}, {p[1]:.1f})  ->  {best}      ranking: {rank}"
        self.text(canvas, info, (10, y_txt), WHITE, 0.6)
        self.text(canvas, "red dot = your click   cyan cross = same floor point   green box = closest camera   "
                  "a = show all / only closest", (10, y_txt + 30), GREY, 0.55)
        return canvas

    def box(self, canvas, cam):
        x0, y0 = self.origin[cam]
        v = self.views[cam]
        cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + v.shape[1] - 2, y0 + v.shape[0] - 2), GREEN, 4)

    def run(self):
        cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.name, self.on_mouse)
        shot = 0
        while True:
            img = self.draw()
            cv2.imshow(self.name, img)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                self.click, self.results, self.mag, self.closest = None, {}, {}, None
            if key == ord("a"):
                self.show_all = not self.show_all
            if key == ord("s"):
                shot += 1
                path = f"click_map_{shot}.png"
                cv2.imwrite(path, img)
                print("saved", path)
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="folder with one image per camera, named <camera>.png/.jpg")
    src.add_argument("--videos", help="folder with one video per camera, named <camera>.mp4/...")
    ap.add_argument("--time", type=float, default=0.0, help="seconds into every video (with --videos)")
    ap.add_argument("--cameras", nargs="+", help="only these cameras (default: all in config.yaml)")
    a = ap.parse_args()
    cc = CrossCam.from_config(a.config)
    cams = a.cameras or cc.cameras
    App(cc, load_frames(cams, a.frames, a.videos, a.time)).run()


if __name__ == "__main__":
    main()
