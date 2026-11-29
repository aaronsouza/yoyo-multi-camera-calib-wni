"""Cross-camera point test: one click in Main Entry -> the same floor point in Display View.

    python scripts/point_test.py [--config config.yaml] [--a main_entry] [--b display_view]

Click a floor point in the LEFT view (Main Entry).  At once:

* cyan cross  (right) = PAIRWISE prediction: the Main Entry -> Display View homography from
  out/joint.json (pairs.<pair>.H_a_to_b, undistorted px; lens from out/maps.json);
* yellow ring (right) = JOINT prediction: Main Entry's floor map, then Display View's inverse
  floor map (out/maps.json), with its 95 % pixel ellipse from the Monte-Carlo maps (out/mc_maps.npz);
* the floor (X, Y) of your click (Main Entry's map) and of the pairwise prediction
  (Display View's map), and how far apart the two predictions are.

Optional check: then click where the point REALLY is in Display View; the true error of both
predictions is shown.  Nothing is recomputed; calibration files are only read.  Every click
is appended to out/diagnostics/point_tests.jsonl.

Keys: r reset   s save screenshot   q / Esc quit
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groundmap.geometry import CHI2_2DOF_95, apply_homography_w, as_points  # noqa: E402
from groundmap.io_utils import Paths, load_config, load_json  # noqa: E402
from groundmap.mapping import GroundMapper  # noqa: E402

RED, GREEN, YELLOW, CYAN, WHITE, GREY = ((40, 40, 230), (60, 200, 60), (0, 220, 255), (255, 220, 0),
                                         (255, 255, 255), (150, 150, 150))
K95 = float(np.sqrt(CHI2_2DOF_95))


def pair_homography(joint, a, b):
    """Pairwise H (undistorted px of a -> undistorted px of b) from out/joint.json, or (None, None)."""
    for p in (joint or {}).get("pairs", {}).values():
        H = p.get("H_a_to_b")
        if H is None:
            continue
        H = np.array(H, float)
        if (p["cam_a"], p["cam_b"]) == (a, b):
            return H, p
        if (p["cam_a"], p["cam_b"]) == (b, a):
            return np.linalg.inv(H), p
    return None, None


def _in_frame(p, size):
    return bool(np.isfinite(p).all() and 0 <= p[0] < size[0] and 0 <= p[1] < size[1])


def predict(gm: GroundMapper, Hab, a, b, uv_a, sigma_px=1.5):
    """One click in a (distorted px) -> floor point and predicted pixel in b. Pure computation."""
    ma, mb = gm.models[a], gm.models[b]
    pa = gm.image_to_ground(a, *uv_a, sigma_px=sigma_px)
    u = gm.units.split()[0]
    r = {"a": a, "b": b, "units": u, "uv_a": [float(v) for v in uv_a],
         "floor_a": [pa.x, pa.y], "floor_a_95": list(pa.ellipse_95),
         "inside_clicked_area_a": pa.inside_control_hull,
         "map_uncertainty_included": pa.map_uncertainty_included}

    # joint: a's floor map, then b's inverse floor map
    tj = gm.ground_to_image(b, pa.x, pa.y)
    r["joint_pred_b"] = [tj.u, tj.v]
    r["joint_visible_b"] = tj.visible
    r["joint_pred_b_95px"] = [K95 * tj.ellipse_1sigma[0], K95 * tj.ellipse_1sigma[1], tj.ellipse_1sigma[2]] \
        if np.any(tj.cov) else None

    # pairwise: a -> b homography on undistorted px
    if Hab is not None:
        qu, w = apply_homography_w(Hab, ma.undistort_points(as_points(uv_a)))
        q = mb.distort_points(qu)[0]
        r["pair_pred_b"] = q.tolist()
        r["pair_visible_b"] = _in_frame(q, mb.image_size) and bool(np.isfinite(qu).all())
        pb = gm.image_to_ground(b, *q, sigma_px=sigma_px)
        r["floor_pair_b"] = [pb.x, pb.y]
        r["floor_pair_b_95"] = list(pb.ellipse_95)
        r["inside_clicked_area_b"] = pb.inside_control_hull
        r["pair_vs_joint_px"] = float(np.hypot(q[0] - tj.u, q[1] - tj.v))
        r["pair_vs_joint_floor"] = float(np.hypot(pa.x - pb.x, pa.y - pb.y))
    return r


def check(gm: GroundMapper, r, uv_b, sigma_px=1.5):
    """Add the true error once the user has clicked the real point in b."""
    pb = gm.image_to_ground(r["b"], *uv_b, sigma_px=sigma_px)
    r = dict(r, uv_b=[float(v) for v in uv_b], floor_b=[pb.x, pb.y], floor_b_95=list(pb.ellipse_95))
    d = np.array(r["floor_a"]) - r["floor_b"]
    cov = gm.image_to_ground(r["a"], *r["uv_a"], sigma_px=sigma_px).cov + pb.cov
    m2 = float(d @ np.linalg.solve(cov, d)) if np.linalg.det(cov) > 0 else float("inf")
    r.update(true_floor_gap=float(np.linalg.norm(d)), mahalanobis2=m2, consistent_95=bool(m2 <= CHI2_2DOF_95),
             joint_err_px=float(np.hypot(*(np.array(r["joint_pred_b"]) - uv_b))))
    if "pair_pred_b" in r:
        r["pair_err_px"] = float(np.hypot(*(np.array(r["pair_pred_b"]) - uv_b)))
    return r


def fmt(p):
    return f"({p[0]:.1f}, {p[1]:.1f})"


def screen_size():
    """Usable screen size in real pixels (Windows: ignore display scaling), else a safe default."""
    try:
        import ctypes
        u = ctypes.windll.user32
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:  # noqa: BLE001
        return 1600, 900


def fit_scale(img_w, img_h, panel_h):
    """Largest view scale (<= 0.5) so both views + the panel fit on the screen."""
    sw, sh = screen_size()
    return max(0.2, min(0.5, 0.8 * sw / (2 * img_w), (0.8 * sh - panel_h) / img_h))


class App:
    def __init__(self, cfg, a, b, scale):
        self.a, self.b, self.s = a, b, scale
        paths = Paths(cfg)
        self.gm = GroundMapper(cfg["out_dir"])
        self.H, self.pinfo = pair_homography(load_json(paths.joint), a, b)
        if self.H is None:
            print(f"WARNING: no pairwise homography {a} <-> {b} in {paths.joint}; only the joint prediction is shown")
        self.img = {c: cv2.imread(str(paths.frame(c))) for c in (a, b)}
        for c, im in self.img.items():
            if im is None:
                sys.exit(f"cannot read frame {paths.frame(c)}")
        self.panel_h = 250
        ih, iw = self.img[a].shape[:2]
        if scale is None:
            scale = fit_scale(iw, ih, self.panel_h)
        self.s = scale
        self.w, self.h = int(iw * scale), int(ih * scale)
        self.log = paths.out / "diagnostics" / "point_tests.jsonl"
        self.shots = paths.out / "diagnostics" / "point_tests"
        self.r = None
        self.mouse = None
        self.msg = f"Click a floor point in {a} (left)"

    # ---- coordinates
    def to_full(self, x, y):
        if y >= self.h:
            return None, None
        side = 0 if x < self.w else 1
        return side, ((x - side * self.w) / self.s, y / self.s)

    def to_canvas(self, side, uv):
        return int(round(uv[0] * self.s + side * self.w)), int(round(uv[1] * self.s))

    # ---- events
    def on_mouse(self, ev, x, y, flags, _):
        self.mouse = (x, y)
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        side, uv = self.to_full(x, y)
        if side is None:
            return
        if side == 0:
            self.r = predict(self.gm, self.H, self.a, self.b, uv)
            self.msg = (f"Predicted in {self.b}.  Optional: click the real spot in {self.b} to measure the error,"
                        f" or click {self.a} again")
            self.report(self.r)
        elif self.r is not None:
            self.r = check(self.gm, {k: v for k, v in self.r.items()}, uv)
            self.msg = f"Checked.  Click {self.a} again for a new point"
            self.report(self.r)
        else:
            self.msg = f"Click in {self.a} (left) first"

    def report(self, r):
        u = r["units"]
        print("\n" + "=" * 72)
        print(f"{self.a} click px {fmt(r['uv_a'])} -> floor ({r['floor_a'][0]:.3f}, {r['floor_a'][1]:.3f}) {u}"
              f"  95% radius {r['floor_a_95'][0]:.3f}"
              + ("" if r["inside_clicked_area_a"] else "   [outside clicked area: extrapolation]"))
        if "pair_pred_b" in r:
            print(f"pairwise  -> {self.b} px {fmt(r['pair_pred_b'])}"
                  + ("" if r["pair_visible_b"] else "   [NOT visible in this view]")
                  + f"  floor ({r['floor_pair_b'][0]:.3f}, {r['floor_pair_b'][1]:.3f}) {u}"
                  + ("" if r["inside_clicked_area_b"] else "   [outside clicked area]"))
        e = r["joint_pred_b_95px"]
        print(f"joint     -> {self.b} px {fmt(r['joint_pred_b'])}"
              + ("" if r["joint_visible_b"] else "   [NOT visible in this view]")
              + (f"  95% ellipse {e[0]:.1f} x {e[1]:.1f} px" if e else "  (no Monte-Carlo maps: no px uncertainty)"))
        if "pair_vs_joint_px" in r:
            print(f"pairwise vs joint: {r['pair_vs_joint_px']:.1f} px apart, {r['pair_vs_joint_floor']:.3f} {u} on the floor"
                  f"   (pairwise H has no uncertainty: fitted exactly on {self.pinfo['n_matches']} matches)")
        if "uv_b" in r:
            print(f"your {self.b} click px {fmt(r['uv_b'])} -> floor ({r['floor_b'][0]:.3f}, {r['floor_b'][1]:.3f})")
            print(f"TRUE ERROR: pairwise {r.get('pair_err_px', float('nan')):.1f} px, joint {r['joint_err_px']:.1f} px, "
                  f"floor gap {r['true_floor_gap']:.3f} {u} -> "
                  + ("CONSISTENT (within 95%)" if r["consistent_95"] else "NOT CONSISTENT (beyond 95%)"))
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(r, time=datetime.now().isoformat(timespec="seconds"))) + "\n")

    # ---- drawing
    def draw(self):
        top = np.hstack([cv2.resize(self.img[c], (self.w, self.h), interpolation=cv2.INTER_AREA)
                         for c in (self.a, self.b)])
        cv2.line(top, (self.w, 0), (self.w, self.h), WHITE, 2)
        for i, c in enumerate((self.a, self.b)):
            cv2.putText(top, c, (10 + i * self.w, self.h - 12), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(top, c, (10 + i * self.w, self.h - 12), 0, 0.7, WHITE, 2, cv2.LINE_AA)
        r = self.r
        if r:
            pa = self.to_canvas(0, r["uv_a"])
            cv2.circle(top, pa, 8, WHITE, 3)
            cv2.circle(top, pa, 6, RED, -1)
            ends = []
            if r["joint_visible_b"]:
                q = self.to_canvas(1, r["joint_pred_b"])
                e = r["joint_pred_b_95px"]
                if e:
                    cv2.ellipse(top, q, (max(1, int(e[0] * self.s)), max(1, int(e[1] * self.s))), e[2], 0, 360,
                                YELLOW, 1, cv2.LINE_AA)
                cv2.circle(top, q, 11, YELLOW, 2, cv2.LINE_AA)
                ends.append(q)
            if r.get("pair_visible_b"):
                q = self.to_canvas(1, r["pair_pred_b"])
                cv2.drawMarker(top, q, (0, 0, 0), cv2.MARKER_CROSS, 26, 5)
                cv2.drawMarker(top, q, CYAN, cv2.MARKER_CROSS, 24, 2)
                ends.insert(0, q)
            if ends:
                cv2.line(top, pa, ends[0], CYAN, 1, cv2.LINE_AA)
            else:
                cv2.putText(top, "predicted point is OUTSIDE this view", (self.w + 20, 40), 0, 0.8, RED, 2, cv2.LINE_AA)
            if "uv_b" in r:
                q = self.to_canvas(1, r["uv_b"])
                cv2.circle(top, q, 6, GREEN, -1)
                cv2.circle(top, q, 8, WHITE, 2)
        panel = np.full((self.panel_h, 2 * self.w, 3), 30, np.uint8)
        self.draw_text(panel)
        self.draw_floor(panel)
        self.draw_loupe(panel)
        return np.vstack([top, panel])

    def draw_text(self, panel):
        y = 24
        room = panel.shape[1] - self.side_w() - 24          # text must not run under the loupe / floor view

        def put(s, col=WHITE, size=0.5):
            nonlocal y
            tw = cv2.getTextSize(s, 0, size, 1)[0][0]
            if tw > room:
                size *= room / tw
            cv2.putText(panel, s, (12, y), 0, size, col, 1, cv2.LINE_AA)
            y += 22
        put(self.msg, YELLOW, 0.6)
        r = self.r
        if not r:
            put("Red = your click.  Cyan cross = pairwise homography prediction.")
            put("Yellow ring = joint floor-map prediction (+ its 95% ellipse).  Green = your optional check click.")
            return
        u = r["units"]
        put(f"{self.a} px {fmt(r['uv_a'])}  ->  floor X {r['floor_a'][0]:.3f}  Y {r['floor_a'][1]:.3f} {u}"
            f"   (95% +-{r['floor_a_95'][0]:.3f})" + ("" if r["inside_clicked_area_a"] else "  OUTSIDE clicked area"),
            RED if not r["inside_clicked_area_a"] else WHITE)
        if "pair_pred_b" in r:
            put(f"Pairwise -> {self.b} px {fmt(r['pair_pred_b'])}"
                + ("" if r["pair_visible_b"] else "  NOT VISIBLE")
                + f"  ->  floor X {r['floor_pair_b'][0]:.3f}  Y {r['floor_pair_b'][1]:.3f} {u}", CYAN)
        e = r["joint_pred_b_95px"]
        put(f"Joint    -> {self.b} px {fmt(r['joint_pred_b'])}" + ("" if r["joint_visible_b"] else "  NOT VISIBLE")
            + (f"   95% ellipse {e[0]:.1f} x {e[1]:.1f} px" if e else "   (no px uncertainty)"), YELLOW)
        if "pair_vs_joint_px" in r:
            put(f"Pairwise vs joint disagree by {r['pair_vs_joint_px']:.1f} px / {r['pair_vs_joint_floor']:.3f} {u}"
                f"   (pairwise H: exact fit on {self.pinfo['n_matches']} matches, no uncertainty)")
        if "uv_b" in r:
            ok = r["consistent_95"]
            put(f"Your check click {fmt(r['uv_b'])} -> floor X {r['floor_b'][0]:.3f} Y {r['floor_b'][1]:.3f}", GREEN)
            put(f"TRUE ERROR  pairwise {r.get('pair_err_px', float('nan')):.1f} px   joint {r['joint_err_px']:.1f} px   "
                f"floor gap {r['true_floor_gap']:.3f} {u}", GREEN)
            put("CONSISTENT: same floor spot within the 95% uncertainty" if ok
                else "NOT CONSISTENT: gap is larger than the 95% uncertainty", GREEN if ok else RED, 0.65)
        else:
            put("No true error yet: click the real spot in the right view to measure it.", GREY)

    FLOOR_W = 260

    def loupe_size(self):
        return self.panel_h - 20

    def side_w(self):
        return self.FLOOR_W + self.loupe_size() + 30

    def draw_floor(self, panel):
        """Small top view: both cameras' clicked areas and the mapped points."""
        W, H = self.FLOOR_W, self.panel_h - 20
        x0 = panel.shape[1] - W - 10
        cv2.rectangle(panel, (x0, 10), (x0 + W, 10 + H), (55, 55, 55), -1)
        pts = [self.gm.hull[c] for c in (self.a, self.b) if len(self.gm.hull[c])]
        r = self.r
        marks = []
        if r:
            marks.append((r["floor_a"], RED))
            if "floor_pair_b" in r:
                marks.append((r["floor_pair_b"], CYAN))
            if "floor_b" in r:
                marks.append((r["floor_b"], GREEN))
            pts.append(np.array([m for m, _ in marks]))
        if not pts:
            return
        P = np.vstack(pts)
        lo, hi = P.min(0), P.max(0)
        pad = 0.1 * (hi - lo).max() + 0.5
        lo, hi = lo - pad, hi + pad
        k = min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))

        def m(p):
            return int(x0 + (p[0] - lo[0]) * k), int(10 + (p[1] - lo[1]) * k)
        for c, col in ((self.a, (110, 110, 230)), (self.b, (110, 200, 110))):
            h = self.gm.hull[c]
            if len(h) >= 3:
                cv2.polylines(panel, [np.array([m(p) for p in h], np.int32)], True, col, 1, cv2.LINE_AA)
        if r:
            rad = int(r["floor_a_95"][0] * k)
            if rad > 1:
                cv2.circle(panel, m(r["floor_a"]), rad, RED, 1, cv2.LINE_AA)
            for p, col in marks:
                cv2.circle(panel, m(p), 4, col, -1)
        for i, (t, col) in enumerate(((f"floor ({self.gm.units.split()[0]}s)", WHITE),
                                      (f"outline: clicked area {self.a}", (110, 110, 230)),
                                      (f"outline: clicked area {self.b}", (110, 200, 110)))):
            cv2.putText(panel, t, (x0 + 6, 28 + 16 * i), 0, 0.42, col, 1, cv2.LINE_AA)

    def draw_loupe(self, panel):
        """4x magnifier around the mouse, from the full-resolution frame."""
        if not self.mouse:
            return
        side, uv = self.to_full(*self.mouse)
        if side is None:
            return
        im = self.img[(self.a, self.b)[side]]
        sz = self.loupe_size()
        R = sz // 8                                           # 4x zoom
        u, v = int(uv[0]), int(uv[1])
        crop = cv2.copyMakeBorder(im, R, R, R, R, cv2.BORDER_CONSTANT)[v:v + 2 * R, u:u + 2 * R]
        big = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_NEAREST)
        x0 = panel.shape[1] - self.FLOOR_W - 20 - sz
        panel[10:10 + sz, x0:x0 + sz] = big
        c = sz // 2
        cv2.drawMarker(panel, (x0 + c, 10 + c), YELLOW, cv2.MARKER_CROSS, 20, 1)

    def run(self):
        win = "point test"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)   # drag the corner to resize
        cv2.resizeWindow(win, 2 * self.w, self.h + self.panel_h)
        cv2.setMouseCallback(win, self.on_mouse)
        print(__doc__)
        while True:
            canvas = self.draw()
            cv2.imshow(win, canvas)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("r"):
                self.r = None
                self.msg = f"Click a floor point in {self.a} (left)"
            elif k == ord("s"):
                self.shots.mkdir(parents=True, exist_ok=True)
                p = self.shots / f"test_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(p), canvas)
                print("saved", p)
                self.msg = f"saved {p.name}"
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--a", default="main_entry", help="left camera (the one you click)")
    ap.add_argument("--b", default="display_view", help="right camera (prediction shown here)")
    ap.add_argument("--scale", type=float, default=None,
                    help="display size of each view (default: fit the screen, at most 0.5)")
    a = ap.parse_args()
    App(load_config(a.config), a.a, a.b, a.scale).run()


if __name__ == "__main__":
    main()
