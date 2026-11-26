"""Interactive point picker (OpenCV windows) for every kind of manual input.

Modes and what they save (in ``clicks/``):

=========  ============================================  ==============================
mode       what you click                                file
=========  ============================================  ==============================
lines      points along edges that are straight in       lines_<cam>.json
           reality (wall/floor joints, counter edges,
           tile joints); ``n`` finishes a polyline
pairs      the same floor point in camera A then B       pairs_<a>__<b>.json
metric     shape constraints on the floor: 1 right       metric_<cam>.json
           angle (A,O,B), 2 square, 3 rectangle,
           4 parallel, 5 perpendicular, 6 equal length
people     head top, then the floor point between the    people_<cam>.json
           feet, for each fully visible standing person
tiles      a rows x cols grid of tile corners, row-major tiles_<cam>.json
mask       floor polygon(s); ``n`` closes a polygon      mask_<cam>.json
walls      1 wall, 2 pillar, 3 glass, 4 box: click where walls_<cam>.json
           it meets the floor, then ``t`` and its top
           straight above the first point, or ``n``
=========  ============================================  ==============================

Controls: left click = add point; mouse wheel or +/- = zoom; right or middle
drag (or i/j/k/l) = pan; f = fit view; u / Backspace = undo; d = delete the
item under the mouse; n / Enter =
finish group; c = toggle sub-pixel corner refinement; s = save; q / Esc =
save and quit; h = help.  Proposal review: y = accept, x = reject the
highlighted proposal (each one individually - there is no bulk accept).

Only manual clicks and *accepted* proposals are written to ``clicks/``; the
solver never reads ``proposals/`` directly.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import as_points, point_set_warnings, tls_line
from .io_utils import Paths, load_json, save_json

log = logging.getLogger(__name__)

METRIC_TYPES = {"1": "right_angle", "2": "square", "3": "rectangle", "4": "parallel",
                "5": "perpendicular", "6": "equal_length"}
METRIC_NPTS = {"right_angle": 3, "square": 4, "rectangle": 4, "parallel": 4, "perpendicular": 4,
               "equal_length": 4}
# independent conditions each shape puts on the 4 rectification unknowns
METRIC_DOF = {"right_angle": 1, "square": 4, "rectangle": 3, "parallel": 1, "perpendicular": 1,
              "equal_length": 1}
WALL_TYPES = {"1": "wall", "2": "pillar", "3": "glass", "4": "box"}
MODES = ("lines", "pairs", "metric", "people", "tiles", "mask", "walls")


# ==========================================================================
# Headless session (all logic; unit-tested)
# ==========================================================================
@dataclass
class ClickSession:
    """State of one clicking session, independent of any GUI."""

    mode: str
    cams: List[str]
    image_sizes: List[Tuple[int, int]]
    items: List[Dict] = field(default_factory=list)
    current: List[Tuple[int, List[float]]] = field(default_factory=list)  # (cam index, pt)
    metric_type: str = "right_angle"
    tile_shape: Tuple[int, int] = (3, 3)
    wall_type: str = "wall"
    awaiting_top: bool = False
    pending: List[Dict] = field(default_factory=list)
    pending_idx: int = 0
    rejected: List[Dict] = field(default_factory=list)
    message: str = ""

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode}")
        if (self.mode == "pairs") != (len(self.cams) == 2):
            raise ValueError("pairs mode needs exactly two cameras, other modes one")

    # ---- what is expected next -------------------------------------------
    def group_size(self) -> Optional[int]:
        """Points per group (None = variable, finished with ``n``)."""
        return {"pairs": 2, "people": 2, "metric": METRIC_NPTS[self.metric_type],
                "tiles": self.tile_shape[0] * self.tile_shape[1]}.get(self.mode)

    def expected_cam(self) -> int:
        """Camera index the next click must be in (pairs alternate A, B)."""
        return len(self.current) % 2 if self.mode == "pairs" else 0

    def prompt(self) -> str:
        n = len(self.current)
        if self.pending and self.pending_idx < len(self.pending):
            p = self.pending[self.pending_idx]
            return (f"proposal {self.pending_idx + 1}/{len(self.pending)} from "
                    f"{p.get('source', '?')} (score {p.get('score', float('nan')):.2f}): "
                    "y=accept n/x=reject")
        if self.mode == "pairs":
            return f"click the floor point in {self.cams[self.expected_cam()]}"
        if self.mode == "people":
            return "click HEAD TOP" if n == 0 else "click FLOOR point between the feet"
        if self.mode == "metric":
            return f"{self.metric_type}: point {n + 1}/{self.group_size()} (keys 1-6 change type)"
        if self.mode == "tiles":
            r, c = self.tile_shape
            return f"tile grid {r}x{c}: corner {n + 1}/{r * c} (row-major; 't' = new size)"
        if self.mode == "walls":
            if self.awaiting_top:
                return f"{self.wall_type}: click its TOP, straight above the first base point"
            return (f"{self.wall_type}: {n} floor points (>=2), then t = click the top, n = no top "
                    "(1 wall 2 pillar 3 glass 4 box)")
        if self.mode == "lines":
            return f"polyline: {n} pts (>=3, then n)"
        return f"polygon: {n} pts (>=3, then n)"

    # ---- editing ------------------------------------------------------------
    def add_point(self, cam_idx: int, pt: Sequence[float]) -> str:
        """Add a click; groups of fixed size finish automatically."""
        if self.mode == "pairs" and cam_idx != self.expected_cam():
            self.message = f"expected a click in {self.cams[self.expected_cam()]}"
            return self.message
        if self.mode == "walls" and self.awaiting_top:
            self._finish_wall([float(pt[0]), float(pt[1])])
            return self.message
        self.current.append((cam_idx, [float(pt[0]), float(pt[1])]))
        gs = self.group_size()
        self.message = ""
        if gs is not None and len(self.current) >= gs:
            self.finish_group()
        return self.message

    def finish_group(self) -> str:
        pts = [p for _, p in self.current]
        m = self.mode
        if not pts:
            self.message = ("nothing to finish" + (" - press y / x to review the proposal"
                                                   if self.pending else ""))
            return self.message
        if m in ("lines", "mask"):
            if len(pts) < 3:
                self.message = "need at least 3 points"
                return self.message
            self.items.append({"points": pts, "source": "manual"})
        elif m == "pairs":
            if len(pts) != 2:
                self.message = "a match needs one point in each camera"
                return self.message
            self.items.append({"a": pts[0], "b": pts[1], "source": "manual"})
        elif m == "people":
            if len(pts) != 2:
                return "need head and foot"
            self.items.append({"head": pts[0], "foot": pts[1], "source": "manual"})
        elif m == "metric":
            if len(pts) != METRIC_NPTS[self.metric_type]:
                return "incomplete constraint"
            self.items.append({"type": self.metric_type, "points": pts, "source": "manual"})
        elif m == "walls":
            return self._finish_wall(None)
        elif m == "tiles":
            r, c = self.tile_shape
            if len(pts) != r * c:
                return "incomplete grid"
            self.items.append({"rows": r, "cols": c, "points": pts, "source": "manual"})
        self.current = []
        self.message = f"saved item #{len(self.items)}"
        return self.message

    def _finish_wall(self, top) -> str:
        pts = [p for _, p in self.current]
        if len(pts) < 2:
            self.message = "need at least 2 floor points"
            return self.message
        self.items.append({"type": self.wall_type, "points": pts, "top": top, "source": "manual"})
        self.current, self.awaiting_top = [], False
        self.message = f"saved item #{len(self.items)}" + ("" if top else " (no top)")
        return self.message

    def finish_open_wall(self) -> None:
        """Keep an unfinished wall item (>= 2 floor points) when saving or quitting."""
        if self.mode == "walls" and len(self.current) >= 2:
            self._finish_wall(None)

    def want_top(self) -> None:
        """Walls: the next click is the top of the current item."""
        if self.mode == "walls" and len(self.current) >= 2:
            self.awaiting_top, self.message = True, ""
        else:
            self.message = "click at least 2 floor points first"

    def set_wall_type(self, key: str) -> None:
        if key in WALL_TYPES and not self.current:
            self.wall_type = WALL_TYPES[key]
        elif self.current:
            self.message = "finish or undo the current item first"

    def undo(self) -> str:
        """Remove the last click (re-opening the last finished group if needed)."""
        if self.awaiting_top:
            self.awaiting_top, self.message = False, "top cancelled"
            return self.message
        if self.current:
            self.current.pop()
            self.message = "undone"
            return self.message
        if not self.items:
            self.message = "nothing to undo"
            return self.message
        last = self.items.pop()
        if last.get("source", "manual") != "manual":
            # an accepted proposal: put it back in the review queue
            self.pending.insert(self.pending_idx, last)
            self.message = "proposal returned to review"
            return self.message
        pts = self._item_points(last)
        if self.mode == "walls":
            self.wall_type = last["type"]
            self.current = [(0, p) for p in (pts if last.get("top") else pts[:-1])]
            self.message = "undone"
            return self.message
        self.current = [(self._item_cam(i), p) for i, p in enumerate(pts)][:-1]
        if self.mode == "metric":
            self.metric_type = last["type"]
        if self.mode == "tiles":
            self.tile_shape = (last["rows"], last["cols"])
        self.message = "undone"
        return self.message

    def delete_nearest(self, cam_idx: int, pt: Sequence[float], max_dist: float) -> str:
        """Delete the finished item that has a point in ``cam_idx`` nearest to ``pt``."""
        best, best_d = None, max_dist
        for i, it in enumerate(self.items):
            for j, p in enumerate(self._item_points(it)):
                if self._item_cam(j) == cam_idx:
                    d = float(np.hypot(p[0] - pt[0], p[1] - pt[1]))
                    if d < best_d:
                        best, best_d = i, d
        if best is None:
            self.message = "no point under the cursor (hover over a point, then press d)"
        else:
            self.items.pop(best)
            self.message = f"deleted item #{best + 1}; later items are renumbered"
        return self.message

    def _item_points(self, it: Dict) -> List[List[float]]:
        if self.mode == "pairs":
            return [it["a"], it["b"]]
        if self.mode == "people":
            return [it["head"], it["foot"]]
        return list(it["points"])

    def _item_cam(self, i: int) -> int:
        return i % 2 if self.mode == "pairs" else 0

    def set_metric_type(self, key: str) -> None:
        if key in METRIC_TYPES and not self.current:
            self.metric_type = METRIC_TYPES[key]
        elif self.current:
            self.message = "finish or undo the current constraint first"

    # ---- proposals ------------------------------------------------------------
    def load_proposals(self, proposals: List[Dict]) -> None:
        """Queue model proposals for individual review (never auto-accepted)."""
        self.pending = [dict(p) for p in proposals]
        self.pending_idx = 0

    def accept_pending(self) -> str:
        if self.pending_idx >= len(self.pending):
            return "no proposal to review"
        p = dict(self.pending.pop(self.pending_idx))
        p.pop("score", None)
        p.setdefault("source", "proposal")
        p["confirmed_by_user"] = True
        self.items.append(p)
        self.message = f"accepted ({len(self.pending)} left)"
        return self.message

    def reject_pending(self) -> str:
        if self.pending_idx >= len(self.pending):
            return "no proposal to review"
        self.rejected.append(self.pending.pop(self.pending_idx))
        self.message = f"rejected ({len(self.pending)} left)"
        return self.message

    # ---- quality ------------------------------------------------------------
    def warnings(self) -> List[str]:
        """Live warnings shown in the status bar."""
        w: List[str] = []
        if self.mode == "pairs":
            for k, cam in enumerate(self.cams):
                pts = [it["a" if k == 0 else "b"] for it in self.items]
                if pts:
                    w += point_set_warnings(pts, self.image_sizes[k], label=cam)
        elif self.mode == "lines":
            if len(self.items) < 3:
                w.append(f"{len(self.items)} lines; mark >= 3 (more near the borders)")
            else:
                W, H = self.image_sizes[0]
                c = np.array([(W - 1) / 2, (H - 1) / 2])
                r = 0.5 * np.hypot(W, H)
                d = []
                for it in self.items:
                    cc, n = tls_line(as_points(it["points"]))
                    d.append(abs((c - cc) @ n) / r)
                if max(d) < 0.15:
                    w.append("all lines pass near the centre; add lines near the borders")
        elif self.mode == "people" and 0 < len(self.items) < 10:
            w.append(f"{len(self.items)} people; >= 10 recommended for the 1.7 m scale")
        elif self.mode == "metric":
            n = sum(METRIC_DOF.get(it.get("type"), 0) for it in self.items)
            if n < 4:
                w.append(f"{n}/4 independent shape conditions (one square gives 4)")
            elif n < 8:
                w.append(f"{n} conditions: solvable, but mark more shapes so errors can be detected")
        return w

    # ---- (de)serialisation ------------------------------------------------------
    def to_json(self) -> Dict:
        if self.mode == "pairs":
            return {"cameras": self.cams, "image_sizes": self.image_sizes, "matches": self.items}
        key = {"lines": "polylines", "metric": "constraints", "people": "people",
               "tiles": "grids", "mask": "polygons", "walls": "items"}[self.mode]
        items = self.items
        if self.mode in ("lines", "mask"):
            # polylines / polygons are stored as bare point lists; sources kept alongside
            return {"camera": self.cams[0], "image_size": self.image_sizes[0],
                    key: [it["points"] for it in items],
                    "sources": [it.get("source", "manual") for it in items]}
        return {"camera": self.cams[0], "image_size": self.image_sizes[0], key: items}

    def load_json(self, d: Optional[Dict]) -> None:
        if not d:
            return
        if self.mode == "pairs":
            self.items = [dict(m) for m in d.get("matches", [])]
        elif self.mode in ("lines", "mask"):
            key = "polylines" if self.mode == "lines" else "polygons"
            src = d.get("sources") or ["manual"] * len(d.get(key, []))
            self.items = [{"points": p, "source": s} for p, s in zip(d.get(key, []), src)]
        else:
            key = {"metric": "constraints", "people": "people", "tiles": "grids", "walls": "items"}[self.mode]
            self.items = [dict(x) for x in d.get(key, [])]


def click_file(paths: Paths, mode: str, cams: Sequence[str]):
    if mode == "pairs":
        return paths.pairs(cams[0], cams[1])
    return {"lines": paths.lines, "metric": paths.metric, "people": paths.people,
            "tiles": paths.tiles, "mask": paths.mask, "walls": paths.walls}[mode](cams[0])


def proposal_file(cfg, mode: str, cams: Sequence[str]):
    from pathlib import Path
    root = Path(cfg.get("proposals_dir", "proposals"))
    name = f"pairs_{cams[0]}__{cams[1]}" if mode == "pairs" else f"{mode}_{cams[0]}"
    return root / f"{name}.json"


def upright_guide(cfg, cam: str):
    """Function base click -> polyline of the upright standing on it (None without a floor map)."""
    from .geometry3d import camera_from_map, project
    from .mapping import GroundMapper
    try:
        gm = GroundMapper(cfg["out_dir"])
        c = camera_from_map(gm.F[cam], gm.models[cam].center, gm.hull[cam])
    except (FileNotFoundError, KeyError):
        return None
    if c is None:
        return None
    hs = np.linspace(0, 2 * abs(c["center"][2]), 80)

    def guide(pt):
        xy = gm.image_to_ground_many(cam, [pt])[0][0]
        u = project(c, np.repeat(xy[None], len(hs), 0), hs)
        p = gm.models[cam].distort_points(u[np.isfinite(u).all(1)])
        ok = np.isfinite(p).all(1) & (np.abs(p) < 5000).all(1)
        n = len(p) if ok.all() else int(np.argmin(ok))       # stop where it leaves the lens model
        return p[:n]
    return guide


# ==========================================================================
# View transform (zoom / pan)
# ==========================================================================
class ImageView:
    """Zoom/pan state; maps window pixels <-> image pixels."""

    def __init__(self, image_size: Tuple[int, int], window_size: Tuple[int, int] = (1280, 720)):
        self.iw, self.ih = image_size
        self.ww, self.wh = window_size
        self.fit()

    def fit(self):
        self.scale = min(self.ww / self.iw, self.wh / self.ih)
        self.ox = (self.iw - self.ww / self.scale) / 2
        self.oy = (self.ih - self.wh / self.scale) / 2

    def to_image(self, x: float, y: float) -> Tuple[float, float]:
        return x / self.scale + self.ox, y / self.scale + self.oy

    def to_window(self, u: float, v: float) -> Tuple[float, float]:
        return (u - self.ox) * self.scale, (v - self.oy) * self.scale

    def zoom(self, factor: float, x: float, y: float):
        """Zoom keeping window point (x, y) fixed."""
        u, v = self.to_image(x, y)
        self.scale = float(np.clip(self.scale * factor, 0.05, 40))
        self.ox = u - x / self.scale
        self.oy = v - y / self.scale

    def pan(self, dx_win: float, dy_win: float):
        self.ox -= dx_win / self.scale
        self.oy -= dy_win / self.scale

    def matrix(self) -> np.ndarray:
        return np.array([[self.scale, 0, -self.ox * self.scale], [0, self.scale, -self.oy * self.scale]])


def refine_subpixel(gray: np.ndarray, pt: Sequence[float], win: int = 5, max_shift: float = 3.0
                    ) -> Tuple[List[float], bool]:
    """cv2.cornerSubPix around ``pt``; keep the raw click if the corner is not nearby."""
    p = np.array([[pt]], np.float32)
    h, w = gray.shape[:2]
    if not (win < pt[0] < w - win and win < pt[1] < h - win):
        return [float(pt[0]), float(pt[1])], False
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    q = cv2.cornerSubPix(gray, p.copy(), (win, win), (-1, -1), crit)[0, 0]
    if np.linalg.norm(q - p[0, 0]) <= max_shift:
        return [float(q[0]), float(q[1])], True
    return [float(pt[0]), float(pt[1])], False


# ==========================================================================
# GUI
# ==========================================================================
COLORS = [(66, 135, 245), (60, 200, 60), (40, 40, 230), (230, 160, 30), (200, 60, 200),
          (30, 200, 220), (150, 150, 255), (255, 120, 120)]
HELP = __doc__.split("Controls:")[1]
BAR_H = 70  # height of the status bar stacked above the image (window pixels)


def window_to_image(view: ImageView, x: float, y: float) -> Optional[Tuple[float, float]]:
    """Mouse position in the displayed canvas (bar + image) -> image pixel; None in the bar."""
    if y < BAR_H:
        return None
    return view.to_image(x, y - BAR_H)


def _make_dpi_aware() -> None:  # pragma: no cover - Windows only
    """Stop Windows from bitmap-stretching the window on scaled displays (e.g. 150 %)."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


class ClickerApp:  # pragma: no cover - interactive
    """OpenCV GUI driving a :class:`ClickSession`."""

    def __init__(self, session: ClickSession, images: List[np.ndarray], save_path,
                 subpix: Optional[bool] = None, window_size=(1280, 720)):
        self.s = session
        self.images = images
        self.grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
        self.views = [ImageView((im.shape[1], im.shape[0]), window_size) for im in images]
        self.names = [f"{c} [{session.mode}]" for c in session.cams]
        self.save_path = save_path
        self.subpix = subpix if subpix is not None else session.mode in ("pairs", "tiles", "metric")
        self.drag = [None] * len(images)
        self.hover = None
        self.hints: List[Dict] = []  # walls: suggested spots, drawn only (never saved)
        self.upright = None         # walls: base click -> polyline of its upright (distorted px)
        self.dirty = True

    def _mouse(self, k):
        def cb(event, x, y, flags, _):
            v = self.views[k]
            if event == cv2.EVENT_LBUTTONDOWN:
                p = window_to_image(v, x, y)
                if p is None:                       # click on the status bar
                    return
                pt = [p[0], p[1]]
                if self.subpix:
                    pt, ok = refine_subpixel(self.grays[k], pt)
                self.s.add_point(k, pt)
            elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
                self.drag[k] = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and self.drag[k] is not None:
                v.pan(x - self.drag[k][0], y - self.drag[k][1])
                self.drag[k] = (x, y)
            if event == cv2.EVENT_MOUSEMOVE:
                self.hover = (k, x, y)
            elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
                self.drag[k] = None
            elif event == cv2.EVENT_MOUSEWHEEL:
                # OpenCV reports wheel positions in screen coordinates on Windows; zoom about
                # the view centre unless the position is plausibly inside the canvas
                inside = 0 <= x < v.ww and BAR_H <= y < BAR_H + v.wh
                cx, cy = (x, y - BAR_H) if inside else (v.ww / 2, v.wh / 2)
                v.zoom(1.25 if cv2.getMouseWheelDelta(flags) > 0 else 0.8, cx, cy)
            self.dirty = True
        return cb

    def _background(self, k) -> np.ndarray:
        """The still frame, or the footage frame a pending proposal came from."""
        s = self.s
        if s.pending and s.pending_idx < len(s.pending):
            fp = s.pending[s.pending_idx].get("frame_path")
            if fp:
                if not hasattr(self, "_frame_cache"):
                    self._frame_cache = {}
                if fp not in self._frame_cache:
                    self._frame_cache[fp] = cv2.imread(fp, cv2.IMREAD_COLOR)
                if self._frame_cache[fp] is not None:
                    return self._frame_cache[fp]
        return self.images[k]

    def _draw(self, k) -> np.ndarray:
        v = self.views[k]
        canvas = cv2.warpAffine(self._background(k), v.matrix(), (v.ww, v.wh),
                                flags=cv2.INTER_NEAREST if v.scale > 2 else cv2.INTER_LINEAR)

        def P(p):
            x, y = v.to_window(*p)
            return int(round(x)), int(round(y))

        def draw_pts(pts, col, closed=False, label=None, thick=1):
            ps = [P(p) for p in pts]
            if len(ps) > 1 and self.s.mode in ("lines", "mask", "metric", "tiles", "walls"):
                cv2.polylines(canvas, [np.array(ps, np.int32)], closed, col, thick, cv2.LINE_AA)
            for p in ps:
                cv2.circle(canvas, p, 4, col, 1, cv2.LINE_AA)
                cv2.drawMarker(canvas, p, col, cv2.MARKER_CROSS, 6, 1)
            if label and ps:
                cv2.putText(canvas, label, (ps[0][0] + 6, ps[0][1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)

        for i, it in enumerate(self.s.items):
            col = COLORS[i % len(COLORS)]
            pts = self.s._item_points(it)
            mine = [p for j, p in enumerate(pts) if self.s._item_cam(j) == k]
            if self.s.mode == "people":
                cv2.line(canvas, P(it["head"]), P(it["foot"]), col, 1, cv2.LINE_AA)
            if self.s.mode == "walls":
                if it.get("top"):
                    cv2.line(canvas, P(it["points"][0]), P(it["top"]), col, 1, cv2.LINE_AA)
                    cv2.circle(canvas, P(it["top"]), 4, col, 1, cv2.LINE_AA)
                draw_pts(mine, col, False, f"{i + 1} {it['type']}", 2)
                continue
            if it.get("type") in ("parallel", "perpendicular", "equal_length"):
                draw_pts(mine[:2], col, False, str(i + 1), 1)     # two separate segments
                draw_pts(mine[2:], col, False, None, 1)
                continue
            closed = self.s.mode == "mask" or it.get("type") in ("square", "rectangle")
            draw_pts(mine, col, closed, str(i + 1), 1)
        for j, it in enumerate(self.s.pending):
            pts = self.s._item_points(it)
            mine = [p for jj, p in enumerate(pts) if self.s._item_cam(jj) == k]
            cur = j == self.s.pending_idx
            if cur:
                continue                                  # drawn last, on top
            draw_pts(mine, (150, 150, 150), self.s.mode == "mask", None, 1)
        if self.s.pending and self.s.pending_idx < len(self.s.pending):
            it = self.s.pending[self.s.pending_idx]
            pts = self.s._item_points(it)
            mine = [p for jj, p in enumerate(pts) if self.s._item_cam(jj) == k]
            draw_pts(mine, (255, 0, 255), self.s.mode == "mask",
                     f"? {self.s.pending_idx + 1}/{len(self.s.pending)}", 4)
        cur = [p for c, p in self.s.current if c == k]
        draw_pts(cur, (255, 255, 255), False, None, 2)
        if self.s.mode == "walls" and cur and self.upright is not None:
            g = self.upright(cur[0])                          # where its top has to be
            ps = [P(p) for p in g]
            if len(ps) > 1:
                cv2.polylines(canvas, [np.array(ps, np.int32)], False, (255, 255, 0),
                              2 if self.s.awaiting_top else 1, cv2.LINE_AA)

        for h in self.hints:
            q = [P(p) for p in h["points"]]
            for j, p in enumerate(q):
                cv2.circle(canvas, p, 11, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.circle(canvas, p, 11, (0, 255, 255), 2, cv2.LINE_AA)
                for col, th in (((0, 0, 0), 4), ((0, 255, 255), 1)):
                    cv2.putText(canvas, str(j + 1), (p[0] + 13, p[1] + 6), 0, 0.6, col, th, cv2.LINE_AA)
            if q:
                at = (min(max(min(p[0] for p in q) - 40, 5), v.ww - 330), max(min(p[1] for p in q) - 24, 20))
                for col, th in (((0, 0, 0), 4), ((0, 255, 255), 1)):
                    cv2.putText(canvas, h["label"], at, 0, 0.6, col, th, cv2.LINE_AA)
        bar = np.zeros((BAR_H, v.ww, 3), np.uint8)
        txt1 = (f"{self.s.cams[k]} | {self.s.mode} | items {len(self.s.items)} | zoom "
                f"{v.scale:.2f} | subpix {'on' if self.subpix else 'off'} | h=help")
        cv2.putText(bar, txt1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, self.s.prompt() + ("   " + self.s.message if self.s.message else ""),
                    (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120), 1, cv2.LINE_AA)
        w = self.s.warnings()
        if w:
            cv2.putText(bar, "WARNING: " + w[0][:150], (8, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (60, 60, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, canvas])

    def save(self, quitting: bool = False):
        if quitting:
            self.s.finish_open_wall()
        save_json(self.save_path, self.s.to_json())
        self.s.message = f"saved {len(self.s.items)} items -> {self.save_path}"
        log.info(self.s.message)

    def _sync_window_size(self, k, name) -> None:
        """Render at the window's real size so mouse coordinates map 1:1 to the canvas."""
        try:
            _, _, w, h = cv2.getWindowImageRect(name)
        except cv2.error:
            return
        v = self.views[k]
        if w > 200 and h > BAR_H + 100 and (w != v.ww or h - BAR_H != v.wh):
            cu, cv_ = v.to_image(v.ww / 2, v.wh / 2)       # keep the same image point centred
            v.ww, v.wh = w, h - BAR_H
            v.ox, v.oy = cu - v.ww / (2 * v.scale), cv_ - v.wh / (2 * v.scale)
            self.dirty = True

    def run(self):
        _make_dpi_aware()
        for k, n in enumerate(self.names):
            cv2.namedWindow(n, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(n, self.views[k].ww, self.views[k].wh + BAR_H)
            cv2.moveWindow(n, 10 + k * (self.views[k].ww + 20), 10)
            cv2.setMouseCallback(n, self._mouse(k))
        print(HELP)
        while True:
            for k, n in enumerate(self.names):
                self._sync_window_size(k, n)
            if self.dirty:
                for k, n in enumerate(self.names):
                    cv2.imshow(n, self._draw(k))
                self.dirty = False
            key = cv2.waitKeyEx(30)
            # closing any window with its X button saves and quits, like q
            try:
                closed = any(cv2.getWindowProperty(n, cv2.WND_PROP_VISIBLE) < 1 for n in self.names)
            except cv2.error:
                closed = True
            if closed:
                self.save(quitting=True)
                break
            if key == -1:
                continue
            ch = chr(key & 0xFF) if (key & 0xFF) < 128 else ""
            self.dirty = True
            if ch in ("q", "\x1b"):
                self.save(quitting=True)
                break
            if ch == "s":
                self.save()
            elif ch in ("u", "\x08"):
                self.s.undo()
            elif ch == "d" and self.hover is not None:
                k, x, y = self.hover
                p = window_to_image(self.views[k], x, y)
                if p is not None:
                    self.s.delete_nearest(k, p, 25 / self.views[k].scale)
            elif ch in ("n", "\r"):
                # y/n review: with no manual points in progress, n rejects the proposal
                if not self.s.current and self.s.pending_idx < len(self.s.pending):
                    self.s.reject_pending()
                else:
                    self.s.finish_group()
            elif ch == "c":
                self.subpix = not self.subpix
            elif ch == "f":
                for v in self.views:
                    v.fit()
            elif ch in ("+", "="):
                for v in self.views:
                    v.zoom(1.25, v.ww / 2, v.wh / 2)
            elif ch == "-":
                for v in self.views:
                    v.zoom(0.8, v.ww / 2, v.wh / 2)
            elif ch in "ijkl" and ch:
                d = {"i": (0, 60), "k": (0, -60), "j": (60, 0), "l": (-60, 0)}[ch]
                for v in self.views:
                    v.pan(*d)
            elif ch == "y":
                self.s.accept_pending()
            elif ch == "x":
                self.s.reject_pending()
            elif ch in METRIC_TYPES and self.s.mode == "metric":
                self.s.set_metric_type(ch)
            elif ch in WALL_TYPES and self.s.mode == "walls":
                self.s.set_wall_type(ch)
            elif ch == "t" and self.s.mode == "walls":
                self.s.want_top()
            elif ch == "t" and self.s.mode == "tiles" and not self.s.current:
                try:
                    r = int(input("tile grid rows (corners): "))
                    c = int(input("tile grid cols (corners): "))
                    if r >= 2 and c >= 2:
                        self.s.tile_shape = (r, c)
                except ValueError:
                    pass
            elif ch == "h":
                print(HELP)
        cv2.destroyAllWindows()


def run_clicker(cfg, mode: str, cams: Sequence[str], use_proposals: bool = True,
                subpix: Optional[bool] = None) -> ClickSession:  # pragma: no cover - interactive
    """Open the clicker for ``mode`` on ``cams``; resumes the existing click file."""
    paths = Paths(cfg)
    images = []
    for c in cams:
        im = cv2.imread(str(paths.frame(c)), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(paths.frame(c))
        images.append(im)
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    s = ClickSession(mode, list(cams), sizes)
    out = click_file(paths, mode, cams)
    s.load_json(load_json(out))
    if use_proposals:
        pf = proposal_file(cfg, mode, cams)
        props = (load_json(pf) or {}).get("proposals", [])
        if props:
            print(f"{len(props)} model proposals loaded from {pf}: review each with y / x")
            s.load_proposals(props)
    win = (940, 530) if len(cams) == 2 else (1280, 720)   # two windows fit side by side
    app = ClickerApp(s, images, out, subpix, window_size=win)
    if mode == "walls":
        app.upright = upright_guide(cfg, cams[0])
        hints = load_json(paths.clicks.parent / "diagnostics" / "wall_hints.json") or {}
        app.hints = hints.get(cams[0], [])
    app.run()
    if use_proposals and (s.rejected or s.pending is not None):
        pf = proposal_file(cfg, mode, cams)
        d = load_json(pf) or {}
        if d:
            d["proposals"] = s.pending          # unreviewed ones stay for next time
            d["rejected"] = d.get("rejected", []) + s.rejected
            save_json(pf, d)
    return s
