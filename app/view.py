"""Display helpers for the demo app: zoom / pan viewport, exact click mapping, overlays.

Pure display code - no calibration logic.  All stored coordinates stay in ORIGINAL (distorted)
frame pixels, exactly as the OpenCV clicker stores them.

Mapping (one similarity, the same for rendering and for clicks)::

    display = s * (image - origin),     s = disp_w * zoom / img_w

The frame is rendered with ``cv2.warpAffine`` using exactly this affine, so a display pixel
(x, y) shows image point ``origin + (x, y) / s`` and a click there maps back to that point.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

ZOOMS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
SHIFT = 4                       # sub-pixel drawing (cv2 fixed point)
F = 1 << SHIFT

# RGB colours (frames are shown as RGB)
RED, GREEN, YELLOW, CYAN = (230, 40, 40), (40, 210, 70), (255, 220, 0), (0, 220, 255)
MAGENTA, WHITE, GREY, ORANGE = (255, 0, 255), (255, 255, 255), (160, 160, 160), (255, 140, 0)
# verified items: no magenta (= proposal under review), cyan (= selected), white (= being drawn), yellow (= vertex)
PALETTE = [(66, 135, 245), (60, 200, 60), (230, 40, 40), (245, 140, 30), (150, 100, 50),
           (130, 230, 130), (110, 110, 255), (200, 200, 0), (0, 140, 120), (255, 170, 120)]


@dataclass
class Viewport:
    """Zoomed / panned view of one frame, rendered ``disp_w`` pixels wide."""

    img_w: int
    img_h: int
    disp_w: int = 1000
    zoom: float = 1.0
    cx: Optional[float] = None      # view centre in image px
    cy: Optional[float] = None

    def __post_init__(self):
        self.zoom = max(1.0, float(self.zoom))
        self.cx = self.img_w / 2.0 if self.cx is None else float(self.cx)
        self.cy = self.img_h / 2.0 if self.cy is None else float(self.cy)

    @property
    def scale(self) -> float:
        """Display pixels per image pixel."""
        return self.disp_w * self.zoom / self.img_w

    @property
    def disp_h(self) -> int:
        return int(round(self.img_h * self.disp_w / self.img_w))

    def origin(self) -> Tuple[float, float]:
        """Image point shown at the top-left display pixel (view clamped inside the frame)."""
        w, h = self.img_w / self.zoom, self.img_h / self.zoom
        x0 = float(np.clip(self.cx - w / 2, 0, self.img_w - w))
        y0 = float(np.clip(self.cy - h / 2, 0, self.img_h - h))
        return x0, y0

    def affine(self) -> np.ndarray:
        s = self.scale
        x0, y0 = self.origin()
        return np.array([[s, 0, -s * x0], [0, s, -s * y0]], float)

    def to_display(self, pts) -> np.ndarray:
        p = np.asarray(pts, float).reshape(-1, 2)
        x0, y0 = self.origin()
        return (p - [x0, y0]) * self.scale

    def to_image(self, x: float, y: float) -> Tuple[float, float]:
        x0, y0 = self.origin()
        s = self.scale
        return x0 + x / s, y0 + y / s

    def click_to_image(self, click: Dict) -> Tuple[float, float]:
        """Component click (display px of the image as the browser drew it) -> frame px.

        The component also returns the drawn size; if the browser drew the image at another
        size than ``disp_w`` (CSS scaling), the click is rescaled first.
        """
        x, y = float(click["x"]), float(click["y"])
        if click.get("width"):
            x *= self.disp_w / float(click["width"])
        if click.get("height"):
            y *= self.disp_h / float(click["height"])
        return self.to_image(x, y)

    def render(self, img: np.ndarray) -> np.ndarray:
        flags = cv2.INTER_NEAREST if self.scale >= 2.5 else cv2.INTER_LINEAR
        return cv2.warpAffine(img, self.affine(), (self.disp_w, self.disp_h), flags=flags,
                              borderMode=cv2.BORDER_CONSTANT)

    def pan(self, fx: float, fy: float) -> None:
        """Move the view by a fraction of its own size, then clamp the centre."""
        w, h = self.img_w / self.zoom, self.img_h / self.zoom
        self.cx = float(np.clip(self.cx + fx * w, w / 2, self.img_w - w / 2))
        self.cy = float(np.clip(self.cy + fy * h, h / 2, self.img_h - h / 2))


# --------------------------------------------------------------------------- drawing (display px)
def _fp(p) -> Tuple[int, int]:
    return int(round(p[0] * F)), int(round(p[1] * F))


def _ok(p) -> bool:
    return bool(np.isfinite(p).all()) and abs(p[0]) < 1e5 and abs(p[1]) < 1e5


def label(canvas, p, text, color, dx=8, dy=-8, size=0.5):
    if not _ok(p):
        return
    q = (int(p[0] + dx), int(p[1] + dy))
    cv2.putText(canvas, text, q, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, q, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def dot(canvas, p, color, r=5, thick=2, text: Optional[str] = None):
    """Manual point: filled centre + ring."""
    if not _ok(p):
        return
    cv2.circle(canvas, _fp(p), int(r * F), (0, 0, 0), thick + 2, cv2.LINE_AA, SHIFT)
    cv2.circle(canvas, _fp(p), int(r * F), color, thick, cv2.LINE_AA, SHIFT)
    cv2.circle(canvas, _fp(p), int(1.5 * F), color, -1, cv2.LINE_AA, SHIFT)
    if text:
        label(canvas, p, text, color)


def cross(canvas, p, color, r=9, thick=2, text: Optional[str] = None):
    """Projected point (pairwise): a cross."""
    if not _ok(p):
        return
    for d in ((r, 0), (0, r)):
        a = (p[0] - d[0], p[1] - d[1])
        b = (p[0] + d[0], p[1] + d[1])
        cv2.line(canvas, _fp(a), _fp(b), (0, 0, 0), thick + 2, cv2.LINE_AA, SHIFT)
        cv2.line(canvas, _fp(a), _fp(b), color, thick, cv2.LINE_AA, SHIFT)
    if text:
        label(canvas, p, text, color)


def ring(canvas, p, color, r=11, thick=2, text: Optional[str] = None):
    """Projected point (joint): an open ring with a tiny centre."""
    if not _ok(p):
        return
    cv2.circle(canvas, _fp(p), int(r * F), (0, 0, 0), thick + 2, cv2.LINE_AA, SHIFT)
    cv2.circle(canvas, _fp(p), int(r * F), color, thick, cv2.LINE_AA, SHIFT)
    cv2.circle(canvas, _fp(p), int(1.0 * F), color, -1, cv2.LINE_AA, SHIFT)
    if text:
        label(canvas, p, text, color, dy=-r - 4)


def ellipse(canvas, p, a_img: float, b_img: float, angle_deg: float, s: float, color, thick=1):
    """Ellipse given in IMAGE px semi-axes, drawn at display scale ``s``."""
    if not _ok(p) or not np.isfinite([a_img, b_img, angle_deg]).all():
        return
    axes = (max(1, int(round(a_img * s * F))), max(1, int(round(b_img * s * F))))
    cv2.ellipse(canvas, _fp(p), axes, float(angle_deg), 0, 360, color, thick, cv2.LINE_AA, SHIFT)


def polyline(canvas, pts, color, thick=2, closed=False, vertices=True, text: Optional[str] = None,
             vertex_labels=False):
    p = np.asarray(pts, float).reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    if len(p) == 0:
        return
    q = np.round(p * F).astype(np.int32).reshape(-1, 1, 2)
    if len(p) > 1:
        cv2.polylines(canvas, [q], closed, (0, 0, 0), thick + 2, cv2.LINE_AA, SHIFT)
        cv2.polylines(canvas, [q], closed, color, thick, cv2.LINE_AA, SHIFT)
    if vertices:
        for j, v in enumerate(p):
            cv2.circle(canvas, _fp(v), int(3 * F), color, 1, cv2.LINE_AA, SHIFT)
            if vertex_labels:
                label(canvas, v, str(j), color, dx=5, dy=14, size=0.45)
    if text:
        label(canvas, p[0], text, color)


def line(canvas, p, q, color, thick=1):
    if _ok(p) and _ok(q):
        cv2.line(canvas, _fp(p), _fp(q), color, thick, cv2.LINE_AA, SHIFT)


def colour(i: int):
    return PALETTE[i % len(PALETTE)]


def visible_items(pts_disp: Iterable[np.ndarray], vp: Viewport) -> Sequence[bool]:
    """Which display points lie inside the rendered view."""
    return [bool(_ok(p) and 0 <= p[0] < vp.disp_w and 0 <= p[1] < vp.disp_h) for p in pts_disp]
