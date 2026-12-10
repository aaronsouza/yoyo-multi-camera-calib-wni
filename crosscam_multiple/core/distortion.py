"""Lens-distortion removal without a calibration target.

Division model (Fitzgibbon, CVPR 2001), one parameter per camera::

    x_u = c + r_n * d / (1 + lambda * |d|^2),   d = (x_d - c) / r_n

``c`` is the distortion centre (image centre unless fitted) and ``r_n`` is half
the image diagonal, so ``|d| <= 1`` inside the frame and ``lambda`` is
dimensionless (barrel distortion => lambda < 0).

The inverse (undistorted -> distorted) has the closed form::

    r_d = (1 - sqrt(1 - 4 lambda r_u^2)) / (2 lambda r_u)

``lambda`` is found by making user-marked polylines (wall/floor junctions,
counter edges, tile joints) straight: each polyline is undistorted, a
total-least-squares line is fitted, and the perpendicular distances are the
residuals.  Distances are rescaled by (spread of distorted points / spread of
undistorted points) so the cost is expressed in original pixels and the
trivial "shrink everything" solution is not rewarded.

A Brown (k1, k2) radial model is available as a fallback; its image
undistortion uses ``cv2.initUndistortRectifyMap``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import as_points, tls_line

log = logging.getLogger(__name__)


# ==========================================================================
# Models
# ==========================================================================
class DistortionModel:
    """Base class / identity model ("none")."""

    kind = "none"

    def __init__(self, image_size: Sequence[int], center: Optional[Sequence[float]] = None,
                 r_norm: Optional[float] = None):
        self.image_size = (int(image_size[0]), int(image_size[1]))  # (w, h)
        w, h = self.image_size
        self.center = np.array(center if center is not None else ((w - 1) / 2.0, (h - 1) / 2.0), float)
        self.r_norm = float(r_norm if r_norm is not None else 0.5 * np.hypot(w, h))

    # --- point mapping (override) ----------------------------------------
    def undistort_points(self, pts) -> np.ndarray:
        """Distorted pixels -> undistorted pixels (NaN where invalid)."""
        return as_points(pts).copy()

    def distort_points(self, pts) -> np.ndarray:
        """Undistorted pixels -> distorted pixels (NaN where invalid)."""
        return as_points(pts).copy()

    def params(self) -> np.ndarray:
        return np.zeros(0)

    # --- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict:
        return {"model": self.kind, "image_size": list(self.image_size),
                "center": self.center.tolist(), "r_norm": self.r_norm}

    @staticmethod
    def from_dict(d: Dict) -> "DistortionModel":
        kind = d.get("model", "none")
        if kind == "division":
            return DivisionModel(d["lambda"], d["image_size"], d["center"], d["r_norm"])
        if kind == "brown":
            return BrownModel(d["k1"], d["k2"], d["image_size"], d["center"], d["r_norm"])
        return DistortionModel(d["image_size"], d.get("center"), d.get("r_norm"))

    # --- image undistortion -----------------------------------------------
    def output_affine(self, view="edges", out_size: Optional[Sequence[int]] = None) -> np.ndarray:
        """Affine ``A`` mapping undistorted coordinates to output-image pixels.

        ``view``: ``"crop"`` keeps scale 1 (corners cropped for barrel),
        ``"edges"`` shrinks so the four edge mid-points are visible,
        ``"full"`` shrinks so the whole original border is visible,
        or a float gives the scale directly.
        """
        w, h = out_size or self.image_size
        c_out = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        W, Hh = self.image_size
        if isinstance(view, (int, float)) and not isinstance(view, bool):
            s = float(view)
        elif view == "crop":
            s = 1.0
        else:
            if view == "edges":
                border = np.array([[0, (Hh - 1) / 2], [W - 1, (Hh - 1) / 2],
                                   [(W - 1) / 2, 0], [(W - 1) / 2, Hh - 1]], float)
            else:  # full
                t = np.linspace(0, 1, 50)
                border = np.vstack([np.c_[t * (W - 1), 0 * t], np.c_[t * (W - 1), 0 * t + Hh - 1],
                                    np.c_[0 * t, t * (Hh - 1)], np.c_[0 * t + W - 1, t * (Hh - 1)]])
            u = self.undistort_points(border) - self.center
            u = u[np.isfinite(u).all(1)]
            if len(u) == 0:
                s = 1.0
            else:
                sx = (w / 2.0) / max(np.abs(u[:, 0]).max(), 1e-9)
                sy = (h / 2.0) / max(np.abs(u[:, 1]).max(), 1e-9)
                s = min(1.0, sx, sy) if view == "edges" else min(sx, sy)
        A = np.array([[s, 0, c_out[0] - s * self.center[0]],
                      [0, s, c_out[1] - s * self.center[1]], [0, 0, 1.0]])
        return A

    def undistort_image(self, img: np.ndarray, view="edges",
                        out_size: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (undistorted image, affine A: undistorted coords -> output pixels)."""
        w, h = out_size or self.image_size
        A = self.output_affine(view, (w, h))
        Ai = np.linalg.inv(A)
        xs, ys = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        pts = np.c_[xs.ravel(), ys.ravel()]
        und = pts @ Ai[:2, :2].T + Ai[:2, 2]
        dist = self.distort_points(und)
        mx = dist[:, 0].reshape(h, w).astype(np.float32)
        my = dist[:, 1].reshape(h, w).astype(np.float32)
        mx[~np.isfinite(mx)] = -1
        my[~np.isfinite(my)] = -1
        out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out, A


class DivisionModel(DistortionModel):
    """One-parameter division model (Fitzgibbon 2001)."""

    kind = "division"

    def __init__(self, lam: float, image_size, center=None, r_norm=None):
        super().__init__(image_size, center, r_norm)
        self.lam = float(lam)

    def params(self):
        return np.array([self.lam])

    def undistort_points(self, pts) -> np.ndarray:
        p = as_points(pts)
        d = (p - self.center) / self.r_norm
        den = 1.0 + self.lam * (d ** 2).sum(1)
        out = self.center + self.r_norm * d / den[:, None]
        out[den <= 1e-6] = np.nan
        return out

    def distort_points(self, pts) -> np.ndarray:
        p = as_points(pts)
        if abs(self.lam) < 1e-14:
            return p.copy()
        du = (p - self.center) / self.r_norm
        ru = np.linalg.norm(du, axis=1)
        disc = 1.0 - 4.0 * self.lam * ru ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            rd = (1.0 - np.sqrt(np.clip(disc, 0, None))) / (2.0 * self.lam * ru)
            scale = np.where(ru < 1e-12, 1.0, rd / ru)
        scale[disc < 0] = np.nan
        return self.center + self.r_norm * du * scale[:, None]

    def to_dict(self):
        d = super().to_dict()
        d["lambda"] = self.lam
        return d


class BrownModel(DistortionModel):
    """Two-parameter Brown radial model; focal length fixed to ``r_norm``.

    Forward (undistorted -> distorted): x_d = x_u * (1 + k1 r^2 + k2 r^4)
    in coordinates normalised by ``r_norm`` around ``center``.
    """

    kind = "brown"

    def __init__(self, k1: float, k2: float, image_size, center=None, r_norm=None):
        super().__init__(image_size, center, r_norm)
        self.k1, self.k2 = float(k1), float(k2)

    def params(self):
        return np.array([self.k1, self.k2])

    @property
    def K(self) -> np.ndarray:
        f = self.r_norm
        return np.array([[f, 0, self.center[0]], [0, f, self.center[1]], [0, 0, 1.0]])

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0.0, 0.0])

    def distort_points(self, pts) -> np.ndarray:
        x = (as_points(pts) - self.center) / self.r_norm
        r2 = (x ** 2).sum(1)
        fac = 1 + self.k1 * r2 + self.k2 * r2 ** 2
        return self.center + self.r_norm * x * fac[:, None]

    def undistort_points(self, pts) -> np.ndarray:
        xd = (as_points(pts) - self.center) / self.r_norm
        rd = np.linalg.norm(xd, axis=1)
        ru = rd.copy()
        for _ in range(30):  # Newton on g(ru) = ru(1+k1 ru^2+k2 ru^4) - rd
            g = ru * (1 + self.k1 * ru ** 2 + self.k2 * ru ** 4) - rd
            dg = 1 + 3 * self.k1 * ru ** 2 + 5 * self.k2 * ru ** 4
            ru = ru - g / np.where(np.abs(dg) < 1e-9, 1e-9, dg)
        dg = 1 + 3 * self.k1 * ru ** 2 + 5 * self.k2 * ru ** 4
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(rd < 1e-12, 1.0, ru / rd)
        bad = (dg <= 0) | (ru < 0) | ~np.isfinite(ru)
        scale[bad] = np.nan
        return self.center + self.r_norm * xd * scale[:, None]

    def undistort_image(self, img, view="edges", out_size=None):
        """Brown model uses OpenCV's remap tables (cv2.initUndistortRectifyMap)."""
        w, h = out_size or self.image_size
        A = self.output_affine(view, (w, h))
        newK = A @ self.K  # normalised undistorted coords -> output pixels
        mx, my = cv2.initUndistortRectifyMap(self.K, self.dist_coeffs, None, newK, (w, h),
                                             cv2.CV_32FC1)
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), A

    def to_dict(self):
        d = super().to_dict()
        d.update({"k1": self.k1, "k2": self.k2})
        return d


# ==========================================================================
# Straightness cost
# ==========================================================================
def polyline_residuals(pts_u: np.ndarray, pts_d: np.ndarray) -> np.ndarray:
    """Signed TLS-line distances of undistorted points, rescaled to distorted pixels."""
    c, n = tls_line(pts_u)
    dist = (pts_u - c) @ n
    su = np.sqrt(((pts_u - c) ** 2).sum(1).mean())
    sd = np.sqrt(((pts_d - pts_d.mean(0)) ** 2).sum(1).mean())
    return dist * (sd / max(su, 1e-12))


def straightness_residuals(model: DistortionModel, polylines: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenated straightness residuals (px) of all polylines under ``model``."""
    out = []
    for pl in polylines:
        pd = as_points(pl)
        pu = model.undistort_points(pd)
        if not np.isfinite(pu).all():
            out.append(np.full(len(pd), 1e3))
            continue
        out.append(polyline_residuals(pu, pd))
    return np.concatenate(out) if out else np.zeros(0)


def per_line_rms(model: DistortionModel, polylines) -> List[float]:
    """RMS straightness residual of every polyline (px)."""
    return [float(np.sqrt(np.mean(straightness_residuals(model, [pl]) ** 2))) for pl in polylines]


# ==========================================================================
# Fitting
# ==========================================================================
@dataclass
class DistortionFit:
    """Result of a distortion fit."""

    model: DistortionModel
    rms_before: float
    rms_after: float
    lines_before: List[float]
    lines_after: List[float]
    param_std: List[float]
    n_lines: int
    n_points: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = self.model.to_dict()
        d.update({"rms_before_px": self.rms_before, "rms_after_px": self.rms_after,
                  "per_line_rms_before_px": self.lines_before,
                  "per_line_rms_after_px": self.lines_after,
                  "param_std": self.param_std, "n_lines": self.n_lines,
                  "n_points": self.n_points, "warnings": self.warnings})
        return d


def _line_coverage_warnings(polylines, model: DistortionModel, min_lines: int) -> List[str]:
    w = []
    if len(polylines) < min_lines:
        w.append(f"only {len(polylines)} straight line(s) marked; >= {min_lines} recommended, "
                 "spread over the frame and away from the centre")
    dists = []
    for pl in polylines:
        c, n = tls_line(as_points(pl))
        dists.append(abs((model.center - c) @ n) / model.r_norm)
    if dists and max(dists) < 0.1:
        w.append("all marked lines pass close to the image centre, where distortion is "
                 "unobservable; mark lines near the image borders")
    return w


def fit_distortion(polylines: Sequence, image_size: Sequence[int], model: str = "division",
                   fit_center: bool = False, loss: str = "linear", min_lines: int = 3
                   ) -> DistortionFit:
    """Fit a distortion model so the marked polylines become straight.

    Parameters
    ----------
    polylines : list of (N_i, 2) arrays of distorted pixel coordinates (N_i >= 3).
    image_size : (width, height).
    model : ``"division"`` (default), ``"brown"`` or ``"none"``.
    fit_center : also estimate the distortion centre (2 extra unknowns).
    """
    polylines = [as_points(p) for p in polylines if len(p) >= 3]
    base = DistortionModel(image_size)
    if model == "none" or not polylines:
        warn = [] if model == "none" else ["no polylines marked; distortion NOT corrected"]
        r = straightness_residuals(base, polylines)
        rms = float(np.sqrt(np.mean(r ** 2))) if len(r) else float("nan")
        per = per_line_rms(base, polylines)
        return DistortionFit(base, rms, rms, per, per, [], len(polylines),
                             int(sum(len(p) for p in polylines)), warn)

    c0, rn = base.center, base.r_norm
    n_core = 1 if model == "division" else 2

    def make(x):
        c = c0 + rn * x[n_core:n_core + 2] if fit_center else c0
        if model == "division":
            return DivisionModel(x[0], image_size, c, rn)
        return BrownModel(x[0], x[1], image_size, c, rn)

    def fun(x):
        return straightness_residuals(make(x), polylines)

    if model == "division":
        lo, hi = [-0.99], [1.0]
        # coarse 1-D scan to avoid a poor local minimum
        grid = np.linspace(-0.95, 0.9, 38)
        costs = [np.sum(fun(np.r_[g, np.zeros(2 if fit_center else 0)]) ** 2) for g in grid]
        x0 = [grid[int(np.argmin(costs))]]
    else:
        lo, hi = [-1.0, -1.0], [1.0, 1.0]
        x0 = [0.0, 0.0]
    if fit_center:
        lo += [-0.2, -0.2]
        hi += [0.2, 0.2]
        x0 += [0.0, 0.0]
    res = least_squares(fun, np.array(x0, float), bounds=(lo, hi), loss=loss, x_scale="jac")
    m = make(res.x)

    r0 = straightness_residuals(base, polylines)
    r1 = straightness_residuals(m, polylines)
    dof = max(len(r1) - len(res.x) - 2 * len(polylines), 1)  # 2 line params per polyline
    s2 = float(np.sum(r1 ** 2) / dof)
    try:
        cov = s2 * np.linalg.inv(res.jac.T @ res.jac)
        std = np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()
    except np.linalg.LinAlgError:
        std = [float("nan")] * len(res.x)

    warns = _line_coverage_warnings(polylines, m, min_lines)
    rms_after = float(np.sqrt(np.mean(r1 ** 2)))
    if rms_after > 1.5:
        warns.append(f"straightness residual after correction is {rms_after:.2f} px; check for "
                     "badly marked or genuinely curved edges, or try model=brown / fit_center")
    if model == "division" and (res.x[0] <= lo[0] + 1e-3 or res.x[0] >= hi[0] - 1e-3):
        warns.append(f"lambda hit its bound ({res.x[0]:.3f}); fit is unreliable")
    return DistortionFit(m, float(np.sqrt(np.mean(r0 ** 2))), rms_after,
                         per_line_rms(base, polylines), per_line_rms(m, polylines),
                         std, len(polylines), int(sum(len(p) for p in polylines)), warns)


def load_model(path) -> DistortionModel:
    """Load a distortion model saved by :meth:`DistortionFit.to_dict`."""
    import json
    with open(path, "r", encoding="utf-8") as fh:
        return DistortionModel.from_dict(json.load(fh))
