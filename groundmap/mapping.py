"""Public mapping API for downstream use (e.g. person tracking).

    from groundmap.mapping import GroundMapper
    gm = GroundMapper("out")
    p = gm.image_to_ground("main_entry", 812.0, 640.0)
    p.x, p.y, p.cov, p.ellipse_95, p.inside_control_hull

Uncertainty
-----------
If ``validate`` has been run, ``out/mc_maps.npz`` holds Monte Carlo samples of
every camera's full image->ground map (click noise propagated through the
joint bundle adjustment and the rectification, gauge-aligned to the nominal
solution).  The query point's own click noise (``sigma_px``) is added on top.
Without samples only the query-click noise is propagated (first order), and
``map_uncertainty_included`` is False.

The scale uncertainty of the human-height method (~5-10 %) is NOT inside the
ellipse; it is a common factor reported in maps.json / the validation report.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .distortion import DistortionModel
from .geometry import (CHI2_2DOF_95, apply_homography, apply_homography_w, as_points,
                       ellipse_from_cov, homography_point_jacobian, points_in_polygon)
from .io_utils import load_json

log = logging.getLogger(__name__)


@dataclass
class GroundPoint:
    """Result of :meth:`GroundMapper.image_to_ground`."""

    x: float
    y: float
    cov: np.ndarray              # 2x2, ground units^2
    ellipse_1sigma: Tuple[float, float, float]   # (a, b, angle_deg)
    ellipse_95: Tuple[float, float, float]
    inside_control_hull: bool    # False => extrapolating beyond clicked points
    map_uncertainty_included: bool
    units: str


@dataclass
class ImagePoint:
    """Result of :meth:`GroundMapper.ground_to_image` (distorted pixels by default)."""

    u: float
    v: float
    cov: np.ndarray
    ellipse_1sigma: Tuple[float, float, float]
    visible: bool                # inside the frame and in front of the camera


class GroundMapper:
    """Loads ``out/maps.json`` (+ optional MC samples) and maps points both ways."""

    def __init__(self, out_dir: str = "out"):
        self.out = Path(out_dir)
        maps = load_json(self.out / "maps.json")
        if maps is None:
            raise FileNotFoundError(f"{self.out / 'maps.json'} not found; run the pipeline first")
        self.units = maps["units"]
        self.disconnected = maps.get("disconnected", [])
        self.F: Dict[str, np.ndarray] = {}
        self.models: Dict[str, DistortionModel] = {}
        self.hull: Dict[str, np.ndarray] = {}
        self.side: Dict[str, float] = {}
        for c, d in maps["cameras"].items():
            self.F[c] = np.array(d["H_img_to_ground"])
            self.models[c] = DistortionModel.from_dict(d["distortion"])
            self.hull[c] = np.array(d["control_hull_ground"], float).reshape(-1, 2)
            hi = np.array(d["control_hull_image"], float).reshape(-1, 2)
            if len(hi):
                _, w = apply_homography_w(np.linalg.inv(self.F[c]),
                                          apply_homography(self.F[c], hi))
                self.side[c] = float(np.sign(np.median(w)))
            else:
                self.side[c] = 1.0
        self.samples: Dict[str, np.ndarray] = {}
        mc = self.out / "mc_maps.npz"
        if mc.exists():
            z = np.load(mc)
            self.samples = {c: z[c] for c in z.files if c in self.F}

    @property
    def cameras(self):
        return sorted(self.F)

    def _check(self, cam):
        if cam in self.disconnected or cam not in self.F:
            raise KeyError(f"camera {cam!r} is not placed in the common map "
                           f"(disconnected: {self.disconnected})")

    # ------------------------------------------------------------------
    def image_to_ground_many(self, cam: str, uv, sigma_px: float = 1.5, distorted: bool = True,
                             seed: int = 0):
        """Vectorised version: returns (xy (N,2), cov (N,2,2), inside_hull (N,))."""
        self._check(cam)
        p = as_points(uv)
        m = self.models[cam]
        pu = m.undistort_points(p) if distorted else p
        F = self.F[cam]
        xy = apply_homography(F, pu)
        S = self.samples.get(cam)
        if S is not None and len(S) > 1:
            rng = np.random.default_rng(seed)
            n = len(S)
            outs = np.empty((n, len(p), 2))
            for s in range(n):
                q = p + sigma_px * rng.standard_normal(p.shape)
                qu = m.undistort_points(q) if distorted else q
                outs[s] = apply_homography(S[s], qu)
            d = outs - outs.mean(0)
            cov = np.einsum("snI,snJ->nIJ", d, d) / (n - 1)
        else:
            # first order: click noise through undistortion (numeric) and the homography
            J = homography_point_jacobian(F, pu)
            if distorted:
                eps = 0.5
                Ju = np.empty((len(p), 2, 2))
                for k in range(2):
                    dd = np.zeros(2)
                    dd[k] = eps
                    Ju[:, :, k] = (m.undistort_points(p + dd) - m.undistort_points(p - dd)) / (2 * eps)
                J = J @ Ju
            cov = sigma_px ** 2 * J @ np.transpose(J, (0, 2, 1))
        inside = points_in_polygon(xy, self.hull[cam]) if len(self.hull[cam]) >= 3 \
            else np.zeros(len(p), bool)
        return xy, cov, inside

    def image_to_ground(self, cam: str, u: float, v: float, sigma_px: float = 1.5,
                        distorted: bool = True) -> GroundPoint:
        """Map one clicked/detected pixel (distorted by default) to the ground plane."""
        xy, cov, inside = self.image_to_ground_many(cam, [[u, v]], sigma_px, distorted)
        a, b, ang = ellipse_from_cov(cov[0])
        k = np.sqrt(CHI2_2DOF_95)
        if not inside[0]:
            log.debug("%s (%.1f, %.1f) is outside the control-point hull: extrapolation", cam, u, v)
        return GroundPoint(float(xy[0, 0]), float(xy[0, 1]), cov[0], (a, b, ang),
                           (k * a, k * b, ang), bool(inside[0]), cam in self.samples, self.units)

    def ground_to_image(self, cam: str, x: float, y: float, distorted: bool = True) -> ImagePoint:
        """Project a ground point into a camera (distorted pixels by default)."""
        self._check(cam)
        Finv = np.linalg.inv(self.F[cam])
        pu, w = apply_homography_w(Finv, [[x, y]])
        m = self.models[cam]
        p = m.distort_points(pu) if distorted else pu
        S = self.samples.get(cam)
        cov = np.zeros((2, 2))
        if S is not None and len(S) > 1:
            q = np.array([apply_homography(np.linalg.inv(s), [[x, y]])[0] for s in S])
            if distorted:
                q = m.distort_points(q)
            q = q[np.isfinite(q).all(1)]
            if len(q) > 1:
                cov = np.cov(q.T)
        W, H = m.image_size
        vis = bool(w[0] * self.side[cam] > 0 and np.isfinite(p).all()
                   and 0 <= p[0, 0] < W and 0 <= p[0, 1] < H)
        return ImagePoint(float(p[0, 0]), float(p[0, 1]), cov, ellipse_from_cov(cov), vis)


_DEFAULT: Optional[GroundMapper] = None


def _default(out_dir: str = "out") -> GroundMapper:
    global _DEFAULT
    if _DEFAULT is None or _DEFAULT.out != Path(out_dir):
        _DEFAULT = GroundMapper(out_dir)
    return _DEFAULT


def image_to_ground(cam_id: str, u: float, v: float, sigma_px: float = 1.5,
                    out_dir: str = "out") -> GroundPoint:
    """Module-level convenience wrapper around :meth:`GroundMapper.image_to_ground`."""
    return _default(out_dir).image_to_ground(cam_id, u, v, sigma_px)


def ground_to_image(cam_id: str, x: float, y: float, out_dir: str = "out") -> ImagePoint:
    """Module-level convenience wrapper around :meth:`GroundMapper.ground_to_image`."""
    return _default(out_dir).ground_to_image(cam_id, x, y)
