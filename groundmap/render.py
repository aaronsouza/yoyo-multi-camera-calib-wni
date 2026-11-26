"""Warp camera views onto the ground plane and blend them into a mosaic.

Each mosaic pixel is mapped mosaic -> ground -> undistorted image (via the
inverse ground map) -> distorted image (division/Brown model) and sampled
from the *original* frame with a single cv2.remap, so there is only one
resampling step.  Pixels on the wrong side of a camera's vanishing line, or
outside its frame, are invalid.  Blending weights = (local resolution in
image px per ground unit) x (feather towards the valid-region border), so the
camera that sees an area best dominates.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .distortion import DistortionModel
from .geometry import apply_homography, apply_homography_w, homography_jacobian_det

log = logging.getLogger(__name__)


@dataclass
class GroundGrid:
    """Raster definition: ground (x, y) -> mosaic pixel via ``A``."""

    A: np.ndarray            # 3x3 ground -> mosaic pixel
    size: Tuple[int, int]    # (width, height)
    extent: Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    px_per_unit: float


def visible_side_sign(F_img_to_ground: np.ndarray, image_pts: np.ndarray) -> float:
    """Sign of w (ground -> image) for points actually seen by the camera."""
    ground = apply_homography(F_img_to_ground, image_pts)
    _, w = apply_homography_w(np.linalg.inv(F_img_to_ground), ground)
    return float(np.sign(np.median(w)))


def camera_footprint(F: np.ndarray, model: DistortionModel, n: int = 40,
                     margin: float = 0.03) -> np.ndarray:
    """Ground positions of a dense grid of (distorted) image pixels, valid ones only."""
    w, h = model.image_size
    xs, ys = np.meshgrid(np.linspace(w * margin, w * (1 - margin), n),
                         np.linspace(h * margin, h * (1 - margin), n))
    pd = np.c_[xs.ravel(), ys.ravel()]
    pu = model.undistort_points(pd)
    ok = np.isfinite(pu).all(1)
    g = apply_homography(F, pu[ok])
    # keep points in front of the camera: ground -> image w must match the median sign
    _, wv = apply_homography_w(np.linalg.inv(F), g)
    good = np.isfinite(g).all(1) & (wv * np.sign(np.median(wv)) > 0)
    return g[good]


def make_grid(control_ground: np.ndarray, footprints: Sequence[np.ndarray], max_size: int = 2000,
              px_per_unit: Optional[float] = None, extent_factor: float = 0.35) -> GroundGrid:
    """Choose the mosaic extent: camera footprints clipped to the control bbox + margin."""
    c = control_ground[np.isfinite(control_ground).all(1)]
    lo, hi = c.min(0), c.max(0)
    span = np.maximum(hi - lo, 1e-6)
    clip_lo, clip_hi = lo - extent_factor * span, hi + extent_factor * span
    pts = [c]
    for fp in footprints:
        if len(fp):
            pts.append(np.clip(fp, clip_lo, clip_hi))
    allp = np.vstack(pts)
    xmin, ymin = allp.min(0)
    xmax, ymax = allp.max(0)
    if px_per_unit is None:
        px_per_unit = max_size / max(xmax - xmin, ymax - ymin)
    W = int(np.ceil((xmax - xmin) * px_per_unit)) + 1
    H = int(np.ceil((ymax - ymin) * px_per_unit)) + 1
    A = np.array([[px_per_unit, 0, -xmin * px_per_unit], [0, px_per_unit, -ymin * px_per_unit],
                  [0, 0, 1.0]])
    return GroundGrid(A, (W, H), (float(xmin), float(ymin), float(xmax), float(ymax)),
                      float(px_per_unit))


def warp_to_ground(img: np.ndarray, model: DistortionModel, F: np.ndarray, grid: GroundGrid,
                   side_sign: float, interp: int = cv2.INTER_LINEAR, tables=None
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp one camera to the mosaic grid.

    Returns (warped image, valid mask bool, resolution in image px per ground unit).
    ``tables`` (from :func:`ground_remap_tables`) avoids recomputing the mapping.
    """
    mx, my, valid, res = tables or ground_remap_tables(model, F, grid, side_sign)
    out = cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT)
    return out, valid, res


def ground_remap_tables(model: DistortionModel, F: np.ndarray, grid: GroundGrid,
                        side_sign: float):
    """(map_x, map_y, valid, resolution) for remapping a camera frame onto the grid."""
    W, H = grid.size
    xs, ys = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    mpx = np.c_[xs.ravel(), ys.ravel()]
    ground = apply_homography(np.linalg.inv(grid.A), mpx)
    Finv = np.linalg.inv(F)
    und, w = apply_homography_w(Finv, ground)
    valid = (w * side_sign > 0) & np.isfinite(und).all(1)
    dist = np.full_like(und, -1.0)
    dist[valid] = model.distort_points(und[valid])
    iw, ih = model.image_size
    valid &= np.isfinite(dist).all(1) & (dist[:, 0] >= 0) & (dist[:, 0] <= iw - 1) & \
        (dist[:, 1] >= 0) & (dist[:, 1] <= ih - 1)
    dist[~valid] = -1
    mx = dist[:, 0].reshape(H, W).astype(np.float32)
    my = dist[:, 1].reshape(H, W).astype(np.float32)
    res = np.zeros(len(ground))
    res[valid] = np.sqrt(np.abs(homography_jacobian_det(Finv, ground[valid])))
    return mx, my, valid.reshape(H, W), res.reshape(H, W)


def blend(warped: Dict[str, np.ndarray], valid: Dict[str, np.ndarray],
          resolution: Dict[str, np.ndarray], feather_px: int = 25) -> np.ndarray:
    """Resolution- and feather-weighted average of warped views."""
    acc, wsum = None, None
    for c, im in warped.items():
        v = valid[c].astype(np.uint8)
        feather = cv2.distanceTransform(v, cv2.DIST_L2, 3)
        wgt = np.minimum(feather / max(feather_px, 1), 1.0) * resolution[c] * v
        imf = im.astype(np.float64)
        wg = wgt[..., None] if imf.ndim == 3 else wgt
        acc = imf * wg if acc is None else acc + imf * wg
        wsum = wgt if wsum is None else wsum + wgt
    wsum_b = wsum[..., None] if acc.ndim == 3 else wsum
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(wsum_b > 0, acc / np.maximum(wsum_b, 1e-12), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def checkerboard_composite(a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray,
                           cell: int = 64) -> np.ndarray:
    """Alternate cells from two warped views - misalignment shows as broken edges."""
    H, W = va.shape
    yy, xx = np.mgrid[0:H, 0:W]
    pick_a = ((yy // cell + xx // cell) % 2 == 0)
    both = va & vb
    out = np.zeros_like(a)
    out[both & pick_a] = a[both & pick_a]
    out[both & ~pick_a] = b[both & ~pick_a]
    out[va & ~vb] = (a[va & ~vb] * 0.35).astype(a.dtype)
    out[vb & ~va] = (b[vb & ~va] * 0.35).astype(b.dtype)
    return out


def warp_mask(mask_img: np.ndarray, model: DistortionModel, F: np.ndarray, grid: GroundGrid,
              side_sign: float, tables=None) -> np.ndarray:
    """Warp a binary image-space mask (e.g. floor polygon) to the ground grid."""
    out, valid, _ = warp_to_ground(mask_img.astype(np.uint8) * 255, model, F, grid, side_sign,
                                   cv2.INTER_NEAREST, tables)
    return (out > 127) & valid


def polygons_to_mask(polygons, size: Tuple[int, int]) -> np.ndarray:
    """Rasterise image-space polygons ``[[[u,v],...], ...]`` into a bool mask (h, w)."""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    for poly in polygons or []:
        if len(poly) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)
