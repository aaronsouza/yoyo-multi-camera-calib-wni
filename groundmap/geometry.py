"""Shared projective-geometry helpers used by every stage of the pipeline.

Conventions
-----------
* 2-D points are ``(N, 2)`` float arrays in pixel (or ground) units.
* A homography ``H`` maps points ``x`` to ``x' ~ H x`` in homogeneous form.
* Image coordinates follow the OpenCV convention: ``u`` to the right,
  ``v`` downwards, origin at the top-left pixel corner.
"""
from __future__ import annotations

import itertools
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Basic conversions
# --------------------------------------------------------------------------
def as_points(pts) -> np.ndarray:
    """Return ``pts`` as a float64 ``(N, 2)`` array (accepts lists, (2,) arrays...)."""
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def to_homogeneous(pts) -> np.ndarray:
    """Append a column of ones: ``(N, 2) -> (N, 3)``."""
    p = as_points(pts)
    return np.hstack([p, np.ones((len(p), 1))])


def apply_homography(H: np.ndarray, pts) -> np.ndarray:
    """Map ``(N, 2)`` points through ``H`` and de-homogenise.

    Points mapped to (or past) the line at infinity become ``inf``/``nan``;
    callers that care should use :func:`apply_homography_w`.
    """
    ph = to_homogeneous(pts) @ np.asarray(H, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return ph[:, :2] / ph[:, 2:3]


def apply_homography_w(H: np.ndarray, pts) -> Tuple[np.ndarray, np.ndarray]:
    """Like :func:`apply_homography` but also return the homogeneous scale ``w``.

    The sign of ``w`` tells on which side of the vanishing line a point lies,
    which is how we detect "behind the camera" / "beyond the horizon".
    """
    ph = to_homogeneous(pts) @ np.asarray(H, float).T
    w = ph[:, 2].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return ph[:, :2] / ph[:, 2:3], w


def hartley_normalization(pts) -> np.ndarray:
    """Similarity ``T`` moving the centroid to 0 and the mean distance to sqrt(2).

    Hartley, "In defense of the eight-point algorithm", PAMI 1997.
    """
    p = as_points(pts)
    c = p.mean(axis=0)
    d = np.linalg.norm(p - c, axis=1).mean()
    s = np.sqrt(2.0) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def normalize_homography(H: np.ndarray) -> np.ndarray:
    """Scale ``H`` so that ``H[2,2] == 1`` (or unit Frobenius norm if that is ~0)."""
    H = np.asarray(H, float)
    if abs(H[2, 2]) > 1e-12 * np.linalg.norm(H):
        return H / H[2, 2]
    return H / np.linalg.norm(H)


def frobenius_normalize(H: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
    """Unit-Frobenius-norm ``H`` with a deterministic sign.

    The sign is chosen to agree with ``like`` (positive inner product) if given,
    otherwise so that the largest-magnitude entry is positive.
    """
    H = np.asarray(H, float)
    Hn = H / np.linalg.norm(H)
    if like is not None:
        if np.sum(Hn * like) < 0:
            Hn = -Hn
    elif Hn.flat[np.argmax(np.abs(Hn))] < 0:
        Hn = -Hn
    return Hn


# --------------------------------------------------------------------------
# Jacobians
# --------------------------------------------------------------------------
def homography_point_jacobian(H: np.ndarray, pts) -> np.ndarray:
    """d pi(H x) / d x for every point: ``(N, 2, 2)``."""
    p = to_homogeneous(pts)
    q = p @ H.T
    w = q[:, 2]
    x = q[:, 0] / w
    y = q[:, 1] / w
    J = np.empty((len(p), 2, 2))
    J[:, 0, 0] = (H[0, 0] - x * H[2, 0]) / w
    J[:, 0, 1] = (H[0, 1] - x * H[2, 1]) / w
    J[:, 1, 0] = (H[1, 0] - y * H[2, 0]) / w
    J[:, 1, 1] = (H[1, 1] - y * H[2, 1]) / w
    return J


def homography_param_jacobian(H: np.ndarray, pts) -> np.ndarray:
    """d pi(H x) / d vec(H) (row-major vec) for every point: ``(N, 2, 9)``."""
    p = to_homogeneous(pts)
    q = p @ H.T
    w = q[:, 2:3]
    x = q[:, 0:1] / w
    y = q[:, 1:2] / w
    J = np.zeros((len(p), 2, 9))
    J[:, 0, 0:3] = p / w
    J[:, 0, 6:9] = -x * p / w
    J[:, 1, 3:6] = p / w
    J[:, 1, 6:9] = -y * p / w
    return J


def homography_jacobian_det(H: np.ndarray, pts) -> np.ndarray:
    """Determinant of the local Jacobian of the projective map at each point.

    For x' = pi(H x) the closed form is det(H) / w^3 (with w = h3 . x~).
    Its magnitude is the local area magnification; its sign gives orientation.
    """
    p = to_homogeneous(pts)
    w = p @ H[2]
    return np.linalg.det(H) / w ** 3


# --------------------------------------------------------------------------
# Point-set quality checks (used by clicker and validation)
# --------------------------------------------------------------------------
def spread_ratio(pts) -> float:
    """Ratio s2/s1 of the singular values of the centred points (0 = collinear)."""
    p = as_points(pts)
    if len(p) < 3:
        return 0.0
    s = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
    return float(s[1] / s[0]) if s[0] > 1e-12 else 0.0


def convex_hull_area(pts) -> float:
    """Area of the convex hull of the points (0 for fewer than 3 points)."""
    p = as_points(pts)
    if len(p) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(p.astype(np.float32))))


def convex_hull(pts) -> np.ndarray:
    """Convex hull vertices ``(M, 2)``."""
    p = as_points(pts)
    if len(p) < 3:
        return p.copy()
    return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2).astype(float)


def points_in_polygon(pts, polygon) -> np.ndarray:
    """Boolean mask: which points lie inside (or on) a polygon."""
    from matplotlib.path import Path as MplPath
    p = as_points(pts)
    poly = as_points(polygon)
    if len(poly) < 3 or len(p) == 0:
        return np.zeros(len(p), bool)
    ok = np.isfinite(p).all(1)
    out = np.zeros(len(p), bool)
    out[ok] = MplPath(poly).contains_points(p[ok], radius=1e-9)
    return out


def two_view_reprojection(Ga: np.ndarray, Gb: np.ndarray, ua, ub, iters: int = 10) -> np.ndarray:
    """Optimal-ground-point reprojection residuals for a 2-view match.

    ``Ga``/``Gb`` map ground -> image a / b.  Finds X minimising
    |pi(Ga X) - ua|^2 + |pi(Gb X) - ub|^2 (Gauss-Newton) and returns the RMS
    of the four residual components per match: under isotropic click noise this
    is ~sigma wherever the points are, unlike one-directional transfer error.
    """
    ua, ub = as_points(ua), as_points(ub)
    Ha, Hb = np.linalg.inv(Ga), np.linalg.inv(Gb)
    X = 0.5 * (apply_homography(Ha, ua) + apply_homography(Hb, ub))
    for _ in range(iters):
        ra = apply_homography(Ga, X) - ua
        rb = apply_homography(Gb, X) - ub
        Ja = homography_point_jacobian(Ga, X)
        Jb = homography_point_jacobian(Gb, X)
        JtJ = np.einsum("nki,nkj->nij", Ja, Ja) + np.einsum("nki,nkj->nij", Jb, Jb)
        Jtr = np.einsum("nki,nk->ni", Ja, ra) + np.einsum("nki,nk->ni", Jb, rb)
        dX = np.linalg.solve(JtJ + 1e-12 * np.eye(2), Jtr[..., None])[..., 0]
        X = X - dX
    ra = apply_homography(Ga, X) - ua
    rb = apply_homography(Gb, X) - ub
    return np.sqrt((np.sum(ra ** 2, 1) + np.sum(rb ** 2, 1)) / 4.0)


def point_set_warnings(pts, image_size: Sequence[int] | None = None, min_points: int = 4,
                       collinear_thresh: float = 0.15, cluster_frac: float = 0.05,
                       label: str = "") -> List[str]:
    """Human-readable warnings for a set of correspondence points.

    * too few points for a homography,
    * nearly collinear (global spread ratio, plus every triple when n <= 6),
    * clustered (convex hull covers less than ``cluster_frac`` of the image).
    """
    p = as_points(pts)
    pre = f"{label}: " if label else ""
    out: List[str] = []
    n = len(p)
    if n < min_points:
        out.append(f"{pre}only {n} point(s); need >= {min_points} (8+ recommended)")
        return out
    r = spread_ratio(p)
    if r < collinear_thresh:
        out.append(f"{pre}points are nearly collinear (spread ratio {r:.3f} < {collinear_thresh})")
    if n <= 6:
        diag2 = np.ptp(p, axis=0) @ np.ptp(p, axis=0) + 1e-12
        for i, j, k in itertools.combinations(range(n), 3):
            a = 0.5 * abs(np.cross(p[j] - p[i], p[k] - p[i]))
            if a / diag2 < 0.01:
                out.append(f"{pre}points {i},{j},{k} are nearly collinear")
    if image_size is not None:
        frac = convex_hull_area(p) / float(image_size[0] * image_size[1])
        if frac < cluster_frac:
            out.append(f"{pre}points are clustered (hull covers {100 * frac:.1f}% of image); "
                       "spread them over the floor")
    return out


# --------------------------------------------------------------------------
# Similarity alignment and uncertainty ellipses
# --------------------------------------------------------------------------
def umeyama(src, dst, with_scale: bool = True, allow_reflection: bool = False) -> np.ndarray:
    """Least-squares similarity (Umeyama 1991) mapping ``src`` onto ``dst``.

    Returns the 3x3 matrix ``S`` with ``dst ~ S src``.
    """
    a = as_points(src)
    b = as_points(dst)
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    C = B.T @ A / len(a)
    U, D, Vt = np.linalg.svd(C)
    E = np.eye(2)
    if not allow_reflection and np.linalg.det(U @ Vt) < 0:
        E[1, 1] = -1
    R = U @ E @ Vt
    var_a = (A ** 2).sum() / len(a)
    s = (D * np.diag(E)).sum() / var_a if with_scale and var_a > 0 else 1.0
    t = mb - s * R @ ma
    S = np.eye(3)
    S[:2, :2] = s * R
    S[:2, 2] = t
    return S


def ellipse_from_cov(cov: np.ndarray, nsigma: float = 1.0) -> Tuple[float, float, float]:
    """Semi-axes (a >= b) and orientation (deg, of the major axis) of a 2x2 covariance."""
    cov = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0, None)
    a = nsigma * np.sqrt(vals[1])
    b = nsigma * np.sqrt(vals[0])
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return float(a), float(b), float(ang)


CHI2_2DOF_95 = 5.991464547107979  # chi-square quantile for a 95 % 2-D ellipse


def line_through(p, q) -> np.ndarray:
    """Homogeneous line through two points."""
    return np.cross(np.r_[p, 1.0], np.r_[q, 1.0])


def tls_line(pts) -> Tuple[np.ndarray, np.ndarray]:
    """Total-least-squares line: (centroid, unit normal)."""
    p = as_points(pts)
    c = p.mean(0)
    _, _, Vt = np.linalg.svd(p - c)
    return c, Vt[1]


def chain(mats: Iterable[np.ndarray]) -> np.ndarray:
    """Matrix product of a sequence (left-most applied last)."""
    out = np.eye(3)
    for m in mats:
        out = out @ m
    return out
