"""Metric rectification and (optional) absolute scale of the common ground frame.

Rectification (Liebowitz & Zisserman, CVPR 1998)
-----------------------------------------------
The common frame from joint_solver.py is a *projective* image of the floor.
We write the rectifying homography as a stratified product::

    H_r = H_A(alpha, beta) . H_P(l1, l2) . T

    H_P = [[1,0,0],[0,1,0],[l1,l2,1]]            (vanishing line -> infinity)
    H_A = [[1/beta, -alpha/beta, 0],[0,1,0],[0,0,1]]   (circular points -> (1, +-i, 0))

with ``T`` a Hartley normalisation of the constraint points.  These 4
unknowns are exactly what separates a projective from a similarity frame.
They are fitted with scipy least_squares to *shape* constraints clicked by the
user on the floor (no numbers are ever entered):

* ``right_angle``  (3 pts A,O,B)  : cos(AOB) = 0
* ``perpendicular`` (4 pts P1P2, P3P4) : directions orthogonal
* ``parallel``     (4 pts)         : directions parallel
* ``square``       (4 corners)     : 4 right angles + equal adjacent sides
* ``rectangle``    (4 corners)     : 4 right angles
* ``equal_length`` (4 pts)         : |P1P2| = |P3P4|
* tile grids (rows x cols corners): every cell is a square

Initialisation: the linear "metric rectification II" of Hartley & Zisserman
(sec. 2.7.3, l^T C*_inf m = 0 for orthogonal line pairs) when >= 5 orthogonal
pairs exist, plus a multistart grid over the vanishing line.

The result is correct up to a similarity.  The gauge is then fixed: dominant
floor direction -> x axis, top view not mirrored (y down, like an image),
origin at the min corner of the control points, and the unit is the mean
tile/square side if squares were marked ("tile units"), otherwise arbitrary.

Refinement: ``refine_with_shapes`` finally adjusts the camera homographies and
the 4 rectification unknowns together, so shapes marked in any camera also
correct that camera's alignment (``metric.refine_cameras``).

Scale
-----
Absolute scale cannot be recovered from images of a plane alone.  The only
source allowed here is the human-height assumption: with >= 10 people's head
and foot points clicked (or proposed by a pose model and confirmed), the
camera is recovered from the metric ground homography (focal length from
Zhang's two constraints, principal point = image centre, square pixels),
each person's height is triangulated in map units, and the map is scaled so
the mean height equals 1.7 m.  This carries roughly 5-10 % uncertainty.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .geometry import (apply_homography, apply_homography_w, as_points, hartley_normalization,
                       homography_jacobian_det)

log = logging.getLogger(__name__)

N_POINTS = {"right_angle": 3, "perpendicular": 4, "parallel": 4, "square": 4,
            "rectangle": 4, "equal_length": 4}


# --------------------------------------------------------------------------
# Constraint residuals
# --------------------------------------------------------------------------
def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def _sin(a, b):
    return float((a[0] * b[1] - a[1] * b[0]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def constraint_residuals(ctype: str, P: np.ndarray) -> List[float]:
    """Shape residuals of one constraint given its points in a metric frame."""
    if ctype == "right_angle":
        return [_cos(P[0] - P[1], P[2] - P[1])]
    if ctype == "perpendicular":
        return [_cos(P[1] - P[0], P[3] - P[2])]
    if ctype == "parallel":
        return [_sin(P[1] - P[0], P[3] - P[2])]
    if ctype == "equal_length":
        return [np.log(np.linalg.norm(P[1] - P[0]) / np.linalg.norm(P[3] - P[2]))]
    if ctype in ("square", "rectangle"):
        r = [_cos(P[(i - 1) % 4] - P[i], P[(i + 1) % 4] - P[i]) for i in range(4)]
        if ctype == "square":
            r.append(np.log(np.linalg.norm(P[1] - P[0]) / np.linalg.norm(P[2] - P[1])))
            r.append(np.log(np.linalg.norm(P[3] - P[2]) / np.linalg.norm(P[0] - P[3])))
        return r
    raise ValueError(f"unknown constraint type {ctype!r}")


def grid_to_squares(rows: int, cols: int, pts) -> List[Tuple[str, np.ndarray]]:
    """Split a row-major tile-corner grid into its square cells."""
    P = as_points(pts).reshape(rows, cols, 2)
    out = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            out.append(("square", np.array([P[i, j], P[i, j + 1], P[i + 1, j + 1], P[i + 1, j]])))
    return out


def constraint_edges(ctype: str, P: np.ndarray) -> List[np.ndarray]:
    """Segments (as direction vectors) that should align with floor axes."""
    if ctype == "right_angle":
        return [P[0] - P[1], P[2] - P[1]]
    if ctype in ("perpendicular", "parallel"):
        return [P[1] - P[0], P[3] - P[2]]
    if ctype in ("square", "rectangle"):
        return [P[(i + 1) % 4] - P[i] for i in range(4)]
    return []


# --------------------------------------------------------------------------
# Parameterisation
# --------------------------------------------------------------------------
def rect_matrix(params: np.ndarray, T: np.ndarray) -> np.ndarray:
    """H_r = H_A(alpha, beta) H_P(l1, l2) T  with params = (l1, l2, alpha, log beta)."""
    l1, l2, a, lb = params
    b = np.exp(lb)
    HP = np.array([[1, 0, 0], [0, 1, 0], [l1, l2, 1.0]])
    HA = np.array([[1 / b, -a / b, 0], [0, 1, 0], [0, 0, 1.0]])
    return HA @ HP @ T


def params_from_matrix(Hr: np.ndarray, T: np.ndarray) -> Optional[np.ndarray]:
    """Inverse of :func:`rect_matrix` up to a similarity (None if degenerate)."""
    R = Hr @ np.linalg.inv(T)
    l = R[2]
    if abs(l[2]) < 1e-12:
        return None
    l = l / l[2]
    HP = np.array([[1, 0, 0], [0, 1, 0], [l[0], l[1], 1.0]])
    A = R @ np.linalg.inv(HP)
    A = A / A[2, 2]
    M = A[:2, :2]
    Q, Rt = np.linalg.qr(M)
    D = np.diag(np.sign(np.diag(Rt)))
    Rt = D @ Rt
    if Rt[0, 0] <= 0 or Rt[1, 1] <= 0:
        return None
    beta = Rt[1, 1] / Rt[0, 0]
    alpha = -beta * Rt[0, 1] / Rt[1, 1]
    return np.array([l[0], l[1], alpha, np.log(beta)])


def linear_init(cons: Sequence[Tuple[str, np.ndarray]]) -> Optional[np.ndarray]:
    """H&Z 2.7.3: conic dual to the circular points from >= 5 orthogonal line pairs.

    Returns a rectifying homography (image -> metric, up to similarity) or None.
    """
    rows = []
    for ctype, P in cons:
        pairs = []
        if ctype == "right_angle":
            pairs = [((P[1], P[0]), (P[1], P[2]))]
        elif ctype == "perpendicular":
            pairs = [((P[0], P[1]), (P[2], P[3]))]
        elif ctype in ("square", "rectangle"):
            pairs = [((P[i], P[(i - 1) % 4]), (P[i], P[(i + 1) % 4])) for i in range(4)]
            if ctype == "square":
                pairs.append(((P[0], P[2]), (P[1], P[3])))   # diagonals of a square are orthogonal
        for (a, b), (c, d) in pairs:
            l = np.cross(np.r_[a, 1], np.r_[b, 1])
            m = np.cross(np.r_[c, 1], np.r_[d, 1])
            l, m = l / np.linalg.norm(l), m / np.linalg.norm(m)
            rows.append([l[0] * m[0], (l[0] * m[1] + l[1] * m[0]) / 2, l[1] * m[1],
                         (l[0] * m[2] + l[2] * m[0]) / 2, (l[1] * m[2] + l[2] * m[1]) / 2,
                         l[2] * m[2]])
    if len(rows) < 5:
        return None
    _, _, Vt = np.linalg.svd(np.array(rows))
    a, b, c, d, e, f = Vt[-1]
    C = np.array([[a, b / 2, d / 2], [b / 2, c, e / 2], [d / 2, e / 2, f]])
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(-np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]
    if vals[0] + vals[1] < 0:
        vals = -vals
    if vals[0] <= 0 or vals[1] <= 0:
        return None
    H = vecs @ np.diag([np.sqrt(vals[0]), np.sqrt(vals[1]), 1.0])
    return np.linalg.inv(H)


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------
@dataclass
class RectifyResult:
    """Metric rectification of the common frame (before the gauge similarity)."""

    H_r: np.ndarray                   # common -> metric (up to similarity)
    params: np.ndarray
    T: np.ndarray
    n_constraints: int
    n_residuals: int
    angle_err_deg: Dict[str, float]   # rms / max of right-angle type residuals
    ratio_err_pct: Dict[str, float]
    condition: float
    warnings: List[str] = field(default_factory=list)


def _residual_fn(cons, T, pts_all):
    def fun(p):
        H = rect_matrix(p, T)
        r = []
        for ctype, P in cons:
            Q, w = apply_homography_w(H, P)
            r.extend(constraint_residuals(ctype, Q))
        _, w = apply_homography_w(H, pts_all)
        pen = 100.0 * np.clip(0.05 - w, 0, None)   # keep every point on the visible side
        return np.nan_to_num(np.r_[r, pen], nan=10.0, posinf=10.0, neginf=-10.0)
    return fun


def fit_rectification(cons: Sequence[Tuple[str, np.ndarray]], multistart: bool = True,
                      init_params: Optional[np.ndarray] = None,
                      T: Optional[np.ndarray] = None) -> RectifyResult:
    """Fit H_r from constraints already expressed in the common frame."""
    cons = [(t, as_points(P)) for t, P in cons]
    for t, P in cons:
        if len(P) != N_POINTS[t]:
            raise ValueError(f"{t} needs {N_POINTS[t]} points, got {len(P)}")
    pts_all = np.vstack([P for _, P in cons])
    if T is None:
        T = hartley_normalization(pts_all)
    fun = _residual_fn(cons, T, pts_all)
    n_res = len(fun(np.zeros(4))) - len(pts_all)
    warns = []
    if n_res < 4:
        warns.append(f"only {n_res} independent shape residuals; rectification needs >= 4 "
                     "(e.g. two squares/tiles in different parts of the floor)")

    def solve(p0):
        try:
            return least_squares(fun, p0, method="trf", x_scale=1.0, max_nfev=400)
        except Exception:  # pragma: no cover - numerical failures on bad starts
            return None

    best = None
    if init_params is not None:
        best = solve(np.asarray(init_params, float))
    else:
        cons_n = [(t, apply_homography(T, P)) for t, P in cons]
        Hl = linear_init(cons_n)
        p0 = params_from_matrix(Hl @ T, T) if Hl is not None else None
        if p0 is not None:
            best = solve(p0)
        # multistart only when the linear start is missing or leaves large residuals
        good = best is not None and np.sqrt(2 * best.cost / max(n_res, 1)) < 0.05
        if (multistart and not good) or best is None:
            for l1 in np.linspace(-1.2, 1.2, 7):
                for l2 in np.linspace(-1.2, 1.2, 7):
                    r = solve(np.array([l1, l2, 0.0, 0.0]))
                    if r is not None and (best is None or r.cost < best.cost):
                        best = r
    p = best.x
    H = rect_matrix(p, T)
    J = best.jac
    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    if sv[-1] / sv[0] < 1e-4:
        warns.append("rectification is ill-conditioned (some of the 4 unknowns are not "
                     "constrained); add right angles / squares in other floor areas")

    a_st, r_st = _shape_stats(cons, H)
    if a_st and a_st["rms"] > 3.0:
        warns.append(f"right-angle residual RMS {a_st['rms']:.1f} deg after rectification; "
                     "check the marked constraints (are they really square/perpendicular?)")
    return RectifyResult(H, p, T, len(cons), n_res, a_st, r_st, cond, warns)


def _shape_stats(cons, H) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(angle errors in degrees, side-ratio errors in percent) of the constraints under H."""
    ang, rat = [], []
    for ctype, P in cons:
        Q = apply_homography(H, P)
        rr = constraint_residuals(ctype, Q)
        if ctype in ("right_angle", "perpendicular", "rectangle"):
            ang += [np.degrees(np.arcsin(min(1, abs(x)))) for x in rr]
        elif ctype == "square":
            ang += [np.degrees(np.arcsin(min(1, abs(x)))) for x in rr[:4]]
            rat += [100 * (np.exp(abs(x)) - 1) for x in rr[4:]]
        elif ctype == "parallel":
            ang += [np.degrees(np.arcsin(min(1, abs(x)))) for x in rr]
        else:
            rat += [100 * (np.exp(abs(x)) - 1) for x in rr]

    def st(v):
        return {"rms": float(np.sqrt(np.mean(np.square(v)))), "max": float(np.max(v))} if v else {}
    return st(ang), st(rat)


def evaluate_rectification(cons: Sequence[Tuple[str, np.ndarray]], H_r: np.ndarray,
                           before: RectifyResult) -> RectifyResult:
    """RectifyResult for a refined ``H_r`` (constraints re-expressed in the refined common frame)."""
    a_st, r_st = _shape_stats(cons, H_r)
    warns = [w for w in before.warnings if "right-angle residual" not in w]
    if a_st and a_st["rms"] > 3.0:
        warns.append(f"right-angle residual RMS {a_st['rms']:.1f} deg after refinement; "
                     "check the marked constraints (are they really square/perpendicular?)")
    p = params_from_matrix(H_r, before.T)
    return RectifyResult(H_r, before.params if p is None else p, before.T, before.n_constraints,
                         before.n_residuals, a_st, r_st, before.condition, warns)


# --------------------------------------------------------------------------
# Joint refinement: camera alignment + floor shape
# --------------------------------------------------------------------------
def transfer_residuals(G: np.ndarray, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Whitened (first-order, noise in both images) residuals of Q ~ G P, px."""
    h = 1e-2
    f = apply_homography(G, P)
    e = f - Q
    jx = (apply_homography(G, P + [h, 0]) - f) / h
    jy = (apply_homography(G, P + [0, h]) - f) / h
    s11 = 1 + jx[:, 0] ** 2 + jy[:, 0] ** 2
    s12 = jx[:, 0] * jx[:, 1] + jy[:, 0] * jy[:, 1]
    s22 = 1 + jx[:, 1] ** 2 + jy[:, 1] ** 2
    l11 = np.sqrt(s11)
    l21 = s12 / l11
    y = e[:, 0] / l11
    return np.r_[y, (e[:, 1] - l21 * y) / np.sqrt(np.maximum(s22 - l21 ** 2, 1e-12))]


def refine_with_shapes(H: Dict[str, np.ndarray], ref: str, matches: Sequence[Dict],
                       cons: Sequence[Tuple[str, str, np.ndarray]], params: np.ndarray, T: np.ndarray,
                       sigma_px: float = 1.5, sigma_shape: float = 0.03,
                       equal_squares: bool = True, max_nfev: int = 300,
                       centers: Optional[Dict[str, np.ndarray]] = None
                       ) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[str]]:
    """Refine every camera->common homography and the rectification together.

    Rectification alone cannot repair a camera alignment that bends away from the clicks.
    Here the matches (px / ``sigma_px``) and the shapes marked in *all* cameras
    (``sigma_shape``: radians, log side ratios) are fitted at once (soft-L1).

    ``cons``: (camera, type, undistorted px).  ``equal_squares``: every marked square is one
    floor tile, so all have the same side; dropped with a warning if the sides differ by
    more than a third after a fit to the shapes alone.
    ``centers`` (principal points): also require every map to be a possible view of a real
    camera with square pixels, i.e. the two focal-length equations must agree.  Returns (H, H_r, warnings).
    """
    cams = [c for c in sorted(H) if c != ref]
    cons = [c for c in cons if c[0] in H]
    warns: List[str] = []
    pairs: Dict[Tuple[str, str], List[Dict]] = {}
    for m in matches:
        if m["cam_a"] in H and m["cam_b"] in H:
            pairs.setdefault((m["cam_a"], m["cam_b"]), []).append(m)
    data = {k: (np.vstack([m["uv_a"] for m in v]), np.vstack([m["uv_b"] for m in v]))
            for k, v in pairs.items()}
    wts = {k: np.tile([float(m.get("weight", 1.0)) for m in v], 2) for k, v in pairs.items()}
    px = {c: np.vstack([p for (a, b), (P, Q) in data.items() for p, k in ((P, a), (Q, b)) if k == c]
                       + [P for k, _, P in cons if k == c]) for c in H}
    N = {c: hartley_normalization(px[c]) for c in H}
    # local 8-parameter update of every non-reference camera, in normalised coordinates
    B = {c: T @ H[c] @ np.linalg.inv(N[c]) for c in cams}
    Ti = np.linalg.inv(T)

    def unpack(x):
        out = {ref: H[ref]}
        for j, c in enumerate(cams):
            D = np.r_[x[8 * j:8 * j + 8], 0.0].reshape(3, 3)
            out[c] = Ti @ B[c] @ (np.eye(3) + D) @ N[c]
        return out, rect_matrix(x[8 * len(cams):], T)

    def sides(Hs, Hr):
        return np.array([np.log(np.mean([np.linalg.norm(e) for e in
                                         constraint_edges(t, apply_homography(Hr @ Hs[c], P))]))
                         for c, t, P in cons if t == "square"])

    n_sq = sum(t == "square" for _, t, _ in cons)
    side = {c: np.sign(np.median(apply_homography_w(rect_matrix(params, T) @ H[c], px[c])[1]))
            for c in H}

    def fun(x, equal):
        Hs, Hr = unpack(x)
        r = [wts[(a, b)] * transfer_residuals(np.linalg.inv(Hs[b]) @ Hs[a], P, Q) / sigma_px
             for (a, b), (P, Q) in data.items()]
        for c, t, P in cons:
            r.append(np.array(constraint_residuals(t, apply_homography(Hr @ Hs[c], P))) / sigma_shape)
        if equal:
            s = sides(Hs, Hr)
            r.append((s - s.mean()) / sigma_shape)
        for c in centers or {}:                         # one focal length per camera
            if c in H:
                G = np.linalg.inv(Hr @ Hs[c])
                h1 = G[:, 0] + 1j * G[:, 1]
                z = h1[2]
                h1 = h1[:2] - np.asarray(centers[c]) * z
                A, B = (h1 @ h1), z * z
                r.append(np.array([np.imag(np.conj(A) * B) / (abs(A) * abs(B) + 1e-300)]) / sigma_shape)
        for c in H:                                     # keep every click on the visible side
            w = apply_homography_w(Hr @ Hs[c], px[c])[1] * side[c]
            r.append(100.0 * np.clip(0.02 - w, 0, None))
        return np.clip(np.nan_to_num(np.concatenate(r), nan=1e3), -1e3, 1e3)

    def solve(x, equal):
        return least_squares(fun, x, args=(equal,), loss="soft_l1", x_scale="jac", max_nfev=max_nfev,
                             ftol=1e-9, xtol=1e-9, gtol=1e-9).x

    x = solve(np.r_[np.zeros(8 * len(cams)), params], False)
    if equal_squares and n_sq > 1:
        d = np.ptp(sides(*unpack(x)))          # sizes are judged only once the shapes are right
        if d > np.log(4 / 3):
            warns.append(f"marked squares differ in size by {100 * (np.exp(d) - 1):.0f} %; "
                         "they are not assumed to be equal tiles")
        else:
            x = solve(x, True)
    Hs, Hr = unpack(x)
    return {c: h / h[2, 2] for c, h in Hs.items()}, Hr, warns


# --------------------------------------------------------------------------
# Gauge (similarity) choice
# --------------------------------------------------------------------------
def gauge_similarity(H_r: np.ndarray, cons: Sequence[Tuple[str, np.ndarray]],
                     control_common: np.ndarray, H_ref_to_common: np.ndarray,
                     ref_points_img: np.ndarray) -> Tuple[np.ndarray, str]:
    """Similarity S so that the final map is axis-aligned, not mirrored, positive.

    Returns (S, unit_label).
    """
    edges, sides = [], []
    for ctype, P in cons:
        Q = apply_homography(H_r, P)
        for e in constraint_edges(ctype, Q):
            edges.append(e)
        if ctype == "square":
            sides += [np.linalg.norm(e) for e in constraint_edges(ctype, Q)]
    ctrl = apply_homography(H_r, control_common)
    ctrl = ctrl[np.isfinite(ctrl).all(1)]
    if edges:
        E = np.array(edges)
        phi = np.arctan2(E[:, 1], E[:, 0])
        wts = np.linalg.norm(E, axis=1)
        theta = np.arctan2((wts * np.sin(4 * phi)).sum(), (wts * np.cos(4 * phi)).sum()) / 4
    else:
        c = ctrl - ctrl.mean(0)
        _, _, Vt = np.linalg.svd(c)
        theta = np.arctan2(Vt[0, 1], Vt[0, 0])
    R = np.eye(3)
    R[:2, :2] = [[np.cos(-theta), -np.sin(-theta)], [np.sin(-theta), np.cos(-theta)]]
    M = R @ H_r @ H_ref_to_common
    if np.median(homography_jacobian_det(M, ref_points_img)) < 0:
        R = np.diag([1.0, -1.0, 1.0]) @ R
    if sides:
        unit = float(np.mean(sides))
        label = "tile"
    else:
        q = apply_homography(R, ctrl)
        unit = float(np.linalg.norm(np.ptp(q, axis=0)) / 10.0)
        label = "arbitrary"
    Sc = np.diag([1 / unit, 1 / unit, 1.0])
    q = apply_homography(Sc @ R, ctrl)
    Tr = np.eye(3)
    Tr[:2, 2] = -q.min(0)
    return Tr @ Sc @ R, label


# --------------------------------------------------------------------------
# Camera from a metric ground homography, human-height scale
# --------------------------------------------------------------------------
def camera_from_ground_homography(M: np.ndarray, principal_point: Sequence[float],
                                  ground_pt: Optional[np.ndarray] = None) -> Dict:
    """Recover K (focal only), R, t from ``M``: metric ground -> undistorted image.

    Zhang (2000) constraints with known principal point, square pixels, zero
    skew: h1^T w h2 = 0, h1^T w h1 = h2^T w h2 with w = K^-T K^-1.
    """
    c = np.asarray(principal_point, float)
    Tc = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])
    Mp = Tc @ M
    Mp = Mp / np.linalg.norm(Mp)
    h1, h2 = Mp[:, 0], Mp[:, 1]
    # real and imaginary part of (h1 + i h2)^T w (h1 + i h2) = 0; the factor 2 makes the
    # least-squares f independent of how the floor axes are rotated
    a = np.array([2 * (h1[0] * h2[0] + h1[1] * h2[1]), h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = np.array([2 * h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = -(a @ b) / (a @ a)
    if not np.isfinite(w) or w <= 0 or np.abs(b).max() < 1e-9:
        return {"ok": False, "reason": "focal length not observable (view too fronto-parallel "
                "or ground frame not metric)"}
    f = 1 / np.sqrt(w)
    f_each = [np.sqrt(-a[i] / b[i]) if b[i] != 0 and -a[i] / b[i] > 0 else np.nan for i in range(2)]
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    B = np.linalg.inv(K) @ M
    lam = np.sqrt(2.0 / (B[:, 0] @ B[:, 0] + B[:, 1] @ B[:, 1]))
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    gp = np.zeros(2) if ground_pt is None else np.asarray(ground_pt, float)
    if (r1 * gp[0] + r2 * gp[1] + t)[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    C = -R.T @ t
    return {"ok": True, "f": float(f), "f_each": [float(x) for x in f_each], "K": K, "R": R,
            "t": t, "center": C, "height": float(abs(C[2]))}


def person_height(cam: Dict, foot_ground: np.ndarray, head_img: np.ndarray) -> float:
    """Height (map units) of a vertical segment standing at ``foot_ground`` whose top is seen at ``head_img``."""
    P = cam["K"] @ np.c_[cam["R"], cam["t"]]
    a = P @ np.r_[foot_ground, 0.0, 1.0]
    b = P[:, 2]
    t = np.r_[head_img, 1.0]
    tb, ta = np.cross(t, b), np.cross(t, a)
    Z = -(tb @ ta) / (tb @ tb)
    for _ in range(10):  # Gauss-Newton on the image reprojection error
        q = a + Z * b
        p = q[:2] / q[2]
        dp = (b[:2] * q[2] - q[:2] * b[2]) / q[2] ** 2
        Z -= dp @ (p - head_img) / (dp @ dp + 1e-300)
    return float(abs(Z))


@dataclass
class ScaleResult:
    """Outcome of a scale estimate."""

    method: str
    factor: float            # multiply map units by this to get metres
    n: int
    heights_units: List[float]
    rel_spread: float        # std / mean of individual estimates
    rel_sem: float           # standard error of the mean, relative
    camera_info: Dict[str, Dict]
    warnings: List[str] = field(default_factory=list)


def scale_from_people(people: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
                      maps_img_to_ground: Dict[str, np.ndarray],
                      principal_points: Dict[str, np.ndarray],
                      person_height_m: float = 1.7, min_people: int = 10) -> ScaleResult:
    """Human-height scale.  ``people[cam]`` = list of (head_uv, foot_uv) undistorted px."""
    hs, info, warns = [], {}, []
    for cam, lst in people.items():
        if not lst:
            continue
        F = maps_img_to_ground[cam]
        M = np.linalg.inv(F)
        feet = np.array([f for _, f in lst])
        g = apply_homography(F, feet)
        cinfo = camera_from_ground_homography(M, principal_points[cam], g.mean(0))
        if not cinfo["ok"]:
            warns.append(f"{cam}: {cinfo['reason']}; its people are skipped")
            info[cam] = {"ok": False, "reason": cinfo["reason"]}
            continue
        fe = cinfo["f_each"]
        if all(np.isfinite(fe)) and abs(fe[0] - fe[1]) / cinfo["f"] > 0.2:
            warns.append(f"{cam}: the two focal-length constraints disagree "
                         f"({fe[0]:.0f} vs {fe[1]:.0f} px) - rectification or distortion may be off")
        ch = [person_height(cinfo, gg, h) for gg, (h, _) in zip(g, lst)]
        hs += ch
        info[cam] = {"ok": True, "focal_px": cinfo["f"], "camera_height_units": cinfo["height"],
                     "n_people": len(ch), "mean_height_units": float(np.mean(ch))}
    if not hs:
        return ScaleResult("people", float("nan"), 0, [], float("nan"), float("nan"), info,
                           warns + ["no usable people; absolute scale NOT determined"])
    hs_a = np.array(hs)
    factor = person_height_m / hs_a.mean()
    spread = float(hs_a.std(ddof=1) / hs_a.mean()) if len(hs_a) > 1 else float("nan")
    sem = spread / np.sqrt(len(hs_a)) if len(hs_a) > 1 else float("nan")
    if len(hs_a) < min_people:
        warns.append(f"only {len(hs_a)} people marked (>= {min_people} recommended)")
    warns.append("human-height scale assumes a mean height of "
                 f"{person_height_m} m; expect roughly 5-10 % scale uncertainty "
                 "(population variation, posture, footwear, head/foot click error)")
    for cam, ci in info.items():
        if ci.get("ok"):
            ci["camera_height_m"] = ci["camera_height_units"] * factor
    return ScaleResult("people", float(factor), len(hs_a), hs_a.tolist(), spread, float(sem),
                       info, warns)


def no_scale_result() -> ScaleResult:
    """Explicit 'scale unknown' result."""
    return ScaleResult("none", 1.0, 0, [], float("nan"), float("nan"), {},
                       ["absolute scale cannot be determined from these inputs without a known "
                        "dimension or the human-height assumption; map is in relative units"])
