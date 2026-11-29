"""Step 0: one real 3D camera per view, fitted to all the clicks at once.

Each camera is  x ~ K R (X - C)  (undistorted px) with  K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]:
square pixels, no skew, principal point = image centre (= the lens distortion centre).  The floor
is z = 0; ``up`` is +-e_z (the sign follows the map's handedness and is the same for all cameras).

Unknowns: per camera f, R, C (7 numbers; a floor map has 8) and the floor point of every matched
click.  Gauge: the reference camera's x, y and heading stay where the floor map put them; the
scale is fixed by the tiles (every marked square has side 1).  Fitted together, robust
(Huber) least squares, every residual divided by its noise:

* matched floor clicks: reprojection error in both images            / click_sigma_px
* marked floor shapes: right angles, squares with side 1 tile         / shape_sigma
* confirmed upright edges (``clicks/uprights.json``): their end points must lie on the line from
  their middle to the vertical vanishing point  K R up                 / click_sigma_px
* optional GeoCalib prior (``clicks/geocalib_confirmed.json``, switch ``camera3d.geocalib_prior``):
  focal length, roll and pitch                                          / GeoCalib's own 1-sigma

Nothing here reads model output that the user has not confirmed.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import metric as mt
from .geometry import as_points

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- camera helpers
def K_of(f: float, c) -> np.ndarray:
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])


def project(cam: Dict, X: np.ndarray) -> np.ndarray:
    """Undistorted px of world points X (n, 3)."""
    x = (np.atleast_2d(X) - cam["C"]) @ cam["R"].T
    return cam["f"] * x[:, :2] / x[:, 2:3] + cam["c"]


def backproject(cam: Dict, uv) -> np.ndarray:
    """Floor points (n, 2) seen at undistorted px ``uv``."""
    uv = as_points(uv)
    d = np.c_[(uv - cam["c"]) / cam["f"], np.ones(len(uv))] @ cam["R"]      # rays in world
    s = -cam["C"][2] / d[:, 2]
    return cam["C"][:2] + s[:, None] * d[:, :2]


def up_vp(cam: Dict) -> np.ndarray:
    """Homogeneous vertical vanishing point."""
    return K_of(cam["f"], cam["c"]) @ cam["R"] @ cam["up"]


def floor_map(cam: Dict) -> np.ndarray:
    """Undistorted px -> floor (x, y) homography."""
    R, t = cam["R"], -cam["R"] @ cam["C"]
    G = K_of(cam["f"], cam["c"]) @ np.c_[R[:, 0], R[:, 1], t]
    F = np.linalg.inv(G)
    return F / F[2, 2]


def tilt_roll_deg(cam: Dict) -> Tuple[float, float]:
    """Optical axis below the horizon, and roll (0 = image vertical is world vertical)."""
    u = cam["R"] @ cam["up"]                     # up in camera coordinates (x right, y down, z ahead)
    return float(np.degrees(np.arcsin(-u[2]))), float(np.degrees(np.arctan2(-u[0], -u[1])))


def geocalib_up(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """GeoCalib's gravity vector (Gravity.from_rp): the world-up direction in camera coordinates."""
    sr, cr, sp, cp = np.sin(roll_rad), np.cos(roll_rad), np.sin(pitch_rad), np.cos(pitch_rad)
    return np.array([-sr * cp, -cr * cp, sp])


def rp_of_up(u: np.ndarray) -> Tuple[float, float]:
    """Inverse of :func:`geocalib_up` (radians)."""
    u = u / np.linalg.norm(u)
    return float(np.arctan2(-u[0], -u[1])), float(np.arcsin(np.clip(u[2], -1, 1)))


def camera_from_floor_map(F: np.ndarray, center, ground_pts: np.ndarray) -> Optional[Dict]:
    """Start values from a floor map (Zhang's two focal constraints, metric.camera_from_ground_homography)."""
    c = mt.camera_from_ground_homography(np.linalg.inv(F), center, np.asarray(ground_pts, float).mean(0))
    if not c["ok"]:
        return None
    return {"f": c["f"], "R": c["R"], "C": c["center"], "c": np.asarray(center, float),
            "up": np.array([0.0, 0.0, np.sign(c["center"][2]) or 1.0])}


# --------------------------------------------------------------------------- the fit
class Fit:
    """Result of :func:`fit_cameras`."""

    def __init__(self, cams, X, tracks, stats, warnings):
        self.cams, self.X, self.tracks, self.stats, self.warnings = cams, X, tracks, stats, warnings

    def maps(self) -> Dict[str, np.ndarray]:
        return {c: floor_map(k) for c, k in self.cams.items()}

    def summary(self) -> Dict:
        out = {}
        for c, k in self.cams.items():
            t, r = tilt_roll_deg(k)
            out[c] = {"focal_px": k["f"], "height": float(abs(k["C"][2])), "position": k["C"][:2],
                      "tilt_deg": t, "roll_deg": r, "up_vp_px": (lambda v: v[:2] / v[2])(up_vp(k))}
        return out


def _shape_res(ctype, Q, equal_squares):
    r = list(mt.constraint_residuals(ctype, Q))
    if ctype == "square" and equal_squares:
        r.append(np.log(np.mean([np.linalg.norm(e) for e in mt.constraint_edges(ctype, Q)])))
    return r


def fit_cameras(init: Dict[str, Dict], ref: str, matches: Sequence[Dict],
                shapes: Sequence[Tuple[str, str, np.ndarray]] = (),
                uprights: Sequence[Tuple[str, np.ndarray]] = (),
                priors: Optional[Dict[str, Dict]] = None,
                sigma_px: float = 1.5, sigma_shape: float = 0.03, huber_px: float = 2.0,
                equal_squares: bool = True, max_nfev: int = 400) -> Fit:
    """Fit f, R, C of every camera and the matched floor points (see module docstring).

    ``matches``: dicts with cam_a, cam_b, uv_a, uv_b (undistorted px) and ``track``.
    ``shapes``: (camera, type, undistorted px).  ``uprights``: (camera, undistorted polyline).
    ``priors``: camera -> {f, f_sigma, roll, pitch, roll_sigma, pitch_sigma} (radians, GeoCalib).
    """
    cams = sorted(init)
    priors = priors or {}
    warns: List[str] = []
    ups = {tuple(init[c]["up"]) for c in cams}
    if len(ups) != 1:
        raise ValueError("cameras disagree on which side of the floor they are; check the floor maps")
    has_squares = any(t == "square" for _, t, _ in shapes)
    # -- observations grouped by floor point
    tracks: List[str] = []
    obs = {c: ([], []) for c in cams}
    for m in matches:
        if m["cam_a"] not in init or m["cam_b"] not in init:
            continue
        if m["track"] not in tracks:
            tracks.append(m["track"])
        t = tracks.index(m["track"])
        for s in "ab":
            obs[m["cam_" + s]][0].append(t)
            obs[m["cam_" + s]][1].append(as_points(m["uv_" + s])[0])
    obs = {c: (np.array(i, int), np.array(u).reshape(-1, 2)) for c, (i, u) in obs.items()}

    # -- parameters: ref [log f, wx, wy, (Cz)], others [log f, w(3), C(3)], then floor points
    free_cz = has_squares
    if not has_squares:
        warns.append("no squares marked: the reference camera's height fixes the scale")
    layout, n = {}, 0
    for c in cams:
        k = (3 + int(free_cz)) if c == ref else 7
        layout[c] = (n, k)
        n += k
    X0 = np.zeros((len(tracks), 2))
    for t in range(len(tracks)):
        p = [backproject(init[c], obs[c][1][obs[c][0] == t]) for c in cams if (obs[c][0] == t).any()]
        X0[t] = np.vstack(p).mean(0)
    x0 = np.r_[np.concatenate([np.r_[np.log(init[c]["f"]), np.zeros(layout[c][1] - 1)] for c in cams]),
               X0.ravel()]

    def unpack(x):
        out = {}
        for c in cams:
            a, k = layout[c]
            p = x[a:a + k]
            w = np.r_[p[1:3], 0.0] if c == ref else p[1:4]
            C = init[c]["C"].copy()
            if c == ref:
                if free_cz:
                    C[2] += p[3]
            else:
                C += p[4:7]
            out[c] = dict(init[c], f=float(np.exp(p[0])), C=C,
                          R=init[c]["R"] @ Rotation.from_rotvec(w).as_matrix())
        return out, x[n:].reshape(-1, 2)

    groups = {}

    def fun(x):
        K, X = unpack(x)
        r, g = [], {}
        for c in cams:
            i, uv = obs[c]
            if len(i):
                e = (project(K[c], np.c_[X[i], np.zeros(len(i))]) - uv).ravel() / sigma_px
                r.append(e)
                g.setdefault("matches", []).append(e)
        for c, t, P in shapes:
            e = np.array(_shape_res(t, backproject(K[c], P), equal_squares)) / sigma_shape
            r.append(e)
            g.setdefault("shapes", []).append(e)
        for c, P in uprights:
            v = up_vp(K[c])
            m = P.mean(0)
            l = np.cross(np.r_[m, 1.0], v)
            e = np.array([np.r_[P[0], 1] @ l, np.r_[P[-1], 1] @ l]) / (np.hypot(l[0], l[1]) + 1e-300) / sigma_px
            r.append(e)
            g.setdefault("uprights", []).append(e)
        for c, p in priors.items():
            if c not in K:
                continue
            ro, pi = rp_of_up(K[c]["R"] @ K[c]["up"])
            e = np.array([(K[c]["f"] - p["f"]) / p["f_sigma"],
                          np.angle(np.exp(1j * (ro - p["roll"]))) / p["roll_sigma"],
                          (pi - p["pitch"]) / p["pitch_sigma"]])
            r.append(e)
            g.setdefault("geocalib", []).append(e)
        groups.update(g)
        return np.nan_to_num(np.concatenate(r), nan=1e3, posinf=1e3, neginf=-1e3)

    sol = least_squares(fun, x0, loss="huber", f_scale=huber_px / sigma_px, x_scale="jac",
                        max_nfev=max_nfev, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    groups.clear()
    fun(sol.x)
    K, X = unpack(sol.x)
    scale = {"matches": sigma_px, "uprights": sigma_px, "shapes": sigma_shape, "geocalib": 1.0}
    stats = {k: {"n": int(sum(len(e) for e in v)),
                 "rms": float(np.sqrt(np.mean(np.concatenate(v) ** 2)) * scale[k]),
                 "unit": {"matches": "px", "uprights": "px", "shapes": "rad / log ratio",
                          "geocalib": "sigma"}[k]} for k, v in groups.items()}
    if not sol.success:
        warns.append(f"camera fit did not converge: {sol.message}")
    return Fit(K, X, tracks, stats, warns)


def fit_project(cfg: Dict, uprights: Sequence[Tuple[str, np.ndarray]] = (),
                priors: Optional[Dict[str, Dict]] = None) -> Fit:
    """Step 0 on the project: start from out/maps.json, fit to the matches the map uses and the shapes."""
    from .geometry import apply_homography
    from .io_utils import Paths, load_json
    from .pipeline import fit_matches, load_constraints, load_models
    paths = Paths(cfg)
    joint, maps = load_json(paths.joint), load_json(paths.maps)
    if not joint or not maps:
        raise RuntimeError("run `solve` and `rectify` first")
    models = load_models(cfg)
    ms = [dict(m, uv_a=as_points(m["uv_a"])[0], uv_b=as_points(m["uv_b"])[0]) for m in fit_matches(cfg, joint)]
    init = {}
    for c, d in maps["cameras"].items():
        F = np.array(d["H_img_to_ground"])
        uv = np.array([m["uv_" + s] for m in ms for s in "ab" if m["cam_" + s] == c])
        k = camera_from_floor_map(F, models[c].center, apply_homography(F, uv))
        if k is None:
            log.warning("%s: no camera can be made from its floor map; left out of step 0", c)
            continue
        init[c] = k
    shapes = [(k["cam"], k["type"], models[k["cam"]].undistort_points(k["points"]))
              for k in load_constraints(cfg, cfg["metric"]["use_tile_grids"]) if k["cam"] in init]
    return fit_cameras(init, joint["reference"], ms, shapes, uprights, priors,
                       sigma_px=cfg["homography"]["click_sigma_px"], sigma_shape=cfg["metric"]["shape_sigma"],
                       huber_px=cfg["joint"]["huber_scale_px"], equal_squares=cfg["metric"]["equal_squares"])


def camera_with_up(f: float, c, up_cam: np.ndarray) -> Dict:
    """A camera dict whose only meaningful parts are f and the up direction in camera coordinates."""
    R = Rotation.align_vectors([up_cam / np.linalg.norm(up_cam)], [[0.0, 0.0, 1.0]])[0].as_matrix()
    return {"f": float(f), "R": R, "C": np.zeros(3), "c": np.asarray(c, float), "up": np.array([0.0, 0.0, 1.0])}


def upright_error_deg(cam: Dict, P: np.ndarray) -> float:
    """Image angle between an upright polyline and the direction to the vertical vanishing point."""
    from .geometry3d import direction_error_deg
    return direction_error_deg(P, up_vp(cam))
