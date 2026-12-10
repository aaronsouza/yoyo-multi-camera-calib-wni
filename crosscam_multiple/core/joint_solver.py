"""Common ground frame from all camera pairs: overlap graph + planar bundle adjustment.

Model
-----
Every physical floor point k has an unknown position X_k in a common plane.
Camera i observes it at ``u_ik ~ G_i X_k`` (undistorted pixels), with G_i a
3x3 homography (common plane -> image i).  We minimise

    sum_ik  rho( | pi(G_i X_k) - u_ik |^2 )          (rho = Huber)

over all G_i (i != ref) and all X_k.  The gauge (projective frame of the
common plane, 8 dof) is fixed with ``G_ref = I``: the common frame *is* the
undistorted image plane of the reference camera.  Metric rectification
(metric.py) later maps that frame to a similarity-correct floor plan.

Optionally the division-model lambda_i of every camera is refined jointly;
residuals are then computed in the distorted (clicked) pixels and the
straight-line residuals of distortion.py are added, so lambda stays observable.
"""
from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .distortion import DivisionModel, DistortionModel, straightness_residuals
from .geometry import apply_homography, as_points, hartley_normalization

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass
class Observation:
    """One click of ground point ``track`` in camera ``cam``."""

    cam: str
    track: int
    uv: np.ndarray        # undistorted px
    uv_dist: np.ndarray   # clicked (distorted) px
    weight: float = 1.0   # click_sigma / this point's sigma (people points < 1)


@dataclass
class JointResult:
    """Output of :func:`bundle_adjust`."""

    reference: str
    cameras: List[str]
    H: Dict[str, np.ndarray]          # undistorted px of cam -> common frame
    X: np.ndarray                     # (K, 2) track positions in the common frame
    residuals: np.ndarray             # (n_obs, 2) px
    obs_cam: List[str]
    obs_track: np.ndarray
    lambdas: Dict[str, float]
    success: bool
    message: str
    cost: float
    obs_uv_dist: Optional[np.ndarray] = None   # (n_obs, 2) clicked pixels

    def rms_by_camera(self) -> Dict[str, float]:
        out = {}
        e = np.linalg.norm(self.residuals, axis=1)
        for c in self.cameras:
            m = np.array([oc == c for oc in self.obs_cam])
            out[c] = float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else float("nan")
        return out

    def to_dict(self) -> Dict:
        return {"reference": self.reference, "cameras": self.cameras,
                "H_img_to_common": self.H, "X_common": self.X,
                "residuals_px": self.residuals, "obs_cam": self.obs_cam,
                "obs_track": self.obs_track, "lambdas": self.lambdas,
                "rms_px_by_camera": self.rms_by_camera(), "success": self.success,
                "message": self.message, "cost": self.cost, "obs_uv_dist": self.obs_uv_dist}


# --------------------------------------------------------------------------
# Graph utilities
# --------------------------------------------------------------------------
def overlap_graph(cameras: Sequence[str], pair_counts: Dict[Tuple[str, str], int],
                  min_matches: int = 4) -> Dict[str, Dict[str, int]]:
    """Adjacency {cam: {neighbour: n_matches}} for pairs with >= ``min_matches``."""
    g: Dict[str, Dict[str, int]] = {c: {} for c in cameras}
    for (a, b), n in pair_counts.items():
        if n >= min_matches and a in g and b in g:
            g[a][b] = n
            g[b][a] = n
    return g


def connected_components(graph: Dict[str, Dict[str, int]]) -> List[List[str]]:
    """Connected components, largest first (ties: alphabetical)."""
    seen, comps = set(), []
    for c in sorted(graph):
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in graph[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c))
    return comps


def choose_reference(graph: Dict[str, Dict[str, int]], component: Sequence[str],
                     preferred: Optional[str] = None) -> str:
    """Configured camera if valid, else the most connected one (then most matches)."""
    if preferred:
        if preferred in component:
            return preferred
        log.warning("reference camera %r is not in the main connected component; "
                    "choosing automatically", preferred)
    return max(sorted(component), key=lambda c: (len(graph[c]), sum(graph[c].values())))


def chain_to_reference(ref: str, graph: Dict[str, Dict[str, int]],
                       pair_H: Dict[Tuple[str, str], np.ndarray]) -> Dict[str, np.ndarray]:
    """Initial H (cam -> ref image) by chaining pairwise homographies.

    Follows a maximum spanning tree (edge weight = number of matches) grown
    from ``ref`` (Prim), so the best-supported pairs are used.
    """
    def H_ab(a, b):  # a -> b
        if (a, b) in pair_H:
            return pair_H[(a, b)]
        return np.linalg.inv(pair_H[(b, a)])

    out = {ref: np.eye(3)}
    while True:
        best = None
        for a in out:
            for b, w in graph[a].items():
                if b not in out and (best is None or w > best[2]):
                    best = (a, b, w)
        if best is None:
            break
        a, b, _ = best
        Hb = out[a] @ H_ab(b, a)
        out[b] = Hb / Hb[2, 2]
    return out


def loop_closures(graph: Dict[str, Dict[str, int]], pair_H: Dict[Tuple[str, str], np.ndarray],
                  points: Dict[str, np.ndarray]) -> List[Dict]:
    """Check H_{c->a} H_{b->c} H_{a->b} == I for every triangle in the overlap graph.

    Reports the Frobenius deviation of the normalised loop matrix and the
    pixel displacement it induces on camera a's own clicked points.
    """
    def H_ab(a, b):
        if (a, b) in pair_H:
            return pair_H[(a, b)]
        return np.linalg.inv(pair_H[(b, a)])

    out = []
    for a, b, c in itertools.combinations(sorted(graph), 3):
        if b in graph[a] and c in graph[b] and a in graph[c]:
            M = H_ab(c, a) @ H_ab(b, c) @ H_ab(a, b)
            M = M / M[2, 2]
            p = points.get(a, np.zeros((0, 2)))
            disp = np.linalg.norm(apply_homography(M, p) - p, axis=1) if len(p) else np.zeros(0)
            out.append({"cycle": [a, b, c, a], "frobenius": float(np.linalg.norm(M - np.eye(3))),
                        "mean_px": float(disp.mean()) if len(disp) else None,
                        "max_px": float(disp.max()) if len(disp) else None,
                        "matrix": M})
    return out


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------
def build_observations(matches: Sequence[Dict]) -> Tuple[List[Observation], List[str]]:
    """Turn pair matches into observations grouped by track.

    Each match dict has keys ``cam_a, cam_b, uv_a, uv_b, uv_a_dist, uv_b_dist, track``.
    Matches sharing a ``track`` key (same clicked id across pairs) become one
    ground point seen by up to all cameras.
    """
    keys: Dict[str, int] = {}
    obs: List[Observation] = []
    for m in matches:
        t = keys.setdefault(str(m["track"]), len(keys))
        w = float(m.get("weight", 1.0))
        obs.append(Observation(m["cam_a"], t, as_points(m["uv_a"])[0], as_points(m["uv_a_dist"])[0], w))
        obs.append(Observation(m["cam_b"], t, as_points(m["uv_b"])[0], as_points(m["uv_b_dist"])[0], w))
    return obs, list(keys)


# --------------------------------------------------------------------------
# Bundle adjustment
# --------------------------------------------------------------------------
def bundle_adjust(observations: Sequence[Observation], H_init: Dict[str, np.ndarray], ref: str,
                  X_init: Optional[np.ndarray] = None,
                  loss: str = "huber", f_scale: float = 2.0,
                  optimize_lambda: bool = False,
                  models: Optional[Dict[str, DistortionModel]] = None,
                  polylines: Optional[Dict[str, List[np.ndarray]]] = None,
                  line_weight: float = 1.0, max_nfev: int = 3000) -> JointResult:
    """Joint planar bundle adjustment (see module docstring).

    ``H_init[c]`` maps undistorted pixels of camera c to the common frame
    (``H_init[ref]`` must be identity).  Only cameras in ``H_init`` are used;
    observations of other cameras are ignored.
    """
    cams = [c for c in sorted(H_init) if c != ref]
    all_cams = [ref] + cams
    obs = [o for o in observations if o.cam in H_init]
    n_tracks = max(o.track for o in obs) + 1
    track_ids = sorted({o.track for o in obs})
    tmap = {t: i for i, t in enumerate(track_ids)}
    K = len(track_ids)
    if optimize_lambda:
        if models is None or any(not isinstance(models[c], DivisionModel) for c in all_cams):
            raise ValueError("optimize_lambda needs a DivisionModel for every camera")

    # Normalisations: per-camera image normalisation, common frame = ref normalisation
    T = {}
    for c in all_cams:
        pts = np.array([o.uv for o in obs if o.cam == c])
        T[c] = hartley_normalization(pts)
    Tc = T[ref]
    G0 = {}
    for c in all_cams:
        G = T[c] @ np.linalg.inv(H_init[c]) @ np.linalg.inv(Tc)
        G0[c] = G / np.linalg.norm(G)

    # initial track positions: mean of mapped observations (in normalised common frame)
    if X_init is None:
        acc = np.zeros((K, 2))
        cnt = np.zeros(K)
        for o in obs:
            x = apply_homography(Tc @ H_init[o.cam], o.uv)[0]
            acc[tmap[o.track]] += x
            cnt[tmap[o.track]] += 1
        Xn0 = acc / cnt[:, None]
    else:
        Xn0 = apply_homography(Tc, np.asarray(X_init)[track_ids])

    n_cam_p = 8 * len(cams)
    n_lam = len(all_cams) if optimize_lambda else 0
    lam0 = np.array([models[c].lam for c in all_cams]) if optimize_lambda else np.zeros(0)
    x0 = np.concatenate([np.zeros(n_cam_p), lam0, Xn0.ravel()])

    by_cam = {c: [i for i, o in enumerate(obs) if o.cam == c] for c in all_cams}
    o_track = np.array([tmap[o.track] for o in obs])
    uv = np.array([o.uv for o in obs])
    uvd = np.array([o.uv_dist for o in obs])
    lines = polylines or {}

    def unpack(x):
        G = {ref: G0[ref]}
        for j, c in enumerate(cams):
            D = np.zeros(9)
            D[:8] = x[8 * j:8 * j + 8]
            G[c] = G0[c] @ (np.eye(3) + D.reshape(3, 3))
        lam = x[n_cam_p:n_cam_p + n_lam]
        X = x[n_cam_p + n_lam:].reshape(-1, 2)
        return G, lam, X

    def model_for(c, lam):
        m = models[c]
        return DivisionModel(lam[all_cams.index(c)], m.image_size, m.center, m.r_norm)

    n_line_res = sum(len(np.concatenate(lines.get(c, [np.zeros((0, 2))]))) for c in all_cams) \
        if optimize_lambda else 0

    def fun(x):
        G, lam, X = unpack(x)
        r = np.empty((len(obs), 2))
        for c in all_cams:
            idx = by_cam[c]
            if not idx:
                continue
            p = apply_homography(np.linalg.inv(T[c]) @ G[c], X[o_track[idx]])
            if optimize_lambda:
                p = model_for(c, lam).distort_points(p)
                r[idx] = p - uvd[idx]
            else:
                r[idx] = p - uv[idx]
        r = np.nan_to_num(r, nan=1e4, posinf=1e4, neginf=-1e4).ravel()
        if not optimize_lambda:
            return r
        extra = [line_weight * straightness_residuals(model_for(c, lam), lines[c])
                 for c in all_cams if lines.get(c)]
        return np.concatenate([r] + extra)

    # Jacobian sparsity
    n_res = 2 * len(obs) + n_line_res
    S = lil_matrix((n_res, len(x0)), dtype=int)
    for i, o in enumerate(obs):
        rows = [2 * i, 2 * i + 1]
        if o.cam != ref:
            j = cams.index(o.cam)
            for rr in rows:
                S[rr, 8 * j:8 * j + 8] = 1
        if optimize_lambda:
            for rr in rows:
                S[rr, n_cam_p + all_cams.index(o.cam)] = 1
        k = n_cam_p + n_lam + 2 * o_track[i]
        for rr in rows:
            S[rr, k:k + 2] = 1
    if optimize_lambda:
        row = 2 * len(obs)
        for c in all_cams:
            nl = sum(len(p) for p in lines.get(c, []))
            S[row:row + nl, n_cam_p + all_cams.index(c)] = 1
            row += nl

    # Huber loss via iteratively re-weighted least squares on the 2-D observation
    # residual norms (much faster and more reliable than a robust loss inside trf).
    # per-observation weights (people points count less than clicks); the Huber threshold
    # applies to the weighted residual, i.e. in units of the click noise
    ow = np.ones(n_res)
    ow[:2 * len(obs)] = np.repeat([o.weight for o in obs], 2)
    sqrt_w = np.ones(n_res)
    x = x0
    res = None
    n_outer = 1 if loss == "linear" else 15
    for _ in range(n_outer):
        res = least_squares(lambda z: fun(z) * ow * sqrt_w, x, jac_sparsity=S, method="trf",
                            x_scale="jac", max_nfev=max_nfev)
        x = res.x
        if loss == "linear":
            break
        e = np.linalg.norm((fun(x) * ow)[:2 * len(obs)].reshape(-1, 2), axis=1)
        w = np.where(e <= f_scale, 1.0, f_scale / np.maximum(e, 1e-12))   # Huber weights
        new = sqrt_w.copy()
        new[:2 * len(obs)] = np.repeat(np.sqrt(w), 2)
        if np.max(np.abs(new - sqrt_w)) < 1e-3:
            sqrt_w = new
            break
        sqrt_w = new
    G, lam, Xn = unpack(res.x)
    H = {}
    for c in all_cams:
        Gc = np.linalg.inv(T[c]) @ G[c] @ Tc          # common px -> undistorted px of c
        Hc = np.linalg.inv(Gc)
        H[c] = Hc / Hc[2, 2]
    X_full = np.full((n_tracks, 2), np.nan)
    X_full[track_ids] = apply_homography(np.linalg.inv(Tc), Xn)
    r = fun(res.x)[:2 * len(obs)].reshape(-1, 2)
    lambdas = {c: float(lam[i]) for i, c in enumerate(all_cams)} if optimize_lambda else {}
    if not res.success:
        log.warning("bundle adjustment did not converge: %s", res.message)
    return JointResult(ref, all_cams, H, X_full, r, [o.cam for o in obs],
                       np.array([o.track for o in obs]), lambdas, bool(res.success),
                       str(res.message), float(res.cost), uvd)
