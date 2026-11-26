"""OPTIONAL VGGT check: score a VGGT reconstruction against the user's clicks.

VGGT itself runs elsewhere (``vm/run_vggt.py``, GPU) on the *undistorted* frames
and leaves ``out/vggt/vggt_raw.npz``.  This module needs only numpy/scipy.

For every run (image order) the floor plane is fitted to VGGT's depth at
user-confirmed floor pixels, and intersecting each pixel ray with it gives a
homography  undistorted px -> floor.  With  d = R^T K^-1 p,  C = -R^T t  and the
plane  n.X + d0 = 0,

    X(p) = C + s d,   s = -(d0 + n.C) / (n.d)

which is linear in homogeneous coordinates (see :func:`plane_homography`).

VGGT may feed the solver only if it lowers the error on matches it was not
fitted to.  :func:`score` therefore compares, leaving out each match and its neighbours,

* ``clicks``  homographies fitted to the other clicks alone,
* ``vggt``    VGGT alone (plane fitted without the left-out match),
* ``guided``  clicks + VGGT as a soft penalty, its strength chosen by an inner
              leave-one-out so the left-out match never influences it.

Nothing here changes clicks/, joint.json or maps.json.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from ..geometry import apply_homography, as_points
from ..homography import dlt_homography

log = logging.getLogger(__name__)

SIGMAS = (0.25, 0.5, 1.0, 2.0)     # candidate guide strengths, floor units
MARGIN = 0.05                      # floor units; smaller differences are click noise


# ---------------------------------------------------------------- geometry
def input_transform(size_img: Sequence[int], size_in: Sequence[int]) -> np.ndarray:
    """Affine: full-resolution pixel -> network input pixel (pixel-centre convention)."""
    sx, sy = size_in[0] / size_img[0], size_in[1] / size_img[1]
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x, y = np.clip(pts[:, 0], 0, w - 1.001), np.clip(pts[:, 1], 0, h - 1.001)
    i, j = y.astype(int), x.astype(int)
    a, b = y - i, x - j
    return ((1 - a) * (1 - b) * img[i, j] + (1 - a) * b * img[i, j + 1]
            + a * (1 - b) * img[i + 1, j] + a * b * img[i + 1, j + 1])


def unproject(K, Rt, depth, pts_in) -> np.ndarray:
    """World points of input pixels from a z-depth map (OpenCV camera-from-world Rt)."""
    R, t = Rt[:, :3], Rt[:, 3]
    z = bilinear(depth, pts_in)
    cam = (np.c_[pts_in, np.ones(len(pts_in))] @ np.linalg.inv(K).T) * z[:, None]
    return (cam - t) @ R


def fit_plane(X: np.ndarray, iters: int = 500, seed: int = 0) -> Tuple[np.ndarray, float, float]:
    """Robust plane (n, d0) by least median of squares + refit; also the relative RMS."""
    if len(X) < 3:
        raise ValueError("need at least 3 floor points")
    rng = np.random.default_rng(seed)
    best, n0, c0 = np.inf, None, None
    for _ in range(iters):
        P = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        e = np.median(np.abs((X - P[0]) @ n))
        if e < best:
            best, n0, c0 = e, n, P[0]
    if n0 is None:
        raise ValueError("floor points are collinear")
    e = np.abs((X - c0) @ n0)
    In = X[e <= max(2.5 * 1.4826 * best, 1e-9)]
    if len(In) < 3:
        In = X
    c = In.mean(0)
    n = np.linalg.svd(In - c)[2][-1]
    spread = np.sqrt(((In - c) ** 2).sum(1).mean())
    return n, float(-n @ c), float(np.sqrt((((In - c) @ n) ** 2).mean()) / max(spread, 1e-12))


def plane_homography(K, Rt, n, d0, e1, e2) -> np.ndarray:
    """Input pixel -> floor coordinates (e1, e2) of the ray/plane intersection."""
    R, t = Rt[:, :3], Rt[:, 3]
    C = -R.T @ t
    k = -(d0 + n @ C)
    M = np.stack([k * e1 + (e1 @ C) * n, k * e2 + (e2 @ C) * n, n])
    return M @ R.T @ np.linalg.inv(K)


def run_homographies(run: Dict, to_in: Dict[str, np.ndarray],
                     floor_px: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], float]:
    """Per-camera  undistorted px -> VGGT floor  for one run, and the plane's relative RMS."""
    X = [unproject(run["K"][c], run["Rt"][c], run["depth"][c], apply_homography(to_in[c], p))
         for c, p in floor_px.items() if len(p)]
    n, d0, rms = fit_plane(np.vstack(X))
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return {c: plane_homography(run["K"][c], run["Rt"][c], n, d0, e1, e2) @ to_in[c]
            for c in run["K"]}, rms


def relative(H: Dict[str, np.ndarray], base: str) -> Dict[str, np.ndarray]:
    """Homographies  camera px -> base camera px."""
    inv = np.linalg.inv(H[base])
    out = {c: inv @ h for c, h in H.items()}
    return {c: h / h[2, 2] for c, h in out.items()}


# ---------------------------------------------------------------- fitting
def gaps(T: Dict[str, np.ndarray], Hg: np.ndarray, matches: Sequence[Dict]) -> np.ndarray:
    """Floor distance between the two cameras' positions of each match (floor units)."""
    out = []
    for m in matches:
        a = apply_homography(Hg @ T[m["cam_a"]], as_points(m["uv_a"]))[0]
        b = apply_homography(Hg @ T[m["cam_b"]], as_points(m["uv_b"]))[0]
        out.append(np.linalg.norm(a - b))
    return np.array(out)


def _pack(T, cams, N):
    out = []
    for c in cams:
        h = N @ T[c] @ np.linalg.inv(N)
        out.append((h / h[2, 2]).ravel()[:8])
    return np.concatenate(out)


def _unpack(x, cams, base, N):
    T = {base: np.eye(3)}
    Ni = np.linalg.inv(N)
    for j, c in enumerate(cams):
        T[c] = Ni @ np.r_[x[8 * j:8 * j + 8], 1.0].reshape(3, 3) @ N
    return T


def fit(matches: Sequence[Dict], T0: Dict[str, np.ndarray], base: str, size: Sequence[int],
        Hg: np.ndarray, guide: Optional[Dict] = None, sigma_g: float = 1.0,
        sigma_px: float = 1.5, max_nfev: int = 300,
        tol: float = 1e-9) -> Dict[str, np.ndarray]:
    """Fit camera->base homographies to matches (Sampson error) plus an optional guide.

    ``guide[c] = (px, xy)``: pixels of camera c and the floor position VGGT gives them.
    All guide points of a camera together weigh like one match of std ``sigma_g`` each way.
    """
    cams = [c for c in sorted(T0) if c != base]
    N = np.array([[1e-3, 0, -size[0] / 2e3], [0, 1e-3, -size[1] / 2e3], [0, 0, 1.0]])
    grp: Dict[Tuple[str, str], List[Dict]] = {}
    for m in matches:
        grp.setdefault((m["cam_a"], m["cam_b"]), []).append(m)
    data = {k: (np.vstack([m["uv_a"] for m in v]), np.vstack([m["uv_b"] for m in v]))
            for k, v in grp.items()}
    n_res = 2 * len(matches) + (sum(2 * len(guide[c][0]) for c in cams) if guide else 0)

    def res(x):
        T = _unpack(x, cams, base, N)
        r = []
        for (a, b), (P, Q) in data.items():
            try:
                G = np.linalg.inv(T[b]) @ T[a]
            except np.linalg.LinAlgError:
                return np.full(n_res, 1e3)
            f = apply_homography(G, P)
            e = f - Q
            h = 1e-2
            jx = (apply_homography(G, P + [h, 0]) - f) / h
            jy = (apply_homography(G, P + [0, h]) - f) / h
            s11 = 1 + jx[:, 0] ** 2 + jy[:, 0] ** 2
            s12 = jx[:, 0] * jx[:, 1] + jy[:, 0] * jy[:, 1]
            s22 = 1 + jx[:, 1] ** 2 + jy[:, 1] ** 2
            l11 = np.sqrt(s11)
            l21 = s12 / l11
            l22 = np.sqrt(np.maximum(s22 - l21 ** 2, 1e-12))
            y1 = e[:, 0] / l11
            r += [y1 / sigma_px, (e[:, 1] - l21 * y1) / l22 / sigma_px]
        if guide:
            for c in cams:
                px, xy = guide[c]
                d = apply_homography(Hg @ T[c], px) - xy
                r.append(d.ravel() / sigma_g / np.sqrt(len(px)))
        return np.clip(np.nan_to_num(np.concatenate(r), nan=1e3, posinf=1e3, neginf=-1e3), -1e3, 1e3)

    x0 = _pack(T0, cams, N)
    sol = least_squares(res, x0, loss="soft_l1", x_scale="jac", max_nfev=max_nfev, ftol=tol, xtol=tol, gtol=tol)
    return _unpack(sol.x, cams, base, N)


def chain_init(matches, base, cams) -> Optional[Dict[str, np.ndarray]]:
    """Starting homographies from DLT on pairs with >= 4 matches."""
    H: Dict[Tuple[str, str], np.ndarray] = {}
    for a, b in itertools.permutations(cams, 2):
        s = [(m["uv_a"], m["uv_b"]) if m["cam_a"] == a else (m["uv_b"], m["uv_a"])
             for m in matches if {m["cam_a"], m["cam_b"]} == {a, b}]
        if len(s) >= 4:
            H[(a, b)] = dlt_homography(np.vstack([p for p, _ in s]), np.vstack([q for _, q in s]))
    T = {base: np.eye(3)}
    for _ in cams:
        for (a, b), h in H.items():
            if b in T and a not in T:
                t = T[b] @ h
                T[a] = t / t[2, 2]
    return T if len(T) == len(cams) else None


def make_guide(Tv: Dict[str, np.ndarray], Hg: np.ndarray, base: str, sizes: Dict[str, Sequence[int]],
               box: Tuple[np.ndarray, np.ndarray], n: int = 10) -> Optional[Dict]:
    """Floor grid inside ``box`` as seen by each camera according to VGGT."""
    gx, gy = np.meshgrid(np.linspace(box[0][0], box[1][0], n), np.linspace(box[0][1], box[1][1], n))
    xy = np.c_[gx.ravel(), gy.ravel()]
    out = {}
    for c, T in Tv.items():
        if c == base:
            continue
        px = apply_homography(np.linalg.inv(Hg @ T), xy)
        w, h = sizes[c]
        ok = np.isfinite(px).all(1) & (px > 0).all(1) & (px[:, 0] < w) & (px[:, 1] < h)
        if ok.sum() < 4:
            return None
        out[c] = (px[ok], xy[ok])
    return out


# ---------------------------------------------------------------- scoring
def square_errors(H: np.ndarray, squares: Sequence[np.ndarray]) -> Dict[str, float]:
    """Angle / side errors of floor squares under a px -> floor map, and the tile side."""
    ang, sides = [], []
    for q in squares:
        X = apply_homography(H, q)
        e = np.roll(X, -1, 0) - X
        s = np.linalg.norm(e, axis=1)
        sides += list(s)
        ang += [np.degrees(np.arccos(np.clip(-(e[i - 1] @ e[i]) / (s[i - 1] * s[i]), -1, 1))) - 90
                for i in range(4)]
    sides = np.array(sides)
    return {"angle_rms_deg": float(np.sqrt(np.mean(np.square(ang)))),
            "side_spread_pct": float(100 * sides.std() / sides.mean()), "tile": float(sides.mean())}


def _floor_px(matches, squares) -> Dict[str, np.ndarray]:
    d: Dict[str, List] = {}
    for m in matches:
        d.setdefault(m["cam_a"], []).append(m["uv_a"])
        d.setdefault(m["cam_b"], []).append(m["uv_b"])
    for c, sq in squares.items():
        for q in sq:
            d.setdefault(c, []).extend(list(q))
    return {c: np.vstack(v) for c, v in d.items()}


def score(runs: List[Dict], matches: List[Dict], squares: Dict[str, List[np.ndarray]],
          Hg: np.ndarray, base: str, sizes: Dict[str, Sequence[int]],
          to_in: Dict[str, np.ndarray], checks: Optional[List[Dict]] = None,
          sigmas: Sequence[float] = SIGMAS, radius: float = 1.5) -> Dict:
    """Full comparison (see module docstring).  Matches within ``radius`` of the left-out one
    are left out too: a near duplicate would make the test blind to poorly covered floor.
     ``Hg``: base-camera px -> floor units."""
    cams = sorted(sizes)
    checks = checks or []
    out: Dict = {"base": base, "n_matches": len(matches), "runs": []}

    # 1. stability over image orders, and VGGT's own floor shape on the tile squares
    full, Ts = [], []
    for r in runs:
        rec = {"order": r["order"]}
        try:
            H, rms = run_homographies(r, to_in, _floor_px(matches, squares))
            T = relative(H, base)
            g = gaps(T, Hg, matches)
            rec.update(plane_rel_rms=rms, gap_median=float(np.median(g)), gap_max=float(g.max()),
                       focal_px={c: float(r["K"][c][0, 0] / to_in[c][0, 0]) for c in cams})
            for c, sq in squares.items():
                rec[f"squares_{c}"] = square_errors(H[c], sq)
            full.append(r)
            Ts.append(T)
        except (ValueError, np.linalg.LinAlgError) as e:
            rec["failed"] = str(e)
        out["runs"].append(rec)
    if not full:
        out["verdict"] = "FAIL: no usable VGGT run"
        out["passed"] = False
        return out
    pos = [np.vstack([apply_homography(Hg @ T[m[k]], as_points(m[u])) for m in matches
                      for k, u in (("cam_a", "uv_a"), ("cam_b", "uv_b"))]) for T in Ts]
    D = np.array([[np.median(np.linalg.norm(a - b, axis=1)) for b in pos] for a in pos])
    med = int(D.sum(1).argmin())                      # run closest to all the others
    run = full[med]
    out["chosen_order"] = run["order"]
    out["order_disagreement"] = float(np.median(D[~np.eye(len(D), dtype=bool)])) if len(D) > 1 else 0.0

    def vggt_T(ms):
        return relative(run_homographies(run, to_in, _floor_px(ms, squares))[0], base)

    # inf = VGGT's floor is not visible in a camera, so no guide can be built (counts as worse)
    T_all = chain_init(matches, base, cams) or Ts[med]
    T_all = fit(matches, T_all, base, sizes[base], Hg)
    P = np.vstack([apply_homography(Hg @ T_all[m[k]], as_points(m[u])) for m in matches
                   for k, u in (("cam_a", "uv_a"), ("cam_b", "uv_b"))])
    margin = 0.25 * (P.max(0) - P.min(0))
    box = (P.min(0) - margin, P.max(0) + margin)

    def guided(ms, Tv, s, T0):
        g = make_guide(Tv, Hg, base, sizes, box)
        return fit(ms, T0, base, sizes[base], Hg, guide=g, sigma_g=s, max_nfev=60, tol=1e-6) if g else None

    # 2. nested leave-one-neighbourhood-out
    ctr = np.array([(apply_homography(Hg @ T_all[m["cam_a"]], as_points(m["uv_a"]))[0]
                     + apply_homography(Hg @ T_all[m["cam_b"]], as_points(m["uv_b"]))[0]) / 2 for m in matches])

    def without(i, pool):
        return [j for j in pool if j != i and np.linalg.norm(ctr[j] - ctr[i]) > radius]

    rows, skipped = [], []
    for i, m in enumerate(matches):
        keep = without(i, range(len(matches)))
        tr = [matches[j] for j in keep]
        if chain_init(tr, base, cams) is None:        # clicks alone would be undetermined
            skipped.append(m.get("label", str(i)))
            continue
        # start from the training matches only: starting from T_all would leak the left-out match
        Tv = vggt_T(tr)
        Tc = fit(tr, chain_init(tr, base, cams) or Tv, base, sizes[base], Hg)
        inner = []
        for s in sigmas if len(sigmas) > 1 else ():
            e = []
            for j in keep:
                sub = [matches[q] for q in without(j, keep)]
                Tg = guided(sub, Tv, s, chain_init(sub, base, cams) or Tv) if len(sub) >= 4 else None
                e.append(gaps(Tg, Hg, [matches[j]])[0] if Tg else np.inf)
            inner.append(np.median(e))
        s = sigmas[int(np.argmin(inner))] if inner else sigmas[0]
        Tg = guided(tr, Tv, s, Tc)
        rows.append({"match": m.get("label", str(i)), "clicks": float(gaps(Tc, Hg, [m])[0]),
                     "vggt": float(gaps(Tv, Hg, [m])[0]),
                     "guided": float(gaps(Tg, Hg, [m])[0]) if Tg else float("inf"), "sigma": float(s)})
        log.info("left out %s: clicks %.2f  vggt %.2f  guided %.2f", rows[-1]["match"],
                 rows[-1]["clicks"], rows[-1]["vggt"], rows[-1]["guided"])
    out["leave_one_out"], out["not_testable"], out["radius"] = rows, skipped, radius
    if len(rows) < 5:
        out.update(passed=False, verdict=f"UNDECIDED: only {len(rows)} matches can be tested; add more, spread out",
                   conditions={}, summary=None, _T_vggt=vggt_T(matches))
        return out
    A = {k: np.array([r[k] for r in rows]) for k in ("clicks", "vggt", "guided")}
    out["summary"] = {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90, method="higher")),
                          "max": float(v.max())} for k, v in A.items()}
    s = float(np.median([r["sigma"] for r in rows]))
    Tv = vggt_T(matches)
    Tg = guided(matches, Tv, s, T_all)
    out["sigma"] = s
    if checks:
        out["checks"] = [{"label": c["label"], "clicks": float(gaps(T_all, Hg, [c])[0]),
                          "vggt": float(gaps(Tv, Hg, [c])[0]),
                          "guided": float(gaps(Tg, Hg, [c])[0]) if Tg else float("inf")} for c in checks]

    # 3. verdict.  Differences below MARGIN are click noise: ties, neither gains nor losses.
    n = len(rows)
    worse = int((A["guided"] > A["clicks"] + MARGIN).sum())
    S = out["summary"]
    d = {k: S["clicks"][k] - S["guided"][k] for k in ("median", "p90")}
    conds = {"median not higher": d["median"] >= 0,
             "90th percentile not higher": d["p90"] >= 0,
             f"median or 90th percentile lower by > {MARGIN}": max(d.values()) > MARGIN,
             f"clearly worse on at most 25% ({worse} of {n})": worse <= 0.25 * n}
    if checks:
        ck = {k: np.median([c[k] for c in out["checks"]]) for k in ("clicks", "guided")}
        conds["unused check points not clearly worse"] = ck["guided"] <= ck["clicks"] + MARGIN
    out["conditions"] = {k: bool(v) for k, v in conds.items()}
    out["passed"] = all(out["conditions"].values())
    out["verdict"] = ("PASS: VGGT as a soft guide lowers the held-out error" if out["passed"]
                      else "FAIL: keep VGGT out of the solver")
    out["_T_vggt"] = Tv
    return out


# ---------------------------------------------------------------- I/O
def sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def load_runs(npz_path) -> Tuple[List[Dict], Dict]:
    """Read ``vggt_raw.npz``: (runs, metadata)."""
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        runs = []
        for k, order in enumerate(meta["orders"]):
            runs.append({"order": order,
                         "K": {c: z[f"K_{k}"][i].astype(float) for i, c in enumerate(order)},
                         "Rt": {c: z[f"Rt_{k}"][i].astype(float) for i, c in enumerate(order)},
                         "depth": {c: z[f"depth_{k}"][i].astype(float) for i, c in enumerate(order)}})
    return runs, meta


def _draw_floor_grid(img, F, model, floor_px):
    """Draw the unit floor grid of a px -> floor map on the original (distorted) frame."""
    import cv2
    Hi = np.linalg.inv(F)
    X = apply_homography(F, floor_px)
    lo, hi = np.floor(X.min(0)) - 2, np.ceil(X.max(0)) + 2
    if not np.isfinite([lo, hi]).all() or (hi - lo).max() > 200:
        cv2.putText(img, "VGGT floor unusable in this camera", (40, 80), 0, 1.5, (0, 0, 255), 3)
        return img
    sgn = np.sign(np.median(np.c_[floor_px, np.ones(len(floor_px))] @ F[2]))
    segs = [np.c_[np.full(60, v), np.linspace(lo[1], hi[1], 60)] for v in np.arange(lo[0], hi[0] + 1)]
    segs += [np.c_[np.linspace(lo[0], hi[0], 60), np.full(60, v)] for v in np.arange(lo[1], hi[1] + 1)]
    for s in segs:
        u = apply_homography(Hi, s)
        ok = np.isfinite(u).all(1) & (np.sign(np.c_[u, np.ones(len(u))] @ F[2]) == sgn)
        d = np.full_like(u, np.nan)
        if ok.any():
            d[ok] = model.distort_points(u[ok])
        for p, q in zip(d[:-1], d[1:]):
            if np.isfinite([p, q]).all() and np.abs([p, q]).max() < 5000:
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (0, 255, 255), 1, cv2.LINE_AA)
    for p in model.distort_points(floor_px):
        cv2.circle(img, tuple(int(v) for v in p), 5, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def score_project(cfg: Dict, npz_path, check_file=None) -> Dict:
    """Score the current project's clicks against ``npz_path`` and write out/vggt/*."""
    import cv2
    from . import AssistUnavailable
    from ..io_utils import Paths, load_json, save_json
    from ..pipeline import load_constraints, load_image, load_matches, load_models

    paths = Paths(cfg)
    models = load_models(cfg)
    maps = load_json(paths.maps)
    if not maps:
        raise AssistUnavailable("run 'solve' and 'rectify' first")
    if not Path(npz_path).exists():
        raise AssistUnavailable(f"{npz_path} not found; run vm/run_vggt.py first")
    runs, meta = load_runs(npz_path)
    to_in, sizes = {}, {}
    for c in meta["cameras"]:
        f = paths.out / "undistorted" / f"{c}.png"
        if not f.exists() or sha1(f) != meta["image_sha1"][c]:
            raise AssistUnavailable(f"{f} is missing or changed since VGGT ran (re-run vm/run_vggt.py)")
        m = models[c]
        A = m.output_affine(cfg["distortion"]["output_view"], m.image_size)
        to_in[c] = input_transform(m.image_size, meta["input_size"]) @ A
        sizes[c] = m.image_size
    matches = load_matches(cfg, models)
    for m in matches:
        m["label"] = f"{m['cam_a']}-{m['cam_b']} #{m['index'] + 1}"
    squares: Dict[str, List[np.ndarray]] = {}
    for k in load_constraints(cfg):
        if k["type"] == "square":
            squares.setdefault(k["cam"], []).append(models[k["cam"]].undistort_points(k["points"]))
    if not squares:
        raise AssistUnavailable("mark at least one floor square (click-metric) first")
    base = max(squares, key=lambda c: len(squares[c]))
    Hg = np.array(maps["cameras"][base]["H_img_to_ground"])
    checks = []
    for p in (load_json(check_file) or {}).get("points", []) if check_file else []:
        checks.append({"label": p["label"], "cam_a": p["cam_a"], "cam_b": p["cam_b"],
                       "uv_a": models[p["cam_a"]].undistort_points(as_points(p["a"]))[0],
                       "uv_b": models[p["cam_b"]].undistort_points(as_points(p["b"]))[0]})
    r = score(runs, matches, squares, Hg, base, sizes, to_in, checks)
    r["vggt"] = {k: meta.get(k) for k in ("checkpoint", "vggt_commit", "input_size", "torch", "device")}
    out = paths.out / "vggt"
    out.mkdir(parents=True, exist_ok=True)
    Tv = r.pop("_T_vggt", None)
    save_json(out / "score.json", r)
    if Tv is not None:                                # floor grid overlay for the user's eye check
        fp = _floor_px(matches, squares)
        for c in sizes:
            img = _draw_floor_grid(load_image(paths, c).copy(), Hg @ Tv[c], models[c], fp[c])
            cv2.imwrite(str(out / f"floor_grid_{c}.jpg"), img)
    return r


def format_score(r: Dict) -> str:
    L = [f"VGGT check ({r['n_matches']} matches, reference {r['base']}; gaps in floor units)"]
    for k in r["runs"]:
        L.append("  order " + ",".join(k["order"]) + ": " + (
            "FAILED " + k["failed"] if "failed" in k else
            f"gap median {k['gap_median']:.2f} max {k['gap_max']:.2f}, plane rms {100 * k['plane_rel_rms']:.1f}%"
            + "".join(f", {n[8:]} squares: angle {v['angle_rms_deg']:.1f} deg, sides {v['side_spread_pct']:.0f}%"
                      for n, v in k.items() if n.startswith("squares_"))))
    if "order_disagreement" in r:
        L.append(f"  typical disagreement between image orders: {r['order_disagreement']:.2f}")
    if r.get("not_testable"):
        L.append("  not testable (too few other matches): " + ", ".join(r["not_testable"]))
    if r.get("summary"):
        K = ("clicks", "vggt", "guided")
        L.append(f"  {'left-out match':36s}  clicks    vggt  guided")
        L += [f"  {x['match']:36s} " + " ".join(f"{x[k]:7.2f}" for k in K) for x in r["leave_one_out"]]
        for n, lab in (("median", "median"), ("p90", "90th percentile")):
            L.append(f"  {lab:36s} " + " ".join(f"{r['summary'][k][n]:7.2f}" for k in K))
        L += [f"  {'check: ' + c['label']:36s} " + " ".join(f"{c[k]:7.2f}" for k in K) for c in r.get("checks", [])]
        L += [f"  [{'ok' if v else 'NO'}] {k}" for k, v in r["conditions"].items()]
    L.append(r["verdict"])
    return "\n".join(L)
