"""Synthetic store with three distorted virtual cameras, for tests and the demo.

Generates a complete project directory -- frames, click files in exactly the
format the clicker writes, a config, and ``truth.json`` -- so the real pipeline
can be run on it and compared with ground truth.

World frame: X, Y on the floor (metres), Z up.  Floor = 14 m x 10 m with
0.6 m square tiles.  Each camera is a pinhole (square pixels, principal point
at the image centre) followed by one-parameter division-model distortion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .distortion import DivisionModel
from .geometry import apply_homography, apply_homography_w
from .io_utils import save_json

SIZE = (1280, 720)
FLOOR = (14.0, 10.0)
TILE = 0.6


@dataclass
class VirtualCamera:
    name: str
    K: np.ndarray
    R: np.ndarray        # world -> camera
    t: np.ndarray
    lam: float

    @property
    def model(self) -> DivisionModel:
        return DivisionModel(self.lam, SIZE)

    @property
    def H_ground(self) -> np.ndarray:
        """Ground (X, Y) metres -> undistorted pixels."""
        return self.K @ np.c_[self.R[:, 0], self.R[:, 1], self.t]

    def project(self, Xw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> distorted pixels, depth."""
        Pc = Xw @ self.R.T + self.t
        uv = (Pc @ self.K.T)
        und = uv[:, :2] / uv[:, 2:3]
        return self.model.distort_points(und), Pc[:, 2]

    def visible(self, uvd: np.ndarray, depth: np.ndarray, margin: float = 8) -> np.ndarray:
        return (depth > 0.3) & np.isfinite(uvd).all(1) & (uvd[:, 0] > margin) & \
            (uvd[:, 0] < SIZE[0] - margin) & (uvd[:, 1] > margin) & (uvd[:, 1] < SIZE[1] - margin)


def look_at(name: str, C, target, f: float, lam: float) -> VirtualCamera:
    C = np.asarray(C, float)
    fwd = np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    K = np.array([[f, 0, (SIZE[0] - 1) / 2], [0, f, (SIZE[1] - 1) / 2], [0, 0, 1.0]])
    return VirtualCamera(name, K, R, -R @ C, lam)


def default_cameras(disconnect: Optional[str] = None) -> Dict[str, VirtualCamera]:
    cams = {
        "cash_counter": look_at("cash_counter", (1.0, 1.0, 3.0), (6.5, 5.5, 0), 620, -0.28),
        "display_view": look_at("display_view", (13.0, 1.5, 3.0), (7.0, 5.5, 0), 600, -0.22),
        "main_entry": look_at("main_entry", (7.0, 9.6, 3.2), (6.5, 3.5, 0), 640, -0.32),
    }
    if disconnect:
        # same camera, but looking at a separate room 30 m away: no shared floor
        c = cams[disconnect]
        cams[disconnect] = look_at(disconnect, (7.0, 40.0, 3.0), (7.0, 34.0, 0), 640, c.lam)
    return cams


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def floor_texture(seed: int = 0, res: float = 0.01) -> np.ndarray:
    """BGR texture of the floor at ``res`` metres/pixel: tiles, grout, blotches, rugs."""
    rng = np.random.default_rng(seed)
    W, H = int(FLOOR[0] / res), int(FLOOR[1] / res)
    base = rng.normal(0, 1, (H // 8 + 1, W // 8 + 1)).astype(np.float32)
    base = cv2.resize(cv2.GaussianBlur(base, (0, 0), 2), (W, H))
    fine = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5)
    val = 170 + 18 * base + 10 * fine
    tex = np.stack([val * 0.95, val * 0.97, val], -1)
    # tile-to-tile shade variation and grout lines
    tpx = int(TILE / res)
    shades = rng.normal(0, 6, (H // tpx + 2, W // tpx + 2))
    yy, xx = np.mgrid[0:H, 0:W]
    tex += shades[yy // tpx, xx // tpx][..., None]
    grout = ((xx % tpx) < 2) | ((yy % tpx) < 2)
    tex[grout] = (90, 95, 100)
    for _ in range(4):  # rugs / patterned areas
        x0, y0 = rng.integers(0, W - 250), rng.integers(0, H - 200)
        w_, h_ = rng.integers(120, 250), rng.integers(100, 200)
        col = rng.uniform(40, 200, 3)
        patch = col + 25 * rng.normal(0, 1, (h_, w_, 1))
        tex[y0:y0 + h_, x0:x0 + w_] = patch
    return np.clip(tex, 0, 255).astype(np.uint8)


def render_camera(cam: VirtualCamera, tex: np.ndarray, res: float = 0.01, seed: int = 0,
                  gain: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Render a distorted frame; returns (BGR image, floor mask)."""
    w, h = SIZE
    xs, ys = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    pd = np.c_[xs.ravel(), ys.ravel()]
    pu = cam.model.undistort_points(pd)
    g, wv = apply_homography_w(np.linalg.inv(cam.H_ground), pu)
    # ray hits the floor in front of the camera?
    Xw = np.c_[g, np.zeros(len(g))]
    depth = (Xw @ cam.R.T + cam.t)[:, 2]
    on = np.isfinite(g).all(1) & (depth > 0) & (g[:, 0] >= 0) & (g[:, 0] < FLOOR[0]) & \
        (g[:, 1] >= 0) & (g[:, 1] < FLOOR[1])
    mx = np.where(on, g[:, 0] / res, -1).reshape(h, w).astype(np.float32)
    my = np.where(on, g[:, 1] / res, -1).reshape(h, w).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rng = np.random.default_rng(seed)
    wall = (120 + 40 * np.sin(xs / 37.0 + seed) + 10 * rng.normal(0, 1, (h, w)))[..., None]
    wall = np.clip(np.repeat(wall, 3, -1) * [1.0, 0.95, 0.9], 0, 255)
    on2 = on.reshape(h, w)
    out = np.where(on2[..., None], img * gain, wall)
    out += rng.normal(0, 2.0, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), on2


# --------------------------------------------------------------------------
# Click synthesis
# --------------------------------------------------------------------------
def _sample_visible_ground(cams: Sequence[VirtualCamera], rng, n: int, max_tries: int = 20000,
                           max_dist: float = 11.0) -> np.ndarray:
    out = []
    for _ in range(max_tries):
        if len(out) >= n:
            break
        X = rng.uniform([0.2, 0.2], [FLOOR[0] - 0.2, FLOOR[1] - 0.2])
        ok = True
        for c in cams:
            uv, d = c.project(np.r_[X, 0][None])
            C = -c.R.T @ c.t
            if not c.visible(uv, d, 25)[0] or np.linalg.norm(C[:2] - X) > max_dist:
                ok = False
                break
        if ok:
            out.append(X)
    return np.array(out).reshape(-1, 2)


def synth_lines(cam: VirtualCamera, rng, n_lines: int = 10, noise: float = 0.5) -> List[List]:
    cands = []
    for k in range(int(FLOOR[0] / TILE) + 1):
        cands.append(("x", k * TILE))
    for k in range(int(FLOOR[1] / TILE) + 1):
        cands.append(("y", k * TILE))
    polys = []
    for axis, val in cands:
        s = np.linspace(0, FLOOR[1] if axis == "x" else FLOOR[0], 300)
        P = np.c_[np.full_like(s, val), s] if axis == "x" else np.c_[s, np.full_like(s, val)]
        uv, d = cam.project(np.c_[P, np.zeros(len(P))])
        vis = cam.visible(uv, d, 15)
        if vis.sum() < 20:
            continue
        # longest contiguous visible run
        idx = np.nonzero(vis)[0]
        runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
        run = max(runs, key=len)
        q = uv[run]
        ext = np.linalg.norm(q[-1] - q[0])
        if ext < 250:
            continue
        sel = q[np.linspace(0, len(q) - 1, 12).astype(int)]
        polys.append((ext, axis, sel + noise * rng.standard_normal(sel.shape)))
    polys.sort(key=lambda t: -t[0])
    xs = [p for p in polys if p[1] == "x"][: n_lines // 2]
    ys = [p for p in polys if p[1] == "y"][: n_lines - len(xs)]
    return [p[2].tolist() for p in xs + ys]


def synth_project(root: str | Path, seed: int = 0, disconnect: Optional[str] = None,
                  n_pairs: int = 20, n_outliers: int = 2, click_noise: float = 1.0,
                  n_people: int = 12, with_metric: bool = True, with_people: bool = True,
                  with_lines: bool = True, with_masks: bool = True) -> Dict:
    """Write a complete synthetic project under ``root``; returns the truth dict."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    cams = default_cameras(disconnect)
    names = sorted(cams)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "clicks").mkdir(parents=True, exist_ok=True)
    tex = floor_texture(seed)
    masks = {}
    for i, n in enumerate(names):
        img, fm = render_camera(cams[n], tex, seed=seed + i, gain=[1.0, 0.85, 1.12][i % 3])
        cv2.imwrite(str(root / "frames" / f"{n}.png"), img)
        masks[n] = fm

    # straight lines
    if with_lines:
        for n in names:
            save_json(root / "clicks" / f"lines_{n}.json",
                      {"camera": n, "image_size": SIZE, "polylines": synth_lines(cams[n], rng)})

    # pair correspondences (+ some 3-view tracks with ids, + outliers)
    truth_tracks = {}
    tri = _sample_visible_ground([cams[n] for n in names], rng, 6)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            G = _sample_visible_ground([cams[a], cams[b]], rng, n_pairs)
            if len(G) < 4:
                continue
            matches = []
            for k, X in enumerate(list(G) + list(tri)):
                ua, _ = cams[a].project(np.r_[X, 0][None])
                ub, _ = cams[b].project(np.r_[X, 0][None])
                ua = ua[0] + click_noise * rng.standard_normal(2)
                ub = ub[0] + click_noise * rng.standard_normal(2)
                m = {"a": ua.tolist(), "b": ub.tolist(), "source": "manual"}
                if k >= len(G):
                    m["id"] = f"tri{k - len(G)}"
                    truth_tracks[m["id"]] = X.tolist()
                else:
                    truth_tracks[f"{a}__{b}#{len(matches)}"] = X.tolist()
                matches.append(m)
            for k in range(min(n_outliers, len(G))):
                matches[k * 3]["b"] = (np.array(matches[k * 3]["b"]) +
                                       rng.uniform(35, 80, 2) * rng.choice([-1, 1], 2)).tolist()
                truth_tracks[f"{a}__{b}#{k * 3}"] = None  # outlier
            save_json(root / "clicks" / f"pairs_{a}__{b}.json",
                      {"cameras": [a, b], "matches": matches})

    # metric shape constraints: 2x2-tile squares + right angles, and one tile grid
    if with_metric:
        for ci, n in enumerate(names):
            cons = []
            tries = 0
            while len(cons) < 3 and tries < 2000:
                tries += 1
                o = TILE * rng.integers(0, int(FLOOR[0] / TILE) - 2, 2) * [1, 1]
                o[1] = TILE * rng.integers(0, int(FLOOR[1] / TILE) - 2)
                sq = np.array([o, o + [2 * TILE, 0], o + [2 * TILE, 2 * TILE], o + [0, 2 * TILE]])
                uv, d = cams[n].project(np.c_[sq, np.zeros(4)])
                C = -cams[n].R.T @ cams[n].t
                if cams[n].visible(uv, d, 20).all() and np.linalg.norm(sq.mean(0) - C[:2]) < 7:
                    cons.append({"type": "square", "points": (uv + 0.7 * rng.standard_normal(uv.shape)).tolist(),
                                 "source": "manual"})
            save_json(root / "clicks" / f"metric_{n}.json", {"camera": n, "constraints": cons})
        # tile grid (4 x 5 corners) in the first camera that can see one
        for n in names:
            done = False
            for _ in range(2000):
                o = TILE * np.array([rng.integers(0, 20), rng.integers(0, 13)])
                P = np.array([o + TILE * np.array([c, r]) for r in range(4) for c in range(5)])
                uv, d = cams[n].project(np.c_[P, np.zeros(len(P))])
                C = -cams[n].R.T @ cams[n].t
                if cams[n].visible(uv, d, 20).all() and np.linalg.norm(P.mean(0) - C[:2]) < 6:
                    save_json(root / "clicks" / f"tiles_{n}.json",
                              {"camera": n, "grids": [{"rows": 4, "cols": 5,
                                                       "points": (uv + 0.7 * rng.standard_normal(uv.shape)).tolist(),
                                                       "source": "manual"}]})
                    done = True
                    break
            if done:
                break

    # people (head/foot)
    heights = []
    if with_people:
        per = {n: [] for n in names}
        tries = 0
        while sum(len(v) for v in per.values()) < n_people and tries < 20000:
            tries += 1
            n = names[rng.integers(0, len(names))]
            if disconnect == n:
                continue
            X = rng.uniform([0.5, 0.5], [FLOOR[0] - 0.5, FLOOR[1] - 0.5])
            h = float(rng.normal(1.70, 0.07))
            uv, d = cams[n].project(np.array([[X[0], X[1], 0], [X[0], X[1], h]]))
            C = -cams[n].R.T @ cams[n].t
            if cams[n].visible(uv, d, 15).all() and np.linalg.norm(X - C[:2]) < 8:
                per[n].append({"foot": (uv[0] + rng.standard_normal(2)).tolist(),
                               "head": (uv[1] + rng.standard_normal(2)).tolist(),
                               "source": "manual"})
                heights.append(h)
        for n, lst in per.items():
            if lst:
                save_json(root / "clicks" / f"people_{n}.json", {"camera": n, "people": lst})

    # floor masks (as polygons, like the clicker would save)
    if with_masks:
        for n in names:
            cnts, _ = cv2.findContours(masks[n].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            polys = [c.reshape(-1, 2).tolist() for c in cnts if cv2.contourArea(c) > 500]
            save_json(root / "clicks" / f"mask_{n}.json", {"camera": n, "polygons": polys})

    cfg = {"frames_dir": "frames", "clicks_dir": "clicks", "out_dir": "out",
           "cameras": {n: f"{n}.png" for n in names},
           "validate": {"mc_samples": 30}}
    import yaml
    with open(root / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    truth = {"cameras": {n: {"H_ground_to_undist": c.H_ground, "lambda": c.lam, "K": c.K,
                             "R": c.R, "t": c.t, "center_world": -c.R.T @ c.t}
                         for n, c in cams.items()},
             "tracks": truth_tracks, "person_heights": heights, "disconnected": disconnect,
             "units": "m", "note": "world Y axis is flipped (y_map = -Y) when comparing, "
                                   "because maps are drawn as top views with y pointing down"}
    save_json(root / "truth.json", truth)
    return truth
