"""Cross-camera pixel mapping from saved calibration (lens + pairwise homographies).

    from crosscam import CrossCam
    cc = CrossCam.from_config("config.yaml")
    u_b, v_b, ok = cc.map_point("cash_counter", "display_view", 1125.0, 465.0)

A pixel in camera A (as seen in A's footage) is mapped to camera B in three steps:

    1. undistort in A   (division model, lens/<A>.json)
    2. apply H_A->B     (homographies.json; B->A uses the inverse matrix)
    3. re-distort in B  (lens/<B>.json)

Valid only for points ON THE FLOOR, for footage from the same cameras at the same resolution.
Nothing is estimated here: the files are only read and applied.  Needs numpy (+ OpenCV for frames).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- lens (division model)
class Lens:
    """One-parameter division model (Fitzgibbon 2001), as fitted by the calibration.

        undistorted = c + r_n * d / (1 + lambda * |d|^2),   d = (distorted - c) / r_n
    """

    def __init__(self, d: Dict):
        if d.get("model") != "division":
            raise ValueError(f"unsupported lens model {d.get('model')!r}")
        self.lam = float(d["lambda"])
        self.center = np.asarray(d["center"], float)
        self.r_norm = float(d["r_norm"])
        self.image_size = (int(d["image_size"][0]), int(d["image_size"][1]))   # (width, height)

    def undistort(self, pts) -> np.ndarray:
        """Distorted (footage) pixels -> undistorted pixels; NaN where invalid."""
        p = np.asarray(pts, float).reshape(-1, 2)
        d = (p - self.center) / self.r_norm
        den = 1.0 + self.lam * (d ** 2).sum(1)
        out = self.center + self.r_norm * d / den[:, None]
        out[den <= 1e-6] = np.nan
        return out

    def distort(self, pts) -> np.ndarray:
        """Undistorted pixels -> distorted (footage) pixels; NaN where invalid."""
        p = np.asarray(pts, float).reshape(-1, 2)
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


def apply_h(H: np.ndarray, pts) -> Tuple[np.ndarray, np.ndarray]:
    """Points through a homography: (mapped points, homogeneous w)."""
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3], q[:, 2]


# --------------------------------------------------------------------------- calibration
class CrossCam:
    """Saved lens models + pairwise homographies of a fixed camera set."""

    def __init__(self, calib_dir: str | Path, lens_dir: str = "lens", homographies: str = "homographies.json"):
        calib_dir = Path(calib_dir)
        self.lens: Dict[str, Lens] = {}
        for f in sorted((calib_dir / lens_dir).glob("*.json")):
            self.lens[f.stem] = Lens(json.loads(f.read_text(encoding="utf-8")))
        data = json.loads((calib_dir / homographies).read_text(encoding="utf-8"))
        self.H: Dict[Tuple[str, str], np.ndarray] = {}
        self.info: Dict[Tuple[str, str], Dict] = {}
        for p in data["pairs"]:
            a, b = p["cam_a"], p["cam_b"]
            H = np.asarray(p["H_a_to_b"], float)
            self.H[(a, b)] = H
            self.H[(b, a)] = np.linalg.inv(H)
            self.info[(a, b)] = self.info[(b, a)] = {k: v for k, v in p.items() if k != "H_a_to_b"}

    @classmethod
    def from_config(cls, path: str | Path = "config.yaml") -> "CrossCam":
        import yaml
        path = Path(path)
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        c = cfg.get("calibration", {})
        cc = cls(path.parent / c.get("dir", "calibration"), c.get("lens_dir", "lens"),
                 c.get("homographies", "homographies.json"))
        want = cfg.get("cameras")
        if want:
            missing = [x for x in want if x not in cc.lens]
            if missing:
                raise ValueError(f"no lens file for {missing}")
        return cc

    @property
    def cameras(self):
        return sorted(self.lens)

    def pairs(self):
        """Available (a, b) directions."""
        return sorted(self.H)

    def homography(self, a: str, b: str) -> np.ndarray:
        if (a, b) not in self.H:
            raise KeyError(f"no homography between {a} and {b}; available: {sorted(set(self.info))}")
        return self.H[(a, b)]

    # ---------------------------------------------------------------- points
    def map_points(self, a: str, b: str, pts) -> Tuple[np.ndarray, np.ndarray]:
        """Footage pixels of camera a -> footage pixels of camera b.

        Returns (points (N, 2), ok (N,)): ok is False where the result is not finite or falls
        outside camera b's frame.
        """
        H = self.homography(a, b)
        qu, _ = apply_h(H, self.lens[a].undistort(pts))
        q = self.lens[b].distort(qu)
        W, Hh = self.lens[b].image_size
        ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < Hh)
        return q, ok

    def map_point(self, a: str, b: str, u: float, v: float) -> Tuple[float, float, bool]:
        q, ok = self.map_points(a, b, [[u, v]])
        return float(q[0, 0]), float(q[0, 1]), bool(ok[0])

    def magnification(self, a: str, b: str, u: float, v: float, eps: float = 2.0) -> float:
        """How many times larger a small floor patch at (u, v) of camera a looks in camera b.

        sqrt(|det J|) of the full a->b pixel map (lens + homography), by central differences.
        For cameras looking at the same floor point it ranks them by closeness: footage pixels
        per floor area grow as the camera gets nearer (and also with focal length and with a
        less oblique view).  1.0 for b == a; NaN where the map is not defined.
        """
        if a == b:
            return 1.0
        p = np.array([[u + eps, v], [u - eps, v], [u, v + eps], [u, v - eps]], float)
        q, _ = self.map_points(a, b, p)
        J = np.c_[q[0] - q[1], q[2] - q[3]] / (2 * eps)
        return float(np.sqrt(abs(np.linalg.det(J)))) if np.isfinite(J).all() else float("nan")

    # ---------------------------------------------------------------- frames
    def warp_frame(self, a: str, b: str, frame_a: np.ndarray,
                   out_size: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Camera a's frame re-drawn in camera b's view (floor only), with a validity mask.

        For every pixel of b: undistort (b) -> H_b->a -> distort (a) -> sample frame_a.
        Only the floor lines up; anything above the floor appears smeared.
        """
        import cv2
        W, Hh = out_size or self.lens[b].image_size
        xs, ys = np.meshgrid(np.arange(W, dtype=float), np.arange(Hh, dtype=float))
        pb = np.c_[xs.ravel(), ys.ravel()]
        qu, w = apply_h(self.homography(b, a), self.lens[b].undistort(pb))
        qa = self.lens[a].distort(qu)
        wa, ha = self.lens[a].image_size
        inside = np.isfinite(qa).all(1) & (qa[:, 0] >= 0) & (qa[:, 0] <= wa - 1) & \
            (qa[:, 1] >= 0) & (qa[:, 1] <= ha - 1)
        # the floor seen by both cameras is on one side of the horizon (the side most pixels land on)
        side = np.sign(np.median(w[inside])) if inside.any() else 1.0
        valid = inside & (w * side > 0)
        qa[~valid] = -1
        mx = qa[:, 0].reshape(Hh, W).astype(np.float32)
        my = qa[:, 1].reshape(Hh, W).astype(np.float32)
        out = cv2.remap(frame_a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out, valid.reshape(Hh, W)
