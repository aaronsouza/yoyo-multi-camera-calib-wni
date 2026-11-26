"""Straight-edge proposals for distortion fitting (OpenCV LSD + segment chaining).

Lens distortion bends long straight edges, so LSD returns them as chains of
short, nearly collinear segments.  We chain segments whose endpoints are close
and whose directions differ by a small angle into polylines - gentle curvature
(distortion) is allowed, sharp turns (genuinely curved or different objects)
are not.  Polylines far from the image centre are ranked first because they
constrain the distortion parameter best.  Every proposal must be confirmed in
the clicker: LSD cannot tell a straight-in-reality edge from a curved one.
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np


def detect_segments(gray: np.ndarray, min_len: float = 25.0) -> np.ndarray:
    """LSD segments ``(N, 4)`` (x1, y1, x2, y2) of at least ``min_len`` px."""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(gray)[0]
    if segs is None:
        return np.zeros((0, 4))
    segs = segs.reshape(-1, 4).astype(float)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[L >= min_len]


def _angle(d1, d2) -> float:
    c = abs(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))


def chain_segments(segs: np.ndarray, max_gap: float = 20.0, max_turn_deg: float = 8.0
                   ) -> List[np.ndarray]:
    """Greedy chaining of nearly collinear, nearly touching segments into polylines."""
    n = len(segs)
    used = np.zeros(n, bool)
    order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
    P1, P2 = segs[:, :2], segs[:, 2:]
    chains = []
    for s in order:
        if used[s]:
            continue
        used[s] = True
        pts = [P1[s].copy(), P2[s].copy()]
        for end in (1, 0):                               # extend forward, then backward
            while True:
                tip = pts[-1] if end else pts[0]
                prev = pts[-2] if end else pts[1]
                d = tip - prev
                best, best_d, flip = None, max_gap, False
                for j in np.nonzero(~used)[0]:
                    for f, (a, b) in enumerate(((P1[j], P2[j]), (P2[j], P1[j]))):
                        g = np.linalg.norm(a - tip)
                        if g < best_d and _angle(d, b - a) < max_turn_deg and \
                                (g < 3 or _angle(d, a - tip) < 2 * max_turn_deg) and (b - a) @ d > 0:
                            best, best_d, flip = j, g, bool(f)
                if best is None:
                    break
                used[best] = True
                a, b = (P2[best], P1[best]) if flip else (P1[best], P2[best])
                if end:
                    pts += [a.copy(), b.copy()]
                else:
                    pts = [b.copy(), a.copy()] + pts
        chains.append(np.array(pts))
    return chains


def resample(poly: np.ndarray, step: float = 40.0) -> np.ndarray:
    """Points every ``step`` px along a polyline (endpoints kept)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return poly[:1]
    t = np.linspace(0, d[-1], max(3, int(d[-1] / step) + 1))
    return np.c_[np.interp(t, d, poly[:, 0]), np.interp(t, d, poly[:, 1])]


def propose_lines(img: np.ndarray, cfg_lines: Dict) -> List[Dict]:
    """Ranked straight-edge proposals for one frame (lines mode items)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    segs = detect_segments(gray, cfg_lines.get("min_segment_px", 25))
    chains = chain_segments(segs, cfg_lines.get("max_gap_px", 20), cfg_lines.get("max_turn_deg", 8))
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    r = 0.5 * np.hypot(w, h)
    out = []
    for ch in chains:
        L = float(np.sum(np.linalg.norm(np.diff(ch, axis=0), axis=1)))
        if L < cfg_lines.get("min_length_px", 150):
            continue
        pts = resample(ch, cfg_lines.get("sample_step_px", 40))
        mid_dist = np.linalg.norm(pts.mean(0) - c) / r
        score = (L / r) * (0.5 + mid_dist)
        out.append({"points": pts.tolist(), "source": "lsd", "score": float(score)})
    out.sort(key=lambda p: -p["score"])
    return out[: cfg_lines.get("max_proposals", 30)]
