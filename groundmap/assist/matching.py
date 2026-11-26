"""Candidate floor correspondences between two cameras (proposals only).

* ``sift`` (default, OpenCV only): SIFT + Lowe ratio test + mutual check.
* ``loftr``: kornia's pretrained LoFTR (indoor), used only if kornia is installed.

Candidates are kept only on the user-confirmed floor masks of both cameras,
then geometrically verified with MAGSAC on distortion-corrected coordinates
(a loose threshold: it only removes obvious garbage - the user still accepts or
rejects every single proposal).  Finally they are thinned to one per grid
cell so accepted matches cover the floor evenly.

Expect few or no candidates for wide-baseline CCTV pairs (very different
viewpoints, glossy floors); that is normal and the manual workflow remains.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import AssistUnavailable, device, require_package
from ..distortion import DistortionModel

log = logging.getLogger(__name__)


def _sift(ga, gb, ma, mb, ratio):
    sift = cv2.SIFT_create(nfeatures=8000)
    ka, da = sift.detectAndCompute(ga, ma)
    kb, db = sift.detectAndCompute(gb, mb)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = {m.queryIdx: m.trainIdx for m in bf.match(db, da)}
    pa, pb, sc = [], [], []
    for pair in ab:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and ba.get(m.trainIdx) == m.queryIdx:
            pa.append(ka[m.queryIdx].pt)
            pb.append(kb[m.trainIdx].pt)
            sc.append(1.0 - m.distance / max(n.distance, 1e-9))
    return np.array(pa).reshape(-1, 2), np.array(pb).reshape(-1, 2), np.array(sc)


def _loftr(ga, gb, cfg):
    kornia = require_package("kornia", "kornia")
    import torch
    dev = device(cfg)
    matcher = kornia.feature.LoFTR(pretrained="indoor_new").to(dev).eval()
    s = 640.0 / max(ga.shape[1], gb.shape[1])

    def prep(g):
        g2 = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return torch.from_numpy(g2).float()[None, None].to(dev) / 255.0
    with torch.inference_mode():
        out = matcher({"image0": prep(ga), "image1": prep(gb)})
    pa = out["keypoints0"].cpu().numpy() / s
    pb = out["keypoints1"].cpu().numpy() / s
    return pa, pb, out["confidence"].cpu().numpy()


def _thin(pa, pb, sc, size, cells=(10, 6), per_cell=1):
    w, h = size
    cx = np.clip((pa[:, 0] / w * cells[0]).astype(int), 0, cells[0] - 1)
    cy = np.clip((pa[:, 1] / h * cells[1]).astype(int), 0, cells[1] - 1)
    keep = []
    for cell in set(zip(cx, cy)):
        idx = np.nonzero((cx == cell[0]) & (cy == cell[1]))[0]
        keep += list(idx[np.argsort(-sc[idx])][:per_cell])
    keep = np.array(sorted(keep, key=lambda i: -sc[i]), int)
    return keep


def propose_pairs(img_a: np.ndarray, img_b: np.ndarray, mask_a: Optional[np.ndarray],
                  mask_b: Optional[np.ndarray], model_a: DistortionModel, model_b: DistortionModel,
                  cfg: Dict) -> List[Dict]:
    """Ranked candidate matches (pairs-mode items, distorted pixel coordinates)."""
    mc = cfg["assist"]["matching"]
    if mc.get("require_floor_mask", True) and (mask_a is None or mask_b is None):
        raise AssistUnavailable("confirm floor masks for both cameras first (click-mask, "
                                "optionally from propose-floor); candidates must lie on the floor")
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    ma = mask_a.astype(np.uint8) * 255 if mask_a is not None else None
    mb = mask_b.astype(np.uint8) * 255 if mask_b is not None else None
    method = mc.get("method", "sift")
    if method == "loftr":
        pa, pb, sc = _loftr(ga, gb, cfg)
    else:
        pa, pb, sc = _sift(ga, gb, ma, mb, mc.get("ratio", 0.8))
    if len(pa) and mask_a is not None:
        ia = np.clip(np.round(pa).astype(int), 0, [ga.shape[1] - 1, ga.shape[0] - 1])
        ib = np.clip(np.round(pb).astype(int), 0, [gb.shape[1] - 1, gb.shape[0] - 1])
        on = mask_a[ia[:, 1], ia[:, 0]] & mask_b[ib[:, 1], ib[:, 0]]
        pa, pb, sc = pa[on], pb[on], sc[on]
    log.info("%s: %d raw floor candidates", method, len(pa))
    if len(pa) < 8:
        log.warning("only %d floor candidates; matching across these viewpoints is hard - "
                    "continue manually", len(pa))
        return []
    ua, ub = model_a.undistort_points(pa), model_b.undistort_points(pb)
    _, inl = cv2.findHomography(ua.astype(np.float32), ub.astype(np.float32), cv2.USAC_MAGSAC,
                                mc.get("verify_thresh_px", 10.0))
    if inl is None:
        return []
    inl = inl.ravel().astype(bool)
    # A weak consensus on a repetitive floor (tiles!) is often a period-shifted false model,
    # so demand both an absolute count and a minimum inlier ratio before proposing anything.
    if inl.sum() < mc.get("min_inliers", 8) or inl.mean() < mc.get("min_inlier_ratio", 0.3):
        log.warning("geometric verification is weak (%d of %d candidates; repetitive texture or "
                    "wide baseline); no proposals - continue manually", int(inl.sum()), len(inl))
        return []
    pa, pb, sc = pa[inl], pb[inl], sc[inl]
    keep = _thin(pa, pb, sc, (ga.shape[1], ga.shape[0]))[: mc.get("max_proposals", 40)]
    return [{"a": pa[i].tolist(), "b": pb[i].tolist(), "source": method, "score": float(sc[i])}
            for i in keep]
