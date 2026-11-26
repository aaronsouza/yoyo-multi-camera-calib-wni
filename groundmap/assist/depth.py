"""OPTIONAL monocular-depth diagnostic.  Never feeds the solver.

Runs a pretrained relative-depth model (default Depth Anything V2 small via
transformers) on the distortion-corrected frame and compares it, on the
confirmed floor mask, with the depth implied by the solved ground homography
(camera recovered as in the human-height step).  Reported:

* Spearman rank correlation between model output and homography inverse depth
  (rank-based, so the model's unknown scale/shift does not matter);
* R^2 of an affine fit  model ~ a / z + b.

High agreement is weak supporting evidence; low agreement is a prompt to look
at the report, not a verdict - monocular depth is unreliable on glossy /
reflective floors (common in showrooms), on residual lens distortion, and on
textureless regions.  A specular-pixel fraction is reported as a glossiness hint.
"""
from __future__ import annotations

import logging
from typing import Dict

import cv2
import numpy as np
from scipy.stats import spearmanr

from . import device, require_package
from ..geometry import apply_homography
from ..metric import camera_from_ground_homography

log = logging.getLogger(__name__)


def run_depth_model(img_bgr: np.ndarray, cfg: Dict) -> np.ndarray:
    tr = require_package("transformers", "transformers")
    from PIL import Image
    dc = cfg["assist"]["depth"]
    dev = device(cfg)
    pipe = tr.pipeline("depth-estimation", model=dc["model"], device=0 if dev == "cuda" else -1)
    out = pipe(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))
    d = out["predicted_depth"]
    d = d.squeeze().cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
    return cv2.resize(d.astype(np.float32), (img_bgr.shape[1], img_bgr.shape[0]))


def depth_agreement(model_out: np.ndarray, F_img_to_ground: np.ndarray, principal_point,
                    floor_mask: np.ndarray, img_bgr: np.ndarray, n_samples: int = 20000,
                    seed: int = 0) -> Dict:
    """Compare model output with homography inverse depth on floor pixels (undistorted frame)."""
    ys, xs = np.nonzero(floor_mask)
    if len(xs) < 100:
        return {"ok": False, "reason": "floor mask too small"}
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(xs), min(n_samples, len(xs)), replace=False)
    uv = np.c_[xs[sel], ys[sel]].astype(float)
    g = apply_homography(F_img_to_ground, uv)
    # the sign of the recovered pose is fixed with floor points the camera actually sees
    cam = camera_from_ground_homography(np.linalg.inv(F_img_to_ground), principal_point,
                                        np.median(g[np.isfinite(g).all(1)], axis=0))
    if not cam["ok"]:
        return {"ok": False, "reason": cam["reason"]}
    z = (np.c_[g, np.zeros(len(g))] @ cam["R"].T + cam["t"])[:, 2]
    ok = z > 0
    inv_z = 1.0 / z[ok]
    m = model_out[ys[sel][ok], xs[sel][ok]]
    rho = float(spearmanr(m, inv_z).correlation)
    A = np.c_[inv_z, np.ones_like(inv_z)]
    coef, *_ = np.linalg.lstsq(A, m, rcond=None)
    r2 = float(1 - np.sum((m - A @ coef) ** 2) / np.sum((m - m.mean()) ** 2))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    spec = float(np.mean((hsv[..., 2][floor_mask] > 240) & (hsv[..., 1][floor_mask] < 40)))
    notes = ["diagnostic only - not used by the solver"]
    if spec > 0.03:
        notes.append(f"{100 * spec:.0f}% of floor pixels are specular highlights: glossy floor, "
                     "monocular depth is unreliable here")
    if rho < 0.8:
        notes.append("low agreement: inspect the report; may be a model failure (glossy floor, "
                     "residual distortion) rather than a homography error")
    return {"ok": True, "spearman": rho, "r2_affine_inverse_depth": r2,
            "specular_fraction": spec, "n": int(ok.sum()), "notes": notes}
