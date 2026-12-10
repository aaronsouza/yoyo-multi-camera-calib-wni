"""Pairwise homography estimation between two (undistorted) camera views.

Pipeline for one camera pair (a -> b):

1. split clicked matches into train / held-out test sets (default 70/30);
2. robust estimate on train with MAGSAC++ (``cv2.USAC_MAGSAC``) or RANSAC
   to reject bad clicks;
3. normalised DLT (Hartley) on the inliers;
4. Levenberg-Marquardt refinement of the symmetric transfer error
       sum_k |pi(H a_k) - b_k|^2 + |pi(H^-1 b_k) - a_k|^2 ;
5. covariance of H from click noise, either first-order (Criminisi et al.
   1999: propagate isotropic click noise through the estimator with its
   Jacobian, Lambda_h = J Lambda_x J^T) or Monte Carlo;
6. transfer errors on the held-out points.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import (apply_homography, as_points, frobenius_normalize, hartley_normalization,
                       homography_param_jacobian, normalize_homography)

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------
def dlt_homography(src, dst) -> np.ndarray:
    """Normalised DLT: ``dst ~ H src`` from >= 4 correspondences."""
    s, d = as_points(src), as_points(dst)
    if len(s) < 4:
        raise ValueError("need at least 4 correspondences")
    Ts, Td = hartley_normalization(s), hartley_normalization(d)
    sn, dn = apply_homography(Ts, s), apply_homography(Td, d)
    A = np.zeros((2 * len(s), 9))
    for k, ((x, y), (u, v)) in enumerate(zip(sn, dn)):
        A[2 * k] = [0, 0, 0, -x, -y, -1, v * x, v * y, v]
        A[2 * k + 1] = [x, y, 1, 0, 0, 0, -u * x, -u * y, -u]
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    return normalize_homography(np.linalg.inv(Td) @ Hn @ Ts)


def robust_homography(src, dst, method: str = "magsac", thresh: float = 6.0,
                      confidence: float = 0.999, max_iters: int = 10000,
                      seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Robust estimate; returns (H, inlier mask).  Falls back to plain DLT."""
    s, d = as_points(src), as_points(dst)
    n = len(s)
    if method == "none" or n < 6:
        if method != "none":
            log.info("only %d matches: robust estimation skipped, using all", n)
        return dlt_homography(s, d), np.ones(n, bool)
    flag = {"magsac": cv2.USAC_MAGSAC, "ransac": cv2.RANSAC}[method]
    cv2.setRNGSeed(int(seed))
    H, mask = cv2.findHomography(s.astype(np.float32), d.astype(np.float32), flag, thresh,
                                 maxIters=int(max_iters), confidence=float(confidence))
    if H is None or mask is None or mask.sum() < 4:
        log.warning("robust homography failed; falling back to DLT on all points")
        return dlt_homography(s, d), np.ones(n, bool)
    inl = mask.ravel().astype(bool)
    return dlt_homography(s[inl], d[inl]), inl


def symmetric_transfer_residuals(H, src, dst) -> np.ndarray:
    """Stacked forward (in dst image) and backward (in src image) residuals."""
    f = apply_homography(H, src) - as_points(dst)
    b = apply_homography(np.linalg.inv(H), dst) - as_points(src)
    return np.concatenate([f.ravel(), b.ravel()])


def refine_homography_lm(H0, src, dst, loss: str = "linear", f_scale: float = 2.0) -> np.ndarray:
    """Minimise the symmetric transfer error with Levenberg-Marquardt.

    Parameterised as ``Hn = Hn0 (I + D)`` in Hartley-normalised coordinates with
    ``D[2,2] = 0`` (8 unknowns), which removes the scale gauge.
    """
    s, d = as_points(src), as_points(dst)
    Ts, Td = hartley_normalization(s), hartley_normalization(d)
    Hn0 = Td @ H0 @ np.linalg.inv(Ts)
    Hn0 /= np.linalg.norm(Hn0)
    Tdi = np.linalg.inv(Td)

    def H_of(p):
        D = np.zeros(9)
        D[:8] = p
        return Tdi @ (Hn0 @ (np.eye(3) + D.reshape(3, 3))) @ Ts

    def fun(p):
        return symmetric_transfer_residuals(H_of(p), s, d)

    if loss == "linear":
        res = least_squares(fun, np.zeros(8), method="lm")
    else:
        res = least_squares(fun, np.zeros(8), method="trf", loss=loss, f_scale=f_scale)
    return normalize_homography(H_of(res.x))


def transfer_errors(H, src, dst) -> Tuple[np.ndarray, np.ndarray]:
    """Per-point forward error (in dst image, px) and backward error (in src image, px)."""
    f = np.linalg.norm(apply_homography(H, src) - as_points(dst), axis=1)
    b = np.linalg.norm(apply_homography(np.linalg.inv(H), dst) - as_points(src), axis=1)
    return f, b


def normalized_transfer_error(H, src, dst) -> np.ndarray:
    """Forward transfer error divided by its expected scale under equal click noise.

    With isotropic noise sigma in both images, the forward residual has std
    ~ sigma * sqrt(1 + s^2), s = local linear magnification of H at the source
    point.  Dividing by sqrt((1 + s^2) / 2) makes the error comparable to a
    plain pixel error everywhere in the image.
    """
    from .geometry import homography_jacobian_det
    f, _ = transfer_errors(H, src, dst)
    s2 = np.abs(homography_jacobian_det(H, src))
    return f / np.sqrt((1.0 + s2) / 2.0)


def error_stats(e) -> Dict[str, float]:
    """mean / median / rms / max / n of an error vector."""
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"n": 0, "mean": None, "median": None, "rms": None, "max": None}
    return {"n": int(len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
            "rms": float(np.sqrt(np.mean(e ** 2))), "max": float(e.max())}


# --------------------------------------------------------------------------
# Covariance
# --------------------------------------------------------------------------
def first_order_covariance(src, dst, sigma: float = 1.5,
                           H_ref: Optional[np.ndarray] = None) -> np.ndarray:
    """First-order 9x9 covariance of the unit-norm ``vec(H)``.

    Propagates i.i.d. isotropic click noise (``sigma`` px on every coordinate of
    both images) through the normalised DLT with a numerical Jacobian:
    ``Lambda_h = sigma^2 J J^T``, J = d h / d (all 4N coordinates).
    """
    s, d = as_points(src), as_points(dst)
    n = len(s)
    H0 = frobenius_normalize(dlt_homography(s, d), H_ref)
    x0 = np.concatenate([s.ravel(), d.ravel()])

    def h_of(x):
        H = dlt_homography(x[:2 * n].reshape(-1, 2), x[2 * n:].reshape(-1, 2))
        return frobenius_normalize(H, H0).ravel()

    eps = 1e-3
    J = np.empty((9, len(x0)))
    for k in range(len(x0)):
        dx = np.zeros_like(x0)
        dx[k] = eps
        J[:, k] = (h_of(x0 + dx) - h_of(x0 - dx)) / (2 * eps)
    return sigma ** 2 * J @ J.T


def monte_carlo_covariance(src, dst, sigma: float = 1.5, n_samples: int = 200, seed: int = 0,
                           refine: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Monte Carlo covariance of unit-norm vec(H); returns (cov 9x9, samples (n,3,3))."""
    s, d = as_points(src), as_points(dst)
    rng = np.random.default_rng(seed)
    H0 = frobenius_normalize(dlt_homography(s, d))
    out = np.empty((n_samples, 3, 3))
    for i in range(n_samples):
        sp = s + sigma * rng.standard_normal(s.shape)
        dp = d + sigma * rng.standard_normal(d.shape)
        H = dlt_homography(sp, dp)
        if refine:
            H = refine_homography_lm(H, sp, dp)
        out[i] = frobenius_normalize(H, H0)
    h = out.reshape(n_samples, 9)
    return np.cov(h.T), out


def transfer_covariance(H, cov_h, pts) -> np.ndarray:
    """2x2 covariance of pi(H x) for each point, from the 9x9 cov of unit-norm vec(H)."""
    Hn = frobenius_normalize(H)
    J = homography_param_jacobian(Hn, pts)
    return np.einsum("nij,jk,nlk->nil", J, cov_h, J)


# --------------------------------------------------------------------------
# Train / test split and per-pair driver
# --------------------------------------------------------------------------
def holdout_split(n: int, frac: float = 0.3, seed: int = 0, min_train: int = 6
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Random split of ``range(n)`` into (train, test).  No test set if n is too small."""
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(round(frac * n))
    if n - n_test < min_train:
        n_test = max(0, n - min_train)
    return np.sort(idx[n_test:]), np.sort(idx[:n_test])


@dataclass
class PairResult:
    """Pairwise homography estimate between undistorted images of ``cam_a`` and ``cam_b``."""

    cam_a: str
    cam_b: str
    H: np.ndarray                 # maps undistorted px of cam_a -> undistorted px of cam_b
    n_matches: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    inliers: np.ndarray           # bool over all matches (test matches are always False)
    train_err: Dict[str, Dict]
    test_err: Dict[str, Dict]
    cov_h: Optional[np.ndarray]
    warnings: List[str] = field(default_factory=list)

    @property
    def outlier_idx(self) -> np.ndarray:
        mask = np.zeros(self.n_matches, bool)
        mask[self.train_idx] = True
        return np.nonzero(mask & ~self.inliers)[0]

    def to_dict(self) -> Dict:
        return {"cam_a": self.cam_a, "cam_b": self.cam_b, "H_a_to_b": self.H,
                "n_matches": self.n_matches, "train_idx": self.train_idx,
                "test_idx": self.test_idx, "inliers": self.inliers,
                "outlier_idx": self.outlier_idx, "train_err_px": self.train_err,
                "test_err_px": self.test_err, "cov_h": self.cov_h, "warnings": self.warnings}


def estimate_pair(cam_a: str, cam_b: str, src, dst, train_idx, test_idx,
                  cfg: Dict) -> PairResult:
    """Run robust estimate + LM + covariance + held-out errors for one pair.

    ``src``/``dst`` are undistorted pixel coordinates in cam_a / cam_b.
    """
    s, d = as_points(src), as_points(dst)
    n = len(s)
    warns: List[str] = []
    tr, te = np.asarray(train_idx, int), np.asarray(test_idx, int)
    if len(tr) < 4:
        raise ValueError(f"{cam_a}-{cam_b}: only {len(tr)} training matches (need >= 4)")
    H, inl_tr = robust_homography(s[tr], d[tr], cfg.get("robust_method", "magsac"),
                                  cfg.get("ransac_thresh_px", 6.0), cfg.get("confidence", 0.999),
                                  cfg.get("max_iters", 10000), cfg.get("seed", 0))
    tin = tr[inl_tr]
    if len(tin) >= 4:
        H = refine_homography_lm(H, s[tin], d[tin], loss=cfg.get("lm_loss", "linear"))
        # Re-classify with a scale-aware error.  The robust estimator scores the forward
        # transfer error only, which magnifies click noise wherever H stretches the image
        # (far floor in A seen close-up in B) and rejects good clicks there.
        thr = cfg.get("ransac_thresh_px", 6.0)
        # with < 6 matches no outlier test is meaningful: keep every click
        n_iter = 3 if len(tr) >= 6 and cfg.get("robust_method", "magsac") != "none" else 0
        for _ in range(n_iter):
            ne = normalized_transfer_error(H, s[tr], d[tr])
            new = tr[ne < thr]
            if len(new) < 4 or set(new) == set(tin):
                break
            tin = new
            H = refine_homography_lm(H, s[tin], d[tin], loss=cfg.get("lm_loss", "linear"))
    inliers = np.zeros(n, bool)
    inliers[tin] = True
    n_out = int(len(tr) - len(tin))
    if n_out:
        warns.append(f"{n_out} training click(s) rejected as outliers: indices "
                     f"{sorted(set(tr) - set(tin))}")
    if len(te) == 0:
        warns.append("too few matches for a held-out test set (need >= 9)")
    f_tr, b_tr = transfer_errors(H, s[tin], d[tin])
    f_te, b_te = transfer_errors(H, s[te], d[te]) if len(te) else (np.zeros(0), np.zeros(0))
    sigma = cfg.get("click_sigma_px", 1.5)
    cov = None
    if len(tin) >= 5:
        if cfg.get("covariance", "first_order") == "monte_carlo":
            cov, _ = monte_carlo_covariance(s[tin], d[tin], sigma, cfg.get("mc_samples", 200),
                                            cfg.get("seed", 0))
        else:
            cov = first_order_covariance(s[tin], d[tin], sigma)
    return PairResult(cam_a, cam_b, H, n, tr, te, inliers,
                      {"forward": error_stats(f_tr), "backward": error_stats(b_tr)},
                      {"forward": error_stats(f_te), "backward": error_stats(b_te)},
                      cov, warns)
