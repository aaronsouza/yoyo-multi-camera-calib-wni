import numpy as np

from groundmap import homography as hm
from groundmap.geometry import apply_homography


def setup(n=30, noise=0.0, seed=0, outliers=0):
    rng = np.random.default_rng(seed)
    H = np.array([[0.9, 0.15, 120.0], [-0.05, 1.1, 40.0], [2e-4, 4e-4, 1.0]])
    src = rng.uniform([50, 50], [1200, 700], (n, 2))
    dst = apply_homography(H, src)
    dst_noisy = dst + noise * rng.standard_normal(dst.shape)
    src_noisy = src + noise * rng.standard_normal(src.shape)
    if outliers:
        dst_noisy[:outliers] += rng.uniform(40, 90, (outliers, 2))
    return H, src_noisy, dst_noisy


def test_dlt_exact():
    H, s, d = setup()
    Hest = hm.dlt_homography(s, d)
    assert np.allclose(Hest, H / H[2, 2], atol=1e-8)


def test_robust_rejects_outliers():
    H, s, d = setup(n=40, noise=1.0, outliers=6)
    Hest, inl = hm.robust_homography(s, d, "magsac", thresh=6.0)
    assert not inl[:6].any()
    assert inl[6:].mean() > 0.9
    f, _ = hm.transfer_errors(Hest, s[6:], apply_homography(H, s[6:]))
    assert np.median(f) < 2.0


def test_lm_does_not_increase_symmetric_error():
    H, s, d = setup(n=25, noise=1.5, seed=3)
    H0 = hm.dlt_homography(s, d)
    H1 = hm.refine_homography_lm(H0, s, d)
    e0 = np.sum(hm.symmetric_transfer_residuals(H0, s, d) ** 2)
    e1 = np.sum(hm.symmetric_transfer_residuals(H1, s, d) ** 2)
    assert e1 <= e0 + 1e-9


def test_first_order_matches_monte_carlo():
    H, s, d = setup(n=15, noise=0.0, seed=5)
    cov_fo = hm.first_order_covariance(s, d, sigma=1.5)
    cov_mc, _ = hm.monte_carlo_covariance(s, d, sigma=1.5, n_samples=600, seed=1)
    pts = np.array([[600.0, 400.0], [100, 100]])
    c1 = hm.transfer_covariance(H, cov_fo, pts)
    c2 = hm.transfer_covariance(H, cov_mc, pts)
    tr1, tr2 = np.trace(c1, axis1=1, axis2=2), np.trace(c2, axis1=1, axis2=2)
    assert np.all(np.abs(tr1 / tr2 - 1) < 0.25)


def test_transfer_covariance_matches_empirical_spread():
    H, s, d = setup(n=15, seed=6)
    cov_mc, samples = hm.monte_carlo_covariance(s, d, sigma=1.5, n_samples=500, seed=2)
    p = np.array([[640.0, 360.0]])
    mapped = np.array([apply_homography(S, p)[0] for S in samples])
    emp = np.cov(mapped.T)
    pred = hm.transfer_covariance(samples.mean(0), cov_mc, p)[0]
    assert abs(np.trace(pred) / np.trace(emp) - 1) < 0.15


def test_holdout_split():
    tr, te = hm.holdout_split(20, 0.3, seed=0)
    assert len(te) == 6 and len(tr) == 14 and not set(tr) & set(te)
    tr, te = hm.holdout_split(7, 0.3)
    assert len(te) == 1 and len(tr) == 6
    tr, te = hm.holdout_split(5, 0.3)
    assert len(te) == 0


def test_estimate_pair_end_to_end():
    H, s, d = setup(n=30, noise=1.0, seed=7, outliers=3)
    tr, te = hm.holdout_split(30, 0.3, seed=1)
    te = np.setdiff1d(te, [0, 1, 2])
    tr = np.union1d(tr, [0, 1, 2])
    r = hm.estimate_pair("a", "b", s, d, tr, te, {"robust_method": "magsac"})
    assert set([0, 1, 2]) <= set(r.outlier_idx.tolist())
    assert r.test_err["forward"]["rms"] < 3.0
    assert r.cov_h is not None and r.cov_h.shape == (9, 9)
