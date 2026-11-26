import numpy as np
import pytest

from groundmap.distortion import (BrownModel, DistortionModel, DivisionModel, fit_distortion,
                                  straightness_residuals)

SIZE = (1280, 720)


def test_division_roundtrip():
    m = DivisionModel(-0.3, SIZE)
    rng = np.random.default_rng(0)
    p = rng.uniform([0, 0], SIZE, (200, 2))
    u = m.undistort_points(p)
    assert np.allclose(m.distort_points(u), p, atol=1e-8)


def test_brown_roundtrip():
    m = BrownModel(-0.2, 0.03, SIZE)
    rng = np.random.default_rng(1)
    p = rng.uniform([100, 100], [1180, 620], (200, 2))
    assert np.allclose(m.undistort_points(m.distort_points(p)), p, atol=1e-6)


def make_lines(model, n_lines=8, rng=None, noise=0.3):
    """Straight lines in undistorted space, distorted with `model`, plus noise."""
    rng = rng or np.random.default_rng(0)
    w, h = SIZE
    polys = []
    while len(polys) < n_lines:
        a = rng.uniform([-200, -200], [w + 200, h + 200])
        b = rng.uniform([-200, -200], [w + 200, h + 200])
        t = np.linspace(0, 1, 40)[:, None]
        pu = a + t * (b - a)
        pd = model.distort_points(pu)
        ok = np.isfinite(pd).all(1) & (pd[:, 0] > 5) & (pd[:, 0] < w - 5) & (pd[:, 1] > 5) & (pd[:, 1] < h - 5)
        pd = pd[ok]
        if len(pd) >= 12 and np.ptp(pd, axis=0).max() > 300:
            polys.append(pd[:: max(1, len(pd) // 12)] + noise * rng.standard_normal(pd[:: max(1, len(pd) // 12)].shape))
    return polys


@pytest.mark.parametrize("lam", [-0.35, -0.15, 0.1])
def test_fit_division_recovers_lambda(lam):
    true = DivisionModel(lam, SIZE)
    polys = make_lines(true, rng=np.random.default_rng(3))
    fit = fit_distortion(polys, SIZE, "division")
    assert abs(fit.model.lam - lam) < 0.02
    assert fit.rms_after < 0.6
    assert fit.rms_after <= fit.rms_before


def test_fit_brown_straightens():
    true = DivisionModel(-0.3, SIZE)
    polys = make_lines(true, rng=np.random.default_rng(4))
    fit = fit_distortion(polys, SIZE, "brown")
    assert fit.rms_after < 0.3 * fit.rms_before


def test_no_lines_gives_identity_and_warning():
    fit = fit_distortion([], SIZE)
    assert fit.model.kind == "none"
    assert fit.warnings


def test_serialisation_roundtrip():
    for m in [DivisionModel(-0.2, SIZE), BrownModel(-0.1, 0.01, SIZE), DistortionModel(SIZE)]:
        m2 = DistortionModel.from_dict(m.to_dict())
        p = np.array([[100.0, 200.0], [900, 50]])
        assert np.allclose(m.undistort_points(p), m2.undistort_points(p))


def test_undistort_image_straightens_drawn_line():
    import cv2
    true = DivisionModel(-0.3, SIZE)
    img = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    t = np.linspace(0, 1, 400)[:, None]
    pu = np.array([100.0, 600]) + t * np.array([1000.0, -500])
    pd = true.distort_points(pu)
    cv2.polylines(img, [pd.astype(np.int32).reshape(-1, 1, 2)], False, 255, 3)
    out, A = true.undistort_image(img, view="crop")
    assert np.allclose(A, np.eye(3) + np.diag([0, 0, 0]), atol=1e-9) or A[0, 0] == 1.0
    ys, xs = np.nonzero(out > 128)
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    _, s, _ = np.linalg.svd(pts - c)
    # residual thickness of the undistorted line should be close to the drawn width
    assert s[1] / np.sqrt(len(pts)) < 2.0


def test_straightness_scale_invariance_blocks_shrink_solution():
    # A huge positive lambda shrinks everything towards the centre; the rescaled cost
    # must not become ~0 for a genuinely curved polyline.
    true = DivisionModel(-0.3, SIZE)
    polys = make_lines(true, rng=np.random.default_rng(5), noise=0.0)
    r_bad = straightness_residuals(DivisionModel(0.9, SIZE), polys)
    r_good = straightness_residuals(true, polys)
    assert np.sqrt(np.mean(r_bad ** 2)) > 10 * np.sqrt(np.mean(r_good ** 2)) + 0.1
