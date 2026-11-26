import numpy as np
import pytest

from groundmap import geometry as g


def random_h(rng):
    H = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
    H[2, :2] *= 1e-3
    return H


def test_apply_homography_roundtrip():
    rng = np.random.default_rng(0)
    H = random_h(rng)
    p = rng.uniform(0, 500, (20, 2))
    q = g.apply_homography(H, p)
    back = g.apply_homography(np.linalg.inv(H), q)
    assert np.allclose(back, p, atol=1e-8)


def test_hartley_normalization_properties():
    rng = np.random.default_rng(1)
    p = rng.uniform(100, 900, (50, 2))
    T = g.hartley_normalization(p)
    q = g.apply_homography(T, p)
    assert np.allclose(q.mean(0), 0, atol=1e-10)
    assert np.isclose(np.linalg.norm(q, axis=1).mean(), np.sqrt(2))


@pytest.mark.parametrize("fn", ["point", "param"])
def test_jacobians_match_finite_differences(fn):
    rng = np.random.default_rng(2)
    H = random_h(rng)
    p = rng.uniform(0, 300, (5, 2))
    eps = 1e-6
    if fn == "point":
        J = g.homography_point_jacobian(H, p)
        for k in range(2):
            d = np.zeros(2)
            d[k] = eps
            num = (g.apply_homography(H, p + d) - g.apply_homography(H, p - d)) / (2 * eps)
            assert np.allclose(J[:, :, k], num, atol=1e-6)
    else:
        J = g.homography_param_jacobian(H, p)
        for k in range(9):
            d = np.zeros(9)
            d[k] = eps
            Hp = H + d.reshape(3, 3)
            Hm = H - d.reshape(3, 3)
            num = (g.apply_homography(Hp, p) - g.apply_homography(Hm, p)) / (2 * eps)
            assert np.allclose(J[:, :, k], num, atol=1e-4)


def test_jacobian_det_matches_numeric():
    rng = np.random.default_rng(3)
    H = random_h(rng)
    p = rng.uniform(0, 300, (5, 2))
    J = g.homography_point_jacobian(H, p)
    assert np.allclose(np.linalg.det(J), g.homography_jacobian_det(H, p), rtol=1e-8)


def test_point_set_warnings():
    line = np.c_[np.linspace(0, 1000, 10), np.linspace(0, 10, 10)]
    w = g.point_set_warnings(line, (1920, 1080))
    assert any("collinear" in s for s in w)
    cluster = np.random.default_rng(0).uniform(500, 520, (10, 2))
    w = g.point_set_warnings(cluster, (1920, 1080))
    assert any("clustered" in s for s in w)
    good = np.random.default_rng(0).uniform(0, 1000, (12, 2))
    assert g.point_set_warnings(good, (1920, 1080)) == []
    assert any("need" in s for s in g.point_set_warnings(good[:3]))


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(4)
    p = rng.standard_normal((30, 2))
    th = 0.7
    S = np.array([[2 * np.cos(th), -2 * np.sin(th), 3], [2 * np.sin(th), 2 * np.cos(th), -1], [0, 0, 1]])
    q = g.apply_homography(S, p)
    assert np.allclose(g.umeyama(p, q), S, atol=1e-10)
    # reflection allowed
    F = np.diag([1.0, -1.0, 1.0]) @ S
    q2 = g.apply_homography(F, p)
    assert np.allclose(g.umeyama(p, q2, allow_reflection=True), F, atol=1e-10)


def test_ellipse_from_cov():
    cov = np.diag([4.0, 1.0])
    a, b, ang = g.ellipse_from_cov(cov)
    assert np.isclose(a, 2) and np.isclose(b, 1)
    assert np.isclose(abs(ang) % 180, 0)
