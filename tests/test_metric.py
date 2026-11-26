import numpy as np
import pytest

from groundmap import metric as mt
from groundmap.geometry import apply_homography, umeyama


def camera(f=700, C=(2.0, -4.0, 3.0), target=(3.0, 3.0, 0.0), size=(1280, 720)):
    C = np.array(C)
    fwd = np.array(target) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    t = -R @ C
    K = np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1.0]])
    return K, R, t


def ground_to_img(K, R, t):
    return K @ np.c_[R[:, 0], R[:, 1], t]


def squares(n, rng, side=0.6):
    out = []
    for _ in range(n):
        o = rng.uniform([0, 1], [6, 6])
        th = rng.uniform(0, np.pi / 2) * 0  # tiles share the floor axes
        out.append(np.array([o, o + [side, 0], o + [side, side], o + [0, side]]))
    return out


def is_similarity(H, pts):
    q = apply_homography(H, pts)
    S = umeyama(pts, q, allow_reflection=True)
    return np.sqrt(np.mean(np.sum((apply_homography(S, pts) - q) ** 2, 1))) / np.ptp(q, 0).max()


@pytest.mark.parametrize("noise", [0.0, 0.5])
def test_rectification_from_squares(noise):
    rng = np.random.default_rng(0)
    K, R, t = camera()
    G = ground_to_img(K, R, t)  # ground -> image (common frame = this image)
    cons = []
    for sq in squares(5, rng):
        cons.append(("square", apply_homography(G, sq) + noise * rng.standard_normal((4, 2))))
    res = mt.fit_rectification(cons)
    test_pts = rng.uniform([0, 1], [6, 6], (50, 2))
    err = is_similarity(res.H_r @ G, test_pts)
    assert err < (1e-6 if noise == 0 else 5e-3)
    # the fit must explain the constraints at least as well as the true rectification
    true_cost = sum(np.sum(np.square(mt.constraint_residuals(t_, apply_homography(np.linalg.inv(G), P))))
                    for t_, P in cons)
    fit_cost = sum(np.sum(np.square(mt.constraint_residuals(t_, apply_homography(res.H_r, P))))
                   for t_, P in cons)
    assert fit_cost <= true_cost + 1e-12


def test_rectification_from_right_angles_and_parallels():
    rng = np.random.default_rng(1)
    K, R, t = camera(C=(-1, -3, 2.8), target=(4, 4, 0))
    G = ground_to_img(K, R, t)
    cons = []
    for _ in range(6):
        o = rng.uniform([0, 1], [6, 6])
        a, b = rng.uniform(0.5, 1.5, 2)
        th = rng.uniform(0, np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        v = np.array([-u[1], u[0]])
        cons.append(("right_angle", apply_homography(G, np.array([o + a * u, o, o + b * v]))))
    for _ in range(3):
        o = rng.uniform([0, 1], [6, 6])
        d = rng.standard_normal(2)
        cons.append(("parallel", apply_homography(G, np.array([o, o + d, o + [1.0, 0.3], o + [1.0, 0.3] + 1.5 * d]))))
    res = mt.fit_rectification(cons)
    assert is_similarity(res.H_r @ G, rng.uniform([0, 1], [6, 6], (50, 2))) < 1e-5


def test_params_roundtrip():
    T = np.eye(3)
    p = np.array([0.1, -0.2, 0.3, np.log(1.4)])
    H = mt.rect_matrix(p, T)
    th = 0.4
    S = np.array([[2 * np.cos(th), -2 * np.sin(th), 5], [2 * np.sin(th), 2 * np.cos(th), 1], [0, 0, 1]])
    p2 = mt.params_from_matrix(S @ H, T)
    assert np.allclose(p, p2, atol=1e-9)


def test_underconstrained_warns():
    K, R, t = camera()
    G = ground_to_img(K, R, t)
    o = np.array([2.0, 3.0])
    cons = [("right_angle", apply_homography(G, np.array([o + [1, 0], o, o + [0, 1]])))]
    res = mt.fit_rectification(cons, multistart=False)
    assert any("needs >= 4" in w or "ill-conditioned" in w for w in res.warnings)


def test_gauge_axis_aligned_and_not_mirrored():
    rng = np.random.default_rng(2)
    K, R, t = camera()
    G = ground_to_img(K, R, t)
    cons = [("square", apply_homography(G, sq)) for sq in squares(4, rng)]
    res = mt.fit_rectification(cons)
    ctrl_img = apply_homography(G, rng.uniform([0, 1], [6, 6], (30, 2)))
    S, label = mt.gauge_similarity(res.H_r, cons, ctrl_img, np.eye(3), ctrl_img)
    assert label == "tile"
    F = S @ res.H_r
    # a tile edge must be axis aligned and unit length
    q = apply_homography(F, cons[0][1])
    e = q[1] - q[0]
    assert np.isclose(np.linalg.norm(e), 1.0, atol=1e-6)
    assert min(abs(e[0]), abs(e[1])) < 1e-6
    # orientation preserved from image to map
    from groundmap.geometry import homography_jacobian_det
    assert np.all(homography_jacobian_det(F, ctrl_img) > 0)
    assert apply_homography(F, ctrl_img).min() >= -1e-9


def test_camera_from_homography_and_heights():
    K, R, t = camera(f=750, C=(1.0, -3.0, 3.1))
    M = ground_to_img(K, R, t)
    cam = mt.camera_from_ground_homography(M, K[:2, 2], np.array([3.0, 3.0]))
    assert cam["ok"] and abs(cam["f"] - 750) < 1e-3
    assert abs(cam["height"] - 3.1) < 1e-6
    rng = np.random.default_rng(3)
    P = K @ np.c_[R, t]
    people = []
    true_h = rng.normal(1.7, 0.07, 12)
    for h in true_h:
        X = rng.uniform([0, 1], [5, 5])
        foot = P @ np.r_[X, 0, 1]
        head = P @ np.r_[X, h, 1]
        people.append((head[:2] / head[2], foot[:2] / foot[2]))
    # map in arbitrary units: scale ground by 1/0.6 ("tile units")
    s = 1 / 0.6
    F = np.diag([s, s, 1]) @ np.linalg.inv(M)
    res = mt.scale_from_people({"c": people}, {"c": F}, {"c": K[:2, 2]}, 1.7, 10)
    # true factor would be 0.6 * 1.7/mean(true_h)
    assert abs(res.factor / (0.6 * 1.7 / true_h.mean()) - 1) < 1e-6
    assert res.n == 12 and any("5-10" in w for w in res.warnings)
    assert abs(res.camera_info["c"]["camera_height_m"] - 3.1 * 1.7 / true_h.mean()) < 1e-6


def test_fronto_parallel_camera_cannot_give_focal():
    K, _, _ = camera()
    R = np.diag([1.0, -1.0, -1.0])            # looking straight down
    t = -R @ np.array([3.0, 3.0, 4.0])
    M = ground_to_img(K, R, t)
    cam = mt.camera_from_ground_homography(M, K[:2, 2])
    assert not cam["ok"]


def test_refinement_repairs_a_bent_camera_alignment():
    """Few noisy matches bend camera b's alignment; tiles marked in b must straighten it."""
    rng = np.random.default_rng(4)
    cams = {"a": camera(), "b": camera(C=(8.0, 1.0, 3.0))}
    G = {c: ground_to_img(*k) for c, k in cams.items()}
    X = rng.uniform([1, 2], [3, 4], (6, 2))                       # matches cover one corner only
    ms = [{"cam_a": "a", "cam_b": "b", "uv_a": apply_homography(G["a"], x[None]) + rng.normal(0, 1, (1, 2)),
           "uv_b": apply_homography(G["b"], x[None]) + rng.normal(0, 1, (1, 2))} for x in X]
    from groundmap.homography import dlt_homography
    H = {"a": np.eye(3), "b": dlt_homography(np.vstack([m["uv_b"] for m in ms]),
                                             np.vstack([m["uv_a"] for m in ms]))}
    cell = .6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
    sq = {"a": [o + cell for o in ([1., 1], [2.2, 2.2], [1, 3.4])],
          "b": [o + cell for o in ([3.4, 2.2], [4.6, 3.4], [4.6, 1])]}
    cons = [(c, "square", apply_homography(G[c], q) + rng.normal(0, .5, (4, 2))) for c in sq for q in sq[c]]
    r = mt.fit_rectification([("square", p) for c, _, p in cons if c == "a"])
    H2, Hr, w = mt.refine_with_shapes(H, "a", ms, cons, r.params, r.T)
    far = rng.uniform([3, 1], [5, 4], (40, 2))

    def err(Hs, M):                                               # a and b must agree on far floor
        pa = apply_homography(M @ Hs["a"], apply_homography(G["a"], far))
        pb = apply_homography(M @ Hs["b"], apply_homography(G["b"], far))
        unit = np.linalg.norm(np.diff(apply_homography(M, cons[0][2])[:2], axis=0))
        return np.median(np.linalg.norm(pa - pb, axis=1)) / unit
    assert not w and np.allclose(H2["a"], np.eye(3))
    assert err(H2, Hr) < 0.5 * err(H, r.H_r) and err(H2, Hr) < 0.2


def test_refinement_does_not_assume_equal_size_for_very_different_squares():
    G = {c: ground_to_img(*k) for c, k in {"a": camera(), "b": camera(C=(8.0, 1.0, 3.0))}.items()}
    X = np.random.default_rng(1).uniform([1, 1], [5, 4], (8, 2))
    ms = [{"cam_a": "a", "cam_b": "b", "uv_a": apply_homography(G["a"], x[None]),
           "uv_b": apply_homography(G["b"], x[None])} for x in X]
    H = {"a": np.eye(3), "b": G["a"] @ np.linalg.inv(G["b"])}
    cons = [(c, "square", apply_homography(G[c], np.array([o, o + [s, 0], o + [s, s], o + [0, s]])))
            for c, o, s in (("a", np.array([1., 1]), .6), ("a", np.array([2., 3]), .6), ("b", np.array([3., 2]), 1.2))]
    r = mt.fit_rectification([("square", p) for c, _, p in cons if c == "a"])
    H2, Hr, w = mt.refine_with_shapes(H, "a", ms, cons, r.params, r.T)
    assert any("not assumed" in x for x in w)
    assert is_similarity(Hr @ H2["b"] @ G["b"], X) < 1e-4
