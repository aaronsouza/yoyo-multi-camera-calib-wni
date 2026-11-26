import numpy as np

from groundmap import geometry3d as g3
from groundmap.distortion import DistortionModel
from groundmap.geometry import apply_homography
from test_metric import camera, ground_to_img


def setup(f=700):
    K, R, t = camera(f=f)
    F = np.linalg.inv(ground_to_img(K, R, t))
    hull = np.array([[1.0, 1], [5, 1], [5, 5], [1, 5]])
    return K, R, t, g3.camera_from_map(F, K[:2, 2], hull), hull


def test_camera_and_heights_from_an_exact_floor_map():
    K, R, t, cam, _ = setup()
    assert abs(cam["f"] - 700) < 1e-4
    assert np.allclose(cam["center"], [2, -4, 3], atol=1e-6) and np.allclose(cam["up"], [0, 0, 1])
    xy = np.array([[2.0, 2], [4, 3]])
    for h in (0.0, 1.5):
        p = (np.c_[xy, np.full(2, h)] @ R.T + t) @ K.T
        assert np.allclose(g3.project(cam, xy, h), p[:, :2] / p[:, 2:], atol=1e-6)


def test_up_points_to_the_camera_side_in_a_mirrored_frame():
    """The map is drawn y-down, so its third axis points into the floor; heights must still go up."""
    K, R, t, _, hull = setup()
    M = np.diag([1.0, -1, 1])
    cam = g3.camera_from_map(M @ np.linalg.inv(ground_to_img(K, R, t)), K[:2, 2], hull * [1, -1])
    p = (np.c_[[[2.0, 2]], [[1.0]]] @ R.T + t) @ K.T
    assert np.allclose(g3.project(cam, [[2.0, -2]], 1.0), p[:, :2] / p[:, 2:], atol=1e-6)


def test_upright_check_is_zero_for_true_uprights_and_not_for_leaning_edges():
    K, R, t, cam, _ = setup()
    model = DistortionModel((1280, 720))
    up = g3.project(cam, np.repeat([[1.0, 3.0]], 6, 0), np.linspace(0, 1.5, 6))
    z = np.linspace(0, 1.5, 6)
    lean = (np.c_[1 + 0.3 * z, np.full(6, 3.0), z] @ R.T + t) @ K.T
    lean = lean[:, :2] / lean[:, 2:]
    r = g3.check_uprights(cam, model, [up, lean], [{"label": "u", "lines": [0]}, {"label": "l", "lines": [1]}])
    assert r[0]["error_deg"] < 1e-4 and r[1]["error_deg"] > 8


def test_points_behind_the_camera_are_not_drawn():
    cam = setup()[3]
    assert np.isnan(g3.project(cam, [[2.0, -40.0]], 0.0)).all()


def test_focal_does_not_depend_on_the_rotation_of_the_floor_axes():
    """Also for a map that is not an exact camera view (its two focal estimates disagree)."""
    K, R, t, _, hull = setup()
    F = np.linalg.inv(ground_to_img(K, R, t)) @ np.array([[1, .02, 0], [0, 1.03, 0], [0, 2e-5, 1]])
    out = []
    for a in (0, 0.4, 1.0):
        Q = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        c = g3.camera_from_map(Q @ F, K[:2, 2], hull @ Q[:2, :2].T)
        out.append([c["f"], abs(c["center"][2]), c["tilt_deg"]])
    assert np.allclose(out, out[0], rtol=1e-6)


def test_map_that_is_no_real_camera_view_is_detected():
    K, R, t, cam, hull = setup()
    F = np.linalg.inv(ground_to_img(K, R, t))
    assert g3.map_misfit_px(cam, F, hull) < 1e-3
    A = np.array([[1, .3, 0], [0, 1.3, 0], [0, 0, 1]])           # floor squares sheared into diamonds
    h = apply_homography(A, hull)
    assert g3.map_misfit_px(g3.camera_from_map(A @ F, K[:2, 2], h), A @ F, h) > 20
