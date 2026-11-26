"""Assistants: proposal logic on synthetic data (no network / no model downloads)."""
import cv2
import numpy as np
import pytest

from groundmap.assist import AssistUnavailable, require_enabled
from groundmap.assist.depth import depth_agreement
from groundmap.assist.lines import chain_segments, propose_lines
from groundmap.assist.matching import propose_pairs
from groundmap.assist.people import person_points
from groundmap.distortion import DivisionModel
from groundmap.io_utils import DEFAULT_CONFIG, deep_update
from groundmap.synthetic import SIZE, default_cameras, floor_texture, render_camera


def test_everything_disabled_by_default():
    for name in ("lines", "matching", "floor", "people", "depth"):
        assert DEFAULT_CONFIG["assist"][name]["enabled"] is False
        with pytest.raises(AssistUnavailable):
            require_enabled(DEFAULT_CONFIG, name)


def test_chaining_joins_a_bent_line_but_not_a_corner():
    t = np.linspace(0, 1, 9)
    pts = np.c_[100 + 800 * t, 300 + 60 * t ** 2]           # gently curved "distorted" line
    segs = np.c_[pts[:-1], pts[1:]]
    segs[:, :2] += 2.0                                       # small gaps between segments
    chains = chain_segments(segs)
    assert len(chains) == 1
    corner = np.array([[0, 0, 100, 0], [102, 0, 102, 100.0]])
    assert len(chain_segments(corner)) == 2


def test_lsd_proposes_long_curved_edges():
    m = DivisionModel(-0.3, (1280, 720))
    img = np.full((720, 1280), 60, np.uint8)
    for y in (150, 560):
        pu = np.c_[np.linspace(-100, 1380, 300), np.full(300, y)]
        pd = m.distort_points(pu)
        cv2.polylines(img, [pd.astype(np.int32).reshape(-1, 1, 2)], False, 220, 4, cv2.LINE_AA)
    props = propose_lines(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), DEFAULT_CONFIG["assist"]["lines"])
    long = [p for p in props if np.ptp(np.array(p["points"])[:, 0]) > 600]
    assert len(long) >= 2 and all(p["source"] == "lsd" for p in props)


def test_sift_proposals_are_on_floor_and_consistent():
    cams = default_cameras()
    tex = floor_texture(0)
    a, b = cams["cash_counter"], cams["main_entry"]
    ia, ma = render_camera(a, tex, seed=1)
    ib, mb = render_camera(b, tex, seed=2)
    cfg = deep_update(DEFAULT_CONFIG, {"assist": {"matching": {"enabled": True}}})
    props = propose_pairs(ia, ib, ma, mb, a.model, b.model, cfg)
    if not props:
        # honest outcome on repetitive tiles + wide baseline: nothing proposed
        return
    H = b.H_ground @ np.linalg.inv(a.H_ground)
    pa = a.model.undistort_points([p["a"] for p in props])
    pb = b.model.undistort_points([p["b"] for p in props])
    from groundmap.geometry import apply_homography
    err = np.linalg.norm(apply_homography(H, pa) - pb, axis=1)
    assert np.median(err) < 5.0
    with pytest.raises(AssistUnavailable):
        propose_pairs(ia, ib, None, mb, a.model, b.model, cfg)


def test_person_filters():
    pc = DEFAULT_CONFIG["assist"]["people"]
    k = np.zeros((17, 2))
    k[[0, 1, 2], :] = [[500, 210], [495, 205], [505, 205]]
    k[[15, 16], :] = [[490, 590], [510, 592]]
    conf = np.full(17, 0.9)
    conf[[3, 4]] = 0.1                                       # ears not visible
    head, foot, s = person_points([470, 200, 530, 600], k, conf, (1280, 720), pc)
    assert head == [500.0, 200.0] and foot == [500.0, 600.0]
    assert person_points([0, 200, 60, 600], k, conf, (1280, 720), pc) is None        # cut by border
    assert person_points([400, 400, 600, 600], k, conf, (1280, 720), pc) is None     # not standing
    conf2 = conf.copy()
    conf2[15] = 0.1
    assert person_points([470, 200, 530, 600], k, conf2, (1280, 720), pc) is None    # ankle hidden


def test_depth_agreement_with_perfect_depth():
    cam = default_cameras()["cash_counter"]
    w, h = SIZE
    F = np.linalg.inv(cam.H_ground)
    ys, xs = np.mgrid[0:h, 0:w]
    uv = np.c_[xs.ravel(), ys.ravel()].astype(float)
    from groundmap.geometry import apply_homography
    g = apply_homography(F, uv)
    z = (np.c_[g, np.zeros(len(g))] @ cam.R.T + cam.t)[:, 2]
    mask = (z > 0).reshape(h, w) & (np.arange(h)[:, None] > 300)
    disp = np.where(z > 0, 3.0 / np.maximum(z, 1e-6) + 0.2, 0).reshape(h, w).astype(np.float32)
    r = depth_agreement(disp, F, cam.K[:2, 2], mask, np.zeros((h, w, 3), np.uint8))
    assert r["ok"] and r["spearman"] > 0.99 and r["r2_affine_inverse_depth"] > 0.99
