import numpy as np
import pytest

from groundmap import camera3d as c3
from groundmap.assist import AssistUnavailable, require_enabled
from groundmap.assist import people_up as pu
from groundmap.cli import build_parser
from groundmap.distortion import DivisionModel
from groundmap.io_utils import load_config

from test_camera3d import look_at


def people_sticks(cam, model, n=80, seed=0, noise_px=3.0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        g = rng.uniform([-3, 3], [5, 10])
        X = np.array([[*g, 1.45], [*g, 0.08]])         # neck and ankles of a 1.7 m person (units: m)
        uv = c3.project(cam, X)
        d = model.distort_points(uv) + rng.normal(0, noise_px, (2, 2))
        if np.isfinite(d).all() and (d > 20).all() and (d[:, 0] < 1900).all() and (d[:, 1] < 1060).all():
            out.append([*d[0], *d[1], 0.0])
    return out


def test_up_from_people_recovers_roll_and_tilt():
    model = DivisionModel(-0.4, (1920, 1080))
    cam = look_at([0, 0, 3.2], [1, 6, 0], 1100, roll_deg=7)
    wrong = look_at([0, 0, 3.2], [1, 5, 0], 1100, roll_deg=3)          # 4 deg roll, a few deg tilt off
    r = pu.analyse(people_sticks(cam, model), model, {"truth": cam, "wrong": wrong}, 1100)
    t, ro = c3.tilt_roll_deg(cam)
    assert abs(r["people"]["roll_deg"] - ro) < 0.5 and abs(r["people"]["tilt_deg"] - t) < 1.0
    assert abs(r["sources"]["truth"]["d_roll_deg"]) < 0.5 and abs(r["sources"]["wrong"]["d_roll_deg"]) > 3
    assert r["sources"]["truth"]["stick_error_median_deg"] < r["sources"]["wrong"]["stick_error_median_deg"]
    assert "truth" in pu.format_check({"cam": r, "other": {"error": "x"}})


def test_stick_filter_keeps_upright_people_only():
    size = (1920, 1080)
    k = np.zeros((17, 2))
    k[[5, 6]] = [[500, 300], [540, 300]]
    k[[11, 12]] = [[505, 420], [535, 420]]
    k[[13, 14]] = [[505, 520], [535, 520]]
    k[[15, 16]] = [[505, 620], [535, 620]]
    kc = np.ones(17)
    box = [470, 260, 570, 640]
    assert pu.stick(box, k, kc, size, {}) is not None
    bent = k.copy()
    bent[[13, 14], 0] += 60                                            # knees out: crouching
    assert pu.stick(box, bent, kc, size, {}) is None
    low = kc.copy()
    low[15] = 0.2                                                      # ankle not seen
    assert pu.stick(box, k, low, size, {}) is None
    assert pu.stick([0, 260, 570, 640], k, kc, size, {}) is None       # cut by the frame border


def test_still_people_count_once():
    b = np.array([[100, 100], [101, 102], [102, 101], [500, 500.0]])
    assert np.allclose(pu.bin_weights(b, 40), [1 / 3, 1 / 3, 1 / 3, 1])


def test_switched_off_by_default_and_command_exists():
    cfg = load_config(None)
    assert cfg["assist"]["people_up"]["enabled"] is False
    with pytest.raises(AssistUnavailable):
        require_enabled(cfg, "people_up")
    assert build_parser().parse_args(["check-up"]).cmd == "check-up"
