import numpy as np
import pytest

from groundmap.assist import AssistUnavailable, require_enabled
from groundmap.assist import geocalib as gc
from groundmap.cli import build_parser
from groundmap.distortion import DivisionModel
from groundmap.io_utils import load_config

SIZE = (1920, 1080)


def geocalib_undistort(x, k1, f, c):
    """GeoCalib's simple_divisional undistortion, written out in pixels."""
    p = (np.asarray(x, float) - c) / f
    return c + f * p / (1 + k1 * (p ** 2).sum(1, keepdims=True))


def lines_for(model, n=6):
    """Straight scene lines, drawn through the lens of ``model`` (distorted px)."""
    out = []
    for k in range(n):
        a = np.array([200.0 + 250 * k, 100]), np.array([1700.0 - 200 * k, 1000])
        t = np.linspace(0, 1, 12)[:, None]
        out.append(model.distort_points(a[0] + t * (a[1] - a[0])))
    return out


def test_k1_converts_to_the_same_lens_as_our_lambda():
    m = DivisionModel(0.0, SIZE)
    k1, f = -0.21, 1150.0
    ours = DivisionModel(gc.lambda_from_k1(k1, f, m.r_norm), SIZE)
    x = np.random.default_rng(0).uniform([0, 0], SIZE, (50, 2))
    assert np.allclose(ours.undistort_points(x), geocalib_undistort(x, k1, f, m.center), atol=1e-6)


def test_identical_estimate_agrees_and_a_different_lens_is_flagged():
    ours = DivisionModel(-0.37, SIZE)
    floor = np.array([[300.0, 900], [1600, 950], [1400, 500], [500, 450], [900, 700]])
    geom = {"focal_px": 1200.0, "focal_px_5_95": [1150, 1250], "tilt_deg": 30.0, "usable": True,
            "vanishing_points_px": {"up": [ours.center[0], 3000.0]}}
    f = 1180.0
    k1 = -0.37 * (f / ours.r_norm) ** 2
    est = {"f_px": f, "k1": k1, "principal_point": ours.center.tolist(), "roll_deg": 0.5, "pitch_deg": -31.0}
    r = gc.compare(est, ours, lines_for(ours), floor, geom)
    assert abs(r["lambda"]["geocalib"] + 0.37) < 1e-9 and r["lens_verdict"] == "agrees"
    assert r["floor_shift"]["after_homography_max_px"] < 1e-6 and r["line_rms_px"]["ours"] < 1e-6
    assert r["focal"]["agrees"] and r["tilt"]["agrees"] and r["roll"]["agrees"] and not r["flags"]

    est2 = dict(est, k1=0.0, f_px=1500.0, pitch_deg=40.0)
    r2 = gc.compare(est2, ours, lines_for(ours), floor, dict(geom, usable=False, map_misfit_px=95.0))
    assert r2["lens_verdict"] == "disagrees" and r2["line_rms_px"]["geocalib"] > 1
    assert not r2["focal"]["agrees"] and not r2["tilt"]["agrees"]
    assert any("3D check" in f for f in r2["flags"])
    assert "disagrees" in gc.format_check({"a": r2, "b": {"error": "failed: x"}})


def test_switched_off_by_default_and_command_exists():
    cfg = load_config(None)
    assert cfg["assist"]["geocalib"]["enabled"] is False
    with pytest.raises(AssistUnavailable):
        require_enabled(cfg, "geocalib")
    assert build_parser().parse_args(["check-geocalib"]).cmd == "check-geocalib"


def test_roll_from_vertical_vanishing_point():
    c = np.array([960.0, 540])
    assert gc.roll_from_up_vp([960, 3000], c) == 0
    assert gc.roll_from_up_vp([960, -2000], c) == 0
    assert abs(gc.roll_from_up_vp(c + [100, 1000], c) - np.degrees(np.arctan(0.1))) < 1e-9
