"""crosscam_multiple: copies unchanged, all-pairs mapping (direct / bundle adjustment / unavailable), accuracy.

Synthetic projects come from the repository's groundmap.synthetic (test-only dependency): cameras with
known geometry, so every exported mapping is checked against the true camera-to-camera position.
"""
import filecmp
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

from ccm.export import derive, export  # noqa: E402
from ccm.project import median_frame  # noqa: E402
from ccm.solve import solve  # noqa: E402
from core.io_utils import load_config  # noqa: E402
from core.pipeline import stage_distort  # noqa: E402

synthetic = pytest.importorskip("groundmap.synthetic")
sys.path.insert(0, str(HERE / "viewer"))
from crosscam import CrossCam  # noqa: E402


def test_copies_are_unchanged():
    for line in (HERE / "COPIED_FROM.txt").read_text().splitlines():
        if " <- " in line and not line.startswith("sha256"):
            copy, orig = line.split()[1], line.split(" <- ")[1]
            assert filecmp.cmp(HERE / copy, REPO / orig, shallow=False), copy


def _project(tmp_path, disconnect=None):
    synthetic.synth_project(tmp_path, seed=3, disconnect=disconnect, with_metric=False, with_people=False,
                            with_masks=False)
    return synthetic.default_cameras(disconnect)


def _run(tmp_path):
    cfg = load_config(str(tmp_path / "config.yaml"))
    stage_distort(cfg)
    res = solve(cfg)
    pairs = derive(res, cfg)
    ex = export(cfg, res, pairs)
    return cfg, res, {(p["cam_a"], p["cam_b"]): p for p in pairs}, ex


def _truth_error(cams, cc, a, b, n=60, seed=0):
    """Median px error of the exported a -> b mapping on floor points both cameras see."""
    rng = np.random.default_rng(seed)
    err = []
    for _ in range(4000):
        X = np.r_[rng.uniform([0, 0], [14, 10]), 0][None]
        ua, da = cams[a].project(X)
        ub, db = cams[b].project(X)
        if cams[a].visible(ua, da, 40).all() and cams[b].visible(ub, db, 40).all():
            u, v, ok = cc.map_point(a, b, *ua[0])
            err.append(np.hypot(u - ub[0, 0], v - ub[0, 1]))
            if len(err) >= n:
                break
    assert len(err) >= 10
    return float(np.median(err))


def _drop(tmp_path, a, b, keep=0):
    f = tmp_path / "clicks" / f"pairs_{a}__{b}.json"
    d = json.loads(f.read_text())
    if keep:
        d["matches"] = d["matches"][:keep]
        f.write_text(json.dumps(d))
    else:
        f.unlink()


def test_direct_and_derived_pairs_match_the_true_cameras(tmp_path):
    cams = _project(tmp_path)
    names = sorted(cams)
    a, b, c = names
    _drop(tmp_path, a, c)                          # a-c never clicked -> must come from bundle adjustment
    cfg, res, P, ex = _run(tmp_path)
    assert len(P) == 3
    assert P[(a, b)]["used"] == "direct" and P[(b, c)]["used"] == "direct"
    assert P[(a, c)]["used"] == "ba" and P[(a, c)]["n_matches"] == 0 and P[(a, c)]["path"] == [a, b, c]
    for k in [(a, b), (b, c)]:                     # 20+ matches: held-out test ran
        assert P[k]["direct_heldout_n"] > 0 and P[k]["status"].startswith("direct, verified")
        assert P[k]["direct_vs_ba_px"]["mean"] < 3
    cc = CrossCam.from_config(ex / "config.yaml")  # the exported files, through the viewer's loader
    for x, y in [(a, b), (b, c), (a, c), (c, a)]:
        assert _truth_error(cams, cc, x, y) < 3.0, (x, y)
    js = json.loads((ex / "calibration" / "homographies.json").read_text())
    assert {(p["cam_a"], p["cam_b"]) for p in js["pairs"]} == {(a, b), (b, c), (a, c)}
    assert (ex / "report.md").exists() and (ex / "pairs.csv").exists()


def test_pairs_below_four_matches_are_skipped_not_crashing(tmp_path):
    cams = _project(tmp_path)
    a, b, c = sorted(cams)
    _drop(tmp_path, a, c, keep=3)                  # 3 matches: not enough for its own homography
    cfg, res, P, ex = _run(tmp_path)
    assert P[(a, c)]["n_matches"] == 3 and P[(a, c)]["used"] == "ba" and P[(a, c)]["H_direct"] is None
    cc = CrossCam.from_config(ex / "config.yaml")
    assert _truth_error(cams, cc, a, c) < 3.0


def test_unlinked_camera_is_unavailable(tmp_path):
    cams = _project(tmp_path, disconnect=None)
    a, b, c = sorted(cams)
    _drop(tmp_path, a, c)
    _drop(tmp_path, b, c)                          # c linked to nothing
    cfg, res, P, ex = _run(tmp_path)
    assert P[(a, b)]["used"] == "direct"
    for k in [(a, c), (b, c)]:
        assert P[k]["used"] is None and P[k]["status"] == "unavailable" and "no pair" in P[k]["reason"]
    assert res["isolated"] == [c]
    cc = CrossCam.from_config(ex / "config.yaml")
    with pytest.raises(KeyError):
        cc.homography(a, c)


def test_median_frame_removes_moving_objects(tmp_path):
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 80))
    for i in range(41):
        im = np.full((80, 120, 3), 100, np.uint8)
        x = 3 * i % 110
        im[30:50, x:x + 10] = 255                  # a "person" walking across
        w.write(im)
    w.release()
    m, used = median_frame(path, samples=31)
    assert len(used) % 2 == 1 and np.abs(m.astype(int) - 100).max() <= 6
