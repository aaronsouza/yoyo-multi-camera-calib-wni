"""End-to-end tests on the synthetic store (slowest tests in the suite)."""
import numpy as np
import pytest

from groundmap import pipeline as P
from groundmap import validate as V
from groundmap.demo import compare_with_truth
from groundmap.io_utils import load_config, load_json
from groundmap.mapping import GroundMapper
from groundmap.synthetic import synth_project

FAST = {"validate": {"mc_samples": 6, "heatmap_cells": 20}, "render": {"max_size_px": 500}}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn")
    truth = synth_project(root, seed=1)
    cfg = load_config(root / "config.yaml", FAST)
    P.stage_distort(cfg)
    P.stage_solve(cfg)
    P.stage_rectify(cfg)
    P.stage_scale(cfg)
    res = V.stage_validate(cfg)
    return root, cfg, truth, res


def test_accuracy_against_truth(project):
    root, cfg, truth, _ = project
    r = compare_with_truth(cfg, truth)
    assert r["units"].startswith("m ")
    assert r["similarity_aligned_error_m"]["rms"] < 0.08
    assert abs(r["scale_error_pct"]) < 6
    for c, v in r["lambda"].items():
        assert abs(v["fitted"] - v["true"]) < 0.03


def test_outputs_written(project):
    root, cfg, _, res = project
    out = root / "out"
    for f in ["maps.json", "joint.json", "rectify.json", "scale.json", "mosaic.png", "mc_maps.npz",
              "report/validation_report.md", "report/uncertainty_heatmap.png",
              "H/cash_counter_img2ground.npy", "undistorted/main_entry.png"]:
        assert (out / f).exists(), f
    assert res["loops"], "all three pairs exist -> loop closure must be reported"
    for k, h in res["heldout"].items():
        assert h["n"] > 0 and h["reprojection_px"]["rms"] < 3.0
    for z in res["zncc"].values():
        assert z["zncc"] is not None and z["zncc"] > 0.5
    for t in res["tiles"]:
        assert abs(t["aspect_ratio"] - 1) < 0.05 and abs(t["angle_deg"] - 90) < 3


def test_outliers_detected(project):
    _, cfg, _, _ = project
    joint = load_json(cfg["out_dir"] + "/joint.json")
    for key, pr in joint["pairs"].items():
        # synthetic bad clicks are at match indices 0 and 3 (unless they were held out)
        bad = {0, 3} & set(pr["train_idx"])
        assert bad <= set(pr["outlier_idx"])


def test_mapper_roundtrip_and_uncertainty(project):
    root, cfg, _, _ = project
    gm = GroundMapper(str(root / "out"))
    assert gm.samples, "MC samples should be loaded"
    cam = "main_entry"
    u, v = 640.0, 500.0
    p = gm.image_to_ground(cam, u, v)
    back = gm.ground_to_image(cam, p.x, p.y)
    assert np.hypot(back.u - u, back.v - v) < 1e-6
    assert back.visible
    assert p.map_uncertainty_included and p.ellipse_95[0] >= p.ellipse_1sigma[0] > 0
    xy, cov, inside = gm.image_to_ground_many(cam, [[640, 500], [5, 5]])
    assert cov.shape == (2, 2, 2)


def test_disconnected_camera_detected(tmp_path):
    synth_project(tmp_path, seed=2, disconnect="main_entry", with_people=False, with_masks=False)
    cfg = load_config(tmp_path / "config.yaml", FAST)
    P.stage_distort(cfg)
    st = P.stage_solve(cfg)
    assert st["disconnected"] == ["main_entry"]
    P.stage_rectify(cfg)
    sc = P.stage_scale(cfg)
    assert sc["method"] == "none" and any("cannot be determined" in w for w in sc["warnings"])
    maps = load_json(tmp_path / "out" / "maps.json")
    assert "main_entry" not in maps["cameras"]
    gm = GroundMapper(str(tmp_path / "out"))
    with pytest.raises(KeyError):
        gm.image_to_ground("main_entry", 100, 100)


def test_no_constraints_gives_projective_map(tmp_path):
    synth_project(tmp_path, seed=3, with_metric=False, with_people=False, with_masks=False)
    cfg = load_config(tmp_path / "config.yaml", FAST)
    P.stage_distort(cfg)
    P.stage_solve(cfg)
    r = P.stage_rectify(cfg)
    assert not r["rectified"]
    maps = load_json(tmp_path / "out" / "maps.json")
    assert "NOT metric" in maps["units"]
