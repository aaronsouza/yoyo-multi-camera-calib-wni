"""End-to-end synthetic demo: generate -> run every stage -> compare with ground truth.

Because the map frame is only defined up to the gauge chosen in metric.py, the
recovered map is compared after a single global alignment to the truth:

* rigid (rotation + translation) when the map is in metres -> absolute error,
  and the residual scale error of the human-height method separately;
* similarity otherwise -> shape error, expressed in metres.

The world Y axis is flipped first because maps are top views with y pointing
down (image convention); no reflection is allowed in the alignment, so a
mirrored map would show up as a large error.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from . import pipeline as P
from . import validate as V
from .geometry import apply_homography, umeyama
from .io_utils import load_config, load_json, save_json, setup_logging
from .synthetic import FLOOR, default_cameras, synth_project

log = logging.getLogger(__name__)


def compare_with_truth(cfg, truth: Dict) -> Dict:
    """Recovered-vs-true errors for distortion, map geometry, scale and heights."""
    maps_j = load_json(Path(cfg["out_dir"]) / "maps.json")
    models = P.load_models(cfg)
    cams = default_cameras(truth.get("disconnected"))
    placed = sorted(maps_j["cameras"])
    rng = np.random.default_rng(123)
    rec, tru, owner = [], [], []
    for c in placed:
        F = np.array(maps_j["cameras"][c]["H_img_to_ground"])
        G = rng.uniform([0.3, 0.3], [FLOOR[0] - 0.3, FLOOR[1] - 0.3], (4000, 2))
        uv, d = cams[c].project(np.c_[G, np.zeros(len(G))])
        C = -cams[c].R.T @ cams[c].t
        vis = cams[c].visible(uv, d, 20) & (np.linalg.norm(G - C[:2], axis=1) < 9)
        g = apply_homography(F, models[c].undistort_points(uv[vis]))
        rec.append(g)
        tru.append(np.c_[G[vis, 0], -G[vis, 1]])
        owner += [c] * int(vis.sum())
    rec, tru, owner = np.vstack(rec), np.vstack(tru), np.array(owner)
    metric_units = maps_j["units"].startswith("m ")
    S_sim = umeyama(rec, tru, with_scale=True, allow_reflection=False)
    e_sim = np.linalg.norm(apply_homography(S_sim, rec) - tru, axis=1)
    s_factor = float(np.sqrt(abs(np.linalg.det(S_sim[:2, :2]))))
    out = {"units": maps_j["units"], "n_eval_points": int(len(rec)),
           "similarity_aligned_error_m": {"rms": float(np.sqrt(np.mean(e_sim ** 2))),
                                          "p95": float(np.percentile(e_sim, 95)),
                                          "max": float(e_sim.max())},
           "per_camera_rms_m": {c: float(np.sqrt(np.mean(e_sim[owner == c] ** 2))) for c in placed}}
    if metric_units:
        S_rig = umeyama(rec, tru, with_scale=False, allow_reflection=False)
        e_rig = np.linalg.norm(apply_homography(S_rig, rec) - tru, axis=1)
        out["rigid_aligned_error_m"] = {"rms": float(np.sqrt(np.mean(e_rig ** 2))),
                                        "p95": float(np.percentile(e_rig, 95)),
                                        "max": float(e_rig.max())}
        out["scale_error_pct"] = 100 * (1 / s_factor - 1)
    else:
        out["metres_per_map_unit_true"] = s_factor
    out["lambda"] = {c: {"true": truth["cameras"][c]["lambda"],
                         "fitted": getattr(models[c], "lam", None)} for c in truth["cameras"]}
    sc = load_json(Path(cfg["out_dir"]) / "scale.json", {}) or {}
    if truth["person_heights"]:
        out["true_mean_person_height_m"] = float(np.mean(truth["person_heights"]))
    if sc.get("camera_info"):
        out["camera_height_m"] = {c: {"true": float(truth["cameras"][c]["center_world"][2]),
                                      "estimated": ci.get("camera_height_m")}
                                  for c, ci in sc["camera_info"].items() if ci.get("ok")}
    out["disconnected_true"] = truth.get("disconnected")
    out["disconnected_detected"] = maps_j.get("disconnected", [])
    return out


def run_demo(root: str, seed: int = 0, disconnect: Optional[str] = None, validate: bool = True,
             clean: bool = True) -> Dict:
    """Generate a synthetic project in ``root`` and run the whole pipeline on it."""
    rootp = Path(root)
    if clean and rootp.exists():
        shutil.rmtree(rootp)
    truth = synth_project(rootp, seed=seed, disconnect=disconnect)
    cfg = load_config(rootp / "config.yaml")
    setup_logging(cfg["log_level"], str(Path(cfg["out_dir"]) / "groundmap.log"))
    log.info("synthetic project written to %s", rootp)
    P.stage_distort(cfg)
    P.stage_solve(cfg)
    P.stage_rectify(cfg)
    P.stage_scale(cfg)
    if validate:
        V.stage_validate(cfg)
    else:
        V.render_map(cfg)
    res = compare_with_truth(cfg, truth)
    save_json(Path(cfg["out_dir"]) / "demo_vs_truth.json", res)
    _print(res)
    return res


def _print(r: Dict) -> None:
    print("\n=== synthetic demo: recovered vs truth ===")
    print(f"map units: {r['units']}")
    for c, v in r["lambda"].items():
        f = v["fitted"]
        print(f"  lambda {c:14s} true {v['true']:+.4f}  fitted "
              f"{'n/a' if f is None else f'{f:+.4f}'}")
    s = r["similarity_aligned_error_m"]
    print(f"  shape error (similarity-aligned): RMS {100 * s['rms']:.1f} cm, p95 "
          f"{100 * s['p95']:.1f} cm, max {100 * s['max']:.1f} cm over {r['n_eval_points']} floor points")
    for c, v in r["per_camera_rms_m"].items():
        print(f"     {c:14s} RMS {100 * v:.1f} cm")
    if "rigid_aligned_error_m" in r:
        g = r["rigid_aligned_error_m"]
        print(f"  absolute error (rigid-aligned, includes scale error): RMS {100 * g['rms']:.1f} cm,"
              f" max {100 * g['max']:.1f} cm")
        print(f"  scale error of human-height method: {r['scale_error_pct']:+.1f} %")
    for c, v in r.get("camera_height_m", {}).items():
        print(f"  camera height {c:14s} true {v['true']:.2f} m, estimated {v['estimated']:.2f} m")
    print(f"  disconnected camera: true {r['disconnected_true']}, detected {r['disconnected_detected']}")
