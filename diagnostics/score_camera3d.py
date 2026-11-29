"""Does a real 3D camera per view (step 0, groundmap/camera3d.py) lower the held-out error?

    python diagnostics/score_camera3d.py

Same test as score_shapes.py: every match is left out with its neighbours (1.5 tiles), the rest is
fitted, and the gap (tiles) between where the two cameras put the left-out click is measured.

refine      the current map (joint solve + rectification + shape refinement)
cam3d       real cameras fitted to the floor clicks and shapes only
+up         ... and all upright edges listed in diagnostics/upright_lines.json
+struct     ... and only the structural ones (pillars, glass posts, cabinet): boards can lean
+struct+gc  ... and GeoCalib's focal / roll / pitch (out/diagnostics/geocalib.json) as a soft prior

Upright labels and GeoCalib values are used here only to score; the pipeline uses them only after
the user confirms them.  Changes nothing in clicks/ or out/.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "diagnostics")]
warnings.filterwarnings("ignore")
import logging                                                          # noqa: E402
logging.disable(50)
import score_shapes as ss                                               # noqa: E402
from groundmap import camera3d as c3, pipeline as P                     # noqa: E402
from groundmap.assist.vggt import chain_init                            # noqa: E402
from groundmap.geometry import apply_homography as ap, as_points        # noqa: E402
from groundmap.io_utils import Paths, load_json                         # noqa: E402

MODES = ("refine", "cam3d", "+up", "+struct", "+struct+gc")
paths = Paths(ss.cfg)
SHAPES = [(c["cam"], c["type"], ss.models[c["cam"]].undistort_points(c["points"])) for c in ss.cons]
_labels = load_json(ROOT / "diagnostics" / "upright_lines.json", {})
STRUCTURAL = ("pillar", "glass", "post", "cabinet")     # boards and hung pictures can lean
UPRIGHTS, STRUCT = [], []
for cam in ss.cams:
    polys = P.load_polylines(paths, cam)
    for e in _labels.get(cam, []):
        for i in e["lines"]:
            UPRIGHTS.append((cam, ss.models[cam].undistort_points(polys[i])))
            if any(w in e["label"] for w in STRUCTURAL):
                STRUCT.append(UPRIGHTS[-1])
_gc = (load_json(paths.out / "diagnostics" / "geocalib.json", {}) or {}).get("cameras", {})
PRIORS = {c: {"f": r["geocalib"]["f_px"], "f_sigma": r["geocalib"]["uncertainty"]["focal_uncertainty"],
              "roll": np.radians(r["geocalib"]["roll_deg"]), "pitch": np.radians(r["geocalib"]["pitch_deg"]),
              "roll_sigma": r["geocalib"]["uncertainty"]["roll_uncertainty"],
              "pitch_sigma": r["geocalib"]["uncertainty"]["pitch_uncertainty"]}
          for c, r in _gc.items() if "geocalib" in r}


def init_from(F, tr):
    out = {}
    for c in ss.cams:
        uv = [as_points(m["uv_" + s])[0] for m in tr for s in "ab" if m["cam_" + s] == c]
        out[c] = c3.camera_from_floor_map(F[c], ss.models[c].center, ap(F[c], np.array(uv)))
    return out


def solve(tr, mode):
    F = ss.solve(tr, "refine")
    if mode == "refine":
        return F, None
    up = UPRIGHTS if "up" in mode else STRUCT if "struct" in mode else ()
    fit = c3.fit_cameras(init_from(F, tr), ss.ref, tr, SHAPES, up, PRIORS if "gc" in mode else None,
                         sigma_px=ss.cfg["homography"]["click_sigma_px"],
                         sigma_shape=ss.cfg["metric"]["shape_sigma"],
                         huber_px=ss.cfg["joint"]["huber_scale_px"],
                         equal_squares=ss.cfg["metric"]["equal_squares"])
    return fit.maps(), fit


def job(i):
    m = ss.ms[i]
    tr = [q for j, q in enumerate(ss.ms) if j != i and np.linalg.norm(CTR[j] - CTR[i]) > 1.5]
    if chain_init(tr, ss.ref, ss.cams) is None:
        return i, None
    out = []
    for k in MODES:
        try:
            out.append(ss.gap(solve(tr, k)[0], m))
        except Exception as e:                       # noqa: BLE001
            out.append(float("nan"))
            print("  failed", k, i, repr(e)[:80], flush=True)
    return i, out


F0 = ss.solve(ss.ms, "refine")
CTR = [(ap(F0[m["cam_a"]], as_points(m["uv_a"])) + ap(F0[m["cam_b"]], as_points(m["uv_b"])))[0] / 2
       for m in ss.ms]


def main():
    from multiprocessing import Pool
    full = {k: solve(ss.ms, k) for k in MODES}
    print("Whole-data fits (focal px / tilt deg / roll deg / height tiles):")
    for k in MODES[1:]:
        fit = full[k][1]
        print(f"  {k}: " + "; ".join(f"{c} {s['focal_px']:.0f}/{s['tilt_deg']:.1f}/{s['roll_deg']:.1f}/"
                                      f"{s['height']:.2f}" for c, s in fit.summary().items()))
        print("       residuals " + ", ".join(f"{g} {v['rms']:.2f} {v['unit']} (n={v['n']})"
                                              for g, v in fit.stats.items()))
        ue = {c: np.median([c3.upright_error_deg(fit.cams[c], Pl) for cc, Pl in UPRIGHTS if cc == c])
              for c in ss.cams}
        print("       upright error median deg " + ", ".join(f"{c} {v:.2f}" for c, v in ue.items()))
        for w in fit.warnings:
            print("       !", w)
    for c, p in PRIORS.items():
        print(f"  GeoCalib {c}: {p['f']:.0f}+-{p['f_sigma']:.0f} px, roll {np.degrees(p['roll']):.1f}"
              f"+-{np.degrees(p['roll_sigma']):.1f}, pitch {np.degrees(p['pitch']):.1f}+-{np.degrees(p['pitch_sigma']):.1f}")
    fit = full["cam3d"][1]
    for c, p in PRIORS.items():
        u = fit.cams[c]["R"] @ fit.cams[c]["up"]
        print(f"  angle between our up and GeoCalib's in {c}: "
              f"{np.degrees(np.arccos(np.clip(u @ c3.geocalib_up(p['roll'], p['pitch']), -1, 1))):.1f} deg")

    with Pool(6) as pool:
        res = sorted(pool.imap_unordered(job, range(len(ss.ms))))
    E = np.array([r for _, r in res if r is not None])
    print(f"\n{'left out':32s}" + "".join(f"{k:>9s}" for k in MODES))
    for i, r in res:
        if r is not None:
            m = ss.ms[i]
            print(f"{m['cam_a']}-{m['cam_b']} #{m['index'] + 1}".ljust(32) + "".join(f"{v:9.2f}" for v in r))
    for n, f in (("median", np.nanmedian), ("mean", np.nanmean), ("worst", np.nanmax)):
        print(n.ljust(32) + "".join(f"{v:9.2f}" for v in f(E, 0)))
    for p in json.load(open(ROOT / "diagnostics" / "check_points.json"))["points"]:
        m = {"cam_a": p["cam_a"], "cam_b": p["cam_b"],
             "uv_a": ss.models[p["cam_a"]].undistort_points(as_points(p["a"])),
             "uv_b": ss.models[p["cam_b"]].undistort_points(as_points(p["b"]))}
        print(("check: " + p["label"]).ljust(32) + "".join(f"{ss.gap(full[k][0], m):9.2f}" for k in MODES))


if __name__ == "__main__":
    main()
