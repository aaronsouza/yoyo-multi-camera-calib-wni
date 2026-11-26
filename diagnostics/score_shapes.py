"""Does refining the cameras with the marked shapes lower the held-out match error?

    python diagnostics/score_shapes.py

Every match is left out with its neighbours (1.5 tiles) and predicted three ways:
old      joint solve + rectification from the reference camera's shapes only
rectify  joint solve + rectification from all shapes (camera alignment untouched)
refine   the same, then metric.refine_with_shapes (camera alignment and shape together)
Gaps are in tiles (mean marked tile side = 1).  Changes nothing in clicks/ or out/.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groundmap import io_utils, joint_solver as js, metric as mt, pipeline as P   # noqa: E402
from groundmap.assist.vggt import chain_init                                      # noqa: E402
from groundmap.geometry import apply_homography as ap, as_points                  # noqa: E402

cfg = io_utils.load_config(str(ROOT / "config.yaml"))
joint = io_utils.load_json(io_utils.Paths(cfg).joint)
models = P.load_models(cfg)
ref = joint["reference"]
ms = P.load_matches(cfg, models)
cons = P.load_constraints(cfg)
cams = sorted(models)
MODES = ("old", "rectify", "refine")


def solve(tr, mode):
    obs, _ = js.build_observations(tr)
    # start from the training matches only, so the left-out match cannot leak in
    H = js.bundle_adjust(obs, chain_init(tr, ref, cams), ref, loss=cfg["joint"]["loss"],
                         f_scale=cfg["joint"]["huber_scale_px"], max_nfev=300).H
    cs = [c for c in cons if mode != "old" or c["cam"] == ref]
    cc, _ = P.constraints_to_common(cs, models, H)
    r = mt.fit_rectification(cc)
    Hr = r.H_r
    if mode == "refine":
        H, Hr, _ = P.refine(cfg, H, ref, tr, P.shapes_undistorted(cs, models, H), r.params, r.T)
        cc, _ = P.constraints_to_common(cs, models, H)
    u = np.mean([np.linalg.norm(e) for t, Q in cc if t == "square"
                 for e in mt.constraint_edges(t, ap(Hr, Q))])
    return {c: np.diag([1 / u, 1 / u, 1]) @ Hr @ h for c, h in H.items()}


def gap(F, m):
    return float(np.linalg.norm(ap(F[m["cam_a"]], as_points(m["uv_a"]))
                                - ap(F[m["cam_b"]], as_points(m["uv_b"]))))


def shape(F, cam, p):
    X = ap(F[cam], models[cam].undistort_points(p))
    e = np.roll(X, -1, 0) - X
    s = np.linalg.norm(e, axis=1)
    a = [np.degrees(np.arccos(np.clip(-(e[i - 1] @ e[i]) / s[i - 1] / s[i], -1, 1))) for i in range(4)]
    return f"sides {s.min():.2f}-{s.max():.2f}  angles {min(a):.0f}-{max(a):.0f}"


def main():
    full = {m: solve(ms, m) for m in MODES}
    F0 = full["old"]
    ctr = [(ap(F0[m["cam_a"]], as_points(m["uv_a"])) + ap(F0[m["cam_b"]], as_points(m["uv_b"])))[0] / 2
           for m in ms]
    E = {k: [] for k in MODES}
    print(f"{'left out':36s}" + "".join(f"{k:>9s}" for k in E))
    for i, m in enumerate(ms):
        tr = [q for j, q in enumerate(ms) if j != i and np.linalg.norm(ctr[j] - ctr[i]) > 1.5]
        if chain_init(tr, ref, cams) is None:
            continue
        for k in E:
            E[k].append(gap(solve(tr, k), m))
        print(f"{m['cam_a']}-{m['cam_b']} #{m['index'] + 1}".ljust(36)
              + "".join(f"{E[k][-1]:9.2f}" for k in E), flush=True)
    for n, f in (("median", np.median), ("worst", np.max)):
        print(n.ljust(36) + "".join(f"{f(E[k]):9.2f}" for k in E))
    for p in json.load(open(ROOT / "diagnostics" / "check_points.json"))["points"]:
        m = {"cam_a": p["cam_a"], "cam_b": p["cam_b"],
             "uv_a": models[p["cam_a"]].undistort_points(as_points(p["a"])),
             "uv_b": models[p["cam_b"]].undistort_points(as_points(p["b"]))}
        print(("check: " + p["label"]).ljust(36) + "".join(f"{gap(full[k], m):9.2f}" for k in E))
    for k in E:
        g = [gap(full[k], m) for m in ms]
        print(f"{k}: fitted matches median {np.median(g):.2f} max {max(g):.2f}")
        for c in cons:
            if c["type"] == "square":
                print(f"    {c['cam']:13s} {shape(full[k], c['cam'], c['points'])}")


if __name__ == "__main__":
    main()
