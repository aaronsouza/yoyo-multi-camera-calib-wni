"""All N(N-1)/2 camera pairs: chosen homography, status and metrics; export + report.

For every pair (a, b):

* H_direct  pairwise homography from a<->b's own matches (core.homography.estimate_pair, run inside
            stage_solve); exists when the pair has >= min_matches (4) usable matches.
* H_ba      from the group's bundle adjustment:  H_a->b = H_b->common^-1 . H_a->common
            (joint_all.H_img_to_common); exists when a and b are in the same connected group.
* chosen    H_direct if it exists, otherwise H_ba (derived through the other cameras).

All homographies map UNDISTORTED pixels of a to UNDISTORTED pixels of b (lens files alongside).
"""
from __future__ import annotations

import csv
import itertools
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from core.geometry import apply_homography, two_view_reprojection
from core.io_utils import Paths, load_json, save_json

from .solve import path_between


def _n(H):
    H = np.asarray(H, float)
    return H / H[2, 2]


def _rms(e) -> Optional[float]:
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else None


def _pair_matches(state: Dict, a: str, b: str):
    """(uv_a, uv_b, test, inlier, suspect) of the a-b matches, oriented a -> b (undistorted px).

    ``suspect``: held-out clicks that stage_solve flagged as gross errors (``test_outlier``)."""
    ua, ub, te, inl, sus = [], [], [], [], []
    for m in state["matches"]:
        x, y = m["cam_a"], m["cam_b"]
        if {x, y} != {a, b}:
            continue
        pa, pb = (m["uv_a"], m["uv_b"]) if x == a else (m["uv_b"], m["uv_a"])
        ua.append(pa)
        ub.append(pb)
        te.append(bool(m.get("test")))
        inl.append(bool(m.get("pair_inlier", True)))
        sus.append(bool(m.get("test_outlier")))
    return (np.array(ua, float).reshape(-1, 2), np.array(ub, float).reshape(-1, 2), np.array(te, bool),
            np.array(inl, bool), np.array(sus, bool))


def _reproj(H_ab, ua, ub) -> Optional[float]:
    """RMS reprojection error of matches under a -> b homography (best point for each match, both images)."""
    if not len(ua):
        return None
    # plane = a's undistorted image: a sees it through I, b through H_ab
    return _rms(two_view_reprojection(np.eye(3), H_ab, ua, ub))


def derive(res: Dict, cfg) -> List[Dict]:
    thr = float((cfg.get("crosscam") or {}).get("heldout_thresh_px", 3.75))
    group_of = {c: g for g in res["groups"] for c in g["cameras"]}
    out = []
    for a, b in itertools.combinations(res["cameras"], 2):
        rec: Dict = {"cam_a": a, "cam_b": b, "n_matches": res["counts"].get((a, b), 0)}
        ga, gb = group_of.get(a), group_of.get(b)
        if ga is None or gb is None or ga is not gb:
            why = [f"{c} has no pair with >= {res['min_matches']} matches" for c in (a, b) if c not in group_of]
            rec.update(used=None, status="unavailable",
                       reason="; ".join(why) or "the cameras are in different groups (no chain of matched pairs)")
            out.append(rec)
            continue
        st = ga["state"]
        Hc = {c: np.array(h, float) for c, h in st["joint_all"]["H_img_to_common"].items()}
        Ht = {c: np.array(h, float) for c, h in st["joint_train"]["H_img_to_common"].items()}
        H_ba = _n(np.linalg.inv(Hc[b]) @ Hc[a])
        p = st["pairs"].get(f"{a}__{b}") or st["pairs"].get(f"{b}__{a}")
        H_dir = None
        if p is not None:
            H_dir = np.array(p["H_a_to_b"], float)
            if p["cam_a"] != a:
                H_dir = np.linalg.inv(H_dir)
            H_dir = _n(H_dir)
        ua, ub, te, inl, sus = _pair_matches(st, a, b)
        held = te & ~sus                                 # held-out clicks, gross errors reported separately
        rms_cam = st["joint_all"]["rms_px_by_camera"]
        rec["ba_rms_px_cameras"] = {a: rms_cam.get(a), b: rms_cam.get(b)}
        rec["suspect_clicks"] = int(sus.sum())
        if len(ua):
            H_ba_tr = _n(np.linalg.inv(Ht[b]) @ Ht[a])
            ok = inl & ~sus                              # clicks the solver accepted
            rec["ba_reproj_rms_px"] = _reproj(H_ba, ua[ok], ub[ok]) if ok.any() else None
            if held.any():
                rec["ba_heldout_rms_px"] = _reproj(H_ba_tr, ua[held], ub[held])
        if H_dir is not None:
            fit = inl & ~te
            rec.update(n_inliers=int(np.sum(np.asarray(p["inliers"], bool))),
                       outliers=[int(i) for i in p["outlier_idx"]],
                       direct_fit_rms_px=_reproj(H_dir, ua[fit], ub[fit]),
                       direct_heldout_n=int(held.sum()),
                       direct_heldout_rms_px=_reproj(H_dir, ua[held], ub[held]) if held.any() else None)
            d = np.linalg.norm(apply_homography(H_dir, ua) - apply_homography(H_ba, ua), axis=1)
            rec["direct_vs_ba_px"] = {"mean": float(np.mean(d)), "max": float(np.max(d))} if len(d) else None
            sus_txt = f"; {rec['suspect_clicks']} suspect held-out click(s) excluded" if rec["suspect_clicks"] else ""
            if not held.any():
                status = "direct, unchecked (< 9 matches: no held-out test)"
            elif rec["direct_heldout_rms_px"] <= thr:
                status = "direct, verified" + sus_txt
            else:
                status = f"direct, inconsistent (held-out > {thr:g} px{sus_txt})"
            rec.update(used="direct", status=status)
        else:
            path = path_between(res["graph"], a, b)
            links = [res["graph"][x][y] for x, y in zip(path, path[1:])]
            rec.update(used="ba", status="derived (bundle adjustment)", path=path,
                       weakest_link_matches=min(links) if links else None)
        rec["H_direct"] = None if H_dir is None else H_dir.tolist()
        rec["H_ba"] = H_ba.tolist()
        rec["H_a_to_b"] = (H_dir if H_dir is not None else H_ba).tolist()
        out.append(rec)
    return out


def export(cfg, res: Dict, pairs: List[Dict]) -> Path:
    """export/: lens files, homographies.json, config.yaml (for viewer/click_map.py), report.md, pairs.csv."""
    paths = Paths(cfg)
    ex = paths.out.parent / "export"
    if ex.exists():
        shutil.rmtree(ex)
    (ex / "calibration" / "lens").mkdir(parents=True)
    import cv2
    for c in res["cameras"]:
        d = load_json(paths.distortion(c))
        if d is None or d.get("model") in (None, "none"):
            im = cv2.imread(str(paths.frame(c)), cv2.IMREAD_UNCHANGED)
            h, w = im.shape[:2]
            d = {"model": "division", "lambda": 0.0, "image_size": [w, h], "center": [(w - 1) / 2, (h - 1) / 2],
                 "r_norm": 0.5 * float(np.hypot(w, h)),
                 "note": "no lens fit for this camera (no lines / `distort` not run): identity (lambda = 0)"}
        elif d.get("model") != "division":
            raise ValueError(f"{c}: lens model {d.get('model')!r} cannot be exported (use distortion.model: division)")
        save_json(ex / "calibration" / "lens" / f"{c}.json", d)
    usable = [p for p in pairs if p["used"]]
    save_json(ex / "calibration" / "homographies.json", {
        "pixels": "H_a_to_b maps UNDISTORTED pixels of cam_a to UNDISTORTED pixels of cam_b (undistort with "
                  "lens/<cam>.json first, re-distort in cam_b after). b -> a is the inverse matrix.",
        "rule": "H_a_to_b = H_direct when the pair has >= 4 matches, otherwise H_ba (bundle adjustment through "
                "the other cameras of the same group). Both are kept.",
        "valid_for": "points on the floor plane only",
        "pairs": usable,
        "unavailable": [p for p in pairs if not p["used"]]})
    (ex / "config.yaml").write_text(
        "# Camera-to-camera mapping exported by crosscam_multiple (open with viewer/click_map.py)\n"
        "calibration:\n  dir: calibration\n  lens_dir: lens\n  homographies: homographies.json\n\n"
        f"cameras: [{', '.join(res['cameras'])}]\n", encoding="utf-8")
    # same mapping restricted to clicked (direct) pairs: pairs without their own clicks show no cross
    save_json(ex / "calibration" / "homographies_direct.json", {
        "pixels": "as homographies.json", "rule": "only pairs with their own clicks (H_direct)",
        "valid_for": "points on the floor plane only",
        "pairs": [p for p in usable if p["used"] == "direct"]})
    (ex / "config_direct.yaml").write_text(
        "# Only clicked (direct) camera pairs; open with viewer/click_map.py\n"
        "calibration:\n  dir: calibration\n  lens_dir: lens\n  homographies: homographies_direct.json\n\n"
        f"cameras: [{', '.join(res['cameras'])}]\n", encoding="utf-8")
    write_report(ex, res, pairs)
    return ex


CODE = {"direct, verified": "D+", "direct, unchecked": "D", "direct, inconsistent": "D!",
        "derived": "BA", "unavailable": "--"}


def code(status: str) -> str:
    for k, v in CODE.items():
        if status.startswith(k):
            return v
    return "?"


def matrix_text(res: Dict, pairs: List[Dict]) -> str:
    cams = res["cameras"]
    st = {(p["cam_a"], p["cam_b"]): code(p["status"]) for p in pairs}
    w = max(4, max(len(c) for c in cams))
    lines = [" " * w + " " + " ".join(f"{c[:w]:>{w}}" for c in cams)]
    for a in cams:
        row = []
        for b in cams:
            row.append("" if a == b else st.get((a, b)) or st.get((b, a)))
        lines.append(f"{a[:w]:>{w}} " + " ".join(f"{x:>{w}}" for x in row))
    return "\n".join(lines)


def _f(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def write_report(ex: Path, res: Dict, pairs: List[Dict]) -> None:
    n = len(res["cameras"])
    cnt = {k: sum(code(p["status"]) == k for p in pairs) for k in ("D+", "D", "D!", "BA", "--")}
    L = ["# Camera-to-camera mappings", "",
         f"{n} cameras -> {n * (n - 1) // 2} pairs: {cnt['D+']} direct verified, {cnt['D']} direct unchecked, "
         f"{cnt['D!']} direct inconsistent, {cnt['BA']} derived by bundle adjustment, {cnt['--']} unavailable.", "",
         "Legend: D+ direct, verified on held-out matches | D direct, unchecked (< 9 matches) | "
         "D! direct, held-out error above threshold | BA derived through other cameras | -- unavailable", "",
         "```", matrix_text(res, pairs), "```", ""]
    L += ["## Groups (cameras linked by pairs with >= %d matches)" % res["min_matches"], ""]
    for i, g in enumerate(res["groups"], 1):
        s = g["state"]
        L.append(f"* group {i}: {', '.join(g['cameras'])} (reference {s['reference']}); bundle-adjustment RMS px: "
                 + ", ".join(f"{c} {_f(v)}" for c, v in s["joint_all"]["rms_px_by_camera"].items()))
        for lp in s["loops"]:
            L.append(f"  * loop {' -> '.join(lp['cycle'])}: mean {_f(lp['mean_px'], 1)} px, max {_f(lp['max_px'], 1)} px")
    if res["isolated"]:
        L.append(f"* not linked to any other camera: {', '.join(res['isolated'])}")
    L += ["", "## Pairs", "",
          "| pair | matches | used | status | direct held-out RMS px (n) | direct fit RMS px | BA reproj. RMS px | "
          "BA held-out RMS px | direct vs BA px (mean/max) | path / reason |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in pairs:
        dv = p.get("direct_vs_ba_px")
        L.append(f"| {p['cam_a']} - {p['cam_b']} | {p['n_matches']} | {p['used'] or '-'} | {p['status']} | "
                 + (f"{_f(p.get('direct_heldout_rms_px'))} ({p['direct_heldout_n']})" if 'direct_heldout_n' in p else "")
                 + f" | {_f(p.get('direct_fit_rms_px'))} | {_f(p.get('ba_reproj_rms_px'))} | "
                 f"{_f(p.get('ba_heldout_rms_px'))} | " + (f"{dv['mean']:.1f} / {dv['max']:.1f}" if dv else "")
                 + " | " + (" -> ".join(p["path"]) if p.get("path") else p.get("reason", "")) + " |")
    (ex / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    cols = ["cam_a", "cam_b", "n_matches", "used", "status", "n_inliers", "direct_heldout_n", "direct_heldout_rms_px",
            "direct_fit_rms_px", "ba_reproj_rms_px", "ba_heldout_rms_px", "direct_vs_ba_mean_px", "direct_vs_ba_max_px",
            "path", "reason"]
    with open(ex / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for p in pairs:
            dv = p.get("direct_vs_ba_px") or {}
            w.writerow([p.get(c) if c not in ("direct_vs_ba_mean_px", "direct_vs_ba_max_px", "path") else
                        (dv.get("mean") if c.endswith("mean_px") else dv.get("max") if c.endswith("max_px")
                         else " -> ".join(p.get("path") or [])) for c in cols])
