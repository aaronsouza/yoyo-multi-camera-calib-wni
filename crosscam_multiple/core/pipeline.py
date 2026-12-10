"""Stage orchestration: distort -> solve -> rectify -> scale -> maps.

Every stage reads its inputs from ``clicks/`` (manual or *confirmed* proposals)
and earlier results in ``out/``, and writes JSON/NPY results back to ``out/``.
Nothing here ever reads model proposals directly: the solver's source of truth
is always the confirmed clicks.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import homography as hm
from . import joint_solver as js
from . import metric as mt
from .distortion import DistortionModel, fit_distortion
from .geometry import apply_homography, as_points, convex_hull, point_set_warnings, umeyama
from .io_utils import Paths, load_json, pair_key, save_json

log = logging.getLogger(__name__)


# ==========================================================================
# Input loading
# ==========================================================================
def camera_list(cfg) -> List[str]:
    return sorted(cfg["cameras"])


def image_size(paths: Paths, cam: str) -> Tuple[int, int]:
    """(w, h) of a camera frame."""
    img = cv2.imread(str(paths.frame(cam)), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read frame for camera {cam}: {paths.frame(cam)}")
    return img.shape[1], img.shape[0]


def load_image(paths: Paths, cam: str) -> np.ndarray:
    img = cv2.imread(str(paths.frame(cam)), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(paths.frame(cam))
    return img


def load_polylines(paths: Paths, cam: str) -> List[np.ndarray]:
    d = load_json(paths.lines(cam), {}) or {}
    return [as_points(p) for p in d.get("polylines", []) if len(p) >= 3]


def load_models(cfg) -> Dict[str, DistortionModel]:
    """Fitted distortion models; identity (with a warning) where none was fitted."""
    paths = Paths(cfg)
    out = {}
    for cam in camera_list(cfg):
        d = load_json(paths.distortion(cam))
        if d is None:
            log.warning("%s: no distortion model found (run `distort`); assuming none", cam)
            out[cam] = DistortionModel(image_size(paths, cam))
        else:
            out[cam] = DistortionModel.from_dict(d)
    return out


def load_matches(cfg, models: Dict[str, DistortionModel]) -> List[Dict]:
    """All pair clicks as match dicts with undistorted and distorted coordinates."""
    paths = Paths(cfg)
    cams = camera_list(cfg)
    out = []
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            d = load_json(paths.pairs(a, b))
            if not d:
                continue
            ca, cb = d.get("cameras", [a, b])
            for k, m in enumerate(d.get("matches", [])):
                if "a" not in m or "b" not in m:
                    continue
                uva, uvb = as_points(m["a"]), as_points(m["b"])
                pa, pb = models[ca].undistort_points(uva), models[cb].undistort_points(uvb)
                if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                    log.warning("%s-%s match %d lies outside the valid distortion region; "
                                "skipped", ca, cb, k)
                    continue
                track = f"id:{m['id']}" if m.get("id") not in (None, "") else f"{ca}__{cb}#{k}"
                out.append({"cam_a": ca, "cam_b": cb, "uv_a": pa[0], "uv_b": pb[0],
                            "uv_a_dist": uva[0], "uv_b_dist": uvb[0], "track": track,
                            "pair": (ca, cb), "index": k, "source": m.get("source", "manual")})
    return out


def load_constraints(cfg, use_tiles: bool = True) -> List[Dict]:
    """Shape constraints (and optionally tile-grid squares) from all cameras."""
    paths = Paths(cfg)
    out = []
    for cam in camera_list(cfg):
        if cam in (cfg["metric"].get("skip_shapes_from") or []):
            continue
        d = load_json(paths.metric(cam), {}) or {}
        for c in d.get("constraints", []):
            if c.get("type") not in mt.N_POINTS:
                log.warning("%s: unknown constraint type %r ignored (numeric lengths/ratios are "
                            "not accepted as input)", cam, c.get("type"))
                continue
            out.append({"cam": cam, "type": c["type"], "points": as_points(c["points"]),
                        "source": c.get("source", "manual")})
        if use_tiles:
            for gi, g in enumerate(load_tile_grids(cfg, cam)):
                for t, P in mt.grid_to_squares(g["rows"], g["cols"], g["points"]):
                    out.append({"cam": cam, "type": t, "points": P, "source": f"tile_grid{gi}"})
    return out


def load_tile_grids(cfg, cam: str) -> List[Dict]:
    d = load_json(Paths(cfg).tiles(cam), {}) or {}
    return [g for g in d.get("grids", []) if len(g.get("points", [])) == g["rows"] * g["cols"]]


def load_people(cfg, cam: str) -> List[Dict]:
    d = load_json(Paths(cfg).people(cam), {}) or {}
    return [p for p in d.get("people", []) if "head" in p and "foot" in p]


def load_floor_mask(cfg, cam: str, size) -> Optional[np.ndarray]:
    from .render import polygons_to_mask
    d = load_json(Paths(cfg).mask(cam))
    if not d or not d.get("polygons"):
        return None
    return polygons_to_mask(d["polygons"], size)


# ==========================================================================
# Stage: distortion
# ==========================================================================
def stage_distort(cfg) -> Dict[str, Dict]:
    """Fit lens distortion for every camera and write undistorted frames."""
    paths = Paths(cfg)
    dc = cfg["distortion"]
    results = {}
    for cam in camera_list(cfg):
        img = load_image(paths, cam)
        size = (img.shape[1], img.shape[0])
        lines = load_polylines(paths, cam)
        fit = fit_distortion(lines, size, dc["model"] if lines else "none",
                             dc["fit_center"], dc["loss"], dc["min_lines"])
        if not lines:
            fit.warnings.append(f"no straight lines marked for {cam} "
                                f"(clicks/lines_{cam}.json); distortion NOT corrected")
        d = fit.to_dict()
        und, A = fit.model.undistort_image(img, dc["output_view"])
        d["undistorted_png_affine"] = A
        save_json(paths.distortion(cam), d)
        paths.undistorted(cam).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(paths.undistorted(cam)), und)
        for w in fit.warnings:
            log.warning("%s: %s", cam, w)
        log.info("%s: model=%s params=%s straightness RMS %.2f px -> %.2f px (%d lines)", cam,
                 fit.model.kind, np.round(fit.model.params(), 4).tolist(), fit.rms_before,
                 fit.rms_after, fit.n_lines)
        results[cam] = d
    return results


# ==========================================================================
# Stage: solve (pairwise + joint)
# ==========================================================================
def split_tracks(matches: List[Dict], frac: float, seed: int) -> set:
    """Choose held-out tracks per pair (a track held out is held out everywhere)."""
    by_pair: Dict[Tuple[str, str], List[str]] = {}
    for m in matches:
        by_pair.setdefault(m["pair"], [])
        if m["track"] not in by_pair[m["pair"]]:
            by_pair[m["pair"]].append(m["track"])
    test: set = set()
    decided: set = set()
    for i, (p, tracks) in enumerate(sorted(by_pair.items())):
        tr_idx, te_idx = hm.holdout_split(len(tracks), frac, seed + i)
        for k in te_idx:
            if tracks[k] not in decided:
                test.add(tracks[k])
        decided.update(tracks)
    return test


def stage_solve(cfg) -> Dict:
    """Pairwise homographies, overlap graph, chaining, joint bundle adjustment."""
    paths = Paths(cfg)
    hc, jc = cfg["homography"], cfg["joint"]
    cams = camera_list(cfg)
    models = load_models(cfg)
    matches = load_matches(cfg, models)
    warnings: List[str] = []

    counts: Dict[Tuple[str, str], int] = {}
    for m in matches:
        counts[m["pair"]] = counts.get(m["pair"], 0) + 1
    graph = js.overlap_graph(cams, counts, hc["min_matches"])
    comps = js.connected_components(graph)
    main = comps[0] if comps else []
    disconnected = [c for c in cams if c not in main or len(main) == 1]
    if len(main) < 2:
        raise RuntimeError("no camera pair has enough matched floor points "
                           f"(need >= {hc['min_matches']}); click pairs first")
    for c in disconnected:
        msg = (f"camera {c} has no floor overlap (clicked correspondences) with the main group "
               f"{main}; it is NOT placed in the common map")
        warnings.append(msg)
        log.warning(msg)
    ref = js.choose_reference(graph, main, jc.get("reference_camera"))
    log.info("overlap graph: %s; reference camera: %s",
             {c: sorted(graph[c]) for c in cams}, ref)

    test_tracks = split_tracks(matches, hc["holdout_fraction"], hc["seed"])
    for m in matches:
        m["test"] = m["track"] in test_tracks

    # ---- pairwise -----------------------------------------------------------
    pair_results, pair_H = {}, {}
    sizes = {c: models[c].image_size for c in cams}
    for p in sorted(counts):
        a, b = p
        if b not in graph[a]:
            continue
        ms = [m for m in matches if m["pair"] == p]
        src = np.array([m["uv_a"] for m in ms])
        dst = np.array([m["uv_b"] for m in ms])
        tr = np.array([i for i, m in enumerate(ms) if not m["test"]])
        te = np.array([i for i, m in enumerate(ms) if m["test"]], int)
        r = hm.estimate_pair(a, b, src, dst, tr, te, hc)
        for i, m in enumerate(ms):
            m["pair_inlier"] = bool(r.inliers[i]) or m["test"]
        for cam, pts in ((a, [m["uv_a_dist"] for m in ms]), (b, [m["uv_b_dist"] for m in ms])):
            r.warnings += point_set_warnings(pts, sizes[cam], label=f"{a}-{b} points in {cam}")
        for w in r.warnings:
            log.warning("%s-%s: %s", a, b, w)
        pair_results[f"{a}__{b}"] = r.to_dict()
        pair_H[p] = r.H
        log.info("%s-%s: %d matches, %d train inliers, held-out fwd RMS %s px", a, b,
                 r.n_matches, int(r.inliers.sum()), _fmt(r.test_err["forward"]["rms"]))

    loops = js.loop_closures(graph, pair_H,
                             {c: np.array([m["uv_a"] for m in matches if m["cam_a"] == c] +
                                          [m["uv_b"] for m in matches if m["cam_b"] == c])
                              for c in cams})
    sub_graph = {c: {d: n for d, n in graph[c].items() if d in main} for c in main}
    H0 = js.chain_to_reference(ref, sub_graph, pair_H)

    def usable(m, include_test):
        if jc["drop_robust_outliers"] and not m["pair_inlier"]:
            return False
        return include_test or not m["test"]

    obs_tr, keys = js.build_observations([m for m in matches if usable(m, False)])
    joint_train = js.bundle_adjust(obs_tr, H0, ref, loss=jc["loss"], f_scale=jc["huber_scale_px"],
                                   max_nfev=jc["max_nfev"])
    joint_all, keys_all = joint_train, keys
    lambdas = {}
    if jc["refit_with_all_points"] or jc["optimize_lambda"]:
        # held-out clicks with gross transfer error under the train solution are not reused
        thr = hc["ransac_thresh_px"]
        for m in matches:
            if m["test"]:
                e = _pair_transfer(joint_train.H, m)
                m["test_outlier"] = bool(e is not None and e > thr)
        use = [m for m in matches if usable(m, jc["refit_with_all_points"])
               and not m.get("test_outlier")]
        obs_all, keys_all = js.build_observations(use)
        if jc["optimize_lambda"]:
            from .distortion import DivisionModel
            if all(isinstance(models[c], DivisionModel) for c in main):
                polys = {c: load_polylines(paths, c) for c in main}
                joint_all = js.bundle_adjust(obs_all, joint_train.H, ref, loss=jc["loss"],
                                             f_scale=jc["huber_scale_px"], optimize_lambda=True,
                                             models=models, polylines=polys,
                                             line_weight=jc["line_weight"],
                                             max_nfev=jc["max_nfev"])
                lambdas = joint_all.lambdas
                for c, l in lambdas.items():
                    d = load_json(paths.distortion(c))
                    d["lambda_before_joint"] = d["lambda"]
                    d["lambda"] = l
                    d["refined_in_joint_ba"] = True
                    save_json(paths.distortion(c), d)
                log.info("lambda refined jointly: %s", {c: round(l, 4) for c, l in lambdas.items()})
                # re-express every click in the refined undistorted frames and re-solve the
                # train-only model there, so held-out validation stays consistent
                models = load_models(cfg)
                for m in matches:
                    m["uv_a"] = models[m["cam_a"]].undistort_points(m["uv_a_dist"])[0]
                    m["uv_b"] = models[m["cam_b"]].undistort_points(m["uv_b_dist"])[0]
                obs_tr, keys = js.build_observations([m for m in matches if usable(m, False)])
                joint_train = js.bundle_adjust(obs_tr, joint_all.H, ref, loss=jc["loss"],
                                               f_scale=jc["huber_scale_px"],
                                               max_nfev=jc["max_nfev"])
                obs_all, keys_all = js.build_observations(use)
                joint_all = js.bundle_adjust(obs_all, joint_all.H, ref, loss=jc["loss"],
                                             f_scale=jc["huber_scale_px"],
                                             max_nfev=jc["max_nfev"])
            else:
                log.warning("optimize_lambda needs the division model for all cameras; skipped")
                joint_all = js.bundle_adjust(obs_all, joint_train.H, ref, loss=jc["loss"],
                                             f_scale=jc["huber_scale_px"], max_nfev=jc["max_nfev"])
        else:
            joint_all = js.bundle_adjust(obs_all, joint_train.H, ref, loss=jc["loss"],
                                         f_scale=jc["huber_scale_px"], max_nfev=jc["max_nfev"])
    for c, v in joint_all.rms_by_camera().items():
        log.info("joint BA residual RMS %s: %.2f px", c, v)
    for lp in loops:
        log.info("loop closure %s: mean %.2f px, max %.2f px", "->".join(lp["cycle"]),
                 lp["mean_px"] or 0, lp["max_px"] or 0)
    if not loops and len(main) >= 3:
        warnings.append("not all camera pairs have clicks; loop closure cannot be checked")

    state = {"cameras": cams, "main_component": main, "disconnected": disconnected,
             "reference": ref, "graph": graph, "pair_counts": {f"{a}__{b}": n for (a, b), n in counts.items()},
             "pairs": pair_results, "loops": loops,
             "joint_train": joint_train.to_dict(), "joint_all": joint_all.to_dict(),
             "track_keys_train": keys, "track_keys_all": keys_all,
             "matches": [{k: v for k, v in m.items()} for m in matches],
             "warnings": warnings}
    save_json(paths.joint, state)
    compose_maps(cfg)
    return state


def _pair_transfer(H: Dict[str, np.ndarray], m: Dict) -> Optional[float]:
    """Noise-consistent error of one match under a joint solution (optimal ground point)."""
    from .geometry import two_view_reprojection
    if m["cam_a"] not in H or m["cam_b"] not in H:
        return None
    return float(two_view_reprojection(np.linalg.inv(H[m["cam_a"]]), np.linalg.inv(H[m["cam_b"]]),
                                       m["uv_a"], m["uv_b"])[0])


def _fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


# ==========================================================================
# Stage: rectify
# ==========================================================================
def constraints_to_common(cons: List[Dict], models, H: Dict[str, np.ndarray]
                          ) -> Tuple[List[Tuple[str, np.ndarray]], List[str]]:
    out, skipped = [], []
    for c in cons:
        if c["cam"] not in H:
            skipped.append(c["cam"])
            continue
        pu = models[c["cam"]].undistort_points(c["points"])
        if not np.isfinite(pu).all():
            continue
        out.append((c["type"], apply_homography(H[c["cam"]], pu)))
    return out, sorted(set(skipped))


def stage_rectify(cfg, joint: Optional[Dict] = None) -> Dict:
    """Metric rectification of the common frame from clicked shape constraints."""
    paths = Paths(cfg)
    joint = joint or load_json(paths.joint)
    if joint is None:
        raise RuntimeError("run `solve` first")
    models = load_models(cfg)
    H = {c: np.array(h) for c, h in joint["joint_all"]["H_img_to_common"].items()}
    cons = load_constraints(cfg, cfg["metric"]["use_tile_grids"])
    cons_c, skipped = constraints_to_common(cons, models, H)
    warnings = []
    if skipped:
        warnings.append(f"constraints in unplaced camera(s) {skipped} ignored")
    if not cons_c:
        msg = ("no floor shape constraints (right angles / squares / tiles) marked: the map is "
               "only PROJECTIVE (angles and length ratios are not preserved)")
        log.warning(msg)
        state = {"rectified": False, "warnings": warnings + [msg]}
        save_json(paths.rectify, state)
        compose_maps(cfg)
        return state
    res = mt.fit_rectification(cons_c, cfg["metric"]["multistart"])
    ref = joint["reference"]
    refined = None
    if cfg["metric"]["refine_cameras"]:
        base = H
        sh = shapes_undistorted(cons, models, H)
        use = fit_matches(cfg, joint)
        H, Hr, w = refine(cfg, base, ref, use, sh, res.params, res.T)
        Htr = {c: np.array(h) for c, h in joint["joint_train"]["H_img_to_common"].items()}
        Htr, Hr_tr, _ = refine(cfg, Htr, ref, [m for m in use if not m["test"]], sh, res.params, res.T)
        for x in w:
            log.warning("rectify: %s", x)
        warnings += w
        cons_c, _ = constraints_to_common(cons, models, H)
        res = mt.evaluate_rectification(cons_c, Hr, res)
        refined = {"based_on": base, "all": H, "train": Htr, "H_r_train": Hr_tr}
    X = np.array(joint["joint_all"]["X_common"], float)
    X = _click_common(joint, H) if refined else X[np.isfinite(X).all(1)]
    ctrl = np.vstack([X] + [P for _, P in cons_c])
    ref_pts = np.array([m["uv_a"] if m["cam_a"] == ref else m["uv_b"] for m in joint["matches"]
                        if ref in (m["cam_a"], m["cam_b"])])
    S, unit = mt.gauge_similarity(res.H_r, cons_c, ctrl, H[ref], ref_pts)
    for w in res.warnings:
        log.warning("rectify: %s", w)
    log.info("rectification: %d constraints, right-angle RMS %s deg, unit = %s",
             res.n_constraints, _fmt(res.angle_err_deg.get("rms")), unit)
    state = {"rectified": True, "H_r": res.H_r, "params": res.params, "T": res.T, "S_gauge": S,
             "unit": unit, "n_constraints": res.n_constraints, "n_residuals": res.n_residuals,
             "angle_err_deg": res.angle_err_deg, "ratio_err_pct": res.ratio_err_pct,
             "condition": res.condition, "used_tile_grids": bool(cfg["metric"]["use_tile_grids"]),
             "constraint_sources": sorted({c["source"] for c in cons}),
             "warnings": warnings + res.warnings}
    if refined:
        # bring the train-only solution into the same ground gauge
        Hr_tr = refined.pop("H_r_train")
        a = apply_homography(S @ Hr_tr, _click_common(joint, refined["train"]))
        b = apply_homography(S @ res.H_r, _click_common(joint, H))
        A = umeyama(a, b, with_scale=True, allow_reflection=True)
        fix = np.linalg.inv(S @ res.H_r) @ A @ S @ Hr_tr
        refined["train"] = {c: _n(fix @ h) for c, h in refined["train"].items()}
        state["refined"] = refined
    save_json(paths.rectify, state)
    compose_maps(cfg)
    return state


def _click_common(joint, H) -> np.ndarray:
    """Common-frame position of every match click (both cameras)."""
    return np.vstack([apply_homography(H[m[k]], as_points(m[u])) for m in joint["matches"]
                      for k, u in (("cam_a", "uv_a"), ("cam_b", "uv_b")) if m[k] in H])


def shapes_undistorted(cons: List[Dict], models, H) -> List[Tuple[str, str, np.ndarray]]:
    """(camera, type, undistorted px) of every usable shape constraint."""
    out = []
    for c in cons:
        pu = models[c["cam"]].undistort_points(c["points"])
        if c["cam"] in H and np.isfinite(pu).all():
            out.append((c["cam"], c["type"], pu))
    return out


def fit_matches(cfg, joint) -> List[Dict]:
    """The matches the final joint solution uses (same rule as stage_solve)."""
    jc = cfg["joint"]
    return [m for m in joint["matches"] if (m["pair_inlier"] or not jc["drop_robust_outliers"])
            and (jc["refit_with_all_points"] or not m["test"]) and not m.get("test_outlier")]


def refine(cfg, H, ref, matches, shapes, params, T):
    """metric.refine_with_shapes with the configured weights."""
    mc = cfg["metric"]
    ms = [dict(m, uv_a=as_points(m["uv_a"]), uv_b=as_points(m["uv_b"])) for m in matches]
    return mt.refine_with_shapes(H, ref, ms, shapes, np.asarray(params, float), np.asarray(T, float),
                                 sigma_px=cfg["homography"]["click_sigma_px"],
                                 sigma_shape=mc["shape_sigma"], equal_squares=mc["equal_squares"],
                                 centers={c: np.asarray(m.center) for c, m in load_models(cfg).items()}
                                 if mc["real_cameras"] else None)


def common_maps(cfg, joint: Dict, which: str = "joint_all") -> Dict[str, np.ndarray]:
    """Camera -> common homographies: refined by `rectify` if that is still up to date."""
    H = {c: np.array(h) for c, h in joint[which]["H_img_to_common"].items()}
    rf = (load_json(Paths(cfg).rectify, {}) or {}).get("refined")
    if not rf:
        return H
    base = {c: np.array(h) for c, h in joint["joint_all"]["H_img_to_common"].items()}
    if set(base) != set(rf["based_on"]) or any(
            not np.allclose(base[c], np.array(rf["based_on"][c]), rtol=1e-6) for c in base):
        log.warning("clicks were solved again after the last `rectify`; run `rectify` to refresh the map")
        return H
    return {c: np.array(rf["all" if which == "joint_all" else "train"][c]) for c in H}


# ==========================================================================
# Stage: scale
# ==========================================================================
def stage_scale(cfg) -> Dict:
    """Absolute scale from the human-height assumption (the only allowed source)."""
    paths = Paths(cfg)
    sc = cfg["scale"]
    rect = load_json(paths.rectify, {}) or {}
    method = sc["method"]
    models = load_models(cfg)
    maps = _base_maps(cfg)           # current maps WITHOUT any previous scale
    people = {}
    for cam in maps:
        lst = []
        for p in load_people(cfg, cam):
            h = models[cam].undistort_points(p["head"])[0]
            f = models[cam].undistort_points(p["foot"])[0]
            if np.isfinite(h).all() and np.isfinite(f).all():
                lst.append((h, f))
        people[cam] = lst
    n_people = sum(len(v) for v in people.values())
    if method == "auto":
        method = "people" if n_people else "none"
    if method == "people" and not rect.get("rectified"):
        log.warning("human-height scale needs a metrically rectified map; run `rectify` first")
        method = "none"
    if method == "people":
        pp = {c: models[c].center for c in maps}
        r = mt.scale_from_people(people, maps, pp, sc["person_height_m"], sc["min_people"])
        if not np.isfinite(r.factor):
            r = mt.no_scale_result()
    else:
        r = mt.no_scale_result()
    for w in r.warnings:
        log.warning("scale: %s", w)
    if r.method == "people":
        log.info("human-height scale: %d people, 1 unit = %.4f m, spread %.1f %%, "
                 "s.e. of mean %.1f %%", r.n, r.factor, 100 * r.rel_spread, 100 * r.rel_sem)
    state = {"method": r.method, "factor_m_per_unit": r.factor, "n": r.n,
             "heights_units": r.heights_units, "rel_spread": r.rel_spread, "rel_sem": r.rel_sem,
             "camera_info": r.camera_info, "warnings": r.warnings,
             "person_height_m": sc["person_height_m"]}
    save_json(paths.scale, state)
    compose_maps(cfg)
    return state


# ==========================================================================
# Map composition
# ==========================================================================
def _ground_transform(cfg, with_scale: bool = True) -> Tuple[np.ndarray, str]:
    """common frame -> final ground frame, and the unit label."""
    paths = Paths(cfg)
    rect = load_json(paths.rectify, {}) or {}
    if rect.get("rectified"):
        T = np.array(rect["S_gauge"]) @ np.array(rect["H_r"])
        unit = rect["unit"]
    else:
        T, unit = np.eye(3), "projective (reference image px; NOT metric)"
    if with_scale:
        sc = load_json(paths.scale, {}) or {}
        if sc.get("method") == "people" and rect.get("rectified"):
            f = sc["factor_m_per_unit"]
            T = np.diag([f, f, 1.0]) @ T
            unit = "m (human-height scale, ~5-10% uncertainty)"
    return T, unit


def _base_maps(cfg, which: str = "joint_all") -> Dict[str, np.ndarray]:
    joint = load_json(Paths(cfg).joint)
    T, _ = _ground_transform(cfg, with_scale=False)
    return {c: _n(T @ h) for c, h in common_maps(cfg, joint, which).items()}


def _n(H):
    return H / H[2, 2]


def compose_maps(cfg) -> Dict:
    """Write maps.json and per-camera .npy files with the final image->ground maps."""
    paths = Paths(cfg)
    joint = load_json(paths.joint)
    if joint is None:
        return {}
    T, unit = _ground_transform(cfg)
    models = load_models(cfg)
    cams = {}
    H_train = common_maps(cfg, joint, "joint_train")
    for c, h in common_maps(cfg, joint).items():
        F = _n(T @ h)
        Ft = _n(T @ H_train[c])
        pts = [m["uv_a"] if m["cam_a"] == c else m["uv_b"] for m in joint["matches"]
               if c in (m["cam_a"], m["cam_b"])]
        g = apply_homography(F, np.array(pts)) if pts else np.zeros((0, 2))
        cams[c] = {"H_img_to_ground": F, "H_ground_to_img": _n(np.linalg.inv(F)),
                   "H_img_to_ground_train": Ft, "distortion": models[c].to_dict(),
                   "control_hull_ground": convex_hull(g), "control_hull_image": convex_hull(pts) if pts else []}
        paths.h_npy(c, "img2ground").parent.mkdir(parents=True, exist_ok=True)
        np.save(paths.h_npy(c, "img2ground"), F)
        np.save(paths.h_npy(c, "ground2img"), _n(np.linalg.inv(F)))
    notes = list(joint.get("warnings", []))
    rect = load_json(paths.rectify, {}) or {}
    sc = load_json(paths.scale, {}) or {}
    notes += rect.get("warnings", []) + sc.get("warnings", [])
    maps = {"units": unit, "reference": joint["reference"], "cameras": cams,
            "disconnected": joint["disconnected"], "common_to_ground": T,
            "note": "H_img_to_ground maps UNDISTORTED pixels; undistort clicks with the "
                    "camera's distortion model first (mapping.py does this).",
            "warnings": notes}
    save_json(paths.maps, maps)
    return maps
