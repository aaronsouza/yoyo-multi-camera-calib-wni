"""Validation report: is the ground map trustworthy, and where?

Checks
------
* held-out transfer error per camera pair (px in each image, and ground units),
  using the model solved WITHOUT the held-out clicks;
* loop closure of the pairwise homographies;
* Monte Carlo click-noise propagation through bundle adjustment + rectification
  -> per-camera map samples (saved for mapping.py) and a position-uncertainty
  heatmap with ellipses on a ground grid;
* ground-plane mosaic, checkerboard overlays and ZNCC of overlapping warps on the
  (confirmed) floor mask;
* tile regularity: marked tile corners should form equal square cells;
* auto-flags: collinear/clustered clicks, radial residual pattern (uncorrected
  distortion), loop error above threshold, extrapolation beyond the control-point
  hull, low ZNCC, unmetric / unscaled map, disconnected cameras.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import joint_solver as js
from . import metric as mt
from . import pipeline as P
from . import render as R
from .geometry import (apply_homography, apply_homography_w, as_points, convex_hull, ellipse_from_cov,
                       points_in_polygon, two_view_reprojection, umeyama)
from .homography import error_stats
from .io_utils import Paths, load_json, save_json

log = logging.getLogger(__name__)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _arr(x):
    return np.array(x, float)


def _matches(joint):
    ms = joint["matches"]
    for m in ms:
        for k in ("uv_a", "uv_b", "uv_a_dist", "uv_b_dist"):
            m[k] = _arr(m[k])
        m["pair"] = tuple(m["pair"])
    return ms


# ==========================================================================
# Held-out transfer errors
# ==========================================================================
def heldout_errors(joint, maps_train: Dict[str, np.ndarray], models) -> Dict[str, Dict]:
    """Per-pair held-out errors with the train-only maps (distorted px and ground units)."""
    out = {}
    ms = _matches(joint)
    for key in joint["pairs"]:
        a, b = key.split("__")
        test = [m for m in ms if m["pair"] == (a, b) and m["test"]]
        if a not in maps_train or b not in maps_train:
            continue
        if not test:
            out[key] = {"n": 0}
            continue
        ga = apply_homography(maps_train[a], np.array([m["uv_a"] for m in test]))
        gb = apply_homography(maps_train[b], np.array([m["uv_b"] for m in test]))
        pb = models[b].distort_points(apply_homography(np.linalg.inv(maps_train[b]), ga))
        pa = models[a].distort_points(apply_homography(np.linalg.inv(maps_train[a]), gb))
        eb = np.linalg.norm(pb - np.array([m["uv_b_dist"] for m in test]), axis=1)
        ea = np.linalg.norm(pa - np.array([m["uv_a_dist"] for m in test]), axis=1)
        eg = np.linalg.norm(ga - gb, axis=1)
        rp = two_view_reprojection(np.linalg.inv(maps_train[a]), np.linalg.inv(maps_train[b]),
                                   np.array([m["uv_a"] for m in test]),
                                   np.array([m["uv_b"] for m in test]))
        out[key] = {"n": len(test), "px_in_" + b: error_stats(eb), "px_in_" + a: error_stats(ea),
                    "reprojection_px": error_stats(rp), "ground_units": error_stats(eg),
                    "suspect_clicks": [int(m["index"]) for m in test if m.get("test_outlier")]}
    return out


# ==========================================================================
# Monte Carlo maps
# ==========================================================================
def monte_carlo_maps(cfg, n: int, sigma: float, seed: int = 0) -> Dict[str, np.ndarray]:
    """Samples of every camera's final image->ground map under click noise.

    Each sample perturbs all clicks (pairs and shape constraints) by N(0, sigma^2)
    px, re-runs the joint BA and the rectification (warm-started), and is
    similarity-aligned to the nominal control points (gauge removal).
    """
    paths = Paths(cfg)
    joint = load_json(paths.joint)
    rect = load_json(paths.rectify, {}) or {}
    models = P.load_models(cfg)
    jc = cfg["joint"]
    ms = _matches(joint)
    use = [m for m in ms if (m["pair_inlier"] or not jc["drop_robust_outliers"])
           and (jc["refit_with_all_points"] or not m["test"]) and not m.get("test_outlier")]
    H_all = {c: _arr(h) for c, h in joint["joint_all"]["H_img_to_common"].items()}
    X_all = _arr(joint["joint_all"]["X_common"])
    ref = joint["reference"]
    T_final, _ = P._ground_transform(cfg)
    H_nom = P.common_maps(cfg, joint)
    ctrl_nom = np.vstack([apply_homography(T_final @ H_nom[m["cam_a"]], m["uv_a"]) for m in use])
    cons = P.load_constraints(cfg, cfg["metric"]["use_tile_grids"]) if rect.get("rectified") else []
    rng = np.random.default_rng(seed)
    out = {c: np.empty((n, 3, 3)) for c in H_all}
    for s in range(n):
        pert = []
        for m in use:
            q = dict(m)
            q["uv_a_dist"] = m["uv_a_dist"] + sigma * rng.standard_normal(2)
            q["uv_b_dist"] = m["uv_b_dist"] + sigma * rng.standard_normal(2)
            q["uv_a"] = models[m["cam_a"]].undistort_points(q["uv_a_dist"])[0]
            q["uv_b"] = models[m["cam_b"]].undistort_points(q["uv_b_dist"])[0]
            pert.append(q)
        obs, _ = js.build_observations(pert)
        res = js.bundle_adjust(obs, H_all, ref, X_init=X_all, loss=jc["loss"],
                               f_scale=jc["huber_scale_px"], max_nfev=200)
        if rect.get("rectified"):
            cp = [dict(c, points=c["points"] + sigma * rng.standard_normal(c["points"].shape))
                  for c in cons]
            cc, _ = P.constraints_to_common(cp, models, res.H)
            rr = mt.fit_rectification(cc, init_params=_arr(rect["params"]), T=_arr(rect["T"]))
            M, Hs = rr.H_r, res.H
            if rect.get("refined"):
                Hs, M, _ = P.refine(cfg, Hs, ref, pert, P.shapes_undistorted(cp, models, Hs),
                                    rr.params, rr.T)
            # gauge removal: align where the (unperturbed) clicks land
            ctrl_s = np.vstack([apply_homography(M @ Hs[m["cam_a"]], m["uv_a"]) for m in use])
            A = umeyama(ctrl_s, ctrl_nom, with_scale=True, allow_reflection=True)
            Ts = A @ M
        else:
            Ts, Hs = T_final, res.H
        for c in H_all:
            F = Ts @ Hs[c]
            out[c][s] = F / F[2, 2]
    np.savez(paths.mc_maps, **out)
    return out


def uncertainty_grid(maps, samples, models, grid: R.GroundGrid, sigma: float, cells: int,
                     side: Dict[str, float], seed: int = 0):
    """Per-camera 1-sigma semi-major axis on a ground grid (NaN where unseen)."""
    x0, y0, x1, y1 = grid.extent
    nx = cells if (x1 - x0) >= (y1 - y0) else max(2, int(cells * (x1 - x0) / (y1 - y0)))
    ny = cells if (y1 - y0) > (x1 - x0) else max(2, int(cells * (y1 - y0) / (x1 - x0)))
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    per_cam, covs = {}, {}
    for c, F in maps.items():
        m = models[c]
        u, w = apply_homography_w(np.linalg.inv(F), G)
        p = m.distort_points(u)
        W, H = m.image_size
        vis = (w * side[c] > 0) & np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < W) & \
            (p[:, 1] >= 0) & (p[:, 1] < H)
        S = samples[c]
        pts = np.empty((len(S), int(vis.sum()), 2))
        for s in range(len(S)):
            q = p[vis] + sigma * rng.standard_normal((int(vis.sum()), 2))
            pts[s] = apply_homography(S[s], m.undistort_points(q))
        d = pts - np.nanmean(pts, 0)
        cv = np.einsum("snI,snJ->nIJ", d, d) / (len(S) - 1)
        smax = np.full(len(G), np.nan)
        smax[vis] = np.sqrt(np.clip(np.linalg.eigvalsh(cv)[:, 1], 0, None))
        per_cam[c] = smax.reshape(ny, nx)
        cfull = np.full((len(G), 2, 2), np.nan)
        cfull[vis] = cv
        covs[c] = cfull.reshape(ny, nx, 2, 2)
    return xs, ys, per_cam, covs


# ==========================================================================
# Tile regularity and residual-pattern checks
# ==========================================================================
def tile_regularity(cfg, maps, models) -> List[Dict]:
    """Fit an affine lattice to mapped tile corners; report cell squareness and residuals."""
    out = []
    for cam in maps:
        for gi, g in enumerate(P.load_tile_grids(cfg, cam)):
            r, c = g["rows"], g["cols"]
            pu = models[cam].undistort_points(g["points"])
            q = apply_homography(maps[cam], pu)
            ii, jj = np.divmod(np.arange(r * c), c)
            A = np.c_[np.ones(r * c), jj, ii]
            coef, *_ = np.linalg.lstsq(A, q, rcond=None)
            res = q - A @ coef
            a, b = coef[1], coef[2]
            cell = 0.5 * (np.linalg.norm(a) + np.linalg.norm(b))
            ang = np.degrees(np.arccos(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))))
            out.append({"camera": cam, "grid": gi, "rows": r, "cols": c,
                        "cell_size_units": float(cell),
                        "aspect_ratio": float(np.linalg.norm(a) / np.linalg.norm(b)),
                        "angle_deg": float(ang),
                        "residual_rms_pct_of_cell": float(100 * np.sqrt(np.mean(np.sum(res ** 2, 1))) / cell)})
    return out


def radial_pattern(joint, models) -> Dict[str, Dict]:
    """Correlation of BA residuals with the radial direction (sign of leftover distortion)."""
    ja = joint["joint_all"]
    r = _arr(ja["residuals_px"])
    uv = _arr(ja["obs_uv_dist"]) if ja.get("obs_uv_dist") is not None else None
    out = {}
    if uv is None:
        return out
    cams = np.array(ja["obs_cam"])
    for c in sorted(set(cams)):
        m = cams == c
        if m.sum() < 10:
            continue
        d = uv[m] - models[c].center
        rho = np.linalg.norm(d, axis=1)
        dirn = d / np.maximum(rho, 1e-9)[:, None]
        rad = np.sum(r[m] * dirn, 1)
        tan = r[m, 0] * -dirn[:, 1] + r[m, 1] * dirn[:, 0]
        corr = float(np.corrcoef(rho, rad)[0, 1]) if np.std(rad) > 0 else 0.0
        out[c] = {"n": int(m.sum()), "radial_rms": float(np.sqrt(np.mean(rad ** 2))),
                  "tangential_rms": float(np.sqrt(np.mean(tan ** 2))), "corr_radius": corr}
    return out


def zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Zero-mean normalised cross-correlation of two images over ``mask``."""
    if mask.sum() < 500:
        return None
    x = a[mask].astype(float)
    y = b[mask].astype(float)
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / den) if den > 0 else None


# ==========================================================================
# Rendering (render-map command)
# ==========================================================================
def render_map(cfg, maps: Optional[Dict[str, np.ndarray]] = None, save: bool = True) -> Dict:
    """Warp every placed camera to the ground plane and blend; save PNGs."""
    paths = Paths(cfg)
    rc = cfg["render"]
    mj = load_json(paths.maps)
    if mj is None:
        raise RuntimeError("run `solve` first")
    models = P.load_models(cfg)
    if maps is None:
        maps = {c: _arr(d["H_img_to_ground"]) for c, d in mj["cameras"].items()}
    joint = load_json(paths.joint)
    ms = _matches(joint)
    ctrl = []
    side = {}
    for c, F in maps.items():
        pts = np.array([m["uv_a"] if m["cam_a"] == c else m["uv_b"] for m in ms
                        if c in (m["cam_a"], m["cam_b"])])
        ctrl.append(apply_homography(F, pts))
        side[c] = R.visible_side_sign(F, pts)
    ctrl = np.vstack(ctrl)
    foots = [R.camera_footprint(F, models[c]) for c, F in maps.items()]
    grid = R.make_grid(ctrl, foots, rc["max_size_px"], rc["px_per_unit"], rc["extent_factor"])
    warped, valid, reso, floor = {}, {}, {}, {}
    for c, F in maps.items():
        img = P.load_image(paths, c)
        tab = R.ground_remap_tables(models[c], F, grid, side[c])
        warped[c], valid[c], reso[c] = R.warp_to_ground(img, models[c], F, grid, side[c], tables=tab)
        fm = P.load_floor_mask(cfg, c, models[c].image_size)
        floor[c] = R.warp_mask(fm, models[c], F, grid, side[c], tab) if fm is not None else None
    mosaic = R.blend(warped, valid, reso, rc["feather_px"])
    out = {"grid": grid, "warped": warped, "valid": valid, "resolution": reso, "floor": floor,
           "mosaic": mosaic, "control": ctrl, "side": side, "maps": maps, "models": models}
    if save:
        rd = paths.report_dir
        rd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(paths.out / "mosaic.png"), mosaic)
        for c in warped:
            cv2.imwrite(str(rd / f"warped_{c}.png"), warped[c])
        _plot_mosaic(mosaic, grid, ctrl, maps, mj["units"], mj.get("disconnected", []),
                     rd / "mosaic_figure.png", ms)
        log.info("mosaic %dx%d px (%.1f px per %s) -> %s", grid.size[0], grid.size[1],
                 grid.px_per_unit, mj["units"].split(" ")[0], paths.out / "mosaic.png")
    return out


def _plot_mosaic(mosaic, grid, ctrl, maps, units, disconnected, path, ms):
    plt = _mpl()
    x0, y0, x1, y1 = grid.extent
    fig, ax = plt.subplots(figsize=(11, 11 * (y1 - y0) / max(x1 - x0, 1e-9) + 1))
    ax.imshow(cv2.cvtColor(mosaic, cv2.COLOR_BGR2RGB), extent=(x0, x1, y1, y0))
    colors = plt.cm.tab10(np.arange(10))
    for i, (c, F) in enumerate(maps.items()):
        pts = np.array([m["uv_a"] if m["cam_a"] == c else m["uv_b"] for m in ms
                        if c in (m["cam_a"], m["cam_b"])])
        g = apply_homography(F, pts)
        h = convex_hull(g)
        ax.plot(*np.vstack([h, h[:1]]).T, "-", color=colors[i], lw=1.5, label=f"{c} control hull")
        ax.plot(g[:, 0], g[:, 1], ".", color=colors[i], ms=4)
    ax.set_xlabel(f"x [{units.split(' ')[0]}]")
    ax.set_ylabel(f"y [{units.split(' ')[0]}]")
    t = f"Ground-plane mosaic (units: {units})"
    if disconnected:
        t += f"\nNOT placed (no overlap): {', '.join(disconnected)}"
    ax.set_title(t, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ==========================================================================
# Main validation
# ==========================================================================
def stage_validate(cfg) -> Dict:
    """Run all checks, write out/report/validation_report.md (+ json + plots)."""
    paths = Paths(cfg)
    vc = cfg["validate"]
    joint = load_json(paths.joint)
    mj = load_json(paths.maps)
    if joint is None or mj is None:
        raise RuntimeError("run `solve` first")
    rect = load_json(paths.rectify, {}) or {}
    scale = load_json(paths.scale, {}) or {}
    models = P.load_models(cfg)
    rd = paths.report_dir
    rd.mkdir(parents=True, exist_ok=True)
    units = mj["units"]
    maps = {c: _arr(d["H_img_to_ground"]) for c, d in mj["cameras"].items()}
    maps_tr = {c: _arr(d["H_img_to_ground_train"]) for c, d in mj["cameras"].items()}
    flags: List[Dict] = []

    def flag(sev, msg):
        flags.append({"severity": sev, "message": msg})
        (log.warning if sev != "info" else log.info)("[%s] %s", sev, msg)

    # cameras / graph
    for c in joint["disconnected"]:
        flag("warning", f"camera {c} has no clicked floor overlap with the others; it is not "
                        "placed in the map (no placement is faked)")
    # distortion
    dist = {}
    for c in P.camera_list(cfg):
        d = load_json(paths.distortion(c), {}) or {}
        dist[c] = d
        if d.get("rms_after_px") is not None and d["rms_after_px"] > vc["straightness_warn_px"]:
            flag("warning", f"{c}: straight-line residual {d['rms_after_px']:.2f} px after "
                            "distortion correction")
        for w in d.get("warnings", []):
            flag("warning", f"{c} distortion: {w}")
    # pair point sets
    for key, pr in joint["pairs"].items():
        for w in pr["warnings"]:
            if "collinear" in w or "clustered" in w or "only" in w:
                flag("warning", f"{key}: {w}")
    # held-out
    held = heldout_errors(joint, maps_tr, models)
    for key, h in held.items():
        if h.get("n", 0) == 0:
            flag("info", f"{key}: no held-out clicks (too few matches); add clicks to validate")
            continue
        rp = h["reprojection_px"]["rms"]
        if rp is not None and rp > 2.5 * vc["click_sigma_px"]:
            flag("warning", f"{key}: held-out reprojection RMS {rp:.1f} px exceeds "
                            f"{2.5 * vc['click_sigma_px']:.1f} px (bad clicks, residual distortion "
                            "or non-floor points?)")
        if h.get("suspect_clicks"):
            flag("warning", f"{key}: held-out clicks {h['suspect_clicks']} disagree with the model "
                            "by more than the robust threshold; please re-check them")
    # loops
    for lp in joint["loops"]:
        if lp["mean_px"] is not None and lp["mean_px"] > vc["loop_threshold_px"]:
            flag("warning", f"loop closure {'->'.join(lp['cycle'])} mean {lp['mean_px']:.1f} px "
                            f"(max {lp['max_px']:.1f}) > {vc['loop_threshold_px']} px: pairwise "
                            "homographies are inconsistent (bad clicks or residual distortion)")
    if not joint["loops"] and len(joint["main_component"]) >= 3:
        flag("info", "no camera triangle has clicks on all three pairs: loop closure not checkable")
    # radial pattern
    radial = radial_pattern(joint, models)
    for c, rp in radial.items():
        if abs(rp["corr_radius"]) > 0.5 and rp["radial_rms"] > 1.5 * rp["tangential_rms"]:
            flag("warning", f"{c}: residuals are mostly radial and grow with radius "
                            f"(corr {rp['corr_radius']:.2f}) - lens distortion is under-corrected")
    # rectification / scale
    if not rect.get("rectified"):
        flag("warning", "map is NOT metric (no shape constraints): angles and distances are "
                        "distorted")
    for w in rect.get("warnings", []):
        flag("warning", f"rectify: {w}")
    if scale.get("method") != "people":
        flag("info", "absolute scale unknown: no known dimension may be supplied and no people "
                     "were marked; distances are in relative units")
    else:
        flag("info", f"scale from human height ({scale['n']} people): spread "
                     f"{100 * scale['rel_spread']:.1f} %, expect ~5-10 % scale uncertainty")
    tiles = tile_regularity(cfg, maps, models)
    for t in tiles:
        bad = (abs(t["aspect_ratio"] - 1) > 0.05 or abs(t["angle_deg"] - 90) > 3
               or t["residual_rms_pct_of_cell"] > 10)
        if bad:
            flag("warning", f"tile grid {t['grid']} in {t['camera']}: aspect "
                            f"{t['aspect_ratio']:.3f}, angle {t['angle_deg']:.1f} deg, residual "
                            f"{t['residual_rms_pct_of_cell']:.1f} % of a cell")
    if tiles and rect.get("used_tile_grids"):
        flag("info", "tile grids were also used to fit the rectification, so the regularity "
                     "check is not independent (set metric.use_tile_grids: false to hold them out)")

    # render + ZNCC + hull
    rm = render_map(cfg, maps)
    grid = rm["grid"]
    zn = {}
    cams = sorted(maps)
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            ov = rm["valid"][a] & rm["valid"][b]
            fa, fb = rm["floor"][a], rm["floor"][b]
            masked = fa is not None and fb is not None
            if masked:
                ov = ov & fa & fb
            ga = cv2.cvtColor(rm["warped"][a], cv2.COLOR_BGR2GRAY).astype(np.float32)
            gb = cv2.cvtColor(rm["warped"][b], cv2.COLOR_BGR2GRAY).astype(np.float32)
            gra = cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1))
            grb = cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1))
            z = zncc(ga, gb, ov)
            zg = zncc(gra, grb, ov)
            zn[f"{a}__{b}"] = {"overlap_px": int(ov.sum()), "zncc": z, "zncc_gradient": zg,
                               "floor_mask": masked}
            if z is not None:
                cb = R.checkerboard_composite(rm["warped"][a], rm["warped"][b], rm["valid"][a],
                                              rm["valid"][b])
                cv2.imwrite(str(rd / f"checker_{a}__{b}.png"), cb)
                if z < vc["zncc_warn"]:
                    flag("warning", f"{a}/{b}: ZNCC {z:.2f} in the overlap is low (misalignment, "
                                    "lighting, or non-floor content in the mask)")
                if not masked:
                    flag("info", f"{a}/{b}: no floor masks; ZNCC includes furniture/walls, which "
                                 "never align under a floor homography")
    hull_frac = {}
    for c, F in maps.items():
        h = _arr(mj["cameras"][c]["control_hull_ground"]).reshape(-1, 2)
        v = rm["valid"][c] & (rm["floor"][c] if rm["floor"][c] is not None else True)
        ys, xs = np.nonzero(v[::4, ::4])
        if len(xs) == 0 or len(h) < 3:
            continue
        gpts = apply_homography(np.linalg.inv(grid.A), np.c_[xs * 4, ys * 4])
        inside = points_in_polygon(gpts, h)
        hull_frac[c] = float(1 - inside.mean())
        if hull_frac[c] > vc["hull_warn_fraction"]:
            flag("warning", f"{c}: {100 * hull_frac[c]:.0f}% of its rendered floor lies outside the "
                            "convex hull of its control points (extrapolation; add clicks there)")

    # Monte Carlo uncertainty
    samples = monte_carlo_maps(cfg, vc["mc_samples"], vc["click_sigma_px"], vc["seed"])
    xs_, ys_, per_cam, covs = uncertainty_grid(maps, samples, models, grid, vc["click_sigma_px"],
                                               vc["heatmap_cells"], rm["side"], vc["seed"])
    best = np.nanmin(np.stack(list(per_cam.values())), 0) if per_cam else None
    _plot_uncertainty(xs_, ys_, per_cam, covs, best, rm, units, rd / "uncertainty_heatmap.png")
    _plot_residuals(joint, models, rd)
    if scale.get("method") == "people" and scale.get("heights_units"):
        _plot_heights(scale, rd / "person_heights.png")
    unc = {c: {"median": float(np.nanmedian(v)), "p90": float(np.nanpercentile(v, 90))}
           for c, v in per_cam.items() if np.isfinite(v).any()}

    result = {"units": units, "flags": flags, "heldout": held, "loops": joint["loops"],
              "radial": radial, "tiles": tiles, "zncc": zn, "hull_outside_fraction": hull_frac,
              "uncertainty_1sigma": unc, "distortion": dist, "rectify": rect, "scale": scale,
              "pairs": joint["pairs"], "ba_rms_px": joint["joint_all"]["rms_px_by_camera"],
              "reference": joint["reference"], "disconnected": joint["disconnected"]}
    save_json(rd / "validation.json", result)
    _write_markdown(result, rd / "validation_report.md")
    log.info("validation report: %s", rd / "validation_report.md")
    return result


# ==========================================================================
# Plots and markdown
# ==========================================================================
def _plot_uncertainty(xs, ys, per_cam, covs, best, rm, units, path):
    plt = _mpl()
    grid = rm["grid"]
    x0, y0, x1, y1 = grid.extent
    fig, ax = plt.subplots(figsize=(11, 11 * (y1 - y0) / max(x1 - x0, 1e-9) + 1))
    ax.imshow(cv2.cvtColor(rm["mosaic"], cv2.COLOR_BGR2RGB), extent=(x0, x1, y1, y0), alpha=0.45)
    if best is not None:
        im = ax.imshow(best, extent=(xs[0], xs[-1], ys[-1], ys[0]), cmap="magma_r", alpha=0.65,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label(f"1-sigma position uncertainty, best camera [{units.split(' ')[0]}]")
        # ellipses on a sparse grid (best camera at each node), magnified for visibility
        from matplotlib.patches import Ellipse
        stack = np.stack(list(per_cam.values()))
        camnames = list(per_cam)
        step = max(1, len(xs) // 12)
        med = np.nanmedian(best)
        mag = 0.25 * (xs[1] - xs[0]) * step / max(med, 1e-12) if np.isfinite(med) else 1
        for j in range(0, len(ys), step):
            for i in range(0, len(xs), step):
                col = stack[:, j, i]
                if not np.isfinite(col).any():
                    continue
                k = int(np.nanargmin(col))
                a, b, ang = ellipse_from_cov(covs[camnames[k]][j, i])
                ax.add_patch(Ellipse((xs[i], ys[j]), 2 * a * mag, 2 * b * mag, angle=ang,
                                     fill=False, color="cyan", lw=1))
        ax.set_title(f"Click-noise position uncertainty (MC); ellipses x{mag:.0f}", fontsize=10)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_residuals(joint, models, rd: Path):
    plt = _mpl()
    ja = joint["joint_all"]
    if ja.get("obs_uv_dist") is None:
        return
    uv, r, cams = _arr(ja["obs_uv_dist"]), _arr(ja["residuals_px"]), np.array(ja["obs_cam"])
    for c in sorted(set(cams)):
        m = cams == c
        W, H = models[c].image_size
        fig, ax = plt.subplots(figsize=(9, 9 * H / W))
        e = np.linalg.norm(r[m], axis=1)
        ax.quiver(uv[m, 0], uv[m, 1], r[m, 0], -r[m, 1], e, angles="xy", scale_units="xy",
                  scale=0.05, cmap="viridis")
        ax.plot(*models[c].center, "r+", ms=12)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_aspect("equal")
        ax.set_title(f"{c}: BA residuals x20 (RMS {np.sqrt(np.mean(e ** 2)):.2f} px)", fontsize=10)
        fig.tight_layout()
        fig.savefig(rd / f"residuals_{c}.png", dpi=90)
        plt.close(fig)


def _plot_heights(scale, path):
    plt = _mpl()
    h = np.array(scale["heights_units"]) * scale["factor_m_per_unit"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(h, bins=min(15, max(5, len(h) // 2)), color="#4a7")
    ax.axvline(scale["person_height_m"], color="k", ls="--")
    ax.set_xlabel("estimated person height after scaling [m]")
    ax.set_title(f"Human-height scale: n={len(h)}, spread {100 * scale['rel_spread']:.1f} %",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _write_markdown(res: Dict, path: Path):
    u = res["units"]
    L = ["# Ground-plane mapping: validation report", "",
         f"* Units: **{u}**", f"* Reference camera: **{res['reference']}**",
         f"* Cameras NOT placed (no overlap): **{', '.join(res['disconnected']) or 'none'}**", ""]
    L += ["## Flags", ""]
    if not res["flags"]:
        L.append("No issues detected.")
    for f in res["flags"]:
        L.append(f"* **{f['severity'].upper()}** - {f['message']}")
    L += ["", "## Lens distortion (division model)", "",
          "| camera | model | lambda | straightness before [px] | after [px] | lines |",
          "|---|---|---|---|---|---|"]
    for c, d in res["distortion"].items():
        L.append(f"| {c} | {d.get('model')} | {_f(d.get('lambda'), 4)} | "
                 f"{_f(d.get('rms_before_px'))} | {_f(d.get('rms_after_px'))} | {d.get('n_lines', 0)} |")
    L += ["", "## Pairwise homographies", "",
          "| pair | matches | train inliers | outliers (train idx) | pairwise held-out fwd RMS [px] |",
          "|---|---|---|---|---|"]
    for k, p in res["pairs"].items():
        L.append(f"| {k} | {p['n_matches']} | {int(np.sum(p['inliers']))} | {p['outlier_idx']} | "
                 f"{_f(p['test_err_px']['forward']['rms'])} |")
    L += ["", "## Held-out transfer error (joint model fitted without these clicks)", "",
          "| pair | n | reprojection RMS px | transfer RMS px (into a) | transfer RMS px (into b) "
          "| ground RMS | ground max |",
          "|---|---|---|---|---|---|---|"]
    for k, h in res["heldout"].items():
        if not h.get("n"):
            L.append(f"| {k} | 0 | - | - | - | - | - |")
            continue
        a, b = k.split("__")
        L.append(f"| {k} | {h['n']} | {_f(h['reprojection_px']['rms'])} | "
                 f"{_f(h['px_in_' + a]['rms'])} | {_f(h['px_in_' + b]['rms'])} | "
                 f"{_f(h['ground_units']['rms'], 3)} | {_f(h['ground_units']['max'], 3)} |")
    L += ["", "*Reprojection* uses the best floor point for each held-out match and is ~ the click "
          "noise when the model is right. *Transfer* errors map a click from one image into the "
          "other and are inflated where that mapping magnifies (far floor seen close-up)."]
    L += ["", "Joint BA residual RMS per camera [px]: " +
          ", ".join(f"{c} {_f(v)}" for c, v in res["ba_rms_px"].items()), ""]
    L += ["## Loop closure", ""]
    if res["loops"]:
        for lp in res["loops"]:
            L.append(f"* {' -> '.join(lp['cycle'])}: mean {_f(lp['mean_px'])} px, max "
                     f"{_f(lp['max_px'])} px, ||M - I||_F = {_f(lp['frobenius'], 4)}")
    else:
        L.append("Not available (needs clicks on all three pairs of a camera triangle).")
    r = res["rectify"]
    L += ["", "## Metric rectification", ""]
    if r.get("rectified"):
        L += [f"* constraints: {r['n_constraints']} ({r['n_residuals']} residuals); sources "
              f"{r.get('constraint_sources')}",
              f"* right-angle residual: RMS {_f(r['angle_err_deg'].get('rms'))} deg, max "
              f"{_f(r['angle_err_deg'].get('max'))} deg",
              f"* equal-length residual: RMS {_f(r['ratio_err_pct'].get('rms'))} %",
              f"* unit: {r['unit']}"]
    else:
        L.append("Not rectified - the map is projective only.")
    s = res["scale"]
    L += ["", "## Scale", ""]
    if s.get("method") == "people":
        L += [f"* human-height method, {s['n']} people, 1 map unit = {_f(s['factor_m_per_unit'], 4)} m",
              f"* individual estimates spread {100 * s['rel_spread']:.1f} %, standard error of the "
              f"mean {100 * s['rel_sem']:.1f} %",
              "* **roughly 5-10 % uncertainty** (assumes mean height "
              f"{s['person_height_m']} m)", ""]
        for c, ci in s.get("camera_info", {}).items():
            if ci.get("ok"):
                L.append(f"  * {c}: focal {ci['focal_px']:.0f} px, camera height "
                         f"{ci['camera_height_m']:.2f} m, {ci['n_people']} people")
        L.append("\n![heights](person_heights.png)")
    else:
        L.append("Absolute scale was **not** determined (no known dimension may be supplied, and no "
                 "people were marked). Distances are relative.")
    L += ["", "## Tile regularity", ""]
    if res["tiles"]:
        L += ["| camera | grid | aspect (1) | angle (90 deg) | residual % of cell |", "|---|---|---|---|---|"]
        for t in res["tiles"]:
            L.append(f"| {t['camera']} | {t['rows']}x{t['cols']} | {t['aspect_ratio']:.3f} | "
                     f"{t['angle_deg']:.2f} | {t['residual_rms_pct_of_cell']:.1f} |")
    else:
        L.append("No tile grids marked.")
    L += ["", "## Photometric agreement (ZNCC of overlapping warps)", "",
          "| pair | overlap px | floor mask | ZNCC | ZNCC (gradients) |", "|---|---|---|---|---|"]
    for k, z in res["zncc"].items():
        L.append(f"| {k} | {z['overlap_px']} | {z['floor_mask']} | {_f(z['zncc'])} | "
                 f"{_f(z['zncc_gradient'])} |")
    L += ["", "## Extrapolation", ""]
    for c, f in res["hull_outside_fraction"].items():
        L.append(f"* {c}: {100 * f:.0f}% of rendered floor outside the control-point hull")
    L += ["", "## Position uncertainty (click noise, Monte Carlo)", ""]
    for c, v in res["uncertainty_1sigma"].items():
        L.append(f"* {c}: median 1-sigma {_f(v['median'], 3)}, 90th pct {_f(v['p90'], 3)} "
                 f"[{u.split(' ')[0]}]")
    L += ["", "![mosaic](mosaic_figure.png)", "", "![uncertainty](uncertainty_heatmap.png)", ""]
    for k in res["zncc"]:
        L.append(f"![checker {k}](checker_{k}.png)")
    path.write_text("\n".join(L), encoding="utf-8")
