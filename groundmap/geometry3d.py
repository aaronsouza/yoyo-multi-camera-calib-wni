"""Stage 1 of the store geometry: vanishing points, upright lines and cameras from the floor map.

The floor map gives every camera a homography  G: floor (x, y, 1) -> undistorted px.
Its first two columns are the vanishing points of the two floor directions,

    v_x ~ G[:, 0],   v_y ~ G[:, 1],

and with square pixels, no skew and the principal point in the image centre, their
orthogonality fixes the focal length f (metric.camera_from_ground_homography):

    v_x^T w v_y = 0,   v_x^T w v_x = v_y^T w v_y,   w = K^-T K^-1.

Then  [r1 r2 t] ~ K^-1 G,  r3 = r1 x r2,  and the vertical vanishing point is  v_z ~ K r3.
A point h tiles above floor point (x, y) is seen at  K (x r1 + y r2 + h up + t), where
up = +-r3 is the normal on the camera's side of the floor.

Check: straight edges the user clicked for the lens fit were never used for the map.
Those that are upright in reality (``diagnostics/upright_lines.json``) must point at v_z.

Only reads clicks/ and out/; writes only out/geometry/.  Units are those of the map.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import metric as mt
from .geometry import apply_homography

log = logging.getLogger(__name__)

MAX_MAP_MISFIT_PX = 20.0         # 3D camera vs its own floor map, inside the clicked floor
MAX_UPRIGHT_ERROR_DEG = 2.0      # a camera that misses real upright edges by more is not used in 3D


def camera_from_map(F: np.ndarray, center, hull: np.ndarray) -> Optional[Dict]:
    """Camera (K, R, t, center, up, vanishing points) from its undistorted px -> floor map."""
    G = np.linalg.inv(F)
    g0 = np.asarray(hull, float).mean(0)
    c = mt.camera_from_ground_homography(G, center, g0)
    if not c["ok"]:
        return None
    c["up"] = np.array([0, 0, np.sign(c["center"][2])])
    c["P"] = c["K"] @ np.c_[c["R"], c["t"]]
    c["vp"] = {"x": G[:, 0], "y": G[:, 1], "up": c["K"] @ c["R"] @ c["up"]}
    c["tilt_deg"] = float(np.degrees(np.arcsin(abs(c["R"][2, 2]))))     # optical axis below horizontal
    return c


def project(cam: Dict, xy: np.ndarray, h) -> np.ndarray:
    """Undistorted px of points ``h`` above floor points ``xy`` (NaN behind the camera)."""
    xy = np.atleast_2d(xy)
    X = np.c_[xy, np.broadcast_to(h, len(xy)) * cam["up"][2], np.ones(len(xy))]
    p = X @ cam["P"].T
    out = np.full((len(xy), 2), np.nan)
    ok = p[:, 2] > 1e-6
    out[ok] = p[ok, :2] / p[ok, 2:]
    return out


def direction_error_deg(line_px: np.ndarray, vp: np.ndarray) -> float:
    """Image angle between a straight edge and the line from its midpoint to a vanishing point."""
    m = line_px.mean(0)
    d = np.linalg.svd(line_px - m)[2][0]
    w = vp[:2] - vp[2] * m
    w = w / np.linalg.norm(w)
    return float(np.degrees(np.arcsin(min(1.0, abs(d[0] * w[1] - d[1] * w[0])))))


def map_misfit_px(cam: Dict, F: np.ndarray, hull: np.ndarray) -> float:
    """Largest px gap, over the clicked floor, between the floor map and the 3D camera made from it.

    A map that no real camera could produce (its two focal estimates disagree) gives a large
    gap; its uprights can still look right, so this is checked separately.
    """
    h = np.vstack([hull, hull.mean(0)])
    return float(np.linalg.norm(apply_homography(np.linalg.inv(F), h) - project(cam, h, 0), axis=1).max())


def check_uprights(cam: Dict, model, polylines: List[np.ndarray], edges: List[Dict]) -> List[Dict]:
    """Upright-direction error of every labelled edge (lines of the same edge are averaged)."""
    out = []
    for e in edges:
        errs = [direction_error_deg(model.undistort_points(polylines[i]), cam["vp"]["up"]) for i in e["lines"]]
        out.append({"label": e["label"], "lines": e["lines"], "error_deg": float(np.mean(errs))})
    return out


# ---------------------------------------------------------------- drawing
def _polyline(img, und: np.ndarray, model, color, width=1):
    und = und[np.isfinite(und).all(1)]
    if len(und) < 2:
        return
    p = model.distort_points(und)
    for a, b in zip(p[:-1], p[1:]):
        if np.isfinite([a, b]).all() and np.abs([a, b]).max() < 6000 and np.linalg.norm(a - b) < 400:
            cv2.line(img, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), color, width, cv2.LINE_AA)


def draw_overlay(img, cam: Dict, model, hull: np.ndarray, polylines, edges, errors, title: str):
    """Floor grid, its vanishing directions, upright sticks and the upright check."""
    X, Y, UP, CLICK = (60, 60, 255), (60, 220, 60), (255, 140, 0), (255, 0, 255)
    img = (img * 0.75).astype(np.uint8)
    lo, hi = np.floor(hull.min(0)).astype(int) - 1, np.ceil(hull.max(0)).astype(int) + 1
    n = 120
    for x in range(lo[0], hi[0] + 1):
        _polyline(img, project(cam, np.c_[np.full(n, x), np.linspace(lo[1], hi[1], n)], 0), model, Y, 1)
    for y in range(lo[1], hi[1] + 1):
        _polyline(img, project(cam, np.c_[np.linspace(lo[0], hi[0], n), np.full(n, y)], 0), model, X, 1)
    for x in range(lo[0], hi[0] + 1):                  # sticks one unit tall on every grid crossing
        for y in range(lo[1], hi[1] + 1):
            _polyline(img, project(cam, np.repeat([[x, y]], 12, 0), np.linspace(0, 1, 12)), model, UP, 2)
            b = project(cam, [[x, y]], 0)
            if np.isfinite(b).all():
                b = model.distort_points(b)[0]
                if np.isfinite(b).all() and np.abs(b).max() < 6000:
                    cv2.circle(img, tuple(int(v) for v in b), 3, UP, -1, cv2.LINE_AA)
    vz = cam["vp"]["up"]
    for e, r in zip(edges, errors):
        for k, i in enumerate(e["lines"]):
            u = model.undistort_points(polylines[i])
            _polyline(img, u, model, CLICK, 5)
            if k:
                continue
            m = u.mean(0)
            w = vz[:2] - vz[2] * m
            w /= np.linalg.norm(w)
            L = np.linalg.norm(np.ptp(u, axis=0)) * 0.6
            _polyline(img, m + np.linspace(-L, L, 80)[:, None] * w, model, (255, 255, 0), 2)
            q = polylines[i][len(polylines[i]) // 2]
            q = (int(np.clip(q[0] + 10, 5, img.shape[1] - 210)), int(np.clip(q[1], 30, img.shape[0] - 10)))
            cv2.putText(img, f"{r['error_deg']:.1f} deg", q, 0, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, f"{r['error_deg']:.1f} deg", q, 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    items = [("floor direction x", X), ("floor direction y", Y), ("upright, 1 unit tall", UP),
             ("edge you clicked", CLICK), ("upright predicted from the floor grid", (255, 255, 0))]
    h = 34 * len(items) + 50
    y0 = img.shape[0] - h - 10
    img[y0:y0 + h, 10:600] = (img[y0:y0 + h, 10:600] * 0.25).astype(np.uint8)
    cv2.putText(img, title, (22, y0 + 34), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    for k, (t, col) in enumerate(items):
        yy = y0 + 66 + 34 * k
        cv2.line(img, (22, yy - 7), (62, yy - 7), col, 4, cv2.LINE_AA)
        cv2.putText(img, t, (76, yy), 0, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def plot_cameras(cams: Dict, maps: Dict, models, unit: str, path: Path):
    """Plan and side view of the cameras over the clicked floor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {c: f"C{i}" for i, c in enumerate(sorted(cams))}
    fig, ax = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.2, 1]})
    for c, d in cams.items():
        hull = np.array(maps["cameras"][c]["control_hull_ground"])
        ax[0].fill(hull[:, 0], hull[:, 1], color=cols[c], alpha=0.12)
        C = d["center"]
        ax[0].plot(d["samples"][:, 0], d["samples"][:, 1], ".", color=cols[c], alpha=0.35, ms=4)
        ax[1].plot(d["samples"][:, 1], np.abs(d["samples"][:, 2]), ".", color=cols[c], alpha=0.35, ms=4)
        ls = "" if d["usable"] else "  (fails a 3D check)"
        ax[0].plot(C[0], C[1], "^", color=cols[c], ms=13, mec="k", label=f"{c}{ls}")
        ax[1].plot(C[1], abs(C[2]), "^", color=cols[c], ms=13, mec="k")
        ax[1].annotate(f" {c}: {abs(C[2]):.1f}", (C[1], abs(C[2])), fontsize=10)
        w, h = models[c].image_size
        for px in ((0.0, h - 1.0), (w - 1.0, h - 1.0)):           # edges of the view at the image bottom
            u = models[c].undistort_points(np.array([px]))
            r = d["R"].T @ np.linalg.inv(d["K"]) @ np.r_[u[0], 1]
            r = r[:2] / np.linalg.norm(r[:2])
            ax[0].plot([C[0], C[0] + 4 * r[0]], [C[1], C[1] + 4 * r[1]], "-", color=cols[c], lw=1)
        ax_dir = d["R"][2, :2] / np.linalg.norm(d["R"][2, :2])
        ax[0].annotate("", (C[0] + 2.5 * ax_dir[0], C[1] + 2.5 * ax_dir[1]), (C[0], C[1]),
                       arrowprops=dict(arrowstyle="->", color=cols[c], lw=2))
    ax[0].set_aspect("equal")
    ax[0].invert_yaxis()
    ax[0].grid(alpha=.3)
    ax[0].set_title(f"Plan view ({unit}s). Shaded: floor covered by clicks. Dots: spread under click noise")
    ax[0].legend(loc="best")
    ax[1].axhline(0, color="k", lw=2)
    ax[1].set_ylim(-0.3, None)
    ax[1].grid(alpha=.3)
    ax[1].set_title(f"Camera height above the floor ({unit}s)")
    ax[1].set_xlabel("map y")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- stage
def stage_geometry(cfg, edges_file) -> Dict:
    """Write out/geometry/{uprights_<cam>.jpg, cameras.png, geometry.json}."""
    from .io_utils import Paths, load_json, save_json
    from .pipeline import load_image, load_models, load_polylines
    paths = Paths(cfg)
    maps = load_json(paths.maps)
    if not maps or not (load_json(paths.rectify) or {}).get("rectified"):
        raise RuntimeError("needs a rectified map; run `solve` and `rectify` first")
    models = load_models(cfg)
    mc = dict(np.load(paths.mc_maps)) if paths.mc_maps.exists() else {}
    labels = load_json(edges_file, {}) if edges_file else {}
    out = paths.out / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    res: Dict = {"units": maps["units"], "max_upright_error_deg": MAX_UPRIGHT_ERROR_DEG, "cameras": {}}
    cams = {}
    for c, d in maps["cameras"].items():
        hull = np.array(d["control_hull_ground"])
        ctr = models[c].center
        cam = camera_from_map(np.array(d["H_img_to_ground"]), ctr, hull)
        if cam is None:
            res["cameras"][c] = {"usable": False, "reason": "focal length not observable"}
            log.warning("%s: focal length not observable from the floor map", c)
            continue
        polys = load_polylines(paths, c)
        edges = labels.get(c, [])
        err = check_uprights(cam, models[c], polys, edges)
        S = [x for x in (camera_from_map(s, ctr, hull) for s in mc.get(c, [])) if x is not None]
        med = float(np.median([e["error_deg"] for e in err])) if err else None
        misfit = map_misfit_px(cam, np.array(d["H_img_to_ground"]), hull)
        usable = med is not None and med <= MAX_UPRIGHT_ERROR_DEG and misfit <= MAX_MAP_MISFIT_PX
        cam["usable"] = usable
        cam["samples"] = np.array([s["center"] for s in S]).reshape(-1, 3)
        cams[c] = cam

        def pct(v):
            return [float(x) for x in np.percentile(v, [5, 95])] if len(v) else None
        fe = cam["f_each"]
        res["cameras"][c] = {
            "usable": usable, "map_misfit_px": misfit, "upright_error_median_deg": med, "upright_edges": err,
            "focal_px": cam["f"], "focal_px_5_95": pct([s["f"] for s in S]), "focal_px_two_estimates": fe,
            "position": cam["center"][:2], "height": abs(cam["center"][2]),
            "height_5_95": pct([abs(s["center"][2]) for s in S]),
            "position_spread": [float(x) for x in cam["samples"][:, :2].std(0)] if len(S) else None,
            "tilt_deg": cam["tilt_deg"],
            "vanishing_points_px": {k: v[:2] / v[2] for k, v in cam["vp"].items()}}
        img = draw_overlay(load_image(paths, c), cam, models[c], hull, polys, edges, err,
                           f"{c}: upright error {med:.1f} deg (median of {len(err)} edges)" if err else c)
        cv2.imwrite(str(out / f"uprights_{c}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    plot_cameras(cams, maps, models, maps["units"].split()[0], out / "cameras.png")
    save_json(out / "geometry.json", res)
    return res


def format_geometry(r: Dict) -> str:
    L = [f"Store geometry, stage 1 (units: {r['units']})"]
    for c, d in r["cameras"].items():
        if "focal_px" not in d:
            L.append(f"  {c}: {d['reason']}")
            continue
        rng = lambda v, n: f" [{v[0]:.{n}f}-{v[1]:.{n}f}]" if v else ""          # noqa: E731
        a, b = d["focal_px_two_estimates"]
        L.append(f"  {c}: focal {d['focal_px']:.0f} px{rng(d['focal_px_5_95'], 0)} (two estimates {a:.0f} / {b:.0f}), "
                 f"height {d['height']:.2f}{rng(d['height_5_95'], 2)}, tilt {d['tilt_deg']:.0f} deg")
        for e in d["upright_edges"]:
            L.append(f"      {e['error_deg']:4.1f} deg  {e['label']}")
        m = d["upright_error_median_deg"]
        L.append(f"      {d['map_misfit_px']:4.0f} px   3D camera vs its own floor map (limit {MAX_MAP_MISFIT_PX:.0f})")
        L.append(f"      -> {'no upright edges labelled' if m is None else f'median {m:.1f} deg'}: "
                 + ("OK for 3D" if d["usable"] else "NOT used for 3D yet"))
    return "\n".join(L)
