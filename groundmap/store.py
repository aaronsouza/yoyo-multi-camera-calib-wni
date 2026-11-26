"""Stage 2 of the store geometry: floor plan and simple 3D model from clicked walls and objects.

The user clicks (mode ``walls``) where something meets the floor, and optionally the point
straight above the FIRST base point where it ends.  Base points go to the floor through the
camera's map; the height h is the one whose upright (geometry3d.project) ends closest to the
top click:

    h = argmin | pi(P [x, y, h up]) - top |

The distance that remains tells whether the top click really was above the base.

Types: wall, glass, pillar, box (furniture).  Pillars and boxes with 3 base corners get their
4th by completing the parallelogram.  Heights are only computed in cameras that pass the
upright check (out/geometry/geometry.json).  Structures without a top click are drawn with the
median clicked structure height and marked as assumed.

Uncertainties are click noise propagated through the Monte Carlo maps; lens and
principal-point errors are not included.  Only writes out/geometry/.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import geometry3d as g3
from .geometry import CHI2_2DOF_95, ellipse_from_cov

log = logging.getLogger(__name__)

STRUCTURE = ("wall", "glass", "pillar")
COLORS = {"wall": "#444444", "glass": "#2a9fd6", "pillar": "#c0392b", "box": "#8e6c2f"}
CLOSED = ("pillar", "box")


def complete_base(kind: str, xy: np.ndarray) -> np.ndarray:
    """Add the hidden 4th corner of a pillar / box seen from 3 corners."""
    if kind in CLOSED and len(xy) == 3:
        return np.vstack([xy, xy[0] + xy[2] - xy[1]])
    return xy


def height_above(cam: Dict, xy: np.ndarray, top_und: np.ndarray) -> Dict:
    """Height whose upright over floor point ``xy`` ends nearest to the top click (undistorted px)."""
    hmax = 10 * abs(cam["center"][2])

    def res(h):
        p = g3.project(cam, [xy], float(h[0]))[0]
        return np.nan_to_num(p - top_und, nan=1e4)
    best = None
    for h0 in np.array([0.1, 0.4, 0.8, 1.2]) * abs(cam["center"][2]):
        s = least_squares(res, [h0], bounds=([1e-3], [hmax]))
        if best is None or s.cost < best.cost:
            best = s
    miss = float(np.linalg.norm(best.fun))
    base = g3.project(cam, [xy], 0.0)[0]
    length = float(np.linalg.norm(top_und - base))
    return {"h": float(best.x[0]), "miss_px": miss,
            "miss_deg": float(np.degrees(np.arctan2(miss, max(length, 1e-9))))}


def axis_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Direction of a floor segment relative to the nearest tile axis, degrees in [-45, 45)."""
    d = b - a
    return float((np.degrees(np.arctan2(d[1], d[0])) + 45) % 90 - 45)


def build(gm, cams: Dict[str, Dict], usable: Dict[str, bool], clicks: Dict[str, List[Dict]],
          sigma_px: float = 1.5, seed: int = 0) -> List[Dict]:
    """Floor positions, heights and their uncertainty for every clicked item."""
    out = []
    rng = np.random.default_rng(seed)
    for c, items in clicks.items():
        if c not in gm.F:
            continue
        model = gm.models[c]
        for k, it in enumerate(items):
            uv = np.array(it["points"], float)
            xy, cov, inside = gm.image_to_ground_many(c, uv, sigma_px)
            if not np.isfinite(xy).all():
                log.warning("%s item %d lies outside the valid lens region; skipped", c, k + 1)
                continue
            base = complete_base(it["type"], xy)
            e95 = [float(np.sqrt(CHI2_2DOF_95) * ellipse_from_cov(v)[0]) for v in cov]
            r = {"cam": c, "index": k + 1, "type": it["type"], "base": base, "n_clicked": len(xy),
                 "base_cov": cov, "base_error_95": e95, "inside_clicked_area": [bool(v) for v in inside],
                 "axis_angles_deg": [axis_angle(p, q) for p, q in zip(xy[:-1], xy[1:])],
                 "height": None, "height_assumed": False}
            if it.get("top") is not None:
                if c in cams and usable.get(c):
                    top = np.array(it["top"], float)
                    r.update({("height" if n == "h" else "top_" + n): v for n, v in height_above(
                        cams[c], xy[0], model.undistort_points(top)[0]).items()})
                    hs = []
                    for S in list(gm.samples.get(c, []))[:30]:
                        cs = g3.camera_from_map(S, model.center, gm.hull[c])
                        if cs is None:
                            continue
                        n = sigma_px * rng.standard_normal((2, 2))
                        from .geometry import apply_homography
                        b = apply_homography(S, model.undistort_points(uv[0] + n[0]))[0]
                        hs.append(height_above(cs, b, model.undistort_points(top + n[1])[0])["h"])
                    if hs:
                        r["height_5_95"] = [float(v) for v in np.percentile(hs, [5, 95])]
                else:
                    r["note"] = "height not computed: camera fails a 3D check (see geometry)"
            out.append(r)
    known = [r["height"] for r in out if r["height"] and r["type"] in STRUCTURE]
    if known:
        for r in out:
            if r["height"] is None and r["type"] in STRUCTURE:
                r["height"], r["height_assumed"] = float(np.median(known)), True
    return out


def repeated(items: List[Dict], max_gap: float = 1.0) -> List[Dict]:
    """Same-type items clicked in different cameras that nearly touch: an agreement check."""
    out = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a["cam"] == b["cam"] or a["type"] != b["type"]:
                continue
            D = np.linalg.norm(a["base"][:, None] - b["base"][None], axis=2)
            if D.min() <= max_gap:
                out.append({"a": f"{a['cam']} #{a['index']}", "b": f"{b['cam']} #{b['index']}",
                            "type": a["type"], "closest_corners": float(D.min()),
                            "heights": [a["height"], b["height"]]})
    return out


def write_obj(items: List[Dict], path: Path) -> int:
    """Wavefront OBJ, right-handed with z up (map y points down, so it is negated)."""
    L, n, faces = ["# groundmap store model; units of the map"], 0, 0
    for r in items:
        if not r["height"]:
            continue
        B = r["base"]
        m = len(B)
        L.append(f"o {r['type']}_{r['cam']}_{r['index']}")
        for z in (0.0, r["height"]):
            L += [f"v {x:.4f} {-y:.4f} {z:.4f}" for x, y in B]
        closed = r["type"] in CLOSED and m >= 3
        for i in range(m if closed else m - 1):
            j = (i + 1) % m
            L.append(f"f {n + i + 1} {n + j + 1} {n + m + j + 1} {n + m + i + 1}")
            faces += 1
        if closed:
            L.append("f " + " ".join(str(n + m + i + 1) for i in range(m)))
            faces += 1
        n += 2 * m
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return faces


# ---------------------------------------------------------------- drawing
def _wire(r: Dict):
    """Edges (xy0, h0, xy1, h1) of an item."""
    B, h = r["base"], r["height"]
    closed = r["type"] in CLOSED and len(B) >= 3
    pairs = [(i, (i + 1) % len(B)) for i in range(len(B) if closed else len(B) - 1)]
    E = [(B[i], 0, B[j], 0) for i, j in pairs]
    if h:
        E += [(B[i], h, B[j], h) for i, j in pairs] + [(p, 0, p, h) for p in B]
    return E


def _bgr(hex_):
    return tuple(int(hex_[i:i + 2], 16) for i in (5, 3, 1))


def draw_overlay(img, cam: Dict, model, items: List[Dict], cam_name: str):
    """Wireframe of every item; those clicked in other cameras are thin (a cross-view check)."""
    img = (img * 0.8).astype(np.uint8)
    for r in sorted(items, key=lambda r: r["cam"] == cam_name):
        own = r["cam"] == cam_name
        for a, ha, b, hb in _wire(r):
            t = np.linspace(0, 1, 60)
            P = np.array([g3.project(cam, [a + s * (b - a)], ha + s * (hb - ha))[0] for s in t])
            col = _bgr(COLORS[r["type"]]) if own else (255, 255, 0)
            if own:
                g3._polyline(img, P, model, (255, 255, 255), 5)
            g3._polyline(img, P, model, col, 3 if own else 1)
        if own:
            p = model.distort_points(g3.project(cam, r["base"][:1], 0))[0]
            if np.isfinite(p).all():
                q = (int(np.clip(p[0] + 8, 5, img.shape[1] - 160)), int(np.clip(p[1] - 8, 25, img.shape[0] - 8)))
                s = f"{r['type']} {r['index']}" + (f" h {r['height']:.1f}" if r["height"] and not r["height_assumed"] else "")
                cv2.putText(img, s, q, 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, s, q, 0, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "thick: clicked in this camera.  thin cyan: clicked in another camera", (20, img.shape[0] - 20),
                0, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, "thick: clicked in this camera.  thin cyan: clicked in another camera", (20, img.shape[0] - 20),
                0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def plot_plan(items: List[Dict], cams: Dict, unit: str, path: Path):
    """Top-view floor plan; dashed = outside the clicked floor, dots = 95 % click uncertainty."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    from matplotlib.ticker import MultipleLocator
    fig, ax = plt.subplots(figsize=(11, 13))
    for r in items:
        B = r["base"]
        closed = r["type"] in CLOSED and len(B) >= 3
        Q = np.vstack([B, B[:1]]) if closed else B
        ls = "-" if all(r["inside_clicked_area"]) else "--"
        col = COLORS[r["type"]]
        if closed:
            ax.fill(B[:, 0], B[:, 1], color=col, alpha=0.25)
        ax.plot(Q[:, 0], Q[:, 1], ls, color=col, lw=3)
        for p, cov in zip(B, r["base_cov"]):
            a, b, ang = ellipse_from_cov(cov)
            k = 2 * np.sqrt(CHI2_2DOF_95)
            ax.add_patch(Ellipse(p, k * a, k * b, angle=ang, color=col, alpha=0.2, lw=0))
        h = f"\nh {r['height']:.1f}" if r["height"] and not r["height_assumed"] else ""
        ax.annotate(f"{r['cam'][:2]}{r['index']}{h}", B.mean(0), fontsize=8, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    for c, d in cams.items():
        ax.plot(*d["center"][:2], "k^", ms=10)
        ax.annotate(" " + c, d["center"][:2], fontsize=9)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(which="both", alpha=.25)
    ax.legend(handles=[Line2D([], [], color=v, lw=3, label=k) for k, v in COLORS.items()]
              + [Line2D([], [], color="k", ls="--", label="outside the clicked floor (estimate)")], loc="best")
    ax.set_title(f"Floor plan ({unit}s; 1 square = 1 {unit}).  Shaded ellipses: 95 % click noise")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_3d(items: List[Dict], cams: Dict, unit: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(16, 8))
    pts = [np.c_[r["base"], np.full(len(r["base"]), r["height"] or 0)] for r in items]
    pts += [np.r_[d["center"][:2], abs(d["center"][2])][None] for d in cams.values()]
    A = np.vstack(pts) * [1, -1, 1]
    lo, hi = A.min(0), A.max(0)
    lo[2] = 0
    for k, (el, az) in enumerate(((28, -60), (28, 30))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for r in items:
            B = r["base"] * [1, -1]
            closed = r["type"] in CLOSED and len(B) >= 3
            col = COLORS[r["type"]]
            if not r["height"]:
                Q = np.vstack([B, B[:1]]) if closed else B
                ax.plot(Q[:, 0], Q[:, 1], 0, color=col)
                continue
            h = r["height"]
            n = len(B)
            F = [[(*B[i], 0), (*B[(i + 1) % n], 0), (*B[(i + 1) % n], h), (*B[i], h)]
                 for i in range(n if closed else n - 1)]
            if closed:
                F.append([(*p, h) for p in B])
            ax.add_collection3d(Poly3DCollection(F, facecolor=col, edgecolor="k", lw=.6,
                                                 alpha=0.12 if r["height_assumed"] else 0.35))
        for c, d in cams.items():
            ax.plot([d["center"][0]], [-d["center"][1]], [abs(d["center"][2])], "k^")
            ax.text(d["center"][0], -d["center"][1], abs(d["center"][2]), " " + c, fontsize=8)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(0, max(hi[2], 1e-3))
        ax.set_box_aspect(np.maximum(hi - lo, 1e-3))
        ax.view_init(el, az)
    fig.suptitle(f"Store model ({unit}s).  Pale faces: height assumed, not clicked")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- stage
def load_walls(paths, cams) -> Dict[str, List[Dict]]:
    from .io_utils import load_json
    return {c: (load_json(paths.walls(c), {}) or {}).get("items", []) for c in cams}


def stage_store(cfg) -> Optional[Dict]:
    """Write floor_plan.png, model_3d.png, model.obj, store.json and model_<cam>.jpg."""
    from .io_utils import Paths, load_json, save_json
    from .mapping import GroundMapper
    from .pipeline import camera_list, load_image
    paths = Paths(cfg)
    out = paths.out / "geometry"
    geo = load_json(out / "geometry.json")
    if geo is None:
        raise RuntimeError("run `geometry` first")
    gm = GroundMapper(cfg["out_dir"])
    clicks = load_walls(paths, camera_list(cfg))
    if not any(clicks.values()):
        return None
    cams = {}
    for c in gm.cameras:
        cam = g3.camera_from_map(gm.F[c], gm.models[c].center, gm.hull[c])
        if cam is not None:
            cams[c] = cam
    usable = {c: bool(geo["cameras"].get(c, {}).get("usable")) for c in cams}
    items = build(gm, cams, usable, clicks, cfg["homography"]["click_sigma_px"])
    unit = gm.units.split()[0]
    res = {"units": gm.units, "items": items, "seen_twice": repeated(items),
           "faces": write_obj(items, out / "model.obj")}
    save_json(out / "store.json", res)
    plot_plan(items, cams, unit, out / "floor_plan.png")
    plot_3d(items, cams, unit, out / "model_3d.png")
    for c in cams:
        cv2.imwrite(str(out / f"model_{c}.jpg"), draw_overlay(load_image(paths, c), cams[c], gm.models[c], items, c),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    return res


def format_store(r: Dict) -> str:
    L = [f"Store model: {len(r['items'])} items ({r['units']})",
         f"  {'item':26s} {'height':>18s}  {'top off upright':>15s}  {'base error 95%':>14s}  notes"]
    for x in r["items"]:
        h = "-" if x["height"] is None else (f"({x['height']:.2f} assumed)" if x["height_assumed"] else f"{x['height']:.2f}")
        if x.get("height_5_95"):
            h += " [{:.2f}-{:.2f}]".format(*x["height_5_95"])
        miss = f"{x['top_miss_deg']:.1f} deg" if "top_miss_deg" in x else "-"
        note = [] if all(x["inside_clicked_area"]) else ["outside the clicked floor"]
        if x.get("top_miss_deg", 0) > 3:
            note.append("CHECK: top is not above the first base point")
        if x.get("note"):
            note.append(x["note"])
        off = [a for a in x["axis_angles_deg"] if abs(a) > 5]
        if off and x["type"] in STRUCTURE:
            note.append(f"{max(off, key=abs):+.0f} deg off the tile direction")
        L.append(f"  {x['cam'] + ' #' + str(x['index']) + ' ' + x['type']:26s} {h:>18s}  {miss:>15s}  "
                 f"{max(x['base_error_95']):14.2f}  {'; '.join(note)}")
    for s in r["seen_twice"]:
        L.append(f"  possibly the same {s['type']}: {s['a']} and {s['b']}, nearest corners {s['closest_corners']:.2f} apart")
    return "\n".join(L)
