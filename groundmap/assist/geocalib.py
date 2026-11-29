"""OPTIONAL single-image calibration check with GeoCalib (Veicht et al., ECCV 2024).  Never feeds the solver.

GeoCalib estimates focal length, gravity (roll, pitch) and one division-model distortion
parameter from a single frame.  Its principal point and distortion centre are the image
centre, as in our lens model, and its division model is the same as ours up to the
normalisation of image coordinates (GeoCalib divides by its focal length, we by half the
image diagonal ``r_n``)::

    GeoCalib:  p_u = p_d / (1 + k1 |p_d|^2),   p = (x - c) / f
    ours:      d_u = d_d / (1 + lam |d_d|^2),  d = (x - c) / r_n     =>   lam = k1 (r_n / f)^2

Compared per camera with what the clicks gave:

* lens: the straightness RMS of the confirmed lines under each lambda, and how far the two
  lens corrections move the clicked floor *after the best homography between them* (a
  homography absorbs the part of a lens difference that cannot change the floor map);
* focal length, tilt (optical axis below horizontal) and roll, against ``out/geometry``;
  they agree within a fixed tolerance or GeoCalib's own 2-sigma, whichever is larger.

Roll and pitch are compared by magnitude only (sign conventions differ).  GeoCalib gives no
uncertainty for k1, so the lens comparison has fixed limits.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from . import device, require_package
from ..distortion import DistortionModel, DivisionModel, straightness_residuals
from ..geometry import as_points

log = logging.getLogger(__name__)

PIP = "git+https://github.com/cvg/GeoCalib#egg=geocalib"
LENS_AGREE_PX, LENS_CLOSE_PX = 1.0, 3.0      # floor shift after the best homography
FOCAL_AGREE = 0.10                           # relative
ANGLE_AGREE_DEG = 3.0


def lambda_from_k1(k1: float, f_px: float, r_norm: float) -> float:
    """GeoCalib's simple_divisional k1 (focal-normalised) -> our lambda (r_n-normalised)."""
    return float(k1) * (float(r_norm) / float(f_px)) ** 2


class GeoCalibRunner:
    """Loads the pretrained model once and calibrates frames with it."""

    def __init__(self, cfg: Dict):
        self.torch = require_package("torch", "torch")
        gc = require_package("geocalib", PIP)
        self.opts = cfg["assist"]["geocalib"]
        self.dev = device(cfg)
        self.model = gc.GeoCalib(weights=self.opts["weights"]).to(self.dev)

    def __call__(self, img_bgr: np.ndarray) -> Dict:
        t = self.torch
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = t.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.dev)
        with t.no_grad():
            r = self.model.calibrate(img, camera_model=self.opts["camera_model"])
        cam, g = r["camera"], r["gravity"]

        def num(x):
            return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, float).reshape(-1)

        roll, pitch = np.degrees(num(g.rp)[:2])
        unc = {k: float(num(v)[0]) for k, v in r.items()
               if k.endswith("_uncertainty") and np.size(num(v))}
        return {"f_px": float(num(cam.f).mean()), "k1": float(num(cam.k1)[0]) if hasattr(cam, "k1") else 0.0,
                "principal_point": num(cam.c)[:2].tolist(), "size": num(cam.size)[:2].tolist(),
                "roll_deg": float(roll), "pitch_deg": float(pitch), "uncertainty": unc,
                "camera_model": self.opts["camera_model"], "weights": self.opts["weights"]}


def _line_rms(model: DistortionModel, lines: Sequence[np.ndarray]) -> Optional[float]:
    if not lines:
        return None
    r = straightness_residuals(model, lines)
    r = r[np.isfinite(r)]
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else None


def _floor_grid(pts: np.ndarray, n: int = 15) -> np.ndarray:
    """The clicked floor points plus a grid inside their convex hull (distorted px)."""
    if len(pts) < 3:
        return pts
    hull = cv2.convexHull(pts.astype(np.float32))
    lo, hi = pts.min(0), pts.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    g = np.c_[gx.ravel(), gy.ravel()]
    inside = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in g])
    return np.vstack([pts, g[inside]])


def lens_floor_shift(ours: DistortionModel, other: DistortionModel, floor_pts) -> Dict:
    """How far the other lens correction moves the clicked floor, raw and after the best homography."""
    P = _floor_grid(as_points(floor_pts))
    a, b = ours.undistort_points(P), other.undistort_points(P)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    a, b = a[ok], b[ok]
    out = {"n_points": int(len(a))}
    if len(a) == 0:
        return out
    out["raw_max_px"] = float(np.linalg.norm(a - b, axis=1).max())
    if len(a) >= 4:
        H, _ = cv2.findHomography(a, b, 0)
        if H is not None:
            q = cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(-1, 2)
            e = np.linalg.norm(q - b, axis=1)
            out.update(after_homography_rms_px=float(np.sqrt(np.mean(e ** 2))),
                       after_homography_max_px=float(e.max()))
    return out


def roll_from_up_vp(up_vp, center) -> Optional[float]:
    """Roll (deg) from the vertical vanishing point: 0 when uprights converge straight below/above."""
    v = np.asarray(up_vp, float) - np.asarray(center, float)
    if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
        return None
    if v[1] < 0:
        v = -v
    return float(np.degrees(np.arctan2(v[0], v[1])))


def compare(est: Dict, ours: DistortionModel, lines: Sequence[np.ndarray], floor_pts,
            geom: Optional[Dict]) -> Dict:
    """Compare one camera's GeoCalib estimate with the click-based lens and camera."""
    lam = lambda_from_k1(est["k1"], est["f_px"], ours.r_norm)
    other = DivisionModel(lam, ours.image_size, ours.center, ours.r_norm)
    our_lam = float(getattr(ours, "lam", 0.0))
    r = {"lambda": {"ours": our_lam, "geocalib": lam},
         "line_rms_px": {"ours": _line_rms(ours, lines), "geocalib": _line_rms(other, lines),
                         "n_lines": len(lines)},
         "floor_shift": lens_floor_shift(ours, other, floor_pts) if len(as_points(floor_pts)) else {},
         "geocalib": est, "flags": []}
    pp_off = float(np.linalg.norm(np.asarray(est["principal_point"]) - ours.center))
    if pp_off > 2:
        r["flags"].append(f"GeoCalib principal point is {pp_off:.0f} px from ours; lambda conversion approximate")
    s = r["floor_shift"].get("after_homography_max_px")
    r["lens_verdict"] = ("no floor clicks" if s is None else "agrees" if s <= LENS_AGREE_PX
                         else "close" if s <= LENS_CLOSE_PX else "disagrees")
    if r["lens_verdict"] == "disagrees":
        a, b = r["line_rms_px"]["ours"], r["line_rms_px"]["geocalib"]
        side = ("" if a is None or b is None else
                f"; the confirmed lines favour {'ours' if a < b else 'GeoCalib'} ({a:.2f} vs {b:.2f} px RMS)")
        r["flags"].append(f"lens: the two corrections differ by up to {s:.1f} px on the clicked floor "
                          f"beyond what a homography absorbs{side}")
    unc = est.get("uncertainty") or {}
    sf = 2 * unc.get("focal_uncertainty", 0.0)                       # px
    sp = 2 * np.degrees(unc.get("pitch_uncertainty", 0.0))           # GeoCalib reports radians
    sr = 2 * np.degrees(unc.get("roll_uncertainty", 0.0))
    if geom:
        f = geom.get("focal_px")
        lo, hi = geom.get("focal_px_5_95") or (None, None)
        if f:
            rel = est["f_px"] / f - 1
            inside = lo is not None and lo <= est["f_px"] <= hi
            r["focal"] = {"ours": f, "ours_5_95": [lo, hi], "geocalib": est["f_px"], "relative": rel,
                          "geocalib_2sigma": sf,
                          "agrees": bool(inside or abs(rel) <= FOCAL_AGREE or abs(est["f_px"] - f) <= sf)}
        t = geom.get("tilt_deg")
        if t is not None:
            d = abs(est["pitch_deg"]) - t
            r["tilt"] = {"ours_deg": t, "geocalib_deg": abs(est["pitch_deg"]), "diff_deg": d,
                         "geocalib_2sigma_deg": sp, "agrees": bool(abs(d) <= max(ANGLE_AGREE_DEG, sp))}
        ro = roll_from_up_vp((geom.get("vanishing_points_px") or {}).get("up", [np.nan, np.nan]), ours.center)
        if ro is not None:
            d = abs(est["roll_deg"]) - abs(ro)
            r["roll"] = {"ours_deg": abs(ro), "geocalib_deg": abs(est["roll_deg"]), "diff_deg": d,
                         "geocalib_2sigma_deg": sr, "agrees": bool(abs(d) <= max(ANGLE_AGREE_DEG, sr))}
        if geom.get("usable") is False:
            r["flags"].append("our camera for this view fails the 3D check (map misfit "
                              f"{geom.get('map_misfit_px', float('nan')):.0f} px); its focal/tilt are unreliable")
        for k in ("focal", "tilt", "roll"):
            if k in r and not r[k]["agrees"]:
                r["flags"].append(f"{k} disagrees")
    return r


def format_check(res: Dict[str, Dict]) -> str:
    def v(x, f="{:.1f}"):
        return "-" if x is None else f.format(x)
    L = ["GeoCalib check (diagnostic only; nothing here feeds the solver)",
         f"  {'camera':13s} {'lambda ours/GC':>16s} {'line RMS px':>13s} {'floor shift px':>15s} "
         f"{'focal px ours/GC':>18s} {'tilt ours/GC':>13s} {'roll ours/GC':>13s}"]
    for c, r in res.items():
        if "error" in r:
            L.append(f"  {c:13s} {r['error']}")
            continue
        fs = r["floor_shift"]
        fo, ti, ro = r.get("focal", {}), r.get("tilt", {}), r.get("roll", {})
        L.append(f"  {c:13s} {r['lambda']['ours']:7.3f}/{r['lambda']['geocalib']:<7.3f}  "
                 f"{v(r['line_rms_px']['ours'], '{:.2f}'):>5s}/{v(r['line_rms_px']['geocalib'], '{:.2f}'):<6s} "
                 f"{v(fs.get('after_homography_max_px')):>6s} ({r['lens_verdict']:9s}) "
                 f"{v(fo.get('ours'), '{:.0f}'):>8s}/{v(fo.get('geocalib'), '{:.0f}'):<8s} "
                 f"{v(ti.get('ours_deg'), '{:.0f}'):>5s}/{v(ti.get('geocalib_deg'), '{:.0f}'):<6s} "
                 f"{v(ro.get('ours_deg'), '{:.1f}'):>5s}/{v(ro.get('geocalib_deg'), '{:.1f}'):<6s}")
        for f in r["flags"]:
            L.append(f"      ! {f}")
    L.append("  floor shift = largest move of the clicked floor between the two lens corrections after the "
             "best homography (<=1 agrees, <=3 close)")
    return "\n".join(L)
