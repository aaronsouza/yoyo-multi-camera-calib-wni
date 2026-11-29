"""OPTIONAL check of every camera's vertical direction from standing people.  Never feeds the solver.

A standing person is close to a vertical stick (Truong et al., Sensors 2019): the line from the
shoulder midpoint (neck) to the ankle midpoint, after lens correction, points at the camera's
vertical vanishing point.  A pretrained pose model (ultralytics YOLO-pose, COCO keypoints) finds
those points in the camera's footage; many people at many places give an "up" direction that is
independent of every click.  It is compared with

* the camera made from the current floor map (``geometry3d.camera_from_map``),
* the real-camera fit of step 0 (``camera3d``, floor clicks and shapes only),
* GeoCalib, if ``check-geocalib`` has been run.

Kept: confident keypoints on both shoulders, hips, knees and ankles, straight legs, an upright
torso in line with the legs, box clear of the frame border, stick at least ``min_len_px`` long.
People standing still would be counted many times, so sticks are binned by foot position and
every bin counts once.  Roll and tilt are in GeoCalib's convention (``camera3d.tilt_roll_deg``).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import device, require_package
from .. import camera3d as c3

log = logging.getLogger(__name__)

SH, HIP, KNEE, ANK = (5, 6), (11, 12), (13, 14), (15, 16)


def _angle(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))


def stick(box, k, kc, size, o: Dict) -> Optional[List[float]]:
    """[top_x, top_y, bottom_x, bottom_y] (distorted px) of one standing person, or None."""
    w, h = size
    m = o.get("border_margin_px", 5)
    if box[0] < m or box[1] < m or box[2] > w - m or box[3] > h - m:
        return None
    idx = SH + HIP + KNEE + ANK
    if min(kc[i] for i in idx) < o.get("kpt_conf", 0.5):
        return None
    for s in range(2):                                   # straight legs
        if 180 - _angle(k[HIP[s]] - k[KNEE[s]], k[ANK[s]] - k[KNEE[s]]) > o.get("max_knee_bend_deg", 20):
            return None
    top, hip, bot = k[list(SH)].mean(0), k[list(HIP)].mean(0), k[list(ANK)].mean(0)
    if _angle(hip - top, bot - hip) > o.get("max_torso_bend_deg", 12):
        return None
    if np.linalg.norm(bot - top) < o.get("min_len_px", 80):
        return None
    return [float(v) for v in (*top, *bot)]


def collect(video: str, o: Dict, dev: str) -> Dict:
    """Run the pose model on every ``step_s`` seconds of footage; return the kept sticks."""
    ul = require_package("ultralytics", "ultralytics")
    model = ul.YOLO(o.get("model", "yolo11s-pose.pt"))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(o.get("step_s", 1.0) * fps)))
    out, seen = [], 0
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            break
        r = model(fr, verbose=False, conf=o.get("min_conf", 0.5), device=dev)[0]
        if r.keypoints is None or r.keypoints.conf is None or len(r.boxes) == 0:
            continue
        size = (fr.shape[1], fr.shape[0])
        for b, k, kc in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.xy.cpu().numpy(),
                            r.keypoints.conf.cpu().numpy()):
            seen += 1
            s = stick(b, k, kc, size, o)
            if s is not None:
                out.append(s + [i / fps])
    cap.release()
    return {"video": str(video), "step_s": step / fps, "people_seen": seen, "sticks": out}


def bin_weights(bottoms: np.ndarray, cell_px: float) -> np.ndarray:
    """1 / (sticks in the same foot cell): a person standing still counts once."""
    keys = [tuple(k) for k in np.floor(bottoms / cell_px).astype(int)]
    cnt: Dict = {}
    for k in keys:
        cnt[k] = cnt.get(k, 0) + 1
    return np.array([1.0 / cnt[k] for k in keys])


def stick_errors_deg(top: np.ndarray, bot: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """Image angle between every stick and the direction from its middle to the vanishing point."""
    d = top - bot
    m = (top + bot) / 2
    w = vp[:2] - vp[2] * m
    s = (d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]) / (np.linalg.norm(d, axis=1) * np.linalg.norm(w, axis=1) + 1e-300)
    return np.degrees(np.arcsin(np.clip(np.abs(s), 0, 1)))


def fit_up(top: np.ndarray, bot: np.ndarray, wts: np.ndarray, f: float, c, rp0) -> np.ndarray:
    """(roll, pitch) in radians whose vanishing point  K up(roll, pitch)  the sticks point at best."""
    K = c3.K_of(f, c)
    d = top - bot
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    m = (top + bot) / 2
    sw = np.sqrt(wts)

    def fun(p):
        v = K @ c3.geocalib_up(*p)
        w = v[:2] - v[2] * m
        w = w / np.linalg.norm(w, axis=1, keepdims=True)
        return sw * (d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0])

    return least_squares(fun, np.asarray(rp0, float), loss="soft_l1", f_scale=np.sin(np.radians(3))).x


def analyse(sticks: List[List[float]], model, sources: Dict[str, Dict], f_ref: float,
            cell_px: float = 40.0, n_boot: int = 200, seed: int = 0) -> Dict:
    """Fit "up" from the sticks (with the reference focal length) and compare it with every source.

    ``sources``: name -> camera dict (f, R, up, c) as in camera3d.
    """
    S = np.asarray(sticks, float).reshape(-1, 5)
    out: Dict = {"n_sticks": int(len(S))}
    if len(S) < 10:
        out["error"] = f"only {len(S)} standing people found; need >= 10"
        return out
    top = model.undistort_points(S[:, :2])
    bot = model.undistort_points(S[:, 2:4])
    ok = np.isfinite(top).all(1) & np.isfinite(bot).all(1)
    top, bot, S = top[ok], bot[ok], S[ok]
    w = bin_weights(S[:, 2:4], cell_px)
    out["n_places"] = float(w.sum())
    c = np.asarray(model.center, float)
    ref = next(iter(sources.values()))
    rp0 = c3.rp_of_up(ref["R"] @ ref["up"])
    rp = fit_up(top, bot, w, f_ref, c, rp0)
    rng = np.random.default_rng(seed)
    cells = np.unique(np.floor(S[:, 2:4] / cell_px).astype(int), axis=0, return_inverse=True)[1].ravel()
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, cells.max() + 1, cells.max() + 1)
        idx = np.concatenate([np.nonzero(cells == k)[0] for k in pick])
        boot.append(fit_up(top[idx], bot[idx], w[idx], f_ref, c, rp))
    boot = np.degrees(np.array(boot))
    K = c3.K_of(f_ref, c)
    e_people = stick_errors_deg(top, bot, K @ c3.geocalib_up(*rp))
    out["people"] = {"roll_deg": float(np.degrees(rp[0])), "tilt_deg": float(-np.degrees(rp[1])),
                     "roll_sd_deg": float(boot[:, 0].std()), "tilt_sd_deg": float(boot[:, 1].std()),
                     "focal_used_px": f_ref, "stick_error_median_deg": float(np.median(e_people))}
    out["sources"] = {}
    for name, cam in sources.items():
        t, r = c3.tilt_roll_deg(cam)
        e = stick_errors_deg(top, bot, c3.up_vp(cam))
        out["sources"][name] = {"roll_deg": r, "tilt_deg": t, "focal_px": cam["f"],
                                "d_roll_deg": r - out["people"]["roll_deg"],
                                "d_tilt_deg": t - out["people"]["tilt_deg"],
                                "stick_error_median_deg": float(np.median(e))}
    return out


def format_check(res: Dict[str, Dict]) -> str:
    L = ["'Up' check from standing people (diagnostic only; nothing here feeds the solver)",
         "  roll / tilt in degrees; people = fitted from neck-to-ankle sticks (+- bootstrap 1 sd);",
         "  stick err = median angle between the sticks and that camera's vertical direction"]
    for c, r in res.items():
        if "error" in r:
            L.append(f"  {c}: {r['error']}")
            continue
        p = r["people"]
        L.append(f"  {c}: {r['n_sticks']} sticks at {r['n_places']:.0f} places | people roll "
                 f"{p['roll_deg']:.1f}+-{p['roll_sd_deg']:.1f}, tilt {p['tilt_deg']:.1f}+-{p['tilt_sd_deg']:.1f} "
                 f"(f {p['focal_used_px']:.0f} px), stick err {p['stick_error_median_deg']:.1f}")
        for n, s in r["sources"].items():
            L.append(f"      {n:16s} roll {s['roll_deg']:6.1f} ({s['d_roll_deg']:+.1f})  tilt {s['tilt_deg']:5.1f} "
                     f"({s['d_tilt_deg']:+.1f})  f {s['focal_px']:5.0f}  stick err {s['stick_error_median_deg']:.1f}")
    return "\n".join(L)


def cached_sticks(cfg: Dict, cam: str, video: str, cache: Path) -> Dict:
    """Pose sticks for one camera, re-used while the video and settings are unchanged."""
    from ..io_utils import load_json, save_json
    o = cfg["assist"]["people_up"]
    key = {"video": str(video), "size": Path(video).stat().st_size,
           **{k: o.get(k) for k in ("model", "step_s", "min_conf", "kpt_conf", "max_knee_bend_deg",
                                    "max_torso_bend_deg", "min_len_px", "border_margin_px")}}
    d = load_json(cache)
    if d and d.get("key") == key:
        return d
    log.info("%s: running the pose model on %s", cam, video)
    d = dict(collect(video, o, device(cfg)), key=key)
    save_json(cache, d)
    return d
