"""Head/foot proposals for the human-height scale (ultralytics YOLO pose).

Runs a pretrained pose model on the still frame and, if configured, on the
camera's footage (``assist.people.footage: {camera: path}``).  A person is
proposed only if

* detection confidence >= ``min_conf`` and head + both ankle keypoints have
  confidence >= ``kpt_conf``,
* the box does not touch the frame border (fully visible),
* the box is clearly taller than wide (standing, not sitting/bending).

Head = top of the box above the mean head-keypoint x; foot = bottom of the box
below the mean ankle x (the floor point between the feet).  These are *model*
estimates - noisier than careful manual clicks - and are tagged
``source: yolo-pose``; each must be accepted in the clicker, which shows the
footage frame it came from.  Detections at least ``min_frame_gap`` frames apart
reduce counting the same person many times, but the user should still reject
repeats.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import cv2
import numpy as np

from . import device, require_package

log = logging.getLogger(__name__)

HEAD = [0, 1, 2, 3, 4]       # COCO: nose, eyes, ears
ANKLES = [15, 16]


def frames_from(still: np.ndarray, footage: str | None, step: int, max_frames: int
                ) -> Iterator[Tuple[int, np.ndarray]]:
    """The still frame (index -1) followed by every ``step``-th footage frame."""
    yield -1, still
    if not footage:
        return
    cap = cv2.VideoCapture(str(footage))
    if not cap.isOpened():
        log.warning("cannot open footage %s", footage)
        return
    i = n = 0
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, fr
            n += 1
        i += 1
    cap.release()


def person_points(box, kxy, kconf, size, pc: Dict):
    """(head, foot, score) for one detection, or None if it fails the filters."""
    x1, y1, x2, y2 = box
    w, h = size
    m = pc.get("border_margin_px", 5)
    if x1 < m or y1 < m or x2 > w - m or y2 > h - m:
        return None
    if (y2 - y1) < pc.get("min_aspect", 1.6) * (x2 - x1):
        return None
    kc = pc.get("kpt_conf", 0.5)
    hv = [i for i in HEAD if kconf[i] >= kc]
    if len(hv) < 2 or any(kconf[i] < kc for i in ANKLES):
        return None
    head = [float(np.mean(kxy[hv, 0])), float(y1)]
    foot = [float(np.mean(kxy[ANKLES, 0])), float(y2)]
    return head, foot, float(min(kconf[hv].min(), kconf[ANKLES].min()))


def propose_people(cam: str, still: np.ndarray, cfg: Dict, frames_dir: Path) -> List[Dict]:
    """Head/foot proposals for one camera (people-mode items)."""
    pc = cfg["assist"]["people"]
    ul = require_package("ultralytics", "ultralytics")
    model = ul.YOLO(pc.get("model", "yolo11n-pose.pt"))
    dev = device(cfg)
    footage = (pc.get("footage") or {}).get(cam)
    out: List[Dict] = []
    last_kept = -10 ** 9
    frames_dir.mkdir(parents=True, exist_ok=True)
    size = (still.shape[1], still.shape[0])
    for idx, fr in frames_from(still, footage, pc.get("frame_step", 15), pc.get("max_frames", 2000)):
        if idx >= 0 and idx - last_kept < pc.get("min_frame_gap", 50):
            continue
        res = model(fr, verbose=False, conf=pc.get("min_conf", 0.5), device=dev)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kcf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
        if kcf is None:
            continue
        added = 0
        for b, c, k, kc in zip(boxes, conf, kxy, kcf):
            pp = person_points(b, k, kc, size, pc)
            if pp is None:
                continue
            head, foot, s = pp
            item = {"head": head, "foot": foot, "source": "yolo-pose", "score": float(c * s),
                    "frame_index": int(idx), "confidence": "model (lower than manual)"}
            if idx >= 0:
                fp = frames_dir / f"{cam}_{idx:07d}.png"
                if not fp.exists():
                    cv2.imwrite(str(fp), fr)
                item["frame_path"] = str(fp)
            out.append(item)
            added += 1
        if added and idx >= 0:
            last_kept = idx
        if len(out) >= pc.get("max_per_camera", 40):
            break
    log.info("%s: %d person proposals", cam, len(out))
    return out
