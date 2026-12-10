"""New project from N videos: one representative frame per camera, config, LSD line proposals.

Representative frame = per-pixel MEDIAN of frames sampled evenly through the video (default 31).
Moving people disappear; the fixed scene (floor, walls, furniture) stays sharp.  ``--time``
takes one real frame at that moment instead.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from core.assist.lines import propose_lines
from core.clicker import proposal_file
from core.io_utils import load_config, save_json

log = logging.getLogger("crosscam_multiple")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def list_videos(folder: str | Path) -> List[Path]:
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"video folder not found: {p}")
    return sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT and not f.name.startswith("."))


def safe_name(s: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in s.strip())
    return out.strip("_") or "cam"


def video_info(path: str | Path) -> Dict:
    c = cv2.VideoCapture(str(path))
    try:
        fps = float(c.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {"fps": fps, "frames": n, "width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), "ok": c.isOpened() and n > 0}
    finally:
        c.release()


def median_frame(path: str | Path, samples: int = 31, margin: float = 0.05) -> tuple[np.ndarray, List[int]]:
    """Per-pixel median of ``samples`` frames spread over the video (first/last ``margin`` skipped)."""
    info = video_info(path)
    if not info["ok"]:
        raise ValueError(f"cannot read video {path}")
    n = info["frames"]
    lo, hi = int(margin * n), max(int((1 - margin) * n) - 1, 0)
    idx = sorted({int(round(i)) for i in np.linspace(lo, max(hi, lo), max(1, samples))})
    c = cv2.VideoCapture(str(path))
    frames, used = [], []
    try:
        for i in idx:
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = c.read()
            if ok and im is not None:
                frames.append(im)
                used.append(i)
    finally:
        c.release()
    if not frames:
        raise ValueError(f"no frame could be read from {path}")
    if len(frames) % 2 == 0 and len(frames) > 1:     # odd count -> the median is a real pixel value
        frames, used = frames[:-1], used[:-1]
    return np.median(np.stack(frames), axis=0).astype(np.uint8), used


def empty_frame(path: str | Path, samples: int = 61, margin: float = 0.05) -> tuple[np.ndarray, int, float]:
    """The real sampled frame closest to the median background, i.e. the one with the fewest people.

    Returns (frame, frame index, % of pixels differing from the background by > 30 grey levels)."""
    info = video_info(path)
    if not info["ok"]:
        raise ValueError(f"cannot read video {path}")
    n = info["frames"]
    lo, hi = int(margin * n), max(int((1 - margin) * n) - 1, 0)
    idx = sorted({int(round(i)) for i in np.linspace(lo, max(hi, lo), max(1, samples))})
    c = cv2.VideoCapture(str(path))
    frames, used = [], []
    try:
        for i in idx:
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = c.read()
            if ok and im is not None:
                frames.append(im)
                used.append(i)
    finally:
        c.release()
    if not frames:
        raise ValueError(f"no frame could be read from {path}")
    small = [cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA).astype(np.int16)
             for f in frames]
    bg = np.median(np.stack(small), axis=0)
    fg = [float((np.abs(s - bg).max(axis=2) > 30).mean() * 100) for s in small]
    k = int(np.argmin(fg))
    return frames[k], used[k], fg[k]


def frame_at(path: str | Path, t_s: float) -> tuple[np.ndarray, int]:
    info = video_info(path)
    i = int(np.clip(round(t_s * info["fps"]), 0, max(info["frames"] - 1, 0)))
    c = cv2.VideoCapture(str(path))
    try:
        c.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = c.read()
    finally:
        c.release()
    if not ok:
        raise ValueError(f"cannot read frame {i} of {path}")
    return im, i


def create_project(name: str, videos: Dict[str, str], root: Path, time_s: Optional[float] = None,
                   samples: int = 31, lsd: bool = True, empty: bool = False) -> Path:
    """projects/<name>/ with frames/<camera>.png, frames/source.json, config.yaml and LSD proposals."""
    proj = Path(root) / safe_name(name)
    if (proj / "config.yaml").exists():
        raise FileExistsError(f"project {proj} already exists; pick another name")
    if len(videos) < 2:
        raise ValueError("need at least two cameras")
    (proj / "frames").mkdir(parents=True, exist_ok=True)
    src = {}
    for cam, v in videos.items():
        if empty:
            im, i, fg = empty_frame(v, samples)
            src[cam] = {"video": Path(v).as_posix(), "method": "emptiest real frame", "frame": i,
                        "foreground_pct": round(fg, 2)}
        elif time_s is None:
            im, used = median_frame(v, samples)
            src[cam] = {"video": Path(v).as_posix(), "method": "median", "frames": used}
        else:
            im, i = frame_at(v, time_s)
            src[cam] = {"video": Path(v).as_posix(), "method": "single frame", "frame": i, "time_s": time_s}
        cv2.imwrite(str(proj / "frames" / f"{cam}.png"), im)
        log.info("%s: frame saved (%s)", cam, src[cam]["method"])
    save_json(proj / "frames" / "source.json", src)
    q = json.dumps                                        # JSON strings are valid YAML scalars
    lines = ["# crosscam_multiple project (frames/source.json: which video / frames every still came from)",
             "frames_dir: frames", "clicks_dir: clicks", "proposals_dir: proposals", "out_dir: out", "",
             "cameras:"] + [f"  {cam}: {q(cam + '.png')}" for cam in videos] + [
             "", "assist:", "  lines: {enabled: true}     # LSD proposals, reviewed in the clicker", "",
             "crosscam:", "  heldout_thresh_px: 3.75      # held-out reprojection RMS above this = inconsistent"]
    (proj / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if lsd:
        cfg = load_config(str(proj / "config.yaml"))
        for cam in videos:
            write_lsd(cfg, cam)
    return proj / "config.yaml"


def write_lsd(cfg, cam: str) -> int:
    """LSD proposals for one camera, in the clicker's proposal file (same format as `propose-lines`)."""
    from core.io_utils import Paths
    img = cv2.imread(str(Paths(cfg).frame(cam)), cv2.IMREAD_COLOR)
    props = propose_lines(img, cfg["assist"]["lines"])
    save_json(proposal_file(cfg, "lines", [cam]),
              {"mode": "lines", "cameras": [cam], "proposals": props,
               "note": "model proposals - NOT used until accepted in the clicker"})
    log.info("%s: %d LSD line proposals", cam, len(props))
    return len(props)
