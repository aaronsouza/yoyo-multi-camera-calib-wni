"""Configuration, JSON I/O and file-naming helpers.

All click files live in ``<clicks_dir>``; all results in ``<out_dir>``.
File names are centralised here so every module agrees on them.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - yaml is in requirements
    yaml = None

log = logging.getLogger("groundmap")

DEFAULT_CONFIG: Dict[str, Any] = {
    "frames_dir": "frames",
    "clicks_dir": "clicks",
    "out_dir": "out",
    "cameras": {
        "cash_counter": "cash_counter.png",
        "display_view": "display_view.png",
        "main_entry": "main_entry.png",
    },
    "log_level": "INFO",
    "distortion": {
        "model": "division",        # division | brown | none
        "fit_center": False,        # also fit the distortion centre (needs many lines)
        "loss": "linear",           # least_squares loss for the line fit
        "output_view": "edges",     # undistorted PNG framing: edges | full | crop | <float scale>
        "min_lines": 3,
    },
    "homography": {
        "robust_method": "magsac",  # magsac | ransac | none
        "ransac_thresh_px": 6.0,
        "confidence": 0.999,
        "max_iters": 10000,
        "holdout_fraction": 0.3,
        "min_matches": 4,
        "seed": 0,
        "lm_loss": "linear",
        "click_sigma_px": 1.5,
        "covariance": "first_order",  # first_order | monte_carlo
        "mc_samples": 200,
    },
    "joint": {
        "reference_camera": None,   # null -> most connected camera
        "loss": "huber",
        "huber_scale_px": 2.0,
        "optimize_lambda": False,
        "line_weight": 1.0,
        "refit_with_all_points": True,
        "drop_robust_outliers": True,
        "max_nfev": 3000,
    },
    "metric": {
        "use_tile_grids": True,     # tile grids also constrain rectification
        "multistart": True,
        "refine_cameras": True,     # shapes also refine the camera alignment (joint fit with the matches)
        "equal_squares": True,      # every marked square is one floor tile (same side everywhere)
        "skip_shapes_from": [],     # cameras whose marked shapes are kept on disk but not used
        "real_cameras": False,      # maps must be possible views of real cameras (square pixels, centred)
        "shape_sigma": 0.03,        # weight of the shapes: radians / relative side error
    },
    "scale": {
        "method": "auto",           # auto | length | people | none
        "person_height_m": 1.7,
        "min_people": 10,
    },
    "validate": {
        "loop_threshold_px": 5.0,
        "mc_samples": 50,
        "click_sigma_px": 1.5,
        "heatmap_cells": 60,
        "hull_warn_fraction": 0.5,
        "zncc_warn": 0.3,
        "straightness_warn_px": 1.5,
        "seed": 1,
    },
    "render": {
        "max_size_px": 2000,
        "px_per_unit": None,
        "extent_factor": 0.35,      # how far beyond the control-point bbox to draw
        "feather_px": 25,
    },
    # Step 2: people seen by two cameras at once as extra floor matches (people_pairs.py).
    # Candidates are proposals; only pairs the user accepts in review-people reach the solver.
    "people_fit": {
        "enabled": False,
        "tracks": "tracks.jsonl", "identities": "identities.json",
        "video_cut_s": {},          # seconds cut from each video's start in tracks.jsonl (check-up finds them)
        "tick_shift": {},           # extra per-camera tick correction (0.1 s units)
        "foot_sigma_px": 8.0,       # foot-point noise; clicks weigh (foot_sigma / click_sigma)^2 more
        "min_conf": 0.5, "min_aspect": 1.8, "min_height_px": 60, "border_margin_px": 5,
        "min_common_ticks": 10, "max_gap": 1.0, "max_speed": 1.5, "spacing": 0.75, "max_per_pair": 8,
    },
    "proposals_dir": "proposals",
    # Optional model assistants: all OFF by default; they only write proposals that
    # the user must accept one by one in the clicker.
    "assist": {
        "device": "auto",           # auto -> cuda if available, else cpu
        "lines": {"enabled": False, "min_segment_px": 25, "max_gap_px": 20, "max_turn_deg": 8,
                  "min_length_px": 150, "sample_step_px": 40, "max_proposals": 30},
        "matching": {"enabled": False, "method": "sift", "ratio": 0.8, "verify_thresh_px": 10.0,
                     "max_proposals": 40, "require_floor_mask": True},
        "floor": {"enabled": False, "model": "nvidia/segformer-b2-finetuned-ade-512-512",
                  "classes": ["floor", "rug", "carpet"], "threshold": 0.5},
        "people": {"enabled": False, "model": "yolo11n-pose.pt", "min_conf": 0.5, "kpt_conf": 0.5,
                   "min_aspect": 1.6, "border_margin_px": 5, "footage": {}, "frame_step": 15,
                   "min_frame_gap": 50, "max_frames": 2000, "max_per_camera": 40},
        # VGGT is scored against the clicks; it may guide the solver only if it passes (vggt-score)
        "vggt": {"enabled": False, "file": "vggt/vggt_raw.npz",
                 "check_points": "diagnostics/check_points.json"},
        "depth": {"enabled": False, "model": "depth-anything/Depth-Anything-V2-Small-hf"},
        # GeoCalib single-image calibration: a check against the click-based lens and cameras only
        "geocalib": {"enabled": False, "weights": "distorted", "camera_model": "simple_divisional"},
        # "up" direction of every camera from standing people in the footage: a check only
        "people_up": {"enabled": False, "model": "yolo11s-pose.pt", "step_s": 1.0, "min_conf": 0.5,
                      "kpt_conf": 0.5, "max_knee_bend_deg": 20, "max_torso_bend_deg": 12,
                      "min_len_px": 80, "border_margin_px": 5, "cell_px": 40.0},
    },
}


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``upd`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "cameras":
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Optional[str | os.PathLike] = None,
                overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load a YAML config, merge it over :data:`DEFAULT_CONFIG`.

    Relative directories are resolved against the config file's folder so the
    tool can be run from anywhere.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    root = Path.cwd()
    if path is not None and Path(path).exists():
        if yaml is None:
            raise RuntimeError("PyYAML is required to read the config file")
        with open(path, "r", encoding="utf-8") as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
        root = Path(path).resolve().parent
    elif path is not None:
        log.warning("config %s not found, using defaults", path)
    if overrides:
        cfg = deep_update(cfg, overrides)
    for key in ("frames_dir", "clicks_dir", "out_dir", "proposals_dir"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else (root / p))
    for key in ("tracks", "identities"):
        p = Path(cfg["people_fit"][key])
        cfg["people_fit"][key] = str(p if p.is_absolute() else root / p)
    foot = cfg["assist"]["people"].get("footage") or {}
    cfg["assist"]["people"]["footage"] = {c: str(p if Path(p).is_absolute() else root / p)
                                          for c, p in foot.items()}
    return cfg


def setup_logging(level: str = "INFO", logfile: Optional[str] = None) -> None:
    """Configure root logging to console (and optionally a file)."""
    handlers = [logging.StreamHandler()]
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, mode="a", encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, str(level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        handlers=handlers, force=True)


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------
def _to_jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_json(path: str | os.PathLike, data: Any) -> None:
    """Write ``data`` as pretty JSON, converting numpy types; creates parent dirs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(data), fh, indent=2)


def load_json(path: str | os.PathLike, default: Any = None) -> Any:
    """Read JSON, returning ``default`` if the file does not exist."""
    if not Path(path).exists():
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# File naming
# --------------------------------------------------------------------------
def pair_key(a: str, b: str) -> Tuple[str, str]:
    """Canonical (sorted) key for a camera pair."""
    return (a, b) if a <= b else (b, a)


class Paths:
    """All input/output file locations for a project configuration."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.frames = Path(cfg["frames_dir"])
        self.clicks = Path(cfg["clicks_dir"])
        self.out = Path(cfg["out_dir"])

    # inputs ---------------------------------------------------------------
    def frame(self, cam: str) -> Path:
        return self.frames / self.cfg["cameras"][cam]

    def lines(self, cam: str) -> Path:
        return self.clicks / f"lines_{cam}.json"

    def pairs(self, a: str, b: str) -> Path:
        a, b = pair_key(a, b)
        return self.clicks / f"pairs_{a}__{b}.json"

    def metric(self, cam: str) -> Path:
        return self.clicks / f"metric_{cam}.json"

    def people(self, cam: str) -> Path:
        return self.clicks / f"people_{cam}.json"

    def tiles(self, cam: str) -> Path:
        return self.clicks / f"tiles_{cam}.json"

    def walls(self, cam: str) -> Path:
        return self.clicks / f"walls_{cam}.json"

    def mask(self, cam: str) -> Path:
        return self.clicks / f"mask_{cam}.json"

    # outputs --------------------------------------------------------------
    def distortion(self, cam: str) -> Path:
        return self.out / "distortion" / f"{cam}.json"

    def undistorted(self, cam: str) -> Path:
        return self.out / "undistorted" / f"{cam}.png"

    @property
    def pairs_result(self) -> Path:
        return self.out / "pairs.json"

    @property
    def joint(self) -> Path:
        return self.out / "joint.json"

    @property
    def rectify(self) -> Path:
        return self.out / "rectify.json"

    @property
    def scale(self) -> Path:
        return self.out / "scale.json"

    @property
    def maps(self) -> Path:
        return self.out / "maps.json"

    def h_npy(self, cam: str, direction: str) -> Path:
        return self.out / "H" / f"{cam}_{direction}.npy"

    @property
    def mc_maps(self) -> Path:
        return self.out / "mc_maps.npz"

    @property
    def report_dir(self) -> Path:
        return self.out / "report"

    @property
    def log(self) -> Path:
        return self.out / "groundmap.log"
