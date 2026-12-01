"""Project access for the demo app: frames, click files, proposals, calibration outputs.

Everything goes through the existing code so the files stay byte-for-byte in the clicker's
format: ``groundmap.clicker.ClickSession`` (to_json / load_json / proposal review),
``click_file`` / ``proposal_file`` names, ``io_utils.save_json``.  Projection uses the existing
``scripts/point_test.py`` (``pair_homography``, ``predict``, ``check``) on top of
``groundmap.mapping.GroundMapper``.  No calibration logic lives here.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from groundmap.clicker import ClickSession, click_file, proposal_file, refine_subpixel  # noqa: E402
from groundmap.io_utils import Paths, load_config, load_json, pair_key, save_json  # noqa: E402


# --------------------------------------------------------------------------- project
def _has_frames(cfg_path: Path) -> bool:
    try:
        cfg = load_config(str(cfg_path))
        return any(Paths(cfg).frame(c).exists() for c in cfg["cameras"])
    except Exception:  # noqa: BLE001
        return False


def find_configs() -> List[str]:
    """Openable projects (config + at least one frame): the main one and any under results/."""
    cands = ([ROOT / "config.yaml"] if (ROOT / "config.yaml").exists() else []) + \
        sorted(ROOT.glob("results/*/config.yaml"))
    return [p.relative_to(ROOT).as_posix() for p in cands if _has_frames(p)]


def can_browse() -> bool:
    """A native folder dialog is possible only where the app runs on a desktop (not on a server)."""
    import os
    if os.environ.get("GROUNDMAP_SERVER"):                # force server behaviour (testing / hosting)
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return importlib.util.find_spec("tkinter") is not None


# --------------------------------------------------------------------------- uploads / project zips
def save_uploads(folder: Path, files: Sequence[Tuple[str, bytes]]) -> List[Path]:
    """Mirror the uploaded files into ``folder`` (files no longer uploaded are removed)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keep = set()
    for name, data in files:
        f = folder / Path(name).name                      # never a path from the client
        keep.add(f.name)
        if not f.exists() or f.stat().st_size != len(data):
            f.write_bytes(bytes(data))
    for f in folder.iterdir():
        if f.is_file() and f.name not in keep:
            f.unlink()
    return sorted(folder / n for n in keep)


def export_project_zip(config: str) -> bytes:
    """The whole project folder (config, frames, clicks, proposals, out) as a .zip."""
    import io
    import zipfile
    proj = (ROOT / config).parent if not Path(config).is_absolute() else Path(config).parent
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(proj.rglob("*")):
            if f.is_file():
                z.write(f, Path(proj.name) / f.relative_to(proj))
    return buf.getvalue()


def import_project_zip(data: bytes, name: str, root: Optional[Path] = None) -> Path:
    """Unpack a project .zip (from export_project_zip) into results/<name>/; returns its config path."""
    import io
    import zipfile
    root = Path(root) if root is not None else ROOT / "results"
    proj = root / safe_name(name)
    if (proj / "config.yaml").exists():
        raise FileExistsError(f"project {proj} already exists; pick another name")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        cfgs = [n for n in names if Path(n).name == "config.yaml"]
        if not cfgs:
            raise ValueError("no config.yaml in this zip")
        top = str(Path(min(cfgs, key=len)).parent).replace("\\", "/")
        top = "" if top == "." else top + "/"
        proj.mkdir(parents=True, exist_ok=True)
        base = proj.resolve()
        for n in names:
            if not n.startswith(top):
                continue
            dst = (proj / n[len(top):]).resolve()
            if base not in dst.parents:                   # blocks ../ and absolute paths in the zip
                raise ValueError(f"unsafe path in zip: {n}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(n))
    if not (proj / "config.yaml").exists():
        raise ValueError("the zip has no project at its top level")
    return proj / "config.yaml"


def open_project(config: str) -> Dict:
    p = Path(config)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(p)
    return load_config(str(p))


def cameras(cfg) -> List[str]:
    return sorted(cfg["cameras"])


def frame_path(cfg, cam) -> Path:
    return Paths(cfg).frame(cam)


def read_frame(path: str) -> np.ndarray:
    """RGB frame (H, W, 3)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def snap(gray: np.ndarray, pt: Sequence[float]) -> Tuple[List[float], bool]:
    """The clicker's own sub-pixel corner refinement."""
    return refine_subpixel(gray, [float(pt[0]), float(pt[1])])


# --------------------------------------------------------------------------- new project from videos
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


_PICK = """
import sys, tkinter as tk
from tkinter import filedialog
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
p = filedialog.askdirectory(title=sys.argv[2], initialdir=sys.argv[1] or None, parent=r, mustexist=True)
r.destroy()
print(p or "", end="")
"""


def pick_folder(initial: str = "", title: str = "Choose a folder") -> Optional[str]:
    """Native folder dialog on the machine running the app (separate process: tkinter is not
    thread-safe inside the web server).  None if cancelled or no display is available."""
    import subprocess
    start = initial if initial and Path(initial).is_dir() else ""
    try:
        r = subprocess.run([sys.executable, "-c", _PICK, start, title], capture_output=True, text=True,
                           timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    p = r.stdout.strip()
    return str(Path(p)) if p else None


def list_videos(folder: str) -> List[Path]:
    p = Path(folder)
    if not p.is_dir():
        return []
    return sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT and not f.name.startswith("."))


def video_info(path: str) -> Dict:
    c = cv2.VideoCapture(str(path))
    try:
        fps = c.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {"fps": float(fps), "frames": n, "width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), "ok": c.isOpened() and fps > 0 and n > 0,
                "duration_s": n / fps if fps else 0.0}
    finally:
        c.release()


def read_video_frame(path: str, index: int) -> np.ndarray:
    """Frame ``index`` of a video as RGB (raises if it cannot be read)."""
    c = cv2.VideoCapture(str(path))
    try:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, im = c.read()
    finally:
        c.release()
    if not ok or im is None:
        raise ValueError(f"cannot read frame {index} of {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def safe_name(s: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in s.strip())
    return out.strip("_") or "cam"


def free_project_name(base: str, root: Optional[Path] = None) -> str:
    """``base`` (made safe) or ``base_2``, ``base_3`` ... whichever has no project yet."""
    root = Path(root) if root is not None else ROOT / "results"
    b = safe_name(base)
    n, k = b, 2
    while (root / n / "config.yaml").exists():
        n, k = f"{b}_{k}", k + 1
    return n


def frame_index(info: Dict, t_s: float, offset_s: float = 0.0) -> int:
    """Frame shown at common time ``t_s`` in a video whose content starts ``offset_s`` later."""
    i = int(round((t_s + offset_s) * info["fps"]))
    return int(np.clip(i, 0, max(info["frames"] - 1, 0)))


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_images(folder: str) -> List[Path]:
    p = Path(folder)
    if not p.is_dir():
        return []
    return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT and not f.name.startswith("."))


def image_info(path: str) -> Dict:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return {"ok": False, "width": 0, "height": 0}
    return {"ok": True, "width": int(im.shape[1]), "height": int(im.shape[0])}


def _new_project_dir(name: str, n_cams: int, root: Optional[Path]) -> Path:
    root = Path(root) if root is not None else ROOT / "results"
    proj = root / safe_name(name)
    if (proj / "config.yaml").exists():
        raise FileExistsError(f"project {proj} already exists; pick another name")
    if n_cams < 2:
        raise ValueError("need at least two cameras")
    (proj / "frames").mkdir(parents=True, exist_ok=True)
    return proj


def _finish_project(proj: Path, frames: Dict[str, str], src: Dict, note: str,
                    footage: Optional[Dict[str, str]], lsd: bool) -> Path:
    """Write frames/source.json and config.yaml (same layout for both kinds of input), run LSD."""
    save_json(proj / "frames" / "source.json", src)
    q = json.dumps                                         # JSON strings are valid YAML scalars
    lines = [f"# Created by the demo app {note} (frames/source.json: where every still came from).",
             "frames_dir: frames", "clicks_dir: clicks", "proposals_dir: proposals", "out_dir: out", "",
             "cameras:"] + [f"  {cam}: {q(f)}" for cam, f in frames.items()] + [
             "", "metric:", "  skip_shapes_from: []", "  use_tile_grids: false", "",
             "assist:", "  lines: {enabled: true}    # LSD proposals; each is accepted or rejected in tab 1"]
    if footage:
        lines += ["  people:", "    footage:"] + [f"      {cam}: {q(Path(v).as_posix())}" for cam, v in footage.items()]
    (proj / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if lsd:
        cfg = load_config(str(proj / "config.yaml"))
        for cam in frames:
            run_lsd(cfg, cam)
    return proj / "config.yaml"


def create_project(name: str, videos: Dict[str, str], indices: Dict[str, int],
                   root: Optional[Path] = None, lsd: bool = True) -> Path:
    """New project from videos: one still per camera at the chosen frame, config, LSD proposals.

    ``videos``: camera id -> video path; ``indices``: camera id -> frame index.
    Refuses to touch an existing project.  Returns the config path.
    """
    proj = _new_project_dir(name, len(videos), root)
    src, frames = {}, {}
    for cam, v in videos.items():
        rgb = read_video_frame(v, indices[cam])
        if not cv2.imwrite(str(proj / "frames" / f"{cam}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"cannot write the frame of {cam}")
        info = video_info(v)
        frames[cam] = f"{cam}.png"
        src[cam] = {"video": Path(v).as_posix(), "frame": int(indices[cam]),
                    "time_s": indices[cam] / info["fps"] if info["fps"] else None}
    return _finish_project(proj, frames, src, "from videos", videos, lsd)


def create_project_from_images(name: str, images: Dict[str, str], root: Optional[Path] = None,
                               lsd: bool = True) -> Path:
    """New project from existing stills (one image per camera), copied unchanged into frames/."""
    import shutil
    proj = _new_project_dir(name, len(images), root)
    src, frames = {}, {}
    for cam, p in images.items():
        if not image_info(p)["ok"]:
            raise ValueError(f"cannot read image {p}")
        f = f"{cam}{Path(p).suffix.lower()}"
        shutil.copy2(p, proj / "frames" / f)
        frames[cam] = f
        src[cam] = {"image": Path(p).as_posix()}
    return _finish_project(proj, frames, src, "from frames", None, lsd)


# --------------------------------------------------------------------------- click sessions
def _with_proposals(cfg, s: ClickSession) -> ClickSession:
    props = (load_json(proposal_file(cfg, s.mode, s.cams)) or {}).get("proposals", [])
    if props:
        s.load_proposals(props)
    return s


def lines_session(cfg, cam: str, size: Tuple[int, int]) -> ClickSession:
    s = ClickSession("lines", [cam], [tuple(size)])
    s.load_json(load_json(click_file(Paths(cfg), "lines", [cam])))
    return _with_proposals(cfg, s)


def pair_session(cfg, a: str, b: str, sizes: Dict[str, Tuple[int, int]]) -> ClickSession:
    """Pair session in the canonical (sorted) camera order used by the file name and the solver."""
    x, y = pair_key(a, b)
    s = ClickSession("pairs", [x, y], [tuple(sizes[x]), tuple(sizes[y])])
    d = load_json(click_file(Paths(cfg), "pairs", [x, y]))
    if d and list(d.get("cameras", [x, y])) != [x, y]:     # stored in the other order: swap sides
        d = dict(d, matches=[dict(m, a=m["b"], b=m["a"]) for m in d.get("matches", [])])
    s.load_json(d)
    return _with_proposals(cfg, s)


def save_session(cfg, s: ClickSession) -> Path:
    """Write the click file (and the remaining / rejected proposals), as run_clicker does."""
    path = click_file(Paths(cfg), s.mode, s.cams)
    save_json(path, s.to_json())
    pf = proposal_file(cfg, s.mode, s.cams)
    d = load_json(pf)
    if d is not None:
        d["proposals"] = s.pending
        d["rejected"] = d.get("rejected", []) + s.rejected
        s.rejected = []                                   # never append the same rejection twice
        save_json(pf, d)
    return Path(path)


def add_match(s: ClickSession, pts: Dict[str, Sequence[float]]) -> str:
    """Add one correspondence through ClickSession (A then B in the session's own order)."""
    s.current = []
    s.add_point(0, pts[s.cams[0]])
    return s.add_point(1, pts[s.cams[1]])


def skip_pending(s: ClickSession) -> None:
    """Move the highlighted proposal to the end of the review queue."""
    if s.pending_idx < len(s.pending) and len(s.pending) > 1:
        s.pending.append(s.pending.pop(s.pending_idx))


def lsd_enabled(cfg) -> bool:
    return bool(cfg.get("assist", {}).get("lines", {}).get("enabled", False))


def run_lsd(cfg, cam: str) -> int:
    """The existing LSD proposer (cli propose-lines), only if enabled in the config."""
    from groundmap.assist import require_enabled
    from groundmap.assist.lines import propose_lines
    from groundmap.cli import _save_props
    from groundmap.pipeline import load_image
    lc = require_enabled(cfg, "lines")
    props = propose_lines(load_image(Paths(cfg), cam), lc)
    _save_props(cfg, "lines", [cam], props)
    return len(props)


def line_rms(cfg, cam: str, polylines: List) -> Optional[List[float]]:
    """Straightness RMS (px) of each line under the camera's fitted lens (out/distortion), if fitted."""
    from groundmap.distortion import DistortionModel, per_line_rms
    d = load_json(Paths(cfg).distortion(cam))
    if not d or not polylines:
        return None
    return per_line_rms(DistortionModel.from_dict(d), [np.asarray(p, float) for p in polylines])


# --------------------------------------------------------------------------- projection
def _point_test():
    spec = importlib.util.spec_from_file_location("groundmap_point_test", ROOT / "scripts" / "point_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PT = _point_test()          # pair_homography / predict / check: the existing projection code


def calibration_state(cfg) -> Dict:
    """What projection can use: maps.json (joint), joint.json (pairwise), mc_maps.npz (ellipses)."""
    p = Paths(cfg)
    return {"maps": p.maps.exists(), "joint": p.joint.exists(), "mc": p.mc_maps.exists(),
            "stamp": tuple(f.stat().st_mtime if f.exists() else 0 for f in (p.maps, p.joint, p.mc_maps))}


def mapper(cfg):
    from groundmap.mapping import GroundMapper
    return GroundMapper(cfg["out_dir"])


def joint(cfg) -> Optional[Dict]:
    return load_json(Paths(cfg).joint)
