"""crosscam_multiple: camera-to-camera pixel mapping for N cameras.

    python run.py new     --videos <folder> --name <project> [--time 60 | --empty] [--samples 31] [--short-names]
    python run.py lines   --project <project> [--cam <camera>]        # review LSD lines (OpenCV clicker)
    python run.py distort --project <project>                          # lens correction per camera
    python run.py pairs   --project <project>                          # N x N table of clicked matches
    python run.py pairs   --project <project> --a <cam> --b <cam>      # click matches for one pair
    python run.py solve   --project <project>                          # homographies + bundle adjustment + report
    python run.py view    --project <project>                          # click window over all cameras

Projects live in projects/<project>/.  No floor map, rectification or metric scale is computed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core.io_utils import Paths, load_config, load_json, pair_key, save_json, setup_logging  # noqa: E402

PROJECTS = HERE / "projects"


def project_config(name: str) -> Path:
    p = Path(name)
    cfg = p if p.suffix == ".yaml" else (p / "config.yaml" if p.is_dir() else PROJECTS / name / "config.yaml")
    if not cfg.exists():
        sys.exit(f"project not found: {cfg}  (create it with: python run.py new --videos <folder> --name {name})")
    return cfg


def open_project(name: str):
    cfg = load_config(str(project_config(name)))
    setup_logging(cfg["log_level"], str(Paths(cfg).log))
    return cfg


def cmd_new(a):
    from ccm.project import create_project, list_videos, safe_name
    name = (lambda v: safe_name(v.stem.split("_")[0])) if a.short_names else (lambda v: safe_name(v.stem))
    videos = {name(v): str(v) for v in list_videos(a.videos)}
    if a.cameras:
        videos = {c: v for c, v in videos.items() if c in a.cameras}
    if len(videos) < 2:
        sys.exit(f"need at least two videos in {a.videos}")
    setup_logging("INFO")
    how = "emptiest real frame" if a.empty else ("median of frames" if a.time is None else f"frame at {a.time} s")
    print(f"{len(videos)} cameras: {', '.join(videos)}  ->  {how}")
    cfgp = create_project(a.name, videos, PROJECTS, a.time, a.samples, lsd=not a.no_lsd, empty=a.empty)
    print(f"project: {cfgp.parent}\nnext:    python run.py lines --project {cfgp.parent.name}")


def cmd_lines(a):
    from core.clicker import run_clicker
    cfg = open_project(a.project)
    cams = [a.cam] if a.cam else sorted(cfg["cameras"])
    for i, c in enumerate(cams, 1):
        print(f"\n[{i}/{len(cams)}] lines for {c}:  y = accept proposal, x = reject, click + n = own line, q = next")
        run_clicker(cfg, "lines", [c])
    print(f"\nnext: python run.py distort --project {a.project}")


def cmd_distort(a):
    from core.pipeline import stage_distort
    cfg = open_project(a.project)
    res = stage_distort(cfg)
    for c, d in res.items():
        lam = d.get("lambda")
        print(f"  {c:20s} lambda {lam if lam is None else round(lam, 4)}   straightness "
              f"{d.get('rms_before_px', float('nan')):.2f} -> {d.get('rms_after_px', float('nan')):.2f} px "
              f"({d.get('n_lines', 0)} lines)" + ("   " + "; ".join(d["warnings"]) if d.get("warnings") else ""))
    print(f"\nnext: python run.py pairs --project {a.project}")


def cmd_pairs(a):
    cfg = open_project(a.project)
    cams = sorted(cfg["cameras"])
    if a.a and a.b:
        from core.clicker import run_clicker
        for c in (a.a, a.b):
            if c not in cams:
                sys.exit(f"unknown camera {c}; cameras: {cams}")
        x, y = pair_key(a.a, a.b)
        print(f"click the same FLOOR point in {x} and then in {y}; repeat (9+ recommended), q = save and quit")
        run_clicker(cfg, "pairs", [x, y])
        return
    paths = Paths(cfg)
    if a.sweep:                      # ch01 with every later camera, then ch02 with every later one, ...
        from core.clicker import run_clicker
        order = [(x, y) for i, x in enumerate(cams) for y in cams[i + 1:]]
        todo = [p for p in order if not Path(paths.pairs(*p)).exists()]   # a saved file = already looked at
        print(f"{len(order) - len(todo)} of {len(order)} pairs already looked at; {len(todo)} to go")
        for k, (x, y) in enumerate(todo, 1):
            print(f"\n[{len(order) - len(todo) + k}/{len(order)}] {x} - {y}: click the same FLOOR point in both "
                  "(9+), or press q at once if they share no floor")
            run_clicker(cfg, "pairs", [x, y])
            if not Path(paths.pairs(x, y)).exists():          # nothing clicked: remember it was looked at
                save_json(paths.pairs(x, y), {"cameras": [x, y], "matches": []})
        return
    n = {}
    for i, x in enumerate(cams):
        for y in cams[i + 1:]:
            d = load_json(paths.pairs(x, y)) or {}
            n[(x, y)] = len(d.get("matches", []))
    w = max(4, max(len(c) for c in cams))
    print(" " * w + " " + " ".join(f"{c[:w]:>{w}}" for c in cams))
    for x in cams:
        print(f"{x[:w]:>{w}} " + " ".join(f"{'' if x == y else n[pair_key(x, y)]:>{w}}" for y in cams))
    nmin = cfg["homography"]["min_matches"]
    print(f"\nmatches clicked per pair ({len(n)} pairs). A pair needs >= {nmin} to get its own homography "
          "(9+ for a held-out check);\npairs without enough are derived through other cameras if those are linked.")
    print(f"click a pair: python run.py pairs --project {a.project} --a <camera> --b <camera>")


def cmd_solve(a):
    from ccm.export import export, matrix_text
    from ccm.solve import solve
    from ccm.export import derive
    cfg = open_project(a.project)
    res = solve(cfg)
    if not res["groups"]:
        sys.exit(f"no camera pair has >= {res['min_matches']} matches yet: click pairs first")
    pairs = derive(res, cfg)
    ex = export(cfg, res, pairs)
    print("\n" + matrix_text(res, pairs))
    print("\nD+ direct verified | D direct unchecked | D! direct inconsistent | BA derived | -- unavailable")
    print(f"\nreport: {ex / 'report.md'}\ncsv:    {ex / 'pairs.csv'}\nexport: {ex / 'calibration'}")
    print(f"view:   python run.py view --project {a.project}")


def cmd_view(a):
    cfg = open_project(a.project)
    ex = Paths(cfg).out.parent / "export" / ("config_direct.yaml" if a.direct else "config.yaml")
    if not ex.exists():
        sys.exit(f"no export yet: python run.py solve --project {a.project}")
    subprocess.run([sys.executable, str(HERE / "viewer" / "click_map.py"), "--config", str(ex),
                    "--frames", cfg["frames_dir"]], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new", help="new project from a folder of videos (one per camera)")
    s.add_argument("--videos", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--time", type=float, help="use the single frame at this second instead of the median")
    s.add_argument("--samples", type=int, default=31, help="frames for the median (default 31)")
    s.add_argument("--cameras", nargs="+", help="only these cameras (by their camera name)")
    s.add_argument("--empty", action="store_true",
                   help="use the real frame with the fewest people (closest to the median background)")
    s.add_argument("--short-names", action="store_true",
                   help="camera name = file name up to the first '_' (ch01_2026... -> ch01)")
    s.add_argument("--no-lsd", action="store_true")
    s.set_defaults(fn=cmd_new)
    for name, fn, h in [("lines", cmd_lines, "review LSD lines / draw lines (OpenCV clicker)"),
                        ("distort", cmd_distort, "fit the lens correction of every camera"),
                        ("pairs", cmd_pairs, "match table, or click matches for --a/--b"),
                        ("solve", cmd_solve, "pairwise homographies + bundle adjustment + export + report"),
                        ("view", cmd_view, "click window over all cameras")]:
        s = sub.add_parser(name, help=h)
        s.add_argument("--project", required=True)
        if name == "lines":
            s.add_argument("--cam")
        if name == "view":
            s.add_argument("--direct", action="store_true",
                           help="crosses only for camera pairs with their own clicks (no derived pairs)")
        if name == "pairs":
            s.add_argument("--a")
            s.add_argument("--b")
            s.add_argument("--sweep", action="store_true",
                           help="open every pair in turn (cam1 with all others, then cam2, ...); "
                                "pairs already looked at are skipped, so it resumes where you stopped")
        s.set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
