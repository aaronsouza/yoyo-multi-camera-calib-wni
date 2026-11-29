"""Command-line interface.

    python -m groundmap.cli [--config config.yaml] <command> [options]

Manual input            click-lines | click-pairs | click-metric | click-people |
                        click-tiles | click-mask | status
Solver stages           distort | solve | rectify | scale | validate | render-map | run
Use the result          map  (image_to_ground for one pixel)
Optional assistants     propose-lines | propose-pairs | propose-floor | propose-people |
                        diagnose-depth | check-geocalib | check-up
                        (all disabled unless enabled in config)
Synthetic demo          demo
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from .io_utils import Paths, load_config, load_json, save_json, setup_logging

log = logging.getLogger("groundmap")


def _cams(cfg, cam):
    cams = sorted(cfg["cameras"])
    if cam:
        if cam not in cams:
            sys.exit(f"unknown camera {cam!r}; configured: {cams}")
        return [cam]
    return cams


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_click(cfg, a, mode):
    from .clicker import run_clicker
    if mode == "pairs":
        cams = a.cams
        for c in cams:
            _cams(cfg, c)
    else:
        if not a.cam:
            sys.exit("--cam is required")
        cams = _cams(cfg, a.cam)
    run_clicker(cfg, mode, cams, use_proposals=not a.no_proposals,
                subpix=None if a.subpix is None else a.subpix == "on")


def cmd_status(cfg, a):
    paths = Paths(cfg)
    cams = sorted(cfg["cameras"])
    print(f"cameras: {cams}")
    for c in cams:
        info = []
        for name, p, key in [("lines", paths.lines(c), "polylines"), ("metric", paths.metric(c), "constraints"),
                             ("people", paths.people(c), "people"), ("tiles", paths.tiles(c), "grids"),
                             ("mask", paths.mask(c), "polygons")]:
            d = load_json(p)
            info.append(f"{name}={len(d.get(key, [])) if d else 0}")
        print(f"  {c:16s} " + "  ".join(info))
    for i, x in enumerate(cams):
        for y in cams[i + 1:]:
            d = load_json(paths.pairs(x, y))
            print(f"  pair {x} - {y}: {len(d.get('matches', [])) if d else 0} matches")


def cmd_distort(cfg, a):
    from .pipeline import stage_distort
    stage_distort(cfg)


def cmd_solve(cfg, a):
    from .pipeline import stage_solve
    st = stage_solve(cfg)
    print(f"reference camera: {st['reference']}; placed: {st['main_component']}; "
          f"NOT placed: {st['disconnected'] or 'none'}")


def cmd_rectify(cfg, a):
    from .pipeline import stage_rectify
    stage_rectify(cfg)


def cmd_scale(cfg, a):
    from .pipeline import stage_scale
    if a.method:
        cfg["scale"]["method"] = a.method
    stage_scale(cfg)


def cmd_validate(cfg, a):
    from .validate import stage_validate
    r = stage_validate(cfg)
    print(f"report: {Paths(cfg).report_dir / 'validation_report.md'}  "
          f"({sum(f['severity'] == 'warning' for f in r['flags'])} warnings)")


def cmd_render(cfg, a):
    from .validate import render_map
    render_map(cfg)


def cmd_run(cfg, a):
    from . import pipeline as P
    from .validate import stage_validate
    P.stage_distort(cfg)
    P.stage_solve(cfg)
    P.stage_rectify(cfg)
    P.stage_scale(cfg)
    stage_validate(cfg)


def cmd_map(cfg, a):
    from .mapping import GroundMapper
    gm = GroundMapper(cfg["out_dir"])
    p = gm.image_to_ground(a.cam, a.u, a.v, a.sigma)
    print(f"{a.cam} ({a.u:.1f}, {a.v:.1f}) -> ground ({p.x:.4f}, {p.y:.4f}) [{p.units}]")
    print(f"  95% ellipse: a={p.ellipse_95[0]:.4f} b={p.ellipse_95[1]:.4f} angle={p.ellipse_95[2]:.1f} deg"
          f"  (map uncertainty included: {p.map_uncertainty_included})")
    if not p.inside_control_hull:
        print("  WARNING: outside the convex hull of this camera's control points (extrapolation)")


# ---- assistants -------------------------------------------------------------
def _save_props(cfg, mode, cams, props, extra=None):
    from .clicker import proposal_file
    pf = proposal_file(cfg, mode, cams)
    save_json(pf, dict({"mode": mode, "cameras": list(cams), "proposals": props,
                        "note": "model proposals - NOT used until accepted in the clicker"},
                       **(extra or {})))
    print(f"{len(props)} proposals -> {pf}  (review: click-{mode} ...)")


def _assist(fn):
    def wrapped(cfg, a):
        from .assist import AssistUnavailable
        try:
            fn(cfg, a)
        except AssistUnavailable as e:
            sys.exit(f"assistant unavailable: {e}")
    return wrapped


@_assist
def cmd_propose_lines(cfg, a):
    from .assist import require_enabled
    from .assist.lines import propose_lines
    from .pipeline import load_image
    lc = require_enabled(cfg, "lines")
    for c in _cams(cfg, a.cam):
        _save_props(cfg, "lines", [c], propose_lines(load_image(Paths(cfg), c), lc))


@_assist
def cmd_propose_pairs(cfg, a):
    from .assist import require_enabled
    from .assist.matching import propose_pairs
    from .pipeline import image_size, load_floor_mask, load_image, load_models
    require_enabled(cfg, "matching")
    x, y = sorted(a.cams)
    paths = Paths(cfg)
    models = load_models(cfg)
    ma = load_floor_mask(cfg, x, image_size(paths, x))
    mb = load_floor_mask(cfg, y, image_size(paths, y))
    props = propose_pairs(load_image(paths, x), load_image(paths, y), ma, mb, models[x], models[y], cfg)
    _save_props(cfg, "pairs", [x, y], props)


@_assist
def cmd_propose_floor(cfg, a):
    from .assist import require_enabled
    from .assist.floor import propose_floor
    from .pipeline import load_image
    require_enabled(cfg, "floor")
    for c in _cams(cfg, a.cam):
        _save_props(cfg, "mask", [c], propose_floor(load_image(Paths(cfg), c), cfg))


@_assist
def cmd_propose_people(cfg, a):
    from .assist import require_enabled
    from .assist.people import propose_people
    from .pipeline import load_image
    require_enabled(cfg, "people")
    for c in _cams(cfg, a.cam):
        props = propose_people(c, load_image(Paths(cfg), c), cfg,
                               Path(cfg["proposals_dir"]) / "frames")
        _save_props(cfg, "people", [c], props)


@_assist
def cmd_diagnose_depth(cfg, a):
    import cv2
    from .assist import require_enabled
    from .assist.depth import depth_agreement, run_depth_model
    from .pipeline import load_floor_mask, load_image, load_models
    require_enabled(cfg, "depth")
    paths = Paths(cfg)
    maps = load_json(paths.maps)
    rect = load_json(paths.rectify, {}) or {}
    if not maps or not rect.get("rectified"):
        sys.exit("needs a solved and rectified map (solve + rectify)")
    models = load_models(cfg)
    outdir = paths.out / "diagnostics"
    outdir.mkdir(parents=True, exist_ok=True)
    for c in _cams(cfg, a.cam):
        if c not in maps["cameras"]:
            print(f"{c}: not placed; skipped")
            continue
        m = models[c]
        fm = load_floor_mask(cfg, c, m.image_size)
        if fm is None:
            print(f"{c}: no confirmed floor mask; skipped")
            continue
        img_u, A = m.undistort_image(load_image(paths, c), view="crop")
        mask_u, _ = m.undistort_image(fm.astype(np.uint8) * 255, view="crop")
        F = np.array(maps["cameras"][c]["H_img_to_ground"]) @ np.linalg.inv(A)
        pp = (A @ np.r_[m.center, 1])[:2]
        d = run_depth_model(img_u, cfg)
        r = depth_agreement(d, F, pp, mask_u > 127, img_u)
        r["camera"] = c
        r["model"] = cfg["assist"]["depth"]["model"]
        save_json(outdir / f"depth_{c}.json", r)
        vis = cv2.applyColorMap(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                                cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(outdir / f"depth_{c}.png"), np.hstack([img_u, vis]))
        print(f"{c}: Spearman {r.get('spearman', float('nan')):.3f} | " + " | ".join(r.get("notes", [r.get("reason", "")])))


@_assist
def cmd_check_geocalib(cfg, a):
    from .assist import require_enabled
    from .assist.geocalib import GeoCalibRunner, compare, format_check
    from .geometry import as_points
    from .pipeline import load_image, load_matches, load_models, load_polylines
    require_enabled(cfg, "geocalib")
    paths = Paths(cfg)
    models = load_models(cfg)
    geom = (load_json(paths.out / "geometry" / "geometry.json", {}) or {}).get("cameras", {})
    floor = {c: [] for c in models}
    for m in load_matches(cfg, models):
        floor[m["cam_a"]].append(m["uv_a_dist"])
        floor[m["cam_b"]].append(m["uv_b_dist"])
    for c in models:
        for k in (load_json(paths.metric(c), {}) or {}).get("constraints", []):
            floor[c] += list(as_points(k["points"]))
    run = GeoCalibRunner(cfg)
    res = {}
    for c in _cams(cfg, a.cam):
        try:
            est = run(load_image(paths, c))
            res[c] = compare(est, models[c], load_polylines(paths, c), np.array(floor[c]).reshape(-1, 2),
                             geom.get(c))
        except Exception as e:                       # one failing camera must not hide the others
            log.exception("%s: GeoCalib check failed", c)
            res[c] = {"error": f"failed: {e}"}
    save_json(paths.out / "diagnostics" / "geocalib.json",
              {"note": "diagnostic only - never used by the solver", "cameras": res})
    print(format_check(res))
    print(f"-> {paths.out / 'diagnostics' / 'geocalib.json'}")


@_assist
def cmd_check_up(cfg, a):
    from . import camera3d as c3
    from .assist import require_enabled
    from .assist.people_up import analyse, cached_sticks, format_check
    from .geometry import apply_homography
    from .pipeline import load_models
    require_enabled(cfg, "people_up")
    paths = Paths(cfg)
    maps = load_json(paths.maps)
    if not maps:
        sys.exit("run `solve` and `rectify` first")
    footage = cfg["assist"]["people"].get("footage") or {}
    models = load_models(cfg)
    step0 = c3.fit_project(cfg)
    gc = (load_json(paths.out / "diagnostics" / "geocalib.json", {}) or {}).get("cameras", {})
    res = {}
    for c in _cams(cfg, a.cam):
        if c not in footage:
            res[c] = {"error": f"no footage configured (assist.people.footage.{c})"}
            continue
        F = np.array(maps["cameras"][c]["H_img_to_ground"])
        hull = np.array(maps["cameras"][c]["control_hull_ground"])
        cur = c3.camera_from_floor_map(F, models[c].center, hull)
        src = {"current map": cur}
        if c in step0.cams:
            src["step 0 camera"] = step0.cams[c]
        g = (gc.get(c) or {}).get("geocalib")
        if g:
            src["GeoCalib"] = c3.camera_with_up(g["f_px"], models[c].center, c3.geocalib_up(
                np.radians(g["roll_deg"]), np.radians(g["pitch_deg"])))
        d = cached_sticks(cfg, c, footage[c], paths.out / "diagnostics" / f"people_up_sticks_{c}.json")
        res[c] = analyse(d["sticks"], models[c], src, cur["f"],
                         cfg["assist"]["people_up"].get("cell_px", 40.0))
        res[c]["people_seen"] = d["people_seen"]
    save_json(paths.out / "diagnostics" / "people_up.json",
              {"note": "diagnostic only - never used by the solver", "cameras": res})
    print(format_check(res))
    print(f"-> {paths.out / 'diagnostics' / 'people_up.json'}")


@_assist
def cmd_vggt_score(cfg, a):
    from .assist import require_enabled
    from .assist.vggt import format_score, score_project
    vc = require_enabled(cfg, "vggt")
    chk = Path(a.config).resolve().parent / vc["check_points"]
    r = score_project(cfg, Paths(cfg).out / vc["file"], chk if chk.exists() else None)
    print(format_score(r))
    print(f"-> {Paths(cfg).out / 'vggt'} (score.json, floor_grid_<camera>.jpg)")


def cmd_geometry(cfg, a):
    from .geometry3d import format_geometry, stage_geometry
    edges = Path(a.config).resolve().parent / "diagnostics" / "upright_lines.json"
    print(format_geometry(stage_geometry(cfg, edges if edges.exists() else None)))
    print(f"-> {Paths(cfg).out / 'geometry'} (uprights_<camera>.jpg, cameras.png, geometry.json)")


def cmd_store(cfg, a):
    from .store import format_store, stage_store
    r = stage_store(cfg)
    if r is None:
        sys.exit("nothing marked yet: run click-walls --cam <camera>")
    print(format_store(r))
    print(f"-> {Paths(cfg).out / 'geometry'} (floor_plan.png, model_3d.png, model.obj, model_<camera>.jpg)")


def cmd_demo(cfg, a):
    from .demo import run_demo
    run_demo(a.root, a.seed, a.disconnect, validate=not a.no_validate)


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="groundmap", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    for mode, help_ in [("lines", "mark straight edges for distortion"),
                        ("metric", "mark right angles / squares / parallels on the floor"),
                        ("people", "mark head + foot of standing people (scale)"),
                        ("tiles", "mark a grid of tile corners"),
                        ("mask", "draw floor polygons"),
                        ("walls", "mark walls, pillars, glass and boxes (3D model)")]:
        s = add(f"click-{mode}", lambda c, a, m=mode: cmd_click(c, a, m), help_)
        s.add_argument("--cam", required=True)
        s.add_argument("--no-proposals", action="store_true")
        s.add_argument("--subpix", choices=["on", "off"])
    s = add("click-pairs", lambda c, a: cmd_click(c, a, "pairs"), "match floor points between 2 cameras")
    s.add_argument("--cams", nargs=2, required=True)
    s.add_argument("--no-proposals", action="store_true")
    s.add_argument("--subpix", choices=["on", "off"])
    add("status", cmd_status, "show how many clicks exist")
    add("distort", cmd_distort, "fit lens distortion, write undistorted frames")
    add("solve", cmd_solve, "pairwise homographies + joint bundle adjustment")
    add("rectify", cmd_rectify, "metric rectification from floor shape constraints")
    s = add("scale", cmd_scale, "absolute scale from the human-height assumption")
    s.add_argument("--method", choices=["auto", "people", "none"])
    add("validate", cmd_validate, "validation report (markdown + plots)")
    add("render-map", cmd_render, "ground-plane mosaic PNG")
    add("run", cmd_run, "distort + solve + rectify + scale + validate")
    s = add("map", cmd_map, "map one (distorted) pixel to the ground with its ellipse")
    s.add_argument("--cam", required=True)
    s.add_argument("--u", type=float, required=True)
    s.add_argument("--v", type=float, required=True)
    s.add_argument("--sigma", type=float, default=1.5)
    for name, fn, h in [("propose-lines", cmd_propose_lines, "LSD straight-edge proposals"),
                        ("propose-floor", cmd_propose_floor, "SegFormer floor-mask proposals"),
                        ("propose-people", cmd_propose_people, "YOLO-pose head/foot proposals"),
                        ("diagnose-depth", cmd_diagnose_depth, "monocular depth agreement (diagnostic)"),
                        ("check-geocalib", cmd_check_geocalib,
                         "GeoCalib lens/focal/tilt vs the click-based result (diagnostic)"),
                        ("check-up", cmd_check_up,
                         "each camera's 'up' from standing people in the footage (diagnostic)")]:
        s = add(name, fn, h)
        s.add_argument("--cam")
    add("vggt-score", cmd_vggt_score, "does VGGT lower the held-out error? (after vm/run_vggt.py)")
    add("geometry", cmd_geometry, "vanishing points, upright lines and cameras from the floor map")
    add("store", cmd_store, "floor plan and 3D model from click-walls (after geometry)")
    s = add("propose-pairs", cmd_propose_pairs, "SIFT/LoFTR candidate floor matches")
    s.add_argument("--cams", nargs=2, required=True)
    s = add("demo", cmd_demo, "synthetic end-to-end demo with ground truth")
    s.add_argument("--root", default="out/synthetic_demo")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--disconnect")
    s.add_argument("--no-validate", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd != "demo":
        setup_logging(cfg["log_level"], str(Paths(cfg).log))
    a.fn(cfg, a)


if __name__ == "__main__":
    main()
