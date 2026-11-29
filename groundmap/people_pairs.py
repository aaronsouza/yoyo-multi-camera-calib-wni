"""Step 2: the same person seen by two cameras at the same moment gives extra floor matches.

Inputs: ``tracks.jsonl`` (person boxes per camera, 10 ticks per second, one shared clock),
``identities.json`` (re-identification: track -> person) and the current floor maps.

1. Feet: the bottom centre of a box that is fully inside the frame and tall enough to be a whole
   standing person (``min_aspect``).  Boxes cut by the counter or the frame edge are dropped.
2. Candidate track pairs (two cameras, overlapping in time): either the re-identification says
   they are the same person, or their feet land on the same floor spot (median gap
   <= ``max_gap`` map units) at enough common ticks.  The re-identification can be wrong and the
   map is loose far from the clicks, so every candidate must be confirmed by the user
   (``review-people``) before it reaches the solver.
3. Key positions: from each pair, ticks where the person is slow (timing errors matter less) and
   at least ``spacing`` map units from the positions already taken, so one person standing still
   does not outweigh the rest.

Confirmed pairs (``clicks/people_pairs.json``) become matches with ``source: people`` and a lower
weight (``click_sigma_px / foot_sigma_px``); they are never held out as test clicks.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .geometry import apply_homography

log = logging.getLogger(__name__)


def cam_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_tracks(path, cams: Sequence[str]) -> Dict[str, Dict[str, Dict[int, List[float]]]]:
    """camera -> track -> tick -> box [x1, y1, x2, y2, conf]."""
    out: Dict[str, Dict] = {c: defaultdict(dict) for c in cams}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for b in r["tracks"]:
                out[cams[b["cam"]]][b["local"]][int(r["tick"])] = list(b["box"]) + [b.get("conf", 1.0)]
    return out


def foot_ok(box, size, o: Dict) -> bool:
    x1, y1, x2, y2, conf = box
    w, h = size
    m = o.get("border_margin_px", 5)
    return (conf >= o.get("min_conf", 0.5) and x1 > m and y1 > m and x2 < w - m and y2 < h - m
            and (y2 - y1) >= o.get("min_height_px", 60) and (y2 - y1) >= o.get("min_aspect", 1.8) * (x2 - x1))


def feet_on_floor(tracks, models, maps, sizes, o: Dict, shift: Optional[Dict[str, int]] = None):
    """camera -> track -> (ticks, distorted foot px, floor xy) for the usable boxes."""
    shift = shift or {}
    out = {}
    for c, tr in tracks.items():
        out[c] = {}
        for k, boxes in tr.items():
            t = np.array(sorted(boxes))
            B = np.array([boxes[i] for i in t])
            ok = np.array([foot_ok(b, sizes[c], o) for b in B])
            if ok.sum() < 2:
                continue
            uv = np.c_[(B[ok, 0] + B[ok, 2]) / 2, B[ok, 3]]
            g = apply_homography(maps[c], models[c].undistort_points(uv))
            good = np.isfinite(g).all(1)
            out[c][k] = (t[ok][good] + shift.get(c, 0), uv[good], g[good])
    return out


def _common(fa, fb):
    ta, tb = fa[0], fb[0]
    t, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    return t, ia, ib


def candidates(feet, identity: Dict[str, int], o: Dict) -> List[Dict]:
    """Candidate track pairs between every two cameras (see module docstring)."""
    cams = sorted(feet)
    out = []
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            for ka, fa in feet[a].items():
                for kb, fb in feet[b].items():
                    if fa[0][-1] < fb[0][0] or fb[0][-1] < fa[0][0]:
                        continue
                    t, ia, ib = _common(fa, fb)
                    if len(t) < o.get("min_common_ticks", 10):
                        continue
                    gap = np.linalg.norm(fa[2][ia] - fb[2][ib], axis=1)
                    same = identity.get(ka) is not None and identity.get(ka) == identity.get(kb)
                    med = float(np.median(gap))
                    if not same and med > o.get("max_gap", 1.0):
                        continue
                    out.append({"cam_a": a, "cam_b": b, "track_a": ka, "track_b": kb,
                                "global_id_a": identity.get(ka), "global_id_b": identity.get(kb),
                                "same_identity": bool(same), "n_common": int(len(t)),
                                "median_gap": med, "ticks": t, "ia": ia, "ib": ib})
    # one partner per track and tick: keep the best (same identity first, then smallest gap)
    out.sort(key=lambda c: (not c["same_identity"], c["median_gap"]))
    used, keep = set(), []
    for c in out:
        key = [(c["cam_a"], c["track_a"], int(t)) for t in c["ticks"]] + \
              [(c["cam_b"], c["track_b"], int(t)) for t in c["ticks"]]
        clash = sum(k in used for k in key)
        if clash > 0.2 * len(key):
            continue
        used.update(key)
        keep.append(c)
    return keep


def key_positions(c: Dict, fa, fb, o: Dict) -> List[Dict]:
    """Spaced, slow moments of one candidate pair."""
    t, ia, ib = c["ticks"], c["ia"], c["ib"]
    g = (fa[2][ia] + fb[2][ib]) / 2
    sp = np.zeros(len(t))
    if len(t) > 2:
        v = np.gradient(g, t / 10.0, axis=0)
        sp = np.linalg.norm(v, axis=1)
    order = np.argsort(sp)
    taken: List[int] = []
    for j in order:
        if sp[j] > o.get("max_speed", 1.5):
            break
        if all(np.linalg.norm(g[j] - g[k]) >= o.get("spacing", 0.75) for k in taken):
            taken.append(int(j))
        if len(taken) >= o.get("max_per_pair", 8):
            break
    return [{"tick": int(t[j]), "a": fa[1][ia[j]].tolist(), "b": fb[1][ib[j]].tolist(),
             "speed": float(sp[j]), "gap": float(np.linalg.norm(fa[2][ia[j]] - fb[2][ib[j]]))}
            for j in sorted(taken, key=lambda j: t[j])]


def build(cfg, maps: Dict[str, np.ndarray], models) -> List[Dict]:
    """All candidate pairs with their key positions, best first."""
    o = cfg["people_fit"]
    cams = sorted(cfg["cameras"])
    ident_path = Path(o["identities"])
    ident = {}
    names = cams
    if ident_path.exists():
        d = json.loads(ident_path.read_text(encoding="utf-8"))
        names = [cam_key(n) for n in d.get("cameras", cams)]
        ident = dict(d.get("track_to_global", {}))
    order = [n if n in cams else cams[i] for i, n in enumerate(names)]
    tracks = load_tracks(o["tracks"], order)
    sizes = {c: models[c].image_size for c in cams}
    feet = feet_on_floor(tracks, models, maps, sizes, o, o.get("tick_shift"))
    out = []
    for c in candidates(feet, ident, o):
        fa, fb = feet[c["cam_a"]][c["track_a"]], feet[c["cam_b"]][c["track_b"]]
        c["samples"] = key_positions(c, fa, fb, o)
        c["first_tick"], c["last_tick"] = int(c["ticks"][0]), int(c["ticks"][-1])
        for k in ("ticks", "ia", "ib"):
            c.pop(k)
        if c["samples"]:
            out.append(c)
    return out


def pair_id(c: Dict) -> str:
    return f"{c['cam_a']}:{c['track_a']}|{c['cam_b']}:{c['track_b']}"


def confirmed_matches(cfg, models, path) -> List[Dict]:
    """Matches (pipeline format) from the pairs the user accepted in ``review-people``."""
    from .io_utils import load_json
    d = load_json(path, {}) or {}
    w = cfg["homography"]["click_sigma_px"] / cfg["people_fit"]["foot_sigma_px"]
    out = []
    for p in d.get("pairs", []):
        if p.get("decision") != "accepted":
            continue
        for s in p["samples"]:
            uva, uvb = np.array([s["a"]], float), np.array([s["b"]], float)
            pa, pb = models[p["cam_a"]].undistort_points(uva), models[p["cam_b"]].undistort_points(uvb)
            if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                continue
            out.append({"cam_a": p["cam_a"], "cam_b": p["cam_b"], "uv_a": pa[0], "uv_b": pb[0],
                        "uv_a_dist": uva[0], "uv_b_dist": uvb[0],
                        "track": f"people:{pair_id(p)}@{s['tick']}", "pair": (p["cam_a"], p["cam_b"]),
                        "index": -1, "source": "people", "weight": w, "tick": s["tick"]})
    return out
