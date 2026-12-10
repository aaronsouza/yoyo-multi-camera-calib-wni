"""Solve every connected group of cameras with the copied pipeline (core/), unchanged.

1. Count usable matches per camera pair (core.pipeline.load_matches).
2. Overlap graph and connected groups (core.joint_solver.overlap_graph / connected_components).
   Pairs with fewer than ``homography.min_matches`` (4) matches are SKIPPED.
3. For each group of >= 2 cameras, run core.pipeline.stage_solve on a config restricted to that
   group (own out/groups/groupK/ folder): pairwise homographies, loop closures, chaining to the
   group's reference camera and bundle adjustment, exactly as in the original pipeline.

Floor rectification, scale and validation are never run.  stage_solve also writes maps.json /
H/*.npy in the group folder (the reference camera's image plane, not a floor map); they are unused.
"""
from __future__ import annotations

import copy
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from core import joint_solver as js
from core import pipeline as P
from core.io_utils import Paths, pair_key

log = logging.getLogger("crosscam_multiple")


def pair_counts(cfg) -> Dict[Tuple[str, str], int]:
    """Usable matches per sorted camera pair (exactly what stage_solve will load)."""
    models = P.load_models(cfg)
    counts: Dict[Tuple[str, str], int] = {}
    for m in P.load_matches(cfg, models):
        k = pair_key(*m["pair"])
        counts[k] = counts.get(k, 0) + 1
    return counts


def solve(cfg) -> Dict:
    paths = Paths(cfg)
    cams = sorted(cfg["cameras"])
    nmin = int(cfg["homography"]["min_matches"])
    counts = pair_counts(cfg)
    graph = js.overlap_graph(cams, counts, nmin)
    comps = js.connected_components(graph)
    root = paths.out / "groups"
    if root.exists():
        shutil.rmtree(root)                              # results of the previous solve only
    groups: List[Dict] = []
    for comp in [c for c in comps if len(c) >= 2]:
        gdir = root / f"group{len(groups) + 1}"
        (gdir / "clicks").mkdir(parents=True)
        (gdir / "distortion").mkdir(parents=True)
        for i, a in enumerate(comp):                     # only pairs that pass the match threshold
            for b in comp[i + 1:]:
                if counts.get(pair_key(a, b), 0) >= nmin:
                    shutil.copy2(paths.pairs(a, b), gdir / "clicks" / paths.pairs(a, b).name)
        for c in comp:                                   # lens results from `distort` (not refitted)
            if paths.distortion(c).exists():
                shutil.copy2(paths.distortion(c), gdir / "distortion" / f"{c}.json")
        sub = copy.deepcopy(cfg)
        sub["cameras"] = {c: cfg["cameras"][c] for c in comp}
        sub["clicks_dir"], sub["out_dir"] = str(gdir / "clicks"), str(gdir)
        log.info("group %d: %s", len(groups) + 1, comp)
        state = P.stage_solve(sub)
        groups.append({"cameras": comp, "dir": str(gdir), "state": state})
    single = [c[0] for c in comps if len(c) == 1]
    return {"cameras": cams, "counts": counts, "min_matches": nmin, "graph": graph,
            "groups": groups, "isolated": single}


def path_between(graph: Dict[str, Dict[str, int]], a: str, b: str) -> List[str]:
    """Fewest-hops camera path a -> b in the overlap graph (most matches on ties)."""
    from collections import deque
    prev = {a: None}
    dq = deque([a])
    while dq:
        x = dq.popleft()
        if x == b:
            break
        for y in sorted(graph[x], key=lambda y: -graph[x][y]):
            if y not in prev:
                prev[y] = x
                dq.append(y)
    if b not in prev:
        return []
    out = [b]
    while out[-1] != a:
        out.append(prev[out[-1]])
    return out[::-1]
