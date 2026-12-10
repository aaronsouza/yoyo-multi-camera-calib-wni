"""Compare two chaining trees as the starting guess for bundle adjustment.

    python experiments/tree_compare.py --project store22 [--group group1]

* max_tree       current method: maximum spanning tree from the reference (most matches per link).
* shortest_tree  fewest steps to the reference; parent = neighbour one step closer with most matches
                 (ties alphabetical).

Both variants run the unchanged core.pipeline.stage_solve on copies of the group's clicks and lens
files; only core.joint_solver.chain_to_reference is swapped, inside this process, for the run.
Same held-out split (config seed), same bundle adjustment.

Reads  projects/<p>/config.yaml and projects/<p>/out/groups/<group>/{joint.json,clicks,distortion}.
Writes only projects/<p>/experiments/ (refuses to run if a variant folder already exists).
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from core import joint_solver as js  # noqa: E402
from core import pipeline as P  # noqa: E402
from core.geometry import two_view_reprojection  # noqa: E402
from core.io_utils import load_config, load_json, setup_logging  # noqa: E402

Graph = Dict[str, Dict[str, int]]
VARIANTS = ("max_tree", "shortest_tree")


# ---------------------------------------------------------------- trees (parent maps)
def max_tree_parents(ref: str, graph: Graph) -> Dict[str, str]:
    """Prim from ref, strongest link first: same order and choices as js.chain_to_reference."""
    parent, inside = {}, [ref]
    while True:
        best = None
        for a in inside:
            for b, w in graph[a].items():
                if b not in inside and (best is None or w > best[2]):
                    best = (a, b, w)
        if best is None:
            return parent
        parent[best[1]] = best[0]
        inside.append(best[1])


def shortest_tree_parents(ref: str, graph: Graph) -> Dict[str, str]:
    """Fewest steps to ref; among neighbours one step closer, the one with most matches."""
    depth, dq = {ref: 0}, deque([ref])
    while dq:
        x = dq.popleft()
        for y in sorted(graph[x]):
            if y not in depth:
                depth[y] = depth[x] + 1
                dq.append(y)
    parent = {}
    for c in depth:
        if c != ref:
            cand = sorted(n for n in graph[c] if depth.get(n) == depth[c] - 1)
            parent[c] = max(cand, key=lambda n: graph[c][n])
    return parent


def depth_of(parent: Dict[str, str], c: str) -> int:
    d = 0
    while c in parent:
        c, d = parent[c], d + 1
    return d


def chain_from_parents(ref: str, parent: Dict[str, str], pair_H) -> Dict[str, np.ndarray]:
    """H (cam -> ref image) by composing pairwise homographies along the tree."""
    def H_ab(a, b):  # a -> b
        return pair_H[(a, b)] if (a, b) in pair_H else np.linalg.inv(pair_H[(b, a)])

    out = {ref: np.eye(3)}
    for c in sorted(parent, key=lambda c: depth_of(parent, c)):
        H = out[parent[c]] @ H_ab(c, parent[c])
        out[c] = H / H[2, 2]
    return out


# ---------------------------------------------------------------- one run
def run_variant(name: str, cfg, comp: List[str], src: Path, dst: Path) -> Dict:
    shutil.copytree(src / "clicks", dst / "clicks")
    shutil.copytree(src / "distortion", dst / "distortion")
    sub = copy.deepcopy(cfg)
    sub["cameras"] = {c: cfg["cameras"][c] for c in comp}
    sub["clicks_dir"], sub["out_dir"] = str(dst / "clicks"), str(dst)

    cap: Dict = {}
    original = js.chain_to_reference

    def chain(ref, graph, pair_H):
        if name == "max_tree":
            parent, H0 = max_tree_parents(ref, graph), original(ref, graph, pair_H)
        else:
            parent = shortest_tree_parents(ref, graph)
            H0 = chain_from_parents(ref, parent, pair_H)
        cap.update(ref=ref, graph=graph, parent=parent, H0=H0)
        return H0

    js.chain_to_reference = chain
    try:
        state = P.stage_solve(sub)
    finally:
        js.chain_to_reference = original
    return {"state": state, **cap}


# ---------------------------------------------------------------- metrics
def match_errors(matches: List[Dict], H: Dict[str, np.ndarray], keep) -> List[Tuple[str, str, float]]:
    """(cam_a, cam_b, two-view reprojection px) of every kept match under cam->common homographies."""
    out = []
    for m in matches:
        if not keep(m):
            continue
        a, b = m["cam_a"], m["cam_b"]
        Hab = np.linalg.inv(np.asarray(H[b], float)) @ np.asarray(H[a], float)
        e = two_view_reprojection(np.eye(3), Hab / Hab[2, 2], [m["uv_a"]], [m["uv_b"]])
        out.append((a, b, float(np.asarray(e).ravel()[0])))
    return out


def rms(v) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float("nan")


def summarise(errs, cams):
    return {"all": (rms([e for _, _, e in errs]), len(errs)),
            **{c: (rms([e for a, b, e in errs if c in (a, b)]), sum(c in (a, b) for a, b, _ in errs))
               for c in cams}}


def metrics(run: Dict, cams: List[str]) -> Dict:
    st = run["state"]
    Ht = st["joint_train"]["H_img_to_common"]
    train = lambda m: not m["test"] and m.get("pair_inlier", True)                    # noqa: E731
    return {
        "initial": summarise(match_errors(st["matches"], run["H0"], train), cams),
        "ba_fit": summarise(match_errors(st["matches"], Ht, train), cams),
        "heldout": summarise(match_errors(st["matches"], Ht,
                                          lambda m: m["test"] and not m.get("test_outlier")), cams),
        "heldout_incl_suspect": summarise(match_errors(st["matches"], Ht, lambda m: m["test"]), cams),
        "suspect": sum(bool(m.get("test") and m.get("test_outlier")) for m in st["matches"]),
    }


# ---------------------------------------------------------------- report
def tree_text(ref: str, parent: Dict[str, str], graph: Graph) -> List[str]:
    kids: Dict[str, List[str]] = {}
    for c, p in parent.items():
        kids.setdefault(p, []).append(c)
    lines = [ref]

    def walk(n, pre):
        ks = sorted(kids.get(n, []), key=lambda k: (-graph[n][k], k))
        for i, k in enumerate(ks):
            last = i == len(ks) - 1
            lines.append(f"{pre}{'└─' if last else '├─'} {k} ({graph[n][k]})")
            walk(k, pre + ("   " if last else "│  "))
    walk(ref, "")
    return lines


def draw(runs: Dict[str, Dict], isolated: List[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(runs), figsize=(11 * len(runs), 9))
    for ax, (name, r) in zip(np.atleast_1d(axs), runs.items()):
        ref, parent, g = r["ref"], r["parent"], r["graph"]
        kids: Dict[str, List[str]] = {}
        for c, p in parent.items():
            kids.setdefault(p, []).append(c)
        pos, x = {}, [0]

        def place(n):
            ks = sorted(kids.get(n, []), key=lambda k: (-g[n][k], k))
            if not ks:
                pos[n] = (x[0], -depth_of(parent, n))
                x[0] += 1
                return
            for k in ks:
                place(k)
            pos[n] = (sum(pos[k][0] for k in ks) / len(ks), -depth_of(parent, n))
        place(ref)
        for i, c in enumerate(isolated):
            pos[c] = (x[0] + 0.3 + i, 0)
        for c, p in parent.items():
            (x1, y1), (x2, y2), w = pos[p], pos[c], g[p][c]
            ax.plot([x1, x2], [y1, y2], color="#d62728" if w <= 4 else "#1f77b4", lw=1 + w / 1.5, zorder=1)
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, str(w), ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=2)
        for n, (px, py) in pos.items():
            fc = "#ffbf00" if n == ref else "#dddddd" if n in isolated else "#a6c8ec"
            ax.scatter([px], [py], s=1300, c=fc, edgecolors="#333", zorder=3)
            ax.text(px, py, n, ha="center", va="center", fontsize=9, zorder=4)
        md = max([depth_of(parent, c) for c in parent] or [0])
        ax.set_title(f"{name}  (max depth {md} steps)", fontsize=12)
        ax.axis("off")
    fig.text(0.01, 0.01, "gold = reference | grey = isolated | number = matches on the link | "
             "red link = 4 matches (weakest)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)


def report(project: str, group: str, runs: Dict, ms: Dict, cams: List[str], isolated: List[str]) -> str:
    f = lambda v: "nan" if not np.isfinite(v) else f"{v:.2f}"                       # noqa: E731
    a, b = VARIANTS
    L = [f"# Chaining tree comparison: {project} / {group}", "",
         "Both runs: unchanged `stage_solve` (pairwise homographies, bundle adjustment on all links, "
         "refit with all points), same clicks, same lens files, same held-out split. "
         "Only the starting guess `H0` differs.", "",
         "Errors are two-view reprojection RMS in undistorted pixels (same measure as the report's "
         "'BA held-out RMS'). `held-out` = held-out clicks under the train-only solution, excluding "
         "clicks flagged as gross errors; `initial` = train clicks under the chained H0, before BA.", "",
         f"Reference: **{runs[a]['ref']}**. Isolated (not solved): {', '.join(isolated) or 'none'}.", "",
         "## Overall", "",
         f"| metric | {a} | {b} |", "|---|---|---|"]
    for k, lab in [("initial", "initial (chained H0, train clicks)"), ("ba_fit", "BA fit (train clicks)"),
                   ("heldout", "**held-out**"), ("heldout_incl_suspect", "held-out incl. suspect clicks")]:
        (va, na), (vb, nb) = ms[a][k]["all"], ms[b][k]["all"]
        L.append(f"| {lab} | {f(va)} px (n={na}) | {f(vb)} px (n={nb}) |")
    L.append(f"| suspect held-out clicks | {ms[a]['suspect']} | {ms[b]['suspect']} |")
    L += ["", "## Per camera (matches touching the camera)", "",
          f"| camera | depth {a} | depth {b} | initial {a} | initial {b} | held-out {a} | held-out {b} | n held-out ({a} / {b}) |",
          "|---|---|---|---|---|---|---|---|"]
    for c in cams:
        da, db = depth_of(runs[a]["parent"], c), depth_of(runs[b]["parent"], c)
        L.append(f"| {c} | {da} | {db} | {f(ms[a]['initial'][c][0])} | {f(ms[b]['initial'][c][0])} | "
                 f"{f(ms[a]['heldout'][c][0])} | {f(ms[b]['heldout'][c][0])} | "
                 f"{ms[a]['heldout'][c][1]} / {ms[b]['heldout'][c][1]} |")
    for n in VARIANTS:
        L += ["", f"## Tree: {n}", "", "```", *tree_text(runs[n]["ref"], runs[n]["parent"], runs[n]["graph"]), "```"]
    L += ["", "Tree image: `trees.png`. Full solver outputs: `max_tree/joint.json`, `shortest_tree/joint.json`."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--group", default="group1")
    a = ap.parse_args()
    proj = HERE / "projects" / a.project
    src = proj / "out" / "groups" / a.group
    exp = proj / "experiments"
    for v in VARIANTS:
        if (exp / v).exists():
            sys.exit(f"{exp / v} already exists; move it away first (nothing is overwritten)")
    cfg = load_config(str(proj / "config.yaml"))
    comp = sorted(load_json(src / "joint.json")["main_component"])
    isolated = sorted(set(cfg["cameras"]) - set(comp))
    exp.mkdir(exist_ok=True)
    for v in VARIANTS:
        (exp / v).mkdir()
    setup_logging(cfg["log_level"], str(exp / "tree_compare.log"))

    runs = {v: run_variant(v, cfg, comp, src, exp / v) for v in VARIANTS}
    ms = {v: metrics(runs[v], comp) for v in VARIANTS}
    draw(runs, isolated, exp / "trees.png")
    (exp / "compare.md").write_text(report(a.project, a.group, runs, ms, comp, isolated), encoding="utf-8")
    for v in VARIANTS:
        print(f"{v:14s} initial {ms[v]['initial']['all'][0]:8.2f} px | BA fit {ms[v]['ba_fit']['all'][0]:6.2f} px"
              f" | held-out {ms[v]['heldout']['all'][0]:6.2f} px (n={ms[v]['heldout']['all'][1]})")
    print(f"report: {exp / 'compare.md'}")


if __name__ == "__main__":
    main()
