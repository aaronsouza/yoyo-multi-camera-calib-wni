"""Export one tree_compare variant so viewer/click_map.py can open it.

    python experiments/export_variant.py --project store22 --variant shortest_tree [--view]

Reads  projects/<p>/experiments/<variant>/joint.json, projects/<p>/out/distortion/ (lens files, copied).
Writes only projects/<p>/experiments/<variant>_view/{out/distortion, export/}; refuses if that folder exists.
Pairs with their own clicks use H_direct (as in the normal export); the variant's bundle adjustment
only changes the derived (BA) pairs.
"""
from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ccm.export import derive, export, matrix_text  # noqa: E402
from core.io_utils import load_config, load_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--variant", default="shortest_tree")
    ap.add_argument("--view", action="store_true", help="open the click window afterwards")
    a = ap.parse_args()
    proj = HERE / "projects" / a.project
    exp = proj / "experiments"
    dst = exp / f"{a.variant}_view"
    if dst.exists():
        sys.exit(f"{dst} already exists; move it away first (nothing is overwritten)")
    cfg = load_config(str(proj / "config.yaml"))
    state = load_json(exp / a.variant / "joint.json")
    cams = sorted(cfg["cameras"])
    comp = sorted(state["main_component"])
    graph = {c: dict(state["graph"].get(c, {})) for c in cams}
    counts = {tuple(k.split("__")): n for k, n in state["pair_counts"].items()}
    res = {"cameras": cams, "counts": counts, "min_matches": int(cfg["homography"]["min_matches"]),
           "graph": graph, "groups": [{"cameras": comp, "dir": str(exp / a.variant), "state": state}],
           "isolated": [c for c in cams if c not in comp]}

    shutil.copytree(proj / "out" / "distortion", dst / "out" / "distortion")
    sub = copy.deepcopy(cfg)
    sub["out_dir"] = str(dst / "out")
    ex = export(sub, res, derive(res, sub))
    print(matrix_text(res, derive(res, sub)))
    print(f"\nexport: {ex}")
    if a.view:
        subprocess.run([sys.executable, str(HERE / "viewer" / "click_map.py"), "--config", str(ex / "config.yaml"),
                        "--frames", cfg["frames_dir"]], check=False)


if __name__ == "__main__":
    main()
