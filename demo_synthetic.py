"""Synthetic end-to-end demo.

    python demo_synthetic.py                       # 3 overlapping cameras
    python demo_synthetic.py --disconnect main_entry   # one camera sees a different room
    python demo_synthetic.py --root out/synthetic_demo --seed 3 --no-validate

Generates 3 virtual cameras (pinhole + division-model distortion) over a tiled
floor, synthesises noisy clicks (including bad clicks) in the same JSON format
the clicker writes, runs every pipeline stage and prints recovered-vs-true error.
"""
import argparse

from groundmap.demo import run_demo

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="out/synthetic_demo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disconnect", default=None, help="camera to move to a separate room")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    run_demo(a.root, a.seed, a.disconnect, validate=not a.no_validate)
