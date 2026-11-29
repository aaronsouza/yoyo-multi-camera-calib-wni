"""Would people seen by two cameras (step 2, groundmap/people_pairs.py) lower the error?

    python diagnostics/score_people.py

Uses the candidate pairs BEFORE anyone confirmed them (scoring only; the pipeline takes only
confirmed pairs).  Candidates with a median gap above 1 tile on the current map are left out.

A  hidden clicks: as score_shapes.py, every click is left out with its neighbours (1.5 tiles) and
   the gap between where the two cameras put it is measured (tiles), fitted with and without people.
B  hidden people: people from one half of the video fit the map, people from the other half are
   measured (and the other way round), compared with the clicks-only map; split by how far
   they are outside the clicked area.
Changes nothing in clicks/ or out/.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "diagnostics")]
warnings.filterwarnings("ignore")
import logging                                                          # noqa: E402
logging.disable(50)
import cv2                                                              # noqa: E402
import score_shapes as ss                                               # noqa: E402
from groundmap import people_pairs as pp                                # noqa: E402
from groundmap.assist.vggt import chain_init                            # noqa: E402
from groundmap.geometry import apply_homography as ap, as_points        # noqa: E402

SIGMAS = (8.0, 15.0)                     # assumed foot noise, px
F0 = ss.solve(ss.ms, "refine")
CANDS = [c for c in pp.build(ss.cfg, F0, ss.models) if c["median_gap"] <= 1.0]


def people(cands, sigma):
    out = []
    for c in cands:
        for s in c["samples"]:
            a, b = np.array([s["a"]]), np.array([s["b"]])
            out.append({"cam_a": c["cam_a"], "cam_b": c["cam_b"], "pair": (c["cam_a"], c["cam_b"]),
                        "uv_a": ss.models[c["cam_a"]].undistort_points(a)[0],
                        "uv_b": ss.models[c["cam_b"]].undistort_points(b)[0], "uv_a_dist": a[0], "uv_b_dist": b[0],
                        "track": f"people:{pp.pair_id(c)}@{s['tick']}", "index": -1, "source": "people",
                        "weight": ss.cfg["homography"]["click_sigma_px"] / sigma, "tick": s["tick"]})
    return out


def outside(F, m):
    """Tiles outside the clicked area (largest of the two cameras; negative inside)."""
    o = []
    for s in "ab":
        c = m["cam_" + s]
        P = [ap(F[c], as_points(q["uv_" + t]))[0] for q in ss.ms for t in "ab" if q["cam_" + t] == c]
        h = cv2.convexHull(np.array(P, np.float32))
        x = ap(F[c], as_points(m["uv_" + s]))[0]
        o.append(-cv2.pointPolygonTest(h, (float(x[0]), float(x[1])), True))
    return max(o)


CTR = [(ap(F0[m["cam_a"]], as_points(m["uv_a"])) + ap(F0[m["cam_b"]], as_points(m["uv_b"])))[0] / 2
       for m in ss.ms]


def job_a(i):
    tr = [q for j, q in enumerate(ss.ms) if j != i and np.linalg.norm(CTR[j] - CTR[i]) > 1.5]
    if chain_init(tr, ss.ref, ss.cams) is None:
        return i, None
    return i, [ss.gap(ss.solve(tr + extra, "refine"), ss.ms[i]) for extra in [[]] + [people(CANDS, s) for s in SIGMAS]]


def main():
    from multiprocessing import Pool
    n = sum(len(c["samples"]) for c in CANDS)
    print(f"{len(CANDS)} candidate pairs (median gap <= 1 tile), {n} key positions, "
          f"{sum(c['same_identity'] for c in CANDS)} pairs with the same re-id identity")
    cols = ["clicks"] + [f"+people {s:.0f}px" for s in SIGMAS]
    with Pool(6) as pool:
        res = sorted(pool.imap_unordered(job_a, range(len(ss.ms))))
    E = np.array([r for _, r in res if r is not None])
    print("\nA. hidden clicks (gap in tiles)")
    print(f"{'left out':32s}" + "".join(f"{k:>15s}" for k in cols))
    for i, r in res:
        if r is not None:
            m = ss.ms[i]
            print(f"{m['cam_a']}-{m['cam_b']} #{m['index'] + 1}".ljust(32) + "".join(f"{v:15.2f}" for v in r))
    for nm, f in (("median", np.median), ("mean", np.mean), ("worst", np.max)):
        print(nm.ljust(32) + "".join(f"{v:15.2f}" for v in f(E, 0)))

    print("\nB. hidden people: fit with one half of the video, measure the other half (gap in tiles)")
    mid = np.median([c["first_tick"] for c in CANDS])
    halves = [[c for c in CANDS if c["first_tick"] <= mid], [c for c in CANDS if c["first_tick"] > mid]]
    rows = []
    for k in (0, 1):
        test = people(halves[1 - k], 8.0)
        fits = [F0] + [ss.solve(ss.ms + people(halves[k], s), "refine") for s in SIGMAS]
        for m in test:
            rows.append([outside(F0, m)] + [ss.gap(F, m) for F in fits])
    R = np.array(rows)
    print(f"{'outside clicked area':32s}" + "".join(f"{k:>15s}" for k in cols) + "      n")
    for lo, hi in ((-99, 0), (0, 1), (1, 2), (2, 99)):
        q = R[(R[:, 0] > lo) & (R[:, 0] <= hi)]
        if len(q):
            lab = "inside" if lo < 0 else f"{lo}-{hi if hi < 99 else '...'} tiles out"
            print(f"  {lab:30s}" + "".join(f"{v:15.2f}" for v in np.median(q[:, 1:], 0)) + f"{len(q):7d}")
    print(f"  {'all (median)':30s}" + "".join(f"{v:15.2f}" for v in np.median(R[:, 1:], 0)) + f"{len(R):7d}")


if __name__ == "__main__":
    main()
