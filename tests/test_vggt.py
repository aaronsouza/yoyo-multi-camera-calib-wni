import itertools
import json

import numpy as np

from groundmap.assist import vggt as V
from groundmap.geometry import apply_homography

W, H = 1920, 1080
IN = (518, 294)
CAMS = ["a", "b", "c"]
SCALE = 0.37                      # VGGT's scale is arbitrary


def look(C, target):
    C = np.asarray(C, float)
    z = np.array(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.c_[R, -R @ C]


def world(pose_noise=0.0, depth_noise=0.0, seed=0, n=5):
    """Three cameras over the floor z=0 and a fake VGGT output for all six image orders."""
    rng = np.random.default_rng(seed)
    K = np.array([[1300.0, 0, W / 2 - .5], [0, 1300.0, H / 2 - .5], [0, 0, 1]])
    Rt = {"a": look([0, -4, 3.0], (0, 3, 0)), "b": look([6, 2, 3.0], (0, 3, 0)),
          "c": look([-5, 5, 3.0], (0, 3, 0))}
    P = {c: K @ Rt[c] for c in CAMS}

    def proj(c, xy):
        X = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ P[c].T
        return X[:, :2] / X[:, 2:]

    S = V.input_transform((W, H), IN)
    gx, gy = np.meshgrid(np.arange(IN[0]), np.arange(IN[1]))
    grid = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]
    matches = []
    for a, b in itertools.combinations(CAMS, 2):
        X = rng.uniform([-1.2, 2], [1.2, 4.5], (n, 2))
        pa, pb = proj(a, X) + rng.normal(0, 1.0, (n, 2)), proj(b, X) + rng.normal(0, 1.0, (n, 2))
        matches += [{"cam_a": a, "cam_b": b, "uv_a": p, "uv_b": q, "label": f"{a}{b}{i}"}
                    for i, (p, q) in enumerate(zip(pa, pb))]
    runs = []
    for order in itertools.permutations(CAMS):
        r = {"order": list(order), "K": {}, "Rt": {}, "depth": {}}
        for c in CAMS:
            w = rng.normal(0, pose_noise, 3) if pose_noise else np.zeros(3)
            u, _, vt = np.linalg.svd(np.array([[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]]))
            R, t = Rt[c][:, :3], Rt[c][:, 3]
            r["K"][c] = S @ K
            r["Rt"][c] = np.c_[u @ vt @ R, SCALE * t]
            rays = grid @ np.linalg.inv(S @ K).T @ R          # unit z in the camera frame
            with np.errstate(divide="ignore"):
                z = -(-R.T @ t)[2] / rays[:, 2]
            z = np.where((z > 0) & (z < 40), z, 40.0)
            r["depth"][c] = SCALE * z.reshape(IN[::-1]) * (1 + rng.normal(0, depth_noise, IN[::-1]))
        runs.append(r)
    sq = [np.array([[0, 2], [.6, 2], [.6, 2.6], [0, 2.6]]),
          np.array([[.6, 2], [1.2, 2], [1.2, 2.6], [.6, 2.6]])]
    Hg = np.linalg.inv(P["a"][:, [0, 1, 3]])
    return (runs, matches, {"a": [proj("a", q) for q in sq]}, Hg, {c: (W, H) for c in CAMS},
            {c: S for c in CAMS}), proj


def test_perfect_vggt_gives_exact_floor_map():
    (runs, m, sq, Hg, sizes, to_in), proj = world()
    Hs, rms = V.run_homographies(runs[0], to_in, V._floor_px(m, sq))
    assert rms < 1e-2
    T = V.relative(Hs, "a")
    X = np.random.default_rng(3).uniform([-1, 2], [1, 4], (30, 2))
    for c in CAMS:
        assert np.abs(apply_homography(Hg @ T[c], proj(c, X)) - X).max() < 0.03
    e = V.square_errors(Hs["a"], sq["a"])
    assert e["angle_rms_deg"] < 0.5 and e["side_spread_pct"] < 1
    assert abs(e["tile"] - 0.6 * SCALE) < 0.01


def test_fit_recovers_map_from_clicks_alone():
    (_, m, _, Hg, sizes, _), proj = world(n=12)
    T = V.fit(m, V.chain_init(m, "a", CAMS), "a", sizes["a"], Hg)
    assert np.median(V.gaps(T, Hg, m)) < 0.02


def test_good_vggt_passes_and_wrong_vggt_fails():
    (runs, m, sq, Hg, sizes, to_in), _ = world(n=4, pose_noise=0.0005, depth_noise=0.002)
    r = V.score(runs, m, sq, Hg, "a", sizes, to_in, sigmas=(0.05,), radius=0.3)
    assert r["summary"]["guided"]["median"] < r["summary"]["clicks"]["median"] and r["passed"]
    (runs, m, sq, Hg, sizes, to_in), _ = world(n=4, pose_noise=0.15, depth_noise=0.2, seed=1)
    r = V.score(runs, m, sq, Hg, "a", sizes, to_in, sigmas=(0.5,), radius=0.3)
    assert not r["passed"] and r["order_disagreement"] > 0.1
    assert "FAIL" in V.format_score(r)


def test_raw_file_roundtrip(tmp_path):
    (runs, *_), _ = world()
    out = {f"{n}_{k}": np.stack([r[n][c] for c in r["order"]])
           for k, r in enumerate(runs) for n in ("K", "Rt", "depth")}
    np.savez(tmp_path / "x.npz", meta=json.dumps({"orders": [r["order"] for r in runs]}), **out)
    back, _ = V.load_runs(tmp_path / "x.npz")
    assert all(np.allclose(back[i]["Rt"][c], runs[i]["Rt"][c]) for i in range(6) for c in CAMS)


def test_input_transform_is_pixel_centre_exact():
    S = V.input_transform((W, H), IN)
    assert np.allclose(apply_homography(S, np.array([[-.5, -.5], [W - .5, H - .5]])),
                       [[-.5, -.5], [IN[0] - .5, IN[1] - .5]])


def test_too_few_testable_matches_is_undecided_not_a_pass():
    (runs, m, sq, Hg, sizes, to_in), _ = world(n=4)
    r = V.score(runs, m, sq, Hg, "a", sizes, to_in, sigmas=(0.5,), radius=50.0)
    assert not r["passed"] and r["verdict"].startswith("UNDECIDED") and len(r["not_testable"]) == 12
    V.format_score(r)


def test_no_gain_when_clicks_are_already_enough():
    (runs, m, sq, Hg, sizes, to_in), _ = world(n=6, pose_noise=0.0005, depth_noise=0.002)
    r = V.score(runs, m, sq, Hg, "a", sizes, to_in, sigmas=(0.05,), radius=0.3)
    assert not r["passed"]                            # improvement is below click noise
