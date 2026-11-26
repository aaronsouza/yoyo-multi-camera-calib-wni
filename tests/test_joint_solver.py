import numpy as np

from groundmap import joint_solver as js
from groundmap.distortion import DivisionModel
from groundmap.geometry import apply_homography
from groundmap.homography import dlt_homography

SIZE = (1280, 720)


def cam_homographies():
    """Ground (metres) -> image homographies for three synthetic cameras."""
    def H_of(f, yaw, tilt, C):
        K = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1.0]])
        cy, sy = np.cos(yaw), np.sin(yaw)
        ct, st = np.cos(tilt), np.sin(tilt)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        R = Rx @ Rz
        t = -R @ C
        return K @ np.c_[R[:, 0], R[:, 1], t]
    return {"a": H_of(700, 0.2, 2.3, np.array([0, -3, 3.0])),
            "b": H_of(650, -0.3, 2.2, np.array([3, -3.5, 3.0])),
            "c": H_of(720, 0.1, 2.4, np.array([1.5, -4, 3.2]))}


def make_matches(Hs, pairs, n=20, noise=1.0, seed=0, shared=0):
    rng = np.random.default_rng(seed)
    matches, truth = [], {}
    tid = 0
    for a, b in pairs:
        cnt = 0
        while cnt < n:
            X = rng.uniform([-2, 0], [5, 6], (1, 2))
            ua, ub = apply_homography(Hs[a], X), apply_homography(Hs[b], X)
            ok = all((0 < u[0, 0] < SIZE[0]) and (0 < u[0, 1] < SIZE[1]) for u in (ua, ub))
            if not ok:
                continue
            ua = ua + noise * rng.standard_normal(2)
            ub = ub + noise * rng.standard_normal(2)
            matches.append({"cam_a": a, "cam_b": b, "uv_a": ua, "uv_b": ub, "uv_a_dist": ua,
                            "uv_b_dist": ub, "track": f"t{tid}"})
            truth[f"t{tid}"] = X[0]
            tid += 1
            cnt += 1
    return matches, truth


def test_graph_components_and_reference():
    g = js.overlap_graph(["a", "b", "c", "d"], {("a", "b"): 10, ("b", "c"): 8, ("a", "d"): 2})
    comps = js.connected_components(g)
    assert comps[0] == ["a", "b", "c"] and comps[1] == ["d"]
    assert js.choose_reference(g, comps[0]) == "b"
    assert js.choose_reference(g, comps[0], "a") == "a"
    assert js.choose_reference(g, comps[0], "d") == "b"


def test_chain_and_loop_closure_exact():
    Hs = cam_homographies()
    pair_H = {("a", "b"): Hs["b"] @ np.linalg.inv(Hs["a"]),
              ("b", "c"): Hs["c"] @ np.linalg.inv(Hs["b"]),
              ("a", "c"): Hs["c"] @ np.linalg.inv(Hs["a"])}
    g = js.overlap_graph(list(Hs), {k: 10 for k in pair_H})
    H = js.chain_to_reference("a", g, pair_H)
    for c in Hs:
        expect = Hs["a"] @ np.linalg.inv(Hs[c])
        assert np.allclose(H[c] / H[c][2, 2], expect / expect[2, 2], atol=1e-8)
    loops = js.loop_closures(g, pair_H, {"a": np.array([[100.0, 100], [600, 400]])})
    assert len(loops) == 1 and loops[0]["max_px"] < 1e-6


def test_bundle_adjust_beats_chaining_with_noise():
    Hs = cam_homographies()
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    matches, truth = make_matches(Hs, pairs, n=25, noise=1.5, seed=1)
    obs, keys = js.build_observations(matches)
    pair_H = {}
    for a, b in pairs:
        ms = [m for m in matches if (m["cam_a"], m["cam_b"]) == (a, b)]
        pair_H[(a, b)] = dlt_homography([m["uv_a"][0] if np.ndim(m["uv_a"]) > 1 else m["uv_a"] for m in ms],
                                        [m["uv_b"][0] if np.ndim(m["uv_b"]) > 1 else m["uv_b"] for m in ms])
    g = js.overlap_graph(list(Hs), {p: 25 for p in pairs})
    Hinit = js.chain_to_reference("a", g, pair_H)
    res = js.bundle_adjust(obs, Hinit, "a", loss="linear")
    assert res.success
    # compare camera c -> a mapping with the truth on a ground grid
    Xg = np.stack(np.meshgrid(np.linspace(0, 4, 6), np.linspace(1, 5, 6)), -1).reshape(-1, 2)
    uc = apply_homography(Hs["c"], Xg)
    ua_true = apply_homography(Hs["a"], Xg)
    e_ba = np.linalg.norm(apply_homography(res.H["c"], uc) - ua_true, axis=1)
    e_ch = np.linalg.norm(apply_homography(Hinit["c"], uc) - ua_true, axis=1)
    assert np.sqrt(np.mean(e_ba ** 2)) <= np.sqrt(np.mean(e_ch ** 2)) * 1.05
    assert np.sqrt(np.mean(e_ba ** 2)) < 3.0
    rms = res.rms_by_camera()
    assert all(v < 2.5 for v in rms.values())


def test_bundle_adjust_with_huber_handles_outlier():
    Hs = cam_homographies()
    pairs = [("a", "b"), ("a", "c")]
    matches, _ = make_matches(Hs, pairs, n=20, noise=1.0, seed=2)
    matches[0]["uv_b"] = matches[0]["uv_b"] + 60.0
    obs, _ = js.build_observations(matches)
    g = js.overlap_graph(list(Hs), {p: 20 for p in pairs})
    pair_H = {("a", "b"): Hs["b"] @ np.linalg.inv(Hs["a"]), ("a", "c"): Hs["c"] @ np.linalg.inv(Hs["a"])}
    Hinit = js.chain_to_reference("a", g, pair_H)
    res = js.bundle_adjust(obs, Hinit, "a", loss="huber", f_scale=2.0)
    e = np.linalg.norm(res.residuals, axis=1)
    assert e[1] > 20          # outlier keeps a large residual (index 1 = cam b obs of match 0)
    assert np.median(e) < 2.0


def test_bundle_adjust_optimises_lambda():
    Hs = cam_homographies()
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    true_lam = {"a": -0.25, "b": -0.3, "c": -0.2}
    models_true = {c: DivisionModel(l, SIZE) for c, l in true_lam.items()}
    matches, _ = make_matches(Hs, pairs, n=25, noise=0.5, seed=4)
    for m in matches:
        m["uv_a_dist"] = models_true[m["cam_a"]].distort_points(m["uv_a"])[0]
        m["uv_b_dist"] = models_true[m["cam_b"]].distort_points(m["uv_b"])[0]
    # start from slightly wrong lambdas
    models0 = {c: DivisionModel(l + 0.05, SIZE) for c, l in true_lam.items()}
    for m in matches:
        m["uv_a"] = models0[m["cam_a"]].undistort_points(m["uv_a_dist"])[0]
        m["uv_b"] = models0[m["cam_b"]].undistort_points(m["uv_b_dist"])[0]
    # straight lines per camera (ground lines projected)
    lines = {}
    for c in Hs:
        pl = []
        for y in [1.0, 2.0, 3.0, 4.0]:
            X = np.c_[np.linspace(-1, 4, 15), np.full(15, y)]
            u = apply_homography(Hs[c], X)
            u = u[(u[:, 0] > 0) & (u[:, 0] < SIZE[0]) & (u[:, 1] > 0) & (u[:, 1] < SIZE[1])]
            if len(u) >= 5:
                pl.append(models_true[c].distort_points(u))
        lines[c] = pl
    obs, _ = js.build_observations(matches)
    pair_H = {}
    for a, b in pairs:
        ms = [m for m in matches if (m["cam_a"], m["cam_b"]) == (a, b)]
        pair_H[(a, b)] = dlt_homography(np.array([m["uv_a"] for m in ms]).reshape(-1, 2),
                                        np.array([m["uv_b"] for m in ms]).reshape(-1, 2))
    g = js.overlap_graph(list(Hs), {p: 25 for p in pairs})
    Hinit = js.chain_to_reference("a", g, pair_H)
    res = js.bundle_adjust(obs, Hinit, "a", loss="linear", optimize_lambda=True,
                           models=models0, polylines=lines)
    for c, l in true_lam.items():
        assert abs(res.lambdas[c] - l) < 0.02
