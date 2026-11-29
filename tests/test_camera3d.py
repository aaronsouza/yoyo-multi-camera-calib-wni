import numpy as np
from scipy.spatial.transform import Rotation

from groundmap import camera3d as c3
from groundmap.geometry import apply_homography

CENTER = np.array([959.5, 539.5])
UP = np.array([0.0, 0.0, 1.0])


def look_at(C, target, f, roll_deg=0.0):
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, UP)
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    R = Rotation.from_rotvec([0, 0, np.radians(roll_deg)]).as_matrix() @ R
    return {"f": f, "R": R, "C": np.asarray(C, float), "c": CENTER, "up": UP}


def scene(seed=0):
    rng = np.random.default_rng(seed)
    cams = {"a": look_at([0, 0, 3.0], [0, 5, 0], 1100, 2),
            "b": look_at([6, 2, 3.4], [2, 6, 0], 1250, -4),
            "c": look_at([-3, 9, 2.8], [2, 4, 0], 1000, 6)}

    def seen(k, X):
        p = c3.project(k, X)
        return (p > [0, 0]).all(1) & (p < [1920, 1080]).all(1)

    matches, k = [], 0
    for a, b in (("a", "b"), ("a", "c"), ("b", "c")):
        n = 0
        while n < 12:
            X = np.r_[rng.uniform([-2, 2], [6, 9]), 0.0]
            if seen(cams[a], X[None])[0] and seen(cams[b], X[None])[0]:
                matches.append({"cam_a": a, "cam_b": b, "track": f"t{k}",
                                "uv_a": c3.project(cams[a], X[None])[0] + rng.normal(0, 1, 2),
                                "uv_b": c3.project(cams[b], X[None])[0] + rng.normal(0, 1, 2)})
                n += 1
                k += 1
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    shapes = []
    for cam, o in (("a", [1, 4]), ("b", [3, 5]), ("c", [1, 6])):
        P = np.c_[sq + o, np.zeros(4)]
        shapes.append((cam, "square", c3.project(cams[cam], P)))
    uprights = []
    for cam, o in (("a", [-1, 5]), ("a", [3, 6]), ("b", [1, 7]), ("c", [4, 5])):
        X = np.c_[np.tile(o, (8, 1)), np.linspace(0, 2.5, 8)]
        uprights.append((cam, c3.project(cams[cam], X)))
    return cams, matches, shapes, uprights


def perturbed(cams, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for c, k in cams.items():
        dR = Rotation.from_rotvec(rng.normal(0, 0.03, 3)).as_matrix()
        out[c] = dict(k, f=k["f"] * 1.1, R=k["R"] @ dR, C=k["C"] + rng.normal(0, 0.2, 3))
    out["a"] = dict(out["a"], C=np.r_[cams["a"]["C"][:2], out["a"]["C"][2]])   # gauge: x, y of the reference
    return out


def test_recovers_cameras_from_matches_squares_and_uprights():
    cams, matches, shapes, uprights = scene()
    # the reference heading is a gauge: start it at the truth
    init = perturbed(cams)
    yaw_fix = cams["a"]["R"]
    init["a"] = dict(init["a"], R=yaw_fix @ Rotation.from_rotvec([0.02, -0.02, 0]).as_matrix())
    fit = c3.fit_cameras(init, "a", matches, shapes, uprights)
    for c, k in cams.items():
        assert abs(fit.cams[c]["f"] / k["f"] - 1) < 0.02, c
        assert np.linalg.norm(fit.cams[c]["C"] - k["C"]) < 0.08, c
        # floor maps agree on the floor
        g = np.array([[0, 3], [3, 6], [1, 8.0]])
        uv = c3.project(k, np.c_[g, np.zeros(3)])
        assert np.abs(apply_homography(fit.maps()[c], uv) - g).max() < 0.05, c
    assert fit.stats["matches"]["rms"] < 1.6 and fit.stats["uprights"]["rms"] < 1.0


def test_projection_backprojection_and_angles():
    k = look_at([1, 2, 3.0], [1, 7, 0], 1100, 5)
    X = np.array([[0.5, 5, 0], [2, 6, 0.0]])
    assert np.allclose(c3.backproject(k, c3.project(k, X)), X[:, :2])
    assert np.allclose(apply_homography(c3.floor_map(k), c3.project(k, X)), X[:, :2])
    tilt, roll = c3.tilt_roll_deg(k)
    assert abs(tilt - np.degrees(np.arctan2(3, 5))) < 1e-6 and abs(abs(roll) - 5) < 1e-6
    r, p = c3.rp_of_up(c3.geocalib_up(0.1, -0.4))
    assert np.allclose([r, p], [0.1, -0.4])


def test_geocalib_prior_pulls_an_unconstrained_focal():
    cams, matches, shapes, uprights = scene()
    init = perturbed(cams)
    init["a"] = dict(init["a"], R=cams["a"]["R"])
    few = [m for m in matches if "c" not in (m["cam_a"], m["cam_b"])]
    pri = {"a": {"f": 1500.0, "f_sigma": 5.0, "roll": 0.0, "pitch": 0.0, "roll_sigma": 10, "pitch_sigma": 10}}
    free = c3.fit_cameras({c: init[c] for c in "ab"}, "a", few, [s for s in shapes if s[0] != "c"])
    pulled = c3.fit_cameras({c: init[c] for c in "ab"}, "a", few, [s for s in shapes if s[0] != "c"],
                            priors=pri)
    assert abs(pulled.cams["a"]["f"] - 1500) < abs(free.cams["a"]["f"] - 1500)
    assert "geocalib" in pulled.stats
