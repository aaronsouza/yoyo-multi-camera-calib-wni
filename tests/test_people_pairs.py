import numpy as np

from groundmap import joint_solver as js
from groundmap import people_pairs as pp


def test_foot_filter():
    size = (1920, 1080)
    assert pp.foot_ok([100, 100, 160, 300, 0.9], size, {})
    assert not pp.foot_ok([100, 100, 160, 1078, 0.9], size, {})       # cut by the bottom edge
    assert not pp.foot_ok([100, 200, 200, 300, 0.9], size, {})        # cut by a counter: too wide
    assert not pp.foot_ok([100, 100, 160, 300, 0.2], size, {})        # unsure detection


def test_candidates_pair_the_walker_and_take_spaced_slow_moments():
    t = np.arange(0, 60)
    walk = np.c_[t * 0.05, np.full(len(t), 2.0)]                     # 0.5 tile/s along x
    other = walk + [0, 5.0]
    feet = {"a": {"p": (t, np.zeros((60, 2)), walk), "q": (t, np.zeros((60, 2)), other)},
            "b": {"r": (t, np.zeros((60, 2)), walk + 0.05), "s": (t, np.zeros((60, 2)), other + 0.05)}}
    o = {"max_gap": 1.0, "spacing": 0.75, "max_per_pair": 8, "max_speed": 1.5, "min_common_ticks": 10}
    C = pp.candidates(feet, {}, o)
    assert {(c["track_a"], c["track_b"]) for c in C} == {("p", "r"), ("q", "s")}
    s = pp.key_positions(C[0], feet["a"][C[0]["track_a"]], feet["b"][C[0]["track_b"]], o)
    xs = sorted(x["tick"] * 0.05 for x in s)
    assert len(s) >= 3 and np.all(np.diff(xs) >= 0.75 - 1e-9)


def test_people_points_weigh_less_in_the_joint_fit():
    m = {"cam_a": "a", "cam_b": "b", "uv_a": [0, 0], "uv_b": [1, 1], "uv_a_dist": [0, 0],
         "uv_b_dist": [1, 1], "track": "x", "weight": 0.2}
    obs, _ = js.build_observations([m, dict(m, track="y", weight=1.0)])
    assert [o.weight for o in obs] == [0.2, 0.2, 1.0, 1.0]
