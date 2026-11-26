import json

import numpy as np
import pytest

from groundmap import geometry3d as g3
from groundmap import store
from groundmap.clicker import ClickSession
from groundmap.distortion import DistortionModel
from groundmap.geometry import apply_homography
from test_metric import camera, ground_to_img

MIRROR = np.diag([1.0, -1.0, 1.0])            # maps are drawn y-down, as in the real pipeline
HULL = np.array([[1.0, 1], [5, 1], [5, 5], [1, 5]]) * [1, -1]


class FakeMapper:
    """The part of GroundMapper that store.build uses, with exact maps and no noise samples."""

    def __init__(self):
        self.K = {"a": camera(), "b": camera(C=(8.0, 1.0, 3.0))}
        self.F = {c: MIRROR @ np.linalg.inv(ground_to_img(*k)) for c, k in self.K.items()}
        self.models = {c: DistortionModel((1280, 720)) for c in self.K}
        self.hull = {c: HULL for c in self.K}
        self.samples = {}

    def image_to_ground_many(self, c, uv, sigma):
        xy = apply_homography(self.F[c], np.asarray(uv, float))
        return xy, np.tile(1e-4 * np.eye(2), (len(xy), 1, 1)), np.ones(len(xy), bool)

    def see(self, c, x, y, h=0.0):
        K, R, t = self.K[c]
        p = K @ (R @ np.array([x, y, h]) + t)
        return (p[:2] / p[2]).tolist()


def scene():
    gm = FakeMapper()
    cams = {c: g3.camera_from_map(gm.F[c], gm.models[c].center, HULL) for c in gm.F}
    corners = [(3.0, 2.5), (3.5, 2.5), (3.5, 3.0)]
    clicks = {c: [{"type": "pillar", "points": [gm.see(c, *p) for p in corners],
                   "top": gm.see(c, *corners[0], 2.2)}] for c in gm.F}
    clicks["a"].append({"type": "wall", "points": [gm.see("a", 2, 4), gm.see("a", 4, 4)], "top": None})
    return gm, cams, clicks


def test_position_height_and_hidden_corner():
    gm, cams, clicks = scene()
    r = store.build(gm, cams, {"a": True, "b": True}, clicks)
    assert len(r) == 3
    for x in r:
        if x["type"] == "pillar":
            want = np.array([(3, 2.5), (3.5, 2.5), (3.5, 3), (3, 3)]) * [1, -1]
            assert np.allclose(x["base"], want, atol=1e-6)
            assert abs(x["height"] - 2.2) < 1e-4 and x["top_miss_deg"] < 1e-3
    wall = [x for x in r if x["type"] == "wall"][0]
    assert wall["height_assumed"] and abs(wall["height"] - 2.2) < 1e-4
    assert abs(wall["axis_angles_deg"][0]) < 1e-6
    tw = store.repeated(r)
    assert len(tw) == 1 and tw[0]["closest_corners"] < 1e-6


def test_wrong_top_click_is_flagged_and_failed_camera_gives_no_height():
    gm, cams, clicks = scene()
    clicks["a"][0]["top"][0] += 60
    r = store.build(gm, cams, {"a": True, "b": False}, clicks)
    a = [x for x in r if x["cam"] == "a" and x["type"] == "pillar"][0]
    b = [x for x in r if x["cam"] == "b"][0]
    assert a["top_miss_deg"] > 5 and "top_miss_deg" not in b and "3D check" in b["note"]
    assert "CHECK" in store.format_store({"items": r, "units": "tile", "seen_twice": []})


def test_outputs_are_written(tmp_path):
    gm, cams, clicks = scene()
    clicks["a"].append({"type": "box", "points": [gm.see("a", 2, 2), gm.see("a", 2.5, 2)], "top": None})
    r = store.build(gm, cams, {"a": True, "b": True}, clicks)
    assert store.write_obj(r, tmp_path / "m.obj") == 11          # two pillars (4 sides + lid) + one wall face
    v = [l.split() for l in (tmp_path / "m.obj").read_text().splitlines() if l.startswith("v ")]
    assert min(float(x[3]) for x in v) == 0 and abs(max(float(x[3]) for x in v) - 2.2) < 1e-3
    assert min(float(x[2]) for x in v) > 2                       # y is flipped back, so not mirrored
    store.plot_plan(r, cams, "tile", tmp_path / "p.png")
    store.plot_3d(r, cams, "tile", tmp_path / "q.png")
    img = store.draw_overlay(np.zeros((720, 1280, 3), np.uint8), cams["a"], gm.models["a"], r, "a")
    assert img.any() and (tmp_path / "p.png").exists() and (tmp_path / "q.png").exists()


def test_clicker_walls_mode():
    s = ClickSession("walls", ["a"], [(1280, 720)])
    s.set_wall_type("2")
    for p in ([10, 10], [20, 10], [20, 20]):
        s.add_point(0, p)
    s.want_top()
    s.add_point(0, [10, 2])                                      # finishes the item
    assert s.items == [{"type": "pillar", "points": [[10., 10.], [20., 10.], [20., 20.]],
                        "top": [10., 2.], "source": "manual"}]
    s.set_wall_type("1")
    s.add_point(0, [30, 30])
    s.finish_group()
    assert len(s.items) == 1 and "2" in s.message                # one point is not a wall
    s.add_point(0, [60, 30])
    s.finish_group()
    assert s.items[1]["type"] == "wall" and s.items[1]["top"] is None
    t = ClickSession("walls", ["a"], [(1280, 720)])
    t.load_json(json.loads(json.dumps(s.to_json())))
    assert t.items == s.items
    s.undo()                                                     # reopens the wall without its last point
    assert s.wall_type == "wall" and len(s.current) == 1
    s.undo()
    s.undo()                                                     # removes only the pillar's top
    assert s.wall_type == "pillar" and len(s.current) == 3 and s.items == []
    s.want_top()
    s.undo()
    assert not s.awaiting_top and len(s.current) == 3            # cancels the top request first
    s.finish_group()
    s.delete_nearest(0, [20, 20], 5)
    assert s.items == []


def test_top_needs_a_base_first():
    s = ClickSession("walls", ["a"], [(1280, 720)])
    s.want_top()
    assert not s.awaiting_top and s.message


@pytest.mark.parametrize("n", [2, 4])
def test_base_is_only_completed_from_three_corners(n):
    xy = np.arange(2.0 * n).reshape(n, 2)
    assert store.complete_base("box", xy) is xy


def test_unfinished_item_is_kept_on_quit_and_hints_are_never_saved(tmp_path):
    import cv2
    from groundmap.clicker import BAR_H, ClickerApp
    s = ClickSession("walls", ["a"], [(1280, 720)])
    app = ClickerApp(s, [np.zeros((720, 1280, 3), np.uint8)], tmp_path / "w.json")
    app.hints = [{"label": "pillar", "points": [[300, 300], [340, 310]]}]
    mouse = app._mouse(0)
    s.set_wall_type("2")
    for x, y in ((300, 300), (340, 310)):
        mouse(cv2.EVENT_LBUTTONDOWN, x, y + BAR_H, 0, None)
    assert app._draw(0).any()
    app.save()                                                   # plain save leaves the open item alone
    assert json.loads((tmp_path / "w.json").read_text())["items"] == [] and len(s.current) == 2
    app.save(quitting=True)
    d = json.loads((tmp_path / "w.json").read_text())
    assert len(d["items"]) == 1 and d["items"][0]["type"] == "pillar" and "hints" not in d
