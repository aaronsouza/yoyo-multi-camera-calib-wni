import cv2
import numpy as np
import pytest

from groundmap.clicker import ClickSession, ImageView, refine_subpixel

SZ = (1920, 1080)


def test_pairs_alternate_and_undo():
    s = ClickSession("pairs", ["a", "b"], [SZ, SZ])
    assert s.expected_cam() == 0
    assert "expected" in s.add_point(1, (5, 5))          # wrong window is refused
    s.add_point(0, (10, 10))
    assert s.expected_cam() == 1
    s.add_point(1, (20, 20))
    assert len(s.items) == 1 and s.items[0]["a"] == [10, 10]
    s.undo()                                          # re-opens the match without b
    assert not s.items and s.current == [(0, [10.0, 10.0])]
    s.undo()
    assert not s.current


def test_delete_nearest_match():
    s = ClickSession("pairs", ["a", "b"], [SZ, SZ])
    for i in range(3):
        s.add_point(0, (100 * i, 100))
        s.add_point(1, (50 * i, 300))
    assert "no point" in s.delete_nearest(1, (500, 500), 20)
    s.delete_nearest(1, (52, 298), 20)            # hover over match 2 in camera b
    assert [it["a"] for it in s.items] == [[0, 100], [200, 100]]


def test_metric_autofinish_and_type_switch():
    s = ClickSession("metric", ["a"], [SZ])
    s.set_metric_type("2")
    for p in [(0, 0), (10, 0), (10, 10)]:
        s.add_point(0, p)
    assert not s.items
    s.set_metric_type("1")                            # blocked mid-constraint
    assert s.metric_type == "square"
    s.add_point(0, (0, 10))
    assert s.items[0]["type"] == "square" and len(s.items[0]["points"]) == 4


def test_lines_need_three_points_and_roundtrip():
    s = ClickSession("lines", ["a"], [SZ])
    s.add_point(0, (1, 1))
    s.add_point(0, (2, 2))
    assert "3" in s.finish_group()
    s.add_point(0, (3, 3))
    s.finish_group()
    d = s.to_json()
    s2 = ClickSession("lines", ["a"], [SZ])
    s2.load_json(d)
    assert s2.items[0]["points"] == s.items[0]["points"]


def test_collinear_and_cluster_warnings():
    s = ClickSession("pairs", ["a", "b"], [SZ, SZ])
    for i in range(6):
        s.add_point(0, (100 + 100 * i, 500))
        s.add_point(1, (300 + 3 * i, 400 + 2 * i))
    w = " ".join(s.warnings())
    assert "collinear" in w and "clustered" in w


def test_proposals_are_reviewed_one_by_one():
    s = ClickSession("pairs", ["a", "b"], [SZ, SZ])
    s.load_proposals([{"a": [1, 2], "b": [3, 4], "source": "sift", "score": 0.9},
                      {"a": [5, 6], "b": [7, 8], "source": "sift", "score": 0.4}])
    s.accept_pending()
    s.reject_pending()
    assert len(s.items) == 1 and s.items[0]["confirmed_by_user"] and "score" not in s.items[0]
    assert len(s.rejected) == 1 and not s.pending
    out = s.to_json()
    assert out["matches"][0]["source"] == "sift"
    s.undo()                                          # accepted proposal goes back to review
    assert len(s.pending) == 1 and not s.items


def test_people_and_tiles():
    s = ClickSession("people", ["a"], [SZ])
    s.add_point(0, (100, 50))
    s.add_point(0, (100, 300))
    assert s.items[0] == {"head": [100, 50], "foot": [100, 300], "source": "manual"}
    t = ClickSession("tiles", ["a"], [SZ], tile_shape=(2, 3))
    for i in range(6):
        t.add_point(0, (i, i))
    assert t.items[0]["rows"] == 2 and t.items[0]["cols"] == 3


def test_view_transform_roundtrip_and_zoom_anchor():
    v = ImageView((1920, 1080), (1280, 720))
    u, w = v.to_image(300, 200)
    assert np.allclose(v.to_window(u, w), (300, 200))
    v.zoom(2.0, 300, 200)
    assert np.allclose(v.to_image(300, 200), (u, w))   # point under cursor stays fixed
    M = v.matrix()
    assert np.allclose(M @ np.r_[u, w, 1], (300, 200))


def test_subpixel_refines_checkerboard_corner():
    img = np.zeros((200, 200), np.uint8)
    img[:100, :100] = 255
    img[100:, 100:] = 255
    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    p, ok = refine_subpixel(img, (101.8, 98.6))
    assert ok and np.allclose(p, (99.5, 99.5), atol=0.3)
    p2, ok2 = refine_subpixel(np.full((200, 200), 128, np.uint8), (50.0, 50.0))
    assert p2 == [50.0, 50.0]


@pytest.mark.parametrize("zoom", [1.0, 2.5])
def test_click_is_drawn_where_the_mouse_was(zoom):
    """Regression: the status bar above the image must not offset clicks."""
    from groundmap.clicker import BAR_H, ClickerApp
    img = np.full((1080, 1920, 3), 90, np.uint8)
    s = ClickSession("lines", ["a"], [SZ])
    app = ClickerApp(s, [img], "unused.json", subpix=False, window_size=(1280, 720))
    app.views[0].zoom(zoom, 300, 200)
    x, y = 640, 400                                   # window coordinates incl. the bar
    app._mouse(0)(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    canvas = app._draw(0)
    assert canvas.shape[0] == 720 + BAR_H
    assert tuple(canvas[y, x]) == (255, 255, 255)     # current point marker centre
    app._mouse(0)(cv2.EVENT_LBUTTONDOWN, 100, BAR_H - 5, 0, None)   # click on the bar
    assert len(s.current) == 1


def test_square_drawn_closed_and_condition_count():
    from groundmap.clicker import BAR_H, ClickerApp
    img = np.full((1080, 1920, 3), 90, np.uint8)
    s = ClickSession("metric", ["a"], [SZ])
    s.set_metric_type("2")
    for p in [(300, 300), (900, 300), (900, 750), (300, 750)]:
        s.add_point(0, p)
    assert "4 conditions" in " ".join(s.warnings())
    app = ClickerApp(s, [img], "unused.json", subpix=False, window_size=(1280, 720))
    canvas = app._draw(0)
    x, y = app.views[0].to_window(300, 525)           # middle of the 4th (closing) side
    patch = canvas[int(y) + BAR_H, int(x) - 3:int(x) + 4]
    assert (patch != 90).any()
    for p in [(1000, 300), (1500, 300), (1500, 750), (1000, 750)]:
        s.add_point(0, p)
    assert not s.warnings()


def test_mode_validation():
    with pytest.raises(ValueError):
        ClickSession("pairs", ["a"], [SZ])
    with pytest.raises(ValueError):
        ClickSession("bogus", ["a"], [SZ])
