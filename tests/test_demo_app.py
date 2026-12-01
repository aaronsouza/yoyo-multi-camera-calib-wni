"""Demo app (app/): exact click <-> frame-pixel mapping and click files in the clicker's format."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
view = pytest.importorskip("view")
store = pytest.importorskip("store")

from groundmap.io_utils import load_config  # noqa: E402
from groundmap.pipeline import load_matches, load_models  # noqa: E402


@pytest.mark.parametrize("zoom,c", [(1, None), (2, (300.0, 200.0)), (4, (1900.0, 1000.0)), (8, (17.3, 5.1))])
def test_display_roundtrip(zoom, c):
    vp = view.Viewport(1920, 1080, 900, zoom, *(c or (None, None)))
    p = np.array([[0.0, 0.0], [123.4, 567.8], [1919.0, 1079.0], [960.25, 540.75]])
    q = np.array([vp.to_image(*d) for d in vp.to_display(p)])
    assert np.allclose(q, p, atol=1e-9)


@pytest.mark.parametrize("zoom,c", [(1, None), (3, (700.0, 400.0)), (6, (705.0, 395.0))])
def test_rendered_pixels_match_mapping(zoom, c):
    """A blob at a known frame point appears where to_display says, and maps back to it."""
    W, H, u, v = 1920, 1080, 703.37, 401.82
    ys, xs = np.mgrid[0:H, 0:W]
    img = (255 * np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * 6.0 ** 2))).astype(np.float32)
    vp = view.Viewport(W, H, 1000, zoom, *(c or (None, None)))
    out = vp.render(img).astype(float)
    m = out > 0.2 * out.max()
    yy, xx = np.nonzero(m)
    w = out[m]
    cd = np.array([(xx * w).sum() / w.sum(), (yy * w).sum() / w.sum()])
    assert np.allclose(cd, vp.to_display([[u, v]])[0], atol=0.15)
    assert np.allclose(vp.to_image(*cd), (u, v), atol=0.15 / vp.scale + 0.05)


def test_click_rescaled_when_browser_draws_smaller():
    vp = view.Viewport(1920, 1080, 1000, 2, 500.0, 500.0)
    full = vp.click_to_image({"x": 400, "y": 300, "width": vp.disp_w, "height": vp.disp_h})
    half = vp.click_to_image({"x": 200, "y": 150, "width": vp.disp_w / 2, "height": vp.disp_h / 2})
    assert np.allclose(full, half) and np.allclose(full, vp.to_image(400, 300))


def test_pan_stays_inside_frame():
    vp = view.Viewport(1920, 1080, 1000, 4)
    for _ in range(20):
        vp.pan(1, 1)
    x0, y0 = vp.origin()
    assert np.isclose(x0 + 1920 / 4, 1920) and np.isclose(y0 + 1080 / 4, 1080)


def _project(tmp_path):
    (tmp_path / "frames").mkdir()
    for c in ("camB", "camA"):
        cv2.imwrite(str(tmp_path / "frames" / f"{c}.png"), np.zeros((80, 100, 3), np.uint8))
    (tmp_path / "config.yaml").write_text("cameras:\n  camA: camA.png\n  camB: camB.png\n", encoding="utf-8")
    return load_config(str(tmp_path / "config.yaml"))


def test_pair_file_order_whatever_the_screen_order(tmp_path):
    """Selecting B left / A right still stores a <-> camA, b <-> camB, as the solver expects."""
    cfg = _project(tmp_path)
    sizes = {"camA": (100, 80), "camB": (100, 80)}
    s = store.pair_session(cfg, "camB", "camA", sizes)
    assert s.cams == ["camA", "camB"]
    store.add_match(s, {"camB": [10.0, 20.0], "camA": [30.0, 40.0]})
    store.save_session(cfg, s)
    d = json.loads((tmp_path / "clicks" / "pairs_camA__camB.json").read_text())
    assert d["cameras"] == ["camA", "camB"]
    assert d["matches"][0]["a"] == [30.0, 40.0] and d["matches"][0]["b"] == [10.0, 20.0]
    m = load_matches(cfg, load_models(cfg))[0]
    assert (m["cam_a"], m["cam_b"]) == ("camA", "camB")
    assert np.allclose(m["uv_a_dist"], [30, 40]) and np.allclose(m["uv_b_dist"], [10, 20])
    s2 = store.pair_session(cfg, "camA", "camB", sizes)          # reload: same content
    assert s2.items[0]["a"] == [30.0, 40.0]


def _video(path, n=40, fps=10.0, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        im = np.zeros((size[1], size[0], 3), np.uint8)
        im[:, : 4 * i + 2] = 255                     # the white band width encodes the frame number
        w.write(im)
    w.release()


def _band_frame(rgb):
    return int(round(((rgb[:, :, 0] > 127).mean(0) > 0.5).sum() - 2) / 4)


def test_new_project_from_videos(tmp_path):
    vd = tmp_path / "vids"
    vd.mkdir()
    for c in ("camX", "camY"):
        _video(vd / f"{c}.avi")
    vids = store.list_videos(str(vd))
    assert [v.name for v in vids] == ["camX.avi", "camY.avi"]
    info = store.video_info(str(vids[0]))
    assert info["ok"] and info["frames"] == 40 and abs(info["fps"] - 10) < 1e-6
    assert _band_frame(store.read_video_frame(str(vids[0]), 23)) == 23     # seeking is frame-exact
    idx = {"camX": store.frame_index(info, 2.0), "camY": store.frame_index(info, 2.0, 0.5)}
    assert idx == {"camX": 20, "camY": 25}
    cfgp = store.create_project("my store!", {"camX": str(vids[0]), "camY": str(vids[1])}, idx,
                                root=tmp_path / "results", lsd=False)
    assert cfgp == tmp_path / "results" / "my_store" / "config.yaml"
    cfg = load_config(str(cfgp))
    assert sorted(cfg["cameras"]) == ["camX", "camY"] and cfg["assist"]["lines"]["enabled"]
    for c in ("camX", "camY"):
        im = cv2.imread(str(Path(cfg["frames_dir"]) / f"{c}.png"))
        assert _band_frame(im[:, :, ::-1]) == idx[c]
    src = json.loads((cfgp.parent / "frames" / "source.json").read_text())
    assert src["camY"]["frame"] == 25 and src["camY"]["video"].endswith("camY.avi")
    with pytest.raises(FileExistsError):                                     # never overwrites
        store.create_project("my store!", {"camX": str(vids[0]), "camY": str(vids[1])}, idx,
                             root=tmp_path / "results", lsd=False)


def test_lines_review_saved_like_the_clicker(tmp_path):
    cfg = _project(tmp_path)
    props = [{"points": [[1, 1], [5, 5], [9, 9]], "source": "lsd", "score": 0.9},
             {"points": [[1, 9], [5, 5], [9, 1]], "source": "lsd", "score": 0.5}]
    pf = Path(cfg["proposals_dir"]) / "lines_camA.json"
    pf.parent.mkdir(parents=True)
    pf.write_text(json.dumps({"mode": "lines", "cameras": ["camA"], "proposals": props}), encoding="utf-8")
    s = store.lines_session(cfg, "camA", (100, 80))
    s.accept_pending()
    store.save_session(cfg, s)
    s.reject_pending()
    store.save_session(cfg, s)
    store.save_session(cfg, s)                                   # saving again must not duplicate
    d = json.loads((tmp_path / "clicks" / "lines_camA.json").read_text())
    assert d["polylines"] == [props[0]["points"]] and d["sources"] == ["lsd"]
    p = json.loads(pf.read_text())
    assert p["proposals"] == [] and len(p["rejected"]) == 1


def test_free_project_name(tmp_path):
    assert store.free_project_name("my store", tmp_path) == "my_store"
    for n in ("my_store", "my_store_2"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "config.yaml").write_text("cameras: {}\n")
    assert store.free_project_name("my store", tmp_path) == "my_store_3"


def test_new_project_from_frames(tmp_path):
    src = tmp_path / "stills"
    src.mkdir()
    a = np.zeros((60, 90, 3), np.uint8)
    a[10:20, 30:40] = 200
    cv2.imwrite(str(src / "front door.png"), a)
    cv2.imwrite(str(src / "till.jpg"), np.full((50, 70, 3), 90, np.uint8))
    (src / "notes.txt").write_text("not an image")
    imgs = store.list_images(str(src))
    assert [p.name for p in imgs] == ["front door.png", "till.jpg"]
    assert store.image_info(str(imgs[0])) == {"ok": True, "width": 90, "height": 60}
    cfgp = store.create_project_from_images("shop", {"front_door": str(imgs[0]), "till": str(imgs[1])},
                                            root=tmp_path / "results", lsd=False)
    cfg = load_config(str(cfgp))
    assert cfg["cameras"] == {"front_door": "front_door.png", "till": "till.jpg"}
    out = cv2.imread(str(Path(cfg["frames_dir"]) / "front_door.png"))
    assert np.array_equal(out, a)                                         # copied unchanged
    assert "people" not in (cfg["assist"] or {}) or not cfg["assist"]["people"].get("footage")
    with pytest.raises(FileExistsError):
        store.create_project_from_images("shop", {"a": str(imgs[0]), "b": str(imgs[1])}, root=tmp_path / "results",
                                         lsd=False)


def test_uploads_mirror_and_project_zip_roundtrip(tmp_path):
    up = tmp_path / "up"
    a = cv2.imencode(".png", np.full((40, 60, 3), 50, np.uint8))[1].tobytes()
    b = cv2.imencode(".png", np.full((40, 60, 3), 150, np.uint8))[1].tobytes()
    store.save_uploads(up, [("../evil/door.png", a), ("till.png", b)])
    assert sorted(p.name for p in up.iterdir()) == ["door.png", "till.png"]      # client paths stripped
    store.save_uploads(up, [("door.png", a)])                                    # till removed by the user
    assert [p.name for p in up.iterdir()] == ["door.png"]

    store.save_uploads(up, [("door.png", a), ("till.png", b)])
    root = tmp_path / "results"
    cfgp = store.create_project_from_images("shop", {"door": str(up / "door.png"), "till": str(up / "till.png")},
                                            root=root, lsd=False)
    (cfgp.parent / "clicks").mkdir()
    (cfgp.parent / "clicks" / "pairs_door__till.json").write_text('{"matches": []}')
    data = store.export_project_zip(str(cfgp))
    new = store.import_project_zip(data, "shop copy", root=root)
    assert new == root / "shop_copy" / "config.yaml"
    assert (root / "shop_copy" / "clicks" / "pairs_door__till.json").read_text() == '{"matches": []}'
    assert load_config(str(new))["cameras"] == {"door": "door.png", "till": "till.png"}
    with pytest.raises(FileExistsError):
        store.import_project_zip(data, "shop copy", root=root)


def test_zip_with_unsafe_path_is_refused(tmp_path):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("p/config.yaml", "cameras: {}\n")
        z.writestr("p/../../escape.txt", "x")
    with pytest.raises(ValueError):
        store.import_project_zip(buf.getvalue(), "bad", root=tmp_path / "results")
    assert not (tmp_path / "escape.txt").exists()
