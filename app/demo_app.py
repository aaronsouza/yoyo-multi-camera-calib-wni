"""Cross Camera Mapper: an interactive frontend around the existing calibration pipeline.

    streamlit run app/demo_app.py

Tabs
  1. LSD lines        review the LSD proposals (accept / reject), add or edit lines  -> clicks/lines_<cam>.json
  2. Correspondences  click the same floor point in two cameras                     -> clicks/pairs_<a>__<b>.json
  3. Propagation      click a point in one camera, see it projected into all others  (read-only)

Nothing here computes calibration: files are written through groundmap.clicker.ClickSession in
the clicker's own format, projection is scripts/point_test.py (pair_homography / predict / check)
on groundmap.mapping.GroundMapper, and the optional "recompute" buttons call the existing stages.
All coordinates are original (distorted) frame pixels; zoom / pan never changes them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as S  # noqa: E402
import view as V  # noqa: E402

st.set_page_config(page_title="Cross Camera Mapper", layout="wide")
ss = st.session_state


# =========================================================================== cached resources
@st.cache_data(show_spinner=False, max_entries=32)
def _frame(path: str, mtime: float) -> np.ndarray:
    return S.read_frame(path)


def frame(cfg, cam):
    p = S.frame_path(cfg, cam)
    return _frame(str(p), p.stat().st_mtime)


@st.cache_resource(show_spinner=False, max_entries=4)
def _mapper(out_dir: str, stamp):
    from groundmap.mapping import GroundMapper
    return GroundMapper(out_dir)


@st.cache_data(show_spinner=False, max_entries=4)
def _joint(joint_path: str, stamp):
    from groundmap.io_utils import load_json
    return load_json(joint_path)


# =========================================================================== image widget
def viewport(key: str, img: np.ndarray, disp_w: int, controls: bool = True, center=None) -> V.Viewport:
    """Zoom / pan state of one view (zoom widget + pan buttons with callbacks)."""
    h, w = img.shape[:2]
    zk, ck = f"z::{key}", f"c::{key}"
    ss.setdefault(zk, 1.0)
    ss.setdefault(ck, [w / 2.0, h / 2.0])

    def pan(fx, fy):
        v = V.Viewport(w, h, disp_w, ss[zk], *ss[ck])
        v.pan(fx, fy)
        ss[ck] = [v.cx, v.cy]

    def reset():
        ss[zk] = 1.0
        ss[ck] = [w / 2.0, h / 2.0]

    if controls:
        c = st.columns([4, 1, 1, 1, 1, 1.4])
        c[0].select_slider("Zoom", V.ZOOMS, key=zk, format_func=lambda z: f"{z:g}x", label_visibility="collapsed")
        c[1].button("◀", key=f"pl::{key}", on_click=pan, args=(-0.25, 0), help="pan left")
        c[2].button("▶", key=f"pr::{key}", on_click=pan, args=(0.25, 0), help="pan right")
        c[3].button("▲", key=f"pu::{key}", on_click=pan, args=(0, -0.25), help="pan up")
        c[4].button("▼", key=f"pd::{key}", on_click=pan, args=(0, 0.25), help="pan down")
        c[5].button("Reset", key=f"rs::{key}", on_click=reset)
    cx, cy = center if center is not None else ss[ck]
    return V.Viewport(w, h, disp_w, ss[zk], cx, cy)


def show(canvas: np.ndarray, vp: V.Viewport, key: str):
    """Draw the canvas; return the NEW click in frame pixels (None if no new click)."""
    click = streamlit_image_coordinates(Image.fromarray(canvas), width=vp.disp_w, key=f"img::{key}",
                                        image_format="JPEG", jpeg_quality=92, cursor="crosshair")
    if not click:
        return None
    stamp = (click.get("unix_time"), click.get("x"), click.get("y"))
    seen = ss.setdefault("_seen_clicks", {})
    if seen.get(key) == stamp:
        return None
    seen[key] = stamp
    return vp.click_to_image(click)


def fmt(p, nd=1):
    return "—" if p is None else f"({p[0]:.{nd}f}, {p[1]:.{nd}f})"


# =========================================================================== sidebar
def sidebar():
    st.sidebar.title("Cross Camera Mapper")
    opts = S.find_configs()
    if not opts:
        st.sidebar.info("No project yet: create or open one in tab 0.")
        ss.pop("_switch_cfg", None)
        return None
    opts += ["other…"] if S.can_browse() else []          # typed paths only make sense on this computer
    if "_switch_cfg" in ss:                                # a project was just created / opened in tab 0
        new = ss.pop("_switch_cfg")
        if new in opts:
            ss["cfg_choice"] = new
    choice = st.sidebar.selectbox("Project", opts, key="cfg_choice")
    path = st.sidebar.text_input("Config path (relative to the repo)", "config.yaml") if choice == "other…" else choice
    try:
        cfg = S.open_project(path)
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"cannot open {path}: {e}")
        st.stop()
    cams = S.cameras(cfg)
    missing = [c for c in cams if not S.frame_path(cfg, c).exists()]
    st.sidebar.caption(f"{len(cams)} cameras: {', '.join(cams)}")
    if missing:
        st.sidebar.error(f"frame missing for {missing}")
    disp_w = st.sidebar.slider("Image width on screen (px)", 600, 1800, 1100, 50, key="disp_w")
    cal = S.calibration_state(cfg)
    st.sidebar.markdown("**Calibration outputs**  \n"
                        f"{'✅' if cal['joint'] else '❌'} joint.json (pairwise homographies)  \n"
                        f"{'✅' if cal['maps'] else '❌'} maps.json (floor maps)  \n"
                        f"{'✅' if cal['mc'] else '⚪'} mc_maps.npz (map uncertainty)")
    with st.sidebar.expander("Recompute with the existing pipeline"):
        st.caption("Calls the existing stages on the saved clicks (overwrites this project's out/).")
        from groundmap import pipeline as P
        for label_, fn in [("distort (lens from lines)", P.stage_distort),
                           ("solve (homographies + joint map)", P.stage_solve)]:
            if st.button(label_, key=f"run::{label_}"):
                with st.spinner(label_):
                    try:
                        fn(cfg)
                        st.success("done")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"failed: {e}")
                _mapper.clear()
                _joint.clear()
        st.caption("After `solve`, run `rectify` / `validate` from the CLI if you need tile units / ellipses.")
    if path.startswith("results/"):
        zk = f"zip::{path}"
        st.sidebar.caption("Save the project (frames, clicks, results) to your computer; re-open it in tab 0.")
        if st.sidebar.button("Prepare download (.zip)", key=f"zipprep::{path}"):
            with st.spinner("zipping …"):
                ss[zk] = S.export_project_zip(path)
        if zk in ss:
            st.sidebar.download_button(f"⬇ Download {Path(path).parent.name}.zip ({len(ss[zk]) / 1e6:.1f} MB)",
                                       ss[zk], file_name=f"{Path(path).parent.name}.zip",
                                       mime="application/zip", key=f"zipdl::{path}")
    return path, cfg, cams, missing, disp_w


# =========================================================================== tab 1: lines
def tab_lines(cid, cfg, cams, disp_w):
    cam = st.selectbox("Camera", cams, key=f"l_cam::{cid}")
    img = frame(cfg, cam)
    h, w = img.shape[:2]
    sk = f"lines::{cid}::{cam}"
    if sk not in ss:
        ss[sk] = S.lines_session(cfg, cam, (w, h))
    s = ss[sk]

    def save(msg=None):
        p = S.save_session(cfg, s)
        st.toast(msg or f"saved -> {p.name}")

    ck_ = f"l_cam::{cid}"

    def go(step):                                    # callback: runs before the camera box is drawn
        ss[ck_] = cams[(cams.index(ss[ck_]) + step) % len(cams)]

    left, right = st.columns([3.2, 1.3])
    with right:
        n1, n2, n3 = st.columns([1.1, 1, 1])
        n1.markdown(f"**{cam}** ({cams.index(cam) + 1}/{len(cams)})")
        n2.button("◀ Prev", key=f"prevcam::{cid}", on_click=go, args=(-1,), width="stretch",
                  help="previous camera; unreviewed proposals are kept for later")
        n3.button("Next ▶", key=f"nextcam::{cid}", on_click=go, args=(1,), width="stretch", type="primary",
                  help="next camera; unreviewed proposals are kept for later and never used by the solver")
        st.markdown(f"**{len(s.items)} verified lines**, {len(s.pending)} proposals to review")
        if s.pending and len(s.items) >= 8:
            st.caption("✓ Enough lines for the lens fit (8+). You can go to the next camera; "
                       "unreviewed proposals are simply ignored.")
        if st.button("↶ Undo last", key=f"undo::{sk}", disabled=not (s.items or s.current),
                     help="the clicker's undo: an accepted proposal goes back to the review queue, "
                          "a hand-drawn line re-opens for editing, a point being drawn is removed"):
            msg = s.undo()
            save(msg)
            st.rerun()
        if S.lsd_enabled(cfg):
            if st.button("Run LSD again (new proposals)", key=f"lsd::{sk}",
                         help="groundmap.assist.lines.propose_lines; accepted lines are kept"):
                n = S.run_lsd(cfg, cam)
                ss[sk] = S.lines_session(cfg, cam, (w, h))
                st.toast(f"{n} LSD proposals")
                st.rerun()
        else:
            st.caption("LSD is off for this project (assist.lines.enabled: false); manual lines only.")

        st.markdown("##### Review proposals")
        if s.pending_idx < len(s.pending):
            p = s.pending[s.pending_idx]
            st.write(f"Proposal 1 of {len(s.pending)} · {p.get('source', '?')} · score {p.get('score', float('nan')):.2f}"
                     f" · {len(p['points'])} pts (magenta)")
            b1, b2, b3 = st.columns(3)
            if b1.button("Accept ✓", key=f"acc::{sk}", type="primary"):
                s.accept_pending()
                save("accepted")
                st.rerun()
            if b2.button("Reject ✗", key=f"rej::{sk}"):
                s.reject_pending()
                save("rejected")
                st.rerun()
            if b3.button("Skip", key=f"skp::{sk}"):
                S.skip_pending(s)
                save()
                st.rerun()
            st.caption("Accept only edges that are straight in reality. Edit after accepting if needed.")
        else:
            st.caption("No proposals left.")

        if s.current:
            st.write(f"New line: {len(s.current)} points (white)")
            c1, c2, c3 = st.columns(3)
            if c1.button("Finish", key=f"fin::{sk}", type="primary"):
                msg = s.finish_group()
                save(msg)
                st.rerun()
            if c2.button("Undo pt", key=f"und::{sk}"):
                s.current.pop()
                st.rerun()
            if c3.button("Clear", key=f"clr::{sk}"):
                s.current = []
                st.rerun()

        st.markdown("##### Verified lines")
        rms = S.line_rms(cfg, cam, [it["points"] for it in s.items])
        labels = ["—"] + [f"#{i + 1} · {len(it['points'])} pts · {it.get('source', 'manual')}"
                          + (f" · {rms[i]:.2f} px" if rms else "") for i, it in enumerate(s.items)]
        sel_l = st.selectbox("Select a line (to edit it)", labels, key=f"lsel::{sk}")
        sel = labels.index(sel_l) - 1 if sel_l in labels else -1
        vtx = None
        if sel < 0:
            st.caption("Clicking the image adds points to a new line. Select a line here to edit it instead.")
        if sel >= 0:
            pts = s.items[sel]["points"]
            st.caption("Clicking the image now MOVES the chosen vertex (yellow) of this line. "
                       "Set the box back to — to draw new lines.")
            vtx = st.number_input("Vertex (numbers on the image)", 0, len(pts) - 1, 0, key=f"vtx::{sk}::{sel}")
            d1, d2 = st.columns(2)
            if d1.button("Delete vertex", key=f"dv::{sk}", disabled=len(pts) <= 3):
                pts.pop(int(vtx))
                save("vertex deleted")
                st.rerun()
            if d2.button("Delete line", key=f"dl::{sk}"):
                s.items.pop(sel)
                save("line deleted")
                st.rerun()
        if rms:
            st.caption("px = straightness RMS under the fitted lens (out/distortion), refit with `distort`.")
        for wmsg in s.warnings():
            st.warning(wmsg)
        if st.button("Reload from disk", key=f"rld::{sk}"):
            del ss[sk]
            st.rerun()

    with left:
        vp = viewport(f"lines::{cid}::{cam}", img, disp_w)
        canvas = vp.render(img)
        for j, p in enumerate(s.pending):
            if j != s.pending_idx:
                V.polyline(canvas, vp.to_display(p["points"]), V.GREY, 1, vertices=False)
        for i, it in enumerate(s.items):
            V.polyline(canvas, vp.to_display(it["points"]), V.CYAN if i == sel else V.colour(i),
                       3 if i == sel else 2, text=f"#{i + 1}", vertex_labels=i == sel)
        if s.pending_idx < len(s.pending):
            V.polyline(canvas, vp.to_display(s.pending[s.pending_idx]["points"]), V.MAGENTA, 3, text="?")
        if s.current:
            V.polyline(canvas, vp.to_display([p for _, p in s.current]), V.WHITE, 2)
        if sel >= 0 and vtx is not None:
            V.dot(canvas, vp.to_display([s.items[sel]["points"][int(vtx)]])[0], V.YELLOW, r=7)
        pt = show(canvas, vp, f"lines::{cid}::{cam}")
        st.caption("Lines: coloured = verified, magenta = proposal under review, grey = other proposals, "
                   "white = line being drawn. Coordinates are original frame pixels.")
        if pt is not None:
            if sel >= 0 and vtx is not None:             # a line is selected: move its chosen vertex
                s.items[sel]["points"][int(vtx)] = [float(pt[0]), float(pt[1])]
                save("vertex moved")
            else:                                         # otherwise: next point of a new line
                s.add_point(0, pt)
            st.rerun()


# =========================================================================== tab 2: correspondences
def tab_pairs(cid, cfg, cams, disp_w):
    c1, c2 = st.columns(2)
    a = c1.selectbox("Camera A (left)", cams, index=0, key=f"pa::{cid}")
    b = c2.selectbox("Camera B (right)", cams, index=min(1, len(cams) - 1), key=f"pb::{cid}")
    if a == b:
        st.info("Pick two different cameras.")
        return
    imgs = {c: frame(cfg, c) for c in (a, b)}
    sizes = {c: (im.shape[1], im.shape[0]) for c, im in imgs.items()}
    s_key = f"pairs::{cid}::{'__'.join(sorted((a, b)))}"
    if s_key not in ss:
        ss[s_key] = S.pair_session(cfg, a, b, sizes)
    s = ss[s_key]
    pend = ss.setdefault(f"pend::{s_key}", {})
    side = {s.cams[0]: "a", s.cams[1]: "b"}            # file order (sorted) -> key in the match dict

    def save(msg=None):
        p = S.save_session(cfg, s)
        st.toast(msg or f"saved -> {p.name}")

    r1, r3, r4 = st.columns([1.6, 1.6, 1.4])
    action = r1.radio("Click action", ["Add match", "Correct selected match"], key=f"pact::{s_key}")
    labels = ["—"] + [f"#{i + 1}" for i in range(len(s.items))]
    sel_l = r3.selectbox("Selected match", labels, key=f"psel::{s_key}")
    sel = labels.index(sel_l) - 1 if sel_l in labels else -1
    with r4:
        if st.button("↶ Undo last", key=f"pundo::{s_key}", disabled=not (pend or s.items), type="primary",
                     help="removes the half-clicked point if there is one, otherwise the last match "
                          "(an accepted proposal goes back to the review queue)"):
            if pend:
                pend.clear()
                st.toast("unfinished point removed")
            else:
                msg = s.undo()                   # ClickSession.undo; it re-opens a manual match ...
                s.current = []                   # ... which here is removed completely
                save(f"last match removed ({msg})")
            st.rerun()
        if st.button("Delete selected", key=f"pdel::{s_key}", disabled=sel < 0):
            s.items.pop(sel)
            save("match deleted")
            st.rerun()
        if st.button("Clear unfinished", key=f"pclr::{s_key}", disabled=not pend):
            pend.clear()
            st.rerun()
        if st.button("Reload from disk", key=f"prld::{s_key}"):
            del ss[s_key]
            pend.clear()
            st.rerun()

    msg = f"**{len(s.items)} matches** ({a} ↔ {b}) · file `{Path(S.click_file(S.Paths(cfg), 'pairs', s.cams)).name}`"
    if pend:
        msg += f" · waiting for the click in **{b if a in pend else a}**"
    st.markdown(msg)
    if s.pending_idx < len(s.pending):
        q1, q2, q3, q4 = st.columns([3, 1, 1, 1])
        p = s.pending[s.pending_idx]
        q1.write(f"Model proposal 1/{len(s.pending)} ({p.get('source', '?')}, score {p.get('score', float('nan')):.2f}) "
                 "shown in magenta")
        if q2.button("Accept ✓", key=f"pacc::{s_key}"):
            s.accept_pending()
            save("accepted")
            st.rerun()
        if q3.button("Reject ✗", key=f"prej::{s_key}"):
            s.reject_pending()
            save("rejected")
            st.rerun()
        if q4.button("Skip", key=f"pskp::{s_key}"):
            S.skip_pending(s)
            save()
            st.rerun()
    for wmsg in s.warnings():
        st.warning(wmsg)

    cols = st.columns(2)
    new_click = None
    for col, cam in zip(cols, (a, b)):
        with col:
            st.markdown(f"**{cam}**")
            vk = f"pairs::{cid}::{cam}::{s_key}"
            vp = viewport(vk, imgs[cam], disp_w // 2)
            canvas = vp.render(imgs[cam])
            k = side[cam]
            for i, it in enumerate(s.items):
                q = vp.to_display([it[k]])[0]
                V.dot(canvas, q, V.CYAN if i == sel else V.colour(i), r=8 if i == sel else 5, text=str(i + 1))
            if s.pending_idx < len(s.pending):
                V.ring(canvas, vp.to_display([s.pending[s.pending_idx][k]])[0], V.MAGENTA, text="?")
            if cam in pend:
                V.dot(canvas, vp.to_display([pend[cam]])[0], V.WHITE, r=7, text="new")
            pt = show(canvas, vp, vk)
            if pt is not None:
                new_click = (cam, vk, pt)

    if new_click is not None:
        cam, vk, pt = new_click
        if action.startswith("Add"):
            pend[cam] = [float(pt[0]), float(pt[1])]
            if len(pend) == 2:
                S.add_match(s, pend)
                pend.clear()
                save(f"match #{len(s.items)} saved")
        elif sel >= 0:
            s.items[sel][side[cam]] = [float(pt[0]), float(pt[1])]
            save(f"match #{sel + 1} corrected in {cam}")
        else:
            st.toast("select a match to correct first")
        st.rerun()

    if s.items:
        st.dataframe(pd.DataFrame([{"#": i + 1, f"{a} px": fmt(it[side[a]]), f"{b} px": fmt(it[side[b]]),
                                    "source": it.get("source", "manual")} for i, it in enumerate(s.items)]),
                     hide_index=True, width="stretch")
    st.caption("Click a floor point in either camera, then the same point in the other; the match is saved "
               "when both are set. Same number = same match. Run `solve` to use new matches in tab 3.")


# =========================================================================== tab 3: propagation
def tab_propagate(cid, cfg, cams, disp_w):
    cal = S.calibration_state(cfg)
    if not cal["maps"]:
        st.error("No calibration yet (out/maps.json missing): run `distort` and `solve` first "
                 "(sidebar → Recompute, or the CLI). Projection is unavailable.")
        return
    gm = _mapper(cfg["out_dir"], cal["stamp"])
    jnt = _joint(str(S.Paths(cfg).joint), cal["stamp"])
    placed = set(gm.F)

    r1, _ = st.columns([1.3, 4])
    ref = r1.selectbox("Reference camera", cams, key=f"ref::{cid}")
    if ref not in placed:
        st.error(f"{ref} is not placed in the common map (no clicked overlap with the others); "
                 "it cannot be used as a reference.")
        return

    pk, ck = f"prop::{cid}", f"truth::{cid}"
    cur = ss.get(pk)
    if cur and cur["ref"] != ref:
        ss.pop(pk, None)
        ss.pop(ck, None)
        cur = None
    truth = ss.setdefault(ck, {})

    st.markdown(f"**{ref}** (reference) — click a floor point")
    img = frame(cfg, ref)
    vk = f"ref::{cid}::{ref}"
    vp = viewport(vk, img, min(disp_w, 1100))
    canvas = vp.render(img)
    if cur:
        V.dot(canvas, vp.to_display([cur["uv"]])[0], V.RED, r=7, text="clicked")
    pt = show(canvas, vp, vk)
    if pt is not None:
        ss[pk] = {"ref": ref, "uv": [float(pt[0]), float(pt[1])]}
        ss[ck] = {}
        st.rerun()
    st.caption("Markers — manual (filled): red = your click, green = true location you clicked in a target.  "
               "Projected (open): cyan cross = pairwise homography (only for clicked pairs), "
               "yellow ring + 95 % ellipse = through the shared floor map.")
    if not cur:
        return

    uv = cur["uv"]
    results, rows = {}, []
    for b in cams:
        if b == ref:
            continue
        if b not in placed:
            rows.append({"camera": b, "status": "UNAVAILABLE: camera not placed in the common map"})
            continue
        Hab, _ = S.PT.pair_homography(jnt, ref, b)
        try:
            r = S.PT.predict(gm, Hab, ref, b, uv)
        except Exception as e:  # noqa: BLE001
            rows.append({"camera": b, "status": f"UNAVAILABLE: {e}"})
            continue
        if b in truth:
            r = S.PT.check(gm, r, truth[b])
        results[b] = r
        row = {"camera": b,
               "pairwise px": fmt(r.get("pair_pred_b")) if Hab is not None else "no direct pair",
               "joint px": fmt(r["joint_pred_b"]),
               "visible": ("yes" if r["joint_visible_b"] else "NO (outside frame / behind camera)"),
               "pair vs joint px": f"{r['pair_vs_joint_px']:.1f}" if "pair_vs_joint_px" in r else "—",
               "status": "ok" if r["joint_visible_b"] else "projected outside this view"}
        if "joint_err_px" in r:
            row["true err joint px"] = f"{r['joint_err_px']:.1f}"
            row["true err pairwise px"] = f"{r['pair_err_px']:.1f}" if "pair_err_px" in r else "—"
            row["within 95 %"] = "yes" if r["consistent_95"] else "NO"
        rows.append(row)

    any_r = next(iter(results.values()), None)
    if any_r:
        f = any_r["floor_a"]
        st.markdown(f"Floor position of the click: **({f[0]:.3f}, {f[1]:.3f}) {any_r['units']}**"
                    + ("" if any_r["inside_clicked_area_a"] else "  ⚠️ outside the clicked area of "
                       f"{ref} (extrapolation)")
                    + ("" if any_r["map_uncertainty_included"] else "  · ellipses: click noise only (no mc_maps.npz)"))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if truth and st.button("Clear true-location clicks", key=f"tclr::{cid}"):
        ss[ck] = {}
        st.rerun()

    targets = [b for b in cams if b != ref]
    for i in range(0, len(targets), 2):
        cols = st.columns(2)
        for col, b in zip(cols, targets[i:i + 2]):
            with col:
                if b not in results:
                    st.markdown(f"**{b}** — ❌ projection unavailable")
                    st.image(frame(cfg, b), width="stretch")
                    continue
                r = results[b]
                tag = "" if r["joint_visible_b"] else " — ⚠️ prediction outside this view"
                st.markdown(f"**{b}**{tag}" + ("" if "pair_pred_b" in r else " · no direct pair (joint only)"))
                im = frame(cfg, b)
                tv = V.Viewport(im.shape[1], im.shape[0], disp_w // 2)          # full frame
                cv_ = tv.render(im)
                jp = tv.to_display([r["joint_pred_b"]])[0]
                e = r.get("joint_pred_b_95px")
                if e:
                    V.ellipse(cv_, jp, e[0], e[1], e[2], tv.scale, V.YELLOW)
                V.ring(cv_, jp, V.YELLOW, text="joint")
                if "pair_pred_b" in r:
                    V.cross(cv_, tv.to_display([r["pair_pred_b"]])[0], V.CYAN, text="pair")
                if b in truth:
                    tp = tv.to_display([truth[b]])[0]
                    V.line(cv_, tp, jp, V.YELLOW)
                    if "pair_pred_b" in r:
                        V.line(cv_, tp, tv.to_display([r["pair_pred_b"]])[0], V.CYAN)
                    V.dot(cv_, tp, V.GREEN, r=6, text="true")
                tk = f"tgt::{cid}::{ref}::{b}"
                q = show(cv_, tv, tk)
                if q is not None:
                    truth[b] = [float(q[0]), float(q[1])]
                    st.rerun()
    st.caption("Optional check: click where the point REALLY is in a target view (green) to get the true error.")


# =========================================================================== tab 0: new project
@st.cache_data(show_spinner=False, max_entries=64)
def _vinfo(path: str, mtime: float):
    return S.video_info(path)


@st.cache_data(show_spinner=False, max_entries=256)
def _vthumb(path: str, mtime: float, index: int, width: int = 480):
    rgb = S.read_video_frame(path, index)
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


@st.cache_data(show_spinner=False, max_entries=256)
def _ithumb(path: str, mtime: float, width: int = 480):
    rgb = S.read_frame(path)
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def _folder_box(kind: str, key: str, placeholder: str) -> str:
    """Folder text box with a Browse… button (native dialog on this computer)."""
    def browse():
        p = S.pick_folder(ss.get(key, ""), f"Choose the folder with one {kind} per camera")
        if p:
            ss[key] = p                                  # callback: runs before the text box is drawn

    f1, f2 = st.columns([6, 1])
    folder = f1.text_input(f"{kind.capitalize()} folder", key=key, placeholder=placeholder)
    f2.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
    f2.button("Browse…", key=f"{key}::browse", on_click=browse, width="stretch",
              help="opens a folder dialog on this computer (it may appear behind the browser)")
    return folder


def _camera_table(rows, key, info_cols):
    """Editable list of inputs: tick 'use', edit the camera id.  Returns [(camera, path)] or None."""
    df = pd.DataFrame(rows)
    ed = st.data_editor(df.drop(columns=["path"]), key=key, hide_index=True, width="stretch",
                        disabled=["file"] + info_cols + ["readable"],
                        column_config={"use": st.column_config.CheckboxColumn("use"),
                                       "camera": st.column_config.TextColumn("camera id (editable)")})
    use = [(S.safe_name(r["camera"]), rows[i]["path"]) for i, r in ed.iterrows()
           if r["use"] and rows[i]["readable"] == "yes"]
    names = [c for c, _ in use]
    if len(use) < 2:
        st.info("Select at least two readable files (one per camera).")
        return None
    if len(set(names)) != len(names):
        st.error("Camera ids must be unique.")
        return None
    return use


def _project_name(col, folder, key, base=None):
    if base is None:
        base = Path(folder).name
        if base.lower() in {"frames", "images", "stills", "videos", "video", "img", "imgs"}:
            base = Path(folder).parent.name or base           # e.g. .../shop_x/frames -> shop_x
    pname = col.text_input("Project name", S.free_project_name(base), key=f"{key}::{folder}")
    target = f"results/{S.safe_name(pname)}/config.yaml"
    exists = (S.ROOT / target).exists()
    if exists:
        col.info(f"A project called **{S.safe_name(pname)}** already exists. Open it, or type a new name "
                 "to make another project.")
        col.button("Open this project", key=f"{key}::open",
                   on_click=lambda: ss.__setitem__("_switch_cfg", target))   # callback: before the sidebar
    return pname, exists


def _created(cfgp, msg):
    ss["_switch_cfg"] = cfgp.relative_to(S.ROOT).as_posix()
    ss["_created_msg"] = msg.format(p=ss["_switch_cfg"])
    st.rerun()


def _create(make, n, lsd, what):
    with st.spinner(what + (" and running LSD" if lsd else "") + " …"):
        try:
            cfgp = make()
        except Exception as e:  # noqa: BLE001
            st.error(f"failed: {e}")
            return
    _created(cfgp, f"Created **{{p}}** with {n} cameras and selected it in the sidebar. "
                   "Next: tab 1 to review the LSD lines.")


UPLOAD, ZIP = "Upload files", "Open a saved project (.zip)"
VFOLDER, IFOLDER = "Video folder on this computer", "Frames folder on this computer"


def tab_new():
    st.markdown("Make a new project from one **video** or one **image** per camera: a still per camera is saved, "
                "the config is written and LSD proposes lines (review them in tab 1). "
                "Existing projects are never overwritten.")
    if "_created_msg" in ss:                          # stays until the next project is created
        st.success(ss["_created_msg"])
    modes = ([VFOLDER, IFOLDER] if S.can_browse() else []) + [UPLOAD, ZIP]
    mode = st.radio("Input", modes, key="np_mode", horizontal=True)
    if mode == VFOLDER:
        folder = _folder_box("video", "np_folder", r"C:\Users\...\videos")
        if folder:
            new_from_videos(folder)
    elif mode == IFOLDER:
        folder = _folder_box("image", "nf_folder", r"C:\Users\...\frames")
        if folder:
            new_from_frames(folder)
    elif mode == UPLOAD:
        new_from_upload()
    else:
        open_zip()


def new_from_upload():
    exts = [e[1:] for e in S.IMAGE_EXT + S.VIDEO_EXT]
    files = st.file_uploader("One image **or** one short video per camera. The file name becomes the camera id "
                             "(e.g. `entrance.jpg`, `till.jpg`).", type=exts, accept_multiple_files=True,
                             key="np_upload")
    st.caption("Images are best (a few MB each). Videos must be short clips: the upload limit applies per file.")
    if not files:
        return
    import uuid
    staging = Path(ss.setdefault("_upload_dir", str(S.ROOT / "results" / "_uploads" / uuid.uuid4().hex[:10])))
    S.save_uploads(staging, [(f.name, f.getbuffer()) for f in files])
    vids, imgs = S.list_videos(str(staging)), S.list_images(str(staging))
    if vids and imgs:
        st.error("Upload either images or videos, not both.")
        return
    base = "new_store"                                    # suggested project name (editable)
    if vids:
        new_from_videos(str(staging), base)
    else:
        new_from_frames(str(staging), base)


def open_zip():
    z = st.file_uploader("Project .zip (made with the sidebar's ⬇ Download)", type=["zip"], key="np_zip")
    if not z:
        return
    c1, _ = st.columns([1, 2])
    pname, exists = _project_name(c1, z.name, "nz_name", base=Path(z.name).stem)
    if st.button("Open project", type="primary", disabled=exists, key="nz_open"):
        try:
            cfgp = S.import_project_zip(z.getvalue(), pname)
        except Exception as e:  # noqa: BLE001
            st.error(f"cannot open this zip: {e}")
            return
        _created(cfgp, "Opened **{p}** and selected it in the sidebar.")


def new_from_videos(folder, base=None):
    vids = S.list_videos(folder)
    if not vids:
        st.warning(f"no videos ({', '.join(S.VIDEO_EXT)}) found in {folder}")
        return
    infos = {str(v): _vinfo(str(v), v.stat().st_mtime) for v in vids}
    rows = [{"use": infos[str(v)]["ok"], "camera": S.safe_name(v.stem), "file": v.name,
             "size": f"{infos[str(v)]['width']}x{infos[str(v)]['height']}", "fps": round(infos[str(v)]["fps"], 2),
             "length": f"{infos[str(v)]['duration_s'] / 60:.1f} min",
             "readable": "yes" if infos[str(v)]["ok"] else "NO", "path": str(v)} for v in vids]
    use = _camera_table(rows, f"np_table::{folder}", ["size", "fps", "length"])
    if not use:
        return

    c1, c2 = st.columns([1, 2])
    pname, exists = _project_name(c1, folder, "np_name", base)
    offsets = {}
    with c2.expander("Clock offsets (only if the videos do not start at the same moment)"):
        st.caption("Seconds to ADD for a camera so all stills show the same moment "
                   "(e.g. a video that started 2 s earlier needs +2).")
        oc = st.columns(min(4, len(use)))
        for i, (cam, _) in enumerate(use):
            offsets[cam] = oc[i % len(oc)].number_input(cam, -600.0, 600.0, 0.0, 0.1, key=f"np_off::{cam}")
    tmax = min(infos[v]["duration_s"] - offsets[c] for c, v in use)
    tmin = max(0.0, -min(offsets.values()))
    if tmax <= tmin:
        st.error("The offsets leave no common time.")
        return
    t = st.slider("Moment (seconds from the start)", float(tmin), float(tmax), float((tmin + tmax) / 2), 0.1,
                  key="np_t", help="pick a moment where the floor is visible (few people blocking it); people's "
                                   "feet at the same moment can also be matched between cameras")
    idx = {c: S.frame_index(infos[v], t, offsets[c]) for c, v in use}

    cols = st.columns(3)
    for i, (cam, v) in enumerate(use):
        with cols[i % 3]:
            try:
                st.image(_vthumb(v, Path(v).stat().st_mtime, idx[cam]), caption=f"{cam} · frame {idx[cam]}",
                         width="stretch")
            except ValueError as e:
                st.error(str(e))
    lsd = st.checkbox("Run LSD line detection on every camera after creating", value=True, key="np_lsd")
    if st.button("Create project", type="primary", disabled=exists, key="np_create"):
        _create(lambda: S.create_project(pname, dict(use), idx, lsd=lsd), len(use), lsd, "taking stills")


def new_from_frames(folder, base=None):
    imgs = S.list_images(folder)
    if not imgs:
        st.warning(f"no images ({', '.join(S.IMAGE_EXT)}) found in {folder}")
        return
    infos = {str(p): S.image_info(str(p)) for p in imgs}
    rows = [{"use": infos[str(p)]["ok"], "camera": S.safe_name(p.stem), "file": p.name,
             "size": f"{infos[str(p)]['width']}x{infos[str(p)]['height']}",
             "readable": "yes" if infos[str(p)]["ok"] else "NO", "path": str(p)} for p in imgs]
    use = _camera_table(rows, f"nf_table::{folder}", ["size"])
    if not use:
        return
    if len({(infos[p]["width"], infos[p]["height"]) for _, p in use}) > 1:
        st.caption("Note: the frames have different sizes; that is fine (each camera keeps its own).")
    c1, _ = st.columns([1, 2])
    pname, exists = _project_name(c1, folder, "nf_name", base)
    cols = st.columns(3)
    for i, (cam, p) in enumerate(use):
        with cols[i % 3]:
            st.image(_ithumb(p, Path(p).stat().st_mtime), caption=f"{cam} · {Path(p).name}", width="stretch")
    lsd = st.checkbox("Run LSD line detection on every camera after creating", value=True, key="nf_lsd")
    if st.button("Create project", type="primary", disabled=exists, key="nf_create"):
        _create(lambda: S.create_project_from_images(pname, dict(use), lsd=lsd), len(use), lsd, "copying frames")


# =========================================================================== main
def main():
    sb = sidebar()
    t0, t1, t2, t3 = st.tabs(["0 · New project", "1 · LSD line verification", "2 · Correspondences",
                              "3 · Cross-camera propagation"])
    with t0:
        tab_new()
    if sb is None:
        for t in (t1, t2, t3):
            with t:
                st.info("No project yet: create one in tab 0 (or open a saved .zip there).")
        return
    path, cfg, cams, missing, disp_w = sb
    cams_ok = [c for c in cams if c not in missing]
    cid = str(S.open_project.__module__) + "::" + path
    if len(cams_ok) < 1:
        for t in (t1, t2, t3):
            with t:
                st.error("no camera frames found for this project")
        return
    with t1:
        tab_lines(cid, cfg, cams_ok, disp_w)
    with t2:
        tab_pairs(cid, cfg, cams_ok, disp_w)
    with t3:
        tab_propagate(cid, cfg, cams_ok, disp_w)


main()
