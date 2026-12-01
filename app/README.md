# groundmap demo app

A point-and-click app for the camera mapping: load your own footage, check the lines, click matching
floor points between cameras, then click a point in one camera and see where it is in all the others.
Everything runs on your own computer; your footage and results never leave it.

## 1. Install (once)

Needs Python 3.10 or newer.

```
git clone https://github.com/aaronsouza/yoyo-multi-camera-calib-wni.git
cd yoyo-multi-camera-calib-wni
pip install -r requirements.txt -r app/requirements.txt
```

## 2. Start

```
streamlit run app/demo_app.py
```

The app opens in your browser at http://localhost:8501.

## 3. Use it

| Step | Where | What you do |
|---|---|---|
| New project | tab **0** | **From videos**: *Browse…* to a folder with one video per camera, slide to a moment where the floor is visible, *Create project*. **From frames**: *Browse…* to a folder with one image per camera, *Create project*. |
| Lines | tab **1** | For every camera, accept (✓) the suggested lines that are straight in reality and reject (✗) the rest; 8 or more per camera, near the image edges if possible. *Next ▶* goes to the next camera. |
| Lens fit | sidebar (**»** top left) → *Recompute* → **distort** | Fits each camera's lens bend from your lines. |
| Matches | tab **2** | Pick two cameras and click the same floor point in both (corners where things touch the floor, people's feet). At least 4 per pair, 9 or more is better; every camera must be linked to the others through such pairs. *↶ Undo last* removes a mistake. |
| Solve | sidebar → *Recompute* → **solve** | Builds the camera-to-camera mapping. |
| Projection | tab **3** | Pick a camera, click a floor point: it is shown in every other camera (cyan cross = direct pair, yellow ring = shared floor map). Optionally click the real spot in a target camera (green) to see the error. |

Projects are saved in `results/<name>/` (not uploaded to git). Only points on the floor map correctly;
a point higher up (a head, a table top) lands in the wrong place in the other cameras.

## Notes

- *Browse…* opens a folder window on the computer running the app; it can appear behind the browser.
- The sidebar can also open the existing projects in this repository (`config.yaml` and `results/*`).
- Tests: `python -m pytest`.
