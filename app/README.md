# Cross Camera Mapper

A point-and-click app for the camera mapping: load your own footage, check the lines, click matching
floor points between cameras, then click a point in one camera and see where it is in all the others.

It runs either on your own computer or as a hosted Streamlit app.

## Run on your computer

Needs Python 3.10 or newer.

```
git clone https://github.com/aaronsouza/yoyo-multi-camera-calib-wni.git
cd yoyo-multi-camera-calib-wni
pip install -r app/requirements.txt
streamlit run app/demo_app.py
```

The app opens at http://localhost:8501. Your footage and results stay on your computer.

## Host it on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with the GitHub account that can see this repository.
2. **Create app** → *Deploy a public app from GitHub* → repository `aaronsouza/yoyo-multi-camera-calib-wni`,
   branch `main`, main file path `app/demo_app.py` → **Deploy**.
3. In the app's **Settings → Sharing**, choose who can open it (invite people by email) so the store
   footage is not public.

Hosted differences: there is no *Browse…* (files are uploaded instead), uploads are limited to 500 MB per
file, and the server's storage is wiped whenever the app restarts, so use the sidebar's
**⬇ Download (.zip)** to keep a project and **Open a saved project (.zip)** in tab 0 to continue it.

## Use it

| Step | Where | What you do |
|---|---|---|
| New project | tab **0** | **Upload files**: one image (or one short video) per camera; the file name becomes the camera id. On your own computer you can also pick a **video folder** or **frames folder** with *Browse…*. With videos, slide to a moment where the floor is visible. Then *Create project*. |
| Lines | tab **1** | For every camera, accept (✓) the suggested lines that are straight in reality and reject (✗) the rest; 8 or more per camera, near the image edges if possible. *Next ▶* goes to the next camera. |
| Lens fit | sidebar (**»** top left) → *Recompute* → **distort** | Fits each camera's lens bend from your lines. |
| Matches | tab **2** | Pick two cameras and click the same floor point in both (corners where things touch the floor, people's feet). At least 4 per pair, 9 or more is better; every camera must be linked to the others through such pairs. *↶ Undo last* removes a mistake. |
| Solve | sidebar → *Recompute* → **solve** | Builds the camera-to-camera mapping. |
| Projection | tab **3** | Pick a camera, click a floor point: it is shown in every other camera (cyan cross = direct pair, yellow ring = shared floor map). Optionally click the real spot in a target camera (green) to see the error. |
| Save | sidebar → *Prepare download* → **⬇ Download** | The whole project as a .zip (frames, clicks, results). |

Only points on the floor map correctly; a point higher up (a head, a table top) lands in the wrong
place in the other cameras.

## Notes

- *Browse…* opens a folder window on the computer running the app; it can appear behind the browser.
- `app/requirements.txt` uses `opencv-python-headless`. If you also use the OpenCV clicker
  (`python -m groundmap.cli click-…`), install `../requirements.txt` as well and keep only one OpenCV
  package (`pip uninstall opencv-python-headless` then `pip install opencv-python`).
- Tests: `python -m pytest`.
