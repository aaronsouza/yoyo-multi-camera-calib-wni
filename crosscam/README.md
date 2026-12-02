# Cross Camera Mapping

Map a pixel from one camera to the same floor point in another camera, using saved calibration
(lens correction per camera + pairwise homographies). Nothing is recalculated; the saved values are
only applied.

Cameras: `cash_counter`, `display_view`, `main_entry` (1920×1080).

## Files

| File | What it contains |
|---|---|
| `calibration/lens/<camera>.json` | Lens distortion of each camera: division-model value `lambda`, distortion centre, normaliser `r_norm`, image size |
| `calibration/homographies.json` | 3×3 homography for each camera pair (cash_counter→display_view, cash_counter→main_entry, display_view→main_entry). Works on undistorted pixels; the reverse direction is the inverse matrix |
| `config.yaml` | Where the calibration files are and the camera names |
| `crosscam.py` | The library: `Lens` (undistort / distort pixels), `apply_h` (point through a homography), `CrossCam` (loads the files; `map_point`, `map_points`, `warp_frame`) |
| `click_map.py` | Window with all cameras: click a floor point in any camera, it is marked in all the others |
| `requirements.txt` | `numpy`, `opencv-python`, `pyyaml` |

How a pixel is mapped from camera A to camera B:
`undistort in A (lens/A.json)` → `homography A→B` → `distort in B (lens/B.json)`.

## How to use

Run from this folder:

```
pip install -r requirements.txt
```

**Click window (all cameras)**: one frame or video per camera, named after the camera
(`cash_counter.png`, `display_view.mp4`, ...):

```
python click_map.py --frames path/to/frames
python click_map.py --videos path/to/videos --time 60      # same moment in every video
```

Click a floor point in any camera: red dot = your click, cyan cross = the same point in the other
cameras. Keys: `r` clear, `s` screenshot, `q` quit.

## Notes

- Chaining and bundle adjustment are not included. Each camera pair uses only its own directly
  estimated homography.
