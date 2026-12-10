# crosscam_multiple

Camera-to-camera pixel mapping for any number of CCTV cameras: lens correction per camera and a
homography for every camera pair, N(N−1)/2 pairs (10 cameras = 45). No floor map, top view or metric
scale.

## Files

| Path | What it is |
|---|---|
| `run.py` | The only command to run (steps below) |
| `ccm/project.py` | New project from videos: median frame per camera, config, LSD line suggestions |
| `ccm/solve.py` | Overlap graph, then the original solve (pairwise homographies, chaining, bundle adjustment) once per group of linked cameras |
| `ccm/export.py` | All camera pairs: chosen homography, status, metrics; writes the export and report |
| `core/` | Unchanged copies of the original implementation (lens model, homographies, chaining, bundle adjustment, clicker, LSD); see `COPIED_FROM.txt` |
| `viewer/` | Unchanged copies of `crosscam/crosscam.py` and `click_map.py` (all-camera click window) |
| `tests/` | Checks against synthetic cameras with known geometry |
| `projects/<name>/` | Your projects: frames, clicks, results (not committed) |

## Steps

```
pip install -r requirements.txt
python run.py new     --videos <folder with one video per camera> --name <project>
python run.py lines   --project <project>              # accept/reject LSD lines, every camera
python run.py distort --project <project>              # lens correction
python run.py pairs   --project <project>              # table of clicked matches per pair
python run.py pairs   --project <project> --a <cam> --b <cam>   # click matches for one pair
python run.py solve   --project <project>              # all pairs + report
python run.py view    --project <project>              # click window over all cameras
```

- `new` takes the per-pixel median of 31 frames spread over each video (moving people disappear);
  `--time 60` uses the single frame at 60 s instead. Camera names = video file names.
- Click matches only for pairs that really overlap (the same floor spot in both). Pairs you skip are
  derived through the other cameras when they are linked.

## Result (`projects/<name>/export/`)

| File | Content |
|---|---|
| `calibration/lens/<camera>.json` | Lens correction of each camera |
| `calibration/homographies.json` | Every available pair: `H_a_to_b` (used), `H_direct`, `H_ba`, status, metrics; unavailable pairs with the reason |
| `report.md`, `pairs.csv` | N × N status table, groups, loop closures, per-pair metrics |
| `config.yaml` | For the click window (`viewer/click_map.py`) |

Which homography is used for a pair:

| Status | When | Used |
|---|---|---|
| `D+` direct, verified | ≥ 4 matches; held-out clicks within 3.75 px | `H_direct` |
| `D` direct, unchecked | 4–8 matches (too few to hold any out) | `H_direct` |
| `D!` direct, inconsistent | held-out error above 3.75 px | `H_direct` (check the clicks) |
| `BA` derived | < 4 matches, cameras linked through others | `H_ba` (bundle adjustment) |
| `--` unavailable | no chain of matched pairs between the cameras | none |

All homographies work on undistorted pixels: undistort in camera A, apply H, re-distort in camera B.
