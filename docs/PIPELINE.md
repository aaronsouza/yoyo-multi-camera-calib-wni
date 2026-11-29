# groundmap: end-to-end pipeline

groundmap places three CCTV views (cash_counter, display_view, main_entry) on **one shared 2D
floor map**, measured in floor tiles. Each position comes with an honest uncertainty.

---

## 1. Inputs

The user supplies **only** these two things.

| # | Input | Where | Notes |
|---|---|---|---|
| 1 | Camera frames (one still per camera; videos are optional) | `frames/`, `videos/` | 1920×1080 |
| 2 | Manual clicks made in the clicker | `clicks/` | The solver's only geometric input |

**The tool never asks for** a floor plan, camera specs, EXIF data, measured distances, extra
photos or extra views. Anything that would need them, such as absolute scale in metres, is
reported as *unknown*.

Settings live in `config.yaml` (no scene data). Pretrained model weights are allowed (for
example GeoCalib and YOLO-pose), and every model is switched **off** by default.

### Click types

| Command | You click | File | Used for |
|---|---|---|---|
| `click-lines` | Straight edges (tile lines, wall bottoms) | `lines_<cam>.json` | Lens correction |
| `click-pairs` | The same floor point in two cameras | `pairs_<a>__<b>.json` | Placing cameras on one floor |
| `click-metric` | Right angles and equal-length sides | `metric_<cam>.json` | Squaring up the floor |
| `click-tiles` (optional) | Tile grids | `tiles_<cam>.json` | Tile-regularity check |
| `click-mask` (optional) | Floor region | `mask_<cam>.json` | Cleaner overlap check |
| `click-people` (optional) | Standing people | `people_<cam>.json` | Scale (currently unused) |

---

## 2. Flow chart

```mermaid
flowchart TD
    %% ---------- inputs ----------
    subgraph IN["INPUTS (user supplies only these)"]
        F["Camera frames / videos<br/>frames/, videos/"]
        U(("User<br/>clicks"))
    end

    %% ---------- optional models ----------
    subgraph AS["OPTIONAL MODELS (off by default, propose only)"]
        P1["propose-lines / pairs /<br/>floor / people"]
        P2["check-geocalib<br/>(focal, roll, tilt)"]
        P3["check-up<br/>(people pose: up direction)"]
        P4["diagnose-depth / VGGT"]
    end

    %% ---------- clicker ----------
    CL["CLICKER<br/>click-lines | click-pairs | click-metric<br/>click-tiles | click-mask | click-people"]
    CF[("clicks/*.json<br/>source of truth")]

    F --> CL
    U --> CL
    F --> AS
    P1 -. "proposals<br/>(shown for confirmation)" .-> CL
    CL -- "accepted clicks only" --> CF

    %% ---------- solver ----------
    subgraph SV["SOLVER (python -m groundmap.cli run)"]
        B["B. distort<br/>lens bend λ per camera<br/>(division model)"]
        C1["C1. pairwise homographies<br/>(per camera pair)"]
        C2["C2. chain to reference<br/>(cash_counter)"]
        C3["C3. joint bundle adjustment<br/>(all clicks, robust loss)"]
        D["D. rectify<br/>right angles + equal sides<br/>unit = 1 tile"]
        E["E. scale<br/>no real size allowed<br/>stated as unknown"]
    end

    CF --> B --> C1 --> C2 --> C3 --> D --> E

    %% ---------- validation ----------
    subgraph VA["F. VALIDATE"]
        V1["Lens straightness"]
        V2["Fit residuals and<br/>held-out clicks"]
        V3["Loop closure, angle and<br/>length error, ZNCC"]
        V4["Coverage: extrapolation,<br/>clustering, collinearity"]
        V5["Monte-Carlo<br/>click-noise uncertainty"]
    end
    E --> VA

    P2 -. "check / soft prior" .-> VA
    P3 -. check .-> VA
    P4 -. "check (may feed the solver only<br/>if held-out error drops)" .-> VA

    %% ---------- outputs ----------
    subgraph OUT["OUTPUTS (out/)"]
        O1["Floor maps H<br/>out/H/*_img2ground.npy<br/>out/maps.json"]
        O2["Validation report<br/>out/report/validation_report.md"]
        O3["Figures: mosaic,<br/>uncertainty heatmap, checkers"]
        O4["map command: pixel → floor (x, y)<br/>+ 95% ellipse + extrapolation warning"]
    end
    VA --> OUT

    %% ---------- feedback loop ----------
    O2 -- "flags: weak areas" --> DEC{"Good enough?"}
    DEC -- "no: add spread-out clicks" --> CL
    DEC -- yes --> USE["Use the map"]
```

**How to read it:** solid arrows are the main path. Dashed arrows are optional models; they
only *propose* or *check* and never write the map themselves.

---

## 3. Components

| Stage | Command | What it does | Main output |
|---|---|---|---|
| A. Click | `click-*`, `status` | You mark lines, matches and shapes; model proposals appear here for you to accept or reject | `clicks/*.json` |
| B. Lens | `distort` | Fits one distortion value λ per camera so the clicked lines become straight | `out/distortion/*.json`, `out/undistorted/*.png` |
| C. Solve | `solve` | Pairwise homographies → chain to cash_counter → joint bundle adjustment of all three maps | `out/joint.json`, `out/H/*.npy` |
| D. Rectify | `rectify` | Removes stretch and shear using the right-angle and equal-length clicks; unit = 1 tile | `out/rectify.json`, `out/maps.json` |
| E. Scale | `scale` | Absolute scale needs a known size, which is not allowed, so it is reported as unknown | note in the report |
| F. Validate | `validate` | All checks, flags and figures | `out/report/*` |
| Render | `render-map` | Draws the combined floor mosaic | `out/mosaic.png` |
| G. Use | `map --cam --u --v` | One pixel → floor position + 95% ellipse + warning outside the clicks | printed result |
| All of B–F | `run` | Runs distort → solve → rectify → scale → validate | all of the above |

### Optional models (each switchable in `config.yaml`; the pipeline works with all of them off)

| Command | Model | Role |
|---|---|---|
| `propose-lines`, `propose-pairs`, `propose-floor`, `propose-people` | Line, feature and people detectors | Suggest clicks; used only after you accept them in the clicker |
| `check-geocalib` | GeoCalib | Checks focal length, roll and tilt; can be a soft prior for the 3D camera model |
| `check-up` | YOLO11-pose (Truong et al. 2019) | Checks the "up" direction from standing people |
| `diagnose-depth` | VGGT | Geometry check; it may feed the solver only if it lowers the held-out error |

### Research checks (`diagnostics/`, not in the main pipeline)

| Check | Script | Result (2026-11) |
|---|---|---|
| Step 0: 3D camera model per camera | `score_camera3d.py` | Did not beat the current map, which stays the default |
| Step 1: up direction from people | `check-up` | Agrees with the map and GeoCalib to about 2° |
| Step 2: same person in two cameras as extra matches | `score_people.py` | Feet too noisy (about 0.8 tile); paused |
| Tracks check (re-ID feet gap) | scratch script | About 0.8 tile near the clicks; breaks down more than 2 tiles away |

---

## 4. Outputs

| Output | File | Content |
|---|---|---|
| Floor maps | `out/H/<cam>_img2ground.npy`, `<cam>_ground2img.npy` | 3×3 homography per camera, undistorted pixels ↔ floor (tiles) |
| Map bundle | `out/maps.json`, `out/joint.json`, `out/rectify.json` | Maps, lens values, reference camera, unit |
| Lens | `out/distortion/<cam>.json`, `out/undistorted/<cam>.png` | λ per camera and straightened images |
| Uncertainty | `out/mc_maps.npz` | Monte-Carlo samples of the maps |
| Report | `out/report/validation_report.md`, `validation.json` | Flags, tables and figures |
| Figures | `out/report/mosaic_figure.png`, `uncertainty_heatmap.png`, `checker_*.png`, `residuals_*.png`, `warped_*.png` | Visual checks |
| Mosaic | `out/mosaic.png` | All three cameras on one floor |
| Point query | `map` command | Floor (x, y) in tiles, 95% ellipse, inside/outside the clicks |
| Log | `out/groundmap.log` | Run log |

**Units:** tiles. **Reference camera:** cash_counter. **Absolute scale:** unknown (stated, not guessed).

---

## 5. The improvement loop

```mermaid
flowchart LR
    A["run"] --> B["Read the report flags"]
    B --> C{"Clustered, extrapolated<br/>or high error?"}
    C -- yes --> D["Add spread-out clicks<br/>(especially cash–main)"]
    D --> A
    C -- no --> E["Done"]
```
