# groundmap: end-to-end pipeline

groundmap places three CCTV views (cash_counter, display_view, main_entry) on **one shared 2D
floor map**, measured in floor tiles. Each position comes with an honest uncertainty.

---

## 1. Inputs

The user supplies **only** these two things.

| # | Input | Where | Notes |
|---|---|---|---|
| 1 | Camera frames (one still per camera) | `frames/` | 1920×1080 |
| 2 | Manual clicks made in the clicker | `clicks/` | The solver's only geometric input |

**The tool never asks for** a floor plan, camera specs, EXIF data, measured distances, extra
photos or extra views. Anything that would need them, such as absolute scale in metres, is
reported as *unknown*.

Settings live in `config.yaml` (no scene data). The result is computed from the clicks with
geometry alone; no AI model is used.

### Click types

| Command | You click | File | Used for |
|---|---|---|---|
| `click-lines` | Straight edges (tile lines, wall bottoms) | `lines_<cam>.json` | Lens correction |
| `click-pairs` | The same floor point in two cameras | `pairs_<a>__<b>.json` | Placing cameras on one floor |
| `click-metric` | Right angles and equal-length sides | `metric_<cam>.json` | Squaring up the floor |

---

## 2. Flow chart

```mermaid
flowchart TD
    %% ---------- inputs ----------
    subgraph IN["INPUTS (user supplies only these)"]
        F["Camera frames<br/>frames/"]
        U(("User<br/>clicks"))
    end

    %% ---------- clicker ----------
    CL["CLICKER<br/>click-lines | click-pairs | click-metric"]
    CF[("clicks/*.json<br/>source of truth")]

    F --> CL
    U --> CL
    CL --> CF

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

    %% ---------- outputs ----------
    subgraph OUT["OUTPUTS (out/)"]
        O1["Floor maps H<br/>out/H/*_img2ground.npy<br/>out/maps.json"]
        O2["Validation report<br/>out/report/validation_report.md"]
        O3["Figures: mosaic,<br/>uncertainty heatmap, checkers"]
    end
    VA --> OUT

    %% ---------- review the report ----------
    O2 --> DEC{"Report check:<br/>held-out error small,<br/>few warnings?"}
    DEC -- "yes" --> USE["USE THE MAP<br/>map --cam --u --v<br/>pixel → floor (x, y)<br/>+ 95% ellipse"]
    DEC -- "no" --> FIX["Add more click-pairs,<br/>spread over the floor,<br/>then run again"]
    FIX -.-> CL
```

**Report check:** after each run, read the warnings in the validation report. If the held-out
error is small and few warnings remain (for example, no clustered clicks and little floor
outside the clicked area), use the map. Otherwise, add more matched clicks spread across the
floor and run again; the dashed arrow goes back to the clicker.

---

## 3. Components

| Stage | Command | What it does | Main output |
|---|---|---|---|
| A. Click | `click-*`, `status` | You mark lines, matches and shapes | `clicks/*.json` |
| B. Lens | `distort` | Fits one distortion value λ per camera so the clicked lines become straight | `out/distortion/*.json`, `out/undistorted/*.png` |
| C. Solve | `solve` | Pairwise homographies → chain to cash_counter → joint bundle adjustment of all three maps | `out/joint.json`, `out/H/*.npy` |
| D. Rectify | `rectify` | Removes stretch and shear using the right-angle and equal-length clicks; unit = 1 tile | `out/rectify.json`, `out/maps.json` |
| E. Scale | `scale` | Absolute scale needs a known size, which is not allowed, so it is reported as unknown | note in the report |
| F. Validate | `validate` | All checks, flags and figures | `out/report/*` |
| Render | `render-map` | Draws the combined floor mosaic | `out/mosaic.png` |
| G. Use | `map --cam --u --v` | One pixel → floor position + 95% ellipse + warning outside the clicks | printed result |
| All of B–F | `run` | Runs distort → solve → rectify → scale → validate | all of the above |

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
