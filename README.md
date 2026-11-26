# groundmap: three CCTV views mapped onto one floor plan

`groundmap` maps the three store cameras (`cash_counter`, `display_view`, `main_entry`) into a
single 2-D ground-plane coordinate system. The only inputs are the camera frames (optionally
footage) and points you click. It uses planar homographies only. The floor is assumed flat,
and there are no learned 3-D models in the solver.

```
frames + clicks ─► distort ─► solve ─► rectify ─► scale ─► validate / render-map
                  (lambda)   (H_i, BA)  (metric)  (1.7 m)   (report, mosaic, MC ellipses)
                                                              │
                                    image_to_ground(cam, u, v) ◄┘  (for person tracking)
```

## What it can and cannot recover from these inputs

| quantity | possible? | how |
|---|---|---|
| lens distortion | yes | straight edges you mark (division model) |
| cameras in one consistent frame | yes, **if** they share clicked floor points | homographies + bundle adjustment |
| correct angles and length *ratios* | yes, **if** you mark right angles / squares / tiles | Liebowitz–Zisserman rectification |
| absolute scale (metres) | **only** under the human-height assumption (mean 1.7 m, roughly 5–10 % uncertainty) | head/foot clicks of ≥ 10 people |
| a camera with no floor overlap | **no**: detected, reported, and left out of the map | overlap graph |

The tool never asks for a floor plan, camera data, EXIF, measured distances or extra views. If a
result needs such input (for example absolute scale without people), the logs, `maps.json` and
the report say so instead.

## Install

```bash
pip install -r requirements.txt          # numpy scipy opencv-python matplotlib pyyaml pytest
python -m pytest                          # 59 tests, ~1 min (synthetic data only)
python demo_synthetic.py                  # full pipeline on a virtual store vs ground truth
```

The core is pure Python plus OpenCV and runs on x86-64 and on ARM (aarch64, for example the
NVIDIA GB10 VM). The optional assistants need `torch`, `transformers` and `ultralytics`. On the
GB10 (Blackwell) install a CUDA 12.8+ aarch64 torch build. `assist.device: auto` then picks
`cuda`, and falls back to CPU everywhere else. Nothing depends on x86-only tools.

## Step-by-step on the real frames

All commands are `python -m groundmap.cli [--config config.yaml] <command>`.
`status` shows what has been clicked so far.

1. **Straight lines for distortion** (per camera, at least 3 lines, ideally 8–15, spread toward
   the image borders):
   `click-lines --cam main_entry`. Click 4–12 points along each edge that is straight in
   reality (wall/floor joint, counter edge, window mullion, tile joint), then press `n`.
   *Do not* use the timestamp or camera-name overlay: it is drawn after the lens and is not
   distorted. Then run `distort`. Optional: `propose-lines` (LSD) pre-fills candidates that you
   accept with `y` or reject with `x`.
2. **Floor correspondences** for every camera pair that shares floor
   (`click-pairs --cams cash_counter main_entry`). Click the same **floor** point in camera A,
   then in camera B: tile corners, rug corners, the points where furniture legs touch the
   floor, door-threshold corners. Aim for 12+ per pair, spread over the shared area. Do **not**
   click reflections in the glossy floor, table tops or seat cushions, which are not on the
   floor plane. Give a match an `id` (edit the JSON) if the same point is clicked in more pairs.
   The status bar warns when points are nearly collinear or clustered.
3. `solve`: pairwise homographies (MAGSAC++ and Levenberg–Marquardt), the overlap graph,
   detection of disconnected cameras, choice of the reference camera, chaining, and joint
   bundle adjustment. 30 % of clicks are held out for validation.
4. **Shape constraints** (any placed camera): `click-metric --cam ...`. Keys `1`–`6` choose
   right angle (A, O, B), square, rectangle, parallel, perpendicular, or equal length. Or use
   `click-tiles --cam ...` to mark a rows × cols grid of tile corners (`t` sets the size).
   Then run `rectify`. Without constraints the map stays projective, and the report says so.
5. **Scale (optional)**: `click-people --cam ...`. For each fully visible standing person
   click the top of the head, then the floor point between the feet (at least 10 people in
   total). Then run `scale`. Optional: `propose-people` runs YOLO-pose on the frames and footage.
6. **Floor masks (optional, used for ZNCC)**: `click-mask --cam ...` (or `propose-floor`).
7. `validate` writes `out/report/validation_report.md`, plots and the Monte Carlo map samples.
   `render-map` writes the mosaic only. `run` executes stages 3–7 on existing clicks.

Clicker controls: left click adds a point. Use the mouse wheel or `+`/`-` to zoom, right- or
middle-drag (or `i j k l`) to pan, and `f` to fit. `u` or Backspace undoes, `n` or Enter
finishes a group, `c` toggles sub-pixel corner refinement (`cv2.cornerSubPix`; on by default
for pairs, tiles and metric), `s` saves, and `q` or Esc saves and quits. When reviewing
proposals, `y` accepts and `x` rejects. There is no bulk accept.

## Outputs (`out/`)

| file | content |
|---|---|
| `distortion/<cam>.json`, `undistorted/<cam>.png` | lambda, straightness RMS before/after, undistorted frame (+ its affine) |
| `pairs.json`, `joint.json` | pairwise H, inliers/outliers, held-out errors, BA results, loop closure |
| `rectify.json`, `scale.json` | rectifying homography + gauge, scale factor and spread |
| `maps.json`, `H/<cam>_img2ground.npy`, `H/<cam>_ground2img.npy` | final maps (**undistorted** pixels ↔ ground) |
| `mosaic.png`, `report/mosaic_figure.png` | blended ground-plane mosaic, control-point hulls |
| `mc_maps.npz`, `report/uncertainty_heatmap.png` | Monte Carlo map samples, position-uncertainty heatmap + ellipses |
| `report/validation_report.md`, `validation.json` | all checks and auto-flags |
| `groundmap.log` | log of every run |

## Using the map for tracking

```python
from groundmap.mapping import GroundMapper
gm = GroundMapper("out")
p = gm.image_to_ground("main_entry", u=812.0, v=640.0)   # clicked/detected DISTORTED pixel
p.x, p.y, p.cov, p.ellipse_95, p.inside_control_hull      # ground units in p.units
q = gm.ground_to_image("cash_counter", p.x, p.y)          # -> distorted pixel, q.visible
xy, cov, inside = gm.image_to_ground_many("main_entry", detections_uv)
```

The ellipse combines the query-point click noise (`sigma_px`, default 1.5) with the map
uncertainty from the Monte Carlo samples, after `validate` has been run. The human-height
scale uncertainty is a common factor and is not included in the ellipse.
`inside_control_hull == False` means extrapolation.

## Equations

**Division model** (Fitzgibbon 2001), with d = (x_d − c)/r_n, c the image centre and r_n half
the diagonal:

  x_u = c + r_n · d / (1 + λ‖d‖²), and the inverse r_d = (1 − √(1 − 4λ r_u²)) / (2λ r_u).

λ minimises Σ (n_lᵀ(x_u − c_l) · s_d/s_u)² over all marked polylines l. Here (c_l, n_l) is the
total-least-squares line of the undistorted points, and s_d/s_u (point spread before/after)
keeps the cost in original pixels and blocks the trivial "shrink everything" solution. This
uses `scipy.optimize.least_squares` after a coarse 1-D scan. σ_λ comes from (JᵀJ)⁻¹. The Brown
fallback uses x_d = x_u(1 + k₁r² + k₂r⁴) with `cv2.initUndistortRectifyMap`.

**Normalised DLT** (Hartley): T normalises each point set (centroid 0, mean distance √2). The
estimate is H = T_b⁻¹ Ĥ T_a, with Ĥ the smallest right singular vector of the 2N×9 DLT
matrix. Robust estimation uses `cv2.USAC_MAGSAC`. Inliers are then re-classified with the
scale-aware error e/√((1 + s²)/2), where s² = |det ∂(Hx)/∂x| = |det H|/w³. A 1-px click where
H magnifies (far floor in A, near in B) otherwise looks like an outlier.

**LM refinement** minimises the symmetric transfer error
Σ‖π(H a_k) − b_k‖² + ‖π(H⁻¹ b_k) − a_k‖², with H = T_b⁻¹ Ĥ₀(I + D) T_a and D₃₃ = 0 (8 unknowns).

**Covariance of H.** First order (Criminisi et al. 1999): Λ_h = σ² J Jᵀ, where J = ∂h/∂(all
click coordinates) is taken numerically through the normalised DLT and h is the unit-norm
vec(H). Point transfer: Λ_x = J_x Λ_h J_xᵀ. Monte Carlo with σ = 1.5 px is available
(`covariance: monte_carlo`), and the tests check that the two agree.

**Joint planar bundle adjustment.** Unknowns: G_i (common plane → image i) for i ≠ ref, and
ground points X_k. Minimise Σ_ik ρ(‖π(G_i X_k) − u_ik‖²), where ρ is the Huber loss
(implemented as IRLS). The gauge is fixed by G_ref = I, so the common frame is the reference
camera's undistorted image plane. The initial values come from chaining pairwise homographies
along a maximum spanning tree of the overlap graph. Optionally λ_i is refined too: residuals
are then measured in distorted pixels and the line-straightness residuals are added. Loop
closure checks H_{c→a} H_{b→c} H_{a→b} ≈ I and reports the pixel displacement of camera a's
own clicks.

**Metric rectification** (Liebowitz & Zisserman 1998):
H_r = H_A H_P T, with H_P = [[1,0,0],[0,1,0],[l₁,l₂,1]] (vanishing line) and
H_A = [[1/β, −α/β, 0],[0,1,0],[0,0,1]] (circular points (α ∓ iβ, 1, 0)). The four unknowns are
fitted to shape residuals: cos θ for right angles and perpendiculars, sin θ for parallels, and
log(|s₁|/|s₂|) for equal lengths and square sides. All of these are clickable shapes, so no
numbers are entered. Initialisation uses H&Z §2.7.3, where lᵀ C*∞ m = 0 for orthogonal line
pairs (≥ 5) is solved linearly and C*∞ = U diag(1,1,0) Uᵀ is decomposed. A multistart grid is
used if that fails. The result is fixed up to a similarity by this gauge:

- the dominant floor direction becomes the x axis: θ = ¼ atan2(Σ sin 4φ, Σ cos 4φ);
- the map is not mirrored: det J > 0 from the reference image, with y pointing down;
- the origin is at the minimum corner of the control points;
- 1 unit = the mean tile/square side if squares were marked ("tile units").

**Human-height scale.** For a metric ground map M (ground → image), the principal point p is
the image centre and pixels are square. Zhang's constraints h₁ᵀωh₂ = 0 and
h₁ᵀωh₁ = h₂ᵀωh₂, with ω = diag(f⁻², f⁻², 1), give f; the two estimates are cross-checked.
Then [r₁ r₂ t] = K⁻¹M/‖·‖, R = [r₁ r₂ r₁×r₂] and P = K[R|t]. A person's height is the Z that
minimises ‖π(P[X_f, Y_f, Z, 1]) − head‖. The scale is k = 1.7 m / mean(Z). The report gives
the spread, the standard error, each camera's height in metres as a sanity check, and the
roughly 5–10 % caveat.

**Validation.**

- Held-out matches are scored with the model solved without them, by three measures:
  1. the optimal-ground-point reprojection RMS, which is about σ when the model is right;
  2. transfer error in each image;
  3. ground distance in map units.
- Monte Carlo: all clicks are perturbed by N(0, σ²), then the BA and rectification are re-run.
  Each sample is aligned to the nominal control points by an Umeyama similarity (gauge
  removal) and gives one sample map per camera. A grid point's covariance is
  cov_s(F_s(undistort(u + ε_s))).
- ZNCC = Σ(a − ā)(b − b̄) / √(Σ(a − ā)² Σ(b − b̄)²) over overlapping warps on the floor masks,
  computed on intensities and on gradient magnitudes.
- Tile regularity: an affine lattice o + j·a + i·b is fitted to the mapped tile corners. The
  report gives |a|/|b| (target 1), ∠(a, b) (target 90°) and the residual as a % of a cell.

**Auto-flags:**

- collinear or clustered clicks;
- a radial residual pattern (residuals mostly radial and correlated with radius, meaning
  under-corrected distortion);
- loop closure above the threshold;
- rendered floor outside the control-point hull (extrapolation);
- low ZNCC;
- a non-metric or unscaled map;
- disconnected cameras;
- an ill-conditioned rectification.

## Optional model assistants (all off by default)

They reduce clicking. They never replace the manual-click homography as the source of truth.

- Every assistant writes to `proposals/` only.
- The solver reads `clicks/` only, and a proposal reaches `clicks/` only after you accept it
  individually in the clicker. Accepted items keep their `source` (for example `yolo-pose`).
- With every assistant disabled the pipeline is unchanged.

| switch (`assist.*.enabled`) | command | model | why / safeguards |
|---|---|---|---|
| `lines` | `propose-lines` | OpenCV LSD (no download) | Segments chained with a small turn angle, so distorted straight edges are kept and corners are not. Edges far from the centre rank first. |
| `matching` | `propose-pairs` | SIFT + ratio + mutual check (OpenCV); LoFTR if `kornia` is installed | Only on **confirmed floor masks**. MAGSAC verification with a minimum inlier count *and* ratio, because tiles cause period-shifted false matches. Thinned to one per cell. Often returns nothing for wide baselines, which is expected. |
| `floor` | `propose-floor` | SegFormer ADE20K (`floor`, `rug`, `carpet`) | Polygons for mask mode. Glossy floors with reflections fool it: on `main_entry` the small b0 model labelled the wooden counter as floor and missed most of the reflective tiles. Use b2 or larger, and always edit the result. |
| `people` | `propose-people` | ultralytics YOLO11-pose on the frames and `assist.people.footage` | Requires head + both ankle keypoints, no contact with the frame border, and an upright box. The clicker shows the footage frame the person came from. Tagged as lower confidence than manual clicks. Reject repeats of the same person. |
| `depth` | `diagnose-depth` | Depth Anything V2 (transformers) | **Diagnostic only**, written to `out/diagnostics/` and never fed to the solver. Reports the Spearman correlation between the model's relative depth and the homography's inverse depth on the floor mask, plus the specular-pixel fraction. Unreliable on glossy floors and with residual distortion. |

Not implemented, on purpose or for now: VGGT (optional, diagnostic-only per the brief),
automatic time-offset estimation between cameras, and foot-point refinement from footage
beyond the pose heuristic. These are listed rather than faked.

## Synthetic demo (ground truth)

`python demo_synthetic.py` builds a 14 m × 10 m tiled store with three cameras
(λ = −0.28/−0.22/−0.32, f ≈ 600–640 px, height 3–3.2 m). It writes clicks with 1 px noise and
two gross outliers per pair, then runs every stage. A typical result (seed 0):

```
lambda          true -0.2800 / -0.2200 / -0.3200   fitted -0.2884 / -0.2092 / -0.3218
shape error (similarity-aligned): RMS 2.3 cm, p95 4.8 cm over 6692 floor points
absolute error (rigid-aligned):   RMS 3.1 cm;  human-height scale error -0.6 %
camera heights  true 3.00/3.00/3.20 m   estimated 2.98/2.96/3.18 m
```

`--disconnect main_entry` points one camera at a separate room. It is reported as not placed,
and `image_to_ground` refuses it.

## Code layout

`groundmap/`

- `geometry.py`: shared projective helpers.
- `io_utils.py`: configuration and file naming.
- `clicker.py`: the point picker (headless `ClickSession` and the OpenCV GUI).
- `distortion.py`
- `homography.py`
- `joint_solver.py`
- `metric.py`
- `render.py`
- `validate.py`
- `mapping.py`
- `pipeline.py`: the stages.
- `synthetic.py` and `demo.py`
- `assist/`: the optional models.
- `cli.py`

Tests in `tests/` use synthetic data only.
