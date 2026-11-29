| Stage | What happens | In → Out |
|---|---|---|
| Inputs | One still frame per camera plus `config.yaml`. Videos are optional and only feed the assistants. | — |
| Clicker | You mark straight edges (`lines_*.json`), the same floor point in two cameras (`pairs_*.json`), and right angles and squares (`metric_*.json`). | frames → `clicks/*.json` |
| Lens correction | Fits one distortion value λ per camera so the clicked lines come out straight. | line clicks → `distortion/*.json`, undistorted frames |
| Camera placement | Pairwise homographies are only an intermediate step. They give the starting guess (chained to the reference camera), let MAGSAC drop bad clicks, and feed the loop-closure and pairwise held-out checks. A bundle adjustment then fits one homography per camera, which becomes the final map. 30% of the clicks are held out for testing. | floor pairs + λ → `pairs.json` (diagnostic), `joint.json` |
| Floor rectification | Uses the right-angle and square clicks to remove stretch and shear, so 1 unit = 1 tile. It also refines the per-camera homographies. Without these clicks the map stays projective. A GeoCalib-only map that needs no square clicks has also been tried as a possible replacement (see below). | per-camera H + shapes → `rectify.json` |
| Validation | Scores the held-out clicks, checks loop closure and image overlap (ZNCC), runs Monte Carlo click noise and raises auto-flags. GeoCalib and the other checks only add diagnostics. | final maps → report, heatmap |
| Outputs | One 3×3 floor map per camera, the report and the mosaic. Pairwise homographies are never saved as the result; they appear only in the report. | files in `out/` |
| Use the map | `GroundMapper.image_to_ground(cam, u, v)` returns a floor position, a 95% ellipse and a warning when the point is outside the clicked area. | pixel → floor (x, y) |
