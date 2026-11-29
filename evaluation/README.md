# Evaluation

Scores a pose estimation run against the ground truth and compares the depth inputs (ideal vs. degraded).

```
pixi run pose_estimation     # -> pose_estimation/local_data/<timestamp>/estimates.json
pixi run evaluation          # evaluates the latest run
python evaluation/src/run_evaluation.py --run pose_estimation/local_data/<timestamp> [--no-overlays]
```

Inputs: `estimates.json` of the run, and the ground-truth `obj2cam` of every part from its scene's
`labels.json`. Parameters: `config/<SETUP_NAME>/evaluation.yaml`.

Outputs in `local_data/<run timestamp>/`:
- `results.csv`: one row per (scene, depth input, part), estimator statistics + pose errors
- `summary.json`: recall and median errors per depth input
- `overlays/`: 3D oriented boxes on the RGB, ground truth in green, estimate in red

## Metrics (`src/metrics.py`)

ADD-S (symmetric parts) with success at < 10 % of the diameter (BOP), plus ADD, rotation error,
extrusion-axis error (sign-agnostic) and bbox-centre error. They are reported both for the best coarse
hypothesis (`coarse_*`) and after ICP. The mesh is rebuilt with `pose_estimation/src/mesh_model.load_mesh`
(same resize as the renderer), and its surface samples are seeded so the numbers are reproducible.
