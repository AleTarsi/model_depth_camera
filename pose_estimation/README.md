# Pose estimation (PCA axis + ICP)

Downstream experiment: does the camera model change the result of a model-based 6D pose estimator?
The same estimator is run on the **ideal** and the **degraded** (RealSense model) depth of every rendered
scene. Parts are segmented with the ground-truth instance mask, so the depth image is the only input
that changes.

```
pixi run pose_estimation                                   # every scene in scene_constructor/local_data
python pose_estimation/src/run_pose_estimation.py --scenes scene_constructor/local_data/<timestamp>
pixi run evaluation                                        # score the latest run (see evaluation/)
```

Parameters: `config/<SETUP_NAME>/pose_estimation.yaml`. Output: `local_data/<timestamp>/estimates.json`
with the coarse and final obj2cam of every part plus the estimator's statistics. No ground-truth pose is
used here; metrics, summary and overlays are produced by `evaluation/src/run_evaluation.py`.

## Pipeline (`src/pose_estimator.py`)

1. **Scene cloud**: back-project the masked depth with the camera K, drop points far from the median depth
   (flying pixels), voxelise.
2. **Hypotheses (PCA axis)**: the extrusion axis is the direction of largest spread of both the scene points
   and the mesh. The mesh axis is aligned with the scene axis (both directions), the roll about it is sampled
   every 5 deg, and the translation puts the centroid of the camera-facing mesh points on the scene centroid.
   If the visible part is shorter than the model (occlusion), the model is also shifted along the axis.
   Parts without a dominant axis try all three principal axes.
3. **Scoring**: *depth fitness*, the fraction of scene points within `icp.fitness_distance` of the posed mesh.
4. **Refinement**: best hypotheses -> damped point-to-plane ICP -> rescored, best one returned.

The mesh is rebuilt from `scene.json` (`part_type`, `length`) with the same resize as
`AluminiumProfile.resize()`, because the resized STLs are deleted after rendering.


## What did not work

The first version used FPFH descriptors + RANSAC/PnP to generate the hypotheses:

- On these untextured extrusions FPFH only tells "flat face / edge / corner" apart: ~1 % of the matches are
  correct, so `cv2.solvePnPRansac` almost never drew an all-inlier 4-point sample (~2 % recall on ideal depth).
  A rigid-consistency graph between matches made it work, but on degraded depth the descriptors got worse and
  most failures were a wrong face matched (axis errors of 30-80 deg).
- Scoring hypotheses by PnP reprojection inliers: a flat patch matched onto any flat face reprojects
  well for many poses. Depth-based scoring is needed.
- On ideal depth, perfectly flat faces gave identical FPFH and k-NN matches collapsed onto a few mesh points.

The PCA-axis generator needs no descriptors and was better on both depth inputs on the same scene
(coarse recall 100 % / 94 % vs 81 % / 81 % for ideal / degraded depth).
