# Generate labelled synthetic RGB-D images

This work presents a pipeline, based on [BlenderProc](https://github.com/DLR-RM/BlenderProc), that generates labelled synthetic RGB-D images of aluminium profiles. It models the noise of a real depth camera and evaluates how much this noise degrades a pose estimation algorithm.

<img src="assets/teaser.png">

Examples of a generated RGB image, label image, rendered depth and estimated depth.


# Quick Start
The project uses pixi: the dependencies are downloaded the first time a task is run.

Download the BlenderProc textures. You don't need to wait for the whole download: you can stop it early, or open a new terminal and continue once the first textures have been downloaded.

> [!IMPORTANT]  
> Download the textures for the best results: stereo matching needs textured surfaces (see Troubleshooting).

```
pixi run download_textures 
```

Render a scene (results are saved in `scene_constructor/local_data`):
```
pixi run render 
```

Run the pose estimation (results are saved in `pose_estimation/local_data`) and the evaluation (results are saved in `evaluation/local_data`):
```
pixi run pose_estimation 
pixi run evaluation
```

Run the experiment: generate 10 scenes and compare the pose estimation on ideal and degraded depth.

> [!WARNING]  
> The experiment first deletes the `local_data` folders of `scene_constructor`, `pose_estimation` and `evaluation` (`evaluation/clean_local_data.sh`). Move any results you want to keep before running it.

```
pixi run experiment
```

## Repository layout
```
camera/              D435i camera model (src/RealSense.py) + datasheet parameters (datasheet/*.yaml)
scene_constructor/   part selection and resizing (aluminium_profile/), Blender scene: placement, physics,
                     rendering and labels (src/run_blender_sim.py)
pose_estimation/     PCA-axis + ICP pose estimator, writes estimates.json
evaluation/          metrics, overlays and the experiment script (run_evaluation.sh)
assets/              images used in this README
local_data/          downloaded BlenderProc textures (cc_textures/)
```


## Pipeline
`pixi run render` creates one scene in a new `scene_constructor/local_data/<timestamp>/` folder, in four steps:

1. **Scene construction**: a random number of 40-series aluminium profiles (1 to 50), each with a random profile type and length (0.05 to 0.35 m). They are placed at random collision-free poses, then dropped onto the ground with a 5 s rigid-body simulation. The ground gets a random texture; random point lights and a dot-pattern projector light the scene.
2. **Rendering**: a stereo RGB pair, the ideal Z-depth (no antialiasing) and the segmentation, all for the left camera. OpenCV's SGBM stereo matching on the pair gives the stereo depth.
3. **Camera model** (`camera/src/RealSense.py`): ideal depth + stereo depth -> D435i-like degraded depth (see below).
4. **Output format**: one folder per scene, with:
   - `rgb.png`: left camera image.
   - `ideal_depth.png`, `stereo_depth.png`, `degraded_depth.png`: uint16 depth in mm, 0 = no depth; `*_colormap.png` are colour previews.
   - `semantic.png`: uint8 class per pixel, 0 = background, 1 = aluminium part.
   - `instance.png`: uint16 instance mask, 0 = no part, k+1 = part `obj_k`.
   - `labels.json`: camera pose and, for every part, its instance id, profile type, visible pixels, 2D bounding box and 6D pose (`obj2world`, and `obj2cam` in metres in the OpenCV camera frame).
   - `labels_vis.png`: colour overlay of the instances for quick inspection.
   - `scene.json`: profile types, lengths, sampling ranges and final poses, for reproducibility.

   The format is custom (not COCO or BOP), but it contains what those formats need: instance masks, 2D boxes and 6D poses.


# Depth Camera Model

In this code we aim at presenting a simple model for the [RealSense D435i](https://www.realsenseai.com/product-family/430-series/) depth model. The table below is taken from the camera datasheet (`Intel-RealSense-D400-Series-Datasheet-October-2024.pdf`, p. 90):

<img src="assets/DepthQualitySpec.png">

- **Z-accuracy**: how close the reported depth values are to the actual distance (ground truth, GT).
- **Fill rate**: the fraction (%) of the depth image that contains valid pixels.
- **RMS error (spatial noise)**: the intrinsic variation of the depth values across a region of interest (ROI), assuming a planar target.
- **Temporal noise**: the variation of the depth values over time.


Model-based approaches to depth noise run a stereo matching algorithm on synthetic images to simulate the error of a real stereo camera. OpenCV provides such an algorithm, [StereoSGBM](https://docs.opencv.org/4.13.0/d2/d85/classcv_1_1StereoSGBM.html), which can be used directly in BlenderProc. Once the stereo depth is computed, I define the relative error as $err_{rel} = (depth_{stereo}-depth_{GT})/depth_{GT}$. Its magnitude depends on SGBM and on the render, not on the D435i, so I keep only its spatial pattern: I remove its median and divide by its robust standard deviation ($1.4826 \cdot MAD$, which ignores the few large mismatches). The pattern is then rescaled to the datasheet **RMS error** (2 %).

Because that pattern is centred at zero, the **Z-accuracy** is added separately as a systematic error. Z-accuracy is the signed median error of a frame, averaged over N frames. On a real camera it comes from calibration errors (baseline, focal length, disparity offset), so it is the same for the whole frame. For each scene I therefore sample one offset $b \sim \mathcal{U}(-2\%, 2\%)$, which treats the datasheet value as the worst case, and apply it to every valid pixel:

$$ depth = depth_{GT}\,(1 + b + 0.02 \cdot pattern) $$

The sampled $b$ is stored as `depth_noise.z_bias` in the scene's `scene.json`. Temporal noise is not modelled, since each scene is a single frame. All parameters (`z_accuracy_bias`, `spatial_noise`, `invalid_pixels_rate`, `glare_val`, `glare_blob_size`) are in [camera/datasheet/RealSenseD435i.yaml](camera/datasheet/RealSenseD435i.yaml).

Finally, I added the `Fill Rate` and a glare effect on the pixels that belong to the metallic aluminium profiles and reflect the ambient light. Depth drops whenever there is a reflection in the RGB image, because the projector does not work correctly on reflective surfaces. I therefore modelled this effect:

```python
rgb_val = rgb_image.mean(axis=2)
glare = rgb_val > self.noise["glare_val"]
```

Defining $RGB_{VAL}$ as the mean of the three color channels, i.e.:
$$ RGB_{VAL} = rgb\_image.mean(axis=2)$$

I defined a threshold above which the depth of an aluminium part is lost to glare, i.e.,

$$ depth[(RGB_{VAL} > Glare_{val}) \land part] = 0 $$

where $Glare_{val}=210$ and $part$ is the mask of the aluminium parts (the background is never affected). The resulting holes are then enlarged with a 3x3 dilation (`glare_blob_size`), because real glare removes small blobs rather than isolated pixels. A higher $Glare_{val}$ makes glare rarer: since $RGB_{VAL}$ cannot exceed 255, $Glare_{val}=255$ disables the effect completely.

Note that this model is simple: it would fail, for example, on a white-painted aluminium profile. However, because it is simple and effective, I included it in the depth model.
The final depth combines the fill rate effect, the glare effect and the scaled stereo matching error.
Visual results are shown in the following table:

|RGB|Depth model| 
|---|---| 
|<img src="assets/final_degraded_depthRGB.png" width=400/>|<img src="assets/final_degraded_depth.png" width=400/>| 


Note that if the background is shiny as well, the depth can be corrupted, e.g.:

|RGB|Depth w/ Reflecting Background (Metal049A)| 
|---|---| 
|<img src="assets/Reflect_degraded_depthRGB.png" width=250/>|<img src="assets/Reflect_degraded_depth.png" width=4000/>| 



I added a light projector to reduce the stereo matching errors on backgrounds without texture. However, if you run the code without background textures, the resulting depth may still be poor.

**Output**: all outputs are saved in the `scene_constructor/local_data` folder: RGB image, ideal depth, degraded depth, stereo-matching-only depth, a description of the scene (for reproducibility) and the labels.

# Pose Estimation
I built a simple object pose estimation (OPE) algorithm, based on PCA and ICP, to estimate the pose of each object.



|OPE Ideal Depth| OPE Degraded Depth| 
|---|---| 
|<img src="assets/ope_ideal_depth.png" width=400/>|<img src="assets/ope_degraded_depth.png" width=400/>| 

I generated 10 random scenes and measured how much the performance degrades with the degraded depth:

| Depth input | Parts | Recall coarse | Recall +ICP | ADD-S [mm] | Axis [deg] | Centre [mm] |
|---|---:|---:|---:|---:|---:|---:|
| Ideal depth | 195 | 100.0% | 100.0% | 3.5 | 0.5 | 4.4 |
| Degraded depth | 195 | 84.1% | 84.6% | 7.5 | 6.3 | 18.0 |

**Metrics.** Every visible part (at least 300 visible pixels) is segmented with its ground-truth instance mask, and its pose is estimated twice: once on the ideal depth and once on the degraded depth. The depth image is the only input that changes, so the difference between the two rows is due to the depth noise alone.

- **parts**: number of evaluated parts, summed over the 10 scenes.
- **ADD-S** (Average Distance of model points, Symmetric): 2000 points are sampled on the part's mesh; for each point in the ground-truth pose, it takes the distance to the closest point of the mesh in the estimated pose, and averages these distances. Unlike ADD, which compares each point with the same point, ADD-S does not penalise the symmetries of the profiles (90°/180° rotations about the extrusion axis, end-for-end flip), which cannot be told apart from depth alone. The table reports the median over all parts, in mm.
- **recall**: fraction of parts whose ADD-S is below 10% of the part's diameter (its bounding-box diagonal), the success criterion used by the BOP benchmark. *recall coarse* is computed on the best pose hypothesis before refinement, *recall +ICP* after the ICP refinement, so the gap between the two shows what ICP adds.
- **axis**: median angle between the estimated and the ground-truth extrusion axes (object z axis), regardless of direction. It tells whether the profile is oriented correctly, which is what a grasp needs.
- **centre**: median distance between the estimated and the ground-truth bounding-box centres, in mm. Like ADD-S, it is not affected by the symmetries.

Medians are computed over the parts that received an estimate. The per-part results (`evaluation/local_data/<run>/results.csv`) also contain ADD and the full rotation error; they are not reported here because they penalise poses that are equivalent under the symmetries.


# Troubleshooting

If your background has no texture, download the BlenderProc textures: textured surfaces also help the stereo matching algorithm. Run `pixi run download_textures`.


# Licence

The code is released under the [Apache License 2.0](LICENSE). The aluminium profile meshes in `scene_constructor/aluminium_profile/` are third-party models under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): they may not be used commercially. See [their README](scene_constructor/aluminium_profile/README.md) for the authors and sources.
