"""Run the PCA-axis + ICP pose estimator on rendered scenes, once per depth image type.

Usage (inside the pixi env):
    python pose_estimation/src/run_pose_estimation.py                     # all rendered scenes
    python pose_estimation/src/run_pose_estimation.py --scenes <dir> ...  # selected scenes

Every part is segmented with the ground-truth instance mask, so the only thing that changes between
runs is the depth image (ideal vs. camera model). No ground-truth pose is used here: the estimates
are scored against labels.json by evaluation/src/run_evaluation.py.

Output: pose_estimation/local_data/<timestamp>/estimates.json
    {"config": ..., "scenes": {scene_name: scene_dir},
     "estimates": [one entry per (scene, depth input, part) with T_coarse / T_final (obj2cam, 4x4 or
                   null) and the estimator's own statistics]}
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

PROJ_ROOT_DIR = os.environ.get("PROJ_ROOT_DIR")
if PROJ_ROOT_DIR is None:
    raise EnvironmentError("PROJ_ROOT_DIR environment variable is not set. Please activate the pixi environment.")
if PROJ_ROOT_DIR not in sys.path:
    sys.path.insert(0, PROJ_ROOT_DIR)

from camera.src.RealSense import RealSenseModel  # noqa: E402
from mesh_model import build_object_model  # noqa: E402
from pose_estimator import PoseEstimator  # noqa: E402

POSE_ESTIMATION_DIR = os.path.join(PROJ_ROOT_DIR, "pose_estimation")
SCENE_DATA_DIR = os.path.join(PROJ_ROOT_DIR, "scene_constructor", "local_data")
SETUP_NAME = os.environ.get("SETUP_NAME") or "DEFAULT"
DEPTH_UNIT_M = 0.001  # depth PNGs are uint16 in millimetres -> multiply to get metres


def read_config():
    with open(os.path.join(POSE_ESTIMATION_DIR, "config", SETUP_NAME, "pose_estimation.yaml"), "r") as f:
        return yaml.safe_load(f)


def find_scenes(depth_inputs):
    """Rendered scene folders that contain labels and every requested depth image."""
    needed = ["labels.json", "scene.json", "instance.png"] + [f"{d}.png" for d in depth_inputs]
    scenes = []
    for name in sorted(os.listdir(SCENE_DATA_DIR)):
        path = os.path.join(SCENE_DATA_DIR, name)
        if os.path.isdir(path) and all(os.path.exists(os.path.join(path, n)) for n in needed):
            scenes.append(path)
    return scenes


def to_json(x):
    """Pose / float -> JSON-friendly value (4x4 nested list, None for missing or non-finite)."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x.tolist()
    return float(x) if np.isfinite(x) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="*", help="Scene folders (default: every complete one in scene_constructor/local_data)")
    args = parser.parse_args()

    cfg = read_config()
    depth_inputs = cfg["depth_inputs"]
    rng = np.random.default_rng(cfg.get("rand_seed", 0))  # seeds the surface sampling of the mesh models

    camera = RealSenseModel()
    K = np.asarray(camera.K, dtype=np.float64)
    estimator = PoseEstimator(cfg, K)

    scenes = args.scenes if args.scenes is not None else find_scenes(depth_inputs)
    if not scenes:
        raise FileNotFoundError(f"No rendered scene with {depth_inputs} found in {SCENE_DATA_DIR}")

    out_dir = os.path.join(POSE_ESTIMATION_DIR, "local_data", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    estimates, scene_dirs = [], {}
    for scene_dir in scenes:
        scene_name = os.path.basename(os.path.normpath(scene_dir))
        scene_dirs[scene_name] = os.path.abspath(scene_dir)
        with open(os.path.join(scene_dir, "labels.json")) as f:
            labels = json.load(f)
        with open(os.path.join(scene_dir, "scene.json")) as f:
            scene = json.load(f)
        instance = cv2.imread(os.path.join(scene_dir, "instance.png"), cv2.IMREAD_ANYDEPTH)

        # One mesh model per visible part, shared by all depth inputs
        parts = []
        for obj in labels["objects"]:
            if obj["visible_pixels"] < cfg["min_visible_pixels"]:
                continue
            length = scene["objects"][obj["name"]].get("length")
            model = build_object_model(obj["part_type"], length, cfg["model"]["num_samples"],
                                       cfg["model"]["voxel_size"], rng)
            parts.append((obj, length, model))

        for depth_input in depth_inputs:
            depth_mm = cv2.imread(os.path.join(scene_dir, f"{depth_input}.png"), cv2.IMREAD_ANYDEPTH)
            depth_m = depth_mm * DEPTH_UNIT_M
            for obj, length, model in parts:
                res = estimator.estimate(depth_m, instance == obj["instance_id"], model)
                estimates.append({
                    "scene": scene_name, "depth_input": depth_input, "name": obj["name"],
                    "part_type": obj["part_type"], "length": length, "visible_pixels": obj["visible_pixels"],
                    "num_scene_points": res["num_scene_points"], "num_hypotheses": res["num_hypotheses"],
                    "num_coarse_inliers": res["num_coarse_inliers"], "score_coarse": to_json(res["score_coarse"]),
                    "score": to_json(res["score"]), "fitness": to_json(res["fitness"]),
                    "rmse_mm": to_json(res["rmse"] * 1000), "time_s": res["time_s"],
                    "T_coarse": to_json(res["T_coarse"]), "T_final": to_json(res["T_final"]),
                })
                print(f"[{scene_name} | {depth_input}] {obj['name']:>6} {obj['part_type']:<20} "
                      f"pts {res['num_scene_points']:4d}  score {res['score']:.2f}  "
                      f"fitness {res['fitness']:.2f}  {res['time_s']:.2f} s")

    path = os.path.join(out_dir, "estimates.json")
    with open(path, "w") as f:
        json.dump({"config": cfg, "scenes": scene_dirs, "estimates": estimates}, f, indent=1)
    print(f"\nEstimates written to: {path}")
    print("Evaluate them with: python evaluation/src/run_evaluation.py  (latest run by default)")


if __name__ == "__main__":
    main()
