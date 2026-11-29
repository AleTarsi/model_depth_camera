"""Evaluate a pose_estimation run against the ground truth and compare the depth inputs.

Usage (inside the pixi env):
    python evaluation/src/run_evaluation.py                                         # latest run
    python evaluation/src/run_evaluation.py --run pose_estimation/local_data/<timestamp>

Reads <run>/estimates.json (written by pose_estimation/src/run_pose_estimation.py) and the ground-truth
obj2cam of every part from its scene's labels.json. Outputs go to evaluation/local_data/<run name>/:
    results.csv       one row per (scene, depth input, part): estimator statistics + pose errors
    summary.json      aggregated metrics per depth input
    overlays/*.png    3D oriented boxes on the RGB: ground truth in green, estimated pose in red
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import trimesh
import yaml

PROJ_ROOT_DIR = os.environ.get("PROJ_ROOT_DIR")
if PROJ_ROOT_DIR is None:
    raise EnvironmentError("PROJ_ROOT_DIR environment variable is not set. Please activate the pixi environment.")

from camera.RealSense import RealSenseModel  # noqa: E402
from pose_estimation.mesh_model import load_mesh  # noqa: E402
from metrics import evaluate  # noqa: E402
from visualization import draw_overlay  # noqa: E402

EVALUATION_DIR = os.path.join(PROJ_ROOT_DIR, "evaluation")
POSE_RUNS_DIR = os.path.join(PROJ_ROOT_DIR, "pose_estimation", "local_data")
SETUP_NAME = os.environ.get("SETUP_NAME") or "DEFAULT"

# coarse_* = best hypothesis before ICP, the other errors are after ICP
CSV_FIELDS = ["scene", "depth_input", "name", "part_type", "visible_pixels", "num_scene_points",
              "num_hypotheses", "num_coarse_inliers", "score_coarse", "score", "fitness", "rmse_mm", "time_s",
              "coarse_adds_mm", "coarse_axis_err_deg", "coarse_center_err_mm", "coarse_correct",
              "add_mm", "adds_mm", "rot_err_deg", "axis_err_deg", "center_err_mm", "correct", "diameter_mm"]


def read_config():
    with open(os.path.join(EVALUATION_DIR, "config", SETUP_NAME, "evaluation.yaml"), "r") as f:
        return yaml.safe_load(f)


def latest_run():
    """Most recent pose_estimation run folder that contains estimates.json."""
    runs = sorted(d for d in os.listdir(POSE_RUNS_DIR)
                  if os.path.exists(os.path.join(POSE_RUNS_DIR, d, "estimates.json")))
    if not runs:
        raise FileNotFoundError(f"No estimates.json found in {POSE_RUNS_DIR}: run pose estimation first")
    return os.path.join(POSE_RUNS_DIR, runs[-1])


def as_pose(T):
    return None if T is None else np.asarray(T, dtype=np.float64)


def summarize(rows, depth_inputs):
    """Aggregate the per-part rows into recall / median errors per depth input."""
    summary = {}
    for d in depth_inputs:
        r = [x for x in rows if x["depth_input"] == d]
        if not r:
            continue

        def med(key):  # median over the parts with a finite value (failed parts are NaN / None)
            v = np.array([np.nan if x[key] is None else x[key] for x in r], dtype=float)
            v = v[np.isfinite(v)]
            return float(np.median(v)) if v.size else None

        summary[d] = {
            "num_parts": len(r),
            "estimator_failed": int(sum(x["num_coarse_inliers"] == 0 for x in r)),
            "recall_coarse": float(np.mean([x["coarse_correct"] for x in r])),
            "recall_icp": float(np.mean([x["correct"] for x in r])),
            "median_adds_mm_coarse": med("coarse_adds_mm"),
            "median_adds_mm": med("adds_mm"),
            "median_axis_err_deg": med("axis_err_deg"),
            "median_center_err_mm": med("center_err_mm"),
            "median_scene_points": med("num_scene_points"),
            "median_fitness": med("fitness"),
            "mean_time_s": float(np.mean([x["time_s"] for x in r])),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default=None,
                        help="pose_estimation/local_data/<timestamp> folder (default: the latest one)")
    parser.add_argument("--no-overlays", action="store_true")
    args = parser.parse_args()

    cfg = read_config()
    run_dir = args.run or latest_run()
    with open(os.path.join(run_dir, "estimates.json")) as f:
        run = json.load(f)
    depth_inputs = run["config"]["depth_inputs"]
    rng = np.random.default_rng(cfg.get("rand_seed", 0))
    K = np.asarray(RealSenseModel().K, dtype=np.float64)

    out_dir = os.path.join(EVALUATION_DIR, "local_data", os.path.basename(os.path.normpath(run_dir)))
    os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)

    # Estimates grouped by scene, in file order
    by_scene = {}
    for e in run["estimates"]:
        by_scene.setdefault(e["scene"], []).append(e)

    rows = []
    for scene_name, entries in by_scene.items():
        scene_dir = run["scenes"][scene_name]
        with open(os.path.join(scene_dir, "labels.json")) as f:
            gt = {o["name"]: np.asarray(o["obj2cam"], dtype=np.float64) for o in json.load(f)["objects"]}

        # Mesh samples / centre / diameter per part, shared by all depth inputs
        meshes = {}
        overlays = {d: [] for d in depth_inputs}
        for e in entries:
            if e["name"] not in meshes:
                mesh = load_mesh(e["part_type"], e["length"])
                lo, hi = mesh.bounds
                pts, _ = trimesh.sample.sample_surface(mesh, cfg["num_points"], seed=int(rng.integers(1 << 31)))
                meshes[e["name"]] = (pts, (lo + hi) / 2.0, float(np.linalg.norm(hi - lo)), mesh.bounds)
            pts, center, diameter, bounds = meshes[e["name"]]

            T_gt = gt[e["name"]]
            m_coarse = evaluate(as_pose(e["T_coarse"]), T_gt, pts, center, diameter, cfg["adds_threshold"])
            m_fin = evaluate(as_pose(e["T_final"]), T_gt, pts, center, diameter, cfg["adds_threshold"])
            rows.append({
                **{k: v for k, v in e.items() if k not in ("T_coarse", "T_final", "length")},
                "coarse_adds_mm": m_coarse["adds_mm"], "coarse_axis_err_deg": m_coarse["axis_err_deg"],
                "coarse_center_err_mm": m_coarse["center_err_mm"], "coarse_correct": m_coarse["correct"],
                **m_fin, "diameter_mm": diameter * 1000,
            })
            overlays[e["depth_input"]].append((bounds, T_gt, as_pose(e["T_final"])))
            print(f"[{scene_name} | {e['depth_input']}] {e['name']:>6} {e['part_type']:<20} "
                  f"ADD-S {m_fin['adds_mm']:7.1f} mm  axis {m_fin['axis_err_deg']:5.1f} deg  "
                  f"{'OK' if m_fin['correct'] else '--'}")

        if not args.no_overlays:
            rgb_bgr = cv2.imread(os.path.join(scene_dir, "rgb.png"), cv2.IMREAD_COLOR)
            for d, overlay in overlays.items():
                if overlay:
                    cv2.imwrite(os.path.join(out_dir, "overlays", f"{scene_name}_{d}.png"),
                                draw_overlay(rgb_bgr, K, overlay))

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows, depth_inputs)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"run": os.path.abspath(run_dir), "scenes": list(by_scene), "config": cfg,
                   "pose_estimation_config": run["config"], "summary": summary}, f, indent=2)

    print(f"\n{'depth input':<20}{'parts':>6}{'recall coarse':>14}{'recall +ICP':>13}{'ADD-S [mm]':>12}"
          f"{'axis [deg]':>12}{'centre [mm]':>13}")
    for d, s in summary.items():
        fmt = lambda v: f"{v:.1f}" if v is not None else "n/a"  # noqa: E731
        print(f"{d:<20}{s['num_parts']:>6}{s['recall_coarse']*100:>13.1f}%{s['recall_icp']*100:>12.1f}%"
              f"{fmt(s['median_adds_mm']):>12}{fmt(s['median_axis_err_deg']):>12}{fmt(s['median_center_err_mm']):>13}")
    print(f"\nResults written to: {out_dir}")


if __name__ == "__main__":
    main()
