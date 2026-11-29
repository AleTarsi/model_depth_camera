"""Pose error metrics against the ground-truth obj2cam from labels.json."""
import numpy as np
from scipy.spatial import cKDTree


def _apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def add(T_est, T_gt, pts) -> float:
    """ADD: mean distance between corresponding model points [m]."""
    return float(np.linalg.norm(_apply(T_est, pts) - _apply(T_gt, pts), axis=1).mean())


def add_s(T_est, T_gt, pts) -> float:
    """ADD-S: mean closest-point distance [m]. The profiles are symmetric extrusions (90/180 deg
    about the axis, 180 deg end-for-end), which ADD-S does not penalise."""
    d, _ = cKDTree(_apply(T_est, pts)).query(_apply(T_gt, pts))
    return float(d.mean())


def rotation_error_deg(T_est, T_gt) -> float:
    """Geodesic angle between the two rotations (penalises the symmetries, unlike ADD-S)."""
    R = T_est[:3, :3].T @ T_gt[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def axis_error_deg(T_est, T_gt, axis=2) -> float:
    """Angle between the extrusion axes (object z), sign-agnostic: what a grasp actually needs."""
    a, b = T_est[:3, axis], T_gt[:3, axis]
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))))


def center_error(T_est, T_gt, center) -> float:
    """Distance between the estimated and true bbox centres [m] (invariant to the symmetries)."""
    return float(np.linalg.norm(_apply(T_est, center[None]) - _apply(T_gt, center[None])))


def evaluate(T_est, T_gt, pts, center, diameter, adds_threshold) -> dict:
    """All metrics for one pose. pts: Nx3 mesh surface samples, center: bbox centre, diameter [m]
    (all in the object frame). T_est None (estimator failed) -> NaN errors, not correct."""
    if T_est is None:
        return {"add_mm": np.nan, "adds_mm": np.nan, "rot_err_deg": np.nan, "axis_err_deg": np.nan,
                "center_err_mm": np.nan, "correct": False}
    adds = add_s(T_est, T_gt, pts)
    return {
        "add_mm": add(T_est, T_gt, pts) * 1000,
        "adds_mm": adds * 1000,
        "rot_err_deg": rotation_error_deg(T_est, T_gt),
        "axis_err_deg": axis_error_deg(T_est, T_gt),
        "center_err_mm": center_error(T_est, T_gt, center) * 1000,
        "correct": bool(adds < adds_threshold * diameter),  # BOP-style success
    }
