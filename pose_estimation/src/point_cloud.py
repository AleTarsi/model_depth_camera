"""Depth image <-> point cloud helpers (OpenCV camera frame: x right, y down, z forward)."""
import numpy as np


def backproject(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Masked pixels with valid depth -> Nx3 points [m] in the camera frame (pinhole model)."""
    valid = mask & np.isfinite(depth_m) & (depth_m > 0)  # depth 0 = no measurement
    v, u = np.nonzero(valid)
    z = depth_m[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def voxel_downsample(points: np.ndarray, voxel_size: float, return_index: bool = False):
    """One point per occupied voxel (the first one found): keeps real samples, so attributes
    such as normals can be carried along with the returned indices."""
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx = np.sort(idx)
    return idx if return_index else points[idx]
