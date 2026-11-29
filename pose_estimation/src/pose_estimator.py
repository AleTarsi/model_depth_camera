"""Model-based 6D pose estimation of one part from a depth image (correspondence-free).

    masked depth --backproject--> scene cloud (camera frame), median-depth filter, voxelised
    PCA axis     the extrusion axis is the direction of largest spread of both the scene points
                 and the mesh -> align them, sample the roll about the axis (+ shifts along it)
                 => a few hundred coarse obj2cam hypotheses, see pca_axis_hypotheses()
    scoring      depth fitness: fraction of scene points on the posed mesh, see score()
    refinement   best hypotheses -> damped point-to-plane ICP -> rescored, best one returned

No descriptors are needed: on these untextured extrusions local features (FPFH) only tell
"flat face / edge / corner" apart, so matching was unreliable, especially on noisy depth.
"""
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from mesh_model import ObjectModel
from point_cloud import backproject, voxel_downsample


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to Nx3 points."""
    return points @ T[:3, :3].T + T[:3, 3]


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid transform (R^T, -R^T t)."""
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


class PoseEstimator:
    def __init__(self, config: dict, K: np.ndarray):
        self.cfg = config
        self.K = np.asarray(K, dtype=np.float64)

    # ---------------- inputs ----------------
    def scene_cloud(self, depth_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Masked depth -> Nx3 points in the camera frame [m], filtered and voxel-downsampled."""
        points = backproject(depth_m, mask, self.K)
        if len(points) == 0:
            return points

        # Flying pixels / mismatches at the part border: far from the bulk of the part
        z_med = np.median(points[:, 2])
        points = points[np.abs(points[:, 2] - z_med) < self.cfg["scene"]["max_depth_deviation"]]

        # Same point density as the model (one point per voxel)
        return voxel_downsample(points, self.cfg["scene"]["voxel_size"])

    # ---------------- hypothesis scoring ----------------
    def depth_fitness(self, T, scene_pts, model_tree):
        """Fraction of scene points within fitness_distance of the posed mesh, and their RMSE."""
        # Bring each scene point into the object frame, then finds its nearest model point and compute
        # the resulting distance for each scene point
        d, _ = model_tree.query(transform(invert(T), scene_pts))
        inl = d < self.cfg["icp"]["fitness_distance"]
        rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else np.inf
        return float(inl.mean()), rmse

    def score(self, T, scene_pts, model_tree):
        """(score, rmse) of a hypothesis. The score is the depth fitness: it is high when the
        observed points lie on the posed model."""
        return self.depth_fitness(T, scene_pts, model_tree)

    # ---------------- PCA-axis hypotheses ----------------
    @staticmethod
    def principal_axes(points):
        """Centroid, principal axes as rows (largest variance first), and their variances."""
        c = points.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((points - c).T))  # eigh: ascending order -> reversed below
        return c, V[:, ::-1].T, w[::-1]

    @staticmethod
    def rotation_between(a, b):
        """Smallest rotation taking unit vector a onto unit vector b."""
        v, c = np.cross(a, b), float(np.dot(a, b))
        s = np.linalg.norm(v)
        if s < 1e-9:  # parallel or anti-parallel: the cross product gives no axis
            if c > 0:
                return np.eye(3)
            p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
            p /= np.linalg.norm(p)
            return 2 * np.outer(p, p) - np.eye(3)  # 180 deg about an axis orthogonal to a
        return cv2.Rodrigues(v / s * np.arctan2(s, c))[0]

    def pca_axis_hypotheses(self, scene_pts, model: ObjectModel):
        """Correspondence-free pose hypotheses for elongated parts.

        The extrusion axis is the direction of largest spread of both the visible points and the
        mesh. For every (model axis, scene axis, sign) pair, the model axis is aligned to the scene
        axis, the roll about it is sampled every roll_step_deg, and the translation puts the centroid
        of the camera-facing mesh points on the centroid of the scene points. If the visible part is
        shorter than the model (occlusion), the model is also shifted along the axis.
        Short / stubby parts (no dominant axis) try all three principal axes."""
        h_cfg = self.cfg["hypotheses"]
        c_s, axes_s, var_s = self.principal_axes(scene_pts)
        _, axes_m, var_m = self.principal_axes(model.points)
        ratio = h_cfg["elongation_ratio"]
        # Elongated axis clearly visible (1st variance > ratio x 2nd): only the main axis is reliable, use it alone
        scene_axes = axes_s[:1] if var_s[0] > ratio * var_s[1] else axes_s
        model_axes = axes_m[:1] if var_m[0] > ratio * var_m[1] else axes_m

        view = c_s / np.linalg.norm(c_s)  # camera -> part direction, for the camera-facing test
        rolls = np.deg2rad(np.arange(0, 360, h_cfg["roll_step_deg"]))

        hyps = []
        for a_m in model_axes:
            len_m = np.ptp(model.points @ a_m)  # model extent along this axis
            for a_s in scene_axes:
                # Visible part shorter than the model (occlusion) -> the model can slide by +-slack
                slack = max(0.0, len_m - np.ptp(scene_pts @ a_s)) / 2
                n_off = int(slack // h_cfg["axial_step"])
                offsets = np.arange(-n_off, n_off + 1) * h_cfg["axial_step"]
                for sign in (1.0, -1.0):  # PCA axes have no direction: try both ends
                    R0 = self.rotation_between(a_m, sign * a_s)
                    for theta in rolls:
                        R = cv2.Rodrigues(a_s * theta)[0] @ R0  # roll about the (fixed) scene axis
                        front = (model.normals @ R.T) @ view < 0  # mesh points facing the camera
                        if not front.any():
                            continue
                        # Centroid of the visible model surface onto the centroid of the scene points
                        # (not the model centre: the camera only sees the near faces)
                        t0 = c_s - R @ model.points[front].mean(axis=0)
                        for off in offsets:
                            T = np.eye(4)
                            T[:3, :3], T[:3, 3] = R, t0 + off * a_s
                            hyps.append(T)
        return hyps

    # ---------------- ICP ----------------
    def icp(self, T, scene_pts, model: ObjectModel, model_tree: cKDTree):
        """Damped point-to-plane ICP, in the object frame: scene points q = T^-1 p are aligned to
        the fixed mesh points with an increment D, then obj2cam <- T D^-1. Damping and step
        clamping keep it stable on single planar faces, where some directions are unobservable."""
        icp_cfg = self.cfg["icp"]
        T = T.copy()
        for _ in range(icp_cfg["max_iterations"]):
            q = transform(invert(T), scene_pts)
            d, idx = model_tree.query(q, distance_upper_bound=icp_cfg["max_correspondence_distance"])
            ok = np.isfinite(d)  # inf = no model point within max_correspondence_distance
            if ok.sum() < 6:  # 6 DoF
                break
            q, m, n = q[ok], model.points[idx[ok]], model.normals[idx[ok]]
            # Linearised residual: (q + w x q + t - m) . n  ->  [q x n, n] [w; t] = (m - q) . n
            A = np.hstack([np.cross(q, n), n])
            b = np.einsum("ij,ij->i", m - q, n)
            H = A.T @ A
            x = np.linalg.solve(H + 1e-3 * np.trace(H) / 6 * np.eye(6), A.T @ b)  # Levenberg damping
            x[:3] = np.clip(x[:3], -0.1, 0.1)   # rad
            x[3:] = np.clip(x[3:], -0.01, 0.01)  # m
            D = np.eye(4)
            D[:3, :3] = cv2.Rodrigues(x[:3])[0]
            D[:3, 3] = x[3:]
            T = T @ invert(D)
            if np.linalg.norm(x) < 1e-6:
                break
        return T

    # ---------------- main entry ----------------
    def estimate(self, depth_m: np.ndarray, mask: np.ndarray, model: ObjectModel) -> dict:
        """Pose of one part. T_coarse = best hypothesis before ICP, T_final = best after ICP
        (both obj2cam, None if the part has too few depth points)."""
        tic = time.time()
        result = {"success": False, "num_scene_points": 0, "num_hypotheses": 0,
                  "num_coarse_inliers": 0, "T_coarse": None, "T_final": None,
                  "score_coarse": 0.0, "score": 0.0, "fitness": 0.0, "rmse": np.inf}

        scene_pts = self.scene_cloud(depth_m, mask)
        result["num_scene_points"] = len(scene_pts)
        if len(scene_pts) < self.cfg["min_scene_points"]:
            result["time_s"] = time.time() - tic
            return result

        model_tree = cKDTree(model.points)

        # Score every coarse hypothesis, keep the best num_refined
        candidates = self.pca_axis_hypotheses(scene_pts, model)
        result["num_hypotheses"] = len(candidates)
        scored = sorted(((self.score(T, scene_pts, model_tree)[0], T) for T in candidates), key=lambda h: -h[0])
        hyps = scored[: self.cfg["hypotheses"]["num_refined"]]

        # The best coarse pose is reported too, to measure what ICP adds
        if hyps:
            s_coarse, T_coarse = hyps[0]
            result.update(score_coarse=s_coarse, T_coarse=T_coarse,
                          num_coarse_inliers=int(round(s_coarse * len(scene_pts))))  # score = inlier fraction

        # ICP on each kept hypothesis, rescore, keep the best
        best_final = None
        for _, T in hyps:
            T_fin = self.icp(T, scene_pts, model, model_tree) if self.cfg["icp"]["enabled"] else T
            s, rmse = self.score(T_fin, scene_pts, model_tree)
            if best_final is None or s > best_final[0]:
                best_final = (s, T_fin, s, rmse)  # score and fitness are the same quantity

        if best_final is not None:
            result.update(success=True, score=best_final[0], T_final=best_final[1],
                          fitness=best_final[2], rmse=best_final[3])
        result["time_s"] = time.time() - tic
        return result
