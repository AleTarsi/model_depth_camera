"""Object model used by the pose estimator: the exact mesh that was rendered.

The resized STLs written by aluminium_profile.py are deleted once the scene is built, so the
mesh is rebuilt from scene.json (part_type + length) with the same in-memory resize.
"""
import os
from dataclasses import dataclass

import numpy as np
import trimesh

PROJ_ROOT_DIR = os.environ.get("PROJ_ROOT_DIR")
if PROJ_ROOT_DIR is None:
    raise EnvironmentError("PROJ_ROOT_DIR environment variable is not set. Please activate the pixi environment.")

PARTS_DIR = os.path.join(PROJ_ROOT_DIR, "scene_constructor", "aluminium_profile")
PROFILE_SUBDIR = "40_Series"            # extrusions: resized along z


@dataclass
class ObjectModel:
    part_type: str
    mesh: trimesh.Trimesh
    points: np.ndarray    # Nx3, object frame [m]
    normals: np.ndarray   # Nx3, outward
    diameter: float       # m, max distance between two points of the object (bbox diagonal)
    center: np.ndarray    # 3, bbox centre in the object frame


def resize_profile(mesh: trimesh.Trimesh, length: float) -> trimesh.Trimesh:
    """Same operation as AluminiumProfile.resize(): move the top half of the vertices along z."""
    z_min, z_max = mesh.bounds[:, 2]
    vertices = mesh.vertices.copy()
    vertices[vertices[:, 2] > (z_min + z_max) / 2, 2] += length - (z_max - z_min)
    mesh.vertices = vertices
    return mesh


def load_mesh(part_type: str, length: float | None = None) -> trimesh.Trimesh:
    """Profile mesh of the given type, resized to `length` [m] (original STL length if None)."""
    profile_path = os.path.join(PARTS_DIR, PROFILE_SUBDIR, f"{part_type}.stl")
    if os.path.exists(profile_path):
        mesh = trimesh.load(profile_path, force="mesh")
        return resize_profile(mesh, length) if length is not None else mesh
    raise FileNotFoundError(f"No mesh found for part type '{part_type}'")


def build_object_model(part_type: str, length: float | None, num_samples: int, voxel_size: float,
                       rng: np.random.Generator) -> ObjectModel:
    """Sample the mesh surface, keep one point per voxel (same density as the scene cloud)."""
    from point_cloud import voxel_downsample

    mesh = load_mesh(part_type, length)
    points, face_idx = trimesh.sample.sample_surface(mesh, num_samples, seed=int(rng.integers(1 << 31)))
    normals = mesh.face_normals[face_idx]  # outward normal of the face each sample lies on
    keep = voxel_downsample(points, voxel_size, return_index=True)
    lo, hi = mesh.bounds
    return ObjectModel(
        part_type=part_type,
        mesh=mesh,
        points=np.asarray(points[keep], dtype=np.float64),
        normals=np.asarray(normals[keep], dtype=np.float64),
        diameter=float(np.linalg.norm(hi - lo)),
        center=(lo + hi) / 2.0,
    )
