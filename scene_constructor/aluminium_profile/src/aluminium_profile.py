
import json
from pathlib import Path
import pdb
import random
import os
import trimesh
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import RigidTransform as T
import numpy as np
import yaml
import subprocess
import shutil
# from run_blender_sim import create_initial_scene_config, export_profile_meshes, load_profile_objects, create_ground, configure_lighting, configure_camera, render_scene
import time

SCENE_CONSTRUCTOR_DIR = os.environ.get("SCENE_CONSTRUCTOR_DIR")
if SCENE_CONSTRUCTOR_DIR is None:
    raise EnvironmentError("SCENE_CONSTRUCTOR_DIR environment variable is not set. Please activate the pixi environment.")

SETUP_NAME = os.environ.get("SETUP_NAME")
if SETUP_NAME is None: SETUP_NAME = "DEFAULT"

class AluminiumProfile:
    def __init__(self, profile_type=None):
        '''Initialize the AluminiumProfile with a specific profile type or choose a random one.'''
        self.profile_type = profile_type
        self.profile_path = self.get_profile_path(profile_type)
        self.part_type = Path(self.profile_path).stem  # e.g. "40Series-4040"; kept after resize() renames the file
        self.mesh = trimesh.load(self.profile_path, force="mesh")
        self.position = np.array([0, 0, 0])
        self.quaternion = np.array([0, 0.7071, 0, 0.7071])  # TODO: Randomize the initial orientation, to improve diversity
        self.transform = T.from_components(rotation=R.from_quat(self.quaternion, scalar_first=True), translation=self.position)
        
    def get_profile_path(self, profile_type=None):
        '''Return the path to the aluminium profile STL file.'''
        
        profiles_dir = Path(__file__).parent.parent / "40_Series"
        profiles = list(profiles_dir.glob("*.stl"))
        
        if profile_type is None:
            self.profile_path = random.choice(profiles)
        else:
            self.profile_path = profiles_dir / f"{profile_type}.stl"

            if not self.profile_path.exists():
                raise FileNotFoundError(
                    f"Profile type '{profile_type}' was not found"
                )
        return self.profile_path

    def resize(self, length):
        '''Resize the aluminium profile to the specified length in meters.'''

        z_min, z_max = self.mesh.bounds[:, 2]
        current_length = z_max - z_min
        middle = (z_min + z_max) / 2

        vertices = self.mesh.vertices.copy()
        vertices[vertices[:, 2] > middle, 2] += length - current_length
        self.mesh.vertices = vertices
        
        os.makedirs(os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", "resized"), exist_ok=True)
        self.mesh.export(os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", "resized", f"{length}.stl"))
        self.profile_path = os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", "resized", f"{length}.stl")

        return self.mesh

    def set_position(self, position):
        '''Set the position of the aluminium profile in 3D space.'''
        self.position = np.array(position)
        self.transform = T.from_components(rotation=R.from_quat(self.quaternion, scalar_first=True), translation=self.position)
    
    def set_orientation(self, quaternion):
        '''Set the orientation of the aluminium profile using a quaternion.'''
        self.quaternion = np.array(quaternion)
        self.transform = T.from_components(rotation=R.from_quat(self.quaternion, scalar_first=True), translation=self.position)
    
    def __del__(self):
        '''Clean up any temporary files created during the object's lifetime.'''
        resized_dir = os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", "resized")
        if os.path.exists(resized_dir):
            shutil.rmtree(resized_dir)  
    
class SceneConstructor(AluminiumProfile):
    def __init__(self):
        super().__init__()
        initial_scene_config = self.init_scene()
        self.run_simulation(initial_scene_config)
        
        
    def read_scene_config(self):
        '''Read the configuration file and set the position and orientation of the aluminium profile.'''
        with open(os.path.join(SCENE_CONSTRUCTOR_DIR, "config", SETUP_NAME, "scene.yaml"), "r") as f:
            data = yaml.safe_load(f)
        
        object_class = data.get("obj_class", None)
        type = data.get("obj_type", None)
        num_objects_range = data.get("num_objects_range", None)
        size_range = data.get("size_range", None)
        position_range = data.get("position_range", None)
        rpy_range = data.get("rpy_range", None)
        lighting_config = data.get("lighting", None)
        max_placement_attempts = data.get("max_placement_attempts", None)
        
        scene_config = {
            "obj_class": object_class,
            "obj_type": type,
            "num_objects_range": num_objects_range,
            "size_range": size_range,
            "position_range": position_range,
            "rpy_range": rpy_range,
            "lighting": lighting_config,
            "max_placement_attempts": max_placement_attempts,  # pose re-draws per object in Blender
        }
        
        return scene_config
        
    def init_scene(self):
        '''Read the configuration file and set the position and orientation of the aluminium profile.'''
        scene_config = self.read_scene_config()
        
        if scene_config["obj_class"] is None:
            raise ValueError("AluminiumProfile configuration not found in scene.yaml")
                
        num_objects = random.randint(scene_config["num_objects_range"]["min"], scene_config["num_objects_range"]["max"])

        # Only part type and length are chosen here. The pose is sampled inside Blender
        # (run_blender_sim.py), where it can be checked for collisions against the real meshes,
        # so we just forward the sampling ranges.
        initial_scene_config = {
            "sampling": {
                "pos_min": list(scene_config["position_range"]["min"]),
                "pos_max": list(scene_config["position_range"]["max"]),
                "rpy_min": list(scene_config["rpy_range"]["min"]),   # deg, extrinsic xyz
                "rpy_max": list(scene_config["rpy_range"]["max"]),
                "q_init": [float(v) for v in self.quaternion],      # [w, x, y, z], applied before rpy
                "max_placement_attempts": scene_config["max_placement_attempts"],
            },
            "objects": [],
            "lighting": {},
        }

        for _ in range(num_objects):
            profile = AluminiumProfile(scene_config["obj_type"])
            profile.resize(random.uniform(scene_config["size_range"]["min"], scene_config["size_range"]["max"]))
            initial_scene_config["objects"].append(profile)

        return initial_scene_config
    
    def run_simulation(self, initial_scene_config):
        '''Run the simulation and return the final scene configuration.'''
        
        # Save the initial scene configuration to a temporary directory
        os.makedirs("local_data", exist_ok=True)

        json_data = {"sampling": initial_scene_config["sampling"], "objects": {}}
        for i, profile in enumerate(initial_scene_config["objects"]):
            json_data["objects"][f"obj_{i}"] = {
                "obj_class": "AluminiumProfile",
                "part_type": profile.part_type, 
                "length": float(profile.mesh.extents[2]),
                "path": str(profile.profile_path),
            }
        
        current_time = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", f"{current_time}"), exist_ok=True)
        with open(os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", f"{current_time}", "scene.json"), "w") as f:
            json.dump(json_data, f)
        
        path = os.path.join(SCENE_CONSTRUCTOR_DIR, "src", "run_blender_sim.py")
        # Run the Blender simulation
        subprocess.run(["blenderproc", "run", f"{path}", "--scene-json", os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", f"{current_time}", "scene.json"), "--output-dir", os.path.join(SCENE_CONSTRUCTOR_DIR, "local_data", f"{current_time}")])
        
if __name__ == "__main__":
    
    scene_constructor = SceneConstructor()