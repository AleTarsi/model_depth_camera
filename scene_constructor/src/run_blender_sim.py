
import blenderproc as bproc

import argparse
import json
import random

import cv2
import numpy as np
from mathutils import Euler, Matrix, Quaternion  # scipy is not available inside Blender's Python
import os
import sys

PROJ_ROOT_DIR = os.environ.get("PROJ_ROOT_DIR")
if PROJ_ROOT_DIR is None:
    raise EnvironmentError("PROJ_ROOT_DIR environment variable is not set. Please activate the pixi environment.")

CAMERA_DIR = os.environ.get("CAMERA_DIR")

# Add Project ROOT to the Python path -> BlenderProc runs in a separate process and does not inherit the Python path from the parent process
CAMERA_SRC_DIR = os.path.join(PROJ_ROOT_DIR)
if CAMERA_SRC_DIR not in sys.path:
    sys.path.append(CAMERA_SRC_DIR)
    
from camera.src.utils import get_depth_colormap
from camera.src.RealSense import RealSenseModel

NUM_CPU_THREADS = os.cpu_count() - 1 if os.cpu_count() != 1 else 1

# --------------------- Stereo Matching ---------------------
# SGM disparity search range [px] (multiple of 16). 
# It is also the overscan width: both eyes are rendered N px wider on the left so the matcher has 
# right-image content for the leftmost columns, and the extra columns are cropped away -> no left invalid band.
SGM_NUM_DISPARITIES = 128

# ---------------- Segmentation classes ----------------
# Binary: 0 = background (world, ground, walls), 1 = object (any aluminium part).
# The part type is still recorded per instance in labels.json (pose estimation needs it).
CATEGORIES = {"background": 0, "object": 1}

class BlenderScene:
    def __init__(
        self,
        scene_path: str,
        output_path: str,
    ):
        """Initialize a Blender scene from a scene.json file."""
        self.scene_path = os.path.abspath(scene_path)
        self.output_path = os.path.abspath(output_path)
        os.makedirs(self.output_path, exist_ok=True)
        
        self.scene_objects = []
        self.blender_objects = []

    def parse_config(self):
        """Read and validate the scene.json configuration."""

        with open(self.scene_path, "r") as scene_file:
            self.scene_data = json.load(scene_file)

        # Pose sampling ranges, written by aluminium_profile.py from scene.yaml
        self.sampling = self.scene_data["sampling"]

        for object_id, object_config in self.scene_data["objects"].items():
            mesh_path = object_config["path"]

            if not os.path.exists(mesh_path):
                raise FileNotFoundError(
                    f"Mesh for object {object_id} was not found: "
                    f"{mesh_path}"
                )

            self.scene_objects.append(
                {
                    "id": str(object_id),
                    "part_type": object_config["part_type"],
                    "path": mesh_path,
                }
            )

        if not self.scene_objects:
            raise ValueError(
                "scene.json does not contain any scene objects"
            )

        return self.scene_objects

    def load_objects(self):
        """Load the configured objects into BlenderProc."""
        for scene_object in self.scene_objects:
            loaded_objects = bproc.loader.load_obj(str(scene_object["path"]))

            blender_object = loaded_objects[0]

            # Labels read by the segmentation pass
            blender_object.set_name(scene_object["id"])                       # e.g. "obj_0"
            blender_object.set_cp("category_id", CATEGORIES["object"])
            blender_object.set_cp("part_type", scene_object["part_type"])

            # Pose is set later by sample_object_poses(), once the ground and walls exist
            blender_object.enable_rigidbody(
                active=True,
                collision_shape="CONVEX_HULL", # MESH IS TOO SLOW WITH MANY OBJECTS
            )

            self.set_metal_obj_attributes(blender_object)
            self.blender_objects.append(blender_object)

        return self.blender_objects
    
    def set_metal_obj_attributes(self, obj: bproc.types.MeshObject) -> None:
        """Set the attributes of a metal object."""
        # Find the material of the ground object
        materials = obj.get_materials()
        for elem in materials:
            elem.set_principled_shader_value("Roughness", 0.2)
            elem.set_principled_shader_value("Metallic", 0.85)
            bproc.material.add_dust(elem, strength=0.5, texture_scale=0.05)

    def create_walls_and_ground(self):
        """Create 4 walls and the ground plane."""
        
        # TODO: Reduce magic numbers and make them configurable in scene.yaml
        
        length = 1.5
        height = 1.5
        thickness = 0.05
        
        # Create the ground plane
        ground = bproc.object.create_primitive("CUBE", scale=[length, height, thickness])
        ground.set_location([0.0, 0.0, -0.05])
        ground.set_name("ground")
        ground.set_cp("category_id", CATEGORIES["background"])
        mat = bproc.material.create("ground_mat")
        mat.set_principled_shader_value("Base Color", [0.8, 0.8, 0.8, 1.0])
        ground.replace_materials(mat)
        ground.enable_rigidbody(active=False, collision_shape="BOX")
        
        # Create the walls 
        specs = [
            ([ length, 0, height / 2], [thickness, length, height / 2]),
            ([-length, 0, height / 2], [thickness, length, height / 2]),
            ([0,  length, height / 2], [length, thickness, height / 2]),
            ([0, -length, height / 2], [length, thickness, height / 2]),
        ]
        
        walls = []
        for i, (loc, scale) in enumerate(specs):
            wall = bproc.object.create_primitive("CUBE", scale=scale)
            wall.set_location(loc)
            wall.set_name(f"wall_{i}")
            wall.set_cp("category_id", CATEGORIES["background"])
            wall.enable_rigidbody(active=False, collision_shape="BOX")
            walls.append(wall)
        
        # Assign a neutral color to all walls
        for wall in walls:
            rand = random.random()
            shared_color = [rand, rand, rand, 1.0]
            mat = bproc.material.create(f"{wall.get_name()}_mat")
            mat.set_principled_shader_value("Base Color", shared_color)
            mat.set_principled_shader_value("Roughness", random.uniform(0.9, 0.9))
            wall.replace_materials(mat)
        
        materials = []
        # Check if the textures are downloaded (folders without texture images load no material)
        textures_dir = os.path.join(PROJ_ROOT_DIR, "local_data", "cc_textures")
        if os.path.isdir(textures_dir):
            materials = bproc.loader.load_ccmaterials(textures_dir)

        if materials:
            mat = random.choice(materials)
            ground.replace_materials(mat)
            print(f"Assigned material {mat.get_name()} to ground")
            for wall in walls:
                mat = random.choice(materials)
                wall.replace_materials(mat)
                print(f"Assigned material {mat.get_name()} to {wall.get_name()}")
        else:
            print(f"[create_walls_and_ground] no texture loaded from {textures_dir}: plain ground and walls "
                  f"(run `pixi run download_textures`)")
        
        return walls

    def configure_camera(self, camera):
        """Configure the scene camera."""
        
        # To simualte the cv2 stereo matching algorithm we enlarge the size of the image 
        # this avoid a dead band on the left side. It would have been similar to move the two
        # rgb camera renders used in the depth stereo matching.
        
        self.overscan = SGM_NUM_DISPARITIES
        width, height = camera.resolution[0] + self.overscan, camera.resolution[1]
        K_render = camera.K.copy()
        K_render[0, 2] += self.overscan
        bproc.camera.set_resolution(width, height)

        camera_position = [1.0, 0.0, 1.0]
        camera_rotation = [np.deg2rad(45.0), 0.0, np.deg2rad(90.0)]
        camera_pose = bproc.math.build_transformation_mat(camera_position, camera_rotation)

        # Set intrinsics parameters
        bproc.camera.set_intrinsics_from_K_matrix(K_render, width, height)
        bproc.camera.add_camera_pose(camera_pose)      
        bproc.camera.set_stereo_parameters(interocular_distance=camera.baseline, convergence_mode="PARALLEL", convergence_distance=0.00001) 

        # Generate pattern image
        pattern_img = bproc.utility.generate_random_pattern_img(width, height, 2560)

        # Define a new light source and set it as projector
        light = bproc.types.Light()
        light.set_type('SPOT')
        light.set_energy(30)
        light.setup_as_projector(pattern_img)
        
    def configure_lighting(self):
        """Configure scene lighting."""
        for _ in range(4):
            light = bproc.types.Light()
            light.set_type("POINT")
            light.set_location(
                [random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0), random.uniform(1.0, 2.0)])
            light.set_energy(random.uniform(25.0, 30.0))
            light.set_color(
                [random.uniform(0.8, 1.0), random.uniform(0.8, 1.0), random.uniform(0.8, 1.0)])


    def sample_object_poses(self):
        """Draw a random spawn pose for every part, re-drawing until its mesh does not intersect
        the parts already placed, the ground or the walls (BlenderProc BVH mesh check).

        orientation = Euler_xyz(rpy) * q_init  (same convention as scipy's R.from_euler('xyz'))
        """
        pos_min, pos_max = self.sampling["pos_min"], self.sampling["pos_max"]
        rpy_min, rpy_max = self.sampling["rpy_min"], self.sampling["rpy_max"]
        q_init = Quaternion(self.sampling["q_init"])  # [w, x, y, z]

        def sample_pose(obj: bproc.types.MeshObject):
            position = [random.uniform(pos_min[k], pos_max[k]) for k in range(3)]
            rpy = [np.deg2rad(random.uniform(rpy_min[k], rpy_max[k])) for k in range(3)]
            q = Euler(rpy, "XYZ").to_quaternion() @ q_init
            obj.set_location(position)
            obj.set_rotation_euler(q.to_euler())

        results = bproc.object.sample_poses(
            objects_to_sample=self.blender_objects,
            sample_pose_func=sample_pose,
            max_tries=self.sampling.get("max_placement_attempts", 1000),
        )

        # Parts that found no collision-free pose would start interpenetrating -> drop them
        placed = []
        for obj in self.blender_objects:
            n_tries, success = results[obj]
            if success:
                placed.append(obj)
            else:
                print(f"[sample_object_poses] {obj.get_name()}: no collision-free pose after {n_tries} tries, removed")
                self.scene_data["objects"][obj.get_name()]["placed"] = False
                obj.delete()
        if not placed:
            raise RuntimeError("Could not place any object without collisions")
        self.blender_objects = placed
        print(f"[sample_object_poses] placed {len(placed)}/{len(results)} objects")

    @staticmethod
    def get_pose(obj: bproc.types.MeshObject, prefix: str = "") -> dict:
        """World pose of an object as position [m] and quaternion [w, x, y, z]."""
        matrix = Matrix(obj.get_local2world_mat())
        return {
            f"{prefix}position": list(matrix.to_translation()),
            f"{prefix}quaternion": list(matrix.to_quaternion()),
        }

    def save_scene_json(self):
        """Write the real poses back into scene.json: spawn pose and resting pose after physics."""
        for obj in self.blender_objects:
            self.scene_data["objects"][obj.get_name()].update(self.get_pose(obj))
        with open(self.scene_path, "w") as f:
            json.dump(self.scene_data, f, indent=2)
        print(f"Final object poses written to: {self.scene_path}")

    def run_simulation(self):
        """Run the rigid-body simulation for five seconds."""
        if not self.blender_objects:
            raise ValueError(
                "No Blender objects were loaded"
            )

        bproc.object.simulate_physics_and_fix_final_poses(
            min_simulation_time=5.0,
            max_simulation_time=5.1,
            check_object_interval=1.0,
        )
        
    def render(self):
        """Render and save the final scene."""

        bproc.renderer.enable_normals_output()
        bproc.renderer.enable_depth_output(
            activate_antialiasing=False,
        )
        bproc.renderer.toggle_stereo(True)        
        bproc.renderer.set_max_amount_of_samples(50)
        bproc.renderer.set_noise_threshold(0.01)

        
        bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"],
                                                  default_values={"category_id": CATEGORIES["background"]})
                
        render_data = bproc.renderer.render()

        # Stereo matching on the full (overscanned) pair: the right eye now covers the left edge
        render_data["stereo-depth"], render_data["disparity"] = bproc.postprocessing.stereo_global_matching(render_data["colors"],
                                                                                                            num_disparities=SGM_NUM_DISPARITIES,
                                                                                                            disparity_filter=False,
                                                                                                            depth_completion=False)
        # Crop the overscan columns from EVERY output -> original W x H view and intrinsics K.
        # Stereo is on -> per frame (2, H, W, ...); index [0][0] = frame 0, left eye.
        n = self.overscan
        self.category_segmap = np.asarray(render_data["category_id_segmaps"][0][0])[:, n:]
        self.instance_segmap = np.asarray(render_data["instance_segmaps"][0][0])[:, n:]
        
        rgb_image = np.ascontiguousarray(render_data["colors"][0][0][:, n:])
        ideal_depth_m = np.array(render_data["depth"][0][0][:, n:])
        stereo_depth_m = np.array(render_data["stereo-depth"][0][:, n:])
        
        # Pixels belonging to any aluminium part (used by the glare model: only metal is specular)
        parts_mask = self.category_segmap == CATEGORIES["object"]
        self.instance_attribute_map = render_data["instance_attribute_maps"][0]  # [{"idx", "name", "category_id"}, ...]

        ideal_depth_mm = ideal_depth_m * 1000.0
        stereo_depth_mm = stereo_depth_m * 1000.0
        
        # Handle possible invalid depth values (NaN, Inf, or values greater than 65.535 meters)
        invalid = ~np.isfinite(ideal_depth_mm) | (ideal_depth_mm > 65535) | (ideal_depth_mm < 0.0)
        ideal_depth_mm[invalid] = 0.0  # Set invalid depth values to 0.0

        return rgb_image, ideal_depth_mm, stereo_depth_mm, parts_mask

    def save_img(self, image: np.ndarray, file_name:str, img_type: str):
        
        if img_type == "RGB":
            cv2.imwrite(os.path.join(self.output_path, f"{file_name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
        if img_type == "DEPTH":
            u16_depth_mm = (image).astype(np.uint16) # Ideal depth in millimeters transformed to uint16
            max_depth_mm = 3000.0  # Maximum depth in meters for depth colormap normalization
            depth_u8 = (np.clip(image, 0, max_depth_mm) / max_depth_mm * 255).astype(np.uint8)
            
            # Save the rendered images
            cmap = get_depth_colormap()
            
            cv2.imwrite(os.path.join(self.output_path, f"{file_name}.png"), u16_depth_mm)
            cv2.imwrite(os.path.join(self.output_path, f"{file_name}_colormap.png"), cv2.applyColorMap(depth_u8, cmap))
        
        print(f"Rendered image saved to: {self.output_path}")

    def save_labels(self, rgb_image: np.ndarray):
        """Write the segmentation labels of the left-eye view.

        semantic.png  uint8   per-pixel class: 0 = background, 1 = object (see labels.json["categories"])
        instance.png  uint16  0 = not a part, k+1 = part "obj_k" from scene.json
        labels_vis.png        colour overlay for quick inspection
        labels.json           categories + per-part class, visible pixels, bbox, pose (world and camera)
        """
        # Blender pass index -> object name, then remap parts to stable ids (obj_k -> k+1)
        idx_to_name = {m["idx"]: m.get("name") for m in self.instance_attribute_map}
        part_names = [o.get_name() for o in self.blender_objects]
        instance = np.zeros(self.instance_segmap.shape, dtype=np.uint16)
        for pass_idx, name in idx_to_name.items():
            if name in part_names:
                instance[self.instance_segmap == pass_idx] = part_names.index(name) + 1
        semantic = self.category_segmap.astype(np.uint8)

        # Camera pose of frame 0 (left eye == camera object, Blender stereo pivot is LEFT),
        # converted to the OpenCV convention (x right, y down, z forward) used by the depth images.
        cam2world = bproc.math.change_source_coordinate_frame_of_transformation_matrix(
            bproc.camera.get_camera_pose(frame=0), ["X", "-Y", "-Z"])
        world2cam = np.linalg.inv(cam2world)

        objects = []
        for k, obj in enumerate(self.blender_objects):
            mask = instance == k + 1
            ys, xs = np.nonzero(mask)
            obj2world = np.asarray(obj.get_local2world_mat())  # final pose after the physics drop
            objects.append({
                "instance_id": k + 1,
                "name": obj.get_name(),
                "part_type": obj.get_cp("part_type"),
                "category_id": int(obj.get_cp("category_id")),
                "visible_pixels": int(mask.sum()),
                "bbox_xywh": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if xs.size else None,
                "obj2world": obj2world.tolist(),
                "obj2cam": (world2cam @ obj2world).tolist(),  # metres, OpenCV camera frame
            })

        labels = {
            "categories": CATEGORIES,
            "cam2world": cam2world.tolist(),
            "objects": objects,
        }
        with open(os.path.join(self.output_path, "labels.json"), "w") as f:
            json.dump(labels, f, indent=2)
        cv2.imwrite(os.path.join(self.output_path, "semantic.png"), semantic)
        cv2.imwrite(os.path.join(self.output_path, "instance.png"), instance)

        # Visualisation: random colour per part instance over a dimmed RGB
        rng = np.random.default_rng(0)
        palette = rng.integers(60, 255, size=(len(objects) + 1, 3), dtype=np.uint8)
        vis = (rgb_image[..., :3].astype(np.float32) * 0.4).astype(np.uint8)
        parts = instance > 0
        vis[parts] = (0.4 * rgb_image[..., :3][parts] + 0.6 * palette[instance[parts]]).astype(np.uint8)
        for o in objects:
            if o["bbox_xywh"]:
                x, y, w, h = o["bbox_xywh"]
                cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), palette[o["instance_id"]].tolist(), 1)
                cv2.putText(vis, f'{o["name"]} {o["part_type"]}', (x, max(y - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(self.output_path, "labels_vis.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"Labels saved: {len(objects)} parts, {sum(o['visible_pixels'] > 0 for o in objects)} visible")

    def create_scene(self):
        """Load, simulate, and render the complete scene."""
        
        self.parse_config()
        self.load_objects()
        self.create_walls_and_ground()
        self.sample_object_poses()   # after ground/walls so they are part of the collision check
        self.configure_lighting()
        camera = RealSenseModel()
        self.configure_camera(camera)
        self.run_simulation()
        self.save_scene_json()       # resting poses after the physics drop
        # Ideal Depth
        rgb_image, ideal_depth_mm, stereo_depth_mm, parts_mask = self.render()
        # Apply noise model to the ideal depth map

        degradated_depth_mm = camera.apply_depth_noise(rgb_image, parts_mask, stereo_depth_mm, ideal_depth_mm)
        # Record the sampled systematic error so the scene description says which bias was applied
        self.scene_data["depth_noise"] = {"z_bias": camera.z_bias}
        self.save_scene_json()

        # Sanity check vs. datasheet, on pixels where both GT and degraded depth exist (0 = hole)
        gt_valid = ideal_depth_mm > 0
        both = gt_valid & (degradated_depth_mm > 0)
        rel_err = (degradated_depth_mm[both] - ideal_depth_mm[both]) / ideal_depth_mm[both] * 100
        z_accuracy = np.median(rel_err)                  # systematic offset (Intel definition), spec |.| <= 2 %
        abs_err = np.median(np.abs(rel_err))             # typical |error|; ~0.674 * 2 % = 1.35 % for 2 % Gaussian noise
        fill_rate = both.sum() / gt_valid.sum() * 100    # spec >= 99 % without considering the glare
        print(f"z_accuracy (median) {z_accuracy:.2f} % (sampled bias {camera.z_bias * 100:.2f} %), "
              f"median |err| {abs_err:.2f} %, "
              f"mean |err| {np.abs(rel_err).mean():.2f} %, fill_rate {fill_rate:.1f} %")
        
        self.save_img(rgb_image, file_name="rgb", img_type="RGB")
        self.save_img(stereo_depth_mm, file_name="stereo_depth", img_type="DEPTH")
        self.save_img(ideal_depth_mm, file_name="ideal_depth", img_type="DEPTH")
        self.save_img(degradated_depth_mm, file_name="degradated_depth", img_type="DEPTH")
        self.save_labels(rgb_image)
        
        return rgb_image, ideal_depth_mm, degradated_depth_mm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-json", type=str, help="Path to scene.json")
    parser.add_argument("--output-dir", type=str, help="Directory for render output")
    args = parser.parse_args()

    bproc.init()
    bproc.renderer.set_cpu_threads(NUM_CPU_THREADS)
    bproc.renderer.set_light_bounces(
        diffuse_bounces=4,
        glossy_bounces=4,
        ao_bounces_render=None,
        max_bounces=12,
        transmission_bounces=12,
        transparent_max_bounces=8,
        volume_bounces=None,
    )

    scene = BlenderScene(
        scene_path=args.scene_json,
        output_path=args.output_dir,
    )

    scene.create_scene()


if __name__ == "__main__":
    main()