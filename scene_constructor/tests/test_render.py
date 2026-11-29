import blenderproc as bproc
import argparse
import os
import cv2


RENDER_DIR = os.environ.get("RENDER_DIR")
if RENDER_DIR is None:
    raise ValueError("RENDER_DIR environment variable is not set. Please activate the pixi environment.")


parser = argparse.ArgumentParser()
parser.add_argument('--camera', default=os.path.join(RENDER_DIR, "assets", "test", "camera_positions"), required=False, help="Path to the camera file, should be examples/resources/camera_positions")
parser.add_argument('--scene', default=os.path.join(RENDER_DIR,  "assets", "test", "scene.obj"), required=False, help="Path to the scene.obj file, should be examples/resources/scene.obj")
parser.add_argument('--output_dir', default=os.path.join(RENDER_DIR, "local_data"), required=False, help="Path to where the final files, will be saved, could be examples/basics/basic/output")
args = parser.parse_args()

bproc.init()

# load the objects into the scene
objs = bproc.loader.load_obj(args.scene)

# define a light and set its location and energy level
light = bproc.types.Light()
light.set_type("POINT")
light.set_location([5, -5, 5])
light.set_energy(1000)

# define the camera resolution
bproc.camera.set_resolution(512, 512)

# read the camera positions file and convert into homogeneous camera-world transformation
with open(args.camera, "r") as f:
    for line in f.readlines():
        line = [float(x) for x in line.split()]
        position, euler_rotation = line[:3], line[3:6]
        matrix_world = bproc.math.build_transformation_mat(position, euler_rotation)
        bproc.camera.add_camera_pose(matrix_world)

# activate normal and depth rendering
bproc.renderer.enable_normals_output()
bproc.renderer.enable_depth_output(activate_antialiasing=False)

# render the whole pipeline
data = bproc.renderer.render()

# Save image
os.makedirs(args.output_dir, exist_ok=True)
cv2.imwrite(os.path.join(args.output_dir, "rendered_image.png"), data["colors"][0][:, :, ::-1])  # Convert RGB to BGR for OpenCV