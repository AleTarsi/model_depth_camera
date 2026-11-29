import os
import yaml
import matplotlib.colors as mcolors
import numpy as np

CAMERA_DIR = os.environ.get("CAMERA_DIR")
SETUP_NAME = os.environ.get("SETUP_NAME")

def get_camera_id():
    """Get the camera ID based on the setup name."""
    if SETUP_NAME is None:
        raise ValueError("SETUP_NAME environment variable is not set. Please activate Pixi Env.")
    
    # Define a mapping from setup names to camera IDs
    with open(os.path.join(CAMERA_DIR, "config", SETUP_NAME, "camera.yaml"), "r") as f:
        camera_config = yaml.safe_load(f)
        camera_id = camera_config.get("camera_id")

    if camera_id is None:
        raise ValueError(f"No camera ID found for setup name: {SETUP_NAME}")
    
    return camera_id

def get_depth_colormap() -> np.ndarray:
    """
    Create a custom depth colormap.
    Returns:
        np.ndarray: A 256x1x3 array representing the colormap in BGR format.
    """

    custom_colors = [
        "#000c50ff",
        "#2b2bf4ff",
        "#2b82f4ff",
        "#ffffffff",
        "#dd9714ff",
        "#f42b6bff",
    ]
    
    
    custom_continuous_cmap = mcolors.LinearSegmentedColormap.from_list("my_palette", custom_colors)

    # LinearSegmentedColormap to list of colors
    rgb_colors = (custom_continuous_cmap(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    bgr_colors = rgb_colors[:, ::-1]  # Convert RGB to BGR

    return bgr_colors.reshape(256, 1, 3)