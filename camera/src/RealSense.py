import os
import numpy as np
try: from .utils import get_camera_id 
except ImportError:
    from camera.src.utils import get_camera_id # Launched from BlenderProc
import yaml 
import cv2 


CAMERA_DIR = os.environ.get("CAMERA_DIR")
SETUP_NAME = os.environ.get("SETUP_NAME")

class RealSenseModel:
    """D435i depth model: ideal rendered Z-depth -> RealSense-like uint16 depth.

    The D400 ASIC matches left/right IR images over a fixed 126-px disparity range with
    sub-pixel interpolation, so the model works in DISPARITY space:

        d = f*B / Z                      (px)      ideal disparity
        d' = quantise(d + N(0, sigma))   (px)      sub-pixel noise + step
        invalid if d' > 126              -> closer than MinZ = f*B/126
        invalid if u - d' < 0            -> left invalid band (no right-image match)
        invalid if left/right disagree   -> occlusion shadows at depth edges

    Resulting depth noise: sigma_z = Z^2 * sigma / (f*B)   (Intel BKM "Depth RMS error").

    Feed it the Z-depth (not ray distance) from BlenderProc, rendered WITHOUT antialiasing:
        bproc.renderer.enable_depth_output(activate_antialiasing=False)   # check your version
    """

    def __init__(self):
        camera_id = get_camera_id()
        camera_config = self.fetch_camera_config(camera_id)
        K = self.compute_K(camera_config["resolution"], 
                           camera_config["focal_length"], 
                           camera_config["sensor_dimensions"])
        # Attributes
        self.camera_id = camera_id
        self.resolution = camera_config["resolution"]
        self.focal_length = camera_config["focal_length"]
        self.sensor_dimensions = camera_config["sensor_dimensions"]
        self.baseline = camera_config["baseline"]
        self.noise = camera_config["noise_consts"]
        self.K = K
        
    
    def fetch_camera_config(self, camera_id):
        """Fetch camera parameters for the RealSense D435i."""
        with open(os.path.join(CAMERA_DIR, "datasheet", f"{camera_id}.yaml"), "r") as f:
            camera_config = yaml.safe_load(f)[f"{camera_id}"]
        return camera_config

    def compute_K(self, resolution, focal_length, sensor_dimensions):
        aspect_ratio = resolution[0] / resolution[1]
        sensor_aspect_ratio = sensor_dimensions[0] / sensor_dimensions[1]
        if not np.isclose(aspect_ratio, sensor_aspect_ratio):
            # If a different aspect ratio is used -> change the sensor dimensions to match the aspect ratio of the target resolution
            sensor_dimensions = [sensor_dimensions[0], sensor_dimensions[0] / aspect_ratio]

        f_x = focal_length * resolution[0] / sensor_dimensions[0]
        f_y = focal_length * resolution[1] / sensor_dimensions[1]
        c_x = resolution[0] / 2.0
        c_y = resolution[1] / 2.0
        K = np.array([[f_x, 0.0, c_x],
                        [0.0, f_y, c_y],
                        [0.0, 0.0, 1.0]], dtype=np.float32)
        
        return K    

    def apply_depth_noise(self, rgb_image: np.ndarray, segm_mask: np.ndarray, stereo_depth_mm, depth_gt_mm: np.ndarray):
        """rgb_image: HxWx3 uint8 render (left view).
        segm_mask:      HxW bool, True on pixels of specular objects (aluminium parts); glare holes only go there.
        depth_gt:  HxW float ideal Z-depth (inf / <=0 = no hit).
        Returns the degraded depth, HxW float, same unit as depth_gt, 0 = invalid.

        """
            
        # Object Mask
        segm_mask = np.asarray(segm_mask, dtype=bool)
        
        # Keep only valid mask
        valid = np.isfinite(depth_gt_mm) & (depth_gt_mm > 0)
        gt_depth = np.where(valid, depth_gt_mm, 0.0)
        degradated_depth = np.where(valid, depth_gt_mm, 0.0)
        
        # Fill Rate
        invalid_pixels_rate = self.noise['invalid_pixels_rate']
        invalid_pixels = np.random.random(depth_gt_mm.shape) < invalid_pixels_rate 
        degradated_depth[invalid_pixels] = 0
           
        # Glare mask: near-saturated pixels, slightly dilated
        rgb_val = rgb_image.mean(axis=2)
        glare = rgb_val > self.noise["glare_val"] # Brighter than the value
        object_glare = glare & segm_mask
        glare = cv2.dilate(object_glare.astype(np.uint8), np.ones((self.noise['glare_blob_size'], self.noise['glare_blob_size']), np.uint8)).astype(bool)
        degradated_depth[glare] = 0

        # Spatial noise from the SGM stereo result: its residual vs. the ground truth carries the
        # real error PATTERN (sub-pixel ripple, edge fattening, texture-dependent noise), but its
        # magnitude belongs to SGM on our render, not to the D435i. Keep the pattern, rescale it to spec.
        stereo_valid = np.isfinite(stereo_depth_mm) & (stereo_depth_mm > 0)
        both_valid = valid & stereo_valid                          
        rel_error = np.zeros_like(gt_depth)     
        rel_error[both_valid] = (stereo_depth_mm[both_valid] - gt_depth[both_valid]) / gt_depth[both_valid]
        
        # Keep only the PATTERN of the SGM error: remove its own offset and its own magnitude,
        # so that later we can impose the datasheet magnitude instead.
        # Median / MAD are used instead of mean / std because SGM mismatches give a few huge
        # errors (e.g. +80 %) that would drag the mean and blow up the std.

        # Centre: typical (systematic) SGM error, robust to outliers
        error_median = np.median(rel_error[both_valid])
        # Spread: MAD = median distance from the centre. 1.4826 * MAD = std for Gaussian data,
        # so error_scale is a std estimate that ignores the outliers. 1e-12 avoids division by 0.
        # Ref: https://en.wikipedia.org/wiki/Median_absolute_deviation
        k_norm_distribution = 1.4826
        error_scale = k_norm_distribution * np.median(np.abs(rel_error[both_valid] - error_median)) + 1e-12
        # Normalised pattern: centred at 0, unit (robust) std; 0 where GT or SGM has no depth.
        # Mismatch pixels keep large values (e.g. 10-50), i.e. they stay as strong spikes.
        error_pattern = np.zeros_like(gt_depth)
        error_pattern[both_valid] = (rel_error[both_valid] - error_median) / error_scale
        
        # Apply with the datasheet RMS magnitude: error_mm = pattern * p * Z
        noise_mm = error_pattern * self.noise["spatial_noise"] * gt_depth
        has_depth = degradated_depth > 0                # don't refill dropout / glare holes
        degradated_depth[has_depth] += noise_mm[has_depth]

        # Systematic error (Z-accuracy): the pattern above is centred at 0, so add back one signed
        # offset per scene, as a calibration error (baseline / focal / disparity zero-point) would.
        # Uniform in [-p, p]: the datasheet value is treated as the worst case.
        self.z_bias = float(np.random.uniform(-1.0, 1.0) * self.noise["z_accuracy_bias"])
        degradated_depth[has_depth] += self.z_bias * gt_depth[has_depth]


        return degradated_depth

if __name__ == "__main__":
    x = RealSenseModel()