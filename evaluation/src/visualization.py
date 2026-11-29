"""Overlay of estimated vs. ground-truth poses as 3D oriented bounding boxes on the RGB image."""
import cv2
import numpy as np


def _transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def _project(pts, K):
    uvw = pts @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def bbox_corners(bounds):
    """8 corners of an object-frame bounding box (2x3 [min; max], e.g. mesh.bounds), in the order
    draw_3d_bbox expects: 0-3 top layer (z max end of the profile), 4-7 ground layer (z min),
    corner i+4 below corner i."""
    (x0, y0, z0), (x1, y1, z1) = bounds
    return np.array([[(x0, x1)[k & 1], (y0, y1)[(k >> 1) & 1], (z1, z0)[k >> 2]] for k in range(8)],
                    dtype=np.float64)


def draw_3d_bbox(img, imgpts, color, size=3):
    """Draw the 8 projected box corners (bbox_corners order) as a wireframe: ground layer darkest,
    pillars medium, top layer in full color, so the box orientation is readable."""
    imgpts = np.int32(imgpts).reshape(-1, 2)

    # draw ground layer in darker color
    color_ground = (int(color[0] * 0.3), int(color[1] * 0.3), int(color[2] * 0.3))
    for i, j in zip([4, 5, 6, 7], [5, 7, 4, 6]):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color_ground, size)

    # draw pillars in a medium shade
    color_pillar = (int(color[0] * 0.6), int(color[1] * 0.6), int(color[2] * 0.6))
    for i, j in zip(range(4), range(4, 8)):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color_pillar, size)

    # finally, draw top layer in color
    for i, j in zip([0, 1, 2, 3], [1, 3, 0, 2]):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color, size)
    return img


def draw_overlay(rgb_bgr, K, entries, size=2):
    """entries: list of (bounds, T_gt, T_est) -> darkened RGB with 3D oriented boxes:
    ground truth in green, estimated pose in red (drawn on top). Colors are BGR."""
    vis = (rgb_bgr.astype(np.float32) * 0.6).astype(np.uint8)
    for idx, color in ((1, (0, 255, 0)), (2, (0, 0, 255))):  # entry[1] = T_gt, entry[2] = T_est
        for entry in entries:
            bounds, T = entry[0], entry[idx]
            if T is None:
                continue
            corners = _transform(T, bbox_corners(bounds))
            if np.any(corners[:, 2] <= 1e-3):  # box (partly) behind the camera
                continue
            vis = draw_3d_bbox(vis, _project(corners, K), color, size)
    return vis
