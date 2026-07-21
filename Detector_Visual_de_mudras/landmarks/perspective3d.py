"""
3D-rotation perspective augmentation for the Mudra dataset.

Simulates viewing the photo as a flat plane that has been rotated in 3D:
  - yaw   : rotation around the vertical Y axis  (the "turned" look)
  - pitch : rotation around the horizontal X axis (the "seen from above" look)

The plane is projected through a simple pinhole camera, so the result has
real perspective foreshortening (the far edge shrinks), not just a shear.
The output canvas is auto-sized so nothing gets clipped; empty areas are
filled with a chosen background color.
"""

import cv2
import numpy as np


def rotate_3d(img, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0,
              fov_deg=45.0, bg_color=(255, 255, 255)):
    h, w = img.shape[:2]

    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    roll = np.deg2rad(roll_deg)

    # Image-plane corners centered on origin (z = 0).
    corners = np.array([
        [-w / 2, -h / 2, 0],
        [ w / 2, -h / 2, 0],
        [ w / 2,  h / 2, 0],
        [-w / 2,  h / 2, 0],
    ], dtype=np.float64)

    # Rotation matrices.
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(pitch), -np.sin(pitch)],
                   [0, np.sin(pitch),  np.cos(pitch)]])
    Ry = np.array([[ np.cos(yaw), 0, np.sin(yaw)],
                   [0, 1, 0],
                   [-np.sin(yaw), 0, np.cos(yaw)]])
    Rz = np.array([[np.cos(roll), -np.sin(roll), 0],
                   [np.sin(roll),  np.cos(roll), 0],
                   [0, 0, 1]])
    R = Rz @ Ry @ Rx

    rotated = corners @ R.T

    # Camera distance from focal length implied by the field of view.
    f = (w / 2) / np.tan(np.deg2rad(fov_deg) / 2)
    cam_z = f

    # Pinhole projection onto the image plane.
    projected = []
    for x, y, z in rotated:
        denom = cam_z - z
        px = f * x / denom
        py = f * y / denom
        projected.append([px, py])
    projected = np.array(projected, dtype=np.float64)

    # Shift projected points into a positive canvas and size to fit.
    min_xy = projected.min(axis=0)
    max_xy = projected.max(axis=0)
    projected -= min_xy
    out_w = int(np.ceil(max_xy[0] - min_xy[0]))
    out_h = int(np.ceil(max_xy[1] - min_xy[1]))

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst = projected.astype(np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(
        img, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )
    return out


if __name__ == "__main__":
    import sys
    src_path = sys.argv[1]
    out_path = sys.argv[2]
    img = cv2.imread(src_path)
    # "Rotated on Y axis, seen from above" preset.
    result = rotate_3d(img, yaw_deg=35.0, pitch_deg=30.0, fov_deg=50.0)
    cv2.imwrite(out_path, result)
    print(f"saved {out_path}  ({result.shape[1]}x{result.shape[0]})")
