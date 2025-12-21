# paper_area/rectification.py
from __future__ import annotations
from typing import Tuple
import numpy as np
import cv2

from geometry import order_points, apply_homography

def build_rectifying_homography(
    img_shape: Tuple[int, int, int],
    ruler_pts_src: np.ndarray,
):
    """
    Homography that rectifies the ruler to an axis-aligned rectangle,
    then translates so the whole warped image is in positive coords.

    Returns:
      H_full (original -> warped)
      out_size (out_w, out_h)
    """
    h, w = img_shape[:2]
    ruler_rect_src = order_points(ruler_pts_src)
    tl, tr, br, bl = ruler_rect_src

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    ruler_w = int(np.ceil(max(width_top, width_bottom)))
    ruler_h = int(np.ceil(max(height_left, height_right)))
    ruler_w = max(ruler_w, 2)
    ruler_h = max(ruler_h, 2)

    dst_ruler = np.float32([
        [0, 0],
        [ruler_w - 1, 0],
        [ruler_w - 1, ruler_h - 1],
        [0, ruler_h - 1],
    ])

    H_ruler = cv2.getPerspectiveTransform(ruler_rect_src, dst_ruler)

    img_corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    warped_corners = apply_homography(img_corners, H_ruler)

    xmin, ymin = warped_corners.min(axis=0)
    xmax, ymax = warped_corners.max(axis=0)

    tx, ty = -xmin, -ymin
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=np.float32)

    H_full = T @ H_ruler

    out_w = int(np.ceil(xmax - xmin))
    out_h = int(np.ceil(ymax - ymin))
    out_w = max(out_w, 2)
    out_h = max(out_h, 2)

    return H_full, (out_w, out_h)
