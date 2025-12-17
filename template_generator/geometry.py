# paper_area/geometry.py
from __future__ import annotations
import numpy as np

def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("order_points expects shape (4,2)")
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]      # TL
    rect[2] = pts[np.argmax(s)]      # BR
    rect[1] = pts[np.argmin(diff)]   # TR
    rect[3] = pts[np.argmax(diff)]   # BL
    return rect

def apply_homography(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply 3x3 homography H to 2D points (N,2)."""
    pts = np.asarray(pts, dtype=np.float32)
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    warped = (H @ pts_h.T).T
    warped = warped[:, :2] / warped[:, 2:3]
    return warped.astype(np.float32)

def polygon_area(pts: np.ndarray) -> float:
    """Shoelace formula. pts must be in polygon order."""
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
