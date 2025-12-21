# paper_area/measurement.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import cv2

from rectification import build_rectifying_homography

@dataclass(frozen=True)
class MeasurementResult:
    mm_per_px: float
    H_full: np.ndarray
    out_size: Tuple[int, int]
    warped_bgr: np.ndarray

def compute_measurement(
    img_bgr: np.ndarray,
    ruler_corners: np.ndarray,
) -> MeasurementResult:
    """
    Rectifies image using ruler_corners to correct perspective.
    
    Args:
        img_bgr: Input image in BGR
        ruler_corners: 4 corner points of the ruler (ordered)
    
    Returns:
        MeasurementResult with perspective-corrected image and homography
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    H_full, (out_w, out_h) = build_rectifying_homography(img_rgb.shape, ruler_corners)

    warped_rgb = cv2.warpPerspective(img_rgb, H_full, (out_w, out_h))
    warped_bgr = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR)

    # Compute mm_per_px from ruler width
    ruler_corners_f32 = ruler_corners.astype(np.float32)
    ruler_w = float(np.linalg.norm(ruler_corners_f32[1] - ruler_corners_f32[0]))
    mm_per_px = 10.0 / ruler_w if ruler_w > 0 else 0.1

    return MeasurementResult(
        mm_per_px=mm_per_px,
        H_full=H_full,
        out_size=(out_w, out_h),
        warped_bgr=warped_bgr,
    )


def create_mask_from_polygon(polygon: np.ndarray, img_size: Tuple[int, int]) -> np.ndarray:
    """
    Create a binary mask from a polygon.
    
    Args:
        polygon: (N, 2) array of points
        img_size: (width, height) tuple
    
    Returns:
        Binary mask with polygon filled in white (255) and background black (0)
    """
    h, w = img_size[1], img_size[0]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = polygon.astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def warp_mask(mask: np.ndarray, H: np.ndarray, out_size: Tuple[int, int]) -> np.ndarray:
    """
    Apply perspective transformation to a mask.
    
    Args:
        mask: Binary mask to warp
        H: Homography matrix
        out_size: (width, height) output size
    
    Returns:
        Warped binary mask
    """
    warped = cv2.warpPerspective(mask, H, out_size, flags=cv2.INTER_NEAREST, borderValue=0)
    return warped


def crop_image_by_mask(img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop image to the bounding box of the mask and apply the mask.
    
    Args:
        img: Image to crop (BGR)
        mask: Binary mask (0 = background, 255 = foreground)
    
    Returns:
        Tuple of (cropped_masked_image, bounding_box) where bbox is (x, y, w, h)
    """
    # Find contours of the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # If no contours, return the full image
        return img.copy(), (0, 0, img.shape[1], img.shape[0])
    
    # Get bounding box of all contours
    x_min, y_min = img.shape[1], img.shape[0]
    x_max, y_max = 0, 0
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)
    
    w = x_max - x_min
    h = y_max - y_min
    
    if w <= 0 or h <= 0:
        return img.copy(), (0, 0, img.shape[1], img.shape[0])
    
    # Crop image
    cropped_img = img[y_min:y_max, x_min:x_max].copy()
    cropped_mask = mask[y_min:y_max, x_min:x_max].copy()
    
    # Apply mask to image (set background to 0)
    for c in range(3):  # For BGR channels
        cropped_img[:, :, c] = cv2.bitwise_and(cropped_img[:, :, c], cropped_mask)
    
    return cropped_img, (x_min, y_min, w, h)
