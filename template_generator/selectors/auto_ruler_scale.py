# paper_area/selectors/auto_ruler_scale.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import cv2




@dataclass
class AutoScaleResult:
    mm10_endpoints: np.ndarray  # (2,2) float32 in ORIGINAL image coords
    mm_per_px: float            # 10mm / px_distance
    angle_deg: float            # estimated rotation angle used for deskew (ROI space)
    debug_vis: Optional[np.ndarray] = None  # BGR debug visualization (optional)

def _draw_cross(img_bgr: np.ndarray, pt_xy, size: int = 16, color=(0, 0, 255), thickness: int = 2):
    x = int(round(float(pt_xy[0])))
    y = int(round(float(pt_xy[1])))
    cv2.line(img_bgr, (x - size, y), (x + size, y), color, thickness, cv2.LINE_AA)
    cv2.line(img_bgr, (x, y - size), (x, y + size), color, thickness, cv2.LINE_AA)

def _binary_preview_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """
    Make a high-contrast black/white preview similar to your screenshot.
    Auto-inverts so background tends to be black.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Heuristic: if most pixels are white, invert so background becomes dark.
    if float(bw.mean()) > 127.0:
        bw = 255 - bw

    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)



def _bottom_roi(img_bgr: np.ndarray, keep_frac: float = 0.5) -> Tuple[np.ndarray, int]:
    h = img_bgr.shape[0]
    y0 = int(round(h * (1.0 - keep_frac)))
    y0 = max(0, min(h - 1, y0))
    return img_bgr[y0:, :].copy(), y0


def _estimate_angle_hough(gray: np.ndarray) -> float:
    """
    Returns angle in degrees to rotate image so dominant long lines become horizontal.
    Positive angle means rotate CCW.
    """
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(g, 50, 150, L2gradient=True)

    h, w = edges.shape[:2]
    min_len = int(0.35 * w)  # expect ruler edge is long-ish
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80,
                            minLineLength=min_len, maxLineGap=20)

    if lines is None or len(lines) < 3:
        # fallback: use minAreaRect on edge points
        ys, xs = np.where(edges > 0)
        if len(xs) < 200:
            return 0.0
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        angle = rect[2]
        # minAreaRect angle convention is weird; normalize to near-horizontal
        if angle < -45:
            angle += 90
        return float(angle)

    angles = []
    for (x1, y1, x2, y2) in lines[:, 0, :]:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dx) < 1e-6:
            continue
        a = np.degrees(np.arctan2(dy, dx))
        # keep near-horizontal candidates only
        if abs(a) <= 30:
            angles.append(a)

    if len(angles) < 3:
        return 0.0

    return float(np.median(angles))


def _rotate(img: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate around center. Returns (rotated_img, M) where M maps original->rotated.
    """
    h, w = img.shape[:2]
    c = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(c, angle_deg, 1.0)

    # compute bounds to avoid cropping
    cos = abs(M[0, 0]); sin = abs(M[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))

    M[0, 2] += (new_w / 2) - c[0]
    M[1, 2] += (new_h / 2) - c[1]

    rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated, M


def _inv_affine(M: np.ndarray) -> np.ndarray:
    # M is 2x3, build 3x3 and invert
    A = np.eye(3, dtype=np.float32)
    A[:2, :3] = M.astype(np.float32)
    Ainv = np.linalg.inv(A)
    return Ainv


def _extract_ticks_binary(gray: np.ndarray) -> np.ndarray:
    """
    Highlight dark tick marks on bright-ish background using blackhat + threshold + morphology.
    Returns binary uint8 mask (0/255).
    """
    # Contrast normalize
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)

    # Blackhat to emphasize dark thin structures
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)

    # Binarize
    _, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Keep mostly-vertical strokes (ticks)
    vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vert, iterations=1)

    # Slight connect
    bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    return bw


def _pick_cm_spacing_from_components(bw: np.ndarray) -> Tuple[Optional[float], Optional[Tuple[Tuple[float, float], Tuple[float, float]]], np.ndarray]:
    """
    From connected components of tick mask, find "long ticks" and estimate 1cm spacing in px.
    Returns (spacing_px, (ptA, ptB) in rotated ROI coords, debug_bgr).
    """
    h, w = bw.shape[:2]
    dbg = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 2:
        return None, None, dbg

    # Collect tick candidates
    comps = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 20:
            continue
        # ticks: thin and somewhat tall
        if ww > 18:
            continue
        if hh < 8:
            continue
        if hh > 0.9 * h:
            continue
        cx, cy = centroids[i]
        comps.append((float(cx), float(cy), int(ww), int(hh), int(area), int(x), int(y)))

    if len(comps) < 8:
        return None, None, dbg

    heights = np.array([c[3] for c in comps], dtype=np.float32)
    # "cm ticks" usually taller; pick upper quantile
    thr = float(np.quantile(heights, 0.75))
    long_ticks = [c for c in comps if c[3] >= thr]

    # fallback: if too few long ticks, use all ticks
    use = long_ticks if len(long_ticks) >= 4 else comps

    xs = np.array([c[0] for c in use], dtype=np.float32)
    ys = np.array([c[1] for c in use], dtype=np.float32)

    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]

    # remove near-duplicates (multiple blobs per tick)
    keep_x, keep_y = [xs[0]], [ys[0]]
    for x, y in zip(xs[1:], ys[1:]):
        if abs(x - keep_x[-1]) >= 3.0:
            keep_x.append(float(x)); keep_y.append(float(y))
    xs = np.array(keep_x, dtype=np.float32)
    ys = np.array(keep_y, dtype=np.float32)

    if len(xs) < 4:
        return None, None, dbg

    diffs = np.diff(xs)
    diffs = diffs[(diffs > 3) & (diffs < 300)]
    if len(diffs) < 3:
        return None, None, dbg

    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)) + 1e-6)
    good = diffs[np.abs(diffs - med) <= 2.5 * mad]
    if len(good) < 2:
        spacing = med
    else:
        spacing = float(np.median(good))

    # choose a pair of adjacent ticks whose spacing is closest to spacing
    best_i = None
    best_err = 1e9
    for i in range(len(xs) - 1):
        d = float(xs[i + 1] - xs[i])
        err = abs(d - spacing)
        if err < best_err:
            best_err = err
            best_i = i

    if best_i is None:
        return None, None, dbg

    ptA = (float(xs[best_i]), float(ys[best_i]))
    ptB = (float(xs[best_i + 1]), float(ys[best_i + 1]))

    # debug draw
    for x, y in zip(xs, ys):
        cv2.circle(dbg, (int(round(x)), int(round(y))), 4, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.line(dbg, (int(round(ptA[0])), int(round(ptA[1]))),
             (int(round(ptB[0])), int(round(ptB[1]))), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(dbg, f"cm_spacing_px~{spacing:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(dbg, f"cm_spacing_px~{spacing:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 1, cv2.LINE_AA)

    return spacing, (ptA, ptB), dbg


def estimate_mm_per_px_from_ruler(
    img_bgr: np.ndarray,
    keep_bottom_frac: float = 0.5,
    debug: bool = True
) -> AutoScaleResult:
    """
    Estimate scale (mm/px) from ruler tick marks in the bottom part of the image.
    Assumes: no perspective tilt; ruler may be slightly rotated; may be truncated.

    Returns endpoints spanning 10mm (1cm).
    """
    roi_bgr, y_off = _bottom_roi(img_bgr, keep_frac=keep_bottom_frac)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    angle = _estimate_angle_hough(roi_gray)  # angle of ruler in ROI space
    # Rotate by -angle to deskew (make ruler horizontal)
    roi_rot, M = _rotate(roi_bgr, -angle)
    roi_rot_gray = cv2.cvtColor(roi_rot, cv2.COLOR_BGR2GRAY)

    bw = _extract_ticks_binary(roi_rot_gray)
    spacing_px, pair_rot, dbg_rot = _pick_cm_spacing_from_components(bw)

    if spacing_px is None or pair_rot is None or spacing_px <= 1e-6:
        raise RuntimeError("Auto ruler scale failed: could not robustly detect tick spacing.")

    # endpoints in rotated ROI coords
    (ax, ay), (bx, by) = pair_rot

    # map endpoints back: rotatedROI -> original ROI -> original image
    Ainv = _inv_affine(M)  # maps rotated->original (ROI)
    pa = Ainv @ np.array([ax, ay, 1.0], dtype=np.float32)
    pb = Ainv @ np.array([bx, by, 1.0], dtype=np.float32)

    # shift ROI coords to full image coords
    pa_full = np.array([pa[0], pa[1] + y_off], dtype=np.float32)
    pb_full = np.array([pb[0], pb[1] + y_off], dtype=np.float32)

    d_px = float(np.linalg.norm(pb_full - pa_full))
    if d_px <= 1e-6:
        raise RuntimeError("Auto ruler scale failed: degenerate tick endpoints.")

    mm_per_px = 10.0 / d_px  # 1cm = 10mm

    debug_vis = None
    if debug:
        # Binary debug view (like your screenshot) + two cross markers on chosen endpoints
        debug_vis = _binary_preview_bgr(img_bgr)

        _draw_cross(debug_vis, pa_full, size=18, color=(0, 0, 255), thickness=2)
        _draw_cross(debug_vis, pb_full, size=18, color=(0, 0, 255), thickness=2)

        p0 = (int(round(pa_full[0])), int(round(pa_full[1])))
        p1 = (int(round(pb_full[0])), int(round(pb_full[1])))
        cv2.line(debug_vis, p0, p1, (0, 0, 255), 2, cv2.LINE_AA)

        text = f"Auto scale: {mm_per_px:.6f} mm/px  (angle~{angle:.2f} deg)"
        cv2.putText(debug_vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(debug_vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return AutoScaleResult(
        mm10_endpoints=np.stack([pa_full, pb_full], axis=0).astype(np.float32),
        mm_per_px=float(mm_per_px),
        angle_deg=float(angle),
        debug_vis=debug_vis if debug else None
    )
