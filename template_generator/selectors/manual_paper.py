# paper_area/selectors/manual_paper.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import cv2

from .base import SelectionResult, Selector

STAGES = [
    ("ruler corners", 4),
]

def compute_display_scale(img_w: int, img_h: int, max_w: int, max_h: int) -> float:
    """Compute scale to fit image within max dimensions.
    Returns scale > 1 to enlarge small images, < 1 to shrink large images."""
    return float(min(max_w / img_w, max_h / img_h))

def resize_to_fit(img_bgr: np.ndarray, max_w: int, max_h: int):
    """Resize image to fit within max_w and max_h while maintaining aspect ratio.
    Upscales small images and downscales large images."""
    h, w = img_bgr.shape[:2]
    s = compute_display_scale(w, h, max_w, max_h)
    if abs(s - 1.0) < 0.001:  # Already fits, no need to resize
        return img_bgr, 1.0
    
    new_w, new_h = int(round(w * s)), int(round(h * s))
    # Use INTER_AREA for downscaling, INTER_CUBIC for upscaling
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
    return resized, s

def order_corners(pts: List[Tuple[float, float]]) -> np.ndarray:
    """
    Order 4 corner points in counter-clockwise order starting from top-left.
    
    Args:
        pts: List of 4 (x, y) tuples in any order
    
    Returns:
        Ordered array of shape (4, 2) as [top-left, top-right, bottom-right, bottom-left]
    """
    pts = np.array(pts, dtype=np.float32)
    
    # Find centroid
    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()
    
    # Calculate angles from centroid
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    
    # Sort by angle (counter-clockwise)
    sorted_indices = np.argsort(angles)
    sorted_pts = pts[sorted_indices]
    
    # Ensure the order starts with top-left (smallest y value)
    # Find the point with smallest y (top)
    top_idx = np.argmin(sorted_pts[:, 1])
    
    # Rotate the array so top point is first
    sorted_pts = np.roll(sorted_pts, -top_idx, axis=0)
    
    # If the second point is to the left of the first point, reverse the order
    # to ensure counter-clockwise starting from top-left
    if sorted_pts[1, 0] < sorted_pts[0, 0]:
        sorted_pts = np.vstack([sorted_pts[0:1], sorted_pts[:0:-1]])
    
    return sorted_pts

@dataclass
class _State:
    img_bgr: np.ndarray
    disp_bgr: np.ndarray
    scale: float
    stage_idx: int = 0
    pts_ruler: List[Tuple[float, float]] = None

    mouse_xy_disp: Tuple[int, int] = (0, 0)
    magnifier_on: bool = True
    magnifier_zoom: int = 6
    magnifier_radius: int = 35

    def __post_init__(self):
        self.pts_ruler = []

    def current_stage(self):
        return STAGES[self.stage_idx]

    def current_list(self):
        return self.pts_ruler

    def reset(self):
        self.stage_idx = 0
        self.pts_ruler.clear()

    def undo(self):
        cur = self.current_list()
        if cur:
            cur.pop()

    def add_point(self, x: float, y: float):
        _, need = self.current_stage()
        cur = self.current_list()
        if len(cur) >= need:
            return
        cur.append((x, y))
        if len(cur) >= need and self.stage_idx < len(STAGES) - 1:
            self.stage_idx += 1

    def is_complete(self):
        return len(self.pts_ruler) == 4

def _draw_ui(s: _State) -> np.ndarray:
    canvas = s.disp_bgr.copy()

    def draw_pts(pts, color, prefix):
        for i, (x, y) in enumerate(pts):
            xd = int(round(x * s.scale))
            yd = int(round(y * s.scale))
            cv2.circle(canvas, (xd, yd), 6, color, -1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, f"{prefix}{i}", (xd + 8, yd - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, lineType=cv2.LINE_AA)

    draw_pts(s.pts_ruler, (0, 0, 255), "R")

    stage_name, need = s.current_stage()
    have = len(s.current_list())
    lines = [
        f"Stage: {stage_name} ({have}/{need})",
        "Left click = add point",
        "Keys: u=undo  r=reset  c=confirm  m=magnifier  q/ESC=quit",
        "Magnifier: [ ] zoom  -/= size",
    ]
    y0 = 24
    for line in lines:
        cv2.putText(canvas, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 3, lineType=cv2.LINE_AA)
        cv2.putText(canvas, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 1, lineType=cv2.LINE_AA)
        y0 += 26

    return canvas

def _render_magnifier(s: _State) -> Optional[np.ndarray]:
    if not s.magnifier_on:
        return None

    x, y = s.mouse_xy_disp
    r = int(s.magnifier_radius)
    zoom = int(s.magnifier_zoom)

    h, w = s.disp_bgr.shape[:2]
    x0 = max(0, x - r); y0 = max(0, y - r)
    x1 = min(w, x + r + 1); y1 = min(h, y + r + 1)

    crop = s.disp_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    mag = cv2.resize(crop, (crop.shape[1] * zoom, crop.shape[0] * zoom), interpolation=cv2.INTER_NEAREST)

    cx = (x - x0) * zoom
    cy = (y - y0) * zoom
    cx_i, cy_i = int(cx), int(cy)
    L = 18
    cv2.line(mag, (cx_i - L, cy_i), (cx_i + L, cy_i), (0, 255, 255), 2, cv2.LINE_AA)
    cv2.line(mag, (cx_i, cy_i - L), (cx_i, cy_i + L), (0, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(mag, (0, 0), (mag.shape[1] - 1, mag.shape[0] - 1), (255, 255, 255), 2, lineType=cv2.LINE_AA)
    return mag

def _on_mouse(event, x, y, flags, userdata):
    s: _State = userdata
    if event == cv2.EVENT_MOUSEMOVE:
        s.mouse_xy_disp = (int(x), int(y))
        return
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    xo = x / s.scale
    yo = y / s.scale
    s.add_point(float(xo), float(yo))

class ManualPaperSelector:
    def __init__(self, max_w: int = 1100, max_h: int = 750, mag_zoom: int = 6, mag_radius: int = 35):
        self.max_w = max_w
        self.max_h = max_h
        self.mag_zoom = mag_zoom
        self.mag_radius = mag_radius

    def select(self, img_bgr: np.ndarray) -> SelectionResult:
        h, w = img_bgr.shape[:2]
        scale = compute_display_scale(w, h, self.max_w, self.max_h)
        disp_bgr = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))),
                              interpolation=cv2.INTER_AREA)

        s = _State(img_bgr=img_bgr, disp_bgr=disp_bgr, scale=scale)
        s.magnifier_zoom = max(2
                               , int(self.mag_zoom))
        s.magnifier_radius = max(10, int(self.mag_radius))

        cv2.namedWindow("Annotate (click points)", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Annotate (click points)", _on_mouse, s)
        cv2.namedWindow("Magnifier", cv2.WINDOW_AUTOSIZE)

        print("Click: 4 ruler corners.")
        print("Keys: u=undo, r=reset, c=confirm, m=magnifier, q=quit")

        while True:
            cv2.imshow("Annotate (click points)", _draw_ui(s))

            mag = _render_magnifier(s)
            if mag is not None:
                cv2.imshow("Magnifier", mag)
            else:
                blank = np.zeros((80, 260, 3), dtype=np.uint8)
                cv2.putText(blank, "Magnifier OFF (press m)", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)
                cv2.imshow("Magnifier", blank)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                cv2.destroyAllWindows()
                raise RuntimeError("Selection cancelled by user.")
            elif key == ord("u"):
                s.undo()
            elif key == ord("r"):
                s.reset()
            elif key == ord("m"):
                s.magnifier_on = not s.magnifier_on
            elif key == ord("["):
                s.magnifier_zoom = max(2, s.magnifier_zoom - 1)
            elif key == ord("]"):
                s.magnifier_zoom = min(20, s.magnifier_zoom + 1)
            elif key == ord("-"):
                s.magnifier_radius = max(10, s.magnifier_radius - 5)
            elif key == ord("="):
                s.magnifier_radius = min(200, s.magnifier_radius + 5)
            elif key == ord("c"):
                if not s.is_complete():
                    stage_name, need = s.current_stage()
                    have = len(s.current_list())
                    print(f"Not enough points. Stage '{stage_name}': {have}/{need}")
                    continue

                cv2.destroyAllWindows()
                
                # Order the corners properly
                ordered_corners = order_corners(s.pts_ruler)
                
                return SelectionResult(
                    ruler_corners=ordered_corners,
                    target_polygon=None,
                    mm10_endpoints=None,
                )
