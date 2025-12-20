# calibration.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
import cv2


@dataclass
class CalibrationResult:
    """Result from calibration point selection."""
    mm10_endpoints: np.ndarray  # shape (2, 2)


def compute_display_scale(img_w: int, img_h: int, max_w: int, max_h: int) -> float:
    """Compute scale to fit image within max dimensions.
    Returns scale > 1 to enlarge small images, < 1 to shrink large images."""
    return float(min(max_w / img_w, max_h / img_h))


class CalibrationSelector:
    """Select 2 points representing a 10mm reference."""
    
    def __init__(self, max_w: int = 1100, max_h: int = 750):
        self.max_w = max_w
        self.max_h = max_h
        self.points: List[Tuple[float, float]] = []
        self.mouse_xy_disp: Tuple[int, int] = (0, 0)
        self.scale: float = 1.0
    
    def _on_mouse(self, event, x, y, flags, userdata):
        userdata.mouse_xy_disp = (int(x), int(y))
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(userdata.points) < 2:
            xo = x / userdata.scale
            yo = y / userdata.scale
            userdata.points.append((float(xo), float(yo)))
    
    def select(self, img_bgr: np.ndarray) -> CalibrationResult:
        """
        Select 2 points on the image representing a 10mm reference distance.
        
        Args:
            img_bgr: Perspective-corrected template image to select points on
        
        Returns:
            CalibrationResult with the 2 endpoints in the template image coordinates
        """
        h, w = img_bgr.shape[:2]
        scale = compute_display_scale(w, h, self.max_w, self.max_h)
        disp_bgr = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))),
                              interpolation=cv2.INTER_AREA)
        
        self.points = []
        self.scale = scale
        
        cv2.namedWindow("Calibration (click 2 points for 10mm)", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Calibration (click 2 points for 10mm)", self._on_mouse, self)
        
        print("\nCalibration: Click 2 points on the template representing a 10mm distance")
        print("Keys: u=undo, c=confirm, q=quit")
        
        while True:
            canvas = disp_bgr.copy()
            
            # Draw points
            for i, (x, y) in enumerate(self.points):
                xd = int(round(x * scale))
                yd = int(round(y * scale))
                cv2.circle(canvas, (xd, yd), 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.putText(canvas, f"P{i+1}", (xd + 8, yd - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            
            # Draw line between points if 2 are selected
            if len(self.points) == 2:
                pt1 = tuple(int(round(p * scale)) for p in [self.points[0][0], self.points[0][1]])
                pt2 = tuple(int(round(p * scale)) for p in [self.points[1][0], self.points[1][1]])
                cv2.line(canvas, pt1, pt2, (0, 255, 0), 2, lineType=cv2.LINE_AA)
                dist = np.linalg.norm(np.array(self.points[1]) - np.array(self.points[0]))
                cv2.putText(canvas, f"Dist: {dist:.1f}px", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            
            # UI text
            lines = [
                f"Points: {len(self.points)}/2",
                "Left click = add point",
                "Keys: u=undo  c=confirm  q=quit",
            ]
            y0 = 30 if len(self.points) < 2 else 60
            for line in lines:
                cv2.putText(canvas, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2, lineType=cv2.LINE_AA)
                cv2.putText(canvas, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 0), 1, lineType=cv2.LINE_AA)
                y0 += 25
            
            cv2.imshow("Calibration (click 2 points for 10mm)", canvas)
            
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                cv2.destroyAllWindows()
                raise RuntimeError("Calibration cancelled by user.")
            elif key == ord("u"):
                if self.points:
                    self.points.pop()
            elif key == ord("c"):
                if len(self.points) != 2:
                    print(f"Need 2 points, got {len(self.points)}")
                    continue
                
                cv2.destroyAllWindows()
                return CalibrationResult(
                    mm10_endpoints=np.float32(self.points),
                )
