# paper_area/selectors/base.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Optional
import numpy as np

@dataclass(frozen=True)
class SelectionResult:
    """All points are in ORIGINAL image coordinates (not display coords)."""
    ruler_corners: np.ndarray          # shape (4,2)
    target_polygon: Optional[np.ndarray]         # shape (N,2)  (paper corners now; different object later)
    mm10_endpoints: Optional[np.ndarray]         # shape (2,2)

    # Optional metadata if you want (confidence, labels, etc.)
    meta: Optional[dict] = None


class Selector(Protocol):
    """A selector is responsible for obtaining the polygon + calibration points."""
    def select(self, img_bgr: np.ndarray) -> SelectionResult:
        ...
