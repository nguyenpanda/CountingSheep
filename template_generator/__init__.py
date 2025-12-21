"""
paper_area package.

Public API:
- compute_measurement / MeasurementResult
- Selector interface + SelectionResult
- ManualPaperSelector (current interactive selector)
"""

from .measurement import compute_measurement, MeasurementResult

from .selectors.base import Selector, SelectionResult
from .selectors.manual_paper import ManualPaperSelector

__all__ = [
    "compute_measurement",
    "MeasurementResult",
    "Selector",
    "SelectionResult",
    "ManualPaperSelector",
]
