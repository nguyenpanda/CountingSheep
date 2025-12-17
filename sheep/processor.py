import cv2

from .model import AutoDetectBackGroundModel, SpreadSegmentModel
from .utils import bbox_to_4pts
from .voting import voting

class ImageProcessor:

    def __init__(self, topk=3):
        self.bg_model = AutoDetectBackGroundModel()
        self.spread_model = SpreadSegmentModel()
        self.topk = topk

    def auto_detect(self, img):
        points = []
        auto_contours = None
        ranks = []
        best_rank = 0

        contour, contour_mask = self.bg_model(img)
        if contour_mask is not None:
            if len(contour_mask.shape) == 3:
                contour_mask = cv2.cvtColor(contour_mask, cv2.COLOR_BGR2GRAY)

            points = bbox_to_4pts(contour_mask)
            try:
                mask = self.segment_spread(img, points)
                auto_contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if auto_contours:
                    ranks, scores = voting(img, auto_contours, topk=self.topk)
            except ValueError:
                pass

        return points, auto_contours, ranks, best_rank

    def segment_spread(self, img, points):
        return self.spread_model(img, points)
