import numpy as np
import cv2

from .utils import order_points
from abc import ABC, abstractmethod
from pathlib import Path

MatLike = cv2.typing.MatLike

class Model(ABC):
    
    @abstractmethod
    def __call__(self, img) -> MatLike | None:
        pass
    
    def __str__(self) -> str:
        return f'{self.__class__.__name__}'
    
    
class ForwardModel(Model):
    
    def __init__(self, models: list, save_step: bool = True):
        self.models = models
        self.save_step = save_step
        self.tensors: list = []
    
    def __len__(self) -> int:
        return len(self.models)
    
    def __call__(self, img: MatLike) -> MatLike | None:
        self.tensors = [img.copy()]
        img = self.tensors[0]
            
        for m in self.models:
            img = m(img)
            if self.save_step:
                self.tensors.append(img)
                
        return img
    
    def __str__(self) -> str:
        return super().__str__() + f'(models_len={len(self.models)}, save_step={self.save_step})'
    
    
class OpenAsHSV(Model):
    
    def __call__(self, img: Path | MatLike) -> MatLike:
        if isinstance(img, Path):
            img = cv2.imread(str(img), cv2.IMREAD_COLOR_RGB)
            assert img is not None, f'Image not found: {img}'
        return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    def __str__(self) -> str:
        return super().__str__() + f'()'
    
    
class InRange(Model):
    
    def __init__(self, 
        lower: list | MatLike = np.array([0, 0, 0]), 
        upper: list | MatLike = np.array([255, 255, 255])
    ):
        self.lower = lower if isinstance(lower, np.ndarray) else np.array(lower)
        self.upper = upper if isinstance(upper, np.ndarray) else np.array(upper)
        
    def __call__(self, img: MatLike) -> MatLike:
        return cv2.inRange(img, self.lower, self.upper)
    
    def __str__(self) -> str:
        return super().__str__() + f'(lower={self.lower.tolist()}, upper={self.upper.tolist()})'


class Morphology(Model):
    
    def __init__(self, op: int,kernel: MatLike,iter: int):
        self.op = op
        self.kernel = kernel
        self.iter = iter
    
    def __call__(self, img: MatLike) -> MatLike:
        return cv2.morphologyEx(img, self.op, self.kernel, iterations=self.iter)
    
    def __str__(self) -> str:
        return super().__str__() + f'(kernel.shape={self.kernel.shape}, iter={self.iter})'
       
        
class Opening(Morphology):
    
    def __init__(self, kernel: MatLike = np.ones((15, 15), np.uint8), iter: int = 1):
        super().__init__(cv2.MORPH_OPEN, kernel, iter)


class Closing(Morphology):
    
    def __init__(self, kernel: MatLike = np.ones((15, 15), np.uint8), iter: int = 1):
        super().__init__(cv2.MORPH_CLOSE, kernel, iter)
     
        
class Erosion(Morphology):
    
    def __init__(self, kernel: MatLike = np.ones((15, 15), np.uint8), iter: int = 1):
        super().__init__(cv2.MORPH_ERODE, kernel, iter)
      
        
class Dilation(Morphology):
    
    def __init__(self, kernel: MatLike = np.ones((15, 15), np.uint8), iter: int = 1):
        super().__init__(cv2.MORPH_DILATE, kernel, iter)


class LargestContours(Model):
    
    def __init__(self) -> None:
        super().__init__()
        
    def __call__(self, img: MatLike) -> MatLike | None:
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return None
        return max(contours, key=cv2.contourArea)
    
    def __str__(self) -> str:
        return super().__str__() + f'()'
    
    @staticmethod    
    def draw(img: MatLike, contour: MatLike) -> MatLike:
        return cv2.drawContours(img, [contour], -1, (255, 255, 255), -1)
    
    
class FloodFill(Model):
    
    def __call__(self, img) -> MatLike | None:
        inv = cv2.bitwise_not(img)
        h, w = inv.shape
        ff_mask = np.zeros((h+2, w+2), np.uint8)
        cv2.floodFill(inv, ff_mask, (0, 0), (255, 255, 255))
        inv_filled = cv2.bitwise_not(ff_mask[1:-1, 1:-1])
        return img | inv_filled
    
    
class CropVertical(Model):
    
    def __init__(self, scale: list[float]):
        self.h1 = scale[0]
        self.h2 = scale[1]
        assert 0 <= self.h1 <= 1, f'[CropVertical] scale value must in range [0, 1]'
        assert 0 <= self.h2 <= 1, f'[CropVertical] scale value must in range [0, 1]'
    
    def __call__(self, img) -> MatLike | None:
        h = img.shape[0]
        return img[int(h * self.h1):int(h * self.h2), ...]
    
    
class CropHorizontal(Model):
    
    def __init__(self, scale: list[float]):
        self.w1 = scale[0]
        self.w2 = scale[1]
        assert 0 <= self.w1 <= 1, f'[CropHorizontal] scale value must in range [0, 1]'
        assert 0 <= self.w2 <= 1, f'[CropHorizontal] scale value must in range [0, 1]'
    
    def __call__(self, img) -> MatLike | None:
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        w = img.shape[1]
        return img[:, int(w * self.w1):int(w * self.w2), :]


class Crop(Model):
    
    def __init__(self, hscale: list[float], wscale: list[float]):
        self.w1 = wscale[0]
        self.w2 = wscale[1]
        self.h1 = hscale[0]
        self.h2 = hscale[1]
        assert 0 <= self.h1 <= 1, f'[Crop] scale value must in range [0, 1]'
        assert 0 <= self.h2 <= 1, f'[Crop] scale value must in range [0, 1]'
        assert 0 <= self.w1 <= 1, f'[Crop] scale value must in range [0, 1]'
        assert 0 <= self.w2 <= 1, f'[Crop] scale value must in range [0, 1]'
        
    def __call__(self, img) -> MatLike | None:
        if img.ndim != 3:
            img = np.expand_dims(img, axis=2)
        h, w, c = img.shape
        return img[
            int(h * self.h1):int(h * self.h2), 
            int(w * self.w1):int(w * self.w2), 
            :
        ]
        

class AutoDetectBackGroundModel:

    def __init__(self):
        self.bg_contour_model = ForwardModel([
			OpenAsHSV(),
            # CropVertical([0, 0.7]),
			InRange([0, 0, 0], [180, 255, 100]),
			Closing(np.ones((15, 15), np.uint8), iter=1),
			Opening(np.ones((50, 50), np.uint8), iter=1),
		], save_step=False)
        
        self.largest_contour = LargestContours()
        
    def __call__(self, img: MatLike) -> tuple[MatLike, MatLike] | tuple[None, None]:
        y1 = self.bg_contour_model(img)
        if y1 is None:
            return None, None
        
        largest_contour = self.largest_contour(y1)
        if largest_contour is None:
            return None, None
        
        y2 = LargestContours.draw(np.zeros_like(y1), largest_contour)
        return largest_contour, y2


class SpreadSegmentModel:
    
    def __call__(self, img, pts) -> MatLike:
        ordered = order_points(pts)
        w = int(max(np.linalg.norm(ordered[0] - ordered[1]),
					np.linalg.norm(ordered[2] - ordered[3])))
        h = int(max(np.linalg.norm(ordered[0] - ordered[3]),
					np.linalg.norm(ordered[1] - ordered[2])))
        
        dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
        M = cv2.getPerspectiveTransform(ordered, dst)
        Minv = cv2.getPerspectiveTransform(dst, ordered)
        
        warped = cv2.warpPerspective(img, M, (w, h))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        gray = cv2.filter2D(gray, -1, np.ones((5, 5), np.float32) / 25)
        
        _, otsu = cv2.threshold(gray, 0, 255,
								cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return cv2.warpPerspective(
			otsu, Minv,
			(img.shape[1], img.shape[0]),
			flags=cv2.INTER_NEAREST
		)
        