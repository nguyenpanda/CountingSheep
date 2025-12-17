from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, List

import cv2
import numpy as np


@dataclass
class RectifyResult:
    ok: bool
    rectified: Optional[np.ndarray]
    H_img_to_rect: Optional[np.ndarray]
    projected_ruler_quad: Optional[np.ndarray]
    good_matches: int
    inliers: int
    inlier_ratio: float
    debug_vis: Optional[np.ndarray] = None


@dataclass
class TemplateEntry:
    path: Path
    gray: np.ndarray
    g: np.ndarray
    mask: np.ndarray
    kp: list
    des: np.ndarray
    corners: np.ndarray  # (4,1,2)


def _order_quad_xy(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def _ruler_mask(
    gray: np.ndarray,
    thr: int = 245,
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
    morph_ksize: Tuple[int, int] = (9, 9),
    open_iter: int = 1,
    close_iter: int = 2,
    keep_largest_cc: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    if gray.ndim != 2:
        raise ValueError("Expected grayscale image (H,W).")

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    g = clahe.apply(gray)

    mask = (g < thr).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_RECT, morph_ksize)
    if open_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=open_iter)
    if close_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iter)

    if keep_largest_cc:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = (labels == largest).astype(np.uint8) * 255

    return g, mask


def warp_full_image(
    img: np.ndarray,
    H: np.ndarray,
    border_value: Union[int, Tuple[int, int, int]] = 0
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    h, w = img.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, H)

    xs = warped_corners[:, 0, 0]
    ys = warped_corners[:, 0, 1]
    min_x, max_x = int(np.floor(xs.min())), int(np.ceil(xs.max()))
    min_y, max_y = int(np.floor(ys.min())), int(np.ceil(ys.max()))

    tx = -min_x if min_x < 0 else 0
    ty = -min_y if min_y < 0 else 0

    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=np.float64)

    out_w = (max_x - min_x) + 1
    out_h = (max_y - min_y) + 1

    H_total = T @ H
    warped_full = cv2.warpPerspective(img, H_total, (out_w, out_h), borderValue=border_value)
    return warped_full, H_total, (tx, ty)


class SiftRulerRectifier:
    """
    Template can be a single image OR a directory of template images.
    You can switch the active template at runtime.
    """

    def __init__(
        self,
        templates_path: Union[str, Path],
        *,
        min_match_count: int = 10,
        ratio_test: float = 0.7,
        ransac_reproj_thresh: float = 3.0,
        sift_nfeatures: int = 4000,
        mask_thr: int = 245,
        debug: bool = False,
        exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
    ):
        self.templates_path = Path(templates_path)
        self.min_match_count = int(min_match_count)
        self.ratio_test = float(ratio_test)
        self.ransac_reproj_thresh = float(ransac_reproj_thresh)
        self.sift_nfeatures = int(sift_nfeatures)
        self.mask_thr = int(mask_thr)
        self.debug = bool(debug)
        self.exts = exts

        # SIFT is in opencv-contrib
        self.sift = cv2.SIFT_create(nfeatures=self.sift_nfeatures)

        # FLANN matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

        self.templates: List[TemplateEntry] = self._load_templates(self.templates_path)
        if not self.templates:
            raise RuntimeError(f"No usable templates found at: {self.templates_path}")

        self.active_idx = 0  # default first template

    def _load_templates(self, p: Path) -> List[TemplateEntry]:
        if p.is_dir():
            files = []
            for e in self.exts:
                files.extend(sorted(p.glob(f"*{e}")))
            paths = files
        else:
            paths = [p]

        entries: List[TemplateEntry] = []
        for tp in paths:
            gray = cv2.imread(str(tp), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            g, mask = _ruler_mask(gray, thr=self.mask_thr)

            kp, des = self.sift.detectAndCompute(g, mask)
            if des is None or len(kp) == 0:
                # skip templates with no features
                continue

            h, w = gray.shape
            corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)

            entries.append(TemplateEntry(
                path=tp, gray=gray, g=g, mask=mask,
                kp=kp, des=des, corners=corners
            ))
        return entries

    # ---- template switching ----
    def template_count(self) -> int:
        return len(self.templates)

    def active_template(self) -> TemplateEntry:
        return self.templates[self.active_idx]

    def set_template(self, idx: int) -> None:
        if not self.templates:
            return
        self.active_idx = int(np.clip(idx, 0, len(self.templates) - 1))

    def next_template(self) -> None:
        if not self.templates:
            return
        self.active_idx = (self.active_idx + 1) % len(self.templates)

    def prev_template(self) -> None:
        if not self.templates:
            return
        self.active_idx = (self.active_idx - 1) % len(self.templates)

    # ---- core ----
    def estimate_homography(self, img_bgr: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Dict, Optional[np.ndarray]]:
        """
        Returns:
          ok, H_tmpl_to_img, ranks, projected_quad (4,2 TL,TR,BR,BL in original image coords)
        """
        if img_bgr is None:
            return False, None, {"ok": False, "reason": "img is None"}, None

        if img_bgr.ndim == 3:
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img_bgr.copy()

        g2, m2 = _ruler_mask(img_gray, thr=self.mask_thr)
        kp2, des2 = self.sift.detectAndCompute(g2, m2)
        if des2 is None or len(kp2) == 0:
            return False, None, {"ok": False, "reason": "no target features"}, None

        tmpl = self.active_template()
        kp1, des1 = tmpl.kp, tmpl.des

        matches = self.flann.knnMatch(des1, des2, k=2)

        good = []
        for pair in matches:
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < self.ratio_test * n.distance:
                good.append(m)

        if len(good) < self.min_match_count:
            ranks = {
                "ok": False,
                "reason": "not enough matches",
                "good_matches": int(len(good)),
                "min_match_count": self.min_match_count,
                "template": str(tmpl.path),
            }
            return False, None, ranks, None

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_thresh)
        if H is None or inlier_mask is None:
            return False, None, {"ok": False, "reason": "homography failed", "template": str(tmpl.path)}, None

        inlier_mask = inlier_mask.ravel().astype(bool)
        inliers = int(inlier_mask.sum())
        good_n = int(len(good))
        inlier_ratio = float(inliers / max(1, good_n))

        projected = cv2.perspectiveTransform(tmpl.corners, H).reshape(-1, 2)
        projected = _order_quad_xy(projected)

        ranks = {
            "ok": True,
            "good_matches": good_n,
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
            "H_tmpl_to_img": H,
            "template": str(tmpl.path),
        }
        return True, H, ranks, projected

    def rectify(
        self,
        img_bgr: np.ndarray,
        *,
        expand_canvas: bool = True,
        border_value: Tuple[int, int, int] = (0, 0, 0),
    ) -> RectifyResult:
        ok, H_tmpl_to_img, ranks, quad = self.estimate_homography(img_bgr)
        if not ok or H_tmpl_to_img is None or quad is None:
            return RectifyResult(
                ok=False, rectified=None, H_img_to_rect=None,
                projected_ruler_quad=None,
                good_matches=int(ranks.get("good_matches", 0)),
                inliers=int(ranks.get("inliers", 0)),
                inlier_ratio=float(ranks.get("inlier_ratio", 0.0)),
                debug_vis=None
            )

        H_img_to_tmpl = np.linalg.inv(H_tmpl_to_img)

        if expand_canvas:
            rectified, H_img_to_rect, _ = warp_full_image(img_bgr, H_img_to_tmpl, border_value=border_value)
        else:
            th, tw = self.active_template().gray.shape
            rectified = cv2.warpPerspective(img_bgr, H_img_to_tmpl, (tw, th), borderValue=border_value)
            H_img_to_rect = H_img_to_tmpl

        debug_vis = None
        if self.debug:
            debug_vis = img_bgr.copy()
            cv2.polylines(debug_vis, [quad.reshape(-1, 1, 2).astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)

        return RectifyResult(
            ok=True,
            rectified=rectified,
            H_img_to_rect=H_img_to_rect,
            projected_ruler_quad=quad,
            good_matches=int(ranks.get("good_matches", 0)),
            inliers=int(ranks.get("inliers", 0)),
            inlier_ratio=float(ranks.get("inlier_ratio", 0.0)),
            debug_vis=debug_vis
        )
    
    