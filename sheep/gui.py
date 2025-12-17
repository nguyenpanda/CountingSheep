from .processor import ImageProcessor
from .utils import order_points, color_for_idx

import cv2
import numpy as np

from nguyenpanda.swan import green, blue, yellow

class GUI:

    def __init__(self, img_paths, topk=3):
        self.img_paths = img_paths
        self.topk = topk
        assert topk <= 9, f'topk must <= 10'
        self.processor = ImageProcessor(topk=topk)
        self.points = []
        self.img_display = None
        self.use_model = True
        self.current_idx = 0

    def draw_overlay(self, img, pts, contours=None, ranks=None, best_rank=None, manual=False):
        overlay = img.copy()

        if len(pts) == 4:
            cv2.polylines(overlay, [order_points(pts).astype(np.int32)], True, (0, 0, 255), 2)

        for i, (x, y) in enumerate(pts):
            cv2.circle(overlay, (x, y), 8, (0, 0, 255), -1)
            cv2.putText(overlay, str(i + 1), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 3)

        if contours and ranks:
            for r, idx in enumerate(ranks):
                cnt = contours[idx]
                color = color_for_idx(r)
                thick = 8 if r == best_rank else 2
                cv2.drawContours(overlay, [cnt], -1, color, thick)
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.putText(overlay, f'{r+1}', (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        mode_text = 'MANUAL MODE' if manual else f'MODEL MODE (1-{self.topk} choose, y = pick 1)'
        lines = [
            mode_text,
            'Left click: add point',
            'z: undo   y: confirm   m: manual   b: back   q: quit',
            f'Points: {len(pts)} / 4'
        ]

        y0 = 35
        for l in lines:
            cv2.putText(overlay, l, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2)
            y0 += 28

        return overlay

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x, y))
            self.img_display = self.draw_overlay(self.img, self.points, manual=True)

    def run(self):
        while 0 <= self.current_idx < len(self.img_paths):
            self.img = cv2.imread(str(self.img_paths[self.current_idx]))
            self.points = []
            self.use_model = True

            self.points, auto_contours, ranks, best_rank = self.processor.auto_detect(self.img)

            self.img_display = self.draw_overlay(self.img, self.points, contours=auto_contours,
                                                 ranks=ranks, best_rank=best_rank, manual=False)

            cv2.namedWindow('Select')
            cv2.setMouseCallback('Select', self.mouse_callback)

            action = None

            while True:
                cv2.imshow('Select', self.img_display)
                k = cv2.waitKey(1) & 0xFF

                if k == ord('m'):
                    self.use_model = False
                    self.points = []
                    self.img_display = self.draw_overlay(self.img, self.points, manual=True)
                elif k == ord('a'):
                    action = 'undo'
                    break
                elif k == ord('z') and self.points and not self.use_model:
                    self.points.pop()
                    self.img_display = self.draw_overlay(self.img, self.points, manual=True)
                elif ord('1') <= k <= ord(str(self.topk)) and self.use_model:
                    idx = k - ord('1')
                    if idx < len(ranks):
                        best_rank = idx
                        self.img_display = self.draw_overlay(self.img, self.points,
                                                             contours=auto_contours,
                                                             ranks=ranks, best_rank=best_rank)
                elif k == ord('y'):
                    if self.use_model and auto_contours:
                        chosen = auto_contours[ranks[best_rank]]
                    elif not self.use_model and len(self.points) == 4:
                        mask = self.processor.segment_spread(self.img, self.points)
                        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        chosen = max(cs, key=cv2.contourArea)
                    else:
                        print(yellow('Need valid selection'))
                        continue

                    overlay = self.img.copy()
                    cv2.drawContours(overlay, [chosen], -1, (0, 255, 0), 3)
                    cv2.imshow('Final', overlay)

                    while True:
                        kk = cv2.waitKey(0) & 0xFF
                        if kk == ord('y'):
                            action = 'next'
                            print(f'Contour area of {blue(self.img_paths[self.current_idx])} = {blue(cv2.contourArea(chosen))} pixel')
                            break
                        elif kk == ord('b'):
                            action = 'back'
                            break
                        elif kk == ord('u'):
                            action = 'undo'
                            break
                        elif kk == ord('q'):
                            action = 'quit'
                            break
                    break
                elif k == ord('q'):
                    action = 'quit'
                    break

            cv2.destroyAllWindows()

            if action == 'next':
                self.current_idx += 1
            if action == 'undo':
                self.current_idx = self.current_idx
            elif action == 'back':
                self.current_idx = max(0, self.current_idx - 1)
            elif action == 'quit':
                break
