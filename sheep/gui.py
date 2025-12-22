import time
from .processor import ImageProcessor
from .SIFT import SiftRulerRectifier
from .utils import order_points, color_for_idx
import cv2
import numpy as np

from pathlib import Path
from nguyenpanda.swan import green, blue, yellow, c4

def cyan(text) -> str:
    return c4['c'] + str(text) + c4.reset


def get_screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        root.destroy()
        return int(sw), int(sh)
    except Exception:
        return 1366, 768


def compute_display_scale(img_w, img_h, max_w, max_h):
    """Compute scale to fit image within max dimensions.
    Returns scale > 1 to enlarge small images, < 1 to shrink large images."""
    return float(min(max_w / img_w, max_h / img_h))


def resize_to_fit(img_bgr, max_w, max_h):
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


def auto_increment_path(path: str | Path) -> Path:
    """If path exists, append _1, _2, etc. to create a new unique path."""
    p = Path(path)
    if not p.exists():
        return Path(p)
    
    stem = p.stem
    suffix = p.suffix
    parent = p.parent

    i = 1
    while True:
        new_name = f"{stem}_{i}{suffix}"
        new_path = parent / new_name
        if not new_path.exists():
            return Path(new_path)
        i += 1
        

class GUI:
    
    FILE_NAME_RESULTS_CSV = "results.csv"
    

    def __init__(self, img_paths, 
                templates_path="./template",
                output_path=f"./output/{time.strftime('%Y%m%d_%H%M%S')}",
                csv_mode=False,
                topk=3):
        self.img_paths = img_paths
        self.topk = topk
        assert topk <= 9, f'topk must <= 10'

        self.processor = ImageProcessor(topk=topk)
        self.ruler_rectifier = SiftRulerRectifier(
            templates_path=templates_path,
            min_match_count=10,
            ratio_test=0.7,
            ransac_reproj_thresh=3.0,
            mask_thr=245,
            debug=False,
        )

        self.points = []
        self.img_display = None
        self.use_model = True
        self.current_idx = 0

        # will be set per-image in run()
        self.img = None            # original
        self.img_disp = None       # resized original for display
        self.base = None           # rectified or original
        self.base_disp = None      # resized display version of base
        self.disp_scale = 1.0
        self.disp_scale_orig = 1.0  # scale for original image display
        
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        print(green(f'Output directory: {self.output_path}'))
        self.csv_mode = csv_mode

    # ----------------------------
    # Scale handlers (display <-> base)
    # ----------------------------
    def _to_base(self, x_disp, y_disp):
        """display coords -> base coords"""
        s = self.disp_scale
        return int(round(x_disp / s)), int(round(y_disp / s))

    def _to_disp_pt(self, pt_base):
        """base point -> display point"""
        s = self.disp_scale
        x, y = pt_base
        return int(round(x * s)), int(round(y * s))

    def _to_disp_cnt(self, cnt_base):
        """base contour -> display contour (scaled)"""
        s = self.disp_scale
        return (cnt_base.astype(np.float32) * s).astype(np.int32)

    # ----------------------------
    # Drawing
    # ----------------------------
    def draw_overlay(self, img_disp, pts_base, contours=None, ranks=None, best_rank=None, manual=False):
        overlay = img_disp.copy()

        # scale points for display drawing
        pts_disp = [self._to_disp_pt(p) for p in pts_base]

        if len(pts_disp) == 4:
            cv2.polylines(
                overlay,
                [order_points(np.array(pts_disp)).astype(np.int32)],
                True,
                (0, 0, 255),
                2
            )

        for i, (x, y) in enumerate(pts_disp):
            cv2.circle(overlay, (x, y), 8, (0, 0, 255), -1)
            cv2.putText(
                overlay, str(i + 1), (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 3
            )

        # scale contours for display drawing
        if contours is not None and ranks is not None:
            for r, idx in enumerate(ranks):
                cnt_disp = self._to_disp_cnt(contours[idx])
                color = color_for_idx(r)
                thick = 8 if r == best_rank else 2
                cv2.drawContours(overlay, [cnt_disp], -1, color, thick)

                x, y, w, h = cv2.boundingRect(cnt_disp)
                cv2.putText(
                    overlay, f'{r + 1}', (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
                )

        mode_text = 'MANUAL MODE' if manual else f'MODEL MODE (1-{self.topk} choose, y = pick 1)'
        lines = [
            mode_text,
            'Left click: add point',
            'z: undo   y: confirm   m: manual   b: back   q: quit',
            f'Points: {len(pts_base)} / 4'
        ]

        y0 = 35
        for l in lines:
            cv2.putText(
                overlay, l, (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2
            )
            y0 += 28

        return overlay

    # ----------------------------
    # Mouse
    # ----------------------------
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            xb, yb = self._to_base(x, y)               # display -> base
            self.points.append((xb, yb))               # store in base coords
            self.img_display = self.draw_overlay(self.base_disp, self.points, manual=True)

    # ----------------------------
    # Main loop
    # ----------------------------
    def run(self):

        while 0 <= self.current_idx < len(self.img_paths):
            print(f"\nProcessing image {self.current_idx + 1:>3}/{len(self.img_paths)}: {cyan(self.img_paths[self.current_idx])}")
            self.img = cv2.imread(str(self.img_paths[self.current_idx]))
            if self.img is None:
                print(yellow(f"Failed to read: {self.img_paths[self.current_idx]}"))
                self.current_idx += 1
                continue

            # ----------------------------
            # Resize original image for display
            # ----------------------------
            print('\tPreparing UI...')
            sw, sh = get_screen_size()
            max_w, max_h = int(sw * 0.7), int(sh * 0.7)
            self.img_disp, self.disp_scale_orig = resize_to_fit(self.img, max_w, max_h)

            # ----------------------------
            # Show original image in main window + template selector in second window
            # ----------------------------
            template_confirmed = False
            cv2.namedWindow('Image', cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow('Template Selector', cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow('Template Selector', int(sw / 3.2), 0)
            
            print('\tSelect template and confirm. Keys: n/p: switch, 1-9: pick, y/Enter: confirm, q: quit')
            action = None
            while not template_confirmed:
                # Main window: show original image
                cv2.imshow('Image', self.img_disp)
                
                # Template selector window: show template with overlay
                tmpl = self.ruler_rectifier.active_template()
                vis = cv2.cvtColor(tmpl.gray, cv2.COLOR_GRAY2BGR)
                vis, _ = resize_to_fit(vis, max_w, max_h)
                
                lines = [
                    f"TEMPLATE {self.ruler_rectifier.active_idx + 1}/{self.ruler_rectifier.template_count()}",
                    f"{tmpl.path.name}",
                    "n/->: next   p/<-: prev   1..9: pick",
                    "y or Enter: confirm template   q: quit",
                ]
                y0 = 30
                for l in lines:
                    cv2.putText(vis, l, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                    y0 += 28

                cv2.imshow('Template Selector', vis)
                k = cv2.waitKey(1) & 0xFF

                if k == ord('q'):
                    cv2.destroyAllWindows()
                    return

                if k in (ord('y'), 13):  # 13 = Enter
                    template_confirmed = True
                    cv2.destroyWindow('Image')
                    cv2.destroyWindow('Template Selector')
                    break

                if k in (ord('n'), 83):  # 83 often right arrow in some OpenCV builds
                    self.ruler_rectifier.next_template()

                elif k in (ord('p'), 81):  # 81 often left arrow
                    self.ruler_rectifier.prev_template()

                elif ord('1') <= k <= ord('9'):
                    idx = (k - ord('1'))
                    if idx < self.ruler_rectifier.template_count():
                        self.ruler_rectifier.set_template(idx)
                        
                elif k == ord('s'):
                    action = 'skip'
                    break
                
                elif k == ord('b'):
                    action = 'back'
                    break
                    
            if action == 'skip':
                print(yellow(f'Image skipped by user, path {self.img_paths[self.current_idx]}'))
                self.current_idx += 1
                continue
            
            elif action == 'back':
                print(yellow(f'Going back to previous image'))
                self.current_idx = max(0, self.current_idx - 1)
                continue
                
            # ----------------------------
            # SIFT rectification (base image for detection + UI)
            # ----------------------------
            print('\tPerforming SIFT-based ruler rectification...')
            rect_res = self.ruler_rectifier.rectify(
                self.img,
                expand_canvas=True,  # no cropping
                border_value=(0, 0, 0),
            )
            self.base = rect_res.rectified if rect_res.ok else self.img

            # ----------------------------
            # Resize base image for display
            # ----------------------------
            self.base_disp, self.disp_scale = resize_to_fit(self.base, max_w, max_h)

            # ----------------------------
            # Detect
            # ----------------------------
            print('\tStarting selection UI...')
            self.points = []
            self.use_model = True

            self.points, auto_contours, ranks, best_rank = self.processor.auto_detect(self.base)
            print(f'\tAuto-detected {len(self.points)} points using model')
            self.img_display = self.draw_overlay(
                self.base_disp,
                self.points,
                contours=auto_contours,
                ranks=ranks,
                best_rank=best_rank,
                manual=False
            )
            
            cv2.namedWindow('Select', cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback('Select', self.mouse_callback)

            action = None
            while True:
                cv2.imshow('Select', self.img_display)
                k = cv2.waitKey(1) & 0xFF

                if k == ord('m'):
                    self.use_model = False
                    self.points = []
                    self.img_display = self.draw_overlay(self.base_disp, self.points, manual=True)

                elif k == ord('d'):
                    # Show debug rectification visualization
                    debug_img = self.ruler_rectifier.debug_rectification(self.img)
                    if debug_img is not None:
                        cv2.imshow('Debug Rectification', debug_img)
                        print(green("Press any key to close debug window..."))
                        cv2.waitKey(0)
                        cv2.destroyWindow('Debug Rectification')
                    else:
                        print(yellow("Debug visualization failed (no/bad matches)"))

                elif k == ord('a'):
                    action = 'undo'
                    break

                elif k == ord('z') and self.points and not self.use_model:
                    self.points.pop()
                    self.img_display = self.draw_overlay(self.base_disp, self.points, manual=True)

                elif ord('1') <= k <= ord(str(self.topk)) and self.use_model:
                    idx = k - ord('1')
                    if idx < len(ranks):
                        best_rank = idx
                        self.img_display = self.draw_overlay(
                            self.base_disp,
                            self.points,
                            contours=auto_contours,
                            ranks=ranks,
                            best_rank=best_rank,
                            manual=False
                        )

                elif k == ord('y'):
                    if self.use_model and auto_contours:
                        chosen = auto_contours[ranks[best_rank]]

                    elif (not self.use_model) and len(self.points) == 4:
                        # IMPORTANT: segment using base image because points are in base coords
                        mask = self.processor.segment_spread(self.base, self.points)
                        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cs:
                            print(yellow("No contour found from manual mask"))
                            continue
                        chosen = max(cs, key=cv2.contourArea)

                    else:
                        print(yellow('Need valid selection'))
                        continue

                    # show final on resized display
                    overlay = self.base_disp.copy()
                    cv2.drawContours(overlay, [self._to_disp_cnt(chosen)], -1, (0, 255, 0), 3)
                    cv2.imshow('Final', overlay)

                    while True:
                        kk = cv2.waitKey(0) & 0xFF
                        if kk == ord('y'):
                            action = 'next'
                            
                            # Compute area using calibration factor
                            areas = self.ruler_rectifier.compute_contour_area(chosen)
                            
                            output = (
                                f'Contour of {blue(self.img_paths[self.current_idx])}:\n'
                                f'  Scale: {blue(areas["mm_per_px"])} mm/px\n'
                                f'  Area: {blue(areas["area_px2"])} pixel²\n'
                                f'  Area: {blue(areas["area_mm2"])} mm²\n'
                                # f'  Relative error: {blue( (areas["area_mm2"]- 62500) / 62500 * 100)} %\n' 
                            )
                            print(output)
                            
                            # Save output to csv file compatible format
                            output_file = Path(self.output_path) / GUI.FILE_NAME_RESULTS_CSV
                            output_file = auto_increment_path(output_file) if not self.csv_mode else output_file
                            header_needed = not output_file.exists()
                            csv_header = "image,area_mm2,scale_mm_per_px,area_px2\n"
                            csv_line = f"{self.img_paths[self.current_idx]},{areas['area_mm2']},{areas['mm_per_px']},{areas['area_px2']}\n"
                            
                            with open(output_file, 'a' if self.csv_mode else 'w') as f:
                                if header_needed:
                                    f.write(csv_header)
                                f.write(csv_line)
                            
                            print(green(f'Results saved to {output_file}'))
                            break
                        
                        elif kk == ord('b'):
                            action = 'back'
                            break
                        elif kk == ord('u'):
                            action = 'undo'
                            print(yellow(f'Undoing current selection'))
                            break
                        elif kk == ord('q'):
                            action = 'quit'
                            break
                    break

                elif k == ord('q'):
                    action = 'quit'
                    break
                
                elif k == ord('s'):
                    action = 'skip'
                    break
                
                elif k == ord('b'):
                    action = 'back'
                    break
                        
                elif k == ord('u'):
                    action = 'undo'
                    break

            cv2.destroyAllWindows()

            if action == 'next':
                self.current_idx += 1
            elif action == 'undo':
                print(yellow(f'Undoing current selection'))
                self.current_idx = self.current_idx
            elif action == 'back':
                print(yellow(f'Going back to previous image'))
                self.current_idx = max(0, self.current_idx - 1)
            elif action == 'quit':
                break
            elif action == 'skip':
                print(yellow(f'Image skipped by user, path {self.img_paths[self.current_idx]}'))
                self.current_idx += 1
    
    def _show_template_selector(self):
        """
        Show current template; allow switching before proceeding.

        Keys:
        n / right arrow : next template
        p / left arrow  : previous template
        1..9            : pick template index (1-based) if available
        y / Enter       : confirm & proceed
        q               : quit
        """
        win = "Template"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        while True:
            tmpl = self.ruler_rectifier.active_template()
            # show template as BGR for overlay text
            vis = cv2.cvtColor(tmpl.gray, cv2.COLOR_GRAY2BGR)

            # resize to fit screen-ish (reuse your helpers)
            sw, sh = get_screen_size()
            max_w, max_h = int(sw * 0.7), int(sh * 0.7)
            vis, _ = resize_to_fit(vis, max_w, max_h)

            lines = [
                f"TEMPLATE {self.ruler_rectifier.active_idx + 1}/{self.ruler_rectifier.template_count()}",
                f"{tmpl.path.name}",
                "n/->: next   p/<-: prev   1..9: pick",
                "y or Enter: confirm   q: quit",
            ]
            y0 = 30
            for l in lines:
                cv2.putText(vis, l, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                y0 += 28

            cv2.imshow(win, vis)
            k = cv2.waitKey(0) & 0xFF

            if k == ord('q'):
                cv2.destroyWindow(win)
                return "quit"

            if k in (ord('y'), 13):  # 13 = Enter
                cv2.destroyWindow(win)
                return "ok"

            if k in (ord('n'), 83):  # 83 often right arrow in some OpenCV builds; keep n as main
                self.ruler_rectifier.next_template()

            elif k in (ord('p'), 81):  # 81 often left arrow
                self.ruler_rectifier.prev_template()

            elif ord('1') <= k <= ord('9'):
                idx = (k - ord('1'))
                if idx < self.ruler_rectifier.template_count():
                    self.ruler_rectifier.set_template(idx)
