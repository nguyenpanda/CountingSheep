import numpy as np


def bbox_to_4pts(mask):
    ys, xs = np.where(mask == 255)
    return [
        (xs.min(), ys.min()),
        (xs.max(), ys.min()),
        (xs.max(), ys.max()),
        (xs.min(), ys.max()),
    ]
    

def order_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)
    
    
def color_for_idx(i):
    palette = [
        (0, 255, 0),      # green
        (255, 255, 0),    # yellow
        (255, 0, 255),    # magenta
        (0, 255, 255),    # cyan
        (128, 128, 0),    # olive
        (128, 0, 128),    # purple
        (0, 128, 128),    # teal
        (192, 192, 0),    # dark yellow
        (192, 0, 192),    # dark magenta
        (0, 192, 192),    # dark cyan
        (64, 128, 0),     # moss green
        (128, 64, 128),   # muted purple
        (0, 128, 64),     # dark teal
        (128, 128, 64),   # khaki
        (64, 0, 128),     # deep violet
        (64, 128, 128),   # slate teal
    ]
    return palette[i % len(palette)]
