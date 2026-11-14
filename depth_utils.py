"""Distance estimate for a box in colour-aligned D455 depth.

object_distance_m() is copied unchanged from
~/aidyn/Astro_dog/vision/object_depth.py (uncommitted there, copied 2026-11-13).
Keep it in sync by hand if the original changes.
"""
import numpy as np


def object_distance_m(depth, box, scale):
    """Median valid depth in the central 40% of a box; None if unreliable.

    The center avoids much of the background near box edges, but can still
    include background through gaps or a thin/partly occluded object.
    """
    if depth is None or depth.ndim != 2 or scale is None or scale <= 0:
        return None
    height, width = depth.shape
    x1, y1, x2, y2 = box
    x1, x2 = max(0, min(width, int(x1))), max(0, min(width, int(x2)))
    y1, y2 = max(0, min(height, int(y1))), max(0, min(height, int(y2)))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    margin_x, margin_y = int((x2 - x1) * 0.3), int((y2 - y1) * 0.3)
    patch = depth[y1 + margin_y:y2 - margin_y, x1 + margin_x:x2 - margin_x]
    if patch.size < 20:
        return None
    metres = patch.astype(np.float32) * scale
    valid = metres[(metres >= 0.15) & (metres <= 8.0) & np.isfinite(metres)]
    if valid.size < 20 or valid.size < patch.size * 0.25:
        return None
    return float(np.median(valid))
