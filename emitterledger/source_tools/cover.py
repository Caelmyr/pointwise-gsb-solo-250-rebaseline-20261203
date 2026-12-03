"""Shared spatial coverage tools for independent original masks."""

import numpy as np
from scipy.ndimage import binary_erosion, label

from .spatial import distance_to_invalid, read_polygon
from .values import rounded, value_range


def area_mm2(pixels, scale):
    return pixels * (scale) ** 2



def share(part, full):
    return rounded(part / full, 5) if full else None



def summaries(labels, value, scale, minimum=1, maximum=25):
    mask = np.isfinite(value)
    entries = []
    counts = np.bincount(np.asarray(labels).ravel())
    yy, xx = np.indices(labels.shape)
    for i in np.argsort(-counts, kind="stable"):
        if len(entries) == maximum:
            break
        if i == 0 or counts[i] < minimum:
            continue
        present = labels == i
        y, x = yy[present], xx[present]
        points = value[present & mask]
        entries.append(
            {
                "patch": int(i), "samples": int(counts[i]), "area_mm2": rounded(area_mm2(counts[i], scale), 5),
                "centre": [rounded(x.mean()), rounded(y.mean())],
                "field_median": rounded(np.median(points)) if len(points) else None,
                "bounds": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            }
        )
    return entries



def survey_gap(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    covered = frame.valid & selected
    missing = selected & ~frame.valid
    pick = value_range(params.get("reliable_margin_mm", 1.0), "Required measured edge distance (mm)", 0, 1000)
    scale = frame.metadata.mm_per_pixel
    distance = np.where(covered, distance_to_invalid(covered, scale), np.nan)
    core = covered & (distance >= pick)
    labelled, count = label(missing)
    holes = summaries(labelled, np.zeros(frame.shape), scale, minimum=3)
    periphery = selected & ~binary_erosion(selected)
    return {
        "title": "Original coverage gaps",
        "annotation": outline.tolist(),
        "statistics": {
            "selected_pixels": int(selected.sum()), "unmeasured_pixels": int(missing.sum()),
            "missing_regions": int(count), "missing_mm2": rounded(area_mm2(missing.sum(), scale), 4),
            "reliable_interior_pixels": int(core.sum()), "missing_boundary_pixels": int(np.count_nonzero(periphery & missing)),
        },
        "gaps": holes,
        "legend": "Distance in millimetres to the nearest unmeasured or out-of-area pixel centre.",
    }, {"main": distance, "support": covered, "gaps": missing, "selection": core}
