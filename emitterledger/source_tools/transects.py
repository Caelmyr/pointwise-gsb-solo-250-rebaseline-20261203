"""Distance profiles of the measured detector response."""

import numpy as np

from .spatial import along_line, image_points, sample
from .values import InputError, finite_list, integer, rounded, value_range


def evidence_plane(frame):
    return frame.plane


def _offsets(radius_px):
    if radius_px < 0.1:
        return np.array([0.0])
    count = min(25, 2 * int(np.ceil(radius_px)) + 1)
    return np.linspace(-radius_px, radius_px, count)


def measured_strip(frame, plane, trajectory, half_px, minimum):
    offsets = _offsets(half_px)
    tangents = trajectory.tangents
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    locations = trajectory.pixels[:, None, :] + offsets[None, :, None] * normals[:, None, :]
    values, interpolation = sample(plane, frame.valid, locations, 0.98)
    valid = np.isfinite(values)
    counts = np.count_nonzero(valid, axis=1)
    weights = valid * interpolation
    sums = np.sum(weights, axis=1)
    result = np.divide(
        np.sum(np.where(valid, values, 0) * weights, axis=1), sums,
        out=np.full(len(sums), np.nan), where=sums > 0,
    )
    share = counts / len(offsets)
    return np.where(share >= minimum, result, np.nan), share


def _ranges(selected):
    edges = np.diff(np.pad(selected.astype(np.int8), 1))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def crossing_options(values, minimum_strength, station, evidence_threshold):
    results = []
    finite = np.isfinite(values)
    for j, (a, b) in enumerate(zip(values[:-1], values[1:], strict=True)):
        if not (finite[j] and finite[j + 1]):
            continue
        if (a <= evidence_threshold) == (b <= evidence_threshold):
            continue
        signed = b - a
        if abs(signed) < minimum_strength:
            continue
        relative = (evidence_threshold - a) / signed
        xy = (1 - relative) * station.pixels[j] + relative * station.pixels[j + 1]
        distance = (1 - relative) * station.distances[j] + relative * station.distances[j + 1]
        results.append({
            "offset_mm": rounded(distance, 4), "pixel": finite_list(xy, 3), "rank": len(results) + 1,
            "separation": rounded(abs(signed), 5), "direction": "rising" if signed > 0 else "falling",
            "before": rounded(a, 5), "after": rounded(b, 5),
            "before_index": j, "after_index": j + 1,
        })
    return results


def _suggested(frame):
    height, width = frame.shape
    return [[width * 0.22, height * .14], [width * .70, height * .87]]


def sampled_params(frame, params):
    coordinates = image_points(params.get("points") or _suggested(frame), frame.shape, "Transect points", 2, 32)
    mm = frame.metadata.mm_per_pixel
    spacing = value_range(params.get("spacing_mm", mm), "Station spacing (mm)", 0.002, 700)
    half = value_range(params.get("half_width_mm", .12), "Half-width (mm)", 0, 200)
    coverage = value_range(params.get("minimum_support", .8), "Minimum observed support", .25, 1)
    geom = along_line(coordinates, spacing / mm, mm)
    return coordinates, geom, half / mm, coverage


def transect(frame, params):
    vertices, station, half, required = sampled_params(frame, params)
    cue = evidence_plane(frame)
    values, share = measured_strip(frame, cue, station, half, required)
    limit = value_range(params.get("response_threshold", .50), "Native response threshold", 0, 1)
    minimum = value_range(params.get("min_change", .019), "Minimum crossing contrast", .002, .8)
    transitions = crossing_options(values, minimum, station, limit)
    span = [
        {"start_mm": rounded(station.distances[a], 4), "finish_mm": rounded(station.distances[b - 1], 4)}
        for a,b in _ranges(~np.isfinite(values))
    ]
    boundary = np.zeros(frame.shape, dtype=bool)
    for crossing in transitions:
        x, y = np.rint(crossing["pixel"]).astype(int)
        if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
            boundary[y, x] = True
    return {
        "title": "Cross-boundary profile",
        "annotation": vertices.tolist(),
        "statistics": {
            "length_mm": rounded(station.length, 4), "measured_stations": int(np.isfinite(values).sum()),
            "stations": len(values), "response_crossings": len(transitions), "response_threshold": limit,
        },
        "profile": {
            "offset_mm": finite_list(station.distances, 4), "detector_response": finite_list(values, 5),
            "observed_fraction": finite_list(share, 4), "image_x": finite_list(station.pixels[:, 0], 4),
            "image_y": finite_list(station.pixels[:, 1], 4), "segment": station.segment.tolist(),
        },
        "crossings": transitions, "unmeasured_spans": span,
        "legend": "Adjacent original samples can bracket the transition of the chosen response threshold.",
    }, {"main": np.where(frame.valid, cue, np.nan), "support": frame.valid, "edge": boundary}


def boundary_difference(first, second, params):
    vertices, station, half, required = sampled_params(first, params)
    dx = value_range(params.get("second_shift_x", 0), "Second image shift x", -1000, 1000)
    dy = value_range(params.get("second_shift_y", 0), "Second image shift y", -1000, 1000)
    scale = first.metadata.mm_per_pixel
    if abs(second.metadata.mm_per_pixel / scale - 1) > .02:
        raise InputError("Use images with equivalent native sampling for this distance check.")
    from .spatial import LineSamples
    second_view = LineSamples(station.pixels - [dx, dy], station.tangents, station.distances, station.segment, station.length)
    cue_a, cue_b = evidence_plane(first), evidence_plane(second)
    old, old_share = measured_strip(first, cue_a, station, half, required)
    new, new_share = measured_strip(second, cue_b, second_view, half, required)
    threshold = value_range(params.get("response_threshold", .50), "Native response threshold", 0, 1)
    contrast = value_range(params.get("min_change", .019), "Minimum crossing contrast", .002, .8)
    skips = integer(params.get("minimum_stations", 3), "Minimum paired stations", 2, 3500)
    old_hits = crossing_options(old, contrast, station, threshold)
    new_hits = crossing_options(new, contrast, station, threshold)
    same = np.isfinite(old) & np.isfinite(new)
    keep = same.sum() >= skips and bool(old_hits and new_hits)
    a = old_hits[0]["offset_mm"] if old_hits else None
    b = new_hits[0]["offset_mm"] if new_hits else None
    no_cross = "Either source is missing the requested crossing or sufficient shared transect evidence."
    return {
        "title": "Compare boundary transects", "annotation": vertices.tolist(),
        "statistics": {
            "common_measured_stations": int(same.sum()), "requested_stations": len(same),
            "first_crossing_mm": a, "second_crossing_mm": b,
            "apparent_change_mm": rounded(b-a, 4) if keep else None,
        },
        "profile": {
            "offset_mm": finite_list(station.distances, 4), "reference_detector_response": finite_list(old, 5),
            "second_detector_response": finite_list(new, 5), "reference_support": finite_list(old_share, 4),
            "second_support": finite_list(new_share, 4),
        },
        "first_crossings": old_hits, "second_crossings": new_hits,
        "decision": {"usable": bool(keep), "reason": "The first visible crossings can be compared." if keep else no_cross},
        "legend": "Reported change is the distance between observed detector-response crossings along the selected trace.",
    }, {"main": np.where(first.valid, cue_a, np.nan), "support": first.valid}
