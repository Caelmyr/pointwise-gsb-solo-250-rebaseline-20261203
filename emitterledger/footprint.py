"""Spatial admission of specimen coordinates using actual stationary references."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .detector import bounded_indices, family_number
from .geometry import Box
from .native import InputError, float_value, int_value


OUTSIDE_REQUEST = 0
RAW_UNOBSERVED = 1
CLOCK_UNSUPPORTED = 2
OUTSIDE_MARKS = 3
FAR_FROM_MARK = 4
MISSING_WITNESS = 5
FAILED_WITNESS = 6
QUALIFIED = 7

CATEGORY_LABELS = {
    OUTSIDE_REQUEST: "Outside the requested detector region",
    RAW_UNOBSERVED: "Independent camera support is absent",
    CLOCK_UNSUPPORTED: "No usable reference observation or bracket",
    OUTSIDE_MARKS: "Outside the contributing marks' measured hull",
    FAR_FROM_MARK: "Farther than the allowed distance from a contributing mark",
    MISSING_WITNESS: "Independent position witness is missing",
    FAILED_WITNESS: "Independent position residual exceeds the limit",
    QUALIFIED: "Covered by actual references and an independent position witness",
}


@dataclass(frozen=True)
class Request:
    index: int
    region: Box
    max_gap_from_mark: float
    max_return_error: float
    min_marks: int
    review_frames: tuple[int, ...]

    @classmethod
    def parse(cls, capture, settings):
        index = family_number(capture, settings)
        region = Box.parse(settings.get("reference_roi"), capture.shape)
        gap = float_value(settings.get("furthest_mark_px", 23.), "Maximum distance from a measured mark", .5, 150.)
        error = float_value(settings.get("reference_witness_error_px", .26), "Independent witness limit", .025, 6.)
        minimum = int_value(settings.get("minimum_reference_marks", 3), "Minimum number of contributing marks", 3, 35)
        reviews = bounded_indices(capture, settings)
        return cls(index, region, gap, error, minimum, tuple(sorted(set(reviews) | {index})))

    def public(self):
        return {"reviewed_frame_index": self.index, "detector_box_ltrb": self.region.as_list(),
                "maximum_specimen_distance_px": self.max_gap_from_mark,
                "independent_witness_limit_px": self.max_return_error,
                "minimum_mark_count": self.min_marks}


@dataclass(frozen=True)
class MarkDomain:
    frame: object
    sites: np.ndarray
    boundary: np.ndarray
    inequalities: np.ndarray
    tree: cKDTree

    @classmethod
    def measured(cls, frame, minimum):
        if len(frame.good) < minimum:
            return None
        sites = np.asarray([mark.nominal for mark in frame.good])
        try:
            hull = ConvexHull(sites)
        except QhullError:
            return None
        return cls(frame, sites, sites[hull.vertices], hull.equations, cKDTree(sites))

    def contains(self, points):
        bounds = points @ self.inequalities[:, :2].T + self.inequalities[:, -1]
        inside = np.all(bounds <= 1e-8, axis=1)
        return inside

    def nearest(self, points):
        distance, identifiers = self.tree.query(points)
        return distance, identifiers

    def witness_errors(self, request):
        checks = []
        for witness in self.frame.checked:
            error = witness.get("native_return_error_px")
            position = [witness.get("reference_column"), witness.get("reference_row")]
            in_domain = False
            nearest = None
            if error is not None:
                nearest = float(self.nearest(np.asarray([position]))[0][0])
                in_domain = bool(self.contains(np.asarray([position]))[0] and nearest <= request.max_gap_from_mark)
            checks.append(witness | {"inside_interpolation_domain": in_domain,
                                      "nearest_contributing_mark_px": nearest,
                                      "passes_requested_error": bool(error is not None and error <= request.max_return_error)})
        return checks

    def public(self, request):
        vertices = self.boundary.tolist()
        weights = [(row.shift[0]**2+row.shift[1]**2)**.5 for row in self.frame.good]
        numbered = [{"original_marker": mark.index, "calibration_xy_px": list(mark.nominal),
                     "observed_native_xy_px": list(mark.observed), "position_precision_px": mark.fit_precision}
                    for mark in self.frame.good]
        return {"fiducial_original_index": self.frame.number, "fiducial_frame_id": self.frame.frame_id,
                "exposure_mid_s": self.frame.time, "measured_contributor_count": len(numbered),
                "contributing_marks": numbered, "convex_boundary_px": vertices,
                "training_rms_px": self.frame.rms, "max_recorded_displacement_px": float(max(weights)),
                "independent_witnesses": self.witness_errors(request)}


@dataclass(frozen=True)
class DomainReview:
    categories: np.ndarray
    distances: np.ndarray
    qualified: np.ndarray
    source: np.ndarray
    temporal: np.ndarray
    information: dict


def _witness_status(domains, request):
    if not domains:
        return MISSING_WITNESS
    witnesses = [domain.witness_errors(request) for domain in domains]
    relevant = [[row for row in group if row["inside_interpolation_domain"]] for group in witnesses]
    if any(not group for group in relevant):
        return MISSING_WITNESS
    if any(not row["passes_requested_error"] for group in relevant for row in group):
        return FAILED_WITNESS
    return QUALIFIED


def _field(domains, points):
    nearest = []
    inside = np.ones(len(points), dtype=bool)
    for domain in domains:
        distance, _ = domain.nearest(points)
        nearest.append(distance)
        inside &= domain.contains(points)
    # A point at an interpolated time must be in reach of both actual exposures.
    distances = np.max(nearest, axis=0)
    return inside, distances


def _areas(categories, capture, transform, request):
    selected = categories[request.region.slices()]
    values = {CATEGORY_LABELS[code]: int(np.count_nonzero(selected == code)) for code in CATEGORY_LABELS
              if code != OUTSIDE_REQUEST}
    geometry = int(np.count_nonzero(np.isin(selected, (MISSING_WITNESS, FAILED_WITNESS, QUALIFIED))))
    admitted = int(np.count_nonzero(selected == QUALIFIED))
    native_unit = (capture.pitch or 1.)**2
    effective_unit = native_unit / abs(float(np.linalg.det(transform.linear))) if transform is not None else None
    return {"supported_pixels_by_status": values, "geometric_candidate_pixels": geometry,
            "qualified_pixels": admitted, "requested_native_pixels": int(selected.size),
            "qualified_native_fraction": admitted / selected.size,
            "specimen_area_per_native_sample": effective_unit,
            "qualified_specimen_area": effective_unit * admitted if effective_unit is not None else None,
            "specimen_area_units": "nm²" if capture.pitch else "specimen px²"}


def _span_report(capture, index, contributors, transform):
    return {"camera_original": capture.clock("camera", index),
            "actual_reference_counters": [row.frame_id for row in contributors],
            "actual_reference_times_s": [row.time for row in contributors],
            "reference_interval_s": contributors[-1].time-contributors[0].time if contributors else None,
            "matrix_source": transform.mode if transform is not None else "no reference",
            "time_brackets_have_independent_exposures": len(contributors) == 2}


def _timeline(records, selected_size):
    frames = [row["camera_original"]["index"] for row in records]
    established = np.asarray([row["geometric_candidate_pixels"] / selected_size for row in records])
    accepted = np.asarray([row["qualified_native_fraction"] for row in records])
    original_time = [row["camera_original"]["exposure_mid_s"] for row in records]
    # Omitted intervals break a run even when both surrounding sampled frames qualify.
    period = []
    current = []
    for index, frame in enumerate(frames):
        if accepted[index] <= 0 or (current and frame > frames[current[-1]] + 1):
            if current:
                period.append(tuple(current))
                current = []
        if accepted[index] > 0:
            current.append(index)
    if current:
        period.append(tuple(current))
    spans = [{"first_camera_index": frames[group[0]], "last_camera_index": frames[group[-1]],
              "first_actual_centre_s": original_time[group[0]], "last_actual_centre_s": original_time[group[-1]],
              "positively_read_exposures": len(group),
              "smallest_spatial_fraction": float(min(accepted[i] for i in group))}
             for group in period]
    series = {"camera_indices": frames, "actual_centres_s": original_time, "geometric_fraction": established.tolist(),
              "qualified_fraction": accepted.tolist(), "continuous_qualified_frame_runs": spans}
    return np.vstack((established, accepted)), series


def _evaluate(capture, history, request, index, cache):
    native = capture.support("camera")[index]
    categories = np.full(capture.shape, OUTSIDE_REQUEST, dtype=np.uint8)
    distances = np.full(capture.shape, np.nan)
    roi = request.region.slices()
    view = categories[roi]
    raw_valid = native[roi]
    view[:] = np.where(raw_valid, CLOCK_UNSUPPORTED, RAW_UNOBSERVED)
    contributors = history.reference_span(index)
    transform = history.status(index)
    report = _span_report(capture, index, contributors, transform)
    if transform is None:
        return categories, distances, report | _areas(categories, capture, None, request)
    for row in contributors:
        if row.number not in cache:
            cache[row.number] = MarkDomain.measured(row, request.min_marks)
    domains = [cache[row.number] for row in contributors]
    if any(domain is None for domain in domains):
        return categories, distances, (report | _areas(categories, capture, transform, request)
                                       | {"reference_flag": "A bracket has too few non-collinear marker observations."})
    y, x = np.indices(view.shape)
    location = np.column_stack((x.ravel() + request.region.left, y.ravel() + request.region.top))
    nominal = transform.correction(location)
    interior, distances_here = _field(domains, nominal)
    inside = interior.reshape(view.shape)
    reach = distances_here.reshape(view.shape)
    distances[roi] = np.where(raw_valid, reach, np.nan)
    view[raw_valid] = OUTSIDE_MARKS
    view[raw_valid & inside] = FAR_FROM_MARK
    acceptable = raw_valid & inside & (reach <= request.max_gap_from_mark)
    admitted = _witness_status(domains, request)
    view[acceptable] = admitted
    return categories, distances, (report | _areas(categories, capture, transform, request)
                                   | {"reference_flag": CATEGORY_LABELS[admitted],
                                      "physical_reference_brackets": [domain.public(request) for domain in domains]})


def coverage(capture, history, settings):
    request = Request.parse(capture, settings)
    cache = {}
    counts = []
    result = None
    for index in request.review_frames:
        categories, distances, receipt = _evaluate(capture, history, request, index, cache)
        counts.append({k: receipt[k] for k in ("camera_original", "actual_reference_counters",
                                               "geometric_candidate_pixels", "qualified_pixels",
                                               "qualified_native_fraction", "qualified_specimen_area")})
        if index == request.index:
            result = (categories.copy(), distances.copy(), receipt)

    categories, distances, receipt = result
    image, support = capture.frame(request.index)
    qualified = np.where(categories == QUALIFIED, image.astype(float), np.nan)
    source = np.where(support, image, np.nan)
    total = sum(item["qualified_pixels"] > 0 for item in counts)
    rejected = sum(item["geometric_candidate_pixels"] > 0 and not item["qualified_pixels"] for item in counts)
    temporal, sequence = _timeline(counts, request.region.pixel_count)
    summary = request.public() | receipt | {
        "sequence_spatial_receipts": counts,
        "spatial_fraction_history": sequence,
        "sequence_frames_with_any_qualified_support": total,
        "sequence_frames_where_geometry_lacked_independent_adoption": rejected,
        "category_codes": {str(code): label for code, label in CATEGORY_LABELS.items()},
        "admission_definition": "The geometric footprint is bounded by actual original marker positions. An independent check within that footprint is required per time endpoint.",
    }
    return DomainReview(categories, distances, qualified, source, temporal, summary)
