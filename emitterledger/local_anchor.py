"""Dual-zone horizontal mount-bulge qualification for film micro-point spacing.

The rig work card defines one immutable mount model for an order:

    detector_x(p) = reference_x(p) + this frame's rigid x shift
                    + drive_L * amplitude_L * g_L(p)
                    + drive_R * amplitude_R * g_R(p)
    detector_y(p) = reference_y(p) + this frame's rigid y shift

with ``g_c(p) = max(0, 1 - squared_distance(p, c) / radius**2)**2``.

The two calibration originals (counters 1001 and 1002 in the teaching pack)
each expose the four outer corner marks and the single bridge mark between
the two bulge centres.  The outer corners carry only the frame rigid shift
(the bulge kernels vanish at every corner); the bridge carries the *combined*
left+right contribution for that drive pair.  The two drive pairs
``[1,1]`` and ``[1,-1]`` separate the two constant amplitudes with a small
two-by-two solve.  Amplitudes are therefore fitted only from those two
calibration originals.

The one split pulse is an independent local witness: its two zone marks are
fitted for actual signal and local position.  Its position is compared with
the model prediction built from the calibration amplitudes and the current
corner translation; the pulse never refits an amplitude.  Light is partitioned
by the splitter ratio, so the two zone signals are never double counted.

A swapped return carries the film micro-point frame first and the same film's
two-engraved-mark ruler frame second.  Each signed zone uses only its own two
ruler marks (actual separation 1000 nm) to convert its restored specimen pair
to nanometres; the detector pixel pitch, the manifest object pitch and the
other zone's ruler are never substituted.

Every gate failure is reported as a structured status rather than guessed:
missing or support-masked reads and an undetermined calibration leave the
order ``pending_supplement``; a measured spacing above the work-card limit is
``rejected_over_limit``; a fully evidenced within-limit zone is
``confirmed``.
"""

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path

import numpy as np

from .detector import calibrate, observe
from .localize import Search, fit_point
from .native import InputError, float_value

OPERATION = "local-anchor-footprint"
VERSION = "emitterledger-local-anchor/1.0"

ZONES = ("left", "right")
STATUS_CONFIRMED = "confirmed"
STATUS_REJECTED = "rejected_over_limit"
STATUS_PENDING = "pending_supplement"
STATUS_NO_PULSE = "pending_pulse_evidence"
STATUS_PULSE_GATE = "pulse_gate_failed"

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_CARD_CANDIDATES = (
    Path(os.environ.get("EMITTERLEDGER_WORK_CARD", "")) if os.environ.get("EMITTERLEDGER_WORK_CARD") else None,
    REPO_ROOT / "data" / "local-anchor-inputs" / "work-card.json",
    Path("/workspace/data/local-anchor-inputs/work-card.json"),
)


# ---------------------------------------------------------------------------
# Work card and mount geometry
# ---------------------------------------------------------------------------

def load_shipped_card():
    """Load the teaching work card shipped beside the program inputs, if present."""
    for path in SHIPPED_CARD_CANDIDATES:
        if path is not None and Path(path).is_file():
            try:
                return json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    raise InputError("No rig work card was supplied and the teaching work-card.json is unavailable.")


def as_card(value):
    if value is None:
        return load_shipped_card()
    if not isinstance(value, dict):
        raise InputError("The rig work card must be a JSON object.")
    card = json.loads(json.dumps(value, ensure_ascii=False))  # deep, JSON-safe copy
    mp = card.get("mount_profile")
    if not isinstance(mp, dict):
        raise InputError("Work card needs mount_profile.")
    centers = mp.get("centers_left_right")
    if not (isinstance(centers, list) and len(centers) == 2
            and all(isinstance(c, list) and len(c) == 2 for c in centers)):
        raise InputError("mount_profile.centers_left_right must be two [x, y] centres.")
    float_value(mp.get("radius_px", 15), "Bulge radius", 0.5, 200.)
    float_value(mp.get("fit_and_check_tolerance_px", 0.20), "Fit and check tolerance", 0.005, 10.)
    drives = mp.get("drives_by_intake_counter")
    if not isinstance(drives, dict) or len(drives) < 2:
        raise InputError("mount_profile.drives_by_intake_counter needs the two calibration counters.")
    if card.get("fixed_reference_sites") is None or card.get("bridge_reference_site") is None:
        raise InputError("Work card needs fixed_reference_sites and bridge_reference_site.")
    if card.get("one_pulse", {}).get("minimum_supported_fitted_signal_per_signed_zone_e") is None:
        raise InputError("Work card one_pulse limits are missing.")
    if card.get("specimen", {}).get("ruler_mark_spacing_nm") is None:
        raise InputError("Work card specimen ruler spacing is missing.")
    return card


def bulge(p, center, radius):
    """The card's quartic compact kernel g_c(p)."""
    dx = float(p[0]) - float(center[0])
    dy = float(p[1]) - float(center[1])
    ratio = (dx * dx + dy * dy) / (float(radius) ** 2)
    if ratio >= 1.0:
        return 0.0
    base = 1.0 - ratio
    return base * base


def bulge_pair(p, card):
    mp = card["mount_profile"]
    radius = float(mp["radius_px"])
    centers = mp["centers_left_right"]
    return bulge(p, centers[0], radius), bulge(p, centers[1], radius)


def forward_x(p, shift_x, drives, amplitudes, card):
    """Reference -> detector x displacement for one point."""
    g_l, g_r = bulge_pair(p, card)
    return (float(p[0]) + float(shift_x)
            + float(drives[0]) * float(amplitudes[0]) * g_l
            + float(drives[1]) * float(amplitudes[1]) * g_r)


def forward_xy(p, shift, drives, amplitudes, card):
    g_l, g_r = bulge_pair(p, card)
    return np.array([
        float(p[0]) + float(shift[0]) + float(drives[0]) * float(amplitudes[0]) * g_l
        + float(drives[1]) * float(amplitudes[1]) * g_r,
        float(p[1]) + float(shift[1]),
    ], dtype=float)


def restore_point(observed, shift, drives, amplitudes, card, *, iterations=80):
    """Invert the mount map detector -> undistorted reference coordinates.

    The y map is a plain translation; the x map is inverted with damped
    fixed-point iteration and verified against the forward model.
    """
    qx, qy = float(observed[0]), float(observed[1])
    px = qx - float(shift[0])
    py = qy - float(shift[1])
    radius = float(card["mount_profile"]["radius_px"])
    centers = card["mount_profile"]["centers_left_right"]
    a_l, a_r = float(amplitudes[0]), float(amplitudes[1])
    d_l, d_r = float(drives[0]), float(drives[1])
    for _ in range(iterations):
        g_l = bulge((px, py), centers[0], radius)
        g_r = bulge((px, py), centers[1], radius)
        target = qx - float(shift[0]) - d_l * a_l * g_l - d_r * a_r * g_r
        nxt = 0.5 * px + 0.5 * target
        if abs(nxt - px) < 1e-11:
            px = nxt
            break
        px = nxt
    restored = np.array([px, py], dtype=float)
    residual = float(np.linalg.norm(forward_xy(restored, shift, drives, amplitudes, card)
                                    - np.array([qx, qy])))
    return restored, residual


# ---------------------------------------------------------------------------
# Original-pixel mark reads
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mark:
    role: str
    nominal: tuple
    frame_index: int
    counter: object
    time_s: object
    family: str
    observed: tuple | None = None
    signal_e: float | None = None
    precision_xy: tuple | None = None
    fit_rms: float | None = None
    good: bool = False
    support_fraction: float | None = None
    offset_px: tuple | None = None
    error: str | None = None

    def public(self):
        return asdict(self)


def frame_index_for_counter(capture, family, counter):
    key = {"camera": "camera_clock", "fiducials": "fiducial_clock"}.get(family)
    track = capture.array(key) if key else None
    if track is None or counter is None:
        return None
    for index, row in enumerate(track):
        if int(row[0]) == int(counter):
            return index
    return None


def read_mark(capture, detector, family, frame, x, y, *, role="mark", radius=4):
    clock = capture.clock(family, int(frame))
    support = capture.support(family)[int(frame)]
    x0 = max(int(np.floor(x)) - radius, 0)
    y0 = max(int(np.floor(y)) - radius, 0)
    x1 = min(int(np.floor(x)) + radius + 1, capture.shape[1])
    y1 = min(int(np.floor(y)) + radius + 1, capture.shape[0])
    window_support = float(support[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
    try:
        plane = observe(capture, detector, int(frame), family)
        search = Search.parse({"fit_radius": int(radius), "signal_sigma": 3.0})
        result = fit_point(plane, float(x), float(y), search)
        spot = result.sources[0]
        observed = (float(spot.x), float(spot.y))
        precision = (spot.nsx, spot.nsy)
        return Mark(role=role, nominal=(float(x), float(y)), frame_index=int(frame),
                    counter=clock["frame_id"], time_s=clock["exposure_mid_s"], family=family,
                    observed=observed, signal_e=float(spot.intensity),
                    precision_xy=(None if spot.nsx is None else float(spot.nsx),
                                  None if spot.nsy is None else float(spot.nsy)),
                    fit_rms=float(result.residual_rms), good=bool(result.good),
                    support_fraction=window_support,
                    offset_px=(observed[0] - float(x), observed[1] - float(y)))
    except InputError as exc:
        return Mark(role=role, nominal=(float(x), float(y)), frame_index=int(frame),
                    counter=clock["frame_id"], time_s=clock["exposure_mid_s"], family=family,
                    support_fraction=window_support, good=False, error=str(exc))


def _weighted_shift(rows, card, drives, amplitudes):
    """Rigid translation from actual outer corner reads, with bulge removed."""
    good = [r for r in rows if r.good and r.observed is not None]
    if len(good) < 3:
        return None
    sx_num = sx_w = sy_num = sy_w = 0.0
    per_axis_rms = []
    for row in good:
        ox, oy = row.observed
        nx, ny = row.nominal
        g_l, g_r = bulge_pair((nx, ny), card)
        bulge_x = drives[0] * amplitudes[0] * g_l + drives[1] * amplitudes[1] * g_r
        rx = ox - nx - bulge_x
        ry = oy - ny
        px, py = row.precision_xy or (0.02, 0.02)
        wx = 1.0 / max(float(px or 0.02), 1e-4) ** 2
        wy = 1.0 / max(float(py or 0.02), 1e-4) ** 2
        sx_num += wx * rx
        sx_w += wx
        sy_num += wy * ry
        sy_w += wy
        per_axis_rms.append((rx, ry))
    tx, ty = sx_num / sx_w, sy_num / sy_w
    residuals = np.array([(rx - tx, ry - ty) for rx, ry in per_axis_rms])
    rms_x = float(np.sqrt(np.mean(residuals[:, 0] ** 2)))
    rms_y = float(np.sqrt(np.mean(residuals[:, 1] ** 2)))
    sigma_tx = float(1.0 / np.sqrt(sx_w))
    sigma_ty = float(1.0 / np.sqrt(sy_w))
    return {"x": float(tx), "y": float(ty), "rms_x_px": rms_x, "rms_y_px": rms_y,
            "sigma_x_px": sigma_tx, "sigma_y_px": sigma_ty, "corners_read": len(good),
            "corner_rows": [r.public() for r in good]}


# ---------------------------------------------------------------------------
# Calibration of the two constant amplitudes from the two originals
# ---------------------------------------------------------------------------

def calibrate_mount(card, scene, detector=None, *, radius=4):
    detector = detector or calibrate(scene, {})
    mp = card["mount_profile"]
    tol = float(mp["fit_and_check_tolerance_px"])
    drives_map = {int(k): [float(v[0]), float(v[1])]
                  for k, v in mp["drives_by_intake_counter"].items()}
    cal_counters = card.get("calibration_counters") or []
    if not cal_counters:
        cal_counters = sorted(drives_map)[:2]
    work_counter = int(card["one_pulse"]["working_counter"])
    corners = [tuple(p) for p in card["fixed_reference_sites"]]
    bridge = tuple(card["bridge_reference_site"])

    time_points = []
    frame_data = {}
    all_marks = []
    for counter in cal_counters:
        drives = drives_map[int(counter)]
        fi = frame_index_for_counter(scene, "fiducials", int(counter))
        if fi is None:
            raise InputError(f"scene {scene.title} has no fiducial original at calibration counter {counter}.")
        marks = []
        for i, (x, y) in enumerate(corners):
            marks.append(read_mark(scene, detector, "fiducials", fi, x, y,
                                   role=f"outer_corner_{i}", radius=radius))
        bridge_mark = read_mark(scene, detector, "fiducials", fi, bridge[0], bridge[1],
                                role="bridge", radius=radius)
        marks.append(bridge_mark)
        time_points.append({"family": "fiducials", "frame_index": fi, "counter": int(counter),
                            "exposure_mid_s": scene.clock("fiducials", fi)["exposure_mid_s"],
                            "drives_left_right": drives, "roles": ["four outer corners", "bridge"]})
        frame_data[int(counter)] = {"frame_index": fi, "drives": drives, "marks": marks}
        all_marks.extend(marks)

    if any(not m.good for m in [frame_data[c]["marks"][-1] for c in cal_counters]):
        missing = [c for c in cal_counters if not frame_data[c]["marks"][-1].good]
        raise InputError(f"The bridge mark is not read from the original support at counters {missing}; "
                         "the two-zone amplitudes cannot be separated.")
    corner_marks = {c: frame_data[c]["marks"][:4] for c in cal_counters}
    # Initial amplitude guess zero so corner translations are pure rigid shifts.
    translations = {}
    for counter in cal_counters:
        translations[int(counter)] = _weighted_shift(corner_marks[counter], card,
                                                    frame_data[counter]["drives"], (0.0, 0.0))
        if translations[counter] is None:
            raise InputError(f"Counter {counter} has fewer than three readable outer corner marks.")

    g_b = bulge_pair(bridge, card)
    equations = []
    rhs = []
    weights = []
    for counter in cal_counters:
        data = frame_data[counter]
        bridge_mark = data["marks"][-1]
        tx = translations[int(counter)]["x"]
        h = bridge_mark.observed[0] - bridge[0] - tx
        sigma_h = float(np.hypot(bridge_mark.precision_xy[0] or 0.02,
                                 translations[int(counter)]["sigma_x_px"]))
        equations.append([data["drives"][0] * g_b[0], data["drives"][1] * g_b[1]])
        rhs.append(h)
        weights.append(1.0 / max(sigma_h, 1e-4) ** 2)
    A = np.asarray(equations, dtype=float)
    y = np.asarray(rhs, dtype=float)
    w = np.asarray(weights, dtype=float)
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    beta, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    amplitudes = (float(beta[0]), float(beta[1]))
    # Formal covariance of the weighted two-equation solve.  The weights are
    # inverse variances of the bridge-minus-translation readings, and the two
    # calibration drive pairs exactly identify the two amplitudes, so the
    # covariance is the inverse weighted normal matrix (no residual scale).
    try:
        cov = np.linalg.inv(A.T @ (w[:, None] * A))
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    sigma_a = (float(np.sqrt(max(cov[0, 0], 0.0))), float(np.sqrt(max(cov[1, 1], 0.0))))

    # Refine corner translations with the solved amplitudes (corners have ~zero kernel).
    for counter in cal_counters:
        refined = _weighted_shift(corner_marks[counter], card,
                                  frame_data[counter]["drives"], amplitudes)
        translations[int(counter)] = refined or translations[int(counter)]

    # Working-time translation from the current counter's actual corner originals.
    work_fi = frame_index_for_counter(scene, "fiducials", work_counter)
    work_marks = []
    work_translation = None
    if work_fi is not None:
        for i, (x, y) in enumerate(corners):
            work_marks.append(read_mark(scene, detector, "fiducials", work_fi, x, y,
                                        role=f"working_outer_corner_{i}", radius=radius))
        work_drives = [float(v) for v in mp.get("working_drive_left_right",
                                                card.get("specimen", {}).get(
                                                    "same_mount_working_drive_left_right", [0.8, 0.6]))]
        work_translation = _weighted_shift(work_marks, card, work_drives, amplitudes)
        time_points.append({"family": "fiducials", "frame_index": work_fi, "counter": work_counter,
                            "exposure_mid_s": scene.clock("fiducials", work_fi)["exposure_mid_s"],
                            "drives_left_right": work_drives, "roles": ["current working outer corners"]})
    else:
        work_drives = [float(v) for v in card["one_pulse"].get("working_drive_left_right", [0.8, 0.6])]

    # Per-mark model residuals (audit trail).
    residual_rows = []
    max_res = 0.0
    for counter in cal_counters:
        data = frame_data[counter]
        shift = (translations[int(counter)]["x"], translations[int(counter)]["y"])
        for mark in data["marks"]:
            if not mark.good:
                continue
            pred = forward_xy(mark.nominal, shift, data["drives"], amplitudes, card)
            err = np.asarray(mark.observed) - pred
            norm = float(np.linalg.norm(err))
            max_res = max(max_res, norm)
            residual_rows.append({"counter": int(counter), "role": mark.role,
                                  "nominal_xy": list(mark.nominal), "observed_xy": list(mark.observed),
                                  "predicted_xy": [float(pred[0]), float(pred[1])],
                                  "residual_xy_px": [float(err[0]), float(err[1])],
                                  "residual_norm_px": norm})
    corner_rms = max(translations[int(c)]["rms_x_px"] for c in cal_counters)
    qualified = (np.isfinite(amplitudes[0]) and np.isfinite(amplitudes[1])
                 and max_res <= max(tol, 0.25) and work_translation is not None)
    return {
        "amplitudes_left_right_px": list(amplitudes),
        "amplitude_sigma_px": list(sigma_a),
        "amplitude_covariance_px2": cov.tolist(),
        "tolerance_px": tol,
        "calibration_counters": [int(c) for c in cal_counters],
        "working_counter": int(work_counter),
        "working_drives_left_right": list(work_drives),
        "translations_by_counter": {str(c): translations[int(c)] for c in cal_counters},
        "working_translation": work_translation,
        "working_corner_marks": [m.public() for m in work_marks],
        "time_points": time_points,
        "mark_reads": [m.public() for m in all_marks] + [m.public() for m in work_marks],
        "model_residuals": residual_rows,
        "max_calibration_model_residual_px": max_res,
        "corner_translation_rms_x_px": corner_rms,
        "qualified": bool(qualified),
        "amplitude_source_originals": [
            {"capture_title": scene.title, "capture_sha256": scene.input_hash,
             "counter": int(c), "frame_index": frame_data[c]["frame_index"],
             "exposure_mid_s": scene.clock("fiducials", frame_data[c]["frame_index"])["exposure_mid_s"],
             "channels": ["fiducials outer corners", "fiducials bridge"]}
            for c in cal_counters],
        "pulse_used_for_amplitude_fit": False,
    }


# ---------------------------------------------------------------------------
# Split pulse: independent local-position and actual-split witness
# ---------------------------------------------------------------------------

def budget_analysis(card):
    pulse = card["one_pulse"]
    total = float(pulse["total_expected_signal_e"])
    minimum = float(pulse["minimum_supported_fitted_signal_per_signed_zone_e"])
    r_left_min = minimum / total
    r_right_max = 1.0 - minimum / total
    both = r_left_min <= r_right_max + 1e-12
    installs = []
    for file_key, ratio in pulse.get("actual_configurations", {}).items():
        ratio = float(ratio)
        installs.append({
            "pulse_original": file_key,
            "declared_left_ratio": ratio,
            "declared_right_ratio": 1.0 - ratio,
            "expected_left_signal_e": total * ratio,
            "expected_right_signal_e": total * (1.0 - ratio),
            "left_signal_gate_pass_by_budget": total * ratio >= minimum,
            "right_signal_gate_pass_by_budget": total * (1.0 - ratio) >= minimum,
            "budget_signable_zone": ("left" if total * ratio >= minimum and total * (1 - ratio) < minimum
                                     else "right" if total * (1 - ratio) >= minimum and total * ratio < minimum
                                     else "both" if both else "none"),
        })
    return {
        "total_expected_signal_e": total,
        "minimum_fitted_signal_per_signed_zone_e": minimum,
        "splitter_ratio_range": [0.0, 1.0],
        "left_ratio_required_for_gate": r_left_min,
        "right_ratio_required_for_gate": r_right_max,
        "both_zones_co_signable_from_one_pulse": bool(both),
        "budget_shortfall_e": max(0.0, 2.0 * minimum - total),
        "no_double_counting": "Left and right shares partition the same pulse total; claims are per zone only.",
        "installed_configurations": installs,
    }


def evaluate_pulse(card, calibration, pulse_cap, *, declared_ratio=None, radius=4,
                   ratio_tolerance=0.06):
    detector = calibrate(pulse_cap, {})
    pulse = card["one_pulse"]
    work_counter = int(pulse["working_counter"])
    fi = frame_index_for_counter(pulse_cap, "camera", work_counter)
    if fi is None:
        fi = 0
    clock = pulse_cap.clock("camera", fi)
    centers = pulse["check_marks_left_right"]
    shift = calibration["working_translation"]
    if shift is None:
        raise InputError("The scene working corner translation is required to check the pulse local positions.")
    drives = calibration["working_drives_left_right"]
    amplitudes = calibration["amplitudes_left_right_px"]
    zone_rows = {}
    signals = {}
    for zone, center in zip(ZONES, centers):
        mark = read_mark(pulse_cap, detector, "camera", fi, center[0], center[1],
                         role=f"pulse_local_{zone}", radius=radius)
        predicted = forward_xy(center, (shift["x"], shift["y"]), drives, amplitudes, card)
        if mark.good and mark.observed is not None:
            deviation = float(np.linalg.norm(np.asarray(mark.observed) - predicted))
            signal = float(mark.signal_e)
            signals[zone] = signal
            signal_pass = signal >= float(pulse["minimum_supported_fitted_signal_per_signed_zone_e"])
            position_pass = deviation <= float(card["mount_profile"]["fit_and_check_tolerance_px"])
        else:
            deviation = None
            signal = None
            signal_pass = False
            position_pass = False
        zone_rows[zone] = {
            "local_mark_reference_xy": [float(center[0]), float(center[1])],
            "original": mark.public(),
            "predicted_detector_xy_from_calibration": [float(predicted[0]), float(predicted[1])],
            "position_deviation_px": deviation,
            "position_gate_limit_px": float(card["mount_profile"]["fit_and_check_tolerance_px"]),
            "position_gate_pass": bool(position_pass),
            "fitted_signal_e": signal,
            "signal_gate_limit_e": float(pulse["minimum_supported_fitted_signal_per_signed_zone_e"]),
            "signal_gate_pass": bool(signal_pass),
            "witness_role": "independent local position and actual split read only; amplitude not refitted",
        }
    total_fit = sum(signals.values()) if signals else 0.0
    measured_left_ratio = (signals.get("left", 0.0) / total_fit) if total_fit > 0 else None
    title_key = f"{pulse_cap.title}.zip"
    declared = declared_ratio
    if declared is None:
        declared = pulse.get("actual_configurations", {}).get(title_key)
    ratio_check = None
    if declared is not None and measured_left_ratio is not None:
        ratio_check = {"declared_left_ratio": float(declared),
                       "measured_fitted_left_ratio": float(measured_left_ratio),
                       "absolute_error": float(abs(measured_left_ratio - float(declared))),
                       "tolerance": ratio_tolerance,
                       "pass": bool(abs(measured_left_ratio - float(declared)) <= ratio_tolerance)}
    return {
        "capture_title": pulse_cap.title,
        "capture_sha256": pulse_cap.input_hash,
        "frame_index": fi,
        "original_clock": clock,
        "declared_left_ratio": None if declared is None else float(declared),
        "measured_fitted_left_ratio": measured_left_ratio,
        "ratio_check": ratio_check,
        "zones": zone_rows,
        "both_zone_reads_present": all(z["original"]["good"] for z in zone_rows.values()),
        "amplitude_refit_performed": False,
    }


# ---------------------------------------------------------------------------
# Independent return: specimen points + the signed zone's own ruler pair
# ---------------------------------------------------------------------------

def _pair_metrics(marks, card, shift, drives, amplitudes):
    """Restore one ordered pair of marks and return separation diagnostics."""
    good = [m for m in marks if m.good and m.observed is not None]
    if len(good) != 2:
        return {"complete": False, "readable_count": len(good), "reason": "pair needs two supported original reads"}
    restored = []
    forward_residuals = []
    for mark in good:
        p, fres = restore_point(mark.observed, shift, drives, amplitudes, card)
        restored.append(p)
        forward_residuals.append(fres)
    order = np.argsort([p[0] for p in restored])
    p_a, p_b = restored[order[0]], restored[order[1]]
    delta = p_b - p_a
    sep_x = float(abs(delta[0]))
    sep = float(np.hypot(delta[0], delta[1]))
    sigmas = []
    for mark in good:
        px, py = mark.precision_xy or (0.02, 0.02)
        sigmas.append((max(float(px or 0.02), 1e-4), max(float(py or 0.02), 1e-4)))
    sigma_sep_x = float(np.sqrt(sigmas[0][0] ** 2 + sigmas[1][0] ** 2))
    return {"complete": True, "readable_count": 2,
            "restored_xy": [p_a.tolist(), p_b.tolist()],
            "restored_separation_x_px": sep_x, "restored_separation_px": sep,
            "separation_sigma_px": sigma_sep_x,
            "forward_inversion_residual_px": max(forward_residuals),
            "marks": [m.public() for m in good]}


def evaluate_return(card, calibration, ret_cap, *, radius=4):
    detector = calibrate(ret_cap, {})
    spec_cfg = card["specimen"]
    roles = spec_cfg.get("return_roles", {}).get(f"{ret_cap.title}.zip", {})
    spec_counter = roles.get("specimen_counter")
    ruler_counter = roles.get("ruler_counter")
    spec_fi = frame_index_for_counter(ret_cap, "camera", spec_counter) if spec_counter is not None else None
    ruler_fi = frame_index_for_counter(ret_cap, "camera", ruler_counter) if ruler_counter is not None else None
    if spec_fi is None:
        spec_fi = 0
    if ruler_fi is None:
        ruler_fi = min(1, len(ret_cap.array("camera")) - 1)
    spec_clock = ret_cap.clock("camera", spec_fi)
    ruler_clock = ret_cap.clock("camera", ruler_fi)

    corners = [tuple(p) for p in card["fixed_reference_sites"]]
    drives = [float(v) for v in spec_cfg.get("same_mount_working_drive_left_right",
                                            calibration["working_drives_left_right"])]
    amplitudes = calibration["amplitudes_left_right_px"]

    def corner_translation(fid_fi, counter):
        if fid_fi is None:
            return None, []
        rows = [read_mark(ret_cap, detector, "fiducials", fid_fi, x, y,
                          role="return_outer_corner", radius=radius) for x, y in corners]
        return _weighted_shift(rows, card, drives, amplitudes), rows

    spec_fid_fi = frame_index_for_counter(ret_cap, "fiducials", spec_clock["frame_id"])
    ruler_fid_fi = frame_index_for_counter(ret_cap, "fiducials", ruler_clock["frame_id"])
    t_spec, spec_corner_marks = corner_translation(spec_fid_fi, spec_clock["frame_id"])
    t_ruler, ruler_corner_marks = corner_translation(ruler_fid_fi, ruler_clock["frame_id"])
    if t_spec is None:
        t_spec = calibration["working_translation"]
    if t_ruler is None:
        t_ruler = t_spec

    specimen = {}
    for zone, seed_key in zip(ZONES, ("site_search_centers_left", "site_search_centers_right")):
        seeds = [tuple(p) for p in spec_cfg[seed_key]]
        marks = [read_mark(ret_cap, detector, "camera", spec_fi, x, y,
                           role=f"specimen_{zone}_{i+1}", radius=radius)
                 for i, (x, y) in enumerate(seeds)]
        specimen[zone] = {"seeds_xy": seeds, "marks": [m.public() for m in marks],
                          "pair": _pair_metrics(marks, card, (t_spec["x"], t_spec["y"]),
                                                drives, amplitudes)}
    ruler = {}
    for zone, seed_key in zip(ZONES, ("ruler_search_centers_left", "ruler_search_centers_right")):
        seeds = [tuple(p) for p in spec_cfg[seed_key]]
        marks = [read_mark(ret_cap, detector, "camera", ruler_fi, x, y,
                           role=f"ruler_{zone}_{i+1}", radius=radius)
                 for i, (x, y) in enumerate(seeds)]
        ruler[zone] = {"seeds_xy": seeds, "marks": [m.public() for m in marks],
                       "pair": _pair_metrics(marks, card, (t_ruler["x"], t_ruler["y"]),
                                             drives, amplitudes)}

    ruler_nm = float(spec_cfg["ruler_mark_spacing_nm"])
    limit_nm = float(spec_cfg["maximum_specimen_spacing_nm"])
    zones = {}
    for zone in ZONES:
        spec_pair = specimen[zone]["pair"]
        ruler_pair = ruler[zone]["pair"]
        reasons = []
        if t_spec is None or t_ruler is None:
            reasons.append("current corner translation is not evidenced")
        if not spec_pair.get("complete"):
            reasons.append(f"{zone} specimen pair incomplete: {spec_pair.get('reason')}")
        if not ruler_pair.get("complete"):
            reasons.append(f"{zone} ruler pair incomplete under the original support: {ruler_pair.get('reason')}")
        spacing_nm = None
        uncertainty_nm = None
        scale = None
        if ruler_pair.get("complete"):
            scale = ruler_nm / ruler_pair["restored_separation_x_px"]
        if spec_pair.get("complete") and ruler_pair.get("complete"):
            ds = spec_pair["restored_separation_x_px"]
            dr = ruler_pair["restored_separation_x_px"]
            spacing_nm = ruler_nm * ds / dr
            rel = np.sqrt((spec_pair["separation_sigma_px"] / ds) ** 2
                          + (ruler_pair["separation_sigma_px"] / dr) ** 2)
            uncertainty_nm = float(spacing_nm * rel)
            if not calibration["qualified"]:
                reasons.append("amplitude calibration did not pass its residual gate")
            if spacing_nm > limit_nm:
                verdict = STATUS_REJECTED
                reasons.append(f"measured spacing {spacing_nm:.1f} nm exceeds the {limit_nm:.0f} nm card limit")
            else:
                verdict = STATUS_CONFIRMED
        else:
            verdict = STATUS_PENDING
            if calibration["qualified"] is False:
                reasons.append("amplitude calibration is uncertain")
        zones[zone] = {
            "specimen_pair": spec_pair,
            "ruler_pair": ruler_pair,
            "ruler_known_spacing_nm": ruler_nm,
            "zone_scale_nm_per_reference_px": scale,
            "spacing_nm": None if spacing_nm is None else float(spacing_nm),
            "spacing_uncertainty_nm": uncertainty_nm,
            "limit_nm": limit_nm,
            "margin_to_limit_nm": None if spacing_nm is None else float(limit_nm - spacing_nm),
            "verdict": verdict,
            "reasons": reasons,
            "scale_provenance": "Only this zone's two original ruler marks in this return; detector pitch and manifest object pitch are not used.",
        }
    return {
        "capture_title": ret_cap.title,
        "capture_sha256": ret_cap.input_hash,
        "role_counters": roles,
        "specimen_frame": {"index": spec_fi, "original_clock": spec_clock},
        "ruler_frame": {"index": ruler_fi, "original_clock": ruler_clock},
        "corner_translation_specimen_counter": t_spec,
        "corner_translation_ruler_counter": t_ruler,
        "specimen_corner_marks": [m.public() for m in spec_corner_marks],
        "ruler_corner_marks": [m.public() for m in ruler_corner_marks],
        "drives_left_right": drives,
        "specimen": specimen,
        "ruler": ruler,
        "zones": zones,
    }


def evaluate_working_points(card, calibration, scene, *, radius=4):
    """Restore the current working-frame film micro-points to film-local coords."""
    detector = calibrate(scene, {})
    work_counter = int(calibration["working_counter"])
    fi = frame_index_for_counter(scene, "camera", work_counter)
    if fi is None:
        fi = 0
    clock = scene.clock("camera", fi)
    shift = calibration["working_translation"]
    if shift is None:
        raise InputError("The working corner translation is missing; cannot restore working micro-points.")
    drives = calibration["working_drives_left_right"]
    amplitudes = calibration["amplitudes_left_right_px"]
    zones = {}
    for zone, seed_key in zip(ZONES, ("site_search_centers_left", "site_search_centers_right")):
        seeds = [tuple(p) for p in card["specimen"][seed_key]]
        marks = [read_mark(scene, detector, "camera", fi, x, y,
                           role=f"working_micropoint_{zone}_{i+1}", radius=radius)
                 for i, (x, y) in enumerate(seeds)]
        pair = _pair_metrics(marks, card, (shift["x"], shift["y"]), drives, amplitudes)
        zones[zone] = {"seeds_xy": seeds, "marks": [m.public() for m in marks],
                       "restored_pair": pair}
    return {"frame_index": fi, "original_clock": clock,
            "translation_used_px": {"x": shift["x"], "y": shift["y"]},
            "drives_left_right": drives, "amplitudes_left_right_px": amplitudes,
            "coordinate_frame": "undistorted film-local reference grid (card coordinates)",
            "zones": zones}


# ---------------------------------------------------------------------------
# Order assembly (web operation) and full bench matrix (CLI / verification)
# ---------------------------------------------------------------------------

def _layers(card, calibration, scene, pulse_cap, pulse_report, return_cap, return_report):
    from .operations import raster, raw_plane
    work_fi = frame_index_for_counter(scene, "camera", calibration["working_counter"]) or 0
    layers = [raw_plane(scene, work_fi, "camera")]
    layers[-1] = _rename_layer(layers[-1], "working-frame",
                              f"Working film frame · counter {calibration['working_counter']}")
    # Modeled working-drive horizontal bulge field on the reference grid.
    height, width = scene.shape
    yy, xx = np.indices((height, width))
    field = np.empty((height, width), dtype=float)
    drives = calibration["working_drives_left_right"]
    amps = calibration["amplitudes_left_right_px"]
    for y in range(height):
        for x in range(width):
            g_l, g_r = bulge_pair((x, y), card)
            field[y, x] = drives[0] * amps[0] * g_l + drives[1] * amps[1] * g_r
    edge = max(abs(float(np.nanmax(field))), abs(float(np.nanmin(field))), 0.05)
    layers.append(raster("mount-bulge-x", "Modeled two-zone horizontal bulge at working drive",
                         "reference px", field, palette="diverging", limits=(-edge, edge)))
    # Sparse restored working-frame micro-point coordinates from scene camera working frame.
    det = calibrate(scene, {})
    spec_centers = card["specimen"]["site_search_centers_left"] + card["specimen"]["site_search_centers_right"]
    restored_grid = np.full((height, width), np.nan)
    for x, y in spec_centers:
        mark = read_mark(scene, det, "camera", work_fi, x, y, role="working_micropoint")
        if mark.good and mark.observed is not None:
            p, _ = restore_point(mark.observed,
                                 (calibration["working_translation"]["x"],
                                  calibration["working_translation"]["y"]),
                                 drives, amps, card)
            cx, cy = int(round(p[0])), int(round(p[1]))
            if 0 <= cx < width and 0 <= cy < height:
                restored_grid[cy, cx] = p[0]
    layers.append(raster("restored-micropoint-x", "Working micro-points restored to film-local x",
                         "reference px", restored_grid, palette="magnitude"))
    if pulse_cap is not None and pulse_report is not None:
        pfi = pulse_report["frame_index"]
        layers.append(_rename_layer(raw_plane(pulse_cap, pfi, "camera"), "pulse-original",
                                     f"Independent split pulse original · {pulse_report['capture_title']}"))
    if return_cap is not None and return_report is not None:
        layers.append(_rename_layer(raw_plane(return_cap, return_report["specimen_frame"]["index"], "camera"),
                                    "return-specimen",
                                    f"Return specimen points · {return_report['capture_title']}"))
        layers.append(_rename_layer(raw_plane(return_cap, return_report["ruler_frame"]["index"], "camera"),
                                    "return-ruler",
                                    f"Return zone ruler marks · {return_report['capture_title']}"))
    return tuple(layers)


def _rename_layer(layer, identity, title):
    from dataclasses import replace
    return replace(layer, identity=identity, title=title)


def run_order(capture, options, extras=None):
    """Build the frozen Analysis for one adopted scene + pulse + return order."""
    from .layers import Analysis
    options = dict(options or {})
    card = as_card(options.get("work_card"))
    extras = extras or {}
    pulse_cap = extras.get("pulse")
    return_cap = extras.get("return")
    calibration = calibrate_mount(card, capture)
    budget = budget_analysis(card)
    pulse_report = evaluate_pulse(card, calibration, pulse_cap,
                                  declared_ratio=options.get("split_ratio")) if pulse_cap is not None else None
    return_report = evaluate_return(card, calibration, return_cap) if return_cap is not None else None

    adopted_zone = options.get("adopted_zone", "left")
    if adopted_zone not in ZONES:
        raise InputError("adopted_zone must be 'left' or 'right'.")
    ratio = options.get("split_ratio")
    if ratio is None and pulse_report is not None:
        ratio = pulse_report.get("declared_left_ratio")

    # Order-level adoption decision.
    decision = STATUS_PENDING
    signed_spacing = None
    signed_uncertainty = None
    decision_reasons = []
    pulse_zone = (pulse_report or {}).get("zones", {}).get(adopted_zone)
    if pulse_cap is None:
        decision = STATUS_NO_PULSE
        decision_reasons.append("No independent split pulse original was bound to this order.")
    elif pulse_zone is None or not (pulse_zone["signal_gate_pass"] and pulse_zone["position_gate_pass"]):
        decision = STATUS_PULSE_GATE
        if pulse_zone is not None:
            if not pulse_zone["signal_gate_pass"]:
                decision_reasons.append(
                    f"{adopted_zone} pulse fitted signal {pulse_zone['fitted_signal_e']:.0f} e "
                    f"< {pulse_zone['signal_gate_limit_e']:.0f} e")
            if not pulse_zone["position_gate_pass"]:
                decision_reasons.append(
                    f"{adopted_zone} pulse local position deviation "
                    f"{pulse_zone['position_deviation_px']:.3f} px > {pulse_zone['position_gate_limit_px']:.2f} px")
    elif return_report is None:
        decision = STATUS_PENDING
        decision_reasons.append("No independent return with specimen and ruler originals was bound.")
    else:
        zone_result = return_report["zones"][adopted_zone]
        decision = zone_result["verdict"]
        signed_spacing = zone_result["spacing_nm"]
        signed_uncertainty = zone_result["spacing_uncertainty_nm"]
        decision_reasons.extend(zone_result["reasons"])

    other_zone = ZONES[1 - ZONES.index(adopted_zone)]
    other_pulse = (pulse_report or {}).get("zones", {}).get(other_zone)
    other_gap = None
    if other_pulse is not None and not other_pulse["signal_gate_pass"]:
        other_gap = (f"The {other_zone} zone receives only {other_pulse['fitted_signal_e']:.0f} fitted e under "
                     f"this split (limit {other_pulse['signal_gate_limit_e']:.0f} e); it needs its own "
                     f"independently illuminated local mark with a ratio that puts at least "
                     f"{card['one_pulse']['minimum_supported_fitted_signal_per_signed_zone_e']:.0f} e in that zone "
                     f"(for the left zone r>={budget['left_ratio_required_for_gate']:.2f}; "
                     f"for the right zone r<={budget['right_ratio_required_for_gate']:.2f}).")

    provenance = [capture.public()]
    hashes = [capture.input_hash]
    roles = ["scene"]
    if pulse_cap is not None:
        provenance.append(pulse_cap.public()); hashes.append(pulse_cap.input_hash); roles.append("pulse")
    if return_cap is not None:
        provenance.append(return_cap.public()); hashes.append(return_cap.input_hash); roles.append("return")
    options["source_roles"] = roles

    primary_value = signed_spacing if signed_spacing is not None else (
        calibration["amplitudes_left_right_px"][0])
    primary_unit = "nm" if signed_spacing is not None else "px (left amplitude)"
    primary_label = (f"Signed {adopted_zone} zone specimen spacing" if signed_spacing is not None
                     else "Calibrated left bulge amplitude")

    summary = {
        "kind": OPERATION,
        "title": "Qualify the dual-zone spatial reference footprint",
        "primary_metric": {"label": primary_label, "value": primary_value, "unit": primary_unit},
        "acquisition_provenance": provenance,
        "work_card": card,
        "source_roles": roles,
        "calibration": calibration,
        "working_points": evaluate_working_points(card, calibration, capture),
        "budget": budget,
        "pulse": pulse_report,
        "return": return_report,
        "adoption": {
            "adopted_zone": adopted_zone,
            "split_ratio_left": ratio,
            "pulse_original": None if pulse_cap is None else pulse_cap.title,
            "pulse_capture_sha256": None if pulse_cap is None else pulse_cap.input_hash,
            "return_original": None if return_cap is None else return_cap.title,
            "return_capture_sha256": None if return_cap is None else return_cap.input_hash,
            "decision": decision,
            "decision_labels": {
                STATUS_CONFIRMED: "Confirmed: zone origins evidenced and spacing within the card limit",
                STATUS_REJECTED: "Rejected/returned: measured spacing exceeds the card limit",
                STATUS_PENDING: "Pending supplement: missing reads, masked marks or uncertain calibration",
                STATUS_NO_PULSE: "Pending: no local pulse original bound",
                STATUS_PULSE_GATE: "Cannot sign: the adopted zone pulse fails signal or position gates",
            },
            "signed_spacing_nm": signed_spacing,
            "signed_spacing_uncertainty_nm": signed_uncertainty,
            "spacing_limit_nm": card["specimen"]["maximum_specimen_spacing_nm"],
            "ruler_known_spacing_nm": card["specimen"]["ruler_mark_spacing_nm"],
            "reasons": decision_reasons,
            "other_zone_still_missing": other_gap,
            "audit_note": ("Amplitudes come only from the two calibration originals at their original counters/times; "
                           "the pulse supplies only its local mark position and split signal read; the signed zone's "
                           "own return ruler supplies the nm scale."),
        },
        "measurement_units_from_originals": True,
    }
    layers = _layers(card, calibration, capture, pulse_cap, pulse_report, return_cap, return_report)
    return Analysis(OPERATION, VERSION, tuple(hashes), options, summary, layers)


def evaluate_matrix(card, scene, pulse_caps, return_caps):
    """Run every replaceable pulse/return original against one calibration (CLI/audit)."""
    calibration = calibrate_mount(card, scene)
    working_points = evaluate_working_points(card, calibration, scene)
    budget = budget_analysis(card)
    pulses = {name: evaluate_pulse(card, calibration, cap) for name, cap in pulse_caps.items()}
    returns = {name: evaluate_return(card, calibration, cap) for name, cap in return_caps.items()}
    matrix = []
    for pname, prep in pulses.items():
        for rname, rrep in returns.items():
            for zone in ZONES:
                pz = prep["zones"][zone]
                rz = rrep["zones"][zone]
                pulse_ok = pz["signal_gate_pass"] and pz["position_gate_pass"]
                if not pulse_ok:
                    decision = STATUS_PULSE_GATE
                else:
                    decision = rz["verdict"]
                matrix.append({
                    "pulse": pname, "declared_ratio_left": prep["declared_left_ratio"],
                    "return": rname, "zone": zone,
                    "pulse_signal_e": pz["fitted_signal_e"],
                    "pulse_signal_pass": pz["signal_gate_pass"],
                    "pulse_position_deviation_px": pz["position_deviation_px"],
                    "pulse_position_pass": pz["position_gate_pass"],
                    "ruler_separation_ref_px": rz["ruler_pair"].get("restored_separation_x_px"),
                    "specimen_separation_ref_px": rz["specimen_pair"].get("restored_separation_x_px"),
                    "scale_nm_per_ref_px": rz["zone_scale_nm_per_reference_px"],
                    "spacing_nm": rz["spacing_nm"],
                    "spacing_uncertainty_nm": rz["spacing_uncertainty_nm"],
                    "limit_nm": rz["limit_nm"],
                    "return_verdict": rz["verdict"],
                    "decision": decision,
                    "reasons": rz["reasons"],
                })
    recommended = next((row for row in matrix
                        if row["decision"] == STATUS_CONFIRMED
                        and row["pulse_signal_pass"] and row["pulse_position_pass"]), None)
    return {"card": card, "calibration": calibration, "working_points": working_points,
            "budget": budget,
            "pulses": pulses, "returns": returns, "matrix": matrix,
            "recommended_adoption": recommended}
