#!/usr/bin/env python3
"""Recompute the EmitterLedger dual-zone local-anchor order from original ZIPs.

Reads the program teaching originals and the rig work card from
``data/local-anchor-inputs`` (path can be overridden with --inputs), runs the
same ``emitterledger.local_anchor`` engine used by the Calibrate panel, and
writes the full evidence matrix plus the concrete recommended adoption to
``data/local-anchor-outputs/local-anchor-decision.json``.

This script only reads the untrusted captures through the validated native
importer; pass paths as arguments and run it with the project interpreter.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from emitterledger.native import parse_capture, compact_json  # noqa: E402
from emitterledger.local_anchor import as_card, evaluate_matrix  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=str(REPO / "data" / "local-anchor-inputs"))
    parser.add_argument("--out", default=str(REPO / "data" / "local-anchor-outputs" / "local-anchor-decision.json"))
    args = parser.parse_args()
    inputs = Path(args.inputs)
    card = as_card(json.loads((inputs / "work-card.json").read_text(encoding="utf-8")))

    def load(name):
        return parse_capture((inputs / f"{name}.zip").read_bytes())

    scene = load("scene-11")
    pulses = {name: load(name) for name in ("pulse-81", "pulse-82")}
    returns = {name: load(name) for name in ("return-21", "return-34", "return-57")}

    result = evaluate_matrix(card, scene, pulses, returns)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The matrix contains only JSON-safe native types from the engine.
    payload = json.loads(compact_json(result).decode("utf-8"))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cal = result["calibration"]
    print("== amplitudes (fitted only from scene-11 counters 1001/1002) ==")
    print(f"  left  aL = {cal['amplitudes_left_right_px'][0]:+.4f} px "
          f"(sigma {cal['amplitude_sigma_px'][0]:.4f})")
    print(f"  right aR = {cal['amplitudes_left_right_px'][1]:+.4f} px "
          f"(sigma {cal['amplitude_sigma_px'][1]:.4f})")
    for ctr, row in cal["translations_by_counter"].items():
        print(f"  counter {ctr} translation = ({row['x']:+.4f}, {row['y']:+.4f}) px "
              f"corner rms x={row['rms_x_px']:.4f} n={row['corners_read']}")
    wt = cal["working_translation"]
    print(f"  working counter {cal['working_counter']} corner translation = "
          f"({wt['x']:+.4f}, {wt['y']:+.4f}) px")
    wp = result.get("working_points", {})
    print(f"  scene working frame ctr={wp.get('original_clock', {}).get('frame_id')} "
          f"restored micro-point pairs (film-local reference px):")
    for zone, z in wp.get("zones", {}).items():
        pair = z["restored_pair"]
        if pair.get("complete"):
            print(f"    {zone:5s} sep_x={pair['restored_separation_x_px']:.3f} px "
                  f"restored={[[round(v, 3) for v in p] for p in pair['restored_xy']]}")
        else:
            print(f"    {zone:5s} incomplete: {pair.get('reason')}")
    print(f"  max calibration model residual = {cal['max_calibration_model_residual_px']:.4f} px "
          f"(tol {cal['tolerance_px']})")
    b = result["budget"]
    print("== pulse budget ==")
    print(f"  both zones co-signable from one {b['total_expected_signal_e']:.0f} e pulse: "
          f"{b['both_zones_co_signable_from_one_pulse']} "
          f"(need r>={b['left_ratio_required_for_gate']:.2f} for left, "
          f"r<={b['right_ratio_required_for_gate']:.2f} for right)")
    for pname, prep in result["pulses"].items():
        print(f"  {pname} declared rL={prep['declared_left_ratio']} measured rL="
              f"{prep['measured_fitted_left_ratio']:.4f}")
        for zone, z in prep["zones"].items():
            print(f"    {zone:5s} S={z['fitted_signal_e']:8.1f} e gate={z['signal_gate_pass']} "
                  f"posDev={z['position_deviation_px']:.4f} px gate={z['position_gate_pass']}")
    print("== return spacing matrix ==")
    for row in result["matrix"]:
        def fmt(value, digits=3):
            return "  n/a  " if value is None else f"{value:{7}.{digits}f}"
        spacing = "  n/a  " if row["spacing_nm"] is None else f"{row['spacing_nm']:7.1f}"
        print(f"  {row['pulse']:9s}+{row['return']:9s} {row['zone']:5s} "
              f"rulerPx={fmt(row['ruler_separation_ref_px'])} specPx={fmt(row['specimen_separation_ref_px'])} "
              f"scale={fmt(row['scale_nm_per_ref_px'], 2)} nm/px spacing={spacing} "
              f"-> {row['decision']} (return={row['return_verdict']})")
    rec = result["recommended_adoption"]
    print("== recommended concrete adoption ==")
    if rec:
        print(f"  zone={rec['zone']} pulse={rec['pulse']} (rL={rec['declared_ratio_left']}) "
              f"return={rec['return']} spacing={rec['spacing_nm']:.1f} nm "
              f"limit={rec['limit_nm']} -> {rec['decision']}")
    else:
        print("  no fully confirmed combination in the matrix")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
