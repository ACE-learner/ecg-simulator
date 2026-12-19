#!/usr/bin/env python3
"""Contract, numerical-constraint, export and optional all-105 sequence validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ecg_simulator import __version__
from ecg_simulator.ecgsyn import ECGParams, GENERATOR_VERSION, generate_ecg_with_rr
from ecg_simulator.echo_sync import DEFAULT_DATASET_DIR, EchoClip, EchoDatasetError, find_dataset_root, load_echo_clip
from ecg_simulator.motion_pairing import (
    MOTION_PAIRING_VERSION, MotionPairParams, export_motion_recording, pair_motion_to_ecg,
)


class Audit:
    def __init__(self):
        self.checks = []

    def add(self, name, passed, detail=""):
        self.checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    def expect_value_error(self, name, function):
        try:
            function()
        except ValueError:
            self.add(name, True, "ValueError raised before output")
        except Exception as exc:
            self.add(name, False, f"expected ValueError, got {type(exc).__name__}: {exc}")
        else:
            self.add(name, False, "invalid input was accepted")


def validate_explicit_ecg(audit: Audit):
    schedules = [
        [0.84, 0.76, 0.92, 1.04, 0.88],
        [1.0],
        [0.40, 0.50, 0.65, 0.80, 1.25, 1.50, 2.75],
        [1.20, 0.975, 0.725, 0.55, 0.48, 0.60, 0.72, 0.78, 0.95, 1.30],
    ]
    for fs, hr_std, rr in ((500, 1.0, schedules[0]), (1000, 0.0, schedules[2]),
                            (100, 1.0, schedules[1]), (2000, 1.0, schedules[3])):
        mean_hr = 60.0 / float(np.mean(rr))
        params = ECGParams(fs=fs, beats=len(rr) + 1, hr=mean_hr, hr_std=hr_std, seed=13)
        t, signal, markers, indices = generate_ecg_with_rr(params, rr)
        expected = len(rr) + 1
        label = f"explicit RR fs={fs} beats={expected}"
        audit.add(label + ": count", len(indices) == expected and np.all(markers[indices] == 3))
        actual_rr = np.diff(t[indices])
        audit.add(label + ": cumulative boundaries within one sample",
                  np.all(np.abs(actual_rr - rr) <= 1.0 / fs + 1e-11), f"max={np.max(np.abs(actual_rr-rr))*1000:.6g}ms")
        audit.add(label + ": finite sample grid and waveform",
                  np.all(np.isfinite(signal)) and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0))
        audit.add(label + ": morphology uses full model markers", set(np.unique(markers).tolist()) == {0, 1, 2, 3, 4, 5})
        if fs == 500 and len(rr) == 5:
            noisy = ECGParams(fs=fs, beats=len(rr) + 1, hr=mean_hr, hr_std=hr_std, noise_mv=.02, seed=13)
            t, noisy_signal, markers, indices = generate_ecg_with_rr(noisy, rr)
            t2, s2, m2, i2 = generate_ecg_with_rr(noisy, rr)
            params2 = ECGParams(fs=fs, beats=len(rr) + 1, hr=mean_hr, hr_std=hr_std, noise_mv=.02, seed=14)
            t3, s3, m3, i3 = generate_ecg_with_rr(params2, rr)
            audit.add("explicit RR deterministic for same seed",
                      np.array_equal(t, t2) and np.array_equal(noisy_signal, s2)
                      and np.array_equal(markers, m2) and np.array_equal(indices, i2))
            audit.add("explicit RR different seed changes only noise draw when noise>0",
                      np.array_equal(indices, i3) and not np.array_equal(noisy_signal, s3))

    good = ECGParams(fs=500, beats=3, hr=60.0)
    for label, bad, p in [
        ("RR length too short", [1.0], good),
        ("RR length too long", [1.0, 1.0, 1.0], good),
        ("RR zero", [0.0, 1.0], good),
        ("RR negative", [-1.0, 1.0], good),
        ("RR NaN", [float("nan"), 1.0], good),
        ("RR above 3 s", [3.1], ECGParams(fs=500, beats=2, hr=20)),
        ("RR below .25 s", [0.2], ECGParams(fs=500, beats=2, hr=240)),
        ("RR booleans", [True, False], good),
        ("RR nested", [[1.0], [1.0]], good),
        ("RR string", [["a"], ["b"]], good),
    ]:
        audit.expect_value_error(label, lambda b=bad, p=p: generate_ecg_with_rr(p, b))


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_synthetic_contract_clip() -> EchoClip:
    """Small self-contained fixture so the contract test also runs without the 2 GB archive."""
    n_frames, height, width, n_points = 54, 585, 717, 180
    t = np.linspace(0.0, 2.0 * np.pi * 0.96, n_frames)
    offsets = np.linspace(-0.06, 0.06, n_points)
    angle = (t[:, None] + offsets[None, :]) * (1.0 + 0.025 * np.sin(t[:, None]))
    x = 0.40 * width + 0.105 * width * np.cos(angle)
    z = 0.36 * height + 0.135 * height * np.sin(angle)
    points = np.zeros((n_frames, n_points, 3), dtype=np.float64)
    points[:, :, 0], points[:, :, 2] = x, z
    # Deterministic non-constant raw frames check dimension/order and exact roundtrip.
    row, col = np.indices((height, width), dtype=np.int32)
    base = (row * 3 + col * 5) % 256
    frames = ((base[None, :, :] + 7 * np.arange(n_frames, dtype=np.int32)[:, None, None]) % 256).astype(np.uint8)
    labels = ((np.arange(n_points, dtype=np.int32) * 6) // n_points + 1).astype(np.uint8)
    return EchoClip(
        vendor="ESAOTE", view="A2C", motion="normal", frames=frames,
        x_coords=np.arange(width, dtype=np.float64), y_coords=np.arange(height, dtype=np.float64),
        points_xyz=points, segment_labels=labels,
    )


def validate_contract(audit: Audit, clip: EchoClip):
    default = MotionPairParams()
    rec = pair_motion_to_ecg(clip, default)
    d, v = rec.motion.diagnostics, rec.validation
    audit.add("default motion quality gates pass", d["quality_pass"], f"flags={d['quality_flags']}")
    audit.add("default B-mode shape preserved", clip.frames.shape == (54, 585, 717) and clip.frames.dtype == np.uint8)
    audit.add("default complete ground-truth tracks", d["complete_trajectory_slots"] == 180 and d["frames"] == 54)
    audit.add("PCA top-two energy >= 90%", d["top2_variance_explained"] >= 0.90, f"{d['top2_variance_explained']:.6f}")
    audit.add("geometry progresses through a loop", .75 <= d["loop_winding_turns"] <= 1.05, f"{d['loop_winding_turns']:.6f} turn")
    audit.add("plateau monotone phase covers 0..1 exactly", rec.mechanical_phase_at_frames[0] == 0.0
              and rec.mechanical_phase_at_frames[-1] == 1.0 and np.all(np.diff(rec.mechanical_phase_at_frames) > 0))
    audit.add("default constrained R landmarks [0,500]", np.array_equal(rec.r_sample_indices, [0, 500]),
              f"time={rec.r_peak_times_s.tolist()}")
    audit.add("default output rules pass", v["overall_pass"] and v["rr_max_abs_error_s"] == 0.0, str(v["checks"]))
    audit.add("R0 and R1 mechanical phase 0 and 1", v["r_phases"] == [0.0, 1.0] and v["r_phase_errors"] == [0.0, 0.0])
    audit.add("one-to-one loop time base: 54 frames at 53 fps over 1 s",
              rec.loop_duration_s == 1.0 and rec.playback_fps == 53.0
              and np.allclose(rec.frame_times_s, np.linspace(0.0, 1.0, 54)), f"fps={rec.playback_fps}")
    audit.add("ECG samples cover both endpoints", len(rec.time_s) == 501
              and rec.time_s[0] == 0.0 and rec.time_s[-1] == 1.0 and np.all(np.diff(rec.time_s) > 0))
    audit.add("mechanical phase at ECG samples monotone 0..1", rec.mechanical_phase_at_ecg[0] == 0.0
              and rec.mechanical_phase_at_ecg[-1] == 1.0 and np.all(np.diff(rec.mechanical_phase_at_ecg) >= 0.0))
    audit.add("pair matrix has one row per ECG sample", rec.pairs.shape == (501, 2)
              and np.array_equal(rec.pairs[:, 0], rec.time_s) and np.array_equal(rec.pairs[:, 1], rec.mechanical_phase_at_ecg))

    # Nontrivial period, fs and noise: quantisation residual belongs to the
    # waveform grid; display time is locked to the realised R landmarks.
    p = MotionPairParams(loop_duration_s=.83, ecg_fs=750, noise_mv=.025, seed=19)
    r = pair_motion_to_ecg(clip, p)
    rr_req, rr_got = r.validation["requested_rr_intervals_s"], r.validation["achieved_rr_intervals_s"]
    audit.add("custom period/fs: explicit constrained RR within one sample",
              r.validation["overall_pass"] and abs(rr_got[0] - rr_req[0]) <= 1.0 / p.ecg_fs + 1e-12,
              f"requested={rr_req[0]} achieved={rr_got[0]} error_ms={r.validation['rr_max_abs_error_ms']}")
    audit.add("custom period: all realised frames lie on shared clock",
              r.frame_times_s[-1] == r.loop_duration_s,
              f"T_rr={r.loop_duration_s:.9f}s fps={r.playback_fps:.6f}")
    audit.add("custom period: R times coincide with acoustic-frame clock endpoints",
              np.allclose(r.r_peak_times_s, r.frame_times_s[[0, -1]], rtol=0, atol=1e-12))
    audit.add("noise keeps reference R phases and sample count",
              len(r.time_s) == round(r.loop_duration_s * p.ecg_fs) + 1
              and r.validation["r_phases"] == [0.0, 1.0] and np.all(np.isfinite(r.amplitude_mv)))
    r_repeat = pair_motion_to_ecg(clip, p)
    audit.add("same parameters and seed reproduce arrays exactly",
              np.array_equal(r.time_s, r_repeat.time_s) and np.array_equal(r.amplitude_mv, r_repeat.amplitude_mv)
              and np.array_equal(r.pairs, r_repeat.pairs))
    p_other = MotionPairParams(loop_duration_s=.83, ecg_fs=750, noise_mv=.025, seed=20)
    r_other = pair_motion_to_ecg(clip, p_other)
    audit.add("different seed changes noisy waveform, preserves labels",
              not np.array_equal(r.amplitude_mv, r_other.amplitude_mv)
              and np.array_equal(r.r_sample_indices, r_other.r_sample_indices))

    for label, kwargs in [
        ("period NaN", {"loop_duration_s": float("nan")}), ("period inf", {"loop_duration_s": float("inf")}),
        ("period bool", {"loop_duration_s": True}), ("period too small", {"loop_duration_s": .24}),
        ("period too large", {"loop_duration_s": 3.01}), ("fs bool", {"ecg_fs": True}),
        ("fs float", {"ecg_fs": 500.5}), ("fs low", {"ecg_fs": 50}), ("fs high", {"ecg_fs": 10000}),
        ("seed negative", {"seed": -1}), ("seed float", {"seed": 1.0}),
        ("noise negative", {"noise_mv": -.01}), ("noise too large", {"noise_mv": 1.1}),
        ("noise NaN", {"noise_mv": float("nan")}), ("bad vendor", {"vendor": "NOPE"}),
        ("bad view", {"view": "NOPE"}), ("bad motion", {"motion": "NOPE"}),
    ]:
        audit.expect_value_error("guard " + label, lambda kw=kwargs: pair_motion_to_ecg(clip, MotionPairParams(**kw)))

    # A constant trajectory cannot define phase and must fail extraction.
    from dataclasses import replace
    flat_points = np.zeros_like(clip.points_xyz)
    flat_points[:, :, 0] = np.linspace(0, 1, clip.n_frames)[:, None]
    audit.expect_value_error("degenerate/no-loop trajectory rejected", lambda: pair_motion_to_ecg(replace(clip, points_xyz=flat_points), default))

    with tempfile.TemporaryDirectory(prefix="ecg_motion_validation_") as tmp:
        out = Path(tmp) / "run"
        meta = export_motion_recording(out, rec, draw_overview=True)
        audit.add("manifest schema and no NaN JSON", meta["schema"] == "motion_driven_ecg_echo/v1"
                  and json.loads((out / "metadata.json").read_text(encoding="utf-8"))["version"] == MOTION_PAIRING_VERSION)
        expected_files = {"echo_frames.npy", "echo_ground_truth.npz", "motion_phase.npz", "ecg.npy", "ecg.csv",
                          "r_events.csv", "frame_signal_pairs.csv", "motion_overview.png", "metadata.json", "motion_ecg_pairs.npz"}
        audit.add("all export artifacts exist and PNG non-empty",
                  expected_files.issubset(set(p.name for p in out.iterdir()))
                  and (out / "motion_overview.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
        frames_back = np.load(out / "echo_frames.npy")
        audit.add("raw B-mode frames exact roundtrip", frames_back.dtype == np.uint8 and np.array_equal(frames_back, clip.frames))
        with np.load(out / "echo_ground_truth.npz") as gt:
            audit.add("ground truth and shared acoustic clock exact roundtrip",
                      np.allclose(gt["frame_times_s"], rec.frame_times_s, rtol=0, atol=0)
                      and np.array_equal(gt["segment_labels"], clip.segment_labels)
                      and np.array_equal(gt["points_xyz"], clip.points_xyz, equal_nan=True))
        with np.load(out / "motion_phase.npz") as motion:
            audit.add("mechanical phase and PCA scores exact roundtrip",
                      np.array_equal(motion["mechanical_phase"], rec.mechanical_phase_at_frames)
                      and np.array_equal(motion["unwrapped_angle_rad"], rec.motion.unwrapped_angle_rad)
                      and np.array_equal(motion["standardized_pca_scores"], rec.motion.standardized_scores))
        with np.load(out / "motion_ecg_pairs.npz") as pairs:
            audit.add("ECG amplitude/mechanical-phase join arrays roundtrip",
                      np.array_equal(pairs["time_s"], rec.time_s) and np.array_equal(pairs["amplitude_mv"], rec.amplitude_mv)
                      and np.array_equal(pairs["mechanical_phase"], rec.mechanical_phase_at_ecg))
        ecg_table = np.load(out / "ecg.npy")
        audit.add("ECG float32 N×2 export", ecg_table.dtype == np.float32 and ecg_table.shape == (len(rec.time_s), 2)
                  and np.array_equal(ecg_table[:, 0], rec.time_s.astype(np.float32)))
        ecg_rows = _read_csv(out / "ecg.csv")
        r_rows = _read_csv(out / "r_events.csv")
        f_rows = _read_csv(out / "frame_signal_pairs.csv")
        audit.add("CSV row counts match ECG/R/frame arrays", len(ecg_rows) == len(rec.time_s)
                  and len(r_rows) == 2 and len(f_rows) == clip.n_frames)
        samples = np.array([float(row["amplitude_mv"]) for row in ecg_rows])
        audit.add("per-sample CSV amplitude and phase text roundtrip tight",
                  np.max(np.abs(samples - rec.amplitude_mv)) < 1e-8
                  and np.max(np.abs(np.array([float(x["mechanical_phase"]) for x in ecg_rows]) - rec.mechanical_phase_at_ecg)) < 1e-8)
        audit.add("R table exact indices, phases and RR",
                  [int(x["sample_index"]) for x in r_rows] == rec.r_sample_indices.tolist()
                  and [float(x["mechanical_phase"]) for x in r_rows] == [0.0, 1.0]
                  and r_rows[0]["rr_since_previous_s"] == "" and abs(float(r_rows[1]["rr_since_previous_s"]) - 1.0) < 1e-8)
        err = max(abs(float(row["sample_time_error_s"])) for row in f_rows)
        audit.add("per-frame nearest ECG sample ≤ half sample period", err <= 1.0 / (2 * default.ecg_fs) + 1e-8,
                  f"max_time_error={err*1000:.6f}ms")
        audit.add("per-frame table mechanical phases match exported phase with frame clock",
                  len(f_rows) == clip.n_frames and abs(float(f_rows[-1]["mechanical_phase"]) - 1.0) < 1e-8
                  and abs(float(f_rows[-1]["frame_time_s"]) - rec.loop_duration_s) < 1e-8)
        audit.add("manifest recognises synthetic constrained fixture, not clinical truth",
                  meta["interpretation"]["type"] == "motion-driven constrained synthetic pairing fixture"
                  and meta["validation"]["overall_pass"] and meta["motion"]["quality_pass"]
                  and meta["counts"]["r_events_in_window"] == 2)


def validate_all_dataset(audit: Audit, root):
    rows, failures = [], []
    started = time.perf_counter()
    for gt_path in sorted((root / "data").rglob("ground_truth.mat")):
        rel = gt_path.parent.relative_to(root / "data")
        vendor, view, motion = rel.parts
        clip = load_echo_clip(root, vendor, view, motion)
        rec = pair_motion_to_ecg(clip, MotionPairParams(vendor=vendor, view=view, motion=motion))
        d, v = rec.motion.diagnostics, rec.validation
        row = {
            "sequence": rel.as_posix(), "frames": int(clip.n_frames), "height": int(clip.height), "width": int(clip.width),
            "complete_trajectory_slots": d["complete_trajectory_slots"],
            "source_ground_truth_nan_scalars": int(np.isnan(clip.points_xyz).sum()),
            "top2_variance_explained": d["top2_variance_explained"], "loop_winding_turns": d["loop_winding_turns"],
            "raw_positive_angular_step_fraction": d["raw_positive_angular_step_fraction"],
            "isotonic_angular_residual_ratio": d["isotonic_angular_residual_ratio"], "radius_cv": d["radius_cv"],
            "ecg_samples": len(rec.time_s), "r_count": len(rec.r_sample_indices),
            "r_times_s": v["r_times_s"], "rr_requested_s": v["requested_rr_intervals_s"],
            "rr_achieved_s": v["achieved_rr_intervals_s"], "rr_error_ms": v["rr_max_abs_error_ms"],
            "r_phases": v["r_phases"], "mechanical_phase_endpoints": d["phase_endpoints"],
            "motion_quality_pass": d["quality_pass"], "constraint_validation_pass": v["overall_pass"],
        }
        ok = d["quality_pass"] and v["overall_pass"] and len(rec.r_sample_indices) == 2
        row["overall_pass"] = bool(ok)
        rows.append(row)
        if not ok:
            failures.append(rel.as_posix())
        del clip, rec
    elapsed = time.perf_counter() - started
    audit.add("all dataset sequences loaded and generated through production API", len(rows) == 105 and not failures,
              f"{len(rows)} sequences, failures={failures}, elapsed={elapsed:.2f}s")
    audit.add("all sequences pass motion and explicit RR output gates", all(row["overall_pass"] for row in rows))
    return rows, failures, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-dataset", action="store_true")
    parser.add_argument("--dataset", default=None, help="KU Leuven dataset root; auto-detected when omitted")
    parser.add_argument("--synthetic-contract", action="store_true", help="force the built-in synthetic fixture for the lightweight contract")
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent / "docs" / "motion_pairing_validation_report.json"))
    args = parser.parse_args()
    if args.all_dataset and args.synthetic_contract:
        parser.error("--all-dataset requires real data and conflicts with --synthetic-contract")
    root, clip, dataset_source = None, None, ""
    if not args.synthetic_contract:
        try:
            root = find_dataset_root(args.dataset if args.dataset is not None else DEFAULT_DATASET_DIR)
            default_params = MotionPairParams()
            clip = load_echo_clip(root, default_params.vendor, default_params.view, default_params.motion)
            dataset_source = "local KU Leuven dataset: default ESAOTE/A2C/normal sequence"
        except EchoDatasetError:
            if args.dataset is not None or args.all_dataset:
                raise
            print("Notice: real ultrasound archive not found; contract regression uses the built-in synthetic fixture.")
    if clip is None:
        clip = make_synthetic_contract_clip()
        dataset_source = "built-in synthetic contract fixture; not real KU Leuven data"
    audit = Audit()
    validate_explicit_ecg(audit)
    validate_contract(audit, clip)
    all_rows, failures, elapsed = [], [], None
    if args.all_dataset:
        all_rows, failures, elapsed = validate_all_dataset(audit, root)
    report = {
        "report": "motion-driven constraint pairing validation", "created_utc": datetime.now(timezone.utc).isoformat(),
        "software_version": __version__, "generator_version": GENERATOR_VERSION, "motion_pairing_version": MOTION_PAIRING_VERSION,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform()},
        "dataset_root_name": root.name if root is not None else "built-in synthetic contract fixture",
        "dataset_source": dataset_source,
        "checks_passed": sum(c["passed"] for c in audit.checks), "checks_total": len(audit.checks),
        "all_checks_pass": all(c["passed"] for c in audit.checks),
        "checks": audit.checks,
        "all_dataset": {
            "performed": bool(args.all_dataset), "sequence_count": len(all_rows),
            "passed_count": sum(row["overall_pass"] for row in all_rows), "failures": failures,
            "elapsed_s": elapsed, "rows": all_rows,
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Motion pairing validation: {report['checks_passed']}/{report['checks_total']} checks passed; versions app {__version__}, ECG {GENERATOR_VERSION}, motion {MOTION_PAIRING_VERSION}")
    for check in audit.checks:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['name']}" + (f" | {check['detail']}" if not check["passed"] else ""))
    if args.all_dataset:
        print(f"All real dataset: {len(all_rows)-len(failures)}/{len(all_rows)} sequences passed in {elapsed:.2f}s; failures={failures}")
        if all_rows:
            for key in ("top2_variance_explained", "loop_winding_turns", "raw_positive_angular_step_fraction", "isotonic_angular_residual_ratio", "rr_error_ms"):
                values = [row[key] for row in all_rows]
                print(f"  {key}: min={min(values):.6g}, max={max(values):.6g}")
    print(f"Report: {report_path}")
    if not report["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
