#!/usr/bin/env python3
"""Self-check for the synthetic echo–ECG time-overlay layer (v1.4.0).

Default: run deterministic contract checks and export one default paired sample
to a temporary directory (never ships raw public-dataset frames in the repo).
Optional ``--all-dataset``: load and pair every real sequence in the extracted
KU Leuven archive; this is slower because the arrays total about 2 GB.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from ecg_simulator import __version__  # noqa: E402
from ecg_simulator.echo_sync import (  # noqa: E402
    MOTIONS, PAIRED_VERSION, SCHEMA, VENDORS, VIEWS, PairingParams, export_paired_recording,
    find_dataset_root, frame_pair_table, load_and_pair, load_echo_clip, pair_echo_ecg, r_event_table,
)


def check_recording(recording, *, label="default"):
    fs = recording.ecg_params.fs
    fps = float(recording.params.echo_fps)
    clip = recording.clip
    n_expected = int(math.ceil(recording.duration_s * fs - 1e-12))
    checks = {}
    checks["duration"] = abs(recording.duration_s - clip.n_frames / fps) < 1e-12
    checks["samples_grid"] = (
        recording.time_s.shape == (n_expected,)
        and recording.amplitude_mv.shape == recording.time_s.shape
        and np.all(np.isfinite(recording.amplitude_mv))
        and np.allclose(np.diff(recording.time_s), 1.0 / fs, rtol=0, atol=1e-12)
    )
    checks["frame_grid"] = (
        recording.frame_times_s.shape == (clip.n_frames,)
        and recording.frame_times_s[0] == 0.0
        and np.allclose(recording.frame_times_s, np.arange(clip.n_frames) / fps, rtol=0, atol=1e-12)
    )
    anchor_error = abs(recording.achieved_anchor_time_s - recording.target_anchor_time_s)
    checks["anchor_time"] = (
        anchor_error <= 1e-6
        and recording.target_anchor_time_s == recording.params.anchor_frame / fps
        and recording.achieved_anchor_time_s < recording.duration_s
    )
    r = recording.r_peak_times_s
    checks["r_events"] = (
        r.size >= 1
        and bool(np.all(np.diff(r) > 0))
        and bool(np.all((r >= -1e-9) & (r < recording.duration_s - 1e-9)))
        and bool(np.all((recording.r_peak_sample_indices >= 0) & (recording.r_peak_sample_indices < n_expected)))
        and np.allclose(r, recording.r_peak_sample_indices / fs, rtol=0, atol=0.55 / fs)
    )
    pairs = frame_pair_table(recording)
    events = r_event_table(recording)
    checks["pair_table"] = len(pairs) == clip.n_frames and all(
        abs(row["ecg_time_s"] - row["echo_time_s"]) <= 0.5 / fs + 1e-12 for row in pairs
    )
    checks["event_table"] = len(events) == len(r) and sum(row["is_anchor_frame"] for row in events) == 1
    checks["rr_structure"] = all(
        (math.isnan(row["rr_phase"]) or 0.0 <= row["rr_phase"] <= 1.0) for row in pairs
    )
    expected_phase_rows = sum(
        sum(float(r[j]) <= float(t) < float(r[j + 1]) for j in range(len(r) - 1))
        for t in recording.frame_times_s
    )
    checks["rr_phase_between_events"] = (
        sum(not math.isnan(row["rr_phase"]) for row in pairs) == expected_phase_rows
    )
    if not all(checks.values()):
        raise AssertionError(f"{label}: failed checks: {[k for k, ok in checks.items() if not ok]}")
    return {
        "checks": checks,
        "frames": clip.n_frames,
        "shape_h_w": [clip.height, clip.width],
        "ecg_samples": int(recording.time_s.size),
        "r_events": int(r.size),
        "r_event_times_s": [float(x) for x in r],
        "anchor_target_s": float(recording.target_anchor_time_s),
        "anchor_achieved_s": float(recording.achieved_anchor_time_s),
        "anchor_abs_error_s": float(anchor_error),
    }


def run_checks(dataset, full_dataset=False):
    started = time.perf_counter()
    report = {
        "software_version": __version__,
        "paired_schema": SCHEMA,
        "paired_layer_version": PAIRED_VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "dataset_path": str(dataset),
        "tests": {},
    }
    tests = report["tests"]
    clip = load_echo_clip(dataset, "ESAOTE", "A2C", "normal")
    params = PairingParams()
    rec = pair_echo_ecg(clip, params)
    default = check_recording(rec)
    tests["default"] = default
    assert default["r_events"] == 3 and default["anchor_achieved_s"] == 0.0

    # Same parameters / seed are bit-reproducible; another seed changes the trajectory.
    rec_same = pair_echo_ecg(clip, params)
    tests["reproducibility"] = {
        "same_seed_arrays_equal": bool(np.array_equal(rec.time_s, rec_same.time_s)
                                         and np.array_equal(rec.amplitude_mv, rec_same.amplitude_mv)
                                         and np.array_equal(rec.r_peak_times_s, rec_same.r_peak_times_s)),
    }
    rec_other = pair_echo_ecg(clip, replace(params, seed=123))
    tests["reproducibility"]["different_seed_signal_differs"] = not bool(np.array_equal(rec.amplitude_mv, rec_other.amplitude_mv))

    # The ECG shifts as one clock; noise does not move fiducial R timestamps.
    rec_noise = pair_echo_ecg(clip, replace(params, noise_mv=0.02))
    noise_delta = np.abs(rec_noise.amplitude_mv - rec.amplitude_mv)
    tests["noise_before_shift"] = {
        "max_abs_delta_mv": float(noise_delta.max()),
        "within_0p02_mv": bool(noise_delta.max() <= 0.02 + 1e-9),
        "r_times_unchanged": bool(np.array_equal(rec_noise.r_peak_times_s, rec.r_peak_times_s)),
    }

    # Nonzero anchor, different rates and HRV.
    custom = replace(params, echo_fps=25.0, ecg_fs=1000, hr=75.0, hr_std=2.0,
                     noise_mv=0.01, seed=7, anchor_frame=13)
    rec_custom = pair_echo_ecg(clip, custom)
    tests["custom_nonzero_anchor"] = check_recording(rec_custom, label="custom")
    assert rec_custom.target_anchor_time_s == 13 / 25.0
    assert rec_custom.time_s.size == int(math.ceil(clip.n_frames / 25.0 * 1000))

    # Parameter validation must happen before reading/exporting anything.
    bad_cases = {
        "fps_too_low": PairingParams(echo_fps=1.0),
        "fps_too_high": PairingParams(echo_fps=121.0),
        "fps_nan": PairingParams(echo_fps=float("nan")),
        "fps_bool": PairingParams(echo_fps=True),
        "anchor_negative": PairingParams(anchor_frame=-1),
        "anchor_float": PairingParams(anchor_frame=1.0),
        "anchor_bool": PairingParams(anchor_frame=True),
        "sequence_mismatch": PairingParams(vendor="ESAOTE", view="A2C", motion="lcx"),
        "ecg_fs_too_low": PairingParams(ecg_fs=50),
        "hr_too_low": PairingParams(hr=10),
    }
    rejected = {}
    for name, bad in bad_cases.items():
        try:
            pair_echo_ecg(clip, bad)
        except ValueError:
            rejected[name] = True
        else:
            rejected[name] = False
    tests["invalid_inputs_rejected"] = rejected

    # Whole-file contract: export and read back independently.
    with tempfile.TemporaryDirectory(prefix="paired_validation_") as tmp:
        out = Path(tmp)
        metadata = export_paired_recording(out, rec)
        frames = np.load(out / "echo_frames.npy")
        # NpzFile keeps its archive handle open on Windows; close it before TemporaryDirectory cleanup.
        with np.load(out / "echo_ground_truth.npz") as archive:
            gt = {key: archive[key] for key in ("points_xyz", "segment_labels", "x_coords", "y_coords")}
        ecg = np.load(out / "ecg.npy")
        with (out / "r_events.csv").open(encoding="utf-8") as f:
            rrows = list(csv.DictReader(f))
        with (out / "sync_pairs.csv").open(encoding="utf-8") as f:
            prows = list(csv.DictReader(f))
        with (out / "ecg.csv").open(encoding="utf-8") as f:
            erows = list(csv.DictReader(f))
        exported_names = [
            "echo_frames.npy", "echo_ground_truth.npz", "ecg.npy", "ecg.csv", "r_events.csv",
            "sync_pairs.csv", "sync_overview.png", "metadata.json",
        ]
        tests["export_contract"] = {
            "files_present": all((out / name).is_file() and (out / name).stat().st_size > 0 for name in exported_names),
            "raw_echo_roundtrip_exact": bool(frames.dtype == np.uint8 and np.array_equal(frames, clip.frames)),
            "ground_truth_roundtrip_exact": bool(np.array_equal(gt["points_xyz"], clip.points_xyz)
                                                  and np.array_equal(gt["segment_labels"], clip.segment_labels)
                                                  and np.array_equal(gt["x_coords"], clip.x_coords)
                                                  and np.array_equal(gt["y_coords"], clip.y_coords)),
            "ecg_npy_float32_shape_n_2": bool(ecg.dtype == np.float32 and ecg.shape == (rec.time_s.size, 2)),
            "r_rows": len(rrows),
            "pair_rows": len(prows),
            "ecg_csv_rows": len(erows),
            "csv_amplitude_max_abs_error_mv": max(abs(float(row["amplitude_mv"]) - float(a)) for row, a in zip(erows, rec.amplitude_mv)),
            "metadata_counts": metadata["counts"],
            "metadata_echo": {
                key: metadata["echo"][key] for key in (
                    "points_per_frame", "ground_truth_complete_points_first_frame", "ground_truth_nan_values_all_frames",
                )
            },
            "metadata_alignment_anchor_error_s": abs(metadata["alignment"]["achieved_r_time_s"] - metadata["alignment"]["target_r_time_s"]),
        }
        assert tests["export_contract"]["files_present"] and tests["export_contract"]["raw_echo_roundtrip_exact"]
        assert tests["export_contract"]["ground_truth_roundtrip_exact"] and tests["export_contract"]["ecg_npy_float32_shape_n_2"]
        assert len(rrows) == rec.r_peak_times_s.size and len(prows) == clip.n_frames and len(erows) == rec.time_s.size
        assert tests["export_contract"]["csv_amplitude_max_abs_error_mv"] < 1e-8

    if full_dataset:
        full_started = time.perf_counter()
        sequences = []
        nan_by_sequence = {}
        r_count_hist = {}
        point_counts = set()
        first_complete = True
        labels_all = set()
        dims = set()
        for vendor in VENDORS:
            for view in VIEWS:
                for motion in MOTIONS:
                    c = load_echo_clip(dataset, vendor, view, motion)
                    p = PairingParams(vendor=vendor, view=view, motion=motion)
                    rr = pair_echo_ecg(c, p)
                    n_expected = int(math.ceil(rr.duration_s * p.ecg_fs - 1e-12))
                    if rr.time_s.size != n_expected or rr.frame_times_s.size != c.n_frames:
                        raise AssertionError(f"grid mismatch: {vendor}/{view}/{motion}")
                    if abs(rr.achieved_anchor_time_s - rr.target_anchor_time_s) > 1e-6:
                        raise AssertionError(f"anchor mismatch: {vendor}/{view}/{motion}")
                    if not (rr.r_peak_times_s.size >= 1 and np.all(np.diff(rr.r_peak_times_s) > 0)):
                        raise AssertionError(f"R ordering: {vendor}/{view}/{motion}")
                    if not np.all(np.isfinite(rr.amplitude_mv)):
                        raise AssertionError(f"nonfinite ECG: {vendor}/{view}/{motion}")
                    nan_values = int(np.isnan(c.points_xyz).sum())
                    first_complete = first_complete and not bool(np.isnan(c.points_xyz[0]).any())
                    if nan_values:
                        nan_by_sequence[f"{vendor}/{view}/{motion}"] = nan_values
                    n_r = int(rr.r_peak_times_s.size)
                    r_count_hist[str(n_r)] = r_count_hist.get(str(n_r), 0) + 1
                    labels_all.update(int(v) for v in np.unique(c.segment_labels))
                    point_counts.add(c.n_points)
                    dims.add((c.n_frames, c.height, c.width))
                    sequences.append({"sequence": f"{vendor}/{view}/{motion}", "frames": c.n_frames, "shape_h_w": [c.height, c.width], "r_in_window": n_r})
        tests["all_dataset"] = {
            "sequences_loaded_and_paired": len(sequences),
            "errors": 0,
            "frame_shapes_unique_count": len(dims),
            "frame_count_range": [min(c[0] for c in dims), max(c[0] for c in dims)],
            "points_per_frame": sorted(point_counts),
            "segment_labels": sorted(labels_all),
            "r_events_default_settings_histogram": r_count_hist,
            "sequences_with_legacy_ground_truth_nan": len(nan_by_sequence),
            "legacy_gt_nan_values_total": int(sum(nan_by_sequence.values())),
            "first_anchor_frame_has_complete_gt_for_all": first_complete,
            "nan_values_by_sequence": nan_by_sequence,
            "elapsed_s": round(time.perf_counter() - full_started, 2),
        }
        assert len(sequences) == 105 and labels_all == {1, 2, 3, 4, 5, 6}
        assert all(rejected.values())

    report["all_checks_passed"] = all(tests["invalid_inputs_rejected"].values()) and tests["reproducibility"]["same_seed_arrays_equal"]
    report["elapsed_s"] = round(time.perf_counter() - started, 2)
    report["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--all-dataset", action="store_true", help="also load and pair all 105 real sequences")
    parser.add_argument("--report", type=Path, default=HERE / "docs" / "paired_validation_report.json")
    args = parser.parse_args()
    dataset = find_dataset_root(args.dataset)
    report = run_checks(dataset, full_dataset=args.all_dataset)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Paired validation: {'PASS' if report['all_checks_passed'] else 'FAIL'} in {report['elapsed_s']} s")
    print(f"Report: {args.report}")
    if "all_dataset" in report["tests"]:
        x = report["tests"]["all_dataset"]
        print(f"Real archive: {x['sequences_loaded_and_paired']} sequences loaded and paired; errors={x['errors']}; NaN-bearing ground truth sequences={x['sequences_with_legacy_ground_truth_nan']} (preserved, handled in UI)")
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
