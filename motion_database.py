#!/usr/bin/env python3
"""Build and verify the derived 105-sequence constrained echo/ECG database.

The raw KU Leuven archive stays at its original location.  Each case directory
contains its own synthetic ECG, motion phase, frame/time associations, R-event
table and provenance; no patient ECG is implied and raw B-mode frames are not
duplicated.  This module is also usable without Tk or Matplotlib imports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .ecgsyn import GENERATOR_VERSION
from .echo_sync import DEFAULT_DATASET_DIR, EchoDatasetError, find_dataset_root, load_echo_clip
from .motion_pairing import (
    MOTION_PAIRING_VERSION, QUALITY_GATES, MotionDrivenRecording, MotionPairParams,
    pair_motion_to_ecg,
)

DATABASE_SCHEMA = "paired_echo_ecg_database/v1"
DATABASE_VERSION = "1.0.0"
SIGNAL_FILE = "paired_signals.npz"
EXPECTED_CASES = 105

PARAMETER_DEFAULTS = {
    "loop_duration_s": 1.0,
    "ecg_fs": 500,
    "noise_mv": 0.02,
    "base_seed": 1,
    "seed_mode": "per_sequence",
}

CSV_FIELDS = [
    "case_id", "vendor", "view", "motion", "source_relpath",
    "n_frames", "height", "width", "n_complete_points", "top2_variance_explained",
    "loop_winding_turns", "positive_step_fraction", "isotonic_residual_ratio", "radius_cv",
    "motion_quality_pass", "loop_duration_s_requested", "loop_duration_s_realised",
    "ecg_fs", "noise_mv", "seed", "ecg_samples", "r_event_count", "r0_sample", "r1_sample",
    "rr_quantization_error_ms", "playback_fps", "validation_pass", "signal_sha256",
    "ecg_waveform_sha256",
]


def _dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def discover_sequences(root: str | os.PathLike) -> list[tuple[str, str, str]]:
    """Return all physical `<vendor>/<view>/<motion>` sequences in stable order."""
    resolved = find_dataset_root(root)
    data_dir = resolved / "data"
    sequences = []
    for marker in sorted(data_dir.glob("*/*/*/im_sim.mat")):
        folder = marker.parent
        if all((folder / name).is_file() for name in ("ground_truth.mat", "info.mat")):
            sequences.append(tuple(folder.relative_to(data_dir).parts))
    if not sequences:
        raise EchoDatasetError(f"没有在 {data_dir} 发现完整超声序列")
    return sorted(sequences)


def _row_from_case(meta: dict[str, Any]) -> dict[str, Any]:
    p, d, v = meta["params"], meta["motion_diagnostics"], meta["validation"]
    rr = meta["counts"]
    return {
        "case_id": meta["case_id"], "vendor": p["vendor"], "view": p["view"], "motion": p["motion"],
        "source_relpath": meta["source_relpath"],
        "n_frames": meta["clip_shape"]["frames"], "height": meta["clip_shape"]["height"], "width": meta["clip_shape"]["width"],
        "n_complete_points": d["complete_trajectory_slots"],
        "top2_variance_explained": d["top2_variance_explained"],
        "loop_winding_turns": d["loop_winding_turns"],
        "positive_step_fraction": d["raw_positive_angular_step_fraction"],
        "isotonic_residual_ratio": d["isotonic_angular_residual_ratio"],
        "radius_cv": d["radius_cv"], "motion_quality_pass": d["quality_pass"],
        "loop_duration_s_requested": p["loop_duration_s"],
        "loop_duration_s_realised": v["realised_ecg_cycle_duration_s"],
        "ecg_fs": p["ecg_fs"], "noise_mv": p["noise_mv"], "seed": p["seed"],
        "ecg_samples": rr["ecg_samples"], "r_event_count": rr["r_events"],
        "r0_sample": v["r_sample_indices"][0], "r1_sample": v["r_sample_indices"][1],
        "rr_quantization_error_ms": v["rr_max_abs_error_ms"],
        "playback_fps": v["playback_fps_selected_for_clip"],
        "validation_pass": meta["validation_pass"], "signal_sha256": meta["files"][SIGNAL_FILE]["sha256"],
        "ecg_waveform_sha256": meta["files"][SIGNAL_FILE]["ecg_waveform_sha256"],
    }


def _write_case(
    case_dir: Path, meta: dict[str, Any], rec: MotionDrivenRecording,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=False)
    arrays = {
        "ecg_time_s": rec.time_s.astype(np.float64),
        "ecg_amplitude_mv": rec.amplitude_mv.astype(np.float64),
        "mechanical_phase_at_ecg": rec.mechanical_phase_at_ecg.astype(np.float64),
        "frame_times_s": rec.frame_times_s.astype(np.float64),
        "mechanical_phase_at_frames": rec.mechanical_phase_at_frames.astype(np.float64),
        "r_sample_indices": np.asarray(rec.r_sample_indices, dtype=np.int64),
        "r_peak_times_s": np.asarray(rec.r_peak_times_s, dtype=np.float64),
        "r_peak_amplitudes_mv": np.asarray(rec.r_peak_amplitudes_mv, dtype=np.float64),
        "pairs": np.asarray(rec.pairs, dtype=np.float64),
    }
    signal_path = case_dir / SIGNAL_FILE
    np.savez_compressed(signal_path, **arrays)
    meta["files"][SIGNAL_FILE] = {
        "sha256": hashlib.sha256(signal_path.read_bytes()).hexdigest(),
        "ecg_waveform_sha256": hashlib.sha256(np.ascontiguousarray(rec.amplitude_mv, dtype="<f8").tobytes()).hexdigest(),
        "bytes": signal_path.stat().st_size,
        "columns": {
            "ecg_time_s": "(ecg_samples,) s", "ecg_amplitude_mv": "(ecg_samples,) synthetic mV",
            "mechanical_phase_at_ecg": "(ecg_samples,) interpolated p in [0,1]",
            "frame_times_s": "(n_frames,) s", "mechanical_phase_at_frames": "(n_frames,) p in [0,1]",
            "r_sample_indices": "(2,) int64", "r_peak_times_s": "(2,) s",
            "r_peak_amplitudes_mv": "(2,) synthetic mV", "pairs": "(ecg_samples,2) [time_s, mechanical_phase]",
        },
    }
    r_rows = []
    for j, (t, idx, amp, phase) in enumerate(zip(
        rec.r_peak_times_s, rec.r_sample_indices, rec.r_peak_amplitudes_mv, rec.validation["r_phases"],
    )):
        r_rows.append({
            "event_index": j, "time_s": f"{t:.9f}", "sample_index": int(idx),
            "amplitude_mv": f"{amp:.9f}", "mechanical_phase": f"{phase:.9f}",
            "rr_since_previous_s": "" if j == 0 else f"{t - rec.r_peak_times_s[j - 1]:.9f}",
        })
    _write_csv(case_dir / "r_events.csv", r_rows, [
        "event_index", "time_s", "sample_index", "amplitude_mv", "mechanical_phase", "rr_since_previous_s",
    ])
    frame_rows = []
    for k, (t, phase) in enumerate(zip(rec.frame_times_s, rec.mechanical_phase_at_frames)):
        near = int(np.argmin(np.abs(rec.time_s - t)))
        frame_rows.append({
            "frame_index": k, "frame_time_s": f"{t:.9f}", "mechanical_phase": f"{phase:.9f}",
            "nearest_ecg_sample": near, "nearest_ecg_time_s": f"{rec.time_s[near]:.9f}",
            "ecg_amplitude_mv": f"{rec.amplitude_mv[near]:.9f}",
            "sample_time_error_s": f"{rec.time_s[near] - t:.9f}",
        })
    _write_csv(case_dir / "frame_pairs.csv", frame_rows, [
        "frame_index", "frame_time_s", "mechanical_phase", "nearest_ecg_sample",
        "nearest_ecg_time_s", "ecg_amplitude_mv", "sample_time_error_s",
    ])
    meta["files"]["r_events.csv"] = {"bytes": (case_dir / "r_events.csv").stat().st_size}
    meta["files"]["frame_pairs.csv"] = {"bytes": (case_dir / "frame_pairs.csv").stat().st_size}
    _dump_json(case_dir / "case.json", meta)


def _summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["vendor"], []).append(row)
    out = []
    for vendor, items in sorted(groups.items()):
        energies = [x["top2_variance_explained"] for x in items]
        winding = [x["loop_winding_turns"] for x in items]
        out.append({
            "vendor": vendor, "cases": len(items), "passed": sum(bool(x["validation_pass"]) for x in items),
            "top2_min": min(energies), "top2_median": float(np.median(energies)), "top2_max": max(energies),
            "winding_min": min(winding), "winding_median": float(np.median(winding)), "winding_max": max(winding),
            "frames_min": min(x["n_frames"] for x in items), "frames_max": max(x["n_frames"] for x in items),
        })
    return out


def _plot_database_overview(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vendors = sorted({r["vendor"] for r in rows})
    palette = dict(zip(vendors, ("#2563EB", "#EA580C", "#059669", "#9333EA", "#DC2626", "#0891B2", "#CA8A04", "#DB2777")))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), dpi=150)
    fig.patch.set_facecolor("white")
    counts = [(v, sum(r["vendor"] == v for r in rows)) for v in vendors]
    axes[0, 0].barh([v for v, _ in counts], [n for _, n in counts], color=[palette[v] for v in vendors], alpha=.88)
    for y, (v, n) in enumerate(counts):
        axes[0, 0].text(n + .25, y, str(n), va="center", fontsize=9)
    axes[0, 0].set_title("A. Sequences per vendor", loc="left", fontweight="bold")
    axes[0, 0].set_xlabel("Independent paired records")
    axes[0, 0].set_xlim(0, max(n for _, n in counts) + 4)
    axes[0, 0].grid(axis="x", alpha=.2)
    energies = [100 * r["top2_variance_explained"] for r in rows]
    axes[0, 1].hist(energies, bins=np.arange(95.5, 100.01, .25), color="#0F766E", edgecolor="white")
    axes[0, 1].axvline(100 * QUALITY_GATES["min_top2_variance_explained"], color="#DC2626", ls="--", lw=1.5, label="Rule gate 90%")
    axes[0, 1].set_title("B. Motion captured by top two components", loc="left", fontweight="bold")
    axes[0, 1].set_xlabel("Variance explained (%)"); axes[0, 1].set_ylabel("Sequences")
    axes[0, 1].legend(fontsize=8, loc="upper left"); axes[0, 1].grid(axis="y", alpha=.2)
    turns = [r["loop_winding_turns"] for r in rows]
    axes[1, 0].hist(turns, bins=12, color="#7C3AED", edgecolor="white")
    axes[1, 0].axvline(QUALITY_GATES["min_loop_winding_turns"], color="#DC2626", ls="--", lw=1.3, label="Accepted band")
    axes[1, 0].axvline(QUALITY_GATES["max_loop_winding_turns"], color="#DC2626", ls="--", lw=1.3)
    axes[1, 0].set_title("C. Raw trajectory winding", loc="left", fontweight="bold")
    axes[1, 0].set_xlabel("Turns per sequence"); axes[1, 0].set_ylabel("Sequences")
    axes[1, 0].legend(fontsize=8, loc="upper left"); axes[1, 0].grid(axis="y", alpha=.2)
    for v in vendors:
        rs = [r for r in rows if r["vendor"] == v]
        axes[1, 1].scatter([100 * r["top2_variance_explained"] for r in rs], [r["loop_winding_turns"] for r in rs],
                           s=26, color=palette[v], alpha=.85, label=v, edgecolors="white", linewidths=.35)
    axes[1, 1].set_title("D. Quality space: all cases pass the fixed gates", loc="left", fontweight="bold")
    axes[1, 1].set_xlabel("Top-two variance explained (%)"); axes[1, 1].set_ylabel("Winding (turns)")
    axes[1, 1].grid(alpha=.2); axes[1, 1].legend(fontsize=7, ncol=2, loc="lower left")
    fig.suptitle(f"Paired echo–ECG database · {len(rows)} independently constrained synthetic records",
                 x=.065, ha="left", fontsize=16, fontweight="bold", color="#0B1F3A")
    fig.text(.065, .925, "KU Leuven motion ground truth → mechanical phase → per-sequence RR-constrained ECGSYN · Not patient ECG or clinical ground truth",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=(0.01, .01, .99, .91))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def build_database(
    dataset: str | os.PathLike,
    output_dir: str | os.PathLike,
    *, loop_duration_s: float = 1.0, ecg_fs: int = 500, noise_mv: float = 0.02,
    base_seed: int = 1, seed_mode: str = "per_sequence", expected_count: int | None = EXPECTED_CASES,
    draw_overview: bool = True, progress=None,
) -> dict[str, Any]:
    """Generate independent constrained signals for every real sequence.

    A failure in one case is captured in the manifest; it does not silently turn
    into a success or stop the remaining cases.  Output is published by rename.
    """
    if seed_mode not in ("per_sequence", "fixed"):
        raise ValueError("seed_mode must be 'per_sequence' or 'fixed'")
    root = find_dataset_root(dataset)
    output = Path(output_dir).expanduser().resolve()
    staging = output.parent / (output.name + ".building")
    if output.exists() or staging.exists():
        raise FileExistsError(f"输出目录或临时目录已存在；请换目录或先确认后移走：{output}")
    sequences = discover_sequences(root)
    if expected_count is not None and len(sequences) != expected_count:
        raise EchoDatasetError(f"期望 {expected_count} 条真实序列，实际发现 {len(sequences)} 条")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=False, exist_ok=False)
    cases_dir = staging / "cases"; cases_dir.mkdir()
    started = time.perf_counter(); rows: list[dict[str, Any]] = []; failures: list[dict[str, str]] = []
    for ordinal, (vendor, view, motion) in enumerate(sequences, 1):
        case_id = f"case_{ordinal:03d}"
        seed = base_seed + ordinal - 1 if seed_mode == "per_sequence" else base_seed
        params = MotionPairParams(vendor=vendor, view=view, motion=motion, loop_duration_s=loop_duration_s,
                                  ecg_fs=ecg_fs, noise_mv=noise_mv, seed=seed)
        try:
            clip = load_echo_clip(root, vendor, view, motion)
            rec = pair_motion_to_ecg(clip, params)
            source_relpath = "/".join(("data", vendor, view, motion))
            meta: dict[str, Any] = {
                "schema": DATABASE_SCHEMA, "database_version": DATABASE_VERSION, "case_id": case_id,
                "ordinal": ordinal, "source_relpath": source_relpath,
                "source_provenance": "KU Leuven public simulated echocardiography archive; synthetic motion ground truth, not a patient ECG recording",
                "source_files": {name: {"relpath": f"{source_relpath}/{name}", "bytes": (root / source_relpath / name).stat().st_size}
                                 for name in ("im_sim.mat", "ground_truth.mat", "info.mat")},
                "clip_shape": {"frames": clip.n_frames, "height": clip.height, "width": clip.width},
                "params": asdict(params),
                "ecg_config": {"model": "ECGSYN", "generator_version": GENERATOR_VERSION, "mode": "explicit one-interval RR schedule for current cycle",
                               "morphology_note": "ECG morphology is independently synthesized; motion constrains loop duration and R boundaries, not P/QRS/T shape"},
                "motion_diagnostics": rec.motion.diagnostics, "validation_pass": rec.validation["overall_pass"],
                "validation": rec.validation, "counts": {"ecg_samples": len(rec.time_s), "r_events": len(rec.r_sample_indices)},
                "signal_interpretation": "controlled synthetic experimental fixture; prescribed timing, not measured electromechanical delay",
                "morphology_note": "The explicit-RR ECGSYN base morphology is deterministic. A positive noise_mv with per-sequence seeds supplies a distinct bounded additive waveform perturbation per case; the motion trajectory controls timing and phase, not the ECG morphology.",
                "files": {}, "software": {"app": __version__, "motion_pairing": MOTION_PAIRING_VERSION},
            }
            _write_case(cases_dir / case_id, meta, rec)
            row = _row_from_case(meta); rows.append(row)
            if progress:
                progress(f"[{ordinal:03d}/{len(sequences):03d}] {case_id} {vendor}/{view}/{motion} "
                         f"frames={clip.n_frames} samples={len(rec.time_s)} R={len(rec.r_sample_indices)} RR_err_ms={rec.validation['rr_max_abs_error_ms']:.6f}")
        except Exception as exc:
            failures.append({"ordinal": ordinal, "vendor": vendor, "view": view, "motion": motion,
                             "error_type": type(exc).__name__, "error": str(exc)})
            if progress:
                progress(f"[{ordinal:03d}/{len(sequences):03d}] FAILED {vendor}/{view}/{motion}: {type(exc).__name__}: {exc}")
    _write_csv(staging / "manifest.csv", rows, CSV_FIELDS)
    vendor_summary = _summary_rows(rows)
    _write_csv(staging / "summary_by_vendor.csv", vendor_summary, list(vendor_summary[0]) if vendor_summary else ["vendor"])
    _dump_json(staging / "failures.json", failures)
    elapsed = time.perf_counter() - started
    def extent(label):
        values = [float(r[label]) for r in rows]
        return {"min": min(values), "max": max(values), "median": float(np.median(values))} if values else None
    manifest: dict[str, Any] = {
        "schema": DATABASE_SCHEMA, "database_version": DATABASE_VERSION, "status": "complete" if not failures and len(rows) == len(sequences) else "partial_or_failed",
        "dataset_root_name": root.name, "expected_sequences": len(sequences), "successful_cases": len(rows), "failed_cases": len(failures),
        "parameters": {"loop_duration_s": loop_duration_s, "ecg_fs": ecg_fs, "noise_mv": noise_mv, "base_seed": base_seed, "seed_mode": seed_mode},
        "interpretation": "Each case is independently generated from its own motion-ground-truth trajectory. A separate synthetic ECG is not a patient measurement; the period is prescribed and only timing/R-boundary closure is enforced.",
        "signal_generation": "Deterministic explicit-RR ECGSYN base; per-sequence RNG seeds perturb the signal only when noise_mv > 0. With noise_mv == 0 and seed_mode == per_sequence the waveforms are intentionally identical at fixed timing; this is not treated as 105 distinct morphologies.",
        "raw_frames_packaging": "not duplicated; source_relpath and the original public archive remain authoritative for B-mode pixel data",
        "software": {"app": __version__, "motion_pairing": MOTION_PAIRING_VERSION, "ecg_generator": GENERATOR_VERSION, "database_builder": DATABASE_VERSION},
        "quality_gates": dict(QUALITY_GATES),
        "metrics": {k: extent(k) for k in ("top2_variance_explained", "loop_winding_turns", "positive_step_fraction", "isotonic_residual_ratio", "radius_cv", "rr_quantization_error_ms", "n_frames", "ecg_samples")},
        "cases": rows, "failures": failures, "summary_by_vendor": vendor_summary, "build_wall_time_s": elapsed,
    }
    if draw_overview and rows:
        _plot_database_overview(staging / "database_overview.png", rows)
        manifest["overview"] = "database_overview.png"
    _dump_json(staging / "manifest.json", manifest)
    (staging / "README.md").write_text(
        "# Paired Echo–ECG Database (derived signals)\n\n"
        f"Schema `{DATABASE_SCHEMA}`, database version `{DATABASE_VERSION}`; {len(rows)} successful, {len(failures)} failed.\n\n"
        "Each `cases/case_###/paired_signals.npz` belongs to exactly one KU Leuven simulated ultrasound sequence. "
        "It contains that sequence's own motion phase, a separately synthesized ECGSYN signal constrained at the cycle R boundaries, and shared-time associations. "
        "The raw B-mode pixels are referenced by `case.json.source_files` and are not copied into this derived release.\n\n"
        "Inspect `manifest.json`, `manifest.csv`, `failures.json`, `summary_by_vendor.csv`, and `verification_report.json`. "
        "The ECG is synthetic. `T_loop` is a prescribed experimental cycle time, not a measured patient heart rate; these are not real electrical–mechanical recordings or clinical ground truth. "
        f"The deterministic base ECG is shared across this timing-only baseline; with `noise_mv={noise_mv}` and per-sequence seeds, each case has its own bounded additive-noise waveform. The motion-derived part is the phase trajectory and timing, not a patient-specific P/QRS/T morphology.\n",
        encoding="utf-8",
    )
    os.replace(staging, output)
    manifest["output_dir"] = str(output)
    return manifest


def _diff_summary(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def verify_database(
    database_dir: str | os.PathLike, *, dataset: str | os.PathLike | None = None,
    expected_count: int | None = EXPECTED_CASES, write_report: bool = True, progress=None,
) -> dict[str, Any]:
    """Independently inspect every artifact; optionally recompute from real raw data."""
    database = Path(database_dir).expanduser().resolve()
    manifest_path = database / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    root = find_dataset_root(dataset) if dataset is not None else None
    if manifest.get("schema") != DATABASE_SCHEMA:
        errors.append("manifest schema mismatch")
    cases = manifest.get("cases", [])
    if expected_count is not None and manifest.get("successful_cases") != expected_count:
        errors.append(f"expected {expected_count} successful cases, got {manifest.get('successful_cases')}")
    if manifest.get("failed_cases") or manifest.get("failures"):
        errors.append(f"{manifest.get('failed_cases', 0)} cases failed during build")
    if len({r["case_id"] for r in cases}) != len(cases):
        errors.append("duplicate case ids")
    details = []; total_checks = passed_checks = 0; max_numeric_diff = 0.0
    start = time.perf_counter()
    for row in cases:
        checks: dict[str, bool] = {}
        case_dir = database / "cases" / row["case_id"]
        try:
            meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
            with np.load(case_dir / SIGNAL_FILE, allow_pickle=False) as z:
                arrays = {k: z[k].copy() for k in z.files}
            required = {"ecg_time_s", "ecg_amplitude_mv", "mechanical_phase_at_ecg", "frame_times_s",
                        "mechanical_phase_at_frames", "r_sample_indices", "r_peak_times_s", "r_peak_amplitudes_mv", "pairs"}
            checks["required_arrays_present"] = set(arrays) == required
            amp = arrays["ecg_amplitude_mv"]; et = arrays["ecg_time_s"]; p = arrays["mechanical_phase_at_ecg"]
            ft = arrays["frame_times_s"]; fp = arrays["mechanical_phase_at_frames"]; ri = arrays["r_sample_indices"]
            fs = float(meta["params"]["ecg_fs"]); n = len(et); m = len(ft); T = float(meta["validation"]["realised_ecg_cycle_duration_s"])
            checks["shapes_and_dtypes"] = (
                arrays["ecg_time_s"].shape == (n,) and amp.shape == (n,) and p.shape == (n,) and arrays["pairs"].shape == (n, 2)
                and arrays["mechanical_phase_at_frames"].shape == (m,) and ri.shape == (2,)
                and arrays["r_peak_times_s"].shape == (2,) and arrays["r_peak_amplitudes_mv"].shape == (2,)
                and np.issubdtype(ri.dtype, np.integer)
            )
            checks["arrays_finite"] = all(np.all(np.isfinite(arrays[k])) for k in required)
            checks["shared_time_sampling"] = bool(n == int(meta["counts"]["ecg_samples"]) and np.allclose(np.diff(et), 1.0 / fs, rtol=0, atol=1e-12)
                                                   and np.allclose(et, np.arange(n) / fs, rtol=0, atol=1e-12))
            checks["frame_time_axis"] = bool(m == meta["clip_shape"]["frames"] and np.allclose(ft, np.linspace(0.0, T, m), rtol=0, atol=1e-12))
            checks["r_boundaries"] = bool(np.array_equal(ri, [0, n - 1]) and np.allclose(arrays["r_peak_times_s"], [0.0, et[-1]], rtol=0, atol=1e-12)
                                           and et[-1] == T and abs(T - float(meta["params"]["loop_duration_s"])) <= 1.0 / fs + 1e-12)
            checks["phase_endpoints"] = bool(fp[0] == 0.0 and fp[-1] == 1.0 and p[0] == 0.0 and p[-1] == 1.0 and fp.min() >= 0.0 and fp.max() <= 1.0)
            checks["phase_monotone"] = bool(np.all(np.diff(fp) >= -1e-12) and np.all(np.diff(p) >= 0.0))
            checks["r_locked_to_mechanical_endpoints"] = bool(np.allclose(p[ri], [0.0, 1.0], rtol=0, atol=1e-12)
                                                               and meta["validation"]["r_sample_indices"] == [int(ri[0]), int(ri[1])])
            checks["pairs_match_signal"] = bool(np.allclose(arrays["pairs"], np.column_stack((et, p)), rtol=0, atol=1e-12))
            checks["rr_error_within_one_sample"] = bool(meta["validation"]["rr_max_abs_error_ms"] <= 1000.0 / fs + 1e-9 and row["rr_quantization_error_ms"] <= 1000.0 / fs + 1e-9)
            checks["quality_gates_and_validation"] = bool(meta["validation_pass"] is True and meta["validation"]["overall_pass"] is True and meta["motion_diagnostics"]["quality_pass"] is True)
            checks["artifact_checksum"] = hashlib.sha256((case_dir / SIGNAL_FILE).read_bytes()).hexdigest() == meta["files"][SIGNAL_FILE]["sha256"] == row["signal_sha256"]
            checks["waveform_content_hash"] = hashlib.sha256(np.ascontiguousarray(amp, dtype="<f8").tobytes()).hexdigest() == meta["files"][SIGNAL_FILE]["ecg_waveform_sha256"] == row["ecg_waveform_sha256"]
            checks["manifest_row_matches_case"] = all(str(row[k]) == str(_row_from_case(meta)[k]) for k in CSV_FIELDS)
            checks["r_amplitudes_match_ecg"] = bool(np.allclose(arrays["r_peak_amplitudes_mv"], amp[ri], rtol=0, atol=1e-12))
            checks["csv_artifacts_present"] = all((case_dir / name).is_file() and (case_dir / name).stat().st_size > 0 for name in ("frame_pairs.csv", "r_events.csv"))
            if root is not None:
                # Independent fresh read of the raw archive and deterministic recomputation.
                clip = load_echo_clip(root, meta["params"]["vendor"], meta["params"]["view"], meta["params"]["motion"])
                rec = pair_motion_to_ecg(clip, MotionPairParams(**meta["params"]))
                checks["source_shape_matches"] = bool((clip.n_frames, clip.height, clip.width) == (meta["clip_shape"]["frames"], meta["clip_shape"]["height"], meta["clip_shape"]["width"]))
                diffs = {
                    "ecg_amplitude_mv": _diff_summary(amp, rec.amplitude_mv), "mechanical_phase_at_frames": _diff_summary(fp, rec.mechanical_phase_at_frames),
                    "mechanical_phase_at_ecg": _diff_summary(p, rec.mechanical_phase_at_ecg),
                }
                local_max = max(diffs.values())
                max_numeric_diff = max(max_numeric_diff, local_max)
                checks["recomputed_from_real_source"] = bool(rec.validation["overall_pass"] and np.array_equal(ri, rec.r_sample_indices)
                                                             and local_max <= 1e-12 and arrays["r_peak_times_s"].tolist() == rec.r_peak_times_s.tolist())
        except Exception as exc:
            checks["case_loads_without_error"] = False
            errors.append(f"{row['case_id']}: {type(exc).__name__}: {exc}")
        total_checks += len(checks); n_pass = sum(int(bool(v)) for v in checks.values()); passed_checks += n_pass
        if not all(checks.values()):
            errors.append(f"{row['case_id']}: failed checks {[k for k, v in checks.items() if not v]}")
        details.append({"case_id": row["case_id"], "vendor": row["vendor"], "view": row["view"], "motion": row["motion"],
                        "checks_passed": n_pass, "checks_total": len(checks), "pass": all(checks.values()), "checks": checks})
        if progress:
            progress(f"[verify {row['case_id']}] {n_pass}/{len(checks)} {'PASS' if all(checks.values()) else 'FAIL'}")
    unique_waveforms = len({r["ecg_waveform_sha256"] for r in cases})
    params = manifest.get("parameters", {})
    uniqueness_expected = bool(params.get("noise_mv", 0.0) > 0.0 and params.get("seed_mode") == "per_sequence")
    if uniqueness_expected and unique_waveforms != len(cases):
        errors.append(f"expected a distinct additive-noise waveform for every case, got {unique_waveforms}/{len(cases)}")
    report: dict[str, Any] = {
        "schema": DATABASE_SCHEMA, "database_version": manifest.get("database_version"), "verifier_version": DATABASE_VERSION,
        "software": {"app": __version__, "motion_pairing": MOTION_PAIRING_VERSION, "ecg_generator": GENERATOR_VERSION},
        "database_dir_name": database.name, "cases_expected": expected_count if expected_count is not None else manifest.get("expected_sequences"),
        "cases_declared_successful": manifest.get("successful_cases"), "cases_verified": len(details),
        "source_recompute_performed": root is not None, "source_dataset_name": root.name if root is not None else None,
        "checks_total": total_checks, "checks_passed": passed_checks, "max_numeric_difference_on_recompute": max_numeric_diff if root is not None else None,
        "unique_ecg_waveforms": unique_waveforms, "distinct_waveforms_expected": uniqueness_expected,
        "all_cases_passed": bool(not errors and details and passed_checks == total_checks and len(details) == manifest.get("successful_cases")
                                 and (expected_count is None or len(details) == expected_count)),
        "errors": errors, "wall_time_s": time.perf_counter() - start,
        "check_scope": "Fresh raw-data recomputation plus artifact consistency" if root is not None else "Artifact/schema self-consistency only; source recomputation not requested",
        "cases": details,
    }
    if write_report:
        _dump_json(database / "verification_report.json", report)
    return report


def _progress_stdout(message: str) -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify the per-sequence constrained echo/ECG database")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="generate one constrained synthetic signal per raw sequence")
    b.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    b.add_argument("--out", required=True)
    b.add_argument("--period", type=float, default=PARAMETER_DEFAULTS["loop_duration_s"])
    b.add_argument("--fs", type=int, default=PARAMETER_DEFAULTS["ecg_fs"])
    b.add_argument("--noise", type=float, default=PARAMETER_DEFAULTS["noise_mv"])
    b.add_argument("--base-seed", type=int, default=PARAMETER_DEFAULTS["base_seed"])
    b.add_argument("--seed-mode", choices=("per_sequence", "fixed"), default=PARAMETER_DEFAULTS["seed_mode"])
    b.add_argument("--expected-count", type=int, default=EXPECTED_CASES)
    b.add_argument("--no-overview", action="store_true")
    v = sub.add_parser("verify", help="check every exported case; optionally re-read raw data and recompute signals")
    v.add_argument("--database", required=True)
    v.add_argument("--dataset", default=None, help="raw data root; omit for artifact-only self-consistency checks")
    v.add_argument("--expected-count", type=int, default=EXPECTED_CASES)
    v.add_argument("--no-write", action="store_true", help="do not place verification_report.json in the database")
    args = parser.parse_args(argv)
    if args.command == "build":
        try:
            manifest = build_database(args.dataset, args.out, loop_duration_s=args.period, ecg_fs=args.fs, noise_mv=args.noise,
                                      base_seed=args.base_seed, seed_mode=args.seed_mode, expected_count=args.expected_count,
                                      draw_overview=not args.no_overview, progress=_progress_stdout)
        except Exception as exc:
            print(f"Database build stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f"Built {manifest['successful_cases']}/{manifest['expected_sequences']} cases; failed={manifest['failed_cases']}; output={manifest['output_dir']}")
        return 0 if manifest["failed_cases"] == 0 and manifest["successful_cases"] == manifest["expected_sequences"] else 2
    report = verify_database(args.database, dataset=args.dataset, expected_count=args.expected_count, write_report=not args.no_write, progress=_progress_stdout)
    print(f"Database verification: {report['cases_verified']} cases; {report['checks_passed']}/{report['checks_total']} checks passed; "
          f"recomputed_from_raw={report['source_recompute_performed']}; all_passed={report['all_cases_passed']}")
    if report["errors"]:
        print("\n".join(report["errors"][:20]), file=sys.stderr)
    return 0 if report["all_cases_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
