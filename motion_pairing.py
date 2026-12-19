#!/usr/bin/env python3
"""运动相位驱动的受约束合成 ECG–超声配对（可解释、可复现的实验夹具）。

数据流：
    KUL 心肌点 X_gt → SVD 运动子空间 → 二维 PCA 轨迹 → 连续机械相位 p∈[0,1]
    p(t) 在一个循环内近似匀速 → 规定 R0@0、R1@T_loop → 显式 RR 约束生成 ECG
    → 逐采样点回写机械相位 → 规则校验 → 可追溯数据包。

本模块不训练神经网络，也不估计临床心电传导或真实患者的电—机械延迟。
输入超声影像和 X_gt 是公开的合成数据；ECG 由 ECGSYN 动力学另行合成，其逐搏
时序由这里的机械相位坐标显式控制。时间缩放、相位零点和一一对应均是可审计的
工程构造，不能当成真实同步生理记录。
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression

try:
    from .ecgsyn import ECGParams, generate_ecg_with_rr
    from .echo_sync import (
        APP_DIR, DEFAULT_DATASET_DIR, MOTIONS, SEGMENT_COLORS, VENDORS, VIEWS, EchoClip,
        PairingParams, export_paired_recording, find_dataset_root, load_echo_clip,
        pair_echo_ecg,
    )
except ImportError:  # Direct execution: python motion_pairing.py
    from ecgsyn import ECGParams, generate_ecg_with_rr
    from echo_sync import (
        APP_DIR, DEFAULT_DATASET_DIR, MOTIONS, SEGMENT_COLORS, VENDORS, VIEWS, EchoClip,
        PairingParams, export_paired_recording, find_dataset_root, load_echo_clip,
        pair_echo_ecg,
    )


MOTION_PAIRING_VERSION = "1.0.0"
SCHEMA = "motion_driven_ecg_echo/v1"

# Fixed, inspectable engineering gates. They are not clinical acceptance limits.
QUALITY_GATES = {
    "min_complete_points": 30,
    "min_top2_variance_explained": 0.90,
    "min_loop_winding_turns": 0.75,
    "max_loop_winding_turns": 1.05,
    "min_positive_angular_step_fraction": 0.80,
    "max_isotonic_angular_residual_ratio": 0.05,
    "max_radius_cv": 0.50,
}


@dataclass(frozen=True)
class MotionPairParams:
    """配对生成参数；loop_duration_s 是设定的机械循环时基假设。"""

    vendor: str = "ESAOTE"
    view: str = "A2C"
    motion: str = "normal"
    loop_duration_s: float = 1.0
    ecg_fs: int = 500
    noise_mv: float = 0.0
    seed: int = 1


@dataclass
class MotionPhaseData:
    """从一条超声序列的可信心肌点轨迹提取的几何机械相位。"""

    frame_times_s: np.ndarray
    mechanical_phase: np.ndarray       # 单调等距回归后拉伸到闭区间 [0,1]
    unwrapped_angle_rad: np.ndarray    # 定向 PCA 轨迹解卷绕角，未拉伸
    standardized_scores: np.ndarray    # (N,2) 等方差 PCA 得分，用于复画轨迹
    valid_point_mask: np.ndarray       # (P,) 全时程有限的真值槽位
    diagnostics: dict[str, Any]


@dataclass
class MotionDrivenRecording:
    """可通过 `time_s`/`amplitude_mv` 直接消费的约束配对记录。"""

    clip: EchoClip
    motion: MotionPhaseData
    params: MotionPairParams
    ecg_params: ECGParams
    time_s: np.ndarray
    amplitude_mv: np.ndarray
    mechanical_phase_at_ecg: np.ndarray
    frame_times_s: np.ndarray
    mechanical_phase_at_frames: np.ndarray
    r_sample_indices: np.ndarray
    r_peak_times_s: np.ndarray
    r_peak_amplitudes_mv: np.ndarray
    request_cycle_s: float
    loop_duration_s: float
    playback_fps: float
    pairs: np.ndarray                  # (N_samples,2): 共享时间、机械相位
    validation: dict[str, Any]

    @property
    def duration_s(self) -> float:
        return self.loop_duration_s


def _as_finite_float(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def validate_motion_parameters(params: MotionPairParams) -> None:
    if params.vendor not in VENDORS:
        raise ValueError(f"unknown ultrasound vendor: {params.vendor}")
    if params.view not in VIEWS:
        raise ValueError(f"unknown ultrasound view: {params.view}")
    if params.motion not in MOTIONS:
        raise ValueError(f"unknown ultrasound motion label: {params.motion}")
    period = _as_finite_float(params.loop_duration_s, "loop_duration_s")
    if not 0.25 <= period <= 3.0:
        raise ValueError("loop_duration_s must be within 0.25..3.0 s")
    if isinstance(params.ecg_fs, (bool, np.bool_)) or not isinstance(params.ecg_fs, (int, np.integer)):
        raise ValueError("ecg_fs must be an integer")
    if not 100 <= int(params.ecg_fs) <= 4000:
        raise ValueError("ecg_fs must be within 100..4000 Hz")
    if isinstance(params.seed, (bool, np.bool_)) or not isinstance(params.seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if not 0 <= int(params.seed) <= 2**31 - 1:
        raise ValueError("seed must be within 0..2147483647")
    noise = _as_finite_float(params.noise_mv, "noise_mv")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise_mv must be within 0..1 mV")


def extract_motion_phase(clip: EchoClip, frame_times_s=None) -> MotionPhaseData:
    """从 180 个心肌轨迹槽位的时空轨迹构造单调机械相位坐标。

    先保留全时程 (x,z) 有限的槽位，再对每个点去时间均值并对所有点坐标联合 SVD。
    取前两主成分并按各自标准差标准化；定向使解卷绕角净增加，PAVA 去除小幅回退，
    最后把累计相位拉伸到一个闭环 [0,1]。机械相位在这里是轨迹遍历坐标；超声的
    每个循环不闭合到同一点，因此不把它说成临床验证的心动周期相位。
    """
    points = np.asarray(clip.points_xyz, dtype=np.float64)
    if points.ndim != 3 or points.shape[0] < 8:
        raise ValueError("motion phase requires a trajectory with at least 8 frames")
    n_frames = points.shape[0]
    if frame_times_s is None:
        frame_times_s = np.arange(n_frames, dtype=np.float64)
    frame_times_s = np.asarray(frame_times_s, dtype=np.float64)
    if frame_times_s.shape != (n_frames,) or not np.all(np.isfinite(frame_times_s)):
        raise ValueError("frame_times_s must be finite and match number of frames")
    if np.any(np.diff(frame_times_s) <= 0.0):
        raise ValueError("frame_times_s must be strictly increasing")
    # Only the in-plane coordinates are used; y=0 in this 2-D simulated dataset.
    xz = points[:, :, [0, 2]]
    valid_mask = np.isfinite(xz).all(axis=(0, 2))
    n_valid = int(valid_mask.sum())
    if n_valid < QUALITY_GATES["min_complete_points"]:
        raise ValueError(f"only {n_valid} complete myocardial tracks; at least 30 are needed")
    trajectory = xz[:, valid_mask, :]
    centered = trajectory - np.mean(trajectory, axis=0, keepdims=True)
    matrix = centered.reshape(n_frames, -1)
    matrix = matrix - np.mean(matrix, axis=0, keepdims=True)
    u, singular_values, _vt = np.linalg.svd(matrix, full_matrices=False)
    if singular_values.size < 2 or singular_values[0] <= 0.0:
        raise ValueError("degenerate myocardial motion trajectories")
    eigen_energy = singular_values**2
    total_energy = float(np.sum(eigen_energy))
    if not math.isfinite(total_energy) or total_energy <= 0.0:
        raise ValueError("degenerate myocardial trajectories: zero motion energy")
    variance_explained = eigen_energy / total_energy
    scores = u[:, :2] * singular_values[:2]
    # Orient the second PCA direction by the net angular direction. A reversal of
    # this axis is only a coordinate handedness, not a change in the imaging data.
    std_scores = np.std(scores, axis=0)
    if np.any(std_scores <= 1e-12):
        raise ValueError("degenerate two-dimensional PCA trajectory")
    standardized = scores / std_scores
    angle = np.unwrap(np.arctan2(standardized[:, 1], standardized[:, 0]))
    if angle[-1] < angle[0]:
        standardized[:, 1] *= -1.0
        scores[:, 1] *= -1.0
        angle = np.unwrap(np.arctan2(standardized[:, 1], standardized[:, 0]))
    delta_angle = np.diff(angle)
    raw_total_angle = float(angle[-1] - angle[0])
    if raw_total_angle <= 1e-9:
        raise ValueError("motion trajectory does not progress through a mechanical loop")
    winding_turns = raw_total_angle / (2.0 * np.pi)
    # Constrained monotone fit. scipy.isotonic_regression returns the closest
    # nondecreasing sequence in the least-squares sense.
    fitted_angle = np.asarray(isotonic_regression(angle, increasing=True).x, dtype=np.float64)
    raw_progress = fitted_angle[-1] - fitted_angle[0]
    if raw_progress <= 1e-12:
        raise ValueError("isotonic angular fit is constant")
    mechanical_phase = (fitted_angle - fitted_angle[0]) / raw_progress
    mechanical_phase = np.clip(mechanical_phase, 0.0, 1.0)
    mechanical_phase[0], mechanical_phase[-1] = 0.0, 1.0
    radius = np.hypot(standardized[:, 0], standardized[:, 1])
    radius_mean = float(np.mean(radius))
    radius_cv = float(np.std(radius) / radius_mean) if radius_mean > 1e-12 else float("inf")
    isotonic_residual_ratio = float(
        np.sqrt(np.mean((angle - fitted_angle) ** 2)) / abs(raw_total_angle)
    )
    positive_fraction = float(np.mean(delta_angle > 0.0))
    top2_energy = float(variance_explained[:2].sum())
    complete_fraction = float(n_valid / points.shape[1])
    observed_frames = int(clip.n_frames)
    gates = QUALITY_GATES
    checks = {
        "complete_points": n_valid >= gates["min_complete_points"],
        "pca_two_component_energy": top2_energy >= gates["min_top2_variance_explained"],
        "loop_winding": gates["min_loop_winding_turns"] <= winding_turns <= gates["max_loop_winding_turns"],
        "positive_angular_progression": positive_fraction >= gates["min_positive_angular_step_fraction"],
        "angular_isotonic_fit": isotonic_residual_ratio <= gates["max_isotonic_angular_residual_ratio"],
        "trajectory_radius_stability": radius_cv <= gates["max_radius_cv"],
    }
    diagnostics: dict[str, Any] = {
        "method": "SVD(two leading components) + oriented unwrap + isotonic monotonic regression",
        "phase_interpretation": "mechanical loop traversal coordinate; engineering surrogate, not clinical phase ground truth",
        "trajectory_slots_total": int(points.shape[1]),
        "complete_trajectory_slots": n_valid,
        "complete_track_fraction": complete_fraction,
        "frames": observed_frames,
        "variance_explained_pc1": float(variance_explained[0]),
        "variance_explained_pc2": float(variance_explained[1]),
        "top2_variance_explained": top2_energy,
        "loop_winding_turns": float(winding_turns),
        "raw_positive_angular_step_fraction": positive_fraction,
        "raw_min_angular_step_rad": float(np.min(delta_angle)),
        "raw_max_angular_step_rad": float(np.max(delta_angle)),
        "radius_cv": radius_cv,
        "isotonic_angular_residual_rms_rad": float(np.sqrt(np.mean((angle - fitted_angle) ** 2))),
        "isotonic_angular_residual_ratio": isotonic_residual_ratio,
        "isotonic_strict_phase_step_fraction": float(np.mean(np.diff(mechanical_phase) > 0.0)),
        "phase_endpoints": [float(mechanical_phase[0]), float(mechanical_phase[-1])],
        "quality_gates": dict(gates),
        "quality_flags": checks,
        "quality_pass": bool(all(checks.values())),
    }
    return MotionPhaseData(
        frame_times_s=frame_times_s.copy(), mechanical_phase=mechanical_phase,
        unwrapped_angle_rad=angle, standardized_scores=standardized,
        valid_point_mask=valid_mask, diagnostics=diagnostics,
    )


def pair_motion_to_ecg(clip: EchoClip, params: MotionPairParams) -> MotionDrivenRecording:
    """按超声运动相位施加逐搏 RR 约束，并验证输出而非直接信任生成参数。"""
    validate_motion_parameters(params)
    n_frames = int(clip.n_frames)
    if n_frames < 8:
        raise ValueError("ultrasound clip is too short for mechanical-loop pairing")
    requested_cycle = float(params.loop_duration_s)
    # Geometry alone provides a relative phase. Endpoint times T_loop and
    # effective playback fps are explicit parameters, not measured patient rates.
    provisional_times = np.linspace(0.0, requested_cycle, n_frames)
    motion = extract_motion_phase(clip, provisional_times)
    if not motion.diagnostics["quality_pass"]:
        failed = [k for k, ok in motion.diagnostics["quality_flags"].items() if not ok]
        raise ValueError("motion quality gate failed: " + ", ".join(failed))
    ecg_param = ECGParams(
        fs=int(params.ecg_fs), beats=2, hr=60.0 / requested_cycle,
        hr_std=0.0, noise_mv=float(params.noise_mv), seed=int(params.seed),
    )
    # beats=2 ↔ explicit vector has one inter-R interval T_loop. Constants
    # warm-up/trailing beats inside ECGSYN are not exported as paired events.
    ecg_time_full, ecg_full, _markers, r_full = generate_ecg_with_rr(ecg_param, [requested_cycle])
    if len(r_full) != 2:
        raise RuntimeError("constrained ECG did not return exactly two boundary R landmarks")
    r0, r1 = int(r_full[0]), int(r_full[1])
    if r1 <= r0 or r1 >= len(ecg_full):
        raise RuntimeError("invalid R landmark indices from constrained ECG")
    amplitude = np.asarray(ecg_full[r0 : r1 + 1], dtype=np.float64).copy()
    n_samples = len(amplitude)
    time_s = np.arange(n_samples, dtype=np.float64) / float(params.ecg_fs)
    realised_cycle = float((r1 - r0) / float(params.ecg_fs))
    if abs(realised_cycle - requested_cycle) > 1.0 / float(params.ecg_fs) + 1e-12:
        raise RuntimeError("ECG R–R sample quantization exceeded one sample period")
    # Lock the displayed ultrasound clock to the actually realised R landmarks.
    # This avoids carrying an avoidable one-sample discrepancy into the GUI.
    frame_times = np.linspace(0.0, realised_cycle, n_frames)
    motion.frame_times_s = frame_times.copy()
    mechanical_phase = motion.mechanical_phase
    phase_at_ecg = np.interp(time_s, frame_times, mechanical_phase)
    phase_at_ecg[0], phase_at_ecg[-1] = 0.0, 1.0
    r_indices = np.array([0, n_samples - 1], dtype=np.int64)
    r_times = time_s[r_indices].copy()
    r_amplitudes = amplitude[r_indices].copy()
    r_phases = phase_at_ecg[r_indices]
    achieved_rr = np.diff(r_times)
    target_phases = np.array([0.0, 1.0])
    target_phase_error = np.abs(r_phases - target_phases)
    rr_error = np.abs(achieved_rr - requested_cycle)
    ecg_phase_step = np.diff(phase_at_ecg)
    frame_phase_step = np.diff(mechanical_phase)
    checks = {
        "motion_quality_all_passed": bool(motion.diagnostics["quality_pass"]),
        "r_landmark_count_is_two": len(r_times) == 2,
        "rr_quantization_within_one_sample": bool(np.all(rr_error <= 1.0 / params.ecg_fs + 1e-12)),
        "mechanical_phase_endpoints": bool(mechanical_phase[0] == 0.0 and mechanical_phase[-1] == 1.0),
        # PAVA is nondecreasing; a few tied frames (zero phase step) are valid.
        "mechanical_phase_monotone": bool(np.all(frame_phase_step >= -1e-12)),
        "signal_mechanical_phase_monotone": bool(np.all(ecg_phase_step >= 0.0)),
        "r0_locked_to_phase_zero": bool(target_phase_error[0] <= 1e-12),
        "r1_locked_to_phase_one": bool(target_phase_error[1] <= 1e-12),
        "ecg_finite": bool(np.all(np.isfinite(amplitude))),
        "ecg_duration_matches_realised_rr": bool(time_s[-1] == achieved_rr[0]),
    }
    validation: dict[str, Any] = {
        "overall_pass": bool(all(checks.values())),
        "checks": checks,
        "requested_rr_intervals_s": [requested_cycle],
        "achieved_rr_intervals_s": [float(x) for x in achieved_rr],
        "rr_max_abs_error_s": float(np.max(rr_error)),
        "rr_max_abs_error_ms": float(np.max(rr_error) * 1000.0),
        "rr_error_bound_one_sample_ms": float(1000.0 / params.ecg_fs),
        "requested_loop_duration_s": requested_cycle,
        "realised_ecg_cycle_duration_s": realised_cycle,
        "playback_fps_selected_for_clip": float((n_frames - 1) / realised_cycle),
        "r_times_s": [float(x) for x in r_times],
        "r_phases": [float(x) for x in r_phases],
        "r_phase_errors": [float(x) for x in target_phase_error],
        "r_sample_indices": [int(x) for x in r_indices],
        "r_aligned_ultrasound_frame_indices": [0, n_frames - 1],
        "frame_phase_monotone": bool(np.all(frame_phase_step >= -1e-12)),
        "frame_phase_strictly_increasing": bool(np.all(frame_phase_step > 0.0)),
        "frame_phase_min_step": float(np.min(frame_phase_step)),
        "frame_phase_stationary_step_count": int(np.sum(frame_phase_step <= 1e-15)),
        "ecg_phase_monotone": bool(np.all(ecg_phase_step >= 0.0)),
        "phase_definition": "zero at first motion frame; one at last motion frame; nondecreasing piecewise-linear interpolation inside cycle",
        "interpretation": "synthetic constrained fixture: prescribed one-to-one cycle timing, not measured electromechanical delay",
    }
    if not validation["overall_pass"]:
        failed = [k for k, ok in checks.items() if not ok]
        raise RuntimeError("paired output validation failed: " + ", ".join(failed))
    return MotionDrivenRecording(
        clip=clip, motion=motion, params=params, ecg_params=ecg_param,
        time_s=time_s, amplitude_mv=amplitude, mechanical_phase_at_ecg=phase_at_ecg,
        frame_times_s=frame_times, mechanical_phase_at_frames=mechanical_phase.copy(),
        r_sample_indices=r_indices, r_peak_times_s=r_times,
        r_peak_amplitudes_mv=r_amplitudes, request_cycle_s=requested_cycle,
        loop_duration_s=realised_cycle, playback_fps=float((n_frames - 1) / realised_cycle),
        pairs=np.column_stack((time_s, phase_at_ecg)), validation=validation,
    )


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite number cannot be written to manifest")
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _draw_motion_overview(path: Path, recording: MotionDrivenRecording) -> None:
    """Create an inspectable four-panel rendering of motion/timing/signal links."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clip, motion = recording.clip, recording.motion
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.0), dpi=120)
    fig.patch.set_facecolor("white")
    # (a) raw B mode with verified ground-truth sampling locations.
    ax = axes[0, 0]
    x_coords, y_coords = np.asarray(clip.x_coords), np.asarray(clip.y_coords)
    ax.imshow(clip.frames[0], cmap="gray", vmin=0, vmax=255, interpolation="nearest",
              extent=(float(x_coords[0]), float(x_coords[-1]), float(y_coords[-1]), float(y_coords[0])))
    pts = clip.points_xyz[0]
    for segment in range(1, 7):
        mask = (clip.segment_labels == segment) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 2])
        if np.any(mask):
            ax.scatter(pts[mask, 0], pts[mask, 2], s=10, color=SEGMENT_COLORS[segment - 1],
                       edgecolors="none", label=f"S{segment}")
    ax.set_xlim(float(x_coords[0]), float(x_coords[-1]))
    ax.set_ylim(float(y_coords[-1]), float(y_coords[0]))
    ax.set_xlabel("x (dataset coordinate)", fontsize=9)
    ax.set_ylabel("z (dataset coordinate)", fontsize=9)
    ax.set_title("A  KU Leuven B-mode, frame 1 + motion ground-truth points", loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=7, framealpha=.8)
    # (b) ECG and both R boundaries.
    ax = axes[0, 1]
    ax.plot(recording.time_s, recording.amplitude_mv, color="#2563EB", lw=1.6, label="Constrained ECGSYN")
    ax.scatter(recording.r_peak_times_s, recording.r_peak_amplitudes_mv, s=38, color="#E5484D", zorder=5,
               edgecolors="white", linewidth=.7, label="R landmarks")
    for j, (rt, phase) in enumerate(zip(recording.r_peak_times_s, recording.validation["r_phases"])):
        ax.axvline(rt, color="#E5484D", ls="--", lw=.8, alpha=.55)
        ax.annotate(f"R{int(j)}: p={phase:.3f}", xy=(rt, recording.r_peak_amplitudes_mv[j]),
                    xytext=(8 if j == 0 else -8, 10), textcoords="offset points", fontsize=9,
                    color="#B42318", ha="left" if j == 0 else "right")
    ax.set_xlim(-.02 * recording.duration_s, 1.02 * recording.duration_s)
    amp_lo, amp_hi = float(np.min(recording.amplitude_mv)), float(np.max(recording.amplitude_mv))
    amp_pad = max(amp_hi - amp_lo, 0.1)
    ax.set_ylim(amp_lo - 0.12 * amp_pad, amp_hi + 0.34 * amp_pad)
    ax.set_xlabel("Shared time (s)", fontsize=9)
    ax.set_ylabel("ECG amplitude (mV)", fontsize=9)
    rr = recording.validation["achieved_rr_intervals_s"][0]
    ax.set_title(f"B  Explicit RR={rr:.4f} s | T_loop={recording.request_cycle_s:.4f} s | HR={60 / rr:.2f} bpm",
                 loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, color="#E5E7EB", lw=.65)
    # (c) phase traversal driven by ground-truth motion.
    ax = axes[1, 0]
    ax.plot(motion.frame_times_s, motion.mechanical_phase, color="#0F766E", lw=2.0)
    ax.scatter(motion.frame_times_s, motion.mechanical_phase, s=17, color="#0F766E", zorder=3)
    for j, rt in enumerate(recording.r_peak_times_s):
        ax.axvline(rt, color="#E5484D", ls="--", lw=.8, alpha=.5)
        ax.scatter([rt], [j], s=40, color="#E5484D", zorder=5)
    ax.set_xlim(0, recording.duration_s)
    ax.set_ylim(-.04, 1.06)
    ax.set_xlabel("Shared time (s)", fontsize=9)
    ax.set_ylabel("Mechanical loop phase p (0 to 1)", fontsize=9)
    diag = motion.diagnostics
    ax.set_title(f"C  Trajectory-derived phase | top-2 SVD energy={diag['top2_variance_explained'] * 100:.1f}% | winding={diag['loop_winding_turns']:.3f} turn",
                 loc="left", fontsize=11, fontweight="bold")
    ax.grid(True, color="#E5E7EB", lw=.65)
    # (d) pre-specified sampling map: each ECG sample gets the mechanical phase.
    ax = axes[1, 1]
    phase = recording.mechanical_phase_at_ecg
    # Color is time so the forward loop traversal is visible in the mapping.
    sc = ax.scatter(phase, recording.amplitude_mv, c=recording.time_s, cmap="viridis", s=10, edgecolors="none")
    ax.scatter(recording.validation["r_phases"], recording.r_peak_amplitudes_mv, s=48, color="#E5484D",
               edgecolors="white", linewidths=.7, zorder=5, label="R at phase 0 / 1")
    ax.set_xlim(-.025, 1.025)
    ax.set_xlabel("Control input: mechanical phase p mapped onto ECG sample time", fontsize=9)
    ax.set_ylabel("Generated ECG amplitude (mV)", fontsize=9)
    ax.set_title("D  Mechanical phase to synthesized ECG amplitude (engineering map)", loc="left", fontsize=11, fontweight="bold")
    fig.colorbar(sc, ax=ax, pad=.015, label="Shared time (s)")
    ax.grid(True, color="#E5E7EB", lw=.65)
    for ax in axes.flat:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle("Motion-driven constrained ECG synthesis | synthetic timing control, not a clinical ground truth",
                 fontsize=13, fontweight="bold", y=.985)
    fig.tight_layout(rect=(0, 0, 1, .955))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def export_motion_recording(output_dir, recording: MotionDrivenRecording, draw_overview=True) -> dict[str, Any]:
    """Export raw frames, motion phase, constrained ECG, link table and audit manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    clip, motion, params = recording.clip, recording.motion, recording.params
    frames = np.ascontiguousarray(clip.frames, dtype=np.uint8)
    np.save(out / "echo_frames.npy", frames)
    np.savez_compressed(
        out / "echo_ground_truth.npz", frame_times_s=recording.frame_times_s,
        points_xyz=np.asarray(clip.points_xyz), segment_labels=np.asarray(clip.segment_labels),
        x_coords=np.asarray(clip.x_coords), y_coords=np.asarray(clip.y_coords),
    )
    np.savez_compressed(
        out / "motion_phase.npz", frame_times_s=recording.frame_times_s,
        mechanical_phase=recording.mechanical_phase_at_frames,
        unwrapped_angle_rad=motion.unwrapped_angle_rad,
        standardized_pca_scores=motion.standardized_scores,
        valid_point_mask=motion.valid_point_mask,
    )
    ecg_table = np.column_stack((recording.time_s, recording.amplitude_mv)).astype(np.float32)
    np.save(out / "ecg.npy", ecg_table)
    # Each row is one ECG sample joined to its mechanical phase coordinate.
    np.savez_compressed(
        out / "motion_ecg_pairs.npz", time_s=recording.time_s, amplitude_mv=recording.amplitude_mv,
        mechanical_phase=recording.mechanical_phase_at_ecg,
        ecg_sample_index=np.arange(len(recording.time_s), dtype=np.int64),
    )
    with open(out / "ecg.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "time_s", "amplitude_mv", "mechanical_phase"])
        for i, (t, a, p) in enumerate(zip(recording.time_s, recording.amplitude_mv, recording.mechanical_phase_at_ecg)):
            writer.writerow([i, f"{t:.9f}", f"{a:.9f}", f"{p:.9f}"])
    with open(out / "r_events.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["event_index", "time_s", "sample_index", "amplitude_mv", "mechanical_phase", "rr_since_previous_s"])
        for j, (t, idx, amp, p) in enumerate(zip(recording.r_peak_times_s, recording.r_sample_indices,
                                                 recording.r_peak_amplitudes_mv, recording.validation["r_phases"])):
            writer.writerow([j, f"{t:.9f}", int(idx), f"{amp:.9f}", f"{p:.9f}",
                             "" if j == 0 else f"{t - recording.r_peak_times_s[j - 1]:.9f}"])
    # Per ultrasound frame nearest ECG sample (at most half a sample period away).
    with open(out / "frame_signal_pairs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "frame_time_s", "mechanical_phase", "nearest_ecg_sample", "ecg_time_s", "ecg_amplitude_mv", "sample_time_error_s"])
        for k, (t, p) in enumerate(zip(recording.frame_times_s, recording.mechanical_phase_at_frames)):
            near = int(round(float(t) * params.ecg_fs))
            near = min(max(near, 0), len(recording.time_s) - 1)
            et = float(recording.time_s[near])
            writer.writerow([k, f"{t:.9f}", f"{p:.9f}", near, f"{et:.9f}", f"{recording.amplitude_mv[near]:.9f}", f"{et - t:.9f}"])
    overview = out / "motion_overview.png"
    if draw_overview:
        _draw_motion_overview(overview, recording)
    counts = {
        "echo_frames": int(clip.n_frames), "echo_points_per_frame": int(clip.n_points),
        "ecg_samples": int(len(recording.time_s)), "r_events_in_window": int(len(recording.r_peak_times_s)),
        "frame_signal_rows": int(clip.n_frames), "motion_ecg_rows": int(len(recording.time_s)),
        "complete_motion_points": int(motion.diagnostics["complete_trajectory_slots"]),
    }
    metadata: dict[str, Any] = {
        "schema": SCHEMA, "version": MOTION_PAIRING_VERSION,
        "source": {
            "ultrasound": {"name": "KU Leuven synthetic ground-truth data for speckle tracking algorithms", "doi": "10.48804/XRJQK2", "sequence": f"data/{clip.vendor}/{clip.view}/{clip.motion}"},
            "ecg": {"model": "ECGSYN", "implementation_version": "1.3.0", "mode": "explicit beat-to-beat RR schedule"},
        },
        "interpretation": {
            "type": "motion-driven constrained synthetic pairing fixture",
            "mechanical_phase": motion.diagnostics["phase_interpretation"],
            "timing": "one-to-one mechanical-loop to one ECG cycle; explicit engineering control, not measured patient physiology",
            "not_for": ["clinical diagnosis", "claiming measured electromechanical delay", "claiming raw ultrasound intrinsically encodes ECG"],
        },
        "parameters": {
            "vendor": params.vendor, "view": params.view, "motion": params.motion,
            "requested_loop_duration_s": float(recording.request_cycle_s),
            "ecg_fs": int(params.ecg_fs), "noise_mv": float(params.noise_mv), "seed": int(params.seed),
        },
        "timing": {
            "frame_times_s": [float(x) for x in recording.frame_times_s],
            "display_playback_fps": float(recording.playback_fps),
            "realised_cycle_duration_s": float(recording.loop_duration_s),
            "frame_time_formula": "t[k] = k * realised_RR / (N_frames - 1), k=0..N_frames-1",
            "phase_zero_anchor": "first B-mode frame", "phase_one_anchor": "last B-mode frame",
        },
        "counts": counts,
        "r_peaks": {
            "times_s": [float(x) for x in recording.r_peak_times_s],
            "amplitudes_mv": [float(x) for x in recording.r_peak_amplitudes_mv],
            "sample_indices": [int(x) for x in recording.r_sample_indices],
            "mechanical_phase": [float(x) for x in recording.validation["r_phases"]],
            "rr_requested_s": [float(x) for x in recording.validation["requested_rr_intervals_s"]],
            "rr_achieved_s": [float(x) for x in recording.validation["achieved_rr_intervals_s"]],
            "rr_error_ms": float(recording.validation["rr_max_abs_error_ms"]),
        },
        "motion": _jsonable(motion.diagnostics),
        "validation": _jsonable(recording.validation),
        "noise": {"requested_mv": float(params.noise_mv), "seed": int(params.seed),
                  "r_labels": "model boundary landmarks before additive noise; not a peak detector"},
        "files": {
            "echo_frames.npy": "uint8 (N_frames,H,W); raw original B-mode, not resampled",
            "echo_ground_truth.npz": "original finite/NaN trajectories and image coordinates; time axis uses this clip's playback clock",
            "motion_phase.npz": "mechanical_phase p[0..1], unwrapped PCA angle, standardized PCA scores, valid_point_mask",
            "ecg.npy": "float32 (N_ecg,2): shared time seconds / amplitude mV",
            "ecg.csv": "sample_index,time_s,amplitude_mv,mechanical_phase",
            "r_events.csv": "boundary landmarks with exact sample indices and mechanical phases",
            "motion_ecg_pairs.npz": "per-ECG-sample time, amplitude and phase control coordinate",
            "frame_signal_pairs.csv": "per-ultrasound-frame phase and nearest ECG sample/value/time error",
            "motion_overview.png": "rendered echo, constrained ECG, phase and phase-amplitude map",
            "metadata.json": "parameters, counts, diagnostics, constraints and interpretation",
        },
    }
    metadata = _jsonable(metadata)
    with open(out / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return metadata


def load_and_pair_motion(root, vendor="ESAOTE", view="A2C", motion="normal", **kwargs):
    """Convenience API: load a KUL clip and return a motion-driven recording."""
    clip = load_echo_clip(root, vendor, view, motion)
    return pair_motion_to_ecg(clip, MotionPairParams(vendor=vendor, view=view, motion=motion, **kwargs))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Motion-driven constrained synthetic ECG–echo pairing")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--vendor", default="ESAOTE", choices=VENDORS)
    parser.add_argument("--view", default="A2C", choices=VIEWS)
    parser.add_argument("--motion", default="normal", choices=MOTIONS)
    parser.add_argument("--period", type=float, default=1.0, help="assumed mechanical-loop time base in seconds")
    parser.add_argument("--fs", type=int, default=500)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=str(APP_DIR / "outputs" / "motion_demo"))
    args = parser.parse_args()
    root = find_dataset_root(args.dataset)
    result = load_and_pair_motion(root, args.vendor, args.view, args.motion,
                                  loop_duration_s=args.period, ecg_fs=args.fs,
                                  noise_mv=args.noise, seed=args.seed)
    metadata = export_motion_recording(args.out, result)
    print(f"Motion-driven pairing saved to {args.out}")
    print(f"top2 SVD={metadata['motion']['top2_variance_explained']:.4f}, winding={metadata['motion']['loop_winding_turns']:.4f} turn")
    print(f"ECG samples={len(result.time_s)}, R times={result.r_peak_times_s}, RR error={metadata['r_peaks']['rr_error_ms']} ms")
    print(f"validation overall_pass={metadata['validation']['overall_pass']}")
