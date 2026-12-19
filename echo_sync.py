#!/usr/bin/env python3
"""Paired synthetic ultrasound / ECG recording and reproducible export.

The B-mode frames and sparse myocardial trajectories come from the open
KU Leuven simulated echocardiography database (DOI 10.48804/XRJQK2).
The electrical waveform independently comes from the ECGSYN module in this
project. Pairing is an artificial, documented time-base alignment; it does not
claim that the ECG caused, or was measured during, the ultrasound simulation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

try:
    from .ecgsyn import ECGParams, generate_ecg, validate_parameters
except ImportError:  # allow `py -3 echo_sync.py` from a copied source folder
    from ecgsyn import ECGParams, generate_ecg, validate_parameters


PAIRED_VERSION = "1.4.0"
DATASET_DOI = "10.48804/XRJQK2"
DATASET_URL = "https://doi.org/10.48804/XRJQK2"
SCHEMA = "paired_echo_ecg/v1"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = APP_DIR.parent / "data" / "database_2d_simulations_uffc"

VENDORS = (
    "ESAOTE",
    "GE Vingmed Ultrasound",
    "Hitachi Aloka Medical,Ltd",
    "Philips Medical Systems",
    "SAMSUNG MEDISON CO",
    "Siemens",
    "TOSHIBA_MEC_US",
)
VIEWS = ("A2C", "A3C", "A4C")
MOTIONS = ("laddist", "ladprox", "lcx", "normal", "rca")
SEGMENT_COLORS = ("#E5484D", "#16A34A", "#2563EB", "#A855F7", "#EAB308", "#06B6D4")


class EchoDatasetError(ValueError):
    """The requested public dataset / sequence is absent or malformed."""


def _looks_like_dataset_root(path: Path) -> bool:
    return (path / "data" / VENDORS[0] / VIEWS[0] / "normal" / "im_sim.mat").is_file()


def find_dataset_root(explicit: str | os.PathLike | None = None) -> Path:
    """Resolve a dataset root; an explicitly supplied invalid path is an error."""
    if explicit is not None:
        raw = Path(explicit).expanduser().resolve()
        candidates = [raw, raw.parent] if raw.name == "data" and raw.is_dir() else [raw]
        for candidate in candidates:
            if _looks_like_dataset_root(candidate):
                return candidate
        raise EchoDatasetError(f"超声数据目录不是预期的 KU Leuven 结构：{raw}")

    candidates = []
    if os.environ.get("ECHO_DATASET_ROOT"):
        candidates.append(Path(os.environ["ECHO_DATASET_ROOT"]).expanduser())
    candidates.extend([
        DEFAULT_DATASET_DIR,
        APP_DIR / "data" / "database_2d_simulations_uffc",
        Path.cwd() / "data" / "database_2d_simulations_uffc",
        Path.cwd() / "database_2d_simulations_uffc",
    ])
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _looks_like_dataset_root(resolved):
            return resolved
    raise EchoDatasetError(
        "没有找到 KU Leuven 模拟超声数据。请把 --dataset 指向解压后的 "
        "database_2d_simulations_uffc 目录，或在界面中选择数据目录。"
    )


@dataclass
class EchoClip:
    """One simulated B-mode sequence and its sparse frame-wise ground truth."""

    vendor: str
    view: str
    motion: str
    frames: np.ndarray  # uint8 (n_frames, height, width), raw intensities
    x_coords: np.ndarray  # float64 (width,), info.x
    y_coords: np.ndarray  # float64 (height,), info.y
    points_xyz: np.ndarray  # float64 (n_frames, n_points, 3), may contain NaN
    segment_labels: np.ndarray  # uint8 (n_points,), values 1..6 from aha

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def height(self) -> int:
        return int(self.frames.shape[1])

    @property
    def width(self) -> int:
        return int(self.frames.shape[2])

    @property
    def n_points(self) -> int:
        return int(self.points_xyz.shape[1])


def load_echo_clip(
    root: str | os.PathLike,
    vendor: str = "ESAOTE",
    view: str = "A2C",
    motion: str = "normal",
) -> EchoClip:
    """Read raw uint8 B-mode matrices, coordinates and sparse GT trajectories."""
    resolved = find_dataset_root(root)
    if vendor not in VENDORS or view not in VIEWS or motion not in MOTIONS:
        raise ValueError("不支持的厂商、切面或运动类型；请使用数据集中的原始名称")
    base = resolved / "data" / vendor / view / motion
    paths = {name: base / name for name in ("im_sim.mat", "ground_truth.mat", "info.mat")}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise EchoDatasetError(f"序列 {vendor}/{view}/{motion} 缺少文件：{', '.join(missing)}")
    try:
        im_mat = loadmat(paths["im_sim.mat"])
        gt_mat = loadmat(paths["ground_truth.mat"])
        info_mat = loadmat(paths["info.mat"])
        # MATLAB stores im_sim as (height, width, frame); use (frame, height, width).
        frames = np.ascontiguousarray(np.moveaxis(im_mat["im_sim"], 2, 0))
        points = np.ascontiguousarray(np.moveaxis(gt_mat["X_gt"], 2, 0))
        labels = np.ascontiguousarray(np.asarray(gt_mat["aha"]).ravel(order="F"))
        info = info_mat["info"][0, 0]
        x_coords = np.asarray(info["x"], dtype=np.float64).reshape(-1)
        y_coords = np.asarray(info["y"], dtype=np.float64).reshape(-1)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise EchoDatasetError(f"无法解析序列 {base}：{exc}") from exc

    if frames.ndim != 3 or frames.dtype != np.uint8:
        raise EchoDatasetError("im_sim 应为三维 uint8 矩阵 (frames, height, width)")
    if points.ndim != 3 or points.shape[0] != frames.shape[0] or points.shape[2] != 3:
        raise EchoDatasetError("X_gt 与 B 模式帧数或坐标维度不一致")
    if labels.ndim != 1 or labels.size != points.shape[1]:
        raise EchoDatasetError("aha 节段标签数量与 X_gt 轨迹点数不一致")
    if x_coords.size != frames.shape[2] or y_coords.size != frames.shape[1]:
        raise EchoDatasetError("info.x / info.y 的网格长度与 B 模式矩阵不一致")
    return EchoClip(vendor, view, motion, frames, x_coords, y_coords, points, labels)


@dataclass
class PairingParams:
    """Parameters of one artificial echo/ECG pairing run."""

    vendor: str = "ESAOTE"
    view: str = "A2C"
    motion: str = "normal"
    echo_fps: float = 20.0  # playback / sampling assumption, not a measured device rate
    ecg_fs: int = 500
    hr: float = 60.0
    hr_std: float = 1.0
    noise_mv: float = 0.0
    lf_hf: float = 0.5
    seed: int = 1
    anchor_frame: int = 0  # zero-based echo frame aligned to an R peak


@dataclass
class PairedRecording:
    params: PairingParams
    clip: EchoClip
    ecg_params: ECGParams  # actually generated beat count, auto-selected for coverage
    time_s: np.ndarray
    amplitude_mv: np.ndarray
    r_peak_times_s: np.ndarray
    r_peak_sample_indices: np.ndarray
    r_peak_amplitudes_mv: np.ndarray
    frame_times_s: np.ndarray
    duration_s: float
    target_anchor_time_s: float
    achieved_anchor_time_s: float
    source_anchor_r_time_s: float
    shift_s: float


def _validate_pairing(params: PairingParams, clip: EchoClip) -> ECGParams:
    if params.vendor != clip.vendor or params.view != clip.view or params.motion != clip.motion:
        raise ValueError("配对参数中的序列名称与已加载的超声序列不一致")
    if (
        isinstance(params.echo_fps, (bool, np.bool_))
        or not isinstance(params.echo_fps, (int, float, np.number))
        or not math.isfinite(float(params.echo_fps))
        or not 2.0 <= float(params.echo_fps) <= 120.0
    ):
        raise ValueError("echo_fps 应为 2–120 Hz 的有限数值")
    if isinstance(params.anchor_frame, (bool, np.bool_)) or not isinstance(params.anchor_frame, (int, np.integer)):
        raise ValueError("anchor_frame 应为整数帧下标")
    if not 0 <= int(params.anchor_frame) < clip.n_frames:
        raise ValueError(f"anchor_frame 应在 0–{clip.n_frames - 1} 之间")
    ecg_params = ECGParams(
        fs=params.ecg_fs, beats=2, hr=float(params.hr), hr_std=float(params.hr_std),
        noise_mv=float(params.noise_mv), lf_hf=float(params.lf_hf), seed=params.seed,
    )
    validate_parameters(ecg_params)
    return ecg_params


def pair_echo_ecg(clip: EchoClip, params: PairingParams) -> PairedRecording:
    """Generate ECG and align one of its R peaks to ``anchor_frame``.

    ECGSYN is generated at the requested ECG rate, then shifted by fractional
    sample linear interpolation so that ``source_anchor_r_time_s`` lands on
    ``anchor_frame / echo_fps``. The returned ECG starts at t=0 and covers
    ``duration_s = n_frames / echo_fps``; only in-window R events are exported.
    """
    requested = _validate_pairing(params, clip)
    fps = float(params.echo_fps)
    duration = clip.n_frames / fps
    target = float(params.anchor_frame) / fps
    needed = max(2, int(math.ceil((duration + target) * float(params.hr) / 60.0)) + 6)
    if needed > 500:
        raise ValueError("所需 ECG 生成时长超过 ECGSYN 单次上限；请降低超声帧率/时长或心率")

    source = None
    for increment in (0, max(2, int(math.ceil(duration * params.hr / 60.0 * 0.1))),
                      max(4, int(math.ceil(duration * params.hr / 60.0 * 0.2)))):
        beats = needed + increment
        if beats > 500:
            continue
        ecg_params = ECGParams(
            fs=requested.fs, beats=beats, hr=requested.hr, hr_std=requested.hr_std,
            noise_mv=requested.noise_mv, lf_hf=requested.lf_hf, seed=requested.seed,
        )
        old_t, old_signal, _markers, old_r_idx = generate_ecg(ecg_params)
        old_r = old_t[old_r_idx]
        latest_r_needed = target + (float(old_t[-1]) - duration)
        eligible = np.flatnonzero((old_r >= target - 1e-9) & (old_r <= latest_r_needed + 1e-9))
        if eligible.size:
            source = (ecg_params, old_t, old_signal, old_r, float(old_r[eligible[0]]))
            break
    if source is None:
        raise RuntimeError("ECG 生成窗口不足以覆盖完整超声时长；请调整心率或超声帧率")

    ecg_params, old_t, old_signal, old_r, r_ref = source
    shift = r_ref - target
    n_samples = int(math.ceil(duration * requested.fs - 1e-12))
    new_t = np.arange(n_samples, dtype=np.float64) / requested.fs
    query_t = new_t + shift
    if query_t[0] < -1e-9 or query_t[-1] > old_t[-1] + 1e-9:
        raise RuntimeError("ECG 对齐后的查询时间超出生成范围")
    new_signal = np.interp(query_t, old_t, old_signal)
    shifted_r = old_r - shift
    keep = (shifted_r >= -1e-9) & (shifted_r < duration - 1e-9)
    r_times = np.clip(shifted_r[keep], 0.0, None)
    if r_times.size == 0:
        raise RuntimeError("对齐后的超声时间窗内没有 R 波事件")
    r_indices = np.clip(np.rint(r_times * requested.fs).astype(np.int64), 0, n_samples - 1)
    r_amplitudes = np.interp(r_times, new_t, new_signal)
    anchor_idx = int(np.argmin(np.abs(r_times - target)))
    anchor_actual = float(r_times[anchor_idx])
    if abs(anchor_actual - target) > 1e-6:
        raise RuntimeError("R 波锚定未达到亚微秒级精度（内部时间映射异常）")

    return PairedRecording(
        params=params, clip=clip, ecg_params=ecg_params,
        time_s=new_t, amplitude_mv=new_signal,
        r_peak_times_s=r_times, r_peak_sample_indices=r_indices,
        r_peak_amplitudes_mv=r_amplitudes,
        frame_times_s=np.arange(clip.n_frames, dtype=np.float64) / fps,
        duration_s=duration, target_anchor_time_s=target, achieved_anchor_time_s=anchor_actual,
        source_anchor_r_time_s=r_ref, shift_s=shift,
    )


def load_and_pair(
    root: str | os.PathLike,
    params: PairingParams | None = None,
) -> PairedRecording:
    """Convenience entry for platform / agent calls."""
    params = params or PairingParams()
    clip = load_echo_clip(root, params.vendor, params.view, params.motion)
    return pair_echo_ecg(clip, params)


def frame_pair_table(recording: PairedRecording) -> list[dict[str, Any]]:
    """One row per echo frame: nearest ECG sample, R history and RR phase."""
    clip, params = recording.clip, recording.params
    fs, fps = recording.ecg_params.fs, float(params.echo_fps)
    times = recording.frame_times_s
    ecg_idx = np.clip(np.rint(times * fs).astype(np.int64), 0, recording.time_s.size - 1)
    ecg_t = recording.time_s[ecg_idx]
    amp = recording.amplitude_mv[ecg_idx]
    r = recording.r_peak_times_s
    pos = np.searchsorted(r, times, side="right") - 1
    rows = []
    for k, t in enumerate(times):
        j = int(pos[k])
        last_r = float(r[j]) if j >= 0 else float("nan")
        since = float(t - last_r) if j >= 0 else float("nan")
        if r.size:
            right = min(int(np.searchsorted(r, t, side="left")), r.size - 1)
            left = max(right - 1, 0)
            nearest = right if abs(r[right] - t) <= abs(r[left] - t) else left
            nearest_t = float(r[nearest])
            nearest_offset_ms = (nearest_t - float(t)) * 1000.0
        else:
            nearest_t, nearest_offset_ms = float("nan"), float("nan")
        phase = ((t - r[j]) / (r[j + 1] - r[j])) if 0 <= j < r.size - 1 else float("nan")
        rows.append({
            "frame_index": k,
            "frame_number": k + 1,
            "echo_time_s": float(t),
            "ecg_sample_index": int(ecg_idx[k]),
            "ecg_time_s": float(ecg_t[k]),
            "ecg_amplitude_mv": float(amp[k]),
            "sample_reference_error_ms": float((ecg_t[k] - t) * 1000.0),
            "last_r_time_s": last_r,
            "time_since_last_r_s": since,
            "nearest_r_time_s": nearest_t,
            "nearest_r_offset_ms": nearest_offset_ms,
            "rr_phase": float(phase),
        })
    return rows


def r_event_table(recording: PairedRecording) -> list[dict[str, Any]]:
    """Map each in-window R event to the active display frame at its instant."""
    fps = float(recording.params.echo_fps)
    fs = recording.ecg_params.fs
    frame_times = recording.frame_times_s
    rows = []
    for n, (t, amp) in enumerate(zip(recording.r_peak_times_s, recording.r_peak_amplitudes_mv)):
        frame = int(min(max(math.floor(float(t) * fps + 1e-9), 0), frame_times.size - 1))
        rows.append({
            "event_index": n,
            "r_time_s": float(t),
            "sample_index": int(recording.r_peak_sample_indices[n]),
            "amplitude_mv": float(amp),
            "rr_s": float(t - recording.r_peak_times_s[n - 1]) if n else float("nan"),
            "echo_frame_index": frame,
            "echo_frame_number": frame + 1,
            "echo_frame_time_s": float(frame_times[frame]),
            "offset_within_frame_ms": float((t - frame_times[frame]) * 1000.0),
            "is_anchor_frame": int(abs(float(t) - recording.target_anchor_time_s) <= 1e-6),
        })
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (f"{value:.9f}" if isinstance(value, (float, np.floating)) else value)
                for key, value in row.items()
            })


def save_sync_overview(path: Path, recording: PairedRecording) -> None:
    """Save a static overview with the morphology of both modalities."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    clip = recording.clip
    fig = Figure(figsize=(12.0, 4.8), dpi=150, facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55])
    ax_img = fig.add_subplot(grid[0])
    ax_ecg = fig.add_subplot(grid[1])
    frame = int(np.argsort(np.abs(recording.frame_times_s - recording.target_anchor_time_s))[0])
    x, y = clip.x_coords, clip.y_coords
    ax_img.imshow(clip.frames[frame], cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                  extent=(float(x[0]), float(x[-1]), float(y[-1]), float(y[0])), aspect="equal")
    pts = clip.points_xyz[frame]
    for segment in range(1, 7):
        selected = pts[(clip.segment_labels == segment) & np.all(np.isfinite(pts), axis=1)]
        if selected.size:
            ax_img.scatter(selected[:, 0], selected[:, 2], s=15, color=SEGMENT_COLORS[segment - 1],
                           label=f"S{segment}", linewidths=0)
    ax_img.set_xlim(float(x[0]), float(x[-1]))
    ax_img.set_ylim(float(y[-1]), float(y[0]))
    ax_img.set_xlabel("x (dataset coordinate)")
    ax_img.set_ylabel("z (dataset coordinate)")
    ax_img.set_title(f"KU Leuven echo · {clip.vendor} / {clip.view} / {clip.motion}\n"
                     f"frame {frame + 1}/{clip.n_frames} · GT AHA points", fontsize=10)
    ax_img.legend(loc="upper right", ncol=3, fontsize=7, framealpha=0.75)
    t = recording.time_s
    ax_ecg.plot(t, recording.amplitude_mv, color="#2563EB", linewidth=1.3, label="ECGSYN")
    ax_ecg.scatter(recording.r_peak_times_s, recording.r_peak_amplitudes_mv,
                   s=28, color="#E5484D", zorder=4, edgecolors="white", linewidths=0.8, label="R events")
    for event in recording.r_peak_times_s:
        ax_ecg.axvline(float(event), color="#F97066", alpha=0.35, linewidth=0.8)
    ax_ecg.axvline(recording.target_anchor_time_s, color="#E5484D", linestyle="--", linewidth=1.2)
    ax_ecg.set_xlim(0.0, recording.duration_s)
    lo, hi = float(np.min(recording.amplitude_mv)), float(np.max(recording.amplitude_mv))
    pad = max(hi - lo, 0.1)
    ax_ecg.set_ylim(lo - 0.12 * pad, hi + 0.22 * pad)
    ax_ecg.set_xlabel("Shared time (s)")
    ax_ecg.set_ylabel("Amplitude (mV)")
    ax_ecg.set_title(f"ECG: HR={recording.params.hr:g} bpm, fs={recording.ecg_params.fs} Hz · "
                     f"{clip.n_frames} echo frames at {recording.params.echo_fps:g} fps\n"
                     f"R anchor: frame {recording.params.anchor_frame} at "
                     f"t={recording.achieved_anchor_time_s:.6f} s", fontsize=10)
    ax_ecg.grid(True, alpha=0.22)
    ax_ecg.legend(loc="upper right", fontsize=8)
    for ax in (ax_img, ax_ecg):
        ax.tick_params(labelsize=8)
    fig.savefig(path, facecolor="white")


def export_paired_recording(
    out_dir: str | os.PathLike,
    recording: PairedRecording,
    *,
    save_preview: bool = True,
) -> dict[str, Any]:
    """Write a self-contained paired sample plus a machine-readable manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clip = recording.clip
    np.save(out / "echo_frames.npy", clip.frames)
    np.savez_compressed(
        out / "echo_ground_truth.npz",
        frame_times_s=recording.frame_times_s,
        points_xyz=clip.points_xyz,
        segment_labels=clip.segment_labels,
        x_coords=clip.x_coords,
        y_coords=clip.y_coords,
    )
    np.save(out / "ecg.npy", np.column_stack((recording.time_s, recording.amplitude_mv)).astype(np.float32))
    with (out / "ecg.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "amplitude_mv"])
        for t, amp in zip(recording.time_s, recording.amplitude_mv):
            writer.writerow([f"{t:.9f}", f"{amp:.9f}"])

    events = r_event_table(recording)
    frames = frame_pair_table(recording)
    _write_csv(out / "r_events.csv", events, list(events[0]))
    _write_csv(out / "sync_pairs.csv", frames, list(frames[0]))
    if save_preview:
        save_sync_overview(out / "sync_overview.png", recording)

    rr = np.diff(recording.r_peak_times_s)
    params_dict = asdict(recording.params)
    params_dict["echo_fps"] = float(recording.params.echo_fps)
    params_dict["anchor_frame"] = int(recording.params.anchor_frame)
    finite_gt = np.isfinite(clip.points_xyz).all(axis=2)
    metadata: dict[str, Any] = {
        "schema": SCHEMA,
        "software_version": PAIRED_VERSION,
        "pairing_type": "artificial_time_base_alignment",
        "provenance": {
            "ultrasound": "KU Leuven RDR: Synthetic ground-truth data for speckle tracking algorithms, V1",
            "ultrasound_doi": DATASET_DOI,
            "ultrasound_url": DATASET_URL,
            "ecg": "ECGSYN dynamical model via this project's independent Python port",
            "clinical_validation": False,
            "interpretation": "Independently simulated modalities paired on a shared timeline; no claim of causal coupling or patient measurement.",
        },
        "parameters": params_dict,
        "echo": {
            "sequence": {"vendor": clip.vendor, "view": clip.view, "motion": clip.motion},
            "source_relative_dir": f"data/{clip.vendor}/{clip.view}/{clip.motion}",
            "frames": clip.n_frames, "height": clip.height, "width": clip.width, "dtype": "uint8",
            "raw_frame_format": "echo_frames.npy shape (frames, height, width); raw intensity values are preserved, no resampling or contrast modification",
            "playback_fps_assumption": float(recording.params.echo_fps),
            "frame_period_s": 1.0 / float(recording.params.echo_fps),
            "duration_s": recording.duration_s,
            "frame_time_semantics": "frame k is displayed on [k/fps, (k+1)/fps); frame_times_s[k] = k/fps; final frame is shown for one full period",
            "fps_note": "The reconstruction uses the caller-selected playback FPS. It is not a measured patient acquisition rate.",
            "coordinate_note": "x_coords/y_coords copied from info.mat; points_xyz copied from X_gt as (frame, point, xyz). No physical unit is assigned beyond the dataset's coordinates.",
            "points_per_frame": clip.n_points,
            "ground_truth_note": "Sparse tracked points, not a dense displacement field. NaNs are preserved.",
            "segment_counts": {str(s): int(np.sum(clip.segment_labels == s)) for s in range(1, 7)},
            "ground_truth_complete_points_first_frame": int(finite_gt[0].sum()),
            "ground_truth_nan_values_all_frames": int(np.isnan(clip.points_xyz).sum()),
        },
        "ecg": {
            "model": "ECGSYN (McSharry et al., 2003), this project's Python port",
            "requested": {"fs": recording.ecg_params.fs, "hr": recording.ecg_params.hr,
                          "hr_std": recording.ecg_params.hr_std, "noise_mv": recording.ecg_params.noise_mv,
                          "lf_hf": recording.ecg_params.lf_hf, "seed": recording.ecg_params.seed},
            "samples": int(recording.time_s.size),
            "duration_s": recording.duration_s,
            "auto_generated_beats": int(recording.ecg_params.beats),
            "beats_note": "The simulator generates extra beats internally; the exported waveform contains only the ultrasound time window.",
            "amplitude_min_mv": float(recording.amplitude_mv.min()),
            "amplitude_max_mv": float(recording.amplitude_mv.max()),
            "noise_note": "Optional zero-mean uniform noise is applied before the fractional-sample alignment interpolation.",
        },
        "alignment": {
            "anchor_frame_index_zero_based": int(recording.params.anchor_frame),
            "anchor_frame_number_one_based": int(recording.params.anchor_frame) + 1,
            "target_r_time_s": recording.target_anchor_time_s,
            "achieved_r_time_s": recording.achieved_anchor_time_s,
            "source_r_time_before_shift_s": recording.source_anchor_r_time_s,
            "shift_s": recording.shift_s,
            "method": "R peak of generated ECGSYN shifted to anchor_frame/echo_fps; ECG linearly interpolated at fs; frame ECG samples use nearest sample to frame timestamp.",
            "r_peak_semantics": "R events are the ECGSYN model's fiducial annotations mapped through the same time shift. They are not detector outputs on the interpolated waveform.",
            "rr_definition": "rr_phase = (frame_time - preceding_R_time) / (next_R_time - preceding_R_time); defined only between two in-window R events.",
            "frame_pair_columns": list(frames[0]),
            "r_event_columns": list(events[0]),
        },
        "counts": {
            "echo_frames": clip.n_frames,
            "ecg_samples": int(recording.time_s.size),
            "r_events_in_window": int(len(events)),
        },
        "statistics": {
            "rr_mean_s": float(rr.mean()) if rr.size else None,
            "rr_std_s": float(rr.std(ddof=1)) if rr.size > 1 else None,
            "r_event_times_s": [float(x) for x in recording.r_peak_times_s],
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return metadata


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a paired KU Leuven B-mode / synthetic ECG recording.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to extracted database_2d_simulations_uffc")
    parser.add_argument("--vendor", choices=VENDORS, default="ESAOTE")
    parser.add_argument("--view", choices=VIEWS, default="A2C")
    parser.add_argument("--motion", choices=MOTIONS, default="normal")
    parser.add_argument("--fps", type=float, default=20.0, help="Echo playback FPS assumption (2..120)")
    parser.add_argument("--fs", type=int, default=500, help="ECG output sampling frequency (Hz)")
    parser.add_argument("--hr", type=float, default=60.0, help="Mean heart rate (bpm)")
    parser.add_argument("--hr-std", type=float, default=1.0, help="Heart-rate variability std (bpm)")
    parser.add_argument("--noise", type=float, default=0.0, help="Maximum absolute uniform noise (mV)")
    parser.add_argument("--lf-hf", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--anchor-frame", type=int, default=0, help="Zero-based echo frame aligned to an R peak")
    parser.add_argument("--out", type=Path, default=APP_DIR / "outputs" / "paired_demo")
    return parser


def main() -> None:
    args = _cli().parse_args()
    params = PairingParams(vendor=args.vendor, view=args.view, motion=args.motion, echo_fps=args.fps,
                           ecg_fs=args.fs, hr=args.hr, hr_std=args.hr_std, noise_mv=args.noise,
                           lf_hf=args.lf_hf, seed=args.seed, anchor_frame=args.anchor_frame)
    root = find_dataset_root(args.dataset)
    recording = load_and_pair(root, params)
    meta = export_paired_recording(args.out, recording)
    print(f"Paired recording saved: {args.out.resolve()}")
    print(f"Echo: {recording.clip.n_frames} frames ({recording.clip.width}x{recording.clip.height}) at {args.fps:g} fps, duration {recording.duration_s:.3f} s")
    print(f"ECG: {recording.time_s.size} samples at {recording.ecg_params.fs} Hz, {len(recording.r_peak_times_s)} R events")
    print(f"Anchor: frame {args.anchor_frame} (0-based) <-> R at {recording.achieved_anchor_time_s:.6f} s")
    print(f"R times: {meta['statistics']['r_event_times_s']}")
    print("Files: echo_frames.npy, echo_ground_truth.npz, ecg.npy, ecg.csv, sync_pairs.csv, r_events.csv, sync_overview.png, metadata.json")


if __name__ == "__main__":
    main()
