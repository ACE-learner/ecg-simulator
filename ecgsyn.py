#!/usr/bin/env python3
"""ECGSYN synthetic ECG generator: a Python port of the original algorithm.

The waveform model and peak conventions come from:
    P. E. McSharry, G. D. Clifford, L. Tarassenko, L. A. Smith,
    "A dynamical model for generating synthetic electrocardiogram signals",
    IEEE Transactions on Biomedical Engineering, 50(3), 289-294, March 2003.

Original ECGSYN code: Copyright (c) 2003 Patrick McSharry & Gari Clifford.
This is an independent Python port, not an official PhysioNet release.
It is distributed under the GNU General Public License v2 or later, consistent
with the original implementation. NumPy supplies the FFT and deterministic
random phases, so the same seed is reproducible here but is not guaranteed to
match the old C or MATLAB programs sample-for-sample.

Outputs:
    ecg.csv         time_s, amplitude_mv, marker
    r_peaks.csv     sample_index, time_s, amplitude_mv, rr_s
    ecg.npy         float32 array of shape (samples, 2): [time_s, amplitude_mv]
    ecg_preview.png waveform with R peaks marked
    metadata.json   input parameters and basic output statistics

Peak markers: 0=none, 1=P, 2=Q, 3=R, 4=S, 5=T.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


GENERATOR_VERSION = "1.3.0"


@dataclass
class ECGParams:
    # Output sampling rate and approximate duration in heart beats.
    fs: int = 500
    beats: int = 12
    # Mean heart rate in beats/minute and its slow-variability standard deviation.
    hr: float = 60.0
    hr_std: float = 1.0
    # ZERO-MEAN UNIFORM NOISE on [-noise_mv, +noise_mv] mV; zero gives a clean ECG.
    # Thus noise_mv is the maximum absolute perturbation (half-range), not an RMS
    # or Gaussian standard deviation, and the peak-to-peak width is 2*noise_mv.
    noise_mv: float = 0.0
    lf_hf: float = 0.5
    seed: int = 1


def rr_process(p: ECGParams, sfint: int, rng: np.random.Generator,
               total_beats: int) -> np.ndarray:
    """Create the correlated RR-interval process used by ECGSYN."""
    rrmean = 60.0 / p.hr
    rrstd = 60.0 * p.hr_std / (p.hr * p.hr)
    # Original algorithm chooses a power-of-two spectrum length.
    # Provide extra samples so the requested beats and warm-up are all available.
    nrr = 1 << int(math.ceil(math.log2((total_beats + 2) * rrmean * sfint * 1.5)))
    nrr = max(nrr, 2048)

    # Angular-frequency spectral envelope: LF (0.1 Hz) + HF (0.25 Hz).
    w1 = 2.0 * math.pi * 0.1
    w2 = 2.0 * math.pi * 0.25
    c1 = 2.0 * math.pi * 0.01
    c2 = 2.0 * math.pi * 0.01
    freqs = np.fft.rfftfreq(nrr, d=1.0 / sfint)
    w = 2.0 * math.pi * freqs
    envelope = (
        p.lf_hf
        * np.exp(-0.5 * ((w - w1) / c1) ** 2)
        / math.sqrt(2.0 * math.pi * c1 * c1)
        + np.exp(-0.5 * ((w - w2) / c2) ** 2) / math.sqrt(2.0 * math.pi * c2 * c2)
    )

    # Randomise phases of all interior Fourier bins, retaining a real signal.
    spectrum = np.zeros(nrr // 2 + 1, dtype=np.complex128)
    phases = rng.uniform(0.0, 2.0 * math.pi, nrr // 2 - 1)
    spectrum[1 : nrr // 2] = np.sqrt(envelope[1 : nrr // 2]) * np.exp(1j * phases)
    rr0 = np.fft.irfft(spectrum, n=nrr)
    if np.std(rr0, ddof=1) == 0.0:
        raise ValueError("RR process has zero variance; increase hr_std or change the seed")

    # Standardise then set the requested mean and standard deviation.
    rr = rrmean + rrstd * (rr0 - np.mean(rr0)) / np.std(rr0, ddof=1)
    if np.min(rr) <= 0.05:
        raise ValueError("Generated RR interval is not positive; reduce hr_std or hr")

    return rr


def _piecewise_rr(rr: np.ndarray, total_beats: int, sfint: int) -> tuple[np.ndarray, int]:
    """Hold each sampled RR value constant during one beat at the internal rate."""
    dt = 1.0 / sfint
    rr_piecewise = np.empty((total_beats + 1) * sfint, dtype=np.float64)
    t_end = 0.0
    i = 0
    for _ in range(total_beats):
        if i >= len(rr):
            raise ValueError("RR process too short for requested beats; reduce beats or hr_std")
        t_end += rr[i]
        end = int(round(t_end / dt))
        if end >= len(rr_piecewise):
            rr_piecewise = np.pad(rr_piecewise, (0, end - len(rr_piecewise) + sfint))
        rr_piecewise[i : end + 1] = rr[i]
        i = end + 1
    return rr_piecewise[:i], i


def _derivative(t: float, state: np.ndarray, rr_piecewise: np.ndarray,
                h: float, ti: np.ndarray, ai: np.ndarray, bi: np.ndarray) -> np.ndarray:
    """ECGSYN three-dimensional dynamical-system derivative."""
    x, y, z = state
    idx = min(int(math.floor(t / h + 1e-12)), len(rr_piecewise) - 1)
    w0 = 2.0 * math.pi / rr_piecewise[idx]
    a0 = 1.0 - math.hypot(x, y)
    theta = math.atan2(y, x)
    zbase = 0.005 * math.sin(2.0 * math.pi * 0.25 * t)

    dx = a0 * x - w0 * y
    dy = a0 * y + w0 * x
    dz = -(z - zbase)
    for angle, attractor, width in zip(ti, ai, bi):
        delta = math.fmod(theta - angle, 2.0 * math.pi)
        dz += -attractor * delta * math.exp(-0.5 * (delta / width) ** 2)
    return np.array([dx, dy, dz], dtype=np.float64)


def _detect_peaks(ipeak: np.ndarray, x: np.ndarray, y: np.ndarray,
                  z: np.ndarray, fs: int, ti: np.ndarray) -> None:
    """Port of ECGSYN's phase-angle peak detector; labels are written in place."""
    n = len(z)
    theta_prev = math.atan2(y[0], x[0])
    for i in range(n - 1):
        theta_next = math.atan2(y[i + 1], x[i + 1])
        for k, target in enumerate(ti, start=1):
            if theta_prev <= target <= theta_next:
                d1 = target - theta_prev
                d2 = theta_next - target
                ipeak[i if d1 < d2 else i + 1] = k
                break
        theta_prev = theta_next

    # Snap phase-crossing markers to the actual local maximum/minimum.
    radius = max(2, int(math.ceil(fs / 64.0)))
    for i in range(n):
        kind = int(ipeak[i])
        if kind == 0:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        if kind in (1, 3, 5):       # P, R, T are maxima
            target = lo + int(np.argmax(z[lo:hi]))
        elif kind in (2, 4):        # Q, S are minima
            target = lo + int(np.argmin(z[lo:hi]))
        else:
            continue
        if target != i:
            ipeak[target] = kind
            ipeak[i] = 0


def generate_ecg(params: ECGParams):
    """Return (time_s, amplitude_mv, markers, r_peak_indices)."""
    validate_parameters(params)

    rng = np.random.default_rng(params.seed)
    # Internal integration is at least about 1 kHz for accurate waveform shape.
    q = max(1, int(round(1024.0 / params.fs)))
    sfint = q * params.fs
    h = 1.0 / sfint
    # Simulate warm-up beats and two trailing beats. This removes the initial
    # condition's partial R wave and gives a complete T wave after the last beat.
    warmup_beats = 2
    total_beats = warmup_beats + params.beats + 2
    rr = rr_process(params, sfint, rng, total_beats)
    rr_piecewise, nt = _piecewise_rr(rr, total_beats, sfint)

    # Attractor angles, heights, and widths: P, Q, R, S, T.
    ti = np.radians([-60.0, -15.0, 0.0, 15.0, 90.0])
    ai = np.array([1.2, -5.0, 30.0, -7.5, 0.75], dtype=np.float64)
    bi = np.array([0.25, 0.1, 0.1, 0.1, 0.4], dtype=np.float64)
    hrfact = math.sqrt(params.hr / 60.0)
    hrfact2 = math.sqrt(hrfact)
    bi *= hrfact
    ti *= np.array([hrfact2, hrfact, 1.0, hrfact, 1.0])

    # Fixed-step RK4 integration of the 3-D state.
    state = np.array([1.0, 0.0, 0.04], dtype=np.float64)
    trace = np.empty((nt, 3), dtype=np.float64)
    for i in range(nt):
        trace[i] = state
        t = i * h
        k1 = _derivative(t, state, rr_piecewise, h, ti, ai, bi)
        k2 = _derivative(t + h / 2, state + h * k1 / 2, rr_piecewise, h, ti, ai, bi)
        k3 = _derivative(t + h / 2, state + h * k2 / 2, rr_piecewise, h, ti, ai, bi)
        k4 = _derivative(t + h, state + h * k3, rr_piecewise, h, ti, ai, bi)
        state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    # Decimate internal state to requested ECG sample rate.
    trace = trace[::q]
    n = len(trace)
    time_full = np.arange(n, dtype=np.float64) / params.fs
    x, y, z = trace[:, 0].copy(), trace[:, 1].copy(), trace[:, 2].copy()

    ipeak = np.zeros(n, dtype=np.uint8)
    _detect_peaks(ipeak, x, y, z, params.fs, ti)

    # The model starts on the R-wave attractor, so sample zero is the tail of a
    # partial beat. Discard warm-up beats, then cut a full physiological window:
    # from shortly before an R peak through the T wave of the final kept beat.
    all_r = np.flatnonzero(ipeak == 3)
    all_r = all_r[all_r > max(2, int(round(0.05 * params.fs)))]
    needed = warmup_beats + params.beats + 1
    if len(all_r) < needed:
        raise RuntimeError("Internal R-peak count was too low; increase beats or adjust parameters")
    rr_median_s = float(np.median(np.diff(all_r)) / params.fs)
    lead = int(round(0.30 * rr_median_s * params.fs))
    r_first = int(all_r[warmup_beats])
    r_after_last = int(all_r[warmup_beats + params.beats])
    start = max(0, r_first - lead)
    end = r_after_last - lead
    if end <= start:
        raise RuntimeError("Invalid trim window")
    time_s = time_full[start:end] - time_full[start]
    signal_trace = z[start:end].copy()
    markers = ipeak[start:end].copy()

    # Match original output scaling: clean signal spans -0.4 to +1.2 mV.
    zmin, zmax = float(np.min(signal_trace)), float(np.max(signal_trace))
    signal = (signal_trace - zmin) * 1.6 / (zmax - zmin) - 0.4
    if params.noise_mv:
        signal += params.noise_mv * rng.uniform(-1.0, 1.0, len(signal))

    r_indices = np.flatnonzero(markers == 3)
    if len(r_indices) != params.beats:
        raise RuntimeError(f"Expected {params.beats} complete R peaks, detected {len(r_indices)}")
    return time_s, signal, markers, r_indices


def generate_ecg_with_rr(params: ECGParams, rr_intervals_s):
    """Generate ECGSYN with an explicit beat-to-beat RR schedule.

    ``rr_intervals_s`` contains the intervals between consecutive exported
    R peaks, so it must have ``params.beats - 1`` positive finite entries.
    The interval schedule replaces the stochastic heart-rate/HRV process,
    but the same 3-D ECGSYN dynamics, fiducial attractors, RK4 integration,
    peak annotation and amplitude scaling are used.  A short constant warm-up
    removes the initial condition; two trailing intervals let the last kept
    R peak be detected and its T wave be represented.

    R landmarks fall on the prescribed cumulative boundaries (subject only
    to output-sample rounding).  The returned time axis keeps the same
    convention as :func:`generate_ecg`: it starts shortly before the first
    exported R peak; thus the first R is not at time zero.

    This is a controlled synthetic generation primitive.  It does not infer
    physiology from the prescribed intervals or validate them clinically.
    """
    validate_parameters(params)
    try:
        raw_intervals = np.asarray(rr_intervals_s)
        if raw_intervals.dtype.kind == "b":
            raise ValueError("rr_intervals_s must not contain booleans")
        intervals = np.asarray(rr_intervals_s, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("rr_intervals_s must be a one-dimensional numeric sequence") from exc
    if intervals.ndim != 1 or intervals.size != params.beats - 1:
        raise ValueError("rr_intervals_s must contain exactly beats - 1 RR intervals")
    if (not np.all(np.isfinite(intervals)) or np.any(intervals <= 0.0)
            or np.any(intervals < 0.25 - 1e-12) or np.any(intervals > 3.0 + 1e-12)):
        raise ValueError("each prescribed RR interval must be finite and within 0.25..3.0 s")
    mean_rr = float(np.mean(intervals))
    effective_hr = 60.0 / mean_rr
    if not 20.0 <= effective_hr <= 240.0:
        raise ValueError("mean prescribed RR implies a heart rate outside 20..240 bpm")

    rng = np.random.default_rng(params.seed)
    q = max(1, int(round(1024.0 / params.fs)))
    sfint = q * params.fs
    h = 1.0 / sfint
    warmup_beats = 2
    trailing_beats = 2
    # Explicitly construct the piecewise angular speed beat by beat.  Do not
    # feed these intervals to the legacy stochastic rr_process: that path is
    # intentionally preserved for generate_ecg's golden regression.
    warmup_rr = float(np.median(intervals))
    schedule = np.concatenate((np.full(warmup_beats, warmup_rr), intervals,
                               np.full(trailing_beats, warmup_rr)))
    boundaries = np.rint(np.cumsum(schedule) / h).astype(np.int64)
    starts = np.r_[0, boundaries[:-1]]
    nt = int(boundaries[-1]) + 1
    rr_piecewise = np.empty(nt, dtype=np.float64)
    for start_i, end_i, rr_value in zip(starts, boundaries, schedule):
        rr_piecewise[start_i : end_i + 1] = rr_value

    ti = np.radians([-60.0, -15.0, 0.0, 15.0, 90.0])
    ai = np.array([1.2, -5.0, 30.0, -7.5, 0.75], dtype=np.float64)
    bi = np.array([0.25, 0.1, 0.1, 0.1, 0.4], dtype=np.float64)
    hrfact = math.sqrt(effective_hr / 60.0)
    hrfact2 = math.sqrt(hrfact)
    bi *= hrfact
    ti *= np.array([hrfact2, hrfact, 1.0, hrfact, 1.0])

    state = np.array([1.0, 0.0, 0.04], dtype=np.float64)
    trace = np.empty((nt, 3), dtype=np.float64)
    for i in range(nt):
        trace[i] = state
        t = i * h
        k1 = _derivative(t, state, rr_piecewise, h, ti, ai, bi)
        k2 = _derivative(t + h / 2, state + h * k1 / 2, rr_piecewise, h, ti, ai, bi)
        k3 = _derivative(t + h / 2, state + h * k2 / 2, rr_piecewise, h, ti, ai, bi)
        k4 = _derivative(t + h, state + h * k3, rr_piecewise, h, ti, ai, bi)
        state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    trace = trace[::q]
    n = len(trace)
    time_full = np.arange(n, dtype=np.float64) / params.fs
    x, y, z = trace[:, 0].copy(), trace[:, 1].copy(), trace[:, 2].copy()
    ipeak = np.zeros(n, dtype=np.uint8)
    _detect_peaks(ipeak, x, y, z, params.fs, ti)

    # An R wave is expected at the end of each prescription boundary.  The
    # angular ODE has theta' = omega exactly, so these are deterministic
    # phase landmarks rather than peaks detected from noisy output samples.
    expected = boundaries[warmup_beats - 1 : warmup_beats + len(intervals)] // q
    all_r = np.flatnonzero(ipeak == 3)
    matched = []
    for expected_i in expected:
        nearest = all_r[int(np.argmin(np.abs(all_r - expected_i)))]
        if abs(int(nearest) - int(expected_i)) > 1:
            raise RuntimeError("Internal prescribed-R landmark was not recovered by ECGSYN")
        matched.append(int(nearest))
    r_first = matched[0]
    r_after_last = int(boundaries[warmup_beats + len(intervals)] // q)
    if r_after_last <= matched[-1] or r_after_last >= n:
        raise RuntimeError("Insufficient trailing ECGSYN integration for prescribed schedule")
    lead = int(round(0.30 * float(np.median(intervals)) * params.fs))
    start = max(0, r_first - lead)
    end = r_after_last - lead
    if end <= start or end > n:
        raise RuntimeError("Invalid trim window for prescribed RR schedule")
    time_s = time_full[start:end] - time_full[start]
    signal_trace = z[start:end].copy()
    markers = ipeak[start:end].copy()
    zmin, zmax = float(np.min(signal_trace)), float(np.max(signal_trace))
    if not math.isfinite(zmin) or not math.isfinite(zmax) or zmax <= zmin:
        raise RuntimeError("Degenerate ECGSYN waveform for prescribed RR schedule")
    signal = (signal_trace - zmin) * 1.6 / (zmax - zmin) - 0.4
    if params.noise_mv:
        signal += params.noise_mv * rng.uniform(-1.0, 1.0, len(signal))
    r_indices = np.flatnonzero(markers == 3)
    if len(r_indices) != params.beats:
        raise RuntimeError(f"Expected {params.beats} complete R peaks, detected {len(r_indices)}")
    return time_s, signal, markers, r_indices


def validate_parameters(params: ECGParams) -> None:
    """Reject values outside the supported, self-tested operating envelope.

    These are synthetic-data engineering limits, not physiological limits.
    The relative-variability rule keeps the requested zero-mean RR modulation
    well inside the positive-RR envelope; it is independent of sampling rate.
    """
    for name in ("fs", "beats", "seed"):
        value = getattr(params, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number")
    if not 100 <= params.fs <= 4000:
        raise ValueError("fs is outside the supported range 100..4000 Hz")
    if not 2 <= params.beats <= 500:
        raise ValueError("beats is outside the supported range 2..500")
    if not 0 <= params.seed <= 2**31 - 1:
        raise ValueError("seed is outside the supported range 0..2147483647")

    for name in ("hr", "hr_std", "noise_mv", "lf_hf"):
        value = getattr(params, name)
        if not isinstance(value, (int, float, np.number)) or isinstance(value, (bool, np.bool_)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    if not 20.0 <= params.hr <= 240.0:
        raise ValueError("hr is outside the supported range 20..240 bpm")
    if not 0.0 <= params.hr_std <= 15.0:
        raise ValueError("hr_std is outside the supported range 0..15 bpm")
    if params.hr_std > 0.25 * params.hr + 1e-12:
        raise ValueError(
            f"hr_std is too large relative to hr: keep hr_std <= 0.25*hr "
            f"(<= {0.25 * params.hr:g} bpm at hr={params.hr:g})"
        )
    if not 0.0 <= params.noise_mv <= 1.0:
        raise ValueError("noise_mv is outside the supported range 0..1 mV")
    if not math.isfinite(float(params.lf_hf)) or float(params.lf_hf) < 0.0:
        raise ValueError("lf_hf must be a finite, non-negative number; default is 0.5")


def export_data(out_dir: Path, p: ECGParams, time_s, signal, markers, r_indices) -> dict:
    """Write the numerical ECG result and metadata; no plotting backend involved."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.column_stack((time_s, signal, markers.astype(np.float64)))
    np.savetxt(out_dir / "ecg.csv", data, delimiter=",", fmt=["%.6f", "%.8f", "%d"],
               header="time_s,amplitude_mv,marker", comments="")

    rr_s = np.diff(time_s[r_indices])
    peaks = np.column_stack((r_indices, time_s[r_indices], signal[r_indices], np.r_[np.nan, rr_s]))
    np.savetxt(out_dir / "r_peaks.csv", peaks, delimiter=",", fmt=["%d", "%.6f", "%.8f", "%.8f"],
               header="sample_index,time_s,amplitude_mv,rr_s", comments="")
    np.save(out_dir / "ecg.npy", np.column_stack((time_s, signal)).astype(np.float32))

    counts = {name: int(np.sum(markers == k)) for k, name in enumerate(["none", "P", "Q", "R", "S", "T"])}
    meta = {
        "generator_version": GENERATOR_VERSION,
        "model": "ECGSYN dynamical ECG model (McSharry et al., 2003), Python port",
        "parameters": asdict(p),
        "samples": int(len(time_s)),
        "duration_s": float(time_s[-1] + 1.0 / p.fs),
        "heartbeat_count": len(r_indices),
        "amplitude_min_mv": float(signal.min()),
        "amplitude_max_mv": float(signal.max()),
        "peak_counts": counts,
        "r_peak_times_s": [round(float(x), 6) for x in time_s[r_indices]],
        "rr_mean_s": float(np.mean(rr_s)) if len(rr_s) else None,
        "rr_std_s": float(np.std(rr_s, ddof=1)) if len(rr_s) > 1 else None,
        "noise_model": {
            "distribution": "uniform",
            "mean_mv": 0.0,
            "half_range_mv": float(p.noise_mv),
            "peak_to_peak_mv": float(2.0 * p.noise_mv),
            "note": "Added independently at output samples after clean scaling; not Gaussian and not a sampling ADC noise model.",
        },
        "r_peak_semantics": "Model-derived fiducial indices from the clean trajectory, before additive output noise; these are reference annotations, not detections made on the noisy waveform.",
        "validation_scope": "Synthetic engineering fixture; implementation checks only, not clinical validation or a calibration reference.",
        "note": "Synthetic waveform only; not a measurement from a patient.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def save_outputs(out_dir: Path, p: ECGParams, time_s, signal, markers, r_indices, plot_seconds: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = export_data(out_dir, p, time_s, signal, markers, r_indices)

    # Readable preview: first few beats plus a full-recording strip.
    visible = min(float(time_s[-1]) + 1.0 / p.fs, max(plot_seconds, 1.0 / p.hr * 4.0))
    mask = time_s <= visible
    fig, (ax, ax_all) = plt.subplots(2, 1, figsize=(12, 5.6), gridspec_kw={"height_ratios": [3, 1]},
                                     sharex=False, constrained_layout=True)
    ax.plot(time_s[mask], signal[mask], color="#1f77b4", linewidth=1.2, label="Synthetic ECG")
    r_vis = r_indices[time_s[r_indices] <= visible]
    ax.scatter(time_s[r_vis], signal[r_vis], color="#d62728", s=34, zorder=4, label="R peaks")
    for idx in r_vis:
        ax.annotate(f"{time_s[idx]:.3f}s", (time_s[idx], signal[idx]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.5, color="#a00000")
    ax.set_xlim(0, visible)
    ax.set_ylim(float(signal[mask].min()) - 0.12, float(signal[mask].max()) + 0.25)
    ax.set_ylabel("Amplitude (mV)")
    ax.set_title(f"ECGSYN synthetic ECG  |  fs={p.fs} Hz, mean HR={p.hr:g} bpm, seed={p.seed}")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    ax_all.plot(time_s, signal, color="#444444", linewidth=0.6)
    ax_all.scatter(time_s[r_indices], signal[r_indices], color="#d62728", s=12)
    ax_all.set_xlim(0, float(time_s[-1]) + 1.0 / p.fs)
    ax_all.set_xlabel("Time (s)")
    ax_all.set_ylabel("Full")
    ax_all.grid(True, alpha=0.2)
    fig.savefig(out_dir / "ecg_preview.png", dpi=160)
    plt.close(fig)
    return meta


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a synthetic ECG with the ECGSYN model.")
    parser.add_argument("--interactive", action="store_true",
                        help="Ask for parameters one by one at the keyboard")
    parser.add_argument("--fs", type=int, default=500, help="ECG output sampling frequency in Hz (default: 500)")
    parser.add_argument("--beats", type=int, default=12, help="Number of complete heartbeats (default: 12)")
    parser.add_argument("--hr", type=float, default=60.0, help="Mean heart rate in bpm (default: 60)")
    parser.add_argument("--hr-std", type=float, default=1.0, help="Heart-rate variability std in bpm (default: 1)")
    parser.add_argument("--noise", type=float, default=0.0, help="Maximum absolute uniform-noise amplitude in mV (bounds: +/- value; peak-to-peak width is 2x; default: 0)")
    parser.add_argument("--lf-hf", type=float, default=0.5, help="LF/HF ratio (default: 0.5)")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    parser.add_argument("--plot-seconds", type=float, default=8.0, help="Seconds shown in the zoomed preview")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs" / "demo",
                        help="Output directory")
    return parser.parse_args()


def _ask_value(label, default, convert, is_valid, requirement):
    """Prompt until Enter (use default) or a valid value is entered."""
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = convert(raw)
        except ValueError:
            value = None
        if value is not None and is_valid(value):
            return value
        print(f"  Input not valid: {requirement}. Please try again.")


def interactive_settings():
    print("=" * 58)
    print("ECGSYN synthetic ECG - custom parameters")
    print("Press Enter directly to accept the value in [brackets].")
    print("=" * 58)
    fs = _ask_value("Sampling rate fs (Hz)", 500, int, lambda v: 100 <= v <= 4000,
                    "a whole number between 100 and 4000")
    beats = _ask_value("Number of complete heartbeats", 12, int, lambda v: 2 <= v <= 500,
                       "a whole number between 2 and 500")
    hr = _ask_value("Mean heart rate (bpm)", 60.0, float, lambda v: 20.0 <= v <= 240.0,
                    "a number between 20 and 240")
    hr_std = _ask_value("Heart-rate variability std (bpm, 0 = regular)", 1.0, float,
                        lambda v: 0.0 <= v <= min(15.0, 0.25 * hr),
                        f"a number between 0 and {min(15.0, 0.25 * hr):g} (0.25 x heart rate)")
    noise = _ask_value("Uniform noise half-range +/- (mV, 0 = clean)", 0.0, float,
                       lambda v: 0.0 <= v <= 1.0, "a number between 0 and 1")
    seed = _ask_value("Random seed (same seed = same result)", 1, int, lambda v: 0 <= v <= 2**31 - 1,
                      "a whole number between 0 and 2147483647")
    p = ECGParams(fs=fs, beats=beats, hr=hr, hr_std=hr_std, noise_mv=noise, seed=seed)
    out_dir = Path(__file__).resolve().parent / "outputs" / "custom"
    return p, out_dir, 8.0


def main():
    if "--interactive" in sys.argv[1:]:
        p, out_dir, plot_seconds = interactive_settings()
    else:
        args = parse_args()
        p = ECGParams(fs=args.fs, beats=args.beats, hr=args.hr, hr_std=args.hr_std,
                      noise_mv=args.noise, lf_hf=args.lf_hf, seed=args.seed)
        out_dir = args.out.resolve()
        plot_seconds = args.plot_seconds
    try:
        time_s, signal, markers, r_indices = generate_ecg(p)
        if len(r_indices) < 2:
            raise RuntimeError("Too few R peaks were detected; request more beats")
    except (ValueError, RuntimeError) as exc:
        print(f"ECG generation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    meta = save_outputs(out_dir, p, time_s, signal, markers, r_indices, plot_seconds)
    print(f"Generated {meta['samples']} samples, {meta['duration_s']:.3f} s, fs={p.fs} Hz")
    print(f"R peaks: {len(r_indices)}; mean RR={meta['rr_mean_s']:.4f} s "
          f"({60.0 / meta['rr_mean_s']:.2f} bpm); RR std={meta['rr_std_s']:.4f} s")
    print(f"Amplitude range: {meta['amplitude_min_mv']:.3f} to {meta['amplitude_max_mv']:.3f} mV")
    print(f"Output folder: {out_dir}")


if __name__ == "__main__":
    main()
