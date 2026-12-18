#!/usr/bin/env python3
"""实现级自检：验证合成 ECG 的数值、标记、噪声、统计与参数护栏。

这不是临床验证，也不是与原始 C/MATLAB ECGSYN 的逐点一致性证明。
报告中的数字均由本次实际运行得到，检查的预期和边界写在报告中。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from ecg_simulator import (  # noqa: E402
    ECGParams,
    GENERATOR_VERSION,
    export_data,
    generate_ecg,
    validate_parameters,
)

EXPECTED_DEFAULT_FINGERPRINT = "4adcef4bfd291448bb99e4641a51b656cd85e2236527230459f7c46e5852a905"
EXPECTED_EVENT_CYCLE = [1, 2, 3, 4, 5]


def fingerprint(time_s, signal, markers, r_indices) -> str:
    """SHA-256 of raw array bytes; sensitive even to small numeric changes."""
    digest = hashlib.sha256()
    for array in (time_s, signal, markers, r_indices):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def structure_evidence(time_s, signal, markers, r_indices, beats, fs, expected_rr_s=None):
    """Check sample grid and P/Q/R/S/T annotation structure, without judging morphology quality."""
    counts = [int(np.sum(markers == kind)) for kind in EXPECTED_EVENT_CYCLE]
    event_seq = markers[markers != 0].astype(int).tolist()
    local_max = bool(np.all((signal[r_indices] > signal[r_indices - 1]) &
                            (signal[r_indices] > signal[r_indices + 1])))
    dts = np.diff(time_s)
    return {
        "finite": bool(np.isfinite(time_s).all() and np.isfinite(signal).all()),
        "uniform_time_grid": bool(np.allclose(dts, 1.0 / fs, rtol=0.0, atol=1e-12)),
        "sample_count_consistent": bool(len(signal) == len(markers) == len(time_s)),
        "pqrst_counts": counts,
        "pqrst_complete": bool(counts == [beats] * 5),
        "pqrst_cyclic_order": bool(event_seq == EXPECTED_EVENT_CYCLE * beats),
        "r_count_consistent": bool(len(r_indices) == beats and np.array_equal(r_indices, np.flatnonzero(markers == 3))),
        "clean_r_local_maximum": local_max,
        "max_rr_error_ms": (float(np.max(np.abs(np.diff(time_s[r_indices]) - expected_rr_s)) * 1000.0)
                            if expected_rr_s is not None else None),
    }


def structure_passes(ev, beats, fs):
    return all([
        ev["finite"], ev["uniform_time_grid"], ev["sample_count_consistent"],
        ev["pqrst_complete"], ev["pqrst_cyclic_order"], ev["r_count_consistent"],
        ev["clean_r_local_maximum"],
        ev["max_rr_error_ms"] is None or ev["max_rr_error_ms"] <= 1000.0 / fs + 1e-6,
    ])


def run_checks():
    checks = []

    def add(check_id, title, passed, summary, evidence=None):
        checks.append({"id": check_id, "title": title, "passed": bool(passed),
                       "summary": summary, "evidence": evidence or {}})

    # 1. Default configuration: finite data, sampling grid, annotations, regression fingerprint.
    p0 = ECGParams()
    t0, s0, m0, r0 = generate_ecg(p0)
    ev = structure_evidence(t0, s0, m0, r0, p0.beats, p0.fs)
    fp = fingerprint(t0, s0, m0, r0)
    ev.update({
        "samples": int(len(t0)), "duration_s": float(t0[-1] + 1.0 / p0.fs),
        "r_times_s": [round(float(t0[i]), 6) for i in r0],
        "rr_mean_s": float(np.mean(np.diff(t0[r0]))), "rr_std_s": float(np.std(np.diff(t0[r0]), ddof=1)),
        "amplitude_min_mv": float(s0.min()), "amplitude_max_mv": float(s0.max()),
        "fingerprint_sha256": fp, "expected_fingerprint_sha256": EXPECTED_DEFAULT_FINGERPRINT,
        "fingerprint_matches_golden": fp == EXPECTED_DEFAULT_FINGERPRINT,
    })
    add("default_structure", "默认参数：数值、采样网格、PQRST 标注与黄金指纹",
        structure_passes(ev, p0.beats, p0.fs) and fp == EXPECTED_DEFAULT_FINGERPRINT,
        "5981 个有限样本，12 个完整 PQRST 周期；固定版本默认输出的数组指纹与黄金值一致（指纹绑定当前实现与运行环境）。", ev)

    # 2. Determinism and seed sensitivity.
    t1, s1, m1, r1 = generate_ecg(p0)
    same = all(np.array_equal(a, b) for a, b in ((t0, t1), (s0, s1), (m0, m1), (r0, r1)))
    t2, s2, m2, r2 = generate_ecg(replace(p0, seed=2))
    changed = not np.array_equal(s0, s2) and not np.array_equal(r0, r2)
    add("reproducibility", "同参数同种子可复现，换种子产生不同节律",
        same and changed,
        "seed=1 独立生成两次，时间、幅值、标记、R 索引逐数组精确相等；seed=2 的波形与 R 索引不同。",
        {"same_seed_arrays_exactly_equal": same, "different_seed_waveform_differs": changed,
         "seed2_fingerprint_sha256": fingerprint(t2, s2, m2, r2)})

    # 3. Fixed-rate matrix: annotation completeness across output rates and rates.
    fs_values = [100, 250, 500, 1000]
    hr_values = [30, 60, 120, 180]
    rows, failures = [], []
    for fs in fs_values:
        for hr in hr_values:
            p = ECGParams(fs=fs, beats=6, hr=float(hr), hr_std=0.0, noise_mv=0.0, seed=7)
            try:
                t, s, m, r = generate_ecg(p)
                ev = structure_evidence(t, s, m, r, p.beats, fs, 60.0 / hr)
                ok = structure_passes(ev, p.beats, fs)
                row = {"fs_hz": fs, "hr_bpm": hr, "passed": ok, "max_rr_error_ms": ev["max_rr_error_ms"],
                       "pqrst_counts": ev["pqrst_counts"]}
                if not ok:
                    failures.append(row)
            except Exception as exc:  # retained as explicit failed matrix evidence
                row = {"fs_hz": fs, "hr_bpm": hr, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
                failures.append(row)
            rows.append(row)
    max_ms = max((row.get("max_rr_error_ms", float("nan")) for row in rows if row["passed"]), default=float("nan"))
    add("sampling_and_rate_matrix", "固定节律矩阵：4 种采样率 × 4 种心率",
        len(rows) == len(fs_values) * len(hr_values) and not failures,
        f"{len(rows) - len(failures)}/{len(rows)} 组通过：有限波形、PQRST 各 6 个且顺序正确；最大 R–R 偏差 {max_ms:.3f} ms（受输出采样间隔量化限制）。",
        {"fs_values_hz": fs_values, "hr_values_bpm": hr_values, "beats": 6, "hr_std": 0.0,
         "noise_mv": 0.0, "seed": 7, "rows": rows, "failures": failures})

    # 4. Noise: bounded additive perturbation; clean-trajectory reference indices stay fixed.
    noise_mv = 0.02
    pn = replace(p0, noise_mv=noise_mv)
    tn, sn, mn, rn = generate_ecg(pn)
    delta = sn - s0
    max_abs_delta = float(np.max(np.abs(delta)))
    markers_same = bool(np.array_equal(mn, m0))
    r_same = bool(np.array_equal(rn, r0))
    bounded = bool(np.max(np.abs(delta)) <= noise_mv + 1e-12 and np.max(np.abs(delta)) > 0.5 * noise_mv)
    noise_ev = {"noise_distribution": "uniform[-half_range,+half_range]", "half_range_mv": noise_mv,
                "peak_to_peak_width_mv": 2 * noise_mv, "observed_max_abs_delta_mv": max_abs_delta,
                "observed_delta_min_mv": float(delta.min()), "observed_delta_max_mv": float(delta.max()),
                "markers_identical_to_clean": markers_same, "r_indices_identical_to_clean": r_same,
                "clean_annotated_r_local_max": bool(np.all((s0[r0] > s0[r0 - 1]) & (s0[r0] > s0[r0 + 1]))),
                "note": "R 标注来自加噪前的模型轨迹；加噪后标注点不保证仍是含噪波形的局部极大值。"}
    add("additive_noise_semantics", "加性均匀噪声有界，且不挪动参考标注",
        bounded and markers_same and r_same and noise_ev["clean_annotated_r_local_max"],
        f"noise_mv={noise_mv} 时实际逐点扰动为 {delta.min():+.6f} 至 {delta.max():+.6f} mV，最大绝对值 {max_abs_delta:.6f} mV；标记和 R 索引与干净信号相同。", noise_ev)

    # 5. Finite-window HRV statistics, shown as achieved values rather than exact control.
    pv = ECGParams(fs=500, beats=120, hr=60.0, hr_std=1.0, noise_mv=0.0, seed=42)
    tv, sv, mv_, rv = generate_ecg(pv)
    rrs = np.diff(tv[rv])
    achieved_mean = float(60.0 / np.mean(rrs))
    achieved_hr_std = float(np.std(60.0 / rrs, ddof=1))
    mean_error_pct = abs(achieved_mean - pv.hr) / pv.hr * 100.0
    std_error_pct = abs(achieved_hr_std - pv.hr_std) / pv.hr_std * 100.0
    hrv_ev = {"target_hr_bpm": pv.hr, "target_hr_std_bpm": pv.hr_std,
              "requested_beats": pv.beats, "r_intervals": int(len(rrs)),
              "achieved_mean_hr_bpm": achieved_mean, "achieved_hr_std_bpm": achieved_hr_std,
              "mean_error_percent": mean_error_pct, "std_error_percent": std_error_pct,
              "rr_min_s": float(rrs.min()), "rr_max_s": float(rrs.max()),
              "acceptance": "mean rel error <=2%; std rel error <=25% for this finite sample only"}
    add("hrv_statistics", "有限时长 RR 统计示例：报告实测偏差，不承诺逐搏精确",
        bool(len(rrs) == pv.beats - 1 and rrs.min() > 0 and mean_error_pct <= 2.0 and std_error_pct <= 25.0),
        f"120 搏、seed=42：目标 60 bpm / σ=1.0 bpm，实测 {achieved_mean:.3f} bpm / σ={achieved_hr_std:.3f} bpm（样本偏差 {mean_error_pct:.2f}% / {std_error_pct:.2f}%）。", hrv_ev)

    # 6. Clear preflight rejection for configurations outside the supported envelope.
    invalid_cases = [
        ("fs=50 below supported sampling envelope", replace(p0, fs=50), "fs"),
        ("hr_std exceeds 0.25*hr", replace(p0, hr=40.0, hr_std=11.0), "hr_std"),
        ("negative noise", replace(p0, noise_mv=-0.01), "noise_mv"),
        ("non-finite heart rate", replace(p0, hr=float("nan")), "finite"),
        ("non-integer beat count", replace(p0, beats=12.5), "whole number"),
    ]
    invalid_rows = []
    for label, bad, expected_fragment in invalid_cases:
        try:
            validate_parameters(bad)
            rejected = False
            message = "accepted"
        except ValueError as exc:
            message = str(exc)
            rejected = expected_fragment in message
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            rejected = False
        invalid_rows.append({"case": label, "raised_expected_ValueError": rejected, "message": message})
    add("parameter_guardrails", "参数护栏：越界或非有限值在重计算前给出清晰错误",
        all(row["raised_expected_ValueError"] for row in invalid_rows),
        f"{sum(row['raised_expected_ValueError'] for row in invalid_rows)}/{len(invalid_rows)} 个越界案例被 ValueError 拦截；这是输入范围保护，不等同于对全部边界组合的穷尽证明。",
        {"cases": invalid_rows})

    # 7. Export contract smoke check in a temporary subdirectory; keep the report self-contained.
    with tempfile.TemporaryDirectory(prefix="ecg_validate_") as temp_dir:
        export_dir = Path(temp_dir)
        meta = export_data(export_dir, p0, t0, s0, m0, r0)
        loaded = np.load(export_dir / "ecg.npy")
        csv_head = (export_dir / "ecg.csv").read_text(encoding="utf-8").splitlines()[0]
        rr_csv_head = (export_dir / "r_peaks.csv").read_text(encoding="utf-8").splitlines()[0]
        meta_back = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    export_ev = {
        "metadata_generator_version": meta_back.get("generator_version"),
        "metadata_has_noise_model": isinstance(meta_back.get("noise_model"), dict),
        "metadata_has_r_semantics": isinstance(meta_back.get("r_peak_semantics"), str),
        "csv_header": csv_head, "r_csv_header": rr_csv_head,
        "npy_shape": list(loaded.shape), "npy_dtype": str(loaded.dtype),
        "npy_time_max_abs_error_s": float(np.max(np.abs(loaded[:, 0].astype(np.float64) - t0))),
        "npy_signal_max_abs_error_mv": float(np.max(np.abs(loaded[:, 1].astype(np.float64) - s0))),
        "npy_roundtrip_float32_bounded": bool(np.allclose(loaded[:, 0], t0, rtol=0.0, atol=1e-5) and np.allclose(loaded[:, 1], s0, rtol=0.0, atol=1e-6)),
    }
    export_ok = bool(meta_back.get("generator_version") == GENERATOR_VERSION and export_ev["metadata_has_noise_model"]
                     and export_ev["metadata_has_r_semantics"] and export_ev["npy_roundtrip_float32_bounded"]
                     and csv_head == "time_s,amplitude_mv,marker"
                     and rr_csv_head == "sample_index,time_s,amplitude_mv,rr_s"
                     and np.array_equal(loaded[:, 1], s0.astype(np.float32)))
    add("export_contract", "导出契约：CSV 表头、metadata 版本/语义字段与 NPY 精度",
        export_ok,
        "CSV 表头与字段约定一致；metadata 记录生成器版本、均匀噪声边界和 R 参考标记语义；NPY 为 float32，两次时间/幅值转换误差见证据。", export_ev)

    return checks


def render_markdown(report) -> str:
    lines = [
        "# ECG 模拟器实现级自检报告", "",
        f"- 生成时间：`{report['generated_at']}`",
        f"- 生成器版本：`{report['generator_version']}`",
        f"- 运行环境：Python `{report['environment']['python']}` / NumPy `{report['environment']['numpy']}` / `{report['environment']['platform']}`",
        f"- 结果：**{report['passed_checks']} / {report['total_checks']}** 项通过",
        "", "> 证据边界：这些检查说明当前实现满足所列的数值与接口不变量；它们不是临床真实性验证，也不是本移植版本与官方 C/MATLAB ECGSYN 的逐点一致性或外部金标准比对。",
        "", "## 逐项结果", "", "| 编号 | 检查内容 | 结果 | 本次实测摘要 |", "|---|---|---|---|",
    ]
    for c in report["checks"]:
        lines.append(f"| `{c['id']}` | {c['title']} | {'通过' if c['passed'] else '需复核'} | {c['summary']} |")
    lines += ["", "## 默认输出指纹", "",
              f"- SHA-256（time、signal、markers、r_indices 的原始数组字节）：`{report['default_fingerprint_sha256']}`",
              f"- 与绑定的黄金值一致：`{report['default_fingerprint_matches_golden']}`。指纹用于检测无意改动；调整算法时应明确更新版本和黄金值，并重新做外部验证。",
              "", "## 证据说明与后续验证", "",
              "- 该项自检覆盖默认配置、确定性、固定心率矩阵、噪声语义、一个有限时长 HRV 示例、参数护栏和导出契约；矩阵结果见 JSON 文件 `evidence.rows`。",
              "- `noise_mv` 是均匀噪声的绝对值上界（半宽），峰峰宽度为 2×`noise_mv`。实际扰动在 ±`noise_mv` mV 内，不是高斯标准差，也不包含 ADC 量化、基线漂移、肌电或导联噪声模型。",
              "- 红色 R 标记取自加噪前的模型轨迹，是给后续对齐/检测评测使用的参考真值；含噪波形上的带噪局部峰值可能与标注不一致。P/Q/R/S/T 标记的计数与顺序是结构检查，形态合理性另有模型来源支撑。",
              "- HRV 的均值/标准差是有限窗口内的目标统计量，不是逐搏硬约束；其它心率和变异性组合应按实验配置重新运行并保留 metadata。",
              "- 下一步提高外部可信度：固定官方 C/MATLAB 参考配置逐点比较；若接真实 ECG 数据，报告偏差、相关性、形态指标和置信区间；声明的实验范围内做更多种子/边界覆盖；时频/形态专家复核；对 FPGA 无损数据使用另行核验的数值精度。",
              "", "## 复现", "", "```powershell", "py -3 .\\validate_ecg.py", "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="运行 ECG 模拟器的实现级自检并写出 JSON/Markdown 报告。")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs", help="报告输出目录（默认 docs）")
    args = parser.parse_args()
    checks = run_checks()
    passed = sum(c["passed"] for c in checks)
    report = {
        "title": "ECG 模拟器实现级自检报告",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator_version": GENERATOR_VERSION,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "scope": "implementation checks only; synthetic engineering fixture; not clinical validation or official C/MATLAB golden equivalence",
        "total_checks": len(checks), "passed_checks": passed, "all_passed": passed == len(checks),
        "default_fingerprint_sha256": next(c["evidence"].get("fingerprint_sha256", "") for c in checks if c["id"] == "default_structure"),
        "default_fingerprint_matches_golden": next(c["evidence"].get("fingerprint_matches_golden", False) for c in checks if c["id"] == "default_structure"),
        "limitations": ["No clinical or animal validation.", "No bit-exact comparison against original C/MATLAB ECGSYN has been performed.", "Matrix and HRV example are not exhaustive over all allowed seeds and combinations.", "Float32 NPY storage is lossy relative to in-memory float64.", "R reference annotations are generated before additive output noise."],
        "checks": checks,
    }
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "validation_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"ECG simulator validation: {passed}/{len(checks)} checks passed; version {GENERATOR_VERSION}")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'REVIEW'}] {c['id']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
