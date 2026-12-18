#!/usr/bin/env python3
"""ECG 模拟信号生成器 — ECGSYN 的图形界面组件。

直接运行本文件打开独立窗口；后续智能体平台也可以通过
``ECGGeneratorFrame(parent, output_dir=...)`` 把整个面板嵌入自己的
Tkinter/ttk 界面，并读取 ``frame.last_result`` 或注册 ``on_generated``。
计算核心与界面分离：纯算法与数据接口在 ecgsyn.py。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import messagebox

import matplotlib

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:  # Imported as the ecg_simulator package by a larger platform.
    from .ecgsyn import ECGParams, export_data, generate_ecg
except ImportError:  # Launched directly as a script or via launch_gui.bat.
    from ecgsyn import ECGParams, export_data, generate_ecg


APP_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = APP_DIR / "outputs" / "gui"

# Palette
BG = "#F2F5FA"
PANEL = "#FFFFFF"
NAVY = "#0B1F3A"
NAVY_SOFT = "#16345C"
TEXT = "#172033"
MUTED = "#64748B"
ACCENT = "#2563EB"
ACCENT_DARK = "#1D4ED8"
ACCENT_SOFT = "#EFF6FF"
BORDER = "#DCE3EE"
FIELD_BG = "#F8FAFC"
SUCCESS = "#0F9F6E"
DANGER = "#D92D20"
PLOT_BLUE = "#2563EB"
PLOT_RED = "#E5484D"

FONT = "Microsoft YaHei UI"


class ECGGeneratorFrame(tk.Frame):
    """可独立运行、也可嵌入其他平台的 ECG 生成面板。"""

    FIELD_SPECS = [
        ("fs", "采样率 fs", "500", "Hz"),
        ("beats", "心搏数量", "12", "个"),
        ("hr", "平均心率", "60", "bpm"),
        ("hr_std", "心率变异性 σ", "1.0", "bpm"),
        ("noise", "噪声幅度 ±", "0.0", "mV"),
        ("seed", "随机种子", "1", ""),
    ]

    def __init__(self, parent, output_dir=None, auto_generate=True, on_generated=None):
        super().__init__(parent, bg=BG)
        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        self.on_generated = on_generated
        self.variables: dict[str, tk.StringVar] = {}
        self.entries: dict[str, tk.Entry] = {}
        self.stat_values: dict[str, tk.Label] = {}
        self.stat_subtitles: dict[str, tk.Label] = {}
        self.last_result = None
        self._build_header()
        self._build_body()
        self._build_footer()
        self._build_figure()
        if auto_generate:
            self.after(120, self.generate)

    # ------------------------------------------------------------------ UI
    def _build_header(self):
        header = tk.Frame(self, bg=NAVY, height=82)
        header.pack(fill="x")
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg=NAVY)
        title_box.pack(side="left", padx=24)
        tk.Label(title_box, text="ECG 模拟信号生成器", bg=NAVY, fg="white",
                 font=(FONT, 19, "bold")).pack(anchor="w", pady=(12, 0))
        tk.Label(title_box, text="ECGSYN 动力学模型  ·  超声心动图—心电多模态实验平台组件",
                 bg=NAVY, fg="#B9D1F0", font=(FONT, 9)).pack(anchor="w", pady=(2, 0))

        badge = tk.Label(header, text="ECGSYN · 独立模块 v1.2", bg=NAVY_SOFT, fg="#BFDBFE",
                         font=(FONT, 9), padx=14, pady=6)
        badge.pack(side="right", padx=24)

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=14)

        sidebar = tk.Frame(body, bg=PANEL, width=390, highlightbackground=BORDER,
                           highlightthickness=1)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        self._build_controls(sidebar)
        self._build_stats(right)
        self._build_plot_area(right)

    def _build_controls(self, sidebar):
        inner = tk.Frame(sidebar, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=18, pady=15)

        tk.Label(inner, text="参数设置", bg=PANEL, fg=TEXT,
                 font=(FONT, 15, "bold")).pack(anchor="w")
        tk.Label(inner, text="修改参数后生成，波形预览与数据文件同步更新",
                 bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(anchor="w", pady=(2, 0))

        form = tk.Frame(inner, bg=PANEL)
        form.pack(fill="x", pady=(12, 0))
        form.grid_columnconfigure(0, weight=1, uniform="fields")
        form.grid_columnconfigure(1, weight=1, uniform="fields")

        for idx, (key, label, default, unit) in enumerate(self.FIELD_SPECS):
            col = idx % 2
            row = idx // 2
            cell = tk.Frame(form, bg=PANEL)
            cell.grid(row=row, column=col, sticky="ew",
                      padx=(0, 7) if col == 0 else (7, 0), pady=(0, 10))
            label_row = tk.Frame(cell, bg=PANEL)
            label_row.pack(fill="x")
            tk.Label(label_row, text=label, bg=PANEL, fg=TEXT,
                     font=(FONT, 9, "bold")).pack(side="left")
            if unit:
                tk.Label(label_row, text=unit, bg=PANEL, fg=MUTED,
                         font=(FONT, 8)).pack(side="right")
            var = tk.StringVar(value=default)
            self.variables[key] = var
            entry = tk.Entry(cell, textvariable=var, bg=FIELD_BG, fg=TEXT,
                             insertbackground=ACCENT, relief="flat", bd=0,
                             highlightthickness=1, highlightbackground=BORDER,
                             highlightcolor=ACCENT, font=(FONT, 11))
            entry.pack(fill="x", pady=(4, 0), ipady=5)
            entry.bind("<Return>", lambda _event: self.generate())
            entry.bind("<FocusIn>", lambda _event, e=entry: e.configure(highlightbackground=ACCENT))
            entry.bind("<FocusOut>", lambda _event, e=entry: e.configure(highlightbackground=BORDER))
            self.entries[key] = entry

        presets_title = tk.Label(inner, text="快捷预设", bg=PANEL, fg=MUTED,
                                 font=(FONT, 8, "bold"))
        presets_title.pack(anchor="w", pady=(2, 3))
        presets_row = tk.Frame(inner, bg=PANEL)
        presets_row.pack(fill="x")
        presets = [
            ("静息 60 bpm", {"hr": "60", "hr_std": "1.0", "noise": "0.0"}),
            ("运动 120 bpm", {"hr": "120", "hr_std": "3.0", "noise": "0.02"}),
            ("高变异", {"hr": "75", "hr_std": "8.0", "noise": "0.01"}),
        ]
        for name, values in presets:
            tk.Button(presets_row, text=name, command=lambda v=values, n=name: self._apply_preset(n, v),
                      bg="#EEF2FF", fg="#1E3A8A", activebackground="#DDE7FF",
                      activeforeground="#1E3A8A", relief="flat", bd=0, cursor="hand2",
                      font=(FONT, 9), padx=8, pady=4).pack(side="left", expand=True, fill="x",
                                                             padx=(0, 5) if name != "高变异" else (0, 0))

        hint = tk.Label(inner, text="红点位置由模型峰值标记直接给出；同组参数、同一种子结果可复现。",
                        bg=PANEL, fg=MUTED, font=(FONT, 8), wraplength=345, justify="left")
        hint.pack(anchor="w", pady=(12, 0))

        self.generate_button = tk.Button(
            inner, text="生成并保存波形", command=self.generate, bg=ACCENT, fg="white",
            activebackground=ACCENT_DARK, activeforeground="white", relief="flat", bd=0,
            cursor="hand2", font=(FONT, 11, "bold"), pady=8,
        )
        self.generate_button.pack(fill="x", pady=(14, 8))

        secondary = tk.Frame(inner, bg=PANEL)
        secondary.pack(fill="x")
        tk.Button(secondary, text="恢复默认参数", command=self.reset_defaults, bg="#EEF2F7",
                  fg=TEXT, activebackground="#E2E8F0", activeforeground=TEXT, relief="flat",
                  bd=0, cursor="hand2", font=(FONT, 9), pady=6).pack(side="left", expand=True,
                                                                   fill="x", padx=(0, 4))
        tk.Button(secondary, text="打开输出文件夹", command=self.open_output_dir, bg="#EEF2F7",
                  fg=TEXT, activebackground="#E2E8F0", activeforeground=TEXT, relief="flat",
                  bd=0, cursor="hand2", font=(FONT, 9), pady=6).pack(side="left", expand=True,
                                                                   fill="x", padx=(4, 0))

        try:
            out_text = str(self.output_dir.resolve().relative_to(APP_DIR))
        except ValueError:
            out_text = str(self.output_dir)
        tk.Label(inner, text=f"导出位置  {out_text}", bg=PANEL, fg=MUTED,
                 font=(FONT, 8)).pack(anchor="w", pady=(10, 0))
        tk.Label(inner, text="输出格式  CSV · NPY · JSON · PNG", bg=PANEL, fg="#94A3B8",
                 font=(FONT, 8)).pack(anchor="w", pady=(2, 0))

    def _build_stats(self, right):
        stats = tk.Frame(right, bg=BG)
        stats.pack(fill="x")
        for col in range(4):
            stats.grid_columnconfigure(col, weight=1, uniform="stats")

        specs = [
            ("samples", "样本点数", "—", "等待生成"),
            ("duration", "信号时长", "—", "完整心搏"),
            ("rpeaks", "R 波事件", "—", "平均心率"),
            ("rr", "平均 RR 间期", "—", "标准差"),
        ]
        for idx, (key, title, value, sub) in enumerate(specs):
            card = tk.Frame(stats, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 5, 0 if idx == 3 else 5))
            inner = tk.Frame(card, bg=PANEL)
            inner.pack(fill="x", padx=13, pady=9)
            tk.Label(inner, text=title, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
            value_label = tk.Label(inner, text=value, bg=PANEL, fg=TEXT,
                                   font=(FONT, 17, "bold"))
            value_label.pack(anchor="w", pady=(1, 0))
            sub_label = tk.Label(inner, text=sub, bg=PANEL, fg=MUTED, font=(FONT, 8))
            sub_label.pack(anchor="w")
            self.stat_values[key] = value_label
            self.stat_subtitles[key] = sub_label

    def _build_plot_area(self, right):
        card = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, pady=(11, 0))

        header = tk.Frame(card, bg=PANEL)
        header.pack(fill="x", padx=16, pady=(10, 0))
        tk.Label(header, text="ECG 波形预览", bg=PANEL, fg=TEXT,
                 font=(FONT, 12, "bold")).pack(side="left")
        self.range_label = tk.Label(header, text="", bg=PANEL, fg=MUTED, font=(FONT, 9))
        self.range_label.pack(side="right")

        tk.Label(card, text="上图为前 8 秒局部放大    下图是完整记录    红点为 R 波事件",
                 bg=PANEL, fg="#94A3B8", font=(FONT, 8)).pack(anchor="w", padx=16, pady=(1, 0))

        self.plot_container = tk.Frame(card, bg=PANEL)
        self.plot_container.pack(fill="both", expand=True, padx=6, pady=(0, 5))

    def _build_figure(self):
        self.figure = Figure(figsize=(8.4, 5.2), dpi=100, facecolor=PANEL, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_container)
        self.canvas.get_tk_widget().configure(bg=PANEL, highlightthickness=0, bd=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        gs = self.figure.add_gridspec(2, 1, height_ratios=[3.2, 1.0])
        self.ax_main = self.figure.add_subplot(gs[0])
        self.ax_all = self.figure.add_subplot(gs[1])
        for ax in (self.ax_main, self.ax_all):
            self._style_axes(ax)
        self._draw_placeholder()

    def _build_footer(self):
        footer = tk.Frame(self, bg="#E8EEF7", height=30)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        self.status_dot = tk.Label(footer, text="●", bg="#E8EEF7", fg=SUCCESS, font=(FONT, 9))
        self.status_dot.pack(side="left", padx=(16, 4))
        self.status_label = tk.Label(footer, text="正在初始化…", bg="#E8EEF7", fg="#334155",
                                     font=(FONT, 9))
        self.status_label.pack(side="left")
        tk.Label(footer, text="合成信号仅用于算法验证与平台调试，不是患者实测数据",
                 bg="#E8EEF7", fg=MUTED, font=(FONT, 8)).pack(side="right", padx=16)

    # ------------------------------------------------------------- Plotting
    @staticmethod
    def _style_axes(ax):
        ax.set_facecolor(PANEL)
        ax.grid(True, color="#E4EBF5", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#B8C4D6")
            ax.spines[spine].set_linewidth(0.8)
        ax.tick_params(axis="both", colors="#5B6778", labelsize=8.5, length=0, pad=4)

    def _draw_placeholder(self):
        self.ax_main.clear()
        self.ax_all.clear()
        for ax in (self.ax_main, self.ax_all):
            self._style_axes(ax)
        self.ax_main.text(0.5, 0.5, "正在生成默认波形…", transform=self.ax_main.transAxes,
                          ha="center", va="center", color=MUTED, fontsize=11)
        self.ax_main.set_xticks([])
        self.ax_main.set_yticks([])
        self.ax_all.set_axis_off()
        self.canvas.draw()

    def _render_plot(self, time_s, signal, r_indices, meta):
        fs = self.last_result["params"].fs
        duration = meta["duration_s"]
        visible = min(duration, 8.0)
        mask = time_s <= visible + 1e-12

        ax = self.ax_main
        ax.clear()
        self._style_axes(ax)
        ax.plot(time_s[mask], signal[mask], color=PLOT_BLUE, linewidth=1.55,
                solid_joinstyle="round", zorder=3)
        r_vis = r_indices[time_s[r_indices] <= visible + 1e-12]
        for idx in r_vis:
            ax.axvline(time_s[idx], color="#F97066", linewidth=0.7, alpha=0.38, zorder=1)
        if len(r_vis):
            ax.scatter(time_s[r_vis], signal[r_vis], color=PLOT_RED, s=36, zorder=5,
                       edgecolors="white", linewidths=1.0)
        step = max(1, int(np.ceil(len(r_vis) / 11.0)))
        for idx in r_vis[::step]:
            ax.annotate(f"{time_s[idx]:.3f} s", (time_s[idx], signal[idx]),
                        xytext=(0, 10), textcoords="offset points", ha="center",
                        fontsize=8, color="#B42318", fontweight="bold")

        y = signal[mask]
        lo, hi = float(np.min(y)), float(np.max(y))
        span = max(hi - lo, 0.1)
        ax.set_xlim(0.0, max(visible, 1.0 / fs))
        ax.set_ylim(lo - span * 0.11, hi + span * 0.25)
        ax.set_ylabel("幅度 (mV)", color="#475569", fontsize=9, labelpad=6)
        ax.set_xlabel("时间 (s)", color="#64748B", fontsize=8.5, labelpad=2)

        ax2 = self.ax_all
        ax2.clear()
        self._style_axes(ax2)
        ax2.plot(time_s, signal, color="#64748B", linewidth=0.8, zorder=3)
        ax2.scatter(time_s[r_indices], signal[r_indices], color=PLOT_RED, s=13, zorder=4,
                    edgecolors="white", linewidths=0.35)
        lo_all, hi_all = float(np.min(signal)), float(np.max(signal))
        span_all = max(hi_all - lo_all, 0.1)
        ax2.set_xlim(0.0, duration)
        ax2.set_ylim(lo_all - span_all * 0.10, hi_all + span_all * 0.16)
        ax2.set_ylabel("全程", color="#64748B", fontsize=8.5, labelpad=6)
        ax2.set_xlabel("时间 (s)", color="#64748B", fontsize=8.5, labelpad=2)
        self.canvas.draw_idle()

    # -------------------------------------------------------------- Actions
    def _parse_parameters(self) -> ECGParams:
        def number(key, label, cast, low, high):
            raw = self.variables[key].get().strip()
            if not raw:
                raise ValueError(f"「{label}」需要填写数值")
            try:
                value = cast(raw)
            except ValueError as exc:
                raise ValueError(f"「{label}」需要输入数字，当前为“{raw}”") from exc
            if not (low <= value <= high):
                raise ValueError(f"「{label}」应在 {low} 到 {high} 之间，当前为 {value}")
            return value

        fs = number("fs", "采样率 fs", int, 100, 4000)
        beats = number("beats", "心搏数量", int, 2, 500)
        hr = number("hr", "平均心率", float, 20.0, 240.0)
        hr_std = number("hr_std", "心率变异性 σ", float, 0.0, 15.0)
        noise = number("noise", "噪声幅度", float, 0.0, 1.0)
        seed = number("seed", "随机种子", int, 0, 2**31 - 1)
        if hr_std > 0.25 * hr:
            raise ValueError(
                f"「心率变异性 σ」相对平均心率过大：当前 σ={hr_std:g} bpm，"
                f"上限为 0.25 × {hr:g} = {0.25 * hr:.2f} bpm；"
                "请降低 σ 或提高平均心率"
            )
        return ECGParams(fs=fs, beats=beats, hr=hr, hr_std=hr_std, noise_mv=noise, seed=seed)

    def _set_status(self, text, error=False):
        color = DANGER if error else SUCCESS
        self.status_dot.configure(fg=color)
        self.status_label.configure(text=text, fg=DANGER if error else "#334155")

    def generate(self):
        """Validate inputs, generate ECG, refresh UI, and save the result atomically."""
        try:
            params = self._parse_parameters()
        except ValueError as exc:
            messagebox.showerror("参数有误", str(exc), parent=self)
            self._set_status(f"参数有误：{exc}", error=True)
            return

        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            time_s, signal, markers, r_indices = generate_ecg(params)
            meta = export_data(self.output_dir, params, time_s, signal, markers, r_indices)
            self.last_result = {
                "params": params,
                "time_s": time_s,
                "amplitude_mv": signal,
                "markers": markers,
                "r_indices": r_indices,
                "metadata": meta,
                "output_dir": self.output_dir,
            }
            self._update_stats(meta, params)
            self._render_plot(time_s, signal, r_indices, meta)
            self.figure.savefig(self.output_dir / "ecg_preview.png", dpi=160, facecolor=PANEL)
            self._set_status(
                f"已生成并保存：{len(r_indices)} 个 R 波，{meta['duration_s']:.3f} s，"
                f"{meta['samples']:,} 个采样点 → {self.output_dir.name}"
            )
            if callable(self.on_generated):
                self.on_generated(self.last_result)
        except Exception as exc:  # show errors in GUI instead of leaving a broken window
            messagebox.showerror("生成失败", f"{type(exc).__name__}: {exc}", parent=self)
            self._set_status(f"生成失败：{exc}", error=True)
        finally:
            self.configure(cursor="")

    def _update_stats(self, meta, params):
        rr_mean = meta["rr_mean_s"]
        rr_std = meta["rr_std_s"]
        self.stat_values["samples"].configure(text=f"{meta['samples']:,}")
        self.stat_subtitles["samples"].configure(text=f"{params.fs} Hz 采样率")
        self.stat_values["duration"].configure(text=f"{meta['duration_s']:.2f} s")
        self.stat_subtitles["duration"].configure(text=f"{len(meta['r_peak_times_s'])} 个完整心搏")
        self.stat_values["rpeaks"].configure(text=f"{len(meta['r_peak_times_s'])} 个")
        mean_hr = 60.0 / rr_mean if rr_mean else float("nan")
        self.stat_subtitles["rpeaks"].configure(text=f"平均心率 {mean_hr:.1f} bpm")
        self.stat_values["rr"].configure(text=f"{rr_mean:.3f} s")
        self.stat_subtitles["rr"].configure(text=f"标准差 {rr_std * 1000.0:.1f} ms")
        self.range_label.configure(
            text=f"幅度范围  {meta['amplitude_min_mv']:.3f} ～ {meta['amplitude_max_mv']:.3f} mV"
        )

    def _apply_preset(self, name, values):
        for key, value in values.items():
            self.variables[key].set(value)
        self._set_status(f"已应用预设「{name}」，点击「生成并保存波形」查看结果")

    def reset_defaults(self):
        for key, _label, default, _unit in self.FIELD_SPECS:
            self.variables[key].set(default)
        self._set_status("已恢复默认参数")

    def open_output_dir(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(self.output_dir.resolve()))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self.output_dir.resolve())])
            else:
                subprocess.Popen(["xdg-open", str(self.output_dir.resolve())])
        except Exception as exc:
            messagebox.showerror("打开文件夹失败", str(exc), parent=self)


def enable_dpi_awareness():
    """Keep fonts crisp and geometry in real pixels on scaled Windows displays."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def run_app():
    enable_dpi_awareness()
    root = tk.Tk()
    root.title("ECG 模拟信号生成器 · ECGSYN")
    root.configure(bg=BG)
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    width = min(1320, screen_w - 60)
    height = min(840, screen_h - 90)
    x = max(0, (screen_w - width) // 2)
    y = max(0, (screen_h - height) // 3)
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.minsize(1080, 680)
    app = ECGGeneratorFrame(root)
    app.pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    run_app()
