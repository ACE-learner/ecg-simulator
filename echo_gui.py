#!/usr/bin/env python3
"""运动相位驱动的受约束合成 ECG–超声实验台（可嵌入 Tk 界面）。

保留 ``EchoSyncFrame`` 类名以兼容已有平台装配；纯数据处理在 motion_pairing.py。
心肌真值轨迹给出机械相位，显式逐搏 RR 约束 ECGSYN，输出再逐采样点校验并回写
相位。整个一一映射是合成实验夹具，不是临床同步记录或实测延迟。
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from .echo_sync import (
        APP_DIR, DEFAULT_DATASET_DIR, MOTIONS, SEGMENT_COLORS, VENDORS, VIEWS,
        find_dataset_root, load_echo_clip,
    )
    from .motion_pairing import (
        MOTION_PAIRING_VERSION, MotionPairParams, export_motion_recording,
        pair_motion_to_ecg,
    )
    from .ecg_gui import (
        ACCENT, ACCENT_DARK, BG, BORDER, DANGER, FIELD_BG, FONT, MUTED, NAVY, NAVY_SOFT, PANEL,
        SUCCESS, TEXT, enable_dpi_awareness,
    )
except ImportError:
    from echo_sync import (
        APP_DIR, DEFAULT_DATASET_DIR, MOTIONS, SEGMENT_COLORS, VENDORS, VIEWS,
        find_dataset_root, load_echo_clip,
    )
    from motion_pairing import (
        MOTION_PAIRING_VERSION, MotionPairParams, export_motion_recording,
        pair_motion_to_ecg,
    )
    from ecg_gui import (
        ACCENT, ACCENT_DARK, BG, BORDER, DANGER, FIELD_BG, FONT, MUTED, NAVY, NAVY_SOFT, PANEL,
        SUCCESS, TEXT, enable_dpi_awareness,
    )


DEFAULT_OUTPUT_DIR = APP_DIR / "outputs" / "motion_gui"


class EchoSyncFrame(tk.Frame):
    """可嵌入的运动约束合成面板；生成结果见 ``last_result`` / ``on_generated``。"""

    FIELD_SPECS = [
        ("loop_duration_s", "机械循环时基 T_loop", "1.0", "s"),
        ("ecg_fs", "ECG 采样率", "500", "Hz"),
        ("noise_mv", "噪声幅度 ±", "0.0", "mV"),
        ("seed", "随机种子", "1", ""),
    ]

    def __init__(
        self, parent, dataset_root=None, output_dir=None, auto_generate=True, on_generated=None,
    ):
        super().__init__(parent, bg=BG)
        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        self.on_generated = on_generated
        self.variables: dict[str, tk.StringVar] = {}
        self.entries: dict[str, tk.Entry] = {}
        self.select_vars: dict[str, tk.StringVar] = {}
        self.stats: dict[str, tuple[tk.Label, tk.Label]] = {}
        self.dataset_var = tk.StringVar()
        self.gt_var = tk.BooleanVar(value=True)
        self.timeline_var = tk.DoubleVar(value=0.0)
        self.last_result = None
        self._plot_ready = False
        self._recording = None
        self._current_time = 0.0
        self._playing = False
        self._play_frame = 0
        self._play_clock_next = None
        self._tick_job = None
        self._syncing_slider = False
        self._blit_ready = False
        self._background = None
        self.quality_label = None

        try:
            root = find_dataset_root(dataset_root)
        except ValueError:
            root = Path(dataset_root) if dataset_root is not None else DEFAULT_DATASET_DIR
        self.dataset_var.set(str(root))
        self._init_ttk_style()
        self._build_header()
        self._build_body()
        self._build_footer()
        self._build_figure()
        self.bind("<Destroy>", self._on_destroy, add="+")
        if auto_generate:
            self.after(220, lambda: self.generate(start_play=True))

    # ------------------------------------------------------------------ layout
    def _init_ttk_style(self):
        style = ttk.Style(self)
        style.configure("Paired.TCombobox", font=(FONT, 10), padding=4)

    def _build_header(self):
        header = tk.Frame(self, bg=NAVY, height=82)
        header.pack(fill="x")
        header.pack_propagate(False)
        box = tk.Frame(header, bg=NAVY)
        box.pack(side="left", padx=24)
        tk.Label(box, text="运动相位驱动的超声–ECG 受约束合成台", bg=NAVY, fg="white",
                 font=(FONT, 19, "bold")).pack(anchor="w", pady=(12, 0))
        tk.Label(box, text="心肌真值轨迹 → 机械相位 → 逐搏 RR 约束 ECGSYN → 自动校验  ·  合成配对夹具",
                 bg=NAVY, fg="#B9D1F0", font=(FONT, 9)).pack(anchor="w", pady=(2, 0))
        tk.Label(header, text=f"运动约束原型 · v{MOTION_PAIRING_VERSION}", bg=NAVY_SOFT, fg="#BFDBFE",
                 font=(FONT, 9), padx=14, pady=6).pack(side="right", padx=24)

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=12)
        sidebar = tk.Frame(body, bg=PANEL, width=386, highlightbackground=BORDER, highlightthickness=1)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self._build_controls(sidebar)
        self._build_stats(right)
        self._build_plot_area(right)

    def _build_controls(self, sidebar):
        inner = tk.Frame(sidebar, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=17, pady=(11, 10))
        tk.Label(inner, text="受约束配对参数", bg=PANEL, fg=TEXT, font=(FONT, 15, "bold")).pack(anchor="w")
        tk.Label(inner, text="KUL 轨迹相位驱动 ECGSYN；由规则校验，不训练神经网络",
                 bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(anchor="w", pady=(1, 0))

        # External dataset location (large public files are not vendored in the repository).
        tk.Label(inner, text="心超数据目录", bg=PANEL, fg=TEXT,
                 font=(FONT, 8, "bold")).pack(anchor="w", pady=(7, 0))
        directory_row = tk.Frame(inner, bg=PANEL)
        directory_row.pack(fill="x", pady=(2, 0))
        self.dataset_entry = tk.Entry(
            directory_row, textvariable=self.dataset_var, bg=FIELD_BG, fg=TEXT, relief="flat",
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
            font=(FONT, 8), insertbackground=ACCENT,
        )
        self.dataset_entry.pack(side="left", fill="x", expand=True, ipady=4)
        tk.Button(directory_row, text="选择…", command=self.browse_dataset, bg="#EEF2F7", fg=TEXT,
                  activebackground="#E2E8F0", relief="flat", bd=0, cursor="hand2",
                  font=(FONT, 8), padx=8, pady=3).pack(side="left", padx=(5, 0))

        # Dataset selectors. Values are the original directory names.
        selection = tk.Frame(inner, bg=PANEL)
        selection.pack(fill="x", pady=(6, 0))
        selection.grid_columnconfigure(0, weight=3)
        selection.grid_columnconfigure(1, weight=2, uniform="viewmotion")
        selection.grid_columnconfigure(2, weight=2, uniform="viewmotion")
        for key, label, values, default, col, span in (
            ("vendor", "厂商 Vendor", VENDORS, "ESAOTE", 0, 1),
            ("view", "切面", VIEWS, "A2C", 1, 1),
            ("motion", "运动 / 冠脉", MOTIONS, "normal", 2, 1),
        ):
            cell = tk.Frame(selection, bg=PANEL)
            cell.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 4, 0 if col == 2 else 4))
            tk.Label(cell, text=label, bg=PANEL, fg=TEXT, font=(FONT, 8, "bold")).pack(anchor="w")
            var = tk.StringVar(value=default)
            self.select_vars[key] = var
            combo = ttk.Combobox(cell, textvariable=var, values=values, state="readonly",
                                 width=8, font=(FONT, 9), style="Paired.TCombobox")
            combo.pack(fill="x", pady=(2, 0))

        form = tk.Frame(inner, bg=PANEL)
        form.pack(fill="x", pady=(6, 0))
        form.grid_columnconfigure(0, weight=1, uniform="paired_fields")
        form.grid_columnconfigure(1, weight=1, uniform="paired_fields")
        for idx, (key, label, default, unit) in enumerate(self.FIELD_SPECS):
            col = idx % 2
            row = idx // 2
            cell = tk.Frame(form, bg=PANEL)
            cell.grid(row=row, column=col, sticky="ew", padx=(0, 6) if col == 0 else (6, 0), pady=(0, 5))
            head = tk.Frame(cell, bg=PANEL)
            head.pack(fill="x")
            tk.Label(head, text=label, bg=PANEL, fg=TEXT, font=(FONT, 8, "bold")).pack(side="left")
            if unit:
                tk.Label(head, text=unit, bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(side="right")
            var = tk.StringVar(value=default)
            self.variables[key] = var
            entry = tk.Entry(cell, textvariable=var, bg=FIELD_BG, fg=TEXT, insertbackground=ACCENT,
                             relief="flat", bd=0, highlightthickness=1, highlightbackground=BORDER,
                             highlightcolor=ACCENT, font=(FONT, 10))
            entry.pack(fill="x", pady=(2, 0), ipady=3)
            entry.bind("<Return>", lambda _event: self.generate(start_play=True))
            entry.bind("<FocusIn>", lambda _event, e=entry: e.configure(highlightbackground=ACCENT))
            entry.bind("<FocusOut>", lambda _event, e=entry: e.configure(highlightbackground=BORDER))
            self.entries[key] = entry

        tk.Label(inner, text="T_loop 是设定的机械循环时基；将轨迹首末帧定义为一个循环，播放帧率为 (N−1)/T_loop。",
                 bg=PANEL, fg=MUTED, font=(FONT, 8), wraplength=345, justify="left").pack(anchor="w", pady=(3, 0))
        self.quality_label = tk.Label(
            inner, text="自动校验：等待生成…", bg=PANEL, fg=MUTED,
            font=(FONT, 8), wraplength=345, justify="left",
        )
        self.quality_label.pack(anchor="w", pady=(5, 0))
        self.generate_button = tk.Button(
            inner, text="生成约束配对并回放", command=lambda: self.generate(start_play=True),
            bg=ACCENT, fg="white", activebackground=ACCENT_DARK, activeforeground="white",
            relief="flat", bd=0, cursor="hand2", font=(FONT, 11, "bold"), pady=7,
        )
        self.generate_button.pack(fill="x", pady=(8, 6))
        secondary = tk.Frame(inner, bg=PANEL)
        secondary.pack(fill="x")
        tk.Button(secondary, text="恢复默认参数", command=self.reset_defaults, bg="#EEF2F7", fg=TEXT,
                  activebackground="#E2E8F0", activeforeground=TEXT, relief="flat", bd=0,
                  cursor="hand2", font=(FONT, 9), pady=5).pack(side="left", expand=True, fill="x", padx=(0, 4))
        tk.Button(secondary, text="打开输出文件夹", command=self.open_output_dir, bg="#EEF2F7", fg=TEXT,
                  activebackground="#E2E8F0", activeforeground=TEXT, relief="flat", bd=0,
                  cursor="hand2", font=(FONT, 9), pady=5).pack(side="left", expand=True, fill="x", padx=(4, 0))
        try:
            out_text = str(self.output_dir.resolve().relative_to(APP_DIR))
        except ValueError:
            out_text = str(self.output_dir)
        tk.Label(inner, text=f"导出位置  {out_text}   ·   相位 NPZ / ECG 与逐帧表 CSV / 校验清单 JSON",
                 bg=PANEL, fg="#7C8DA6", font=(FONT, 8), wraplength=350, justify="left").pack(anchor="w", pady=(7, 0))

    def _build_stats(self, right):
        stats = tk.Frame(right, bg=BG)
        stats.pack(fill="x")
        specs = [
            ("frames", "超声帧数", "—", "等待生成"),
            ("duration", "受约束循环长度", "—", "机械相位 0 → 1"),
            ("samples", "ECG 采样点", "—", "覆盖 0 → T_loop"),
            ("rpeaks", "R 波事件", "—", "R0@相位0 · R1@相位1"),
        ]
        for col, (key, title, value, sub) in enumerate(specs):
            stats.grid_columnconfigure(col, weight=1, uniform="paired_stats")
            card = tk.Frame(stats, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
            card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0 if col == 3 else 5))
            inner = tk.Frame(card, bg=PANEL)
            inner.pack(fill="x", padx=13, pady=8)
            tk.Label(inner, text=title, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
            value_label = tk.Label(inner, text=value, bg=PANEL, fg=TEXT, font=(FONT, 17, "bold"))
            value_label.pack(anchor="w", pady=(1, 0))
            sub_label = tk.Label(inner, text=sub, bg=PANEL, fg=MUTED, font=(FONT, 8))
            sub_label.pack(anchor="w")
            self.stats[key] = (value_label, sub_label)

    def _build_plot_area(self, right):
        card = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, pady=(10, 0))
        header = tk.Frame(card, bg=PANEL)
        header.pack(fill="x", padx=15, pady=(9, 0))
        tk.Label(header, text="约束配对回放台（合成机械驱动）", bg=PANEL, fg=TEXT, font=(FONT, 12, "bold")).pack(side="left")
        self.gt_check = tk.Checkbutton(
            header, text="叠加心肌节段运动真值点", variable=self.gt_var, command=self._toggle_gt,
            bg=PANEL, activebackground=PANEL, fg="#475569", activeforeground=TEXT,
            selectcolor=PANEL, font=(FONT, 8), bd=0, highlightthickness=0, cursor="hand2",
        )
        self.gt_check.pack(side="right")
        tk.Label(card, text="左：原始 B 模式帧与运动真值点     右：受约束 ECG；两路共用时间 t，周期边界 R0/R1 锁定",
                 bg=PANEL, fg="#8291A6", font=(FONT, 8)).pack(anchor="w", padx=15, pady=(0, 2))

        transport = tk.Frame(card, bg="#F8FAFD")
        transport.pack(fill="x", padx=12, pady=(3, 2))
        self.play_button = tk.Button(
            transport, text="▶ 播放回放", command=self.toggle_play, bg="#DBEAFE",
            fg="#1D4ED8", activebackground="#BFDBFE", activeforeground="#1E3A8A", relief="flat", bd=0,
            cursor="hand2", font=(FONT, 9, "bold"), padx=10, pady=5,
        )
        self.play_button.pack(side="left", padx=(2, 5), pady=3)
        self.restart_button = tk.Button(
            transport, text="回到起点", command=self.restart_playback, bg="#E8EEF7", fg="#334155",
            activebackground="#D7E2F2", relief="flat", bd=0, cursor="hand2", font=(FONT, 8), padx=9, pady=6,
        )
        self.restart_button.pack(side="left", padx=(0, 8), pady=3)
        self.time_label = tk.Label(transport, text="t = 0.000 s  ·  等待生成", bg="#F8FAFD", fg="#475569",
                                   font=(FONT, 9), width=30, anchor="e")
        self.time_label.pack(side="right", padx=(6, 3))
        self.timeline = tk.Scale(
            transport, from_=0.0, to=1.0, orient=tk.HORIZONTAL, variable=self.timeline_var,
            command=self._on_scrub, showvalue=False, resolution=0.0, bg="#F8FAFD", fg=TEXT,
            troughcolor="#D6E0EF", highlightthickness=0, bd=0, sliderrelief="flat",
            activebackground=ACCENT, sliderlength=17, width=9, state="disabled",
        )
        self.timeline.pack(side="left", fill="x", expand=True, padx=1, pady=0)

        self.plot_container = tk.Frame(card, bg=PANEL)
        self.plot_container.pack(fill="both", expand=True, padx=6, pady=(0, 4))

    def _build_footer(self):
        footer = tk.Frame(self, bg="#E8EEF7", height=30)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        self.status_dot = tk.Label(footer, text="●", bg="#E8EEF7", fg=SUCCESS, font=(FONT, 9))
        self.status_dot.pack(side="left", padx=(16, 4))
        self.status_label = tk.Label(footer, text="正在初始化配对实验台…", bg="#E8EEF7", fg="#334155", font=(FONT, 9))
        self.status_label.pack(side="left")
        tk.Label(footer, text=f"合成受约束配对 · 非临床诊断或实测电—机械延迟真值 · 规则校验，无神经网络训练 · v{MOTION_PAIRING_VERSION}", bg="#E8EEF7", fg=MUTED,
                 font=(FONT, 8)).pack(side="right", padx=16)

    # ------------------------------------------------------------------ figure
    def _build_figure(self):
        self.figure = Figure(figsize=(9.2, 5.0), dpi=100, facecolor=PANEL, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_container)
        self.canvas.get_tk_widget().configure(bg=PANEL, highlightthickness=0, bd=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax_echo = self.figure.add_subplot(1, 2, 1)
        self.ax_ecg = self.figure.add_subplot(1, 2, 2)
        self._draw_placeholder()

    @staticmethod
    def _style_axes(ax):
        ax.set_facecolor(PANEL)
        ax.grid(True, color="#E4EBF5", linewidth=0.75)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#B8C4D6")
            ax.spines[spine].set_linewidth(0.8)
        ax.tick_params(axis="both", colors="#5B6778", labelsize=8.5, length=0, pad=4)

    def _draw_placeholder(self):
        self.ax_echo.clear()
        self.ax_ecg.clear()
        for ax in (self.ax_echo, self.ax_ecg):
            self._style_axes(ax)
        self.ax_echo.text(0.5, 0.5, "等待生成运动约束记录…", transform=self.ax_echo.transAxes,
                          ha="center", va="center", color=MUTED, fontsize=11)
        self.ax_echo.set_xticks([])
        self.ax_echo.set_yticks([])
        self.ax_echo.grid(False)
        self.ax_ecg.text(0.5, 0.5, "ECG 的两个周期边界将锁定到机械相位 0 / 1", transform=self.ax_ecg.transAxes,
                         ha="center", va="center", color=MUTED, fontsize=11)
        self.ax_ecg.set_xticks([])
        self.ax_ecg.set_yticks([])
        self.canvas.draw_idle()

    def _setup_plot(self, recording):
        clip = recording.clip
        self._blit_ready = False
        self._background = None
        self.ax_echo.clear()
        self.ax_ecg.clear()
        self.ax_echo.grid(False)
        x, y = clip.x_coords, clip.y_coords
        self.image_artist = self.ax_echo.imshow(
            clip.frames[0], cmap="gray", vmin=0, vmax=255, interpolation="nearest",
            extent=(float(x[0]), float(x[-1]), float(y[-1]), float(y[0])), aspect="equal",
        )
        self.gt_artists = []
        for segment in range(1, 7):
            artist = self.ax_echo.scatter(
                [], [], s=8.5, color=SEGMENT_COLORS[segment - 1], edgecolors="none",
                linewidths=0.0, label=f"S{segment}", zorder=4,
            )
            self.gt_artists.append(artist)
        self.ax_echo.set_xlim(float(x[0]), float(x[-1]))
        self.ax_echo.set_ylim(float(y[-1]), float(y[0]))
        self.ax_echo.set_xlabel("x · 数据集坐标", color="#475569", fontsize=8.5, labelpad=2)
        self.ax_echo.set_ylabel("z · 数据集坐标", color="#475569", fontsize=8.5, labelpad=3)
        self.ax_echo.tick_params(axis="both", colors="#5B6778", labelsize=7.5, length=0, pad=3)
        for spine in self.ax_echo.spines.values():
            spine.set_visible(False)
        self.echo_title = self.ax_echo.set_title("", color=TEXT, fontsize=10, fontweight="bold", pad=6)
        legend = self.ax_echo.legend(loc="upper right", ncol=2, fontsize=6.3, framealpha=0.78,
                                    handletextpad=0.2, columnspacing=0.65, borderpad=0.3, labelspacing=0.25)
        legend.get_frame().set_edgecolor("#CBD5E1")
        legend.get_frame().set_linewidth(0.6)

        self._style_axes(self.ax_ecg)
        ax = self.ax_ecg
        ax.plot(recording.time_s, recording.amplitude_mv, color="#2563EB", linewidth=1.45,
                label="受约束 ECGSYN", zorder=3)
        ax.scatter(recording.r_peak_times_s, recording.r_peak_amplitudes_mv, s=28, color="#E5484D",
                   edgecolors="white", linewidths=0.8, zorder=5, label="R 波事件")
        for event in recording.r_peak_times_s:
            ax.axvline(float(event), color="#F97066", alpha=0.22, linewidth=0.75, zorder=1)
        ax.set_xlim(0.0, recording.duration_s)
        lo, hi = float(recording.amplitude_mv.min()), float(recording.amplitude_mv.max())
        pad = max(hi - lo, 0.1)
        ax.set_ylim(lo - 0.12 * pad, hi + 0.23 * pad)
        ax.set_xlabel("共享时间 t (s)", color="#475569", fontsize=8.5, labelpad=2)
        ax.set_ylabel("幅度 (mV)", color="#475569", fontsize=8.5, labelpad=3)
        ax.set_title(f"周期约束  ·  T={recording.loop_duration_s:.4f} s  ·  R0/R1 锁定相位 0/1",
                     color=TEXT, fontsize=10, fontweight="bold", pad=6)
        ax.legend(loc="upper right", fontsize=7.3, framealpha=0.88)
        self._ecg_cursor = ax.axvline(0.0, color="#B42318", linewidth=1.25, linestyle="--", zorder=6)
        self._ecg_dot, = ax.plot([], [], marker="o", markersize=5.0, color="#B42318",
                                 markeredgecolor="white", markeredgewidth=0.8, zorder=7)
        self._plot_ready = True
        self._capture_blit_background()

    def _capture_blit_background(self):
        """Render static axes once; animated frames then reuse that bitmap via blitting.

        A full Agg redraw takes ~200 ms on the target laptop, slower than the 50 ms
        period of a 20 fps recording. Blitting only changed artists keeps playback smooth.
        """
        dynamic = [self.image_artist, *self.gt_artists, self.echo_title, self._ecg_cursor, self._ecg_dot]
        for artist in dynamic:
            artist.set_visible(False)
        self.canvas.draw()
        try:
            self._background = self.canvas.copy_from_bbox(self.figure.bbox)
            self._blit_ready = True
        except (AttributeError, RuntimeError):
            self._background = None
            self._blit_ready = False
        for artist in dynamic:
            artist.set_visible(True)

    def _draw_changed_artists(self):
        if not self._blit_ready or self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in (self.image_artist, *self.gt_artists, self.echo_title):
            self.ax_echo.draw_artist(artist)
        for artist in (self._ecg_cursor, self._ecg_dot):
            self.ax_ecg.draw_artist(artist)
        self.canvas.blit(self.figure.bbox)

    def _update_at_time(self, t, redraw=True):
        recording = self._recording
        if recording is None or not self._plot_ready:
            return
        t = float(min(max(t, 0.0), recording.duration_s))
        self._current_time = t
        fps = float(recording.playback_fps)
        frame = int(min(max(math.floor(t * fps + 1e-9), 0), recording.clip.n_frames - 1))
        self.image_artist.set_data(recording.clip.frames[frame])
        pts = recording.clip.points_xyz[frame]
        visible = bool(self.gt_var.get())
        labels = recording.clip.segment_labels
        for segment, artist in enumerate(self.gt_artists, start=1):
            if visible:
                selected = pts[(labels == segment) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 2])]
                offsets = np.column_stack((selected[:, 0], selected[:, 2])) if selected.size else np.empty((0, 2))
            else:
                offsets = np.empty((0, 2))
            artist.set_offsets(offsets)
        amplitude = float(np.interp(t, recording.time_s, recording.amplitude_mv))
        self._ecg_cursor.set_xdata([t, t])
        self._ecg_dot.set_data([t], [amplitude])
        self.echo_title.set_text(f"超声 B 模式  ·  帧 {frame + 1:02d}/{recording.clip.n_frames}")
        self._syncing_slider = True
        try:
            self.timeline_var.set(t)
        finally:
            self._syncing_slider = False
        self.time_label.configure(text=f"t = {t:6.3f} s  ·  帧 {frame + 1:02d}/{recording.clip.n_frames}")
        if redraw:
            self._draw_changed_artists()

    # ------------------------------------------------------------------ actions
    @staticmethod
    def _finite_number(raw, label, cast, low, high):
        if not raw:
            raise ValueError(f"「{label}」需要填写数值")
        try:
            value = cast(raw)
        except ValueError as exc:
            raise ValueError(f"「{label}」需要输入数字，当前为“{raw}”") from exc
        if not math.isfinite(float(value)) or not low <= value <= high:
            raise ValueError(f"「{label}」应在 {low:g} 到 {high:g} 之间，当前为 {raw}")
        return value

    def _parse_parameters(self) -> MotionPairParams:
        get = lambda key: self.variables[key].get().strip()
        period = self._finite_number(get("loop_duration_s"), "机械循环时基", float, 0.25, 3.0)
        fs = self._finite_number(get("ecg_fs"), "ECG 采样率", int, 100, 4000)
        noise = self._finite_number(get("noise_mv"), "噪声幅度", float, 0.0, 1.0)
        seed = self._finite_number(get("seed"), "随机种子", int, 0, 2**31 - 1)
        return MotionPairParams(
            vendor=self.select_vars["vendor"].get(), view=self.select_vars["view"].get(),
            motion=self.select_vars["motion"].get(), loop_duration_s=period, ecg_fs=fs,
            noise_mv=noise, seed=seed,
        )

    def _set_status(self, text, error=False):
        self.status_dot.configure(fg=DANGER if error else SUCCESS)
        self.status_label.configure(text=text, fg=DANGER if error else "#334155")

    def _pause(self):
        self._playing = False
        if self._tick_job is not None:
            try:
                self.after_cancel(self._tick_job)
            except tk.TclError:
                pass
            self._tick_job = None
        self.play_button.configure(text="▶ 播放回放")

    def generate(self, start_play=True):
        """Validate, load the selected sequence, pair, export, and optionally play."""
        try:
            params = self._parse_parameters()
        except ValueError as exc:
            messagebox.showerror("参数有误", str(exc), parent=self)
            self._set_status(f"参数有误：{exc}", error=True)
            return False
        self._pause()
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            root = find_dataset_root(self.dataset_var.get().strip())
            clip = load_echo_clip(root, params.vendor, params.view, params.motion)
            recording = pair_motion_to_ecg(clip, params)
            meta = export_motion_recording(self.output_dir, recording)
            self._recording = recording
            self.last_result = {
                "params": params, "recording": recording, "metadata": meta, "output_dir": self.output_dir,
            }
            self._setup_plot(recording)
            self._update_stats(recording, meta)
            diag = meta["motion"]
            rr_error = meta["validation"]["rr_max_abs_error_ms"]
            self.quality_label.configure(
                text=(f"✓ 规则校验通过 · 运动主成分 {diag['top2_variance_explained'] * 100:.1f}% · "
                      f"转角 {diag['loop_winding_turns']:.3f} 圈 · RR 样本量化误差 {rr_error:.3f} ms"),
                fg=SUCCESS,
            )
            self.timeline.configure(state="normal", to=recording.duration_s)
            self._update_at_time(0.0)
            # The first Agg/Tk render can be expensive; finish it before starting playback time.
            self.canvas.draw()
            self._set_status(
                f"校验通过并保存：{clip.n_frames} 帧超声，2 个边界 R 波，"
                f"T={recording.loop_duration_s:.4f} s → {self.output_dir.name}"
            )
            if callable(self.on_generated):
                self.on_generated(self.last_result)
            if start_play:
                self._arm_playback(0)
            else:
                self.play_button.configure(text="▶ 播放回放")
            return True
        except Exception as exc:
            messagebox.showerror("生成失败", str(exc), parent=self)
            self._set_status(f"生成失败：{exc}", error=True)
            if self.quality_label is not None:
                self.quality_label.configure(text="✗ 自动校验未通过，未导出配对结果", fg=DANGER)
            return False
        finally:
            self.configure(cursor="")

    def _update_stats(self, recording, meta):
        clip = recording.clip
        frames_value, frames_sub = self.stats["frames"]
        frames_value.configure(text=f"{clip.n_frames}")
        frames_sub.configure(text=f"{clip.width} × {clip.height} · uint8 原始帧")
        duration_value, duration_sub = self.stats["duration"]
        duration_value.configure(text=f"{recording.duration_s:.3f} s")
        duration_sub.configure(text=f"等效回放 {recording.playback_fps:.2f} fps")
        samples_value, samples_sub = self.stats["samples"]
        samples_value.configure(text=f"{recording.time_s.size:,}")
        samples_sub.configure(text=f"{recording.ecg_params.fs} Hz · 共享时间 0–T")
        r_value, r_sub = self.stats["rpeaks"]
        r_value.configure(text=f"{len(recording.r_peak_times_s)} 个")
        r_sub.configure(text=f"RR 误差 {recording.validation['rr_max_abs_error_ms']:.3f} ms · 规则校验通过")

    def _schedule_tick(self, delay_ms=0):
        if self._tick_job is None and self._playing:
            self._tick_job = self.after(max(0, int(delay_ms)), self._on_tick)

    def _arm_playback(self, start_frame):
        """Start/resume at a frame boundary; each source frame is shown exactly once."""
        if self._recording is None:
            return
        self._pause()
        self._play_frame = int(min(max(start_frame, 0), self._recording.clip.n_frames - 1))
        self._playing = True
        self.play_button.configure(text="暂停回放")
        self._play_clock_next = time.perf_counter()
        self._schedule_tick(0)

    def _on_tick(self):
        self._tick_job = None
        if not self._playing or self._recording is None:
            return
        recording = self._recording
        if self._play_frame >= recording.clip.n_frames:
            self._playing = False
            self.play_button.configure(text="▶ 重新播放")
            self._update_at_time(recording.duration_s)
            self._set_status(
                f"同步回放完成：已逐帧显示全部 {recording.clip.n_frames} 帧。可拖动时间轴检查或重新生成。"
            )
            return
        # Advance by source-frame index, never by "catch-up" wall time. A slow render
        # can lengthen this playback's wall time, but it cannot silently skip frames.
        frame = self._play_frame
        fps = float(recording.playback_fps)
        period = 1.0 / fps
        self._update_at_time(frame / fps)
        self._play_frame += 1
        now = time.perf_counter()
        target = (self._play_clock_next if self._play_clock_next is not None else now) + period
        # If a single paint overran, rebase without a burst; all frames remain visible.
        if target < now - 0.5 * period:
            target = now + 0.5 * period
        self._play_clock_next = target
        delay_ms = math.ceil(max(0.0, target - now) * 1000.0)
        self._schedule_tick(delay_ms)

    def _on_scrub(self, value):
        if self._syncing_slider or self._recording is None:
            return
        t = float(value)
        if self._playing:
            frame = int(math.floor(t * float(self._recording.playback_fps) + 1e-9))
            self._play_frame = int(min(max(frame, 0), self._recording.clip.n_frames - 1))
            self._play_clock_next = time.perf_counter()
            self._pause()
            self._playing = True
            self.play_button.configure(text="暂停回放")
            self._schedule_tick(0)
        self._update_at_time(t)

    def toggle_play(self):
        if self._recording is None:
            self.generate(start_play=True)
            return
        if self._playing:
            self._pause()
            self._update_at_time(self._current_time)
            self._set_status("回放已暂停，可拖动时间轴。")
            return
        if self._current_time >= self._recording.duration_s - 1e-9:
            self._current_time = 0.0
        frame = int(math.floor(self._current_time * float(self._recording.playback_fps) + 1e-9))
        self._arm_playback(frame)

    def restart_playback(self):
        if self._recording is None:
            return
        if self._playing:
            self._arm_playback(0)
        else:
            self._play_frame = 0
            self._play_clock_next = None
            self._update_at_time(0.0)
            self.play_button.configure(text="▶ 播放回放")

    def _toggle_gt(self):
        self._update_at_time(self._current_time)

    def reset_defaults(self):
        self.select_vars["vendor"].set("ESAOTE")
        self.select_vars["view"].set("A2C")
        self.select_vars["motion"].set("normal")
        for key, _label, default, _unit in self.FIELD_SPECS:
            self.variables[key].set(default)
        self._set_status("已恢复默认参数，点击「生成约束配对并回放」后生效。")

    def browse_dataset(self):
        selected = filedialog.askdirectory(
            parent=self, title="选择解压后的 database_2d_simulations_uffc 目录",
            initialdir=self.dataset_var.get() if Path(self.dataset_var.get()).is_dir() else str(APP_DIR),
        )
        if selected:
            try:
                resolved = find_dataset_root(selected)
                self.dataset_var.set(str(resolved))
                self._set_status("已选择有效的心超数据目录，点击生成后读取所选序列。")
            except ValueError as exc:
                messagebox.showerror("数据目录不可用", str(exc), parent=self)
                self._set_status("所选目录不是有效的 KU Leuven 数据目录", error=True)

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

    def _on_destroy(self, event):
        # During recursive Tk teardown the buttons may already be gone.
        if event.widget is self:
            self._playing = False
            if self._tick_job is not None:
                try:
                    self.after_cancel(self._tick_job)
                except tk.TclError:
                    pass
                self._tick_job = None


def run_app():
    enable_dpi_awareness()
    root = tk.Tk()
    root.title("运动相位驱动的超声–ECG 受约束合成台")
    root.configure(bg=BG)
    width = min(1360, root.winfo_screenwidth() - 60)
    height = min(860, root.winfo_screenheight() - 90)
    x = max(0, (root.winfo_screenwidth() - width) // 2)
    y = max(0, (root.winfo_screenheight() - height) // 3)
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.minsize(1180, 760)
    app = EchoSyncFrame(root)
    app.pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    run_app()
