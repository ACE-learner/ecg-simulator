#!/usr/bin/env python3
"""多模态实验平台桌面外壳：装配独立 ECG 生成与运动相位约束的合成配对原型。

Tab 1: ECGSYN 模拟信号生成（独立自由 HRV / 可显式逐搏 RR）。
Tab 2: KUL 心肌真值轨迹→机械相位→逐搏 RR 约束 ECGSYN→自动校验与回放。

真实 HDMI 输出、Zynq 采集与 FPGA 回传不在本桌面原型内；后续可将它们作为
新的 Tab/服务接入，并复用 motion_pairing.py 的数据契约。
"""

from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

try:
    from .ecg_gui import ACCENT, BG, BORDER, FONT, MUTED, NAVY, PANEL, SUCCESS, TEXT, ECGGeneratorFrame, enable_dpi_awareness
    from .echo_gui import EchoSyncFrame
    from .echo_sync import APP_DIR
    from . import __version__
except ImportError:
    from ecg_gui import ACCENT, BG, BORDER, FONT, MUTED, NAVY, PANEL, SUCCESS, TEXT, ECGGeneratorFrame, enable_dpi_awareness
    from echo_gui import EchoSyncFrame
    from echo_sync import APP_DIR
    __version__ = "1.6.0"


class MultimodalPlatform:
    """可编程装配入口；``module_results`` 保留各模块最近一次生成结果。"""

    def __init__(self, root: tk.Tk, auto_start: bool = True, dataset_root=None, output_root=None):
        self.root = root
        self.auto_start = auto_start
        self.module_results = {"ecg": None, "paired": None}
        self._paired_loading = False
        root.title(f"超声心动图与心电多模态实验平台 · v{__version__}")
        root.configure(bg=BG)
        out_base = Path(output_root) if output_root is not None else APP_DIR / "outputs"
        self.output_root = out_base

        self._configure_style()
        self._build_brand_bar()
        self.notebook = ttk.Notebook(root, style="Platform.TNotebook")
        self.notebook.pack(fill="both", expand=True)
        self.ecg_panel = ECGGeneratorFrame(
            self.notebook, output_dir=out_base / "platform_ecg", auto_generate=False,
            on_generated=self._on_ecg,
        )
        self.paired_panel = EchoSyncFrame(
            self.notebook, dataset_root=dataset_root, output_dir=out_base / "motion_gui",
            auto_generate=False, on_generated=self._on_paired,
        )
        self.notebook.add(self.ecg_panel, text=" 01  ECG 模拟信号生成  ")
        self.notebook.add(self.paired_panel, text=" 02  运动相位约束的超声–ECG 合成配对 ")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        if auto_start:
            root.after(240, self.start_default_ecg)

    def _configure_style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Platform.TNotebook", background=BG, borderwidth=0, tabmargins=(14, 6, 14, 0))
        style.configure(
            "Platform.TNotebook.Tab", font=(FONT, 10, "bold"), padding=(18, 9),
            background="#DCE7F5", foreground="#40546F", borderwidth=0, focuscolor=BG,
        )
        style.map(
            "Platform.TNotebook.Tab",
            background=[("selected", PANEL), ("active", "#EAF1FA")],
            foreground=[("selected", "#1D4ED8"), ("active", TEXT)],
        )
        # The embedded paired panel uses ttk.Combobox. Keep it legible under the clam theme.
        style.configure("Paired.TCombobox", fieldbackground="#F8FAFC", background="#EEF2F7",
                        foreground=TEXT, arrowcolor="#64748B", bordercolor="#D7E0EC",
                        lightcolor="#D7E0EC", darkcolor="#D7E0EC", font=(FONT, 9), padding=4)
        style.configure("Brand.TFrame", background=NAVY)

    def _build_brand_bar(self):
        bar = tk.Frame(self.root, bg=NAVY, height=58)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        left = tk.Frame(bar, bg=NAVY)
        left.pack(side="left", padx=20)
        tk.Label(left, text="多模态心血管数据实验平台", bg=NAVY, fg="white",
                 font=(FONT, 16, "bold")).pack(side="left", pady=13)
        tk.Label(left, text="  软硬件协同 · 模拟数据模块", bg=NAVY, fg="#93C5FD",
                 font=(FONT, 9)).pack(side="left", padx=(8, 0), pady=18)
        right = tk.Frame(bar, bg=NAVY)
        right.pack(side="right", padx=20)
        self.ecg_badge = tk.Label(right, text="ECG 模块 · 待机", bg="#203B5B", fg="#BBD4F5",
                                  font=(FONT, 8), padx=10, pady=5)
        self.ecg_badge.pack(side="left", padx=4)
        self.paired_badge = tk.Label(right, text="运动约束 · 待机", bg="#203B5B", fg="#BBD4F5",
                                     font=(FONT, 8), padx=10, pady=5)
        self.paired_badge.pack(side="left", padx=4)
        tk.Label(right, text=f"桌面原型 v{__version__}", bg=NAVY, fg="#B9D1F0", font=(FONT, 8)).pack(side="left", padx=(10, 0))

    def start_default_ecg(self):
        if self.module_results["ecg"] is None:
            self.ecg_panel.generate()

    def _on_ecg(self, result):
        self.module_results["ecg"] = result
        meta = result["metadata"]
        self.ecg_badge.configure(text=f"ECG · {meta['samples']:,} 点", bg="#174A3C", fg="#D1FAE5")

    def _on_paired(self, result):
        self.module_results["paired"] = result
        meta = result["metadata"]
        self.paired_badge.configure(
            text=f"运动约束 · {meta['counts']['echo_frames']} 帧 / {meta['counts']['r_events_in_window']} R",
            bg="#174A3C", fg="#D1FAE5",
        )
        self._paired_loading = False

    def _on_tab_changed(self, _event=None):
        if self.notebook.select() != str(self.paired_panel):
            return
        if self.paired_panel.last_result is not None or self._paired_loading:
            return
        self._paired_loading = True
        # Let the tab selection paint before the synchronous first data export.
        self.root.after(80, self._generate_paired_default)

    def _generate_paired_default(self):
        try:
            if self.paired_panel.last_result is None:
                self.paired_panel.generate(start_play=True)
        finally:
            self._paired_loading = False

    def show_tab(self, name):
        """Programmatic navigation for tests or future agent tool calls."""
        target = self.ecg_panel if name == "ecg" else self.paired_panel
        self.notebook.select(target)


def run_app():
    enable_dpi_awareness()
    root = tk.Tk()
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    width = min(1380, screen_w - 60)
    # Two module headers + tab strip sit above the standalone panels. Reserve
    # enough vertical room that every parameter field stays fully visible.
    height = min(1000, screen_h - 70)
    x = max(0, (screen_w - width) // 2)
    y = max(0, (screen_h - height) // 3)
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.minsize(1240, 940)
    app = MultimodalPlatform(root, auto_start=True)
    root._platform_app = app  # keep a reference for callbacks / interactive debugging
    root.mainloop()


if __name__ == "__main__":
    run_app()
