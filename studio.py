# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""Japanese, local-only desktop interface. CUDA work runs in a separate process."""
from __future__ import annotations

import ctypes
from decimal import Decimal
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import traceback

from settings import (HOME, LAST, COMFY, EMBEDDINGS, MODES, defaults, parse, read_config, save_json,
                      check_paths, FIELDS, LIMITS, CAPTION_FIELDS, TRIGGERS,
                      model_title, preset_for, variant_for, model_path)
from ui_widgets import (BG, CARD, NAV, INK, MUTED, LINE, ACCENT, LIGHT, TEAL, MINT, FONT,
                        frame, label, button, panel, selector, entry)
from caption_ui import CaptionPreview, caption_controls, caption_summary
from training_tips import show_tips
from curve import LossChart
from lora_export import export_pair
from trainer import PREFIX, resolve_resume
from tables import inspect_table, merge_tables, export_table, name_key

TENSORS = [("Safetensors", "*.safetensors")]
JSON = [("JSON", "*.json")]
STAGES = dict(text="Qwen キャッシュ", image="VAE キャッシュ", model="モデルの準備", preview="プレビュー生成")
MODEL_CHOICES = (("base", "Base"), ("sft", "SFT"), ("kromoss", "Kromoss"), ("custom", "手動設定"))


def logo(canvas):
    # Two interlaced ribbons, also used as the window mark.
    for x, y, color in ((5, 9, "#B7AEFF"), (5, 21, MINT)):
        canvas.create_line(x, y+3, x+9, y-5, x+21, y+5, x+30, y-3,
                           fill=color, width=5, capstyle="round", joinstyle="round")


def strands(c, count):
    """Schematic of prefix positions. One filament per vector."""
    c.delete("all")
    w, h = c.winfo_width(), c.winfo_height()
    if w < 10:
        return
    for i in range(count):
        t = i / max(count-1, 1) if count > 1 else .5
        y0 = 14 + (h-28)*t
        y1 = 14 + (h-28)*(1-t)
        c.create_line(4, y0, .22*w, y0, .42*w, h*.1, .62*w, h*.9, .78*w, y1, w-5, y1,
                      smooth=True, splinesteps=36, width=2 if count <= 8 else 1.5,
                      fill=("#83E8D4", "#9E9CFF", "#C9C5FF", "#66C3DD")[i%4])

def pick_row(parent, title, var, folder=False, filetypes=TENSORS, on_change=None):
    row = frame(parent)
    row.pack(fill="x", pady=(9, 0))
    label(row, title, 10, bold=True, width=16).pack(side="left")
    field = entry(row, var)
    field.pack(side="left", fill="x", expand=True, ipady=5)

    def choose():
        p = Path(var.get() or HOME).expanduser()
        start = p if p.is_dir() else p.parent
        kwargs = dict(parent=parent, title=title, initialdir=str(start if start.is_dir() else HOME))
        picked = (filedialog.askdirectory(**kwargs, mustexist=True) if folder
                  else filedialog.askopenfilename(**kwargs, filetypes=filetypes))
        if picked:
            var.set(str(Path(picked)))
            field.xview_moveto(1)
            if on_change:
                on_change()
    button(row, "参照", choose).pack(side="left", padx=(8, 0))
    field.after_idle(lambda: field.xview_moveto(1))
    return field


def open_folder(folder):
    if folder and Path(folder).is_dir():
        os.startfile(str(Path(folder).resolve()))
    else:
        messagebox.showinfo("保存先", "フォルダは学習開始時に作成されます。")


def duration(seconds):
    if seconds < 0 or seconds > 1e8:
        return "—"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m" if hours else f"{minutes:d}m {sec:02d}s"


def display_value(value):
    # Keep small learning rates legible when switching between the two stages.
    return format(Decimal(str(value)), "f") if type(value) is float else str(value)


def table(parent, headings, rows):
    container = frame(parent)
    container.pack(fill="x", pady=(10, 2))
    names = [h[0] for h in headings]
    widget = ttk.Treeview(container, columns=names, show="headings", height=rows, selectmode="browse")
    for name, width in headings:
        widget.column(name, width=width, stretch=name == names[0], anchor="w" if name == names[0] else "center")
        widget.heading(name, text=name)
    scroll = ttk.Scrollbar(container, orient="vertical", command=widget.yview)
    widget.config(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    widget.pack(side="left", fill="both", expand=True)
    return widget


class Studio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MOSS Loom   ·   Embedding + LoRA")
        self.configure(bg=BG)
        self.geometry(f"{min(1240, self.winfo_screenwidth()-38)}x{min(940, self.winfo_screenheight()-85)}")
        self.minsize(920, 585)
        self.option_add("*Font", (FONT, 10))
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview", font=(FONT, 10), rowheight=max(29, int(self.winfo_fpixels("1i")*0.30)), background=CARD, fieldbackground=CARD,
                        foreground=INK, borderwidth=0, bordercolor=LINE)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"), foreground=MUTED, background=BG,
                        relief="flat", padding=(6, 5))
        style.map("Treeview", background=[("selected", LIGHT)], foreground=[("selected", ACCENT)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=LIGHT,
                        borderwidth=0, thickness=8, lightcolor=ACCENT, darkcolor=ACCENT)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.vars = {k: (tk.BooleanVar(value=v) if isinstance(v, bool) else tk.StringVar(value=display_value(v)))
                     for k, v in defaults().items()}
        if LAST.is_file():
            try:
                self.set_values(read_config(LAST))
            except (ValueError, OSError):
                pass
        self.model_preset = tk.StringVar(value=preset_for(self.vars["dit"].get()))
        self.events = queue.Queue()
        self.busy = False
        self.mode = ""
        self.run_dir = self.last_table = self.last_lora = self.preview_path = None
        self.paused = self.stopping = self.closing = False
        self.rows = []
        self.image = None
        self.views = {}
        self.titles = ("ワークスペース", "学習設定", "モデルと GPU", "学習モニター", "辞書と書き出し")
        self.tabs = []
        self.stage = tk.StringVar(value="待機中")
        self.summary = tk.StringVar(value="画像フォルダを選んで「一覧を更新」を押してください。")
        self.progress_text = tk.StringVar(value="開始すると、ここに進捗が表示されます。")
        self.base = tk.StringVar()
        self.add = tk.StringVar()
        self.lora_file = tk.StringVar()
        self.table_k = None
        self.table_timer = None
        self.phase_title = tk.StringVar(value="学習の進行状況")
        self.filter = tk.StringVar()
        self.table_info = None
        self.build()
        self.show(0)
        self.bind_all("<MouseWheel>", self.wheel, add="+")
        self.after(100, self.drain)

    def build(self):
        # Keep the busy controls at the bottom visible independently of scrolling.
        rail = frame(self, NAV, width=max(201, int(self.winfo_fpixels("1i")*2.03)))
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)
        brand = frame(rail)
        brand.pack(fill="x", padx=15, pady=(24, 6))
        icon = tk.Canvas(brand, width=40, height=34, bg=NAV, highlightthickness=0)
        icon.pack(side="left", padx=(0, 5))
        logo(icon)
        label(brand, "MOSS Loom", 15, CARD, True).pack(side="left")
        label(rail, "EMBEDDING   +   LoRA", 9, "#ACAEE3", True).pack(fill="x", padx=20, pady=(0, 20))
        for i, text in enumerate(self.titles):
            tab = tk.Button(rail, text=f"{i+1:02d}     {text}", bd=0, relief="flat", cursor="hand2",
                            anchor="w", font=(FONT, 11, "bold"), padx=12, pady=10,
                            activebackground="#373967", activeforeground=CARD,
                            command=lambda i=i: self.show(i))
            tab.pack(fill="x", padx=11, pady=2)
            self.tabs.append(tab)
        label(rail, "v0.3.2    /    sd-scripts  0.13.1", 9, "#B5B9DA").pack(side="bottom", padx=10, pady=13)
        button(rail, "ガイド", self.help_window, "rail").pack(
            side="bottom", fill="x", padx=14, pady=(6, 0))
        button(rail, "出力先を開く", lambda: open_folder(self.run_dir or self.vars["output"].get()),
               "rail").pack(side="bottom", fill="x", padx=14)
        self.rail_status = frame(rail, "#252849")
        self.rail_status.pack(fill="x", padx=13, pady=(22, 0))
        label(self.rail_status, "現在の設定", 9, "#BDC1E8").pack(anchor="w", padx=12, pady=(10,1))
        self.current = label(self.rail_status, size=10, color=MINT, bold=True)
        self.current.pack(fill="x", padx=12)
        self.capacity = label(self.rail_status, size=9, color=CARD)
        self.capacity.pack(fill="x", padx=12, pady=(2,11))
        main = frame(self)
        main.pack(side="right", fill="both", expand=True)
        top = frame(main)
        top.pack(fill="x", padx=(24,29), pady=(15, 13))
        self.heading = label(top, size=17, bold=True)
        self.heading.pack(side="left")
        self.save_btn = button(top, "設定を保存", self.save_settings)
        self.save_btn.pack(side="right")
        self.load_btn = button(top, "設定を読込", self.load_settings)
        self.load_btn.pack(side="right", padx=(0, 6))
        bottom = frame(main, CARD, highlightthickness=1, highlightbackground=LINE)
        bottom.pack(side="bottom", fill="x")
        self.start_btn = button(bottom, "学習を開始   →", lambda: self.start("train"), "primary")
        self.start_btn.pack(side="right", padx=(4, 22), pady=12)
        self.resume_btn = button(bottom, "途中から再開", self.resume)
        self.resume_btn.pack(side="right", padx=4)
        self.check_btn = button(bottom, "設定を確認", lambda: self.start("check"))
        self.check_btn.pack(side="right", padx=4)
        self.indicator = label(bottom, "●", 11, TEAL)
        self.indicator.pack(side="left", padx=(18,4))
        label(bottom, textvariable=self.stage, size=10, color=INK, bold=True).pack(
            side="left", padx=(0, 8), fill="x", expand=True)
        body = frame(main)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg=BG, highlightthickness=0, yscrollincrement=24)
        bar = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        bar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.content = frame(self.canvas, BG)
        self.win = self.canvas.create_window(0, 0, anchor="nw", window=self.content)
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.content.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        for i, layout in enumerate((self.data_view, self.train_view, self.model_view, self.live_view, self.table_view)):
            view = frame(self.content)
            self.views[i] = view
            layout(view)
        self.vars["dataset"].trace_add("write", self.invalidate)
        self.vars["single_name"].trace_add("write", self.invalidate)
        self.vars["dit"].trace_add("write", self.sync_variant)
        self.vars["mode"].trace_add("write", self.mode_changed)
        self.vars["lora_table"].trace_add("write", self.table_changed)
        self.mode_changed()
        for key in ("vectors", "steps", "model_variant", "resolution", "gpu", "lr",
                    "lora_rank", "lora_steps", "lora_lr", "lora_alpha"):
            self.vars[key].trace_add("write", self.refresh_plan)
        self.stage.trace_add("write", self.status_color)
        self.refresh_plan()
        self.set_busy(False)
        self.bind("<Control-o>", lambda e: self.load_settings())
        self.bind("<Control-s>", lambda e: self.save_settings())

    def status_color(self, *_):
        value = self.stage.get()
        self.indicator.configure(fg="#BE502E" if value in ("エラー", "異常終了") else ACCENT if self.busy else TEAL)

    def sync_variant(self, *_):
        path = self.vars["dit"].get()
        self.model_preset.set(preset_for(path))
        self.vars["model_variant"].set(variant_for(path))
        if hasattr(self, "dit_field"):
            self.after_idle(lambda: self.dit_field.xview_moveto(1))

    def choose_model(self, variant):
        if variant == "custom":
            self.model_preset.set("custom")
            self.show(2)
            self.dit_field.focus_set()
            self.dit_field.selection_range(0, "end")
            return
        self.vars["dit"].set(model_path(variant, self.vars["dit"].get()))

    def mode_changed(self, *_):
        mode = self.vars["mode"].get()
        self.mode_hint.configure(text={
            "embedding": "キーワードごとのベクトルを学習し、辞書に保存します。",
            "chain": "最終辞書を自動で固定。画像ごとにベクトルを挿入し、LoRA のみを更新します。",
            "lora": "辞書のベクトルを固定し、LoRA のみを更新します。全キーワードとの一致が必要です。",
        }.get(mode, "学習モードを選んでください。"))
        if mode == "lora":
            self.vector_controls.grid_remove()
            self.vector_desc.grid()
        else:
            self.vector_desc.grid_remove()
            self.vector_controls.grid()
        self.vector_title.configure(text="辞書のベクトル数" if mode == "lora" else "ベクトル数   /   1〜16")
        for section in (self.source_panel, self.embedding_panel, self.lora_panel):
            section.pack_forget()
        if mode == "lora":
            self.source_panel.pack(fill="x", pady=(0, 12))
        else:
            self.embedding_panel.pack(fill="x", pady=(0, 12))
        if mode in ("chain", "lora"):
            self.lora_panel.pack(fill="x", pady=(0, 12))
        self.table_changed()

    def table_changed(self, *_):
        if self.table_timer is not None:
            self.after_cancel(self.table_timer)
            self.table_timer = None
        self.table_k = None
        self.source_hint.configure(text="学習済み辞書を選択してください。", fg=MUTED)
        if self.vars["mode"].get() == "lora" and self.vars["lora_table"].get().strip():
            self.table_timer = self.after(300, self.read_source)
        self.refresh_plan()

    def read_source(self):
        self.table_timer = None
        try:
            info = inspect_table(Path(self.vars["lora_table"].get().strip()).expanduser())
            self.table_k = info["vectors"]
            names = info["artists"]
            sample = "  ·  ".join(names[:4])[:55] + (" …" if len(names) > 4 else "")
            self.source_hint.configure(text=f"{len(names):,} 件   /   K={self.table_k}   /   {sample}", fg=TEAL)
        except Exception as exc:
            self.source_hint.configure(text=str(exc).partition("\n")[0][:75] or "辞書を確認してください。", fg="#BE502E")
        self.refresh_plan()

    def refresh_plan(self, *_):
        if not hasattr(self,"weave"):
            return
        v = self.vars
        variant = v["model_variant"].get()
        title = model_title(variant, v["dit"].get())
        mode = v["mode"].get()
        existing = mode == "lora"
        self.current.configure(text=title)
        self.capacity.configure(text=MODES.get(mode, "—"))
        lr = v["lora_lr" if existing else "lr"].get()
        if mode == "chain":
            lr += " → " + v["lora_lr"].get()
        self.plan_line.configure(text=f"{v['resolution'].get()} px    ·    GPU {v['gpu'].get()}    ·    LR {lr}")
        n = len(self.rows)
        self.vector_desc.configure(text=f"K = {self.table_k}    ·    固定" if self.table_k else "02 学習設定で辞書を選択   →")
        try:
            k = self.table_k if existing else int(v["vectors"].get())
            if not k or not 1 <= k <= 16:
                raise ValueError
        except ValueError:
            self.weave.delete("all")
            self.volume.configure(text="学習済みの辞書を選択" if existing else "1〜16 の整数を入力")
            self.weight_hint.configure(text="辞書のベクトル数を自動で読み取ります。" if existing else "ベクトル数を確認してください。")
        else:
            strands(self.weave, k)
            self.volume.configure(text=f"{k} × 4,096    /    {k*4096:,} パラメータ")
            self.weight_hint.configure(text=(f"Embedding {n:,} 件合計    {n*k*4096:,} パラメータ    ·    重み {n*k*16:,} KiB"
                                             if n else f"1 件あたり {k*16} KiB（Embedding の FP32 重みのみ）"))
        try:
            counts = [int(v[f].get()) for f in (("steps", "lora_steps") if mode == "chain" else
                                                ("lora_steps",) if existing else ("steps",))]
            steps = sum(counts) if min(counts) > 0 else 0
        except ValueError:
            steps = 0
        self.plan_value.configure(text=(" → ".join(f"{i:,}" for i in counts) + " 更新") if steps else "回数を確認")
        if n and steps:
            sizes = [r["count"] for r in self.rows]
            a, b = steps/max(sizes), steps/min(sizes)
            passes = f"{a:.1f}" if min(sizes) == max(sizes) else f"{a:.1f}〜{b:.1f}"
            self.workload.configure(text=f"延べ {steps*n:,} 枚    ·    1 枚あたり平均 {passes} 回")
        else:
            self.workload.configure(text="素材の集計後に画像の反復回数を表示します。")

    def wheel(self, event):
        if self.focus_displayof() is None or event.widget.winfo_toplevel() != self:
            return
        if event.widget.winfo_class() not in ("Text", "Treeview", "TCombobox", "TSpinbox"):
            self.canvas.yview_scroll(-int(event.delta / 120) * 3, "units")

    def help_window(self, guide="README.md"):
        window = tk.Toplevel(self)
        window.title("MOSS Loom    /    ガイド")
        window.geometry("790x650")
        window.configure(bg=CARD)
        body = tk.Text(window, bg=CARD, fg=INK, wrap="char", font=(FONT, 11),
                       padx=22, pady=14, relief="flat", spacing3=5)
        scroll = ttk.Scrollbar(window, orient="vertical", command=body.yview)
        scroll.pack(side="right", fill="y")
        body.config(yscrollcommand=scroll.set)
        body.pack(fill="both", expand=True)
        body.tag_configure("title", font=(FONT, 14, "bold"), foreground=ACCENT, spacing1=10)
        body.tag_configure("code", background=LIGHT, foreground=NAV)
        code = False
        for line in (HOME / guide).read_text(encoding="utf-8").splitlines():
            if line.startswith(("~~~", chr(96)*3)):
                code = not code
                continue
            if line.startswith("#"):
                body.insert("end", line.lstrip("# ") + "\n", "title")
            else:
                body.insert("end", line.replace(chr(96), "") + "\n", "code" if code else ())
        body.configure(state="disabled")

    def show(self, target):
        if self.busy and self.mode == "train" and target in (0, 1, 2):
            target = 3
        for i, view in self.views.items():
            view.pack_forget()
            self.tabs[i].configure(bg="#393779" if target == i else NAV,
                                   fg=CARD if target == i else "#CFD2E8")
        self.views[target].pack(fill="x", padx=(24, 10), pady=(0, 8))
        self.heading.configure(text=self.titles[target])
        self.canvas.yview_moveto(0)

    def fields(self, parent, keys):
        row = frame(parent)
        row.pack(fill="x", pady=(9, 0))
        for j, spec in enumerate(keys):
            key, title, options = (spec, FIELDS[spec], None) if isinstance(spec, str) else spec
            chunk = frame(row)
            row.columnconfigure(j, weight=1, uniform="cells")
            chunk.grid(row=0, column=j, sticky="ew", padx=(0, 12 if j < len(keys) - 1 else 0))
            label(chunk, title, color=MUTED).pack(fill="x", pady=(0, 3))
            if options:
                inp = ttk.Combobox(chunk, textvariable=self.vars[key], state="readonly",
                                   values=options, font=(FONT, 11), width=6)
                inp.bind("<MouseWheel>", lambda e: "break")
            else:
                inp = entry(chunk, self.vars[key], width=7)
            inp.pack(fill="x", ipady=5)

    def data_view(self, page):
        banner = frame(page, "#303368")
        banner.pack(fill="x", pady=(0, 12))
        self.weave = tk.Canvas(banner, highlightthickness=0, bg=banner.cget("bg"), width=156, height=78)
        self.weave.pack(side="right", padx=(2,18), pady=4)
        self.weave.bind("<Configure>", self.refresh_plan)
        meta = frame(banner)
        meta.pack(side="left", fill="x", expand=True, padx=(20, 0), pady=(11, 12))
        label(meta, "EMBEDDING    /    1 キーワード", 9, MINT, True).pack(fill="x")
        self.volume = label(meta, size=14, color=CARD, bold=True)
        self.volume.pack(fill="x")
        self.plan_line = label(meta, color="#D4D7F5")
        self.plan_line.pack(fill="x")
        p = panel(page)
        selector(p, self.vars["mode"], list(MODES.items())).pack(fill="x", pady=(0, 9))
        choices = frame(p)
        choices.pack(fill="x")
        choices.columnconfigure(1, weight=1)
        label(choices, "モデル", 10, INK, True).grid(row=0, column=0, sticky="w", padx=(0, 18), pady=(0, 8))
        selector(choices, self.model_preset, MODEL_CHOICES, self.choose_model).grid(
            row=0, column=1, sticky="ew", pady=(0, 8))
        self.vector_title = label(choices, size=10, bold=True)
        self.vector_title.grid(row=1, column=0, sticky="w", padx=(0, 18))
        self.vector_desc = button(choices, "", lambda: self.show(1), "ghost")
        self.vector_desc.grid(row=1, column=1, sticky="ew")
        self.vector_controls = vector = frame(choices)
        vector.grid(row=1, column=1, sticky="ew")
        field = ttk.Spinbox(vector, from_=1, to=16, textvariable=self.vars["vectors"],
                            width=3, font=(FONT,11), justify="center", wrap=False)
        field.pack(side="right", padx=(9,0), ipady=5)
        field.bind("<MouseWheel>", lambda e: "break")
        selector(vector, self.vars["vectors"], [(k,str(k)) for k in (1,2,4,8,16)]).pack(fill="x", expand=True)
        self.weight_hint = label(p, size=9, color=TEAL, bold=True)
        self.weight_hint.pack(fill="x", pady=(7,0))
        p = panel(page, "学習素材", "単独ならフォルダ名を使用します。複数ならサブフォルダごとに 1 件です。",
                  advice=lambda: show_tips(self, "dataset"))
        pick_row(p, "画像フォルダ", self.vars["dataset"], True)
        self.fields(p, [("single_name", "単独のキーワード  ·  空欄で自動", None),
                        ("fallback_caption", "説明ファイルがない場合", None)])
        row = frame(p)
        row.pack(fill="x", pady=(11,0))
        self.scan_btn = button(row, "一覧を更新", lambda: self.start("scan"))
        self.scan_btn.pack(side="right")
        self.caption_btn = button(row, "画像とキャプション", self.preview_captions, "ghost")
        self.caption_btn.pack(side="right", padx=(0, 6))
        label(row, textvariable=self.summary, color=MUTED).pack(fill="x", expand=True, side="left")
        self.artists = table(p, [("キーワード", 202), ("画像", 88), ("説明なし", 90)], 4)
        label(p, "キーワードは @ なしで使えます。複数の場合は親フォルダ直下に画像を置かないでください。",
              9, MUTED).pack(fill="x", pady=(5, 0))
        p = panel(page, "キャプションの前処理",
                  "カンマ区切りで 1 タグ。Del → 登録名の削除 → Keep → ドロップの順に処理します。元の .txt は変更しません。",
                  advice=lambda: show_tips(self, "captions"))
        caption_controls(p, self.vars)
        label(p, "ドロップ率は保護したタグより後に適用。タグごとの抽選結果は指定したパターン数で繰り返します。",
              9, MUTED, justify="left", wraplength=610).pack(fill="x", pady=(7, 3))
        row = frame(p)
        row.pack(fill="x", pady=(6, 0))
        self.caption_edit = button(row, "処理前後をプレビュー", self.preview_captions, "primary")
        self.caption_edit.pack(side="right")
        button(row, "先頭 1 タグだけ削除", lambda: self.reset_captions(1)).pack(side="left")
        button(row, "初期値に戻す", self.reset_captions, "ghost").pack(side="left", padx=5)
        p = panel(page, "保存先", "学習ごとに新しいフォルダを作ります。")
        pick_row(p, "出力フォルダ", self.vars["output"], True)
        self.fields(p, [("name", "ファイル名の先頭", None)])

    def reset_captions(self, delete=0):
        self.set_values(dict(del_tokens=delete, remove_keyword_tags=False, keep_tokens=0, tag_dropout=0,
                             caption_dropout=0, tag_variants=3))

    def preview_captions(self):
        if self.busy:
            return
        try:
            keys = (*CAPTION_FIELDS, "remove_keyword_tags", "dataset", "single_name", "fallback_caption", "resolution",
                    "mode", "seed", "lora_trigger", "lora_table")
            config = parse({key: self.vars[key].get() for key in keys})
            check_paths(config, training=False)
            CaptionPreview(self, config, self.set_values, prefer_lora=self.views[1].winfo_ismapped())
        except Exception as exc:
            self.error(exc)

    def choose_steps(self):
        lower, upper = LIMITS["steps"]
        count = simpledialog.askinteger(
            "更新回数を手動入力",
            f"キーワードごとの更新回数（{lower:,} ～ {upper:,} 回、カンマなし）\n"
            "保存間隔とプレビュー間隔はそのまま使います。",
            parent=self, initialvalue=self.vars["steps"].get(),
            minvalue=lower, maxvalue=upper,
        )
        if count is not None:
            self.vars["steps"].set(str(count))

    def short_plan(self):
        fields = {}
        mode = self.vars["mode"].get()
        if mode != "lora":
            fields.update(steps=2, save_every=1)
        if mode != "embedding":
            fields.update(lora_steps=2, lora_save_every=1)
        self.set_values(fields)

    def train_view(self, page):
        p = panel(page, "学習プラン")
        selector(p, self.vars["mode"], list(MODES.items())).pack(fill="x", pady=(9, 6))
        self.mode_hint = label(p, color=TEAL, bold=True)
        self.mode_hint.pack(fill="x")
        head = frame(p)
        head.pack(fill="x", pady=(8, 0))
        self.plan_value = label(head, size=15, color=ACCENT, bold=True)
        self.plan_value.pack(side="left")
        button(head, "各段階を 2 更新に設定", self.short_plan, "ghost").pack(side="right")
        self.workload = label(head, size=9, color=MUTED)
        self.workload.pack(side="left", padx=(13, 0))
        steps_area = frame(page)
        steps_area.pack(fill="x")
        p = panel(steps_area, "固定する Embedding", "各フォルダに対応する登録名を使います。空の辞書や未登録の名前では開始できません。")
        self.source_panel = p.master
        self.source_entry = pick_row(p, "学習済みの辞書", self.vars["lora_table"])
        self.source_hint = label(p, color=TEAL, bold=True)
        self.source_hint.pack(fill="x", pady=(6, 0))

        p = panel(steps_area, "Embedding    /    キーワードごとに学習")
        self.embedding_panel = p.master
        row = frame(p)
        row.pack(fill="x", pady=(8, 0))
        for title, steps, save in (("確認  ·  2", 2, 1), ("試作  ·  1,000", 1000, 200),
                                    ("標準  ·  5,000", 5000, 500), ("長時間  ·  20,000", 20000, 1000)):
            button(row, title, lambda n=steps, s=save:
                   self.set_values(dict(steps=n, save_every=s))).pack(side="left", padx=(0, 5))
        button(row, "手動入力", self.choose_steps, "ghost").pack(side="left")
        self.fields(p, ["steps", "lr", ("schedule", "学習率の変化", ("wsd", "constant")), "save_every"])
        self.fields(p, ["max_grad", "init_std"])

        p = panel(steps_area, "LoRA    /    Embedding 固定  ×  1.0",
                  "Qwen の出力の先頭に毎回 K 本を追加。複数の登録名をまとめて 1 つの LoRA に学習します。",
                  advice=lambda: show_tips(self, "lora"))
        self.lora_panel = p.master
        row = frame(p)
        row.pack(fill="x", pady=(10, 0))
        label(row, "トリガーワード", bold=True).pack(side="left", padx=(0, 12))
        selector(row, self.vars["lora_trigger"], list(TRIGGERS.items())).pack(side="left", fill="x", expand=True)
        label(p, "LoRA 段階だけ、前処理後の文頭に辞書の名前を追加します。トリガーはドロップされません。",
              9, MUTED, justify="left", wraplength=610).pack(fill="x", pady=(6, 0))
        self.lora_caption_btn = button(p, "トリガー入りの学習文を確認", self.preview_captions, "ghost")
        self.lora_caption_btn.pack(anchor="w", pady=(3, 0))
        row = frame(p)
        row.pack(fill="x", pady=(6, 0))
        label(row, "対象層", color=MUTED, bold=True).pack(side="left", padx=(0, 12))
        selector(row, self.vars["lora_target"], [("attention", "Attention  ·  Q K V O"),
                 ("all", "Attention ＋ FFN")]).pack(side="left", fill="x", expand=True)
        self.fields(p, ["lora_steps", "lora_lr", "lora_rank", "lora_alpha"])
        self.fields(p, [("lora_optimizer", "Optimizer", ("AdamW", "AdamW8bit")),
                        ("lora_schedule", "学習率の変化", ("constant", "wsd")), "lora_save_every"])
        self.fields(p, ["lora_weight_decay", "lora_max_grad"])
        label(p, "Rank は 1〜128。Alpha / Rank が差分の倍率です。AdamW8bit には bitsandbytes が必要です。",
              9, MUTED).pack(fill="x", pady=(9, 0))

        p = panel(page, "共通設定", "各更新で全キーワードから 1 枚ずつ使います。同時処理枚数は同じサイズでまとめる上限です。")
        self.fields(p, [("resolution", "解像度の目安", (512, 768, 1024)), "batch", "seed"])
        label(p, "wsd は最後の 10% で減衰。勾配上限 0 は制限なし。保存間隔 0 は最終版のみです。",
              9, MUTED).pack(fill="x", pady=(9, 0))
        p = panel(page, "プレビュー", "間隔 0 は手動のみ。対象が空欄なら先頭、* なら全件を同じシードで生成します。")
        self.fields(p, ["preview_every", ("preview_artist", "キーワード", None), "preview_steps", "preview_cfg", "preview_shift"])
        self.fields(p, [("preview_prompt", "プロンプト", None)])
        self.fields(p, [("negative_prompt", "ネガティブ", None)])
        p = panel(page, "詳細設定", "各段階で使う MOSS の時刻分布を調整します。")
        self.fields(p, ["logit_mean", "logit_std"])

    def model_view(self, page):
        p = panel(page, "MOSS-Image", "Kromoss は v3（OPD-priming）の BF16 版です。別の互換 DiT は手動設定で指定できます。")
        selector(p, self.model_preset, MODEL_CHOICES, self.choose_model).pack(fill="x", pady=(7, 5))
        self.dit_field = pick_row(p, "DiT", self.vars["dit"])
        for key, title in (("te", "Qwen3.5"), ("vae", "FLUX.2 VAE"),
                           ("tokenizer", "Tokenizer"), ("backend", "sd-scripts")):
            pick_row(p, title, self.vars[key], key in ("tokenizer", "backend"))
        row = frame(p)
        row.pack(fill="x", pady=(14,0))
        button(row, "パスを初期値に戻す", self.reset_paths).pack(side="right")
        label(row, "DiT 本体と Qwen は両段階で固定します。", 9, TEAL).pack(side="left")
        p = panel(page, "GPU とキャッシュ", "GPU 番号は 0 から始まります。画像と説明文のキャッシュは学習間で再利用します。")
        self.fields(p, ["gpu"])
        tk.Checkbutton(p, text="勾配チェックポイントを使う（再計算で VRAM を節約）",
                       variable=self.vars["gradient_checkpointing"], bg=CARD, fg=INK,
                       activebackground=CARD, anchor="w").pack(fill="x", pady=(10, 0))
        pick_row(p, "キャッシュ", self.vars["cache"], True)

    def reset_paths(self):
        d = defaults()
        self.set_values({k: d[k] for k in ("dit","te","vae","backend","tokenizer")})

    def live_view(self, page):
        p = panel(page)
        label(p, textvariable=self.phase_title, size=12, color=ACCENT, bold=True).pack(fill="x")
        label(p, textvariable=self.progress_text, color=MUTED).pack(fill="x", pady=(6, 8))
        self.bar = ttk.Progressbar(p, maximum=1.0, value=0.0)
        self.bar.pack(fill="x")
        row = frame(p)
        row.pack(fill="x", pady=(12, 10))
        self.numbers = {}
        for i, key in enumerate(("更新", "Loss", "画像 / 秒", "残り目安", "最大 VRAM")):
            chunk = frame(row)
            row.columnconfigure(i, weight=1, uniform="stats")
            chunk.grid(row=0, column=i, sticky="ew")
            label(chunk, key, 9, MUTED).pack(anchor="w")
            self.numbers[key] = label(chunk, "—", 12, bold=True)
            self.numbers[key].pack(anchor="w")
        row = frame(p)
        row.pack(fill="x")
        self.controls = {}
        for cmd, title in (("pause", "一時停止"), ("save", "今の重みを保存"), ("preview", "プレビューを生成"),
                           ("stop", "保存して終了")):
            self.controls[cmd] = button(row, title, lambda k=cmd: self.control(k),
                                        "alert" if cmd == "stop" else "normal")
            self.controls[cmd].pack(side="left", padx=(0, 6))
        self.details = tk.StringVar(value="プレビューの生成後、画像を開けます。")
        p = panel(page)
        row = frame(p)
        row.pack(fill="x")
        self.thumb = tk.Label(row, bg=BG, fg=MUTED, text="生成待ち", cursor="hand2")
        self.thumb.pack(side="right", padx=(14, 0), ipadx=0, ipady=0)
        self.blank_image = tk.PhotoImage(width=172, height=172)
        self.thumb.configure(image=self.blank_image, compound="center")
        self.thumb.bind("<Button-1>", lambda e: os.startfile(str(self.preview_path)) if self.preview_path else None)
        self.chart = LossChart(row)
        self.chart.pack(side="left", fill="both", expand=True)
        label(p, textvariable=self.details, size=9, color=MUTED).pack(fill="x", pady=(6, 0))
        p = panel(page, "ログ")
        self.console = tk.Text(p, height=8, wrap="word", relief="flat", state="disabled", padx=10, pady=8,
                               font=(FONT, 10), bg=NAV, fg="#E1E8FF", selectbackground=ACCENT)
        self.console.pack(fill="x", pady=(8, 0))
        row = frame(p)
        row.pack(fill="x", pady=(9, 0))
        button(row, "ログをコピー", self.copy_log).pack(side="left")
        button(row, "保存した重みを確認   →", self.last_result).pack(side="right")

    def table_view(self, page):
        p = panel(page, "ComfyUI に渡す辞書", "学習した .safetensors を選びます。再開専用の state.safetensors は使用できません。")
        self.file_summary = tk.StringVar(value="辞書を選択してください。")
        pick_row(p, "Embedding 辞書", self.add, on_change=self.inspect)
        row = frame(p)
        row.pack(fill="x", pady=(9, 0))
        button(row, "読み取る", self.inspect).pack(side="left")
        label(row, "名前を検索", color=MUTED).pack(side="left", padx=(18, 5))
        entry(row, self.filter, 15).pack(side="left", fill="x", expand=True, ipady=5)
        button(row, "名前をコピー", self.copy_artist).pack(side="right", padx=(8, 0))
        self.vocab = table(p, [("登録名", 300), ("画像枚数", 100)], 5)
        self.vocab.bind("<Double-1>", lambda e: self.copy_artist())
        self.filter.trace_add("write", lambda *_: self.filter_artists())
        self.add.trace_add("write", self.invalidate_file)
        label(p, textvariable=self.file_summary, color=MUTED).pack(fill="x", pady=(7, 9))
        row = frame(p)
        row.pack(fill="x")
        self.export_btn = button(row, "辞書を書き出す…", lambda: self.publish(False), "primary")
        self.export_btn.pack(side="left")
        self.use_btn = button(row, "この辞書を固定して LoRA 学習へ   →", self.use_table, "ghost")
        self.use_btn.pack(side="left", padx=8)
        p = panel(page, "Embedding ＋ LoRA", "上の辞書と LoRA の対応を SHA-256 で確認してから書き出します。既存ファイルは上書きしません。")
        pick_row(p, "生成用 LoRA", self.lora_file)
        row = frame(p)
        row.pack(fill="x", pady=(9, 0))
        self.pair_btn = button(row, "2 ファイルを ComfyUI に書き出す…", self.publish_pair, "primary")
        self.pair_btn.pack(side="left")
        button(row, "ペアでの生成手順", lambda: self.help_window("workflows/README.md"),
               "ghost").pack(side="left", padx=6)
        p = panel(page, "既存の辞書と結合", "同じベクトル数の辞書を新しいファイルに結合します。元のモデルと各辞書の利用条件を確認してください。")
        pick_row(p, "既存の辞書", self.base)
        self.replace = tk.BooleanVar(value=False)
        row = frame(p)
        row.pack(fill="x", pady=(10, 0))
        tk.Checkbutton(row, text="同じキーワードは新しい方を採用", variable=self.replace, bg=CARD,
                       fg=INK, activebackground=CARD).pack(side="left")
        self.merge_btn = button(row, "結合して書き出す…", lambda: self.publish(True))
        self.merge_btn.pack(side="right")
        p = panel(page, "ComfyUI で使う", "初回は専用ノードを追加して ComfyUI を再起動します。学習したモデルに合わせた JSON を開いてください。")
        row = frame(p)
        row.pack(fill="x", pady=(8, 0))
        button(row, "専用ノードを追加…", self.install_node).pack(side="left")
        button(row, "ワークフローを開く", lambda: open_folder(HOME / "workflows")).pack(side="left", padx=7)
        button(row, "導入ガイド", lambda: self.help_window("comfyui/moss_loom/README.md"),
               "ghost").pack(side="left")

    def install_node(self):
        selected = filedialog.askdirectory(parent=self, title="ComfyUI の本体フォルダを選択",
                                            initialdir=str(COMFY if COMFY.is_dir() else HOME), mustexist=True)
        if not selected:
            return
        root = Path(selected)
        nodes = root / "custom_nodes"
        dest = nodes / "moss_loom"
        if not nodes.is_dir() or not (root / "models").is_dir():
            return self.error("custom_nodes と models のある ComfyUI フォルダを選択してください。")
        if os.path.lexists(dest):
            return messagebox.showinfo("専用ノード", f"同名のフォルダがあるため変更しません。\n{dest}", parent=self)
        if not messagebox.askokcancel("専用ノードを追加",
                f"同梱の Python ファイル 2 点、入力補完用の JavaScript と説明書を新規配置します。\n{dest}\n\nComfyUI は自動で再起動しません。", parent=self):
            return
        try:
            source = HOME / "comfyui" / "moss_loom"
            files = [(name, (source / name).read_bytes()) for name in
                     ("README.md", "prefix.py", "web/keywords.js", "__init__.py")]
            dest.mkdir(exist_ok=False)
            (dest / "web").mkdir()
            for name, data in files:
                with (dest / name).open("xb") as f:
                    f.write(data)
            self.export_dir = root / "models" / "embeddings"
            messagebox.showinfo("専用ノード", f"配置しました。ComfyUI を再起動してください。\n{dest}", parent=self)
        except OSError as e:
            self.error(e)

    def set_values(self, config):
        for k, val in config.items():
            if k in self.vars:
                self.vars[k].set(display_value(val) if type(val) is float else val)

    def values(self):
        return parse({k: v.get() for k, v in self.vars.items()})

    def save_settings(self):
        try:
            c = self.values()
            path = filedialog.asksaveasfilename(parent=self, title="設定を保存", filetypes=JSON,
                                                defaultextension=".json", initialfile=c["name"] + ".json")
            if path:
                save_json(path, c)
        except Exception as e:
            self.error(e)

    def load_settings(self):
        if self.busy:
            return self.show(3)
        path = filedialog.askopenfilename(parent=self, title="設定を読み込む", filetypes=JSON)
        if path:
            try:
                self.set_values(read_config(path))
                self.show(0)
            except Exception as e:
                self.error(e)

    def invalidate(self, *_):
        self.rows = []
        self.refresh_plan()
        self.summary.set("「一覧を更新」で件数を確認できます。")
        self.artists.delete(*self.artists.get_children())

    def invalidate_file(self, *_):
        self.table_info = None
        self.vocab.delete(*self.vocab.get_children())
        self.file_summary.set("辞書を選択してください。")

    def inspect(self):
        try:
            if not self.add.get().strip():
                raise ValueError("学習済みの .safetensors を選択してください。")
            self.table_info = inspect_table(Path(self.add.get()))
            self.filter.set("")
            k = self.table_info["vectors"]
            meta = self.table_info["metadata"]
            model = model_title(meta.get("model_variant"), meta.get("base_model", ""))
            self.file_summary.set(f"{len(self.table_info['artists']):,} 件    /    {k} × 4,096 次元    /    {model}    /    辞書 SHA-256 一致")
            return True
        except Exception as e:
            self.invalidate_file()
            self.error(e)
            return False

    def filter_artists(self):
        self.vocab.delete(*self.vocab.get_children())
        if self.table_info:
            needle = name_key(self.filter.get())
            for name in self.table_info["artists"]:
                if needle in name_key(name):
                    self.vocab.insert("", "end", values=(name, self.table_info["counts"][name]))

    def copy_artist(self):
        sel = self.vocab.selection()
        if sel:
            text = self.vocab.item(sel[0], "values")[0]
            self.clipboard_clear()
            self.clipboard_append(text)
            self.file_summary.set(f"{text} をコピーしました。Apply Prefix の keywords 欄に貼り付けてください。")

    def copy_log(self):
        self.clipboard_clear()
        self.clipboard_append(self.console.get("1.0", "end-1c"))

    def last_result(self):
        if self.last_table:
            self.add.set(str(self.last_table))
            self.lora_file.set(str(self.last_lora or ""))
            self.show(4)
            self.inspect()
        else:
            messagebox.showinfo("Embedding 辞書", "初回の重み保存後に利用できます。")

    def use_table(self):
        if self.busy or not self.inspect():
            return
        self.set_values(dict(mode="lora", lora_table=self.add.get()))
        self.show(1)
        self.source_entry.xview_moveto(1)

    def publish_pair(self):
        if self.busy or not self.inspect():
            return
        source = Path(self.add.get())
        lora = Path(self.lora_file.get())
        if not lora.is_file():
            return self.error("生成用の LoRA（-lora-sXXXXXX.safetensors）を選択してください。")
        start = getattr(self, "export_dir", EMBEDDINGS).parent
        folder = filedialog.askdirectory(parent=self, title="ComfyUI の models フォルダを選択",
                                         initialdir=str(start if start.is_dir() else HOME), mustexist=True)
        if not folder:
            return
        models = Path(folder)
        if not messagebox.askokcancel("ペアを書き出す",
                f"次の場所に保存します。同じ内容のファイルは再利用します。\n\n"
                f"{models / 'embeddings' / source.name}\n{models / 'loras' / lora.name}", parent=self):
            return

        def work():
            try:
                table_path, lora_path = export_pair(source, lora, models)
                self.events.put(dict(event="pair_published", table=str(table_path), path=str(lora_path)))
            except Exception as exc:
                self.events.put(dict(event="error", text=str(exc)))
            finally:
                self.events.put(dict(event="exit", code=0))
        self.set_busy(True, "publish")
        self.stage.set("辞書と LoRA を照合中")
        threading.Thread(target=work, daemon=True).start()

    def publish(self, merge):
        if self.busy or not self.inspect():
            return
        source, base = Path(self.add.get()), Path(self.base.get())
        replace = bool(self.replace.get())
        if merge and not base.is_file():
            return self.error("結合元の .safetensors を選んでください。")
        title = "結合した辞書の保存先" if merge else "Embedding 辞書の保存先"
        target_dir = getattr(self, "export_dir", EMBEDDINGS)
        meta = self.table_info["metadata"]
        prefix = ("combined-" if merge else "") + meta.get("model_variant", "custom") + f"-k{self.table_info['vectors']}-"
        result = filedialog.asksaveasfilename(
            parent=self, title=title, filetypes=TENSORS, defaultextension=".safetensors",
            initialdir=str(target_dir if target_dir.is_dir() else HOME),
            initialfile=prefix + source.name)
        if not result:
            return
        if Path(result).exists():
            return self.error("既存のファイルを保護するため、新しい名前で保存してください。")
        if merge and replace and not messagebox.askyesno("同じキーワード", "結合先では重複するキーワードのベクトルを入れ替えます。続けますか？"):
            return
        def work():
            try:
                dst = (merge_tables(base, source, Path(result), replace) if merge
                       else export_table(source, Path(result)))
                self.events.put(dict(event="published", path=str(dst)))
            except Exception as exc:
                self.events.put(dict(event="error", text=str(exc)))
            finally:
                self.events.put(dict(event="exit", code=0))
        self.set_busy(True, "publish")
        self.stage.set("テーブルを保存中")
        threading.Thread(target=work, daemon=True).start()

    def log(self, msg):
        self.console.configure(state="normal")
        self.console.insert("end", str(msg).rstrip() + "\n")
        if int(self.console.index("end-1c").split(".")[0]) > 1200:
            self.console.delete("1.0", "100.0")
        self.console.see("end")
        self.console.configure(state="disabled")

    def error(self, message):
        messagebox.showerror("MOSS Loom", str(message), parent=self)

    def set_busy(self, value, mode=""):
        self.busy, self.mode = value, mode
        self.status_color()
        for tab in self.tabs[:3]:
            tab.configure(state="disabled" if value and mode == "train" else "normal",
                          disabledforeground="#969ABB")
        for b in (self.start_btn, self.resume_btn, self.check_btn, self.scan_btn, self.merge_btn,
                  self.caption_btn, self.caption_edit, self.lora_caption_btn,
                  self.export_btn, self.pair_btn, self.use_btn, self.load_btn):
            b.configure(state="disabled" if value else "normal")
        for b in self.controls.values():
            b.configure(state="disabled")
        self.controls["pause"].configure(text="一時停止")

    def resume(self):
        path = filedialog.askopenfilename(parent=self, title="state.safetensors または lora/lora_state.safetensors を選択",
                                          initialdir=str(self.run_dir or self.vars["output"].get()),
                                          filetypes=[("再開情報", "*state.safetensors"), *TENSORS])
        if path:
            try:
                path = resolve_resume(path)
                self.set_values(read_config(path.parent / "config.json", resume=True))
                self.start("train", path)
            except Exception as e:
                self.error(e)

    def start(self, mode, resume=None):
        if self.busy:
            return
        try:
            c = self.values()
            check_paths(c, mode != "scan")
            args = [sys.executable, "-B", "-X", "utf8", "-u", str(HOME / "trainer.py"), "--stdio-config"]
            if mode == "train":
                if Path(c["backend"]) != Path(defaults()["backend"]).resolve():
                    if not messagebox.askyesno("学習コードの確認", "次の場所にある Python コードを読み込みます。\n"
                                              + c["backend"] + "\n信頼するフォルダですか？"):
                        return
                    args.append("--accept-backend")
                if resume:
                    args.extend(["--resume", str(resume)])
                text = "前回の設定で再開" if resume else "新規学習"
                summary = []
                if c["mode"] == "lora":
                    info = inspect_table(Path(c["lora_table"]))
                    summary.append(f"固定辞書    {c['lora_table']}    ·    K={info['vectors']}")
                    if info["metadata"].get("model_variant", c["model_variant"]) != c["model_variant"]:
                        summary.append("注意    辞書の学習元と今回の DiT が異なります。")
                else:
                    summary.append(f"Embedding    {c['steps']:,} 更新    ·    K={c['vectors']}    ·    LR {c['lr']}")
                summary.append(caption_summary(c))
                if c["mode"] != "embedding":
                    summary.append(f"LoRA トリガー    {TRIGGERS[c['lora_trigger']]}")
                    if c["mode"] == "chain":
                        summary.append("最終辞書を自動で固定し、LoRA に進みます。")
                    summary.append(f"LoRA    {c['lora_steps']:,} 更新    ·    LR {display_value(c['lora_lr'])}    ·    "
                                   f"Rank {c['lora_rank']}    ·    Alpha {c['lora_alpha']:g}")
                    summary.append(f"{c['lora_target']}    ·    {c['lora_optimizer']}    ·    Embedding 固定 × 1.0")
                plan = "\n".join(summary)
                if not messagebox.askokcancel(text,
                        f"{c['dataset']}\n\n{model_title(c['model_variant'], c['dit'])}    /    {Path(c['dit']).name}\n"
                        f"{plan}\n{c['resolution']} px    ·    GPU {c['gpu']}\n"
                        f"保存先    {c['output']}\n\n新しい実行フォルダで開始します。"):
                    return
            else:
                args.append("--" + mode)
            save_json(LAST, c)
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.Popen(args, cwd=HOME, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", stdin=subprocess.PIPE,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            return self.error(e)
        self.set_busy(True, mode)
        self.stage.set("画像を確認中")
        self.finished = False
        if mode == "train":
            self.show(3)
            self.paused = self.stopping = False
            self.run_dir = self.last_table = self.last_lora = self.preview_path = None
            self.lora_file.set("")
            self.phase_title.set(MODES[c["mode"]])
            self.chart.reset()
            self.progress_text.set("画像とキャプションを読み込み中")
            self.bar["value"] = 0
            for stat in self.numbers.values():
                stat.configure(text="—")
            self.thumb.configure(image=self.blank_image, text="生成待ち")
            self.details.set("初回のキャッシュ作成には時間がかかります。")
            self.log(f"\n{time.strftime('%H:%M:%S')}    {c['name']}    {model_title(c['model_variant'], c['dit'])}    "
                     f"{MODES[c['mode']]}    GPU {c['gpu']}")
        def read():
            try:
                # Each worker receives its own immutable launch settings, even with two windows open.
                with proc.stdin:
                    proc.stdin.write(json.dumps(c, ensure_ascii=False))
                with proc.stdout:
                    for line in proc.stdout:
                        msg = dict(event="log", text=line)
                        if line.startswith(PREFIX):
                            try:
                                msg = json.loads(line[len(PREFIX):])
                            except ValueError:
                                pass
                        self.events.put(msg)
            finally:
                self.events.put(dict(event="exit", code=proc.wait()))
        threading.Thread(target=read, daemon=True).start()

    def control(self, command):
        if not self.busy or not self.run_dir or self.mode != "train" or self.stopping:
            return
        try:
            target = self.run_dir / "control" / command
            if command == "pause" and target.exists():
                target.unlink(missing_ok=True)
                self.controls["pause"].configure(text="一時停止")
                self.stage.set("再開中")
            else:
                target.touch()
                if command == "pause":
                    self.controls["pause"].configure(text="再開")
                    self.stage.set("一時停止の予約")
                elif command == "stop":
                    self.stopping = True
                    self.stage.set("終了処理中")
                    for b in self.controls.values():
                        b.configure(state="disabled")
                else:
                    self.log(("プレビュー" if command == "preview" else "保存") +
                             "を予約しました。次の更新後に実行します。")
        except OSError as e:
            self.error(e)

    def handle(self, msg):
        event = msg["event"]
        text = msg.get("text", "")
        if event == "log":
            self.log(text)
        elif event == "dataset":
            self.artists.delete(*self.artists.get_children())
            rows = self.rows = msg["artists"]
            self.refresh_plan()
            for item in rows:
                self.artists.insert("", "end", values=(item["name"], item["count"], item["missing"]))
            self.summary.set(f"{len(rows):,} 件    /    {sum(a['count'] for a in rows):,} 枚    /    "
                             f"説明なし {sum(a['missing'] for a in rows):,} 枚")
        elif event == "run":
            self.run_dir = Path(msg["path"])
            self.log(f"保存先    {self.run_dir}")
            self.stage.set("学習環境を準備中")
            for b in self.controls.values():
                b.configure(state="normal")
            if self.closing:
                self.control("stop")
        elif event == "phase":
            chained = self.vars["mode"].get() == "chain"
            if msg["phase"] == "lora":
                title = ("2 / 2    " if chained else "") + "LoRA    ·    Embedding 固定"
                self.last_table = Path(msg["table"])
                self.add.set(str(self.last_table))
            else:
                title = ("1 / 2    " if chained else "") + "Embedding"
            self.phase_title.set(f"{title}    /    K={msg['vectors']}")
            self.log(f"\n{title}    ·    {msg['total']:,} 更新")
            self.chart.reset()
            self.preview_path = None
            self.thumb.configure(image=self.blank_image, text="生成待ち")
            self.details.set("この段階で生成したプレビューを表示します。")
            self.progress_text.set(f"{title} を準備中")
            self.bar["value"] = 0
            for stat in self.numbers.values():
                stat.configure(text="—")
        elif event == "paused":
            self.paused = msg["paused"]
            self.stage.set("一時停止中" if self.paused else "再開中")
        elif event == "progress":
            if not self.stopping:
                self.stage.set(STAGES.get(msg["stage"], msg["stage"]))
            self.progress_text.set(f"{msg['current']:,} / {msg['total']:,}    {text}"[:95])
            self.bar["value"] = msg["current"] / max(1, msg["total"])
        elif event == "metric":
            if not self.stopping:
                self.stage.set("LoRA 学習中  ·  辞書固定" if msg["phase"] == "lora" else "Embedding 学習中")
            self.progress_text.set(f"{msg['step'] / msg['total']:.1%}     延べ {msg['images']:,} 枚    "
                                   f"学習率 {msg['lr']:.5g}    勾配ノルム {msg['grad']:.4g}")
            self.bar["value"] = msg["step"] / msg["total"]
            vals = (f"{msg['step']:,} / {msg['total']:,}", f"{msg['loss']:.5f}", f"{msg['speed']:.2f}",
                    duration(msg["eta"]), f"{msg['vram']:.1f} GiB")
            for label_widget, value in zip(self.numbers.values(), vals):
                label_widget.configure(text=value)
            self.chart.push(msg["step"], msg["loss"])
        elif event == "saved":
            self.last_table = Path(msg["path"])
            self.add.set(str(self.last_table))
            self.log(f"保存    {self.last_table.name}")
        elif event == "lora_saved":
            self.last_lora = Path(msg["path"])
            self.lora_file.set(str(self.last_lora))
            self.log(f"保存    lora/{self.last_lora.name}    ＋    {Path(msg['table']).name}")
        elif event == "preview":
            from PIL import Image, ImageTk
            self.preview_path = Path(msg["path"])
            with Image.open(self.preview_path) as p:
                p.thumbnail((172, 172), Image.Resampling.LANCZOS)
                self.image = ImageTk.PhotoImage(p.copy())
            self.thumb.configure(image=self.image, text="")
            self.details.set(f"{msg['name']}    {msg['step']:,} 更新    画像をクリックすると原寸で開きます。")
            self.log(f"生成    {self.preview_path.name}    {msg['name']}")
        elif event == "pair_published":
            self.stage.set("ペアの書き出し完了")
            messagebox.showinfo("書き出し完了", f"{msg['table']}\n{msg['path']}\n\n"
                                "ComfyUI の一覧を更新し、学習モデルに合う _LoRA.json で両方を指定してください。")
        elif event == "published":
            self.stage.set("書き出し完了")
            messagebox.showinfo("書き出し完了", f"{msg['path']}\n\nComfyUI の一覧を更新し、MOSS Loom · Apply Prefix の table 欄で選択してください。")
        elif event in ("done", "stopped", "error"):
            self.finished = True
            self.log(text)
            if event == "error":
                self.stage.set("エラー")
                self.error(text)
            elif self.mode in ("scan", "check"):
                self.stage.set("集計完了" if self.mode == "scan" else "設定を確認済み")
                self.show(1 if self.mode == "check" and self.vars["mode"].get() != "embedding" else 0)
            else:
                self.stage.set("完了" if event == "done" else "停止しました")
                self.progress_text.set(text)
                if event == "done":
                    self.bar["value"] = 1
        elif event == "exit":
            if self.mode != "publish" and not self.finished:
                self.stage.set("異常終了")
                self.show(3)
                self.error(f"処理が終了しました（コード {msg['code']}）。ログを確認してください。")
            self.set_busy(False)
            if self.closing:
                self.destroy()

    def drain(self):
        try:
            for _ in range(120):
                self.handle(self.events.get_nowait())
                if self.closing and not self.busy:
                    return
        except queue.Empty:
            pass
        except Exception:
            self.log(traceback.format_exc())
        self.after(110, self.drain)

    def close(self):
        if self.busy and self.mode == "train":
            if not self.closing and messagebox.askyesno("終了", "保存して終了しますか？ 最初の更新前は重みが保存されません。"):
                self.closing = True
                self.control("stop")
            return
        if self.busy:
            return messagebox.showinfo("処理中", "処理の終了後に閉じてください。")
        self.destroy()


if __name__ == "__main__":
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    Studio().mainloop()
