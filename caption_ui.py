"""Compare source captions with the actual per-visit Qwen inputs, without a model."""
from __future__ import annotations

from pathlib import Path
import queue
import random
import threading
import tkinter as tk
from tkinter import ttk

from captions import caption_for, cleaned_caption, split_tags, trigger_for
from dataset import scan
from lora_condition import match_condition
from settings import CAPTION_FIELDS, FIELDS, LIMITS, TRIGGERS, number
from training_tips import show_tips
from ui_widgets import (BG, CARD, INK, MUTED, LINE, ACCENT, TEAL, FONT,
                        frame, label, button, selector, advice_button)


def caption_controls(parent, variables):
    row = frame(parent)
    row.pack(fill="x", pady=(7, 0))
    for i, key in enumerate(CAPTION_FIELDS):
        row.columnconfigure(i, weight=1, uniform="options")
        low, high = LIMITS[key]
        pad = (0, 8 if i < len(CAPTION_FIELDS) - 1 else 0)
        label(row, FIELDS[key], 9, MUTED, True).grid(row=0, column=i, sticky="w", padx=pad)
        box = ttk.Spinbox(row, textvariable=variables[key], from_=low, to=high,
                          increment=1, width=5, font=(FONT, 11), justify="center")
        box.grid(row=1, column=i, sticky="ew", padx=pad, pady=(4, 0), ipady=4)
        box.bind("<MouseWheel>", lambda _event: "break")
    options = frame(parent)
    options.pack(fill="x", pady=(7, 0))
    bg = options.cget("bg")
    tk.Checkbutton(options, text="登録名と一致するタグをすべて削除",
                   variable=variables["remove_keyword_tags"], font=(FONT, 10, "bold"),
                   fg=INK, bg=bg, activeforeground=ACCENT, activebackground=bg,
                   selectcolor=CARD, cursor="hand2", highlightthickness=0).pack(side="left")
    label(options, "先頭の @、英字の大小、空白と _ の違いを無視", 9, MUTED,
          justify="left", wraplength=300).pack(side="left", padx=(8, 0))


def caption_summary(c):
    cleanup = "登録名を全削除   ·   " if c.get("remove_keyword_tags") else ""
    text = (f"Del {c['del_tokens']}   ·   {cleanup}Keep {c['keep_tokens']}   ·   "
            f"タグごと {c['tag_dropout']:g}%   ·   残り一括 {c['caption_dropout']:g}%")
    if 0 < c["tag_dropout"] < 100 and c["caption_dropout"] < 100:
        text += f"   ·   {c['tag_variants']} パターン"
    return text


def _read_dataset(config):
    rows = scan(config)
    names = list(dict.fromkeys(r["name"] for r in rows))
    keywords = names
    if config["mode"] == "lora":
        if not config["lora_table"]:
            raise ValueError("02 学習設定で、固定する辞書を選択してください。")
        keywords = match_condition(Path(config["lora_table"]), names)["keywords"]
    return rows, dict(zip(names, keywords))


def _thumbnails(rows, size):
    from PIL import Image, ImageOps

    result = []
    for row in rows:
        try:
            with Image.open(row["path"]) as image:
                image.thumbnail((size, size), Image.Resampling.LANCZOS)
                result.append(ImageOps.exif_transpose(image).convert("RGBA"))
        except (OSError, ValueError, Image.DecompressionBombError):
            result.append(None)
    return result


def _background(out, action, args):
    # The worker never holds a Tk variable, window or PhotoImage.
    try:
        out.put((action(*args), None))
    except Exception as exc:
        out.put((None, str(exc) or type(exc).__name__))


class SampleRow:
    def __init__(self, parent, index, size):
        card = self.card = frame(parent, CARD, highlightbackground=LINE, highlightthickness=1)
        card.grid(row=index, column=0, sticky="nsew", pady=(0, 7))
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, minsize=size + 20)
        self.photo = label(card, color=MUTED, size=9, justify="center")
        self.photo.configure(anchor="center")
        self.photo.grid(row=0, column=0, rowspan=2, padx=6, pady=5, sticky="nsew")
        self.titles, self.boxes = [], []
        for column, color in ((1, MUTED), (2, TEAL)):
            card.columnconfigure(column, weight=1, uniform="caption")
            heading = label(card, color=color, size=10, bold=True, width=1)
            heading.grid(row=0, column=column, sticky="ew", padx=8, pady=(6, 3))
            body = frame(card)
            body.grid(row=1, column=column, sticky="nsew", padx=(8, 7), pady=(0, 8))
            box = tk.Text(body, wrap="word", width=1, height=2, padx=7, pady=5,
                          font=(FONT, 10), fg=INK, relief="flat", highlightthickness=0,
                          bg="#F6F7FC" if column == 1 else "#EFF9F7", state="disabled")
            scroll = ttk.Scrollbar(body, orient="vertical", command=box.yview)
            box.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            box.pack(fill="both", expand=True)
            box.tag_configure("trigger", foreground=ACCENT, font=(FONT, 10, "bold"))
            self.titles.append(heading)
            self.boxes.append(box)

    def set_photo(self, image):
        from PIL import ImageTk

        self.image = ImageTk.PhotoImage(image, master=self.card) if image is not None else None
        self.photo.configure(image=self.image or "", text="" if self.image else "読込不可")

    def display(self, row, config, epoch, keyword):
        text = caption_for(config, row, epoch, keyword=keyword)
        trigger = trigger_for(config, keyword)
        src = "原文" if row["has_caption"] else "代替文"
        if config.get("remove_keyword_tags"):
            _, removed = cleaned_caption(config, row)
            src += f"  ·  登録名 {removed} 個削除"
        count = len(split_tags(text))
        self.titles[0].configure(
            text=f"{src}  ·  {len(split_tags(row['caption']))} タグ    {Path(row['path']).name}")
        self.titles[1].configure(
            text=f"学習文  ·  {count} タグ    {keyword or row['name']}" if text else "学習文  ·  空の文字列",
            fg=TEAL if text else "#B34D21")
        for box, value in zip(self.boxes, (row["caption"], text)):
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", value)
            box.configure(state="disabled")
            box.yview_moveto(0)
        if trigger:
            self.boxes[1].tag_add("trigger", "1.0", f"1.0+{len(trigger)}c")


class CaptionPreview(tk.Toplevel):
    """Three images per page. Edits remain local until the user applies them."""
    PAGE = 3

    def __init__(self, master, config, apply, *, prefer_lora=False):
        super().__init__(master)
        self.title("MOSS Loom    /    画像とキャプション")
        self.transient(master)
        self.configure(bg=BG)
        width = min(1210, self.winfo_screenwidth() - 50)
        height = min(902, self.winfo_screenheight() - 92)
        self.geometry(f"{width}x{height}")
        self.minsize(min(880, width), min(590, height))
        self.thumb_size = max(68, min(158, (height - 390) // self.PAGE))
        self.config_data, self.apply_settings = config, apply
        self.records, self.pool, self.rows = [], [], []
        self.start = 0
        self.loading = False
        self.pending = None
        self.signals = []
        self.vars = {k: tk.StringVar(self, value=config[k]) for k in (*CAPTION_FIELDS, "lora_trigger")}
        self.vars["remove_keyword_tags"] = tk.BooleanVar(self, value=config["remove_keyword_tags"])
        self.epoch = tk.StringVar(self, value="1")
        mode = config["mode"]
        lora = mode == "lora" or (mode == "chain" and prefer_lora)
        self.phase = tk.StringVar(self, value="lora" if lora else "embedding")
        self._layout(mode)
        for var in (*self.vars.values(), self.epoch, self.phase):
            self.signals.append((var, var.trace_add("write", self.refresh)))
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()
        self._submit(_read_dataset, (config,), self._loaded, "画像と説明文を読み込んでいます…")

    def _layout(self, mode):
        actions = frame(self, CARD)
        actions.pack(side="bottom", fill="x")
        self.apply_btn = button(actions, "設定を反映", self.accept, "primary")
        self.apply_btn.pack(side="right", padx=(5, 18), pady=10)
        button(actions, "キャンセル", self.destroy).pack(side="right")
        self.status = label(actions, size=10, color=TEAL, bold=True, justify="left", wraplength=570)
        self.status.pack(side="left", padx=18, fill="x", expand=True)
        body = frame(self)
        body.pack(fill="both", expand=True, padx=18, pady=(12, 0))
        title = frame(body)
        title.pack(fill="x")
        label(title, "画像とキャプション", 15, bold=True).pack(side="left")
        advice_button(title, lambda: show_tips(
            self, "lora" if self.phase.get() == "lora" else "captions"
        )).pack(side="left", padx=(10, 0))
        if mode == "chain":
            phase = selector(title, self.phase, [("embedding", "Embedding"), ("lora", "LoRA")])
            for col in range(2):
                phase.columnconfigure(col, minsize=134)
            phase.pack(side="right")
        else:
            label(title, "LoRA" if mode == "lora" else "Embedding", 11, ACCENT, True).pack(side="right")
        label(title, f"Seed {self.config_data['seed']}    ·    元ファイルは変更しません",
              size=9, color=MUTED).pack(side="left", padx=(12, 0), fill="x", expand=True)
        caption_controls(body, self.vars)
        if mode != "embedding":
            trigger = frame(body)
            trigger.pack(fill="x", pady=(7, 0))
            label(trigger, "LoRA のトリガー", bold=True).pack(side="left", padx=(0, 12))
            selector(trigger, self.vars["lora_trigger"], list(TRIGGERS.items())).pack(
                side="left", fill="x", expand=True)
        label(body, "Del → 登録名の削除 → Keep → ドロップの順で処理します。LoRA のトリガーは最後に追加します。",
              9, MUTED, justify="left", wraplength=830).pack(fill="x", pady=(5, 2))
        nav = frame(body)
        nav.pack(fill="x", pady=(4, 8))
        self.filter = ttk.Combobox(nav, state="disabled", width=17, font=(FONT, 10))
        self.filter.pack(side="left", ipady=4)
        self.filter.bind("<<ComboboxSelected>>", lambda _e: self._select())
        self.filter.bind("<MouseWheel>", lambda _e: "break")
        cycle = ttk.Spinbox(nav, textvariable=self.epoch, from_=1, to=2000000,
                            width=6, font=(FONT, 10), justify="center")
        cycle.pack(side="left", padx=(12, 2), ipady=4)
        cycle.bind("<MouseWheel>", lambda _e: "break")
        label(nav, "周目", color=MUTED).pack(side="left")
        self.next = button(nav, "次へ  →", lambda: self._page(self.start + self.PAGE))
        self.prev = button(nav, "←  前へ", lambda: self._page(self.start - self.PAGE))
        self.shuffle = button(nav, "シャッフル", self._shuffle)
        for b in (self.next, self.prev, self.shuffle):
            b.pack(side="right", padx=(6, 0))
        self.position = label(nav, color=INK, bold=True)
        self.position.pack(side="left", padx=(12, 0), fill="x", expand=True)
        cards = frame(body)
        cards.pack(fill="both", expand=True)
        cards.columnconfigure(0, weight=1)
        self.samples = []
        for i in range(self.PAGE):
            cards.rowconfigure(i, weight=1, uniform="sample")
            self.samples.append(SampleRow(cards, i, self.thumb_size))

    def _submit(self, action, args, done, message):
        self.loading = True
        self._navigation()
        self.status.configure(text=message, fg=MUTED)
        self.apply_btn.configure(state="disabled")
        result = queue.SimpleQueue()
        threading.Thread(target=_background, args=(result, action, args), daemon=True).start()

        def receive():
            self.pending = None
            try:
                value, error = result.get_nowait()
            except queue.Empty:
                self.pending = self.after(40, receive)
                return
            self.loading = False
            if error:
                self.status.configure(text=error, fg="#B34D21")
                return
            done(value)

        self.pending = self.after(40, receive)

    def _loaded(self, data):
        self.records, self.names = data
        self.filter.configure(values=["全キーワード", *self.names])
        self.filter.current(0)
        self._select()

    def _select(self):
        idx = self.filter.current()
        name = list(self.names)[idx - 1] if idx > 0 else None
        self.pool = [r for r in self.records if name is None or r["name"] == name]
        self._page(0)

    def _shuffle(self):
        random.SystemRandom().shuffle(self.pool)
        self._page(0)

    def _navigation(self):
        self.filter.configure(state="disabled" if self.loading else "readonly")
        for widget, enabled in ((self.prev, self.start > 0),
                                (self.next, self.start + self.PAGE < len(self.pool)),
                                (self.shuffle, len(self.pool) > 1)):
            widget.configure(state="normal" if enabled and not self.loading else "disabled")

    def _page(self, start):
        self.start = start
        self.rows = self.pool[start:start + self.PAGE]
        self.position.configure(text=f"{start+1} – {start+len(self.rows)}    /    {len(self.pool):,} 枚")
        for sample in self.samples:
            sample.card.grid_remove()
        self._submit(_thumbnails, (self.rows, self.thumb_size), self._show_page, "サムネイルを準備しています…")

    def _show_page(self, images):
        for sample, image in zip(self.samples, images):
            sample.set_photo(image)
            sample.card.grid()
        self._navigation()
        self.refresh()

    def _caption_options(self):
        values = {k: number(k, self.vars[k].get(), type(self.config_data[k])) for k in CAPTION_FIELDS}
        values["remove_keyword_tags"] = self.vars["remove_keyword_tags"].get()
        values["lora_trigger"] = self.vars["lora_trigger"].get()
        return values

    def refresh(self, *_):
        if self.loading or not self.rows:
            return
        try:
            c = dict(self.config_data, **self._caption_options())
            if not self.epoch.get().isdecimal() or not 1 <= int(self.epoch.get()) <= 2000000:
                raise ValueError("周目は 1 〜 2,000,000 の整数で指定してください。")
        except ValueError as exc:
            self.status.configure(text=str(exc), fg="#B34D21")
            self.apply_btn.configure(state="disabled")
            return
        self.apply_btn.configure(state="normal")
        lora = self.phase.get() == "lora"
        for row, sample in zip(self.rows, self.samples):
            keyword = self.names[row["name"]] if lora else None
            sample.display(row, c, int(self.epoch.get()) - 1, keyword)
        self.status.configure(text=caption_summary(c), fg=TEAL)

    def accept(self):
        self.apply_settings(self._caption_options())
        self.destroy()

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        for var, trace in self.signals:
            var.trace_remove("write", trace)
        self.signals.clear()
        super().destroy()
