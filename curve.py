"""Loss chart for MOSS Loom. Feed reset() and push(step, loss) on the Tk thread."""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import deque
import json
import math
from pathlib import Path
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, font, messagebox


WHITE, INK, MUTED, LINE = "#FFFFFF", "#192341", "#5F6D84", "#E2E6EF"
INDIGO, TEAL, RAW, TINT = "#5147DB", "#007E76", "#A9A9EA", "#EFEEFF"
UI = "Yu Gothic UI"
WINDOW = 20
RECENT = 240
MAX_STEP = 2_000_000


class _Live:
    """Keep exact recent samples plus the low and high of each older block."""

    def __init__(self):
        self.window = deque(maxlen=WINDOW)
        self.recent = deque(maxlen=RECENT)
        self.first = None
        self.blocks = []
        self.size = 1
        self.count = 0

    @staticmethod
    def _merge(a, b):
        return (a[0] if a[0][1] <= b[0][1] else b[0],
                a[1] if a[1][1] > b[1][1] else b[1])

    def add(self, step, loss):
        if self.recent and step <= self.recent[-1][0]:
            return
        self.window.append(loss)
        point = step, loss, math.fsum(self.window) / len(self.window)
        if not self.recent:
            self.first = point
        self.recent.append(point)
        if self.count % self.size:
            self.blocks[-1] = self._merge(self.blocks[-1], (point, point))
        else:
            if len(self.blocks) == 768:
                self.blocks = [self._merge(a, b) for a, b in
                               zip(self.blocks[::2], self.blocks[1::2])]
                self.size *= 2
            self.blocks.append((point, point))
        self.count += 1

    def points(self, recent):
        if recent or self.count <= RECENT:
            return list(self.recent)
        points = [self.first]
        for low, high in self.blocks:
            for point in sorted((low, high)):
                if point[0] > points[-1][0]:
                    points.append(point)
        if self.recent[-1][0] > points[-1][0]:
            points.append(self.recent[-1])
        return points


def _read_history(path, cancelled):
    # Compact arrays allow exact lookups even when zooming into a long run.
    steps, means = array("I"), array("d")
    window = deque(maxlen=WINDOW)
    with path.open("rb") as source:
        while line := source.readline(65536):
            if cancelled.is_set():
                return None
            if not line.strip():
                continue
            data = json.loads(line)
            step, loss = data["step"], float(data["loss"])
            if (type(step) is not int or not 0 <= step <= MAX_STEP
                    or (steps and step <= steps[-1]) or not math.isfinite(loss)):
                raise ValueError
            window.append(loss)
            steps.append(step)
            means.append(math.fsum(window) / len(window))
    if not steps:
        raise ValueError
    return steps, means


class LossChart(tk.Frame):
    """An optional user-selected reference stays pinned across live run resets."""

    def __init__(self, parent, **kwargs):
        kwargs.setdefault("bg", WHITE)
        super().__init__(parent, **kwargs)
        self._live = _Live()
        self._recent = False
        self._history = None
        self._loading = None
        self._pending = None
        self._pins = []
        self._pointer = None

        bar = tk.Frame(self, bg=WHITE)
        bar.pack(fill="x")
        tk.Label(bar, text="学習曲線", font=(UI, 11, "bold"), bg=WHITE,
                 fg=INK, padx=0).pack(side="left")
        style = dict(font=(UI, 9, "bold"), relief="flat", bd=0, cursor="hand2",
                     highlightthickness=0, padx=9, pady=4, activebackground=TINT,
                     activeforeground=INDIGO)
        self._compare = tk.Button(bar, text="＋ 比較", command=self._choose,
                                  bg="#E5F6F3", fg=TEAL, **style)
        self._compare.pack(side="right", padx=(10, 0))
        self._tabs = []
        for recent, title in ((True, "直近 240"), (False, "全期間")):
            button = tk.Button(bar, text=title, command=lambda r=recent: self._select(r),
                               **style)
            button.pack(side="right")
            self._tabs.append((button, recent))

        self._axis = font.Font(self, family="Segoe UI", size=9)
        self._label = font.Font(self, family=UI, size=9)
        self._canvas = tk.Canvas(self, bg=WHITE, bd=0, highlightthickness=0,
                                 width=1, height=211)
        self._canvas.pack(fill="both", expand=True, pady=(4, 0))
        self._canvas.bind("<Configure>", self._queue)
        self._canvas.bind("<Motion>", self._hover)
        self._canvas.bind("<Leave>", lambda _: self._hover(None))
        self._select(False)

    def destroy(self):
        if self._loading:
            self._loading.set()
        if self._pending:
            self.after_cancel(self._pending)
        super().destroy()

    def reset(self):
        self._live = _Live()
        self._pointer = None
        self._queue()

    def push(self, step, loss):
        if math.isfinite(loss):
            self._live.add(step, loss)
            self._queue()

    def _select(self, recent):
        self._recent = recent
        for button, value in self._tabs:
            button.configure(bg=TINT if value == recent else "#F6F7FB",
                             fg=INDIGO if value == recent else MUTED)
        self._queue()

    def _queue(self, event=None):
        if self._pending is None:
            self._pending = self.after(35, self._draw)

    def _choose(self):
        if self._loading or self._history:
            if self._loading:
                self._loading.set()
            self._loading = self._history = None
            self._compare.configure(text="＋ 比較")
            self._queue()
            return
        name = filedialog.askopenfilename(
            parent=self, title="比較する学習の metrics.jsonl を選択",
            filetypes=[("学習ログ", "*.jsonl")])
        if not name:
            return
        self._loading = cancel = Event()
        self._compare.configure(text="読込中 ×")
        path = Path(name)

        def read():
            try:
                result = _read_history(path, cancel)
            except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                result = None
            if not cancel.is_set():
                try:
                    self.after(0, self._loaded, cancel, path, result)
                except (tk.TclError, RuntimeError):
                    pass  # The window was closed during the file read.

        Thread(target=read, daemon=True, name="loom-metrics").start()

    def _loaded(self, cancel, path, result):
        if cancel.is_set():
            return
        self._loading = None
        if not result:
            self._compare.configure(text="＋ 比較")
            messagebox.showwarning("比較データ", f"{path.name} を読み込めません。\n"
                                   "更新番号と損失を記録した metrics.jsonl を選んでください。",
                                   parent=self)
            return
        self._history = (*result, path.parent.name if path.name == "metrics.jsonl" else path.stem)
        self._compare.configure(text="比較を解除")
        self._queue()

    def _reference(self, live):
        if not self._history:
            return []
        steps, means, _ = self._history
        start, stop = 0, len(steps)
        if self._recent:
            if live:
                start = bisect_left(steps, live[0][0])
                stop = bisect_right(steps, live[-1][0])
            else:
                start = max(0, stop - RECENT)
        stride = max(1, math.ceil((stop - start) / 1200))
        indices = list(range(start, stop, stride))
        if indices and indices[-1] != stop - 1:
            indices.append(stop - 1)
        return [(steps[i], means[i]) for i in indices]

    def _draw(self):
        self._pending = None
        c = self._canvas
        c.delete("all")
        self._pins = []
        w, h = c.winfo_width(), c.winfo_height()
        if w < 180 or h < 100:
            return
        live = self._live.points(self._recent)
        history = self._reference(live)
        if not live and not history:
            x, y = w / 2, h / 2 - 26
            c.create_oval(x-16, y-16, x+16, y+16, fill=TINT, outline="")
            c.create_oval(x-8, y-8, x+8, y+8, width=2, outline=INDIGO)
            c.create_line(x, y-4, x, y, x+4, y+2, width=2, fill=INDIGO, capstyle="round")
            c.create_text(x, y+37, text="学習データを待っています", fill=INK, font=(UI, 10, "bold"))
            c.create_text(x, y+61, text="最初の更新後に Loss と移動平均を表示します",
                          fill=MUTED, font=self._label)
            return

        legend = []
        if live:
            legend.extend([(RAW, "Loss"), (INDIGO, f"{WINDOW} 回移動平均")])
        if self._history:
            prefix = "比較  " if live else f"比較・{WINDOW} 回移動平均  "
            legend.append((TEAL, prefix + self._history[2] if history else "比較データは範囲外"))
        x = 2
        for color, title in legend:
            c.create_line(x, 14, x+17, 14, fill=color, width=3, dash=(5, 3) if color == TEAL else ())
            while len(title) > 2 and self._label.measure(title) > w-x-26:
                title = title[:-2] + "…"
            c.create_text(x+23, 14, text=title, fill=TEAL if color == TEAL else MUTED,
                          font=self._label, anchor="w")
            x += 41 + self._label.measure(title)

        steps = [p[0] for p in live] + [p[0] for p in history]
        values = [v for _, raw, avg in live for v in (raw, avg)] + [v for _, v in history]
        start, end = min(steps), max(steps)
        lo, hi = min(values), max(values)
        pad = max((hi - lo) * 0.09, abs(hi) * 0.002) or 0.01
        lo, hi = (max(0, lo-pad) if lo >= 0 else lo-pad), hi+pad
        labels = [f"{lo + (hi-lo) * (i/3):.4g}" for i in (3, 2, 1, 0)]
        left = max(max(map(self._axis.measure, labels)) + 10, self._axis.measure(f"{start:,}") / 2 + 2)
        right = w - self._axis.measure(f"{end:,}") / 2 - self._label.measure("更新") - 12
        top, bottom = 43, h-30
        self._bounds = left, top, right, bottom

        def px(step):
            return left + (right-left) * ((step-start) / (end-start) if end > start else 0.5)

        def py(value):
            return top + (bottom-top) * ((hi-value) / (hi-lo))

        for i, label in enumerate(labels):
            y = top + (bottom-top) * i / 3
            c.create_line(left, y, right, y, fill=LINE)
            c.create_text(left-9, y, text=label, font=self._axis, fill=MUTED, anchor="e")
        ticks = min(end-start, 6, max(1, int((right-left) / (self._axis.measure(f"{end:,}") + 32))))
        for i in range(ticks + 1):
            step = start + round((end-start) * i / max(1, ticks))
            c.create_text(px(step), bottom+16, text=f"{step:,}", font=self._axis, fill=MUTED)
        c.create_text(w-1, bottom+16, text="更新", font=self._label, fill=MUTED, anchor="e")

        def draw_line(points, color, width):
            if len(points) > 1:
                c.create_line(points, fill=color, width=width, joinstyle="round",
                              dash=(5, 3) if color == TEAL else ())
            if points:
                x, y = points[-1]
                c.create_oval(x-3, y-3, x+3, y+3, fill=color, outline=WHITE)

        draw_line([(px(s), py(v)) for s, v, _ in live], RAW, 1)
        draw_line([(px(s), py(v)) for s, v in history], TEAL, 2)
        draw_line([(px(s), py(v)) for s, _, v in live], INDIGO, 2)
        self._pins = [(px(s), py(avg), s, raw, avg) for s, raw, avg in live]
        self._pins.extend((px(s), py(avg), s, None, avg) for s, avg in history
                          if not live or s < live[0][0] or s > live[-1][0])
        self._hover(self._pointer)

    def _hover(self, event):
        self._pointer = event
        c = self._canvas
        c.delete("cursor")
        if not self._pins or event is None:
            return
        left, top, right, bottom = self._bounds
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return
        x, y, step, raw, avg = min(self._pins, key=lambda p: abs(p[0]-event.x))
        lines = [f"{step:,} 更新"]
        if raw is not None:
            lines.extend((f"Loss   {raw:.5g}", f"平均   {avg:.5g}"))
        if self._history:
            steps, means, _ = self._history
            i = bisect_left(steps, step)
            if i < len(steps) and steps[i] == step:
                lines.append(f"比較   {means[i]:.5g}")
        c.create_line(x, top, x, bottom, fill=MUTED, dash=(2, 3), tags="cursor")
        c.create_oval(x-4, y-4, x+4, y+4, fill=INDIGO if raw is not None else TEAL,
                      width=2, outline=WHITE, tags="cursor")
        west = x > (left+right) / 2
        text = c.create_text(left+14 if west else right-14, top+10, text="\n".join(lines),
                             anchor="nw" if west else "ne", font=self._label,
                             fill=WHITE, tags="cursor")
        a, b, d, e = c.bbox(text)
        rect = c.create_rectangle(a-9, b-6, d+9, e+6, fill=INK, outline="", tags="cursor")
        c.tag_lower(rect, text)
