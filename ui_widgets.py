"""Shared MOSS Loom controls and desktop palette."""
import tkinter as tk

BG, CARD, NAV, INK = "#F4F6FB", "#FFFFFF", "#191C38", "#192341"
MUTED, LINE, ACCENT = "#5F6D84", "#E2E6EF", "#5147DB"
LIGHT, TEAL, MINT = "#EFEEFF", "#007E76", "#80E3CF"
FONT = "Yu Gothic UI"


def frame(parent, color=None, **options):
    return tk.Frame(parent, bg=color or parent.cget("bg"), **options)


def label(parent, text="", size=10, color=INK, bold=False, **options):
    return tk.Label(parent, text=text, anchor="w", fg=color, bg=parent.cget("bg"),
                    font=(FONT, size, "bold" if bold else "normal"), **options)


def button(parent, text, command, kind="normal", **opts):
    fg, bg, hover = {"primary": (CARD, ACCENT, "#4236BC"), "normal": (INK, "#EDF0F7", "#E2E6F6"),
                     "alert": ("#A23F22", "#FFF0E6", "#FFDFCA"), "rail": ("#E4E7FC", "#282C50", "#363B68"),
                     "advice": (ACCENT, LIGHT, "#DFDCFF"),
                     "ghost": (ACCENT, CARD, LIGHT), "mint": (NAV, MINT, "#A0EFDF")}[kind]
    b = tk.Button(parent, text=text, font=(FONT, 10, "bold"), fg=fg, bg=bg,
                  activeforeground=fg, activebackground=hover, bd=0, relief="flat", overrelief="flat",
                  disabledforeground="#929DB5", highlightthickness=0, cursor="hand2",
                  padx=12, pady=7, command=command, **opts)
    b.bind("<Enter>", lambda e: b.configure(bg=hover) if b["state"] != "disabled" else None)
    b.bind("<Leave>", lambda e: b.configure(bg=bg))
    return b


def advice_button(parent, command):
    b = button(parent, "？ アドバイス", command, "advice")
    b.configure(padx=8, pady=2, highlightthickness=1,
                highlightbackground=LIGHT, highlightcolor=ACCENT)
    return b


def panel(parent, title="", hint="", *, advice=None):
    outer = frame(parent, CARD, highlightthickness=1, highlightbackground=LINE)
    outer.pack(fill="x", pady=(0, 12))
    body = frame(outer)
    body.pack(fill="x", padx=19, pady=(13, 16))
    if advice:
        heading = frame(body)
        heading.pack(fill="x")
        advice_button(heading, advice).pack(side="right")
        label(heading, title, 12, bold=True).pack(side="left")
    elif title:
        label(body, title, 12, bold=True).pack(fill="x")
    if hint:
        caption = label(body, hint, 10, MUTED, justify="left")
        caption.pack(fill="x", pady=(2, 4))
        body.bind("<Configure>", lambda e: caption.configure(wraplength=max(260, e.width-4)))
    return body


def selector(parent, var, choices, command=None):
    """Keep every shortcut in sync with manual edits and imported settings."""
    strip = frame(parent, "#EDEFF8")
    buttons = []
    def pick(value):
        if command is None:
            var.set(value)
        else:
            command(value)
    def refresh(*_):
        for key, widget in buttons:
            active = str(key) == var.get()
            widget.configure(fg=CARD if active else MUTED,
                             bg=ACCENT if active else "#EDEFF8",
                             activebackground="#4137BF" if active else "#DBDCFD",
                             activeforeground=CARD if active else ACCENT,
                             relief="flat")
    for j, (key, text) in enumerate(choices):
        strip.columnconfigure(j, weight=1, uniform="seg")
        b = tk.Button(strip, text=text, command=lambda k=key: pick(k), cursor="hand2",
                      bd=0, highlightthickness=0, font=(FONT, 10, "bold"), padx=5, pady=6, width=1)
        b.grid(row=0, column=j, sticky="ew", padx=2, pady=2)
        buttons.append((key,b))
    trace = var.trace_add("write", refresh)
    strip.bind("<Destroy>", lambda _e: var.trace_remove("write", trace))
    refresh()
    return strip


def entry(parent, var, width=16):
    return tk.Entry(parent, textvariable=var, font=(FONT, 11), bg="#FBFCFF", fg=INK, width=width,
                    relief="flat", highlightthickness=1, highlightbackground="#CCD4E3",
                    highlightcolor=ACCENT, insertbackground=ACCENT, selectbackground=ACCENT)
