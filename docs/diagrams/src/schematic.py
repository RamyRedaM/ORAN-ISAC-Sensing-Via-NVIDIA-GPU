"""Small drawing kit for engineering schematics: boxes, orthogonally routed links with
link / interface / protocol labels, RU antenna faces, beam lobes and parameter tables.

Colours and type follow GitHub's Primer design system, in a light and a dark variant,
so each figure matches the page around it. ``use("light")`` or ``use("dark")`` selects the
palette; diagrams.py renders both and the Markdown picks one with
``<picture><source media="(prefers-color-scheme: dark)">``.
Coordinates are in pixels of a canvas whose origin is top-left.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Rectangle, Wedge  # noqa: E402

# GitHub's font stack is -apple-system, "Segoe UI", "Noto Sans", Helvetica, Arial;
# Liberation Sans is metrically identical to Arial, the stack's portable fallback.
FONT = ["Liberation Sans", "DejaVu Sans"]
plt.rcParams["font.family"] = FONT

# Primer functional colours (light / dark)
PALETTES = {
    "light": dict(
        bg="#ffffff", fg="#1f2328", muted="#59636e", border="#d0d7de", subtle="#f6f8fa",
        accent="#0969da", title="#1f2328",
        styles={  # fill, edge, text, dashed
            "ran": ("#ddf4ff", "#0969da", "#1f2328", False),
            "gpu": ("#dafbe1", "#1a7f37", "#1f2328", False),
            "core": ("#fbefff", "#8250df", "#1f2328", False),
            "ext": ("#f6f8fa", "#59636e", "#1f2328", False),
            "tim": ("#fff1e5", "#bc4c00", "#1f2328", False),
            "opt": ("#ddf4ff", "#0969da", "#1f2328", True),
            "oos": ("#f6f8fa", "#8c959f", "#59636e", True),
            "nv": ("#ffffff", "#76b900", "#1f2328", True),
            "plain": ("#ffffff", "#0969da", "#1f2328", False),
        },
        wire={"data": "#1f2328", "ctrl": "#8250df", "sync": "#9a6700", "air": "#bc4c00", "opt": "#8c959f",
              "gpu": "#1a7f37"},
        tx="#fb8f44", rx="#afb8c1", face="#0969da", face_edge="#0550ae", group_fill="#fbfcfd",
        group_edge="#d0d7de", group_text="#59636e", table_head="#f6f8fa", table_alt="#f6f8fa", table_row="#ffffff",
    ),
    "dark": dict(
        bg="#0d1117", fg="#e6edf3", muted="#9198a1", border="#3d444d", subtle="#151b23",
        accent="#4493f8", title="#f0f6fc",
        styles={
            "ran": ("#0f2340", "#4493f8", "#e6edf3", False),
            "gpu": ("#0f2a1b", "#3fb950", "#e6edf3", False),
            "core": ("#231a3a", "#ab7df8", "#e6edf3", False),
            "ext": ("#151b23", "#9198a1", "#e6edf3", False),
            "tim": ("#2d1b0e", "#db6d28", "#e6edf3", False),
            "opt": ("#0f2340", "#4493f8", "#e6edf3", True),
            "oos": ("#151b23", "#656c76", "#9198a1", True),
            "nv": ("#0d1117", "#76b900", "#e6edf3", True),
            "plain": ("#0d1117", "#4493f8", "#e6edf3", False),
        },
        wire={"data": "#e6edf3", "ctrl": "#ab7df8", "sync": "#d29922", "air": "#db6d28", "opt": "#656c76",
              "gpu": "#3fb950"},
        tx="#db6d28", rx="#656c76", face="#4493f8", face_edge="#1f6feb", group_fill="#10151c",
        group_edge="#3d444d", group_text="#9198a1", table_head="#151b23", table_alt="#151b23", table_row="#0d1117",
    ),
}
P = dict(PALETTES["light"])


def use(theme: str):
    P.clear()
    P.update(PALETTES[theme])


class Canvas:
    def __init__(self, w: int, h: int, title: str | None = None, subtitle: str | None = None):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        self.fig.patch.set_facecolor(P["bg"])
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_facecolor(P["bg"])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.boxes = {}
        if title:   # GitHub-style h1: bold, default foreground, hairline rule underneath
            self.ax.text(40, 44, title, fontsize=27, color=P["title"], va="center", ha="left", weight="bold")
            self.ax.plot([40, w - 40], [70, 70], color=P["border"], lw=1.2, zorder=1)
        if subtitle:
            self.ax.text(40, 92, subtitle, fontsize=13.5, color=P["muted"], va="center", ha="left")

    # ------------------------------------------------------------------ boxes
    def box(self, key, x, y, w, h, text, style="ran", fs=15, sub=None, sub_fs=11.5, label=None,
            label_pos="top", radius=6, lw=1.6):
        fc, ec, tc, dashed = P["styles"][style]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=fc, ec=ec,
                                         lw=lw, ls=(0, (5, 3)) if dashed else "-", zorder=3))
        if sub:
            self.ax.text(x + w / 2, y + h / 2 - 2, text, fontsize=fs, color=tc, ha="center", va="bottom", zorder=4,
                         linespacing=1.1, weight="bold")
            self.ax.text(x + w / 2, y + h / 2 + 4, sub, fontsize=sub_fs, color=tc if style != "oos" else P["muted"],
                         ha="center", va="top", zorder=4, linespacing=1.15)
        else:
            self.ax.text(x + w / 2, y + h / 2, text, fontsize=fs, color=tc, ha="center", va="center", zorder=4,
                         linespacing=1.15)
        if label:
            ly = y - 10 if label_pos == "top" else y + h + 10
            self.ax.text(x + w / 2, ly, label, fontsize=14, color=P["fg"], ha="center",
                         va="bottom" if label_pos == "top" else "top", zorder=4, weight="bold")
        self.boxes[key] = (x, y, w, h)
        return (x, y, w, h)

    def group(self, x, y, w, h, label, style="ext"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=P["group_fill"],
                                         ec=P["group_edge"], lw=1.2, ls=(0, (6, 4)), zorder=1))
        self.ax.text(x + 12, y + 16, label, fontsize=12.5, color=P["group_text"], ha="left", va="center", zorder=2,
                     style="italic")

    def port(self, key, side, frac=0.5, off=0):
        x, y, w, h = self.boxes[key]
        return {"l": (x - off, y + frac * h), "r": (x + w + off, y + frac * h),
                "t": (x + frac * w, y - off), "b": (x + frac * w, y + h + off)}[side]

    # ------------------------------------------------------------------ RU decorations and icons
    def antenna(self, key, side="l", width=22, beams=("tx", "rx"), beam_len=150, tilt=0):
        x, y, w, h = self.boxes[key]
        ax_ = x - width if side == "l" else x + w
        self.ax.add_patch(Rectangle((ax_, y + 8), width, h - 16, fc=P["face"], ec=P["face_edge"], lw=1.4, zorder=3))
        cx = ax_ if side == "l" else ax_ + width
        cy = y + h / 2
        sgn = -1 if side == "l" else 1
        for k, b in enumerate(beams):
            col = P["tx"] if b == "tx" else P["rx"]
            ang = tilt if len(beams) == 1 else (12 if k == 0 else -12) + tilt
            self.ax.add_patch(Ellipse((cx + sgn * beam_len / 2 * 0.95, cy - (1 if ang > 0 else -1) * 10 * (len(beams) > 1)),
                                      beam_len, beam_len * 0.42, angle=-sgn * ang, fc=col, ec="none", alpha=0.95,
                                      zorder=2 + (k == 0)))

    def drone(self, cx, cy, s=26, color=None):
        color = color or P["fg"]
        a = self.ax
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            a.plot([cx, cx + dx * s], [cy, cy + dy * s * 0.75], color=color, lw=2.6, zorder=5, solid_capstyle="round")
            a.add_patch(Ellipse((cx + dx * s, cy + dy * s * 0.75 - 6), s * 0.95, s * 0.28, fc="none", ec=color, lw=2,
                                zorder=5))
        a.add_patch(Rectangle((cx - s * 0.32, cy - s * 0.22), s * 0.64, s * 0.44, fc=color, ec=color, zorder=6))

    def building(self, x, y, w=70, h=80):
        a = self.ax
        for bx, by0, bw, bh in [(x, y + 18, w * 0.45, h - 18), (x + w * 0.52, y, w * 0.48, h)]:
            a.add_patch(Rectangle((bx, by0), bw, bh, fc=P["fg"], zorder=4))
            for i in range(2):
                for j in range(int(bh // 16)):
                    a.add_patch(Rectangle((bx + 5 + i * bw / 2, by0 + 6 + j * 16), bw / 2 - 10, 8, fc=P["bg"],
                                          zorder=5))

    def gnss(self, cx, cy, s=22):
        col = P["fg"]
        self.ax.add_patch(Wedge((cx, cy), s, 180, 360, fc=P["subtle"], ec=col, lw=1.8, zorder=5))
        self.ax.add_patch(Rectangle((cx - s * 1.1, cy - 3), s * 2.2, 6, fc=col, zorder=5))
        for r in (0.9, 1.4):
            self.ax.add_patch(Arc((cx, cy + s * 0.2), s * r * 2.2, s * r * 2.2, theta1=235, theta2=305, ec=col, lw=1.3,
                                  zorder=5))

    # ------------------------------------------------------------------ links
    def wire(self, pts, label=None, kind="data", arrow="end", dashed=False, at=None, lab_dx=0, lab_dy=0,
             lab_ha="center", fs=12, lw=1.8, lab_rot=0, lab_color=None):
        col = P["wire"][kind]
        ls = (0, (5, 3)) if dashed else "-"
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=2.5, solid_joinstyle="miter")
        props = dict(arrowstyle="-|>,head_length=0.75,head_width=0.38", color=col, lw=lw, shrinkA=0, shrinkB=0)

        def head(tip, prev):
            dx, dy = tip[0] - prev[0], tip[1] - prev[1]
            n = max((dx * dx + dy * dy) ** 0.5, 1e-9)
            back = (tip[0] - dx / n * 6, tip[1] - dy / n * 6)   # head only: no solid shaft over a dashed wire
            self.ax.annotate("", xy=tip, xytext=back, arrowprops=props, zorder=2.6)
        if arrow in ("end", "both"):
            head(pts[-1], pts[-2])
        if arrow in ("start", "both"):
            head(pts[0], pts[1])
        if label:
            if at is None:
                segs = [(abs(pts[i + 1][0] - pts[i][0]) + abs(pts[i + 1][1] - pts[i][1]), i) for i in range(len(pts) - 1)]
                i = max(segs)[1]
                at = ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
            self.ax.text(at[0] + lab_dx, at[1] + lab_dy, label, fontsize=fs, color=lab_color or col, ha=lab_ha,
                         va="center", zorder=4.5, linespacing=1.1, rotation=lab_rot,
                         bbox=dict(fc=P["bg"], ec="none", pad=1.6, alpha=0.95))

    def text(self, x, y, s, fs=14, color="fg", ha="left", va="center", **kw):
        """``color`` is a palette token (fg, muted, accent) or a wire kind (air, sync, ...)."""
        col = P.get(color) or P["wire"].get(color) or color
        self.ax.text(x, y, s, fontsize=fs, color=col, ha=ha, va=va, zorder=6, **kw)

    def bullets(self, x, y, items, fs=16, dy=34, indent=36):
        for lvl, s in items:
            xx = x + lvl * indent
            self.ax.text(xx, y, "•" if lvl == 0 else "◦", fontsize=fs, color=P["fg"], va="center")
            self.ax.text(xx + 22, y, s, fontsize=fs, color=P["fg"] if lvl == 0 else P["muted"], va="center")
            y += dy
        return y

    def table(self, x, y, colw, rows, row_h=40, fs=13.5, head_fs=14.5):
        """GitHub Markdown table look: subtle header, 1 px borders, zebra rows."""
        tw = sum(colw)
        for r, row in enumerate(rows):
            ry = y + r * row_h
            fc = P["table_head"] if r == 0 else (P["table_alt"] if r % 2 == 0 else P["table_row"])
            self.ax.add_patch(Rectangle((x, ry), tw, row_h, fc=fc, ec=P["border"], lw=1.0, zorder=3))
            cx = x
            for c, cell in enumerate(row):
                self.ax.text(cx + 12, ry + row_h / 2, cell, fontsize=head_fs if r == 0 else fs, color=P["fg"],
                             weight="bold" if r == 0 else "normal", va="center", ha="left", zorder=4, linespacing=1.05)
                if c:
                    self.ax.plot([cx, cx], [ry, ry + row_h], color=P["border"], lw=1.0, zorder=3.5)
                cx += colw[c]
        self.ax.add_patch(FancyBboxPatch((x, y), tw, row_h * len(rows), boxstyle="round,pad=0,rounding_size=4",
                                         fc="none", ec=P["border"], lw=1.2, zorder=4))

    def legend(self, x, y, items, fs=12.5, horizontal=False, step=26):
        for k, (kind, s, dashed) in enumerate(items):
            xx, yy = (x + k * step, y) if horizontal else (x, y + k * step)
            self.ax.plot([xx, xx + 40], [yy, yy], color=P["wire"][kind], lw=2, ls=(0, (5, 3)) if dashed else "-")
            self.ax.text(xx + 48, yy, s, fontsize=fs, color=P["fg"], va="center")

    def footer(self, s):
        self.ax.text(40, self.h - 22, s, fontsize=11, color=P["muted"], va="center")

    def save(self, path, dpi=200):
        self.fig.savefig(path, dpi=dpi, facecolor=P["bg"])
        plt.close(self.fig)
