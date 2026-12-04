"""Small drawing kit for engineering schematics: boxes, orthogonally routed links with
link / interface / protocol labels, RU antenna faces, beam lobes and parameter tables.

All HLD / LLD figures of this repository are generated from ``diagrams.py`` with this kit,
so they share one style. Coordinates are in pixels of a canvas whose origin is top-left.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle, Circle  # noqa: E402

FONT = "Carlito"
plt.rcParams["font.family"] = [FONT, "DejaVu Sans"]

INK = "#1F2D3D"
TITLE = "#2E74D3"
STYLES = {
    #        fill        edge        text     dashed
    "ran":  ("#DAE3F3", "#2F528F", INK, False),
    "gpu":  ("#E2F0D9", "#4E7A2E", INK, False),
    "core": ("#E6E0F0", "#5B3F8F", INK, False),
    "ext":  ("#F2F2F2", "#7F7F7F", INK, False),
    "tim":  ("#FBE5D6", "#B4651E", INK, False),
    "opt":  ("#DAE3F3", "#2F528F", INK, True),     # optional, dashed blue
    "oos":  ("#E7E6E6", "#A6A6A6", "#7F7F7F", True),  # out of scope, dashed grey
    "nv":   ("#FFFFFF", "#76B900", INK, True),     # optional NVIDIA Aerial component
    "plain": ("#FFFFFF", "#2F528F", INK, False),
}
WIRE = {"data": "#1F2D3D", "ctrl": "#5B3F8F", "sync": "#B4651E", "air": "#C55A11", "opt": "#7F7F7F",
        "gpu": "#4E7A2E"}


class Canvas:
    def __init__(self, w: int, h: int, title: str | None = None, subtitle: str | None = None):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.boxes = {}
        if title:
            self.ax.text(40, 48, title, fontsize=30, color=TITLE, va="center", ha="left")
        if subtitle:
            self.ax.text(42, 86, subtitle, fontsize=14, color="#595959", va="center", ha="left")

    # ------------------------------------------------------------------ boxes
    def box(self, key, x, y, w, h, text, style="ran", fs=15, sub=None, sub_fs=11.5, label=None,
            label_pos="top", radius=4, lw=1.8):
        fc, ec, tc, dashed = STYLES[style]
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=fc, ec=ec, lw=lw,
                           ls=(0, (5, 3)) if dashed else "-", zorder=3)
        self.ax.add_patch(p)
        if sub:
            self.ax.text(x + w / 2, y + h / 2 - 2, text, fontsize=fs, color=tc, ha="center", va="bottom",
                         zorder=4, linespacing=1.1, weight="bold")
            self.ax.text(x + w / 2, y + h / 2 + 4, sub, fontsize=sub_fs, color=tc, ha="center", va="top",
                         zorder=4, linespacing=1.15)
        else:
            self.ax.text(x + w / 2, y + h / 2, text, fontsize=fs, color=tc, ha="center", va="center", zorder=4,
                         linespacing=1.15)
        if label:
            ly = y - 10 if label_pos == "top" else y + h + 10
            self.ax.text(x + w / 2, ly, label, fontsize=15, color=INK, ha="center",
                         va="bottom" if label_pos == "top" else "top", zorder=4)
        self.boxes[key] = (x, y, w, h)
        return (x, y, w, h)

    def group(self, x, y, w, h, label, style="ext"):
        fc, ec, tc, _ = STYLES[style]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc="#FAFBFD",
                                         ec="#A9B7CC", lw=1.2, ls=(0, (6, 4)), zorder=1))
        self.ax.text(x + 12, y + 16, label, fontsize=13, color="#44546A", ha="left", va="center", zorder=2,
                     style="italic")

    def port(self, key, side, frac=0.5, off=0):
        """Point on a box edge: side in l, r, t, b; frac along the edge."""
        x, y, w, h = self.boxes[key]
        return {"l": (x - off, y + frac * h), "r": (x + w + off, y + frac * h),
                "t": (x + frac * w, y - off), "b": (x + frac * w, y + h + off)}[side]

    # ------------------------------------------------------------------ RU decorations
    def antenna(self, key, side="l", width=22, beams=("tx", "rx"), beam_len=150, tilt=0):
        x, y, w, h = self.boxes[key]
        ax_ = x - width if side == "l" else x + w
        self.ax.add_patch(Rectangle((ax_, y + 8), width, h - 16, fc="#4472C4", ec="#2F528F", lw=1.5, zorder=3))
        cx = ax_ if side == "l" else ax_ + width
        cy = y + h / 2
        sgn = -1 if side == "l" else 1
        for k, b in enumerate(beams):
            col = "#C55A11" if b == "tx" else "#767171"
            ang = (12 if k == 0 else -12) + tilt
            if len(beams) == 1:
                ang = tilt
            e = Ellipse((cx + sgn * beam_len / 2 * 0.95, cy - (1 if ang > 0 else -1) * 10 * (len(beams) > 1)),
                        beam_len, beam_len * 0.42, angle=-sgn * ang, fc=col, ec="none", alpha=0.95,
                        zorder=2 + (k == 0))
            self.ax.add_patch(e)

    def drone(self, cx, cy, s=26, color="#1F2D3D"):
        a = self.ax
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            a.plot([cx, cx + dx * s], [cy, cy + dy * s * 0.75], color=color, lw=2.6, zorder=5, solid_capstyle="round")
            a.add_patch(Ellipse((cx + dx * s, cy + dy * s * 0.75 - 6), s * 0.95, s * 0.28, fc="none", ec=color,
                                lw=2, zorder=5))
        a.add_patch(Rectangle((cx - s * 0.32, cy - s * 0.22), s * 0.64, s * 0.44, fc=color, ec=color, zorder=6))

    def building(self, x, y, w=70, h=80, color="#111111"):
        a = self.ax
        a.add_patch(Rectangle((x, y + 18), w * 0.45, h - 18, fc=color, zorder=4))
        a.add_patch(Rectangle((x + w * 0.52, y), w * 0.48, h, fc=color, zorder=4))
        for bx, by0, bw, bh in [(x, y + 18, w * 0.45, h - 18), (x + w * 0.52, y, w * 0.48, h)]:
            for i in range(2):
                for j in range(int(bh // 16)):
                    a.add_patch(Rectangle((bx + 5 + i * bw / 2, by0 + 6 + j * 16), bw / 2 - 10, 8, fc="white",
                                          zorder=5))

    def gnss(self, cx, cy, s=22, color="#1F2D3D"):
        """GNSS puck antenna."""
        from matplotlib.patches import Wedge
        self.ax.add_patch(Wedge((cx, cy), s, 180, 360, fc="#F2F2F2", ec=color, lw=1.8, zorder=5))
        self.ax.add_patch(Rectangle((cx - s * 1.1, cy - 3), s * 2.2, 6, fc=color, zorder=5))
        for r in (0.9, 1.4):
            self.ax.add_patch(matplotlib.patches.Arc((cx, cy + s * 0.2), s * r * 2.2, s * r * 2.2, theta1=235, theta2=305,
                                                     ec=color, lw=1.3, zorder=5))

    # ------------------------------------------------------------------ links
    def wire(self, pts, label=None, kind="data", arrow="end", dashed=False, at=None, lab_dx=0, lab_dy=0,
             lab_ha="center", fs=12, lw=1.8, lab_rot=0, lab_color=None):
        col = WIRE[kind]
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
            if at is None:   # middle of the longest segment
                segs = [(abs(pts[i + 1][0] - pts[i][0]) + abs(pts[i + 1][1] - pts[i][1]), i) for i in range(len(pts) - 1)]
                i = max(segs)[1]
                at = ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
            self.ax.text(at[0] + lab_dx, at[1] + lab_dy, label, fontsize=fs, color=lab_color or col, ha=lab_ha,
                         va="center", zorder=4.5, linespacing=1.1, rotation=lab_rot,
                         bbox=dict(fc="white", ec="none", pad=1.6, alpha=0.95))

    def text(self, x, y, s, fs=14, color=INK, ha="left", va="center", **kw):
        self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, zorder=6, **kw)

    def bullets(self, x, y, items, fs=16, dy=34, indent=36):
        for lvl, s in items:
            xx = x + lvl * indent
            self.ax.text(xx, y, "•", fontsize=fs, color=INK, va="center")
            self.ax.text(xx + 22, y, s, fontsize=fs, color=INK if lvl == 0 else "#262626", va="center")
            y += dy
        return y

    def table(self, x, y, colw, rows, row_h=40, fs=13.5, head_fs=15):
        tw = sum(colw)
        for r, row in enumerate(rows):
            ry = y + r * row_h
            if r == 0:
                fc = "#4F81BD"
            else:
                fc = "#E9EEF7" if r % 2 else "#FFFFFF"
            self.ax.add_patch(Rectangle((x, ry), tw, row_h, fc=fc, ec="#4F81BD", lw=1.2, zorder=3))
            cx = x
            for c, cell in enumerate(row):
                self.ax.text(cx + 10, ry + row_h / 2, cell, fontsize=head_fs if r == 0 else fs,
                             color="white" if r == 0 else INK, weight="bold" if r == 0 else "normal",
                             va="center", ha="left", zorder=4, linespacing=1.05)
                if c and r:
                    self.ax.plot([cx, cx], [ry, ry + row_h], color="#B4C6E7", lw=0.8, zorder=3.5)
                cx += colw[c]
        self.ax.add_patch(Rectangle((x, y), tw, row_h * len(rows), fc="none", ec="#4F81BD", lw=1.8, zorder=4))

    def legend(self, x, y, items, fs=12.5, horizontal=False, step=26):
        for k, (kind, s, dashed) in enumerate(items):
            xx, yy = (x + k * step, y) if horizontal else (x, y + k * step)
            self.ax.plot([xx, xx + 40], [yy, yy], color=WIRE[kind], lw=2, ls=(0, (5, 3)) if dashed else "-")
            self.ax.text(xx + 48, yy, s, fontsize=fs, color=INK, va="center")

    def footer(self, s):
        self.ax.text(40, self.h - 22, s, fontsize=11.5, color="#7F7F7F", va="center")

    def save(self, path, dpi=200):
        self.fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(self.fig)
