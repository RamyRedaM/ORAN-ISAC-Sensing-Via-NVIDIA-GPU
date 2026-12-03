"""Step 2 of the demo video (needs pycairo and ffmpeg): 15 s, 1920x1080, 30 fps.
Monostatic -> multistatic -> split screen with the sensing-software view.

    pip install pycairo
    python scripts/video/render.py [out.mp4]      # or: render.py still.png <time_s>
"""
import math, pickle, subprocess, sys, os
from pathlib import Path
import numpy as np
import cairo
from matplotlib import cm

W, H, FPS, DUR = 1920, 1080, 30, 15.0
ROOT = Path(__file__).resolve().parents[2]
D = pickle.load(open(ROOT / "out" / "video_data.pkl", "rb"))
FR = D["frames"]
WAY = np.array(D["way"], float)
PATH_BIN = D["path_bin"]

BG = (0.043, 0.063, 0.125)
INK = (0.93, 0.95, 0.98)
MUTED = (0.62, 0.67, 0.76)
GRID = (0.16, 0.20, 0.30)
COL = {"A": (0.20, 0.83, 0.60), "B": (0.98, 0.75, 0.14), "C": (0.13, 0.83, 0.93)}
NV = (0.46, 0.73, 0.0)          # NVIDIA-like green for GPU boxes
DRONE = (1.0, 0.36, 0.42)
SITES = {"A": ((0, 0), 30), "B": ((600, 0), 150), "C": ((300, 520), 270)}
R_CELL = 430.0
FONT = "Inter"


def drone_pos(t):
    return np.array([np.interp(t, WAY[:, 0], WAY[:, i]) for i in (1, 2, 3)])


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, u):
    return a + (b - a) * u


class Cam:
    def __init__(self, cx, cy, s, ox, oy):
        self.cx, self.cy, self.s, self.ox, self.oy = cx, cy, s, ox, oy

    def __call__(self, x, y):
        return self.ox + (x - self.cx) * self.s, self.oy - (y - self.cy) * self.s


FULL = (300.0, 255.0, 1.25, 960.0, 575.0)
SPLIT = (300.0, 255.0, 0.92, 480.0, 600.0)


def cam_at(t):
    u = smooth((t - 10.0) / 0.7)
    return Cam(*[lerp(a, b, u) for a, b in zip(FULL, SPLIT)]), u


# ---------------------------------------------------------------- helpers
def font(ctx, size, bold=False):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def text(ctx, s, x, y, size=22, color=INK, bold=False, align="left", alpha=1.0):
    font(ctx, size, bold)
    ext = ctx.text_extents(s)
    if align == "center":
        x -= ext.x_advance / 2
    elif align == "right":
        x -= ext.x_advance
    ctx.set_source_rgba(*color, alpha)
    ctx.move_to(x, y)
    ctx.show_text(s)
    return ext.x_advance


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def glow(ctx, x, y, r, color, a=0.6):
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *color, a)
    g.add_color_stop_rgba(1, *color, 0)
    ctx.set_source(g)
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.fill()


def site_screen(cam, name):
    (x, y), _ = SITES[name]
    return cam(x, y)


def ru_points(cam, name):
    sx, sy = site_screen(cam, name)
    k = cam.s / 1.25
    return (sx - 26 * k, sy - 58 * k), (sx - 26 * k, sy - 30 * k), (sx + 40 * k, sy - 12 * k)   # access, sensing, gpu


# ---------------------------------------------------------------- scene layers
def draw_background(ctx, cam, clip_w):
    ctx.set_source_rgb(*BG)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()
    ctx.save()
    ctx.rectangle(0, 0, clip_w, H)
    ctx.clip()
    ctx.set_line_width(1)
    ctx.set_source_rgba(*GRID, 0.55)
    for gx in range(-400, 1100, 100):
        x0, _ = cam(gx, 0)
        ctx.move_to(x0, 0); ctx.line_to(x0, H)
    for gy in range(-400, 1000, 100):
        _, y0 = cam(0, gy)
        ctx.move_to(0, y0); ctx.line_to(clip_w, y0)
    ctx.stroke()
    ctx.restore()


def draw_cells(ctx, cam, t, clip_w):
    ctx.save()
    ctx.rectangle(0, 0, clip_w, H)
    ctx.clip()
    for n, ((x, y), bore) in SITES.items():
        sx, sy = cam(x, y)
        r = R_CELL * cam.s
        a0, a1 = -math.radians(bore + 60), -math.radians(bore - 60)
        g = cairo.RadialGradient(sx, sy, 0, sx, sy, r)
        g.add_color_stop_rgba(0, *COL[n], 0.20)
        g.add_color_stop_rgba(1, *COL[n], 0.05)
        ctx.move_to(sx, sy)
        ctx.arc(sx, sy, r, a0, a1)
        ctx.close_path()
        ctx.set_source(g)
        ctx.fill()
        ctx.set_line_width(2)
        ctx.set_source_rgba(*COL[n], 0.55)
        ctx.arc(sx, sy, r, a0, a1)
        ctx.stroke()
    ctx.restore()


def draw_site(ctx, cam, n, t, active_rx, active_tx):
    sx, sy = site_screen(cam, n)
    k = cam.s / 1.25
    c = COL[n]
    # mast
    ctx.set_line_width(3 * k)
    ctx.set_source_rgba(*INK, 0.85)
    ctx.move_to(sx - 12 * k, sy + 18 * k); ctx.line_to(sx, sy - 66 * k); ctx.line_to(sx + 12 * k, sy + 18 * k)
    ctx.stroke()
    acc, sen, gpu = ru_points(cam, n)
    # access RU (Tx+Rx)
    if active_tx:
        glow(ctx, acc[0], acc[1], 40 * k, c, 0.55)
    rrect(ctx, acc[0] - 12 * k, acc[1] - 11 * k, 24 * k, 22 * k, 4 * k)
    ctx.set_source_rgba(*c, 1.0); ctx.fill()
    # sensing RU (Rx only)
    if active_rx > 0:
        glow(ctx, sen[0], sen[1], 34 * k, c, 0.6 * active_rx)
    rrect(ctx, sen[0] - 12 * k, sen[1] - 9 * k, 24 * k, 18 * k, 4 * k)
    ctx.set_source_rgba(*BG, 1); ctx.fill_preserve()
    ctx.set_line_width(2.5 * k); ctx.set_source_rgba(*c, 1); ctx.stroke()
    # edge GPU box + cable from sensing RU
    ctx.set_line_width(2 * k); ctx.set_source_rgba(*MUTED, 0.8)
    ctx.move_to(sen[0] + 12 * k, sen[1]); ctx.line_to(gpu[0] - 20 * k, gpu[1]); ctx.stroke()
    rrect(ctx, gpu[0] - 20 * k, gpu[1] - 13 * k, 40 * k, 26 * k, 5 * k)
    ctx.set_source_rgba(*NV, 0.95); ctx.fill()
    text(ctx, "GPU", gpu[0], gpu[1] + 5 * k, 12 * k, BG, True, "center")
    # labels
    text(ctx, f"gNB {n}", sx, sy + 44 * k, 22 * k, INK, True, "center")
    text(ctx, "access RU", acc[0] - 18 * k, acc[1] + 5 * k, 13 * k, MUTED, False, "right")
    text(ctx, "sensing RU (Rx)", sen[0] - 18 * k, sen[1] + 5 * k, 13 * k, MUTED, False, "right")


def draw_drone(ctx, cam, t, detected, trail=True):
    p = drone_pos(t)
    x, y = cam(p[0], p[1])
    k = max(cam.s / 1.25, 0.8)
    if trail:
        ctx.set_line_width(3 * k)
        for i in range(30):
            ta, tb = t - (i + 1) * 0.08, t - i * 0.08
            if ta < 0:
                break
            pa, pb = drone_pos(ta), drone_pos(tb)
            ctx.set_source_rgba(*DRONE, 0.45 * (1 - i / 30))
            ctx.move_to(*cam(pa[0], pa[1])); ctx.line_to(*cam(pb[0], pb[1])); ctx.stroke()
    if detected:
        pulse = 0.5 + 0.5 * math.sin(t * 8)
        glow(ctx, x, y, (46 + 10 * pulse) * k, DRONE, 0.45)
    # arms
    ctx.set_line_width(4 * k); ctx.set_source_rgba(*INK, 1)
    for a in (45, 135, 225, 315):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        ctx.move_to(x, y); ctx.line_to(x + ca * 17 * k, y + sa * 17 * k)
    ctx.stroke()
    for i, a in enumerate((45, 135, 225, 315)):
        cx, cy = x + math.cos(math.radians(a)) * 17 * k, y + math.sin(math.radians(a)) * 17 * k
        ctx.set_source_rgba(*INK, 0.18); ctx.arc(cx, cy, 9 * k, 0, 2 * math.pi); ctx.fill()
        ang = t * 45 * (1 if i % 2 else -1)
        ctx.set_line_width(2 * k); ctx.set_source_rgba(*INK, 0.9)
        ctx.move_to(cx - math.cos(ang) * 9 * k, cy - math.sin(ang) * 9 * k)
        ctx.line_to(cx + math.cos(ang) * 9 * k, cy + math.sin(ang) * 9 * k); ctx.stroke()
    rrect(ctx, x - 7 * k, y - 7 * k, 14 * k, 14 * k, 3 * k)
    ctx.set_source_rgba(*DRONE, 1); ctx.fill()
    return x, y


def waves(ctx, cam, t, t_start, t_end, rx_names, alpha=1.0):
    """Downlink wavefronts from C's access RU to the drone, then echoes toward each sensing RU."""
    speed = 520.0 * cam.s / 1.25
    acc = ru_points(cam, "C")[0]
    arrivals = {}
    k_first = int(max(0, (t - t_start - 2.5)) / 0.3)
    for kk in range(k_first, int((t - t_start) / 0.3) + 1):
        te = t_start + kk * 0.3
        if te > t_end or te > t:
            continue
        dpx, dpy = cam(*drone_pos(te)[:2])
        d_tx = math.hypot(dpx - acc[0], dpy - acc[1])
        r = (t - te) * speed
        if r < d_tx:
            ang = math.atan2(dpy - acc[1], dpx - acc[0])
            ctx.set_line_width(4.5)
            ctx.set_source_rgba(*COL["C"], alpha * 0.95 * (1 - 0.5 * r / d_tx))
            ctx.arc(acc[0], acc[1], max(r, 1), ang - 0.42, ang + 0.42); ctx.stroke()
        else:
            th = te + d_tx / speed
            r2 = (t - th) * speed
            for n in rx_names:
                sen = ru_points(cam, n)[1]
                d_rx = math.hypot(sen[0] - dpx, sen[1] - dpy)
                if 0 < r2 < d_rx:
                    ang = math.atan2(sen[1] - dpy, sen[0] - dpx)
                    ctx.set_line_width(4)
                    ctx.set_source_rgba(*DRONE, alpha * 0.95 * (1 - 0.6 * r2 / d_rx))
                    ctx.arc(dpx, dpy, max(r2, 1), ang - 0.36, ang + 0.36); ctx.stroke()
                elif d_rx <= r2 < d_rx + speed * 0.25:
                    arrivals[n] = max(arrivals.get(n, 0), 1 - (r2 - d_rx) / (speed * 0.25))
    return arrivals


def paths(ctx, cam, t, rx_names, alpha):
    if alpha <= 0:
        return
    acc = ru_points(cam, "C")[0]
    dx, dy = cam(*drone_pos(t)[:2])
    ctx.set_dash([8, 8]); ctx.set_line_width(1.6)
    ctx.set_source_rgba(*COL["C"], 0.5 * alpha)
    ctx.move_to(*acc); ctx.line_to(dx, dy); ctx.stroke()
    for n in rx_names:
        sen = ru_points(cam, n)[1]
        ctx.set_source_rgba(*COL[n], 0.55 * alpha)
        ctx.move_to(dx, dy); ctx.line_to(*sen); ctx.stroke()
    ctx.set_dash([])


def packets(ctx, p0, p1, t, color, rate=6.0, alpha=1.0, size=7):
    for i in range(4):
        u = (t * rate / 4 + i / 4) % 1.0
        x, y = lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u)
        ctx.set_source_rgba(*color, alpha * math.sin(math.pi * u))
        ctx.rectangle(x - size / 2, y - size / 2, size, size); ctx.fill()


def caption(ctx, s, sub, t, t0, t1, cx, size=30):
    a = smooth((t - t0) / 0.4) * (1 - smooth((t - t1 + 0.4) / 0.4))
    if a <= 0:
        return
    font(ctx, size, True)
    w1 = ctx.text_extents(s).x_advance
    font(ctx, 21)
    w2 = ctx.text_extents(sub).x_advance if sub else 0
    w = max(w1, w2) + 60
    h = 96 if sub else 62
    rrect(ctx, cx - w / 2, H - 40 - h, w, h, 14)
    ctx.set_source_rgba(0.02, 0.03, 0.07, 0.78 * a); ctx.fill()
    text(ctx, s, cx, H - 40 - h + 42, size, INK, True, "center", a)
    if sub:
        text(ctx, sub, cx, H - 40 - h + 78, 21, MUTED, False, "center", a)


def badge(ctx, s, x, y, color, a=1.0):
    font(ctx, 18, True)
    w = ctx.text_extents(s).x_advance + 26
    rrect(ctx, x, y - 22, w, 32, 16)
    ctx.set_source_rgba(*color, 0.18 * a); ctx.fill_preserve()
    ctx.set_source_rgba(*color, 0.9 * a); ctx.set_line_width(1.5); ctx.stroke()
    text(ctx, s, x + 13, y, 18, color, True, "left", a)


# ---------------------------------------------------------------- software panel
RD_CACHE = {}


def rd_surface(i):
    if i in RD_CACHE:
        return RD_CACHE[i]
    rd = FR[i]["rd"]                                    # (doppler, range)
    v = np.clip((rd + 2.0) / 38.0, 0, 1) ** 0.9
    rgba = (cm.inferno(v) * 255).astype(np.uint8)       # (D, R, 4)
    rgba = rgba[::-1]                                   # positive Doppler up
    bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
    surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32,
                                              bgra.shape[1], bgra.shape[0], bgra.shape[1] * 4)
    RD_CACHE[i] = surf
    return surf


def frame_at(t):
    i = int(round((t - FR[0]["t"]) / 0.1))
    return max(0, min(len(FR) - 1, i))


def draw_panel(ctx, t, u):
    x0 = W - (W / 2) * u
    if u <= 0:
        return
    ctx.save()
    ctx.translate(x0 - W / 2, 0)
    X = W / 2
    ctx.set_source_rgb(0.035, 0.05, 0.10); ctx.rectangle(X, 0, W / 2, H); ctx.fill()
    ctx.set_source_rgba(*NV, 0.9); ctx.rectangle(X, 0, 3, H); ctx.fill()
    i = frame_at(t)
    f = FR[i]
    # header
    text(ctx, "Sensing software  |  SenF-P on NVIDIA GPU", X + 36, 58, 30, INK, True)
    live = 0.5 + 0.5 * math.sin(t * 6)
    ctx.set_source_rgba(1, 0.25, 0.3, 0.6 + 0.4 * live); ctx.arc(X + 900, 48, 8, 0, 2 * math.pi); ctx.fill()
    text(ctx, "LIVE", X + 885, 56, 16, (1, 0.45, 0.5), True, "right")
    # pipeline chips
    steps = ["IQ tap 12-bit", "Stage 1 periodogram", "Stage 2 CFAR + DoA", "Fusion 3 links", "Track", "Classify"]
    cx = X + 36
    act = int(t * 12) % len(steps)
    for j, s in enumerate(steps):
        font(ctx, 16, True)
        w = ctx.text_extents(s).x_advance + 24
        rrect(ctx, cx, 84, w, 34, 17)
        on = j == act
        ctx.set_source_rgba(*(NV if on else GRID), 0.95 if on else 0.9); ctx.fill()
        text(ctx, s, cx + 12, 107, 16, BG if on else INK, True)
        cx += w + 10
        if j < len(steps) - 1:
            text(ctx, ">", cx - 7, 107, 16, MUTED, True, "center")
            cx += 4
    # range-Doppler
    bx, by, bw, bh = X + 36, 150, 430, 320
    text(ctx, "Stage 1  range-Doppler, monostatic link (gNB C)", bx, by - 6 + 0, 16, MUTED, True)
    surf = rd_surface(i)
    ctx.save()
    ctx.rectangle(bx, by + 8, bw, bh); ctx.clip()
    ctx.translate(bx, by + 8)
    ctx.scale(bw / surf.get_width(), bh / surf.get_height())
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_GOOD)
    ctx.paint()
    ctx.restore()
    ctx.set_source_rgba(*MUTED, 0.6); ctx.set_line_width(1); ctx.rectangle(bx, by + 8, bw, bh); ctx.stroke()
    # mark the drone cell: strongest cell near the true range
    rd = f["rd"]
    C = np.array([300.0, 520.0, 25.0]); Cs = np.array([300.0, 520.0, 22.5])
    tp = np.array(f["truth"])
    pbin = (np.linalg.norm(tp - C) + np.linalg.norm(tp - Cs)) / PATH_BIN
    r0, r1 = int(max(pbin - 4, 0)), int(min(pbin + 5, rd.shape[1]))
    sub = rd[:, r0:r1]
    dd, rr = np.unravel_index(np.argmax(sub), sub.shape)
    mx = bx + (r0 + rr + 0.5) / rd.shape[1] * bw
    my = by + 8 + (rd.shape[0] - dd - 0.5) / rd.shape[0] * bh
    ctx.set_source_rgba(0.3, 1, 0.6, 0.95); ctx.set_line_width(2.5)
    ctx.arc(mx, my, 16, 0, 2 * math.pi); ctx.stroke()
    text(ctx, "drone", mx + 20, my - 12, 16, (0.3, 1, 0.6), True)
    text(ctx, "range 0 to 450 m  (x)   |   Doppler (y)   |   real simulator output", bx, by + bh + 30, 14, MUTED)
    # track card
    cx0, cy0 = X + 500, 150
    rrect(ctx, cx0, cy0 + 8, 424, 320, 14)
    ctx.set_source_rgba(0.08, 0.11, 0.19, 1); ctx.fill()
    text(ctx, "Stage 2 + fusion  track report", cx0, cy0 - 6, 16, MUTED, True)
    tr = f["track"]
    if tr:
        p, v = tr["pos"], tr["vel"]
        sp = math.hypot(v[0], v[1])
        hdg = (90 - math.degrees(math.atan2(v[1], v[0]))) % 360
        rows = [("Track", "#1  CONFIRMED", (0.3, 1, 0.6)),
                ("Class", "UAV  (drone)", DRONE),
                ("Position", f"x {p[0]:.0f} m   y {p[1]:.0f} m", INK),
                ("Altitude", f"{p[2]:.0f} m", INK),
                ("Speed", f"{sp:.1f} m/s   hdg {hdg:.0f} deg", INK),
                ("Accuracy", f"sigma {tr['sigma']:.1f} m", INK),
                ("Links", "C mono + C->A + C->B", INK),
                ("Update", "every 64 ms CPI", INK)]
        for j, (k_, val, col) in enumerate(rows):
            yy = cy0 + 50 + j * 37
            text(ctx, k_, cx0 + 22, yy, 18, MUTED)
            text(ctx, val, cx0 + 140, yy, 19, col, True)
    # track map
    mx0, my0, mw, mh = X + 36, 570, 888, 470
    text(ctx, "Track map  (simulator output: per-link fixes, fused track)", mx0, my0 - 10, 16, MUTED, True)
    rrect(ctx, mx0, my0, mw, mh, 14)
    ctx.set_source_rgba(0.06, 0.08, 0.15, 1); ctx.fill()
    ctx.save()
    rrect(ctx, mx0, my0, mw, mh, 14); ctx.clip()
    s = 1.72
    mc = Cam(318.0, 245.0, s, mx0 + mw / 2, my0 + mh / 2)
    ctx.set_line_width(1); ctx.set_source_rgba(*GRID, 0.7)
    for gx in range(0, 650, 50):
        a, _ = mc(gx, 0); ctx.move_to(a, my0); ctx.line_to(a, my0 + mh)
    for gy in range(100, 500, 50):
        _, b = mc(0, gy); ctx.move_to(mx0, b); ctx.line_to(mx0 + mw, b)
    ctx.stroke()
    for n, ((sx_, sy_), bore) in SITES.items():
        a, b = mc(sx_, sy_)
        ctx.set_line_width(2); ctx.set_source_rgba(*COL[n], 0.45)
        ctx.arc(a, b, R_CELL * s, -math.radians(bore + 60), -math.radians(bore - 60)); ctx.stroke()
    lcol = {"C->C-sense": COL["C"], "C->A-sense": COL["A"], "C->B-sense": COL["B"]}
    for j in range(max(0, i - 6), i + 1):
        fa = 1 - (i - j) / 7
        for ln, dets in FR[j]["per_link"].items():
            for path_, snr, pos in dets:
                if pos is None:
                    continue
                a, b = mc(pos[0], pos[1])
                ctx.set_source_rgba(*lcol[ln], 0.85 * fa); ctx.arc(a, b, 6, 0, 2 * math.pi); ctx.fill()
    pts = [FR[j]["track"]["pos"] for j in range(i + 1) if FR[j]["track"]]
    if len(pts) > 1:
        ctx.set_line_width(3); ctx.set_source_rgba(0.3, 1, 0.6, 0.9)
        ctx.move_to(*mc(pts[0][0], pts[0][1]))
        for q in pts[1:]:
            ctx.line_to(*mc(q[0], q[1]))
        ctx.stroke()
    if tr:
        a, b = mc(tr["pos"][0], tr["pos"][1])
        glow(ctx, a, b, 30, (0.3, 1, 0.6), 0.5)
        ctx.set_source_rgba(0.3, 1, 0.6, 1); ctx.arc(a, b, 8, 0, 2 * math.pi); ctx.fill()
        v = tr["vel"]
        ex, ey = a + v[0] * 1.6, b - v[1] * 1.6
        ctx.set_line_width(2.5); ctx.set_source_rgba(*INK, 0.95); ctx.move_to(a, b); ctx.line_to(ex, ey); ctx.stroke()
        ang = math.atan2(ey - b, ex - a)
        ctx.move_to(ex, ey); ctx.line_to(ex - 12 * math.cos(ang - 0.4), ey - 12 * math.sin(ang - 0.4))
        ctx.line_to(ex - 12 * math.cos(ang + 0.4), ey - 12 * math.sin(ang + 0.4)); ctx.close_path(); ctx.fill()
        badge(ctx, "UAV #1", a + 18, b - 16, (0.3, 1, 0.6))
    ctx.restore()
    # legend
    lx = mx0 + 16
    for name, col in (("C mono", COL["C"]), ("C->A", COL["A"]), ("C->B", COL["B"]), ("fused track", (0.3, 1, 0.6))):
        ctx.set_source_rgba(*col, 1); ctx.arc(lx + 6, my0 + mh - 20, 5, 0, 2 * math.pi); ctx.fill()
        lx += text(ctx, name, lx + 16, my0 + mh - 14, 15, INK) + 40
    ctx.restore()


# ---------------------------------------------------------------- frame
def draw(t):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    cam, u = cam_at(t)
    clip_w = W - (W / 2) * u
    draw_background(ctx, cam, clip_w)
    draw_cells(ctx, cam, t, clip_w)

    mono = 2.4 <= t < 6.2
    multi = t >= 6.2
    rx = ["C"] if mono else (["C", "A", "B"] if multi else [])
    ctx.save(); ctx.rectangle(0, 0, clip_w, H); ctx.clip()
    paths(ctx, cam, t, ["A", "B"] if multi else [], smooth((t - 6.2) / 0.6) if multi else 0)
    arr = waves(ctx, cam, t, 2.4, 15.0, ["C"]) if mono else {}
    if multi:
        arr = waves(ctx, cam, t, 6.2, 15.0, ["C", "A", "B"])
    for n in SITES:
        draw_site(ctx, cam, n, t, arr.get(n, 0.0) if n in rx else 0.0, active_tx=(n == "C" and t >= 2.4))
    for n in rx:
        sen, gpu = ru_points(cam, n)[1], ru_points(cam, n)[2]
        packets(ctx, sen, gpu, t, COL[n], 5, 0.9, 5)
    detected = t >= 3.4
    dx, dy = draw_drone(ctx, cam, t, detected)
    if detected:
        badge(ctx, "UAV detected" if t < 6.2 else "UAV  3-link fix", dx + 34, dy - 30, DRONE, smooth((t - 3.4) / 0.4))
    # SenF-P box (full view) and report packets
    if multi:
        a = smooth((t - 6.6) / 0.5) * (1 - u)
        bx, by = 1640, 140
        if a > 0:
            rrect(ctx, bx - 120, by - 46, 240, 92, 14)
            ctx.set_source_rgba(0.05, 0.08, 0.15, 0.95 * a); ctx.fill_preserve()
            ctx.set_source_rgba(*NV, a); ctx.set_line_width(2); ctx.stroke()
            text(ctx, "SenF-P", bx, by - 6, 26, INK, True, "center", a)
            text(ctx, "fusion + tracking", bx, by + 24, 17, MUTED, False, "center", a)
        if u < 0.05:
            target, la = (bx - 120, by), a
        else:
            target, la = (clip_w - 4, 300), smooth((u - 0.6) / 0.4)
        for n in rx:
            g = ru_points(cam, n)[2]
            ctx.set_dash([4, 6]); ctx.set_line_width(1.5); ctx.set_source_rgba(*COL[n], 0.35 * la)
            ctx.move_to(*g); ctx.line_to(*target); ctx.stroke(); ctx.set_dash([])
            packets(ctx, g, target, t, COL[n], 3, 0.9 * la, 7)
    ctx.restore()

    # title
    ta = 1 - smooth((t - 2.6) / 0.5)
    if ta > 0:
        rrect(ctx, 40, 34, 1010, 132, 18)
        ctx.set_source_rgba(0.02, 0.03, 0.07, 0.8 * ta); ctx.fill()
        text(ctx, "5G ISAC: the mobile network as a drone radar", 72, 92, 40, INK, True, "left", ta)
        text(ctx, "3 gNB sites, overlapping n78 cells, sensing RUs + edge NVIDIA GPUs", 74, 138, 24, MUTED, False, "left", ta)
    # phase tag
    if t >= 2.4:
        tag = "MONOSTATIC" if t < 6.2 else "MULTISTATIC"
        col = COL["C"] if t < 6.2 else (0.3, 1, 0.6)
        badge(ctx, tag, 40, 60, col, smooth((t - 2.4) / 0.3))
    caption(ctx, "Overlapping cells: every site has an access RU, a receive-only sensing RU and an edge GPU",
            "", t, 0.3, 2.5, W / 2)
    caption(ctx, "Monostatic: gNB C transmits, its co-sited sensing RU receives the drone echo",
            "drone in the middle of the serving cell; the sensing RU streams IQ to the edge GPU", t, 2.6, 6.2, W / 2)
    caption(ctx, "Multistatic: the same echo reaches the sensing RUs of gNB A and gNB B",
            "the drone flies into the overlap; three links report to SenF-P", t, 6.3, 10.0, W / 2)
    caption(ctx, "GPU processing turns the echoes into a live track",
            "", t, 10.4, 13.6, clip_w / 2)
    ea = smooth((t - 13.8) / 0.5)
    if ea > 0:
        caption(ctx, "github.com/RamyRedaM/Nvidia-Open-Source-ISAC-simulator", "", t, 13.8, 16, clip_w / 2, 24)
    draw_panel(ctx, t, u)
    return surf


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "media" / "ISAC_drone_mono_multistatic_15s.mp4")
    if len(sys.argv) > 2:          # stills: render.py out.png t
        draw(float(sys.argv[2])).write_to_png(out)
        return
    tmp = out[:-4] + ".tmp.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    n = int(DUR * FPS)
    for k in range(n):
        p.stdin.write(bytes(draw(k / FPS).get_data()))
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
