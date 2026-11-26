"""env.py - realistic pencil environment (world cm, side view). Every function draws its own groups."""
import os
import sys, math, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ink'))
from tbink import rng_for, resample, round_poly, CLEAN, PENCIL, Layer
from scene3d import loose_loop

def P3(cam, pts): return cam.proj(np.asarray(pts, float))[0]
def quad(cam, x0, y0, x1, y1, z): return P3(cam, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])

def pline(ink, pts, w=1.6, a=0.8, wob=0.8, tag='pl'):
    ink.pencil_line(np.asarray(pts, np.float32), w=w, alpha=a, wob=wob, tag=tag)

def rect_lines(ink, q, tag, w=1.6, a=0.8, wob=0.7):
    pline(ink, np.vstack([q, q[:1], q[1:2]]), w, a, wob, tag)

def commit(ink):
    ink.P = np.maximum(ink.P, ink.Lp.a()); ink.Lp.clear()
    ink.B = np.maximum(ink.B, ink.Lb.a()); ink.Lb.clear()

# ------------------------------------------------------------------ sky + mountains
def torn_edge(ink, xs, ys, tone=0.10, depth_px=60.0, tag='te', seed=0, dashes=True, light_above=True):
    """a torn paper edge across the frame (the layered-paper look): the strip below the edge sits a touch lower in
    tone, a thin white lip of torn fibres runs along the edge, a soft shadow falls just under it and little dark
    fibre dashes break along the line. xs, ys: screen points of the edge (left to right)."""
    W, H, u = ink.W, ink.H, ink.u
    rg = np.random.default_rng(seed)
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    xx = np.linspace(-20, W + 20, int(W / (6 * u)) + 2)
    yb = np.interp(xx, xs, ys)
    # torn wobble: a few scales of noise
    yb = yb + sum(a * np.interp(xx, np.linspace(-20, W + 20, n), rg.normal(0, 1, n)) for a, n in ((5 * u, 18), (2.4 * u, 70), (1.0 * u, 260)))
    poly = np.vstack([np.c_[xx, yb], [[W + 20, min(H + 20, yb.max() + depth_px)], [-20, min(H + 20, yb.max() + depth_px)]]])
    band = np.zeros((H, W), np.float32); cv2.fillPoly(band, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    yy = np.arange(H, dtype=np.float32)[:, None]
    edge_y = np.interp(np.arange(W, dtype=np.float32), xx, yb)[None, :]
    fade = np.clip(1 - (yy - edge_y) / max(1.0, depth_px), 0, 1) ** 0.8
    ink.T += band * fade * tone
    dist = yy - edge_y
    ink.C += np.exp(-np.clip(dist, 0, None) / (3.0 * u)) * (dist > 0) * 0.16                 # shadow under the lip
    if light_above: ink.WH = np.maximum(ink.WH, np.exp(-np.abs(dist + 2.0 * u) / (1.6 * u)) * 0.85)   # white torn lip
    if dashes:                                                                                 # broken fibres
        la = Layer(W, H); x = -10.0
        while x < W:
            L = rg.uniform(4, 14) * u
            y0 = float(np.interp(x, xx, yb)) + rg.normal(0, 1.2 * u); y1 = float(np.interp(x + L, xx, yb)) + rg.normal(0, 1.2 * u)
            la.p.setStrokeWidth(float(rg.uniform(1.2, 2.2) * u)); la.p.setAlphaf(float(rg.uniform(0.45, 0.85)))
            la.c.drawLine(float(x), y0, float(x + L), y1, la.p)
            x += L + rg.uniform(2, 9) * u
        ink.P = np.maximum(ink.P, la.a() * 0.85)

def horizon_y(cam):
    return float(cam.proj(np.array([[0.0, 0.0, 2.0e5]]))[0][0][1])

def sky(ink, cam):
    W, H = ink.W, ink.H
    if CLEAN and PENCIL:                        # pencil: a soft grey sky laid on top, and a torn white strip of paper
        yy = np.arange(H, dtype=np.float32)[:, None]
        ys = float(np.clip(horizon_y(cam) - 0.30 * H, 0.10 * H, 0.32 * H))
        sk = (0.16 + 0.22 * np.clip(1 - yy / ys, 0, 1) ** 1.2) * (yy < ys + 4 * ink.u)      # v9: a real grey sky strip
        ink.T += cv2.GaussianBlur((sk * np.ones((1, W), np.float32)).astype(np.float32), (0, 0), 2.0 * ink.u)
        torn_edge(ink, [0, W], [ys, ys + 6 * ink.u], tone=0.0, depth_px=10.0, tag='skyst', seed=3, dashes=False)
        return
    if CLEAN:                                   # clean: plain paper sky, only a faint soft band near the top
        yy = np.arange(H, dtype=np.float32)[:, None]
        ink.T += (np.clip(1 - yy / (H * 0.22), 0, 1) ** 2 * 0.05) * np.ones((1, W), np.float32)
        return
    ink.begin(1e9)
    ink.inkwash([(-60, -60), (W + 60, -60), (W + 60, H * 0.30), (-60, H * 0.27)], 0.07, tag='sky', glob=True, streak=True, edge=0.4, wob=8)
    for k, (y, a) in enumerate(((0.10, 0.10), (0.17, 0.12), (0.25, 0.10))):
        xs = np.linspace(-50, W + 50, 40)
        ink.inkwash(np.vstack([np.c_[xs, H * y + 6 * np.sin(xs / 90 + k)], np.c_[xs[::-1], H * y + 18 + 5 * np.sin(xs[::-1] / 70 + k)]]),
                    a, tag='cl%d' % k, glob=True, streak=True, edge=0.6, wob=10)
    commit(ink)

def mountains(ink, cam, z=14000.0):
    if CLEAN: return mountains_clean(ink, cam, z)
    ink.begin(1e8)
    peaks = [(-6500, 1500, 4200), (1500, 2000, 4800), (9000, 1600, 4300)]
    for k, (px, h, hw) in enumerate(peaks):
        xs = np.linspace(px - hw * 1.6, px + hw * 1.6, 60)
        rg = np.random.default_rng(k + 3)
        ys = h * np.clip(1 - np.abs(xs - px) / hw, 0, 1) ** 1.25 + 120 * np.sin(xs / 260 + k) * (1 - np.abs(xs - px) / (hw * 1.6)) + 40 * rg.standard_normal(60).cumsum() / 10
        ys = np.maximum(ys, 0)
        ridge = P3(cam, np.c_[xs, ys, np.full(60, z)])
        foot = P3(cam, [[xs[-1], -50, z], [xs[0], -50, z]])
        poly = np.vstack([ridge, foot]).astype(np.float32)
        ink.inkwash(poly, 0.09 + 0.03 * (k == 1), tag='mt%d' % k, glob=True, edge=1.0, wob=3)
        pline(ink, ridge, 1.8, 0.7, 1.4, 'mtr%d' % k)
        # shadow side: hatching right of the peak
        sh = np.vstack([P3(cam, np.c_[xs[xs >= px], ys[xs >= px], np.full((xs >= px).sum(), z)]), P3(cam, [[px, 0, z]])]).astype(np.float32)
        if len(sh) > 3: ink.hatch_poly(sh, 1.0, 7.0, w=1.2, alpha=0.32, tag='mth%d' % k, jitter=0.8, gap=0.25)
        # a few gullies
        for j in range(4):
            gx = px + rg.uniform(-0.6, 0.6) * hw; gy = h * max(0.0, 1 - abs(gx - px) / hw) ** 1.25 * 0.85
            pline(ink, P3(cam, [[gx, gy, z], [gx + rg.uniform(-120, 120), gy * 0.45, z]]), 1.2, 0.4, 1.4, 'mg%d%d' % (k, j))
    commit(ink)

def mountains_clean(ink, cam, z=14000.0):
    """v10 (like the reference): a broad soft-grey range behind the town - two big peaks and a lower, slightly darker
    line of hills in front of them, thin graphite ridge lines, a few light strokes running down from the tops"""
    W, H = ink.W, ink.H
    ink.begin(1e8)
    layers = [(z, [(-7000, 1750, 6800), (1500, 2250, 6400), (9500, 1900, 6600)], 0.24, 0),
              (z - 1500, [(-9500, 900, 5200), (-2600, 1150, 5600), (5200, 1000, 5200), (11500, 1200, 5000)], 0.31, 1)]
    for li, (zz, peaks, base, lk) in enumerate(layers):
        for k, (px, h, hw) in enumerate(peaks):
            rg = np.random.default_rng(31 + 7 * li + k)
            xs = np.linspace(px - hw * 1.5, px + hw * 1.5, 110)
            d = np.abs(xs - px) / hw
            ys = h * np.clip(1 - d, 0, 1) ** 1.15 + (110 * np.sin(xs / 420 + k) + 60 * np.sin(xs / 150 + 2 * k)) * np.clip(1 - d / 1.5, 0, 1)
            ys = np.maximum(ys, 0)
            ridge = P3(cam, np.c_[xs, ys, np.full(110, zz)])
            foot = P3(cam, [[xs[-1], -50, zz], [xs[0], -50, zz]])
            poly = np.vstack([ridge, foot]).astype(np.float32)
            m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
            if m.max() <= 0: continue
            top = float(ridge[:, 1].min()); bot = float(foot[:, 1].max())
            yy = np.arange(H, dtype=np.float32)[:, None]
            grad = np.clip((yy - top) / max(1.0, bot - top), 0, 1)
            sh = np.zeros_like(m); right = xs >= px                     # shadow side (right of the peak)
            shp = np.vstack([P3(cam, np.c_[xs[right], ys[right], np.full(right.sum(), zz)]), P3(cam, [[px - 0.12 * hw, -50, zz]])]).astype(np.float32)
            cv2.fillPoly(sh, [np.round(shp).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
            tone = m * (base + 0.06 * (1 - grad)) + cv2.GaussianBlur(sh, (0, 0), 5 * ink.u) * m * 0.10
            # each range covers what is behind it (it is its own sheet of paper)
            ink.T = ink.T * (1 - m) + np.minimum(ink.T, 0.02) * m
            ink.T += cv2.GaussianBlur(tone, (0, 0), 1.5 * ink.u)
            pline(ink, ridge, 1.5, 0.62, 0.4, 'mtr%d_%d' % (li, k))
            pk = int(np.argmax(ys))
            for j in range(5 if li == 0 else 3):                         # strokes running down the slopes
                i0 = int(np.clip(pk + rg.integers(-14, 15), 2, 107)); gx = xs[i0]; gy = ys[i0] * rg.uniform(0.80, 0.97)
                dx = rg.uniform(120, 520) * (1 if j % 2 else -1)
                q = [[gx, gy, zz], [gx + dx * 0.45, gy * 0.72, zz], [gx + dx, gy * rg.uniform(0.35, 0.5), zz]]
                pline(ink, P3(cam, q), 1.1, 0.38, 0.5, 'mg%d_%d_%d' % (li, k, j))
    commit(ink)

def paper_foreground(ink, cam=None, y0=0.918, tone=(0.50, 0.92), seed=11):
    """v10 (like the reference): the torn dark-grey watercolour strip along the bottom of an outdoor picture, with a
    lighter torn band above it - sheets of paper laid over the drawing. Call it last (over=...)."""
    W, H, u = ink.W, ink.H, ink.u
    rg = np.random.default_rng(seed)
    xx = np.linspace(-20, W + 20, int(W / (6 * u)) + 2)
    for k, (yf, tn) in enumerate(((y0, tone[0]), (y0 + 0.043, tone[1]))):
        yb = H * yf + sum(a * np.interp(xx, np.linspace(-20, W + 20, n), rg.normal(0, 1, n)) for a, n in ((6 * u, 14), (2.6 * u, 60), (1.0 * u, 240)))
        poly = np.vstack([np.c_[xx, yb], [[W + 20, H + 20], [-20, H + 20]]])
        m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        # the sheet hides the drawing under it
        for nm in ('P', 'B', 'C', 'WA', 'D', 'IW'):
            setattr(ink, nm, getattr(ink, nm) * (1 - m))
        mott = cv2.resize(cv2.GaussianBlur(rg.standard_normal((H // 24 + 2, W // 24 + 2)).astype(np.float32), (0, 0), 1.6), (W, H))
        mott = mott / (np.abs(mott).max() + 1e-6)
        ink.T = ink.T * (1 - m) + m * tn * (1.0 + 0.22 * mott)
        yy = np.arange(H, dtype=np.float32)[:, None]; edge_y = np.interp(np.arange(W, dtype=np.float32), xx, yb)[None, :]
        dist = yy - edge_y
        ink.WH = np.maximum(ink.WH * (1 - m), np.exp(-np.abs(dist + 2.0 * u) / (1.8 * u)) * 0.9)          # white torn lip
        ink.C += np.exp(-np.clip(-dist - 3 * u, 0, None) / (4.0 * u)) * (dist < -3 * u) * 0.10             # its shadow on the drawing above
        la = Layer(W, H); x = -10.0                                                                        # dashes of torn fibre along the edge
        while x < W:
            L = rg.uniform(5, 15) * u
            y0_ = float(np.interp(x, xx, yb)) + rg.normal(0, 1.0 * u) + 5 * u; y1_ = float(np.interp(x + L, xx, yb)) + rg.normal(0, 1.0 * u) + 5 * u
            la.p.setStrokeWidth(float(rg.uniform(1.2, 2.2) * u)); la.p.setAlphaf(float(rg.uniform(0.45, 0.85)))
            la.c.drawLine(float(x), y0_, float(x + L), y1_, la.p)
            x += L + rg.uniform(3, 9) * u
        ink.P = np.maximum(ink.P, la.a() * 0.9)

# ------------------------------------------------------------------ apartment blocks
def apartments(ink, cam, z=6500.0, x0=-7000, x1=7500, seed=5, out_w=3.2):
    rg = np.random.default_rng(seed)
    x = x0; bi = 0
    while x < x1:
        w = rg.uniform(700, 1000); h = rg.uniform(800, 1150)
        if rg.random() < 0.25: x += rg.uniform(80, 260); continue
        ink.begin(5e7 - bi)
        q = quad(cam, x, 0, x + w, h, z)
        ink.sil(q); ink.inkwash(q, 0.10, tag='apw%d' % bi, edge=0.8, wob=2)
        rect_lines(ink, q, 'ap%d' % bi, 1.9, 0.85, 0.6)
        pline(ink, quad(cam, x - 8, h - 22, x + w + 8, h, z)[[3, 2]], 2.2, 0.8, 0.5, 'apr%d' % bi)          # roof ledge
        # right side in shadow: vertical hatching in the right fifth
        sq = quad(cam, x + w * 0.82, 0, x + w, h - 22, z)
        ink.hatch_poly(sq, 1.57, 6.5, w=1.2, alpha=0.32, tag='aps%d' % bi, jitter=0.5, gap=0.1)
        cols = max(3, int(w // 160)); rows = max(4, int((h - 200) // 170))
        for r in range(rows):
            for c in range(cols):
                wx = x + 60 + c * (w - 120) / cols + ((w - 120) / cols - 90) / 2; wy = 220 + r * (h - 320) / rows
                wq = quad(cam, wx, wy, wx + 90, wy + 110, z - 1)
                rect_lines(ink, wq, 'aw%d_%d_%d' % (bi, r, c), 1.3, 0.7, 0.4)
                if rg.random() < 0.35: ink.hatch_poly(wq, 0.8, 4.0, w=1.0, alpha=0.45, tag='awh%d_%d_%d' % (bi, r, c), jitter=0.4)
                else: pline(ink, quad(cam, wx + 45, wy + 3, wx + 45, wy + 107, z - 1)[[0, 2]], 1.0, 0.5, 0.3, 'awm%d_%d_%d' % (bi, r, c))
        if rg.random() < 0.6:   # double entrance door
            dx = x + w * rg.uniform(0.3, 0.6)
            dq = quad(cam, dx, 0, dx + 170, 230, z - 1); rect_lines(ink, dq, 'ad%d' % bi, 1.6, 0.8)
            pline(ink, quad(cam, dx + 85, 0, dx + 85, 228, z - 1)[[0, 2]], 1.3, 0.7, 0.3, 'adm%d' % bi)
        if rg.random() < 0.5:   # rooftop antenna / box
            ax = x + w * rg.uniform(0.2, 0.8)
            pline(ink, P3(cam, [[ax, h, z], [ax, h + 180, z]]), 1.6, 0.8, 0.3, 'an%d' % bi)
            pline(ink, P3(cam, [[ax - 45, h + 140, z], [ax + 45, h + 140, z]]), 1.4, 0.7, 0.3, 'ab%d' % bi)
        ink.end(out_w=out_w, tag='apt%d' % bi, rain=False, shadow=False)
        x += w + rg.uniform(10, 120); bi += 1

# ------------------------------------------------------------------ house
def house(ink, cam, x=350.0, z=2300.0, w=820.0, h=300.0):
    ink.begin(4e7)
    xL, xR = x - w / 2, x + w / 2
    wall = quad(cam, xL, 0, xR, h, z)
    roof = P3(cam, [[xL - 55, h, z - 2], [xR + 55, h, z - 2], [xR - 60, h + 150, z - 2], [xL + 60, h + 150, z - 2]])
    chim = quad(cam, x + 120, h + 90, x + 175, h + 220, z - 3)
    for poly in (wall, roof, chim): ink.sil(poly)
    ink.inkwash(wall, 0.05, tag='hww', bloom=False); ink.inkwash(roof, 0.16, tag='hrw', edge=1.0, wob=2)
    rect_lines(ink, wall, 'hwall', 2.0, 0.85); pline(ink, np.vstack([roof, roof[:1]]), 2.2, 0.9, 0.6, 'hroof')
    rect_lines(ink, chim, 'hch', 1.8, 0.85); ink.hatch_poly(chim, 1.2, 5, w=1.1, alpha=0.4, tag='hchh')
    # shingles: wavy rows
    for r in range(1, 7):
        f = r / 7.0; yy = h + 150 * f; inset = 55 - 115 * f
        xs = np.linspace(xL - inset + 6, xR + inset - 6, 70)
        pline(ink, P3(cam, np.c_[xs, yy + 3.5 * np.sin(xs / 9.0), np.full(70, z - 2.5)]), 1.1, 0.55, 0.6, 'sh%d' % r)
    # eaves shadow
    eq = quad(cam, xL, h - 22, xR, h, z - 0.5); ink.hatch_poly(eq, 0.2, 4, w=1.1, alpha=0.5, tag='heave')
    # door, windows with frames + sills + panes, siding
    dq = quad(cam, x - 60, 0, x + 5, 175, z - 1); rect_lines(ink, dq, 'hd', 2.0, 0.85)
    rect_lines(ink, quad(cam, x - 52, 95, x - 3, 165, z - 1.2), 'hdp', 1.2, 0.6)
    k_ = P3(cam, [[x - 8, 90, z - 1.5]])[0]; pline(ink, [k_ - [3, 0], k_ + [3, 0]], 3.0, 0.9, 0.2, 'hknob')
    for k, (wx0, wx1) in enumerate(((xL + 60, xL + 200), (x + 70, x + 230))):
        wq = quad(cam, wx0, 110, wx1, 210, z - 1); rect_lines(ink, wq, 'hwin%d' % k, 2.0, 0.85)
        rect_lines(ink, quad(cam, wx0 + 8, 118, wx1 - 8, 202, z - 1.2), 'hwi%d' % k, 1.2, 0.6)
        pline(ink, P3(cam, [[(wx0 + wx1) / 2, 118, z - 1.3], [(wx0 + wx1) / 2, 202, z - 1.3]]), 1.3, 0.7, 0.3, 'hwm%d' % k)
        pline(ink, P3(cam, [[wx0 + 8, 160, z - 1.3], [wx1 - 8, 160, z - 1.3]]), 1.3, 0.7, 0.3, 'hwh%d' % k)
        pline(ink, P3(cam, [[wx0 - 12, 104, z - 2], [wx1 + 12, 104, z - 2]]), 2.4, 0.85, 0.3, 'hws%d' % k)
        ink.hatch_poly(quad(cam, wx0 + 8, 160, wx1 - 8, 202, z - 1.2), 0.7, 5, w=1.0, alpha=0.35, tag='hwg%d' % k, gap=0.3)
    rg = np.random.default_rng(9)
    for r in range(1, 12):
        yy = 20 * r; xx = xL + rg.uniform(0, 40)
        while xx < xR - 20:
            L = rg.uniform(70, 200)
            if not (x - 65 < xx < x + 10 and yy < 180):
                pline(ink, P3(cam, [[xx, yy, z - 0.5], [min(xR - 5, xx + L), yy, z - 0.5]]), 1.0, 0.3, 1.0, 'sd%d_%d' % (r, int(xx)))
            xx += L + rg.uniform(30, 80)
    ink.end(out_w=3.8, tag='house', rain=False)

# ------------------------------------------------------------------ tree (procedural, realistic)
def tree(ink, cam, x=-1150.0, z=1900.0, h=540.0, t=0.0, seed=4):
    rg = np.random.default_rng(seed)
    sway = 4.0 * math.sin(t * 1.1)
    ink.begin(3e7)
    sc = cam.scale_at(np.array([x, h / 2, z]))
    base = P3(cam, [[x, 0, z]])[0]
    S = lambda dx, dy: np.array([base[0] + dx * sc, base[1] - dy * sc])
    branches = []
    def grow(p, ang, L, wd, depth):
        q = p + L * np.array([math.sin(ang), math.cos(ang)])
        branches.append((p, q, wd, wd * 0.62, depth))
        if depth >= 4 or L < 30: return q
        n = 2 if depth < 2 else int(rg.integers(2, 4))
        for k in range(n):
            grow(q, ang + rg.uniform(-0.75, 0.75) + (k - (n - 1) / 2) * 0.35, L * rg.uniform(0.62, 0.78), wd * 0.62, depth + 1)
        return q
    trunk_top = np.array([0.0, h * 0.42])
    branches.append((np.array([0.0, 0.0]), trunk_top, 24.0, 18.0, 0))
    for k in range(3):
        grow(trunk_top, (k - 1) * 0.55 + rg.uniform(-0.1, 0.1), h * 0.26, 14.0, 1)
    tips = [b[1] for b in branches if b[4] >= 3] or [trunk_top]
    # crown = union of leaf clumps around the branch tips
    clumps = []
    for tp in tips:
        for _ in range(2):
            c = tp + rg.normal(0, 18, 2) + np.array([sway * (tp[1] / h), 0])
            clumps.append((c, rg.uniform(48, 74)))
    W, H = ink.W, ink.H
    mask = np.zeros((H, W), np.uint8)
    for c, r in clumps:
        cc = S(*c); rr = r * sc
        th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        bump = 1 + 0.08 * np.sin(th * 7 + c[0]) + 0.05 * np.sin(th * 13 + c[1])
        poly = np.c_[cc[0] + rr * bump * np.cos(th), cc[1] + rr * 0.86 * bump * np.sin(th)].astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # branches visible below/inside the crown
    for i, (p, q, w0, w1, d) in enumerate(branches):
        a, b = S(*p), S(*q); n = b - a; n = np.array([-n[1], n[0]]) / (np.linalg.norm(n) + 1e-6)
        poly = np.array([a + n * w0 * sc / 2, b + n * w1 * sc / 2, b - n * w1 * sc / 2, a - n * w0 * sc / 2], np.float32)
        ink.sil(poly)
        if d <= 1:
            ink.fill(poly, math.atan2(b[1] - a[1], b[0] - a[0]), spacing=3.5, alpha=0.55, w=1.5, tag='bkf%d' % i)
            pline(ink, [a + n * w0 * sc / 2, b + n * w1 * sc / 2], 1.8, 0.85, 0.8, 'bkl%d' % i)
            pline(ink, [a - n * w0 * sc / 2, b - n * w1 * sc / 2], 1.8, 0.85, 0.8, 'bkr%d' % i)
        else:
            pline(ink, [a, b], max(1.2, w0 * sc * 0.6), 0.8, 0.8, 'bk%d' % i)
    # roots flaring into the ground
    for k in (-1, 1):
        pline(ink, [S(k * 12, 18), S(k * 30, 0)], 1.8, 0.8, 0.6, 'rt%d' % k)
    for ci, c in enumerate(cs):
        poly = c[:, 0, :].astype(np.float32)
        ink.sil(poly)
        ink.inkwash(poly, 0.20, tag='tcw%d' % ci, edge=1.1, wob=4)
        pline(ink, np.vstack([poly[::3], poly[:1]]), 1.8, 0.85, 1.2, 'tco%d' % ci)
    # each clump: shaded underside (hatching), scalloped leaf edge, leaf texture marks
    for k, (c, r) in enumerate(clumps):
        cc = S(*c); rr = r * sc
        th = np.linspace(0.15 * math.pi, 0.95 * math.pi, 18)
        und = np.c_[cc[0] + rr * 0.95 * np.cos(th), cc[1] + rr * 0.80 * np.sin(th)]
        und = np.vstack([und, [cc[0] - rr * 0.6, cc[1] + rr * 0.15], [cc[0] + rr * 0.8, cc[1] + rr * 0.05]]).astype(np.float32)
        ink.hatch_poly(und, 0.85, 5.0, w=1.1, alpha=0.38, tag='tuh%d' % k, jitter=0.7, gap=0.2)
        pts = []
        for a in np.linspace(0.05 * math.pi, 0.95 * math.pi, 9):
            for s in np.linspace(-0.12, 0.12, 4):
                pts.append([cc[0] + rr * 0.9 * math.cos(a + s), cc[1] + rr * 0.78 * math.sin(a + s) - 4 * abs(math.sin(s * 25))])
        pline(ink, pts, 1.3, 0.7, 0.6, 'tsc%d' % k)
        for j in range(10):
            a = rg.uniform(0, 2 * math.pi); d = rr * rg.uniform(0.15, 0.85)
            p = cc + np.array([math.cos(a) * d, math.sin(a) * d * 0.8]); s_ = rg.uniform(3, 6) * ink.u
            pline(ink, [p, p + [s_, -s_ * 0.6], p + [s_ * 2, 0]], 1.1, 0.55, 0.3, 'lf%d_%d' % (k, j))
    ink.end(out_w=3.8, tag='tree', rain=False)

# ------------------------------------------------------------------ street furniture
def lamp(ink, cam, x=520.0, z=-60.0):
    ink.begin(-40)
    sc = cam.scale_at(np.array([x, 200, z])); b = P3(cam, [[x, 0, z]])[0]
    S = lambda dx, dy: np.array([b[0] + dx * sc, b[1] - dy * sc])
    pole = np.array([S(-5, 0), S(-4, 380), S(4, 380), S(5, 0)], np.float32)
    arm = np.array([S(-3, 376), S(6, 410), S(40, 432), S(80, 436), S(80, 428), S(42, 424), S(10, 404), S(3, 380)], np.float32)
    head = np.array([S(60, 438), S(108, 440), S(118, 426), S(64, 424)], np.float32)
    base_ = np.array([S(-10, 0), S(-8, 30), S(8, 30), S(10, 0)], np.float32)
    for p in (pole, arm, head, base_): ink.sil(p)
    ink.fill(pole, math.pi / 2, spacing=3.0, alpha=0.6, w=1.4, tag='lpf')
    for k, p in enumerate((pole, arm, head, base_)): pline(ink, np.vstack([p, p[:1]]), 1.8, 0.9, 0.5, 'lp%d' % k)
    ink.hatch_poly(head, 0.3, 3.0, w=1.1, alpha=0.6, tag='lph')
    pline(ink, [S(46, 444), S(46, 456)], 1.4, 0.8, 0.2, 'lpa')
    ink.end(out_w=4.0, tag='lamp', rain=False)

def wire_bin(ink, cam, x=-560.0, z=-40.0):
    ink.begin(-30)
    sc = cam.scale_at(np.array([x, 50, z])); b = P3(cam, [[x, 0, z]])[0]
    S = lambda dx, dy: np.array([b[0] + dx * sc, b[1] - dy * sc])
    body = np.array([S(-26, 0), S(-30, 95), S(30, 95), S(26, 0)], np.float32)
    ink.sil(body); ink.inkwash(body, 0.08, tag='binw', bloom=False)
    pline(ink, np.vstack([body, body[:1]]), 1.8, 0.9, 0.5, 'bin')
    pline(ink, [S(-32, 95), S(-30, 100), S(30, 100), S(32, 95)], 2.2, 0.9, 0.3, 'binrim')
    for k in range(9):                                      # wire mesh: diagonal lattice
        u = -26 + k * 6.5
        pline(ink, [S(u, 4), S(u + 14, 90)], 1.0, 0.55, 0.3, 'bm1%d' % k)
        pline(ink, [S(u + 14, 4), S(u, 90)], 1.0, 0.55, 0.3, 'bm2%d' % k)
    for yy in (20, 50, 80): pline(ink, [S(-28, yy), S(28, yy)], 1.2, 0.7, 0.3, 'bh%d' % yy)
    post = np.array([S(-48, 0), S(-48, 115), S(-40, 115), S(-40, 0)], np.float32)
    ink.sil(post); ink.fill(post, math.pi / 2, spacing=3, alpha=0.6, w=1.3, tag='bpf'); pline(ink, np.vstack([post, post[:1]]), 1.6, 0.9, 0.4, 'bpo')
    ink.end(out_w=4.0, tag='bin', rain=False)

def birds(ink, t, n=4):
    W, H = ink.W, ink.H; u = ink.u
    ink.begin(1e9)
    for k, (bx, by, sp, s) in enumerate(((0.62, 0.11, 30, 1.0), (0.66, 0.15, 26, 0.85), (0.70, 0.12, 34, 0.9), (0.69, 0.19, 24, 0.7))[:n]):
        x = (bx * W + sp * t * u) % (W + 200 * u) - 100 * u; y = by * H + 5 * u * math.sin(t * 1.4 + k)
        f = math.sin(t * 8 + k * 1.9); s_ = 22 * u * s; wy = s_ * (0.15 + 0.45 * f)
        ink.ribbon(ink.Lp, np.array([(x - s_, y - wy), (x - s_ * 0.45, y - wy * 0.25 - 2 * u), (x, y)], np.float32), 2.6, 0.85, wob=0.5, tag='bd%da' % k)
        ink.ribbon(ink.Lp, np.array([(x, y), (x + s_ * 0.45, y - wy * 0.25 - 2 * u), (x + s_, y - wy)], np.float32), 2.6, 0.85, wob=0.5, tag='bd%db' % k)
    commit(ink)

# ------------------------------------------------------------------ ground: verge, road, kerb, pavement
def ground(ink, cam):
    ink.begin(1e8)
    W = ink.W
    xs = np.linspace(-3000, 3000, 50)
    L = lambda z, w=2.0, a=0.75, tg='g': pline(ink, P3(cam, np.c_[xs, np.zeros(50), np.full(50, z)]), w, a, 1.6, tg)
    # far verge (grass) line, road edges, kerb, pavement front edge
    L(900, 1.6, 0.6, 'gv'); L(620, 2.2, 0.8, 'rb1'); L(610, 1.4, 0.5, 'rb2')
    L(-10, 2.4, 0.85, 'kb1'); L(-22, 1.6, 0.6, 'kb2')
    L(-330, 2.2, 0.8, 'pf')
    # pavement slab joints (receding)
    for k, x in enumerate(np.arange(-2600, 2600, 240.0)):
        pline(ink, P3(cam, [[x, 0, -22], [x - 60, 0, -330]]), 1.3, 0.55, 0.6, 'sj%d' % k)
    # road texture: a few horizontal scuffs
    rg = np.random.default_rng(3)
    for k in range(18):
        xx = rg.uniform(-2600, 2400); zz = rg.uniform(20, 600)
        pline(ink, P3(cam, [[xx, 0, zz], [xx + rg.uniform(80, 260), 0, zz]]), 1.0, 0.3, 1.0, 'rs%d' % k)
    # foreground verge band with wash
    ink.inkwash(np.vstack([P3(cam, np.c_[xs, np.zeros(50), np.full(50, -330)]), [[W + 50, ink.H + 50], [-50, ink.H + 50]]]).astype(np.float32),
                0.22, tag='fv', glob=True, streak=True, edge=1.0, wob=6)
    # grass tufts along both verges
    for k in range(40):
        xx = rg.uniform(-2400, 2400); zz = rg.choice([rg.uniform(900, 1100), rg.uniform(-420, -340)])
        b = P3(cam, [[xx, 0, zz]])[0]; s_ = cam.scale_at(np.array([xx, 0, zz]))
        for j in range(4):
            a = (j - 1.5) * 0.35
            pline(ink, [b + [j * 2.0, 0], b + [j * 2.0 + math.sin(a) * 10 * s_, -12 * s_]], 1.1, 0.55, 0.3, 'gt%d_%d' % (k, j))
    commit(ink)
