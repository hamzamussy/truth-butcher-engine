"""details.py - extra hand-drawn detail for objects and environment (same pencil/charcoal language).
Coordinates are world centimetres; every function draws into the CURRENT group of the Ink."""
import math, numpy as np
from scene3d import solid_cap, solid_ell, box, loose_loop
from tbink import rng_for

def _line(ink, cam, P, w=1.6, a=0.6, wob=1.6, tag='dl'):
    ink.pencil_line(cam.proj(np.asarray(P, float))[0], w=w, alpha=a, wob=wob, tag=tag)

def _rrect(ink, cam, x0, x1, y0, y1, z, tag, w=2.0, a=0.7):
    q = cam.proj(np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]))[0]
    loose_loop(ink, q, tag, w=w, alpha=a)
    return q

# ------------------------------------------------------------------ house
def chimney(cam):
    return box(cam, np.array([-140, 345, 470]), (56, 130, 56))

def house_extra(ink, cam):
    zf = 380.0
    rg = rng_for('house', 0, 2)
    # roof shingles: scalloped rows across the front slope (eave y240 z350 -> ridge y360 z560)
    for r in range(1, 6):
        f = r / 6.0; y = 240 + 120 * f; z = 350 + 210 * f
        xs = np.arange(-722, 62, 34.0)
        pts = []
        for x in xs:
            pts += [[x, y, z], [x + 17, y - 4.5, z - 8], [x + 34, y, z]]
        _line(ink, cam, pts, w=1.3, a=0.45, wob=2.2, tag='sh%d' % r)
    # door: two panels, knob, step slab
    _rrect(ink, cam, -412, -358, 85, 140, zf - 1, 'dp1', w=1.4, a=0.55)
    _rrect(ink, cam, -412, -358, 12, 72, zf - 1, 'dp2', w=1.4, a=0.55)
    q = cam.proj(np.array([[-362, 78, zf - 2]]))[0][0]
    ink.ribbon(ink.Lp, [q + [-3 * ink.u, 0], q + [0, -3 * ink.u], q + [3 * ink.u, 0], q + [0, 3 * ink.u], q + [-3 * ink.u, 0]], 2.2, 0.8, wob=0.6, tag='knob')
    _line(ink, cam, [[-440, 6, zf - 25], [-330, 6, zf - 25]], w=2.0, a=0.7, tag='step1')
    _line(ink, cam, [[-445, 0, zf - 30], [-325, 0, zf - 30]], w=2.0, a=0.7, tag='step2')
    # windows: cross mullions, sill, curtains
    for (x0, x1, tg) in ((-250, -90, 'w1'), (-600, -480, 'w2')):
        xm = (x0 + x1) / 2
        _line(ink, cam, [[xm, 102, zf - 1], [xm, 188, zf - 1]], w=1.5, a=0.6, tag=tg + 'v')
        _line(ink, cam, [[x0 + 3, 146, zf - 1], [x1 - 3, 146, zf - 1]], w=1.5, a=0.6, tag=tg + 'h')
        _line(ink, cam, [[x0 - 14, 96, zf - 4], [x1 + 14, 96, zf - 4]], w=2.2, a=0.75, tag=tg + 's')
        for side, xa in ((1, x0 + 4), (-1, x1 - 4)):
            pts = [[xa + side * 26 * math.sin(k / 6 * math.pi / 2) ** 1.4, 186 - 70 * k / 6, zf - 1] for k in range(7)]
            _line(ink, cam, pts, w=1.2, a=0.45, wob=1.2, tag=tg + 'c%d' % side)
    # siding: broken horizontal lap lines in patches
    for r in range(1, 12):
        y = 20 * r
        x = -680 + rg.uniform(0, 40)
        while x < 20:
            L = rg.uniform(60, 190)
            if rg.random() < 0.6 and not (-430 < x < -340 and y < 155):
                _line(ink, cam, [[x, y, zf - 0.5], [min(20, x + L), y + rg.normal(0, 1), zf - 0.5]], w=1.1, a=0.32, wob=1.8, tag='sd%d_%d' % (r, int(x)))
            x += L + rg.uniform(20, 70)
    # foundation band
    _line(ink, cam, [[-692, 16, zf - 2], [32, 16, zf - 2]], w=2.0, a=0.6, tag='fnd')

def bush_solids(cam, x=70, z=330):
    rg = np.random.default_rng(4); S = []
    for k in range(6):
        S.append(dict(solid_ell(cam, (x + rg.uniform(-55, 55), 30 + rg.uniform(0, 28), z + rg.uniform(-10, 10)), (rg.uniform(26, 38),) * 3), round=False))
    return S

def fence_solids(cam, x0=110, x1=560, z=330):
    S = []
    for k, x in enumerate(np.arange(x0, x1, 95.0)):
        S.append(solid_cap(cam, (x, 0, z), (x, 105, z), 5.0, 4.5, flat=True))
    S.append(solid_cap(cam, (x0 - 5, 70, z - 2), (x1, 70, z - 2), 3.4, 3.4, flat=True))
    S.append(solid_cap(cam, (x0 - 5, 35, z - 2), (x1, 35, z - 2), 3.4, 3.4, flat=True))
    return S

# ------------------------------------------------------------------ tree
def tree_extra(ink, cam, tree_solids):
    trunk = tree_solids[0]
    p0, p1 = trunk['p0'], trunk['p1']
    rg = rng_for('bark', 0, 3)
    for k in range(7):                                  # bark: wavy vertical lines
        u = -0.75 + 1.5 * k / 6
        pts = []
        for j in range(9):
            f = j / 8.0; c = p0 + (p1 - p0) * f; r = trunk['r0'] + (trunk['r1'] - trunk['r0']) * f
            pts.append(c + [u * r + rg.normal(0, 1.2), 0, -r * 0.9])
        _line(ink, cam, pts, w=1.3, a=0.5, wob=2.0, tag='bk%d' % k)
    for k in range(4):                                  # root flare
        a = (k - 1.5) * 0.5
        _line(ink, cam, [p0 + [math.sin(a) * 14, 14, -12], p0 + [math.sin(a) * 30, 0, -14]], w=1.6, a=0.6, tag='rt%d' % k)
    # leaf clumps: small scribbled loops just inside the canopy edge
    for s in tree_solids[3:]:
        c = s['c']; r = s['rad'][0]
        for k in range(7):
            a = rg.uniform(0, 6.283); rr = r * rg.uniform(0.55, 0.85)
            q = c + [math.cos(a) * rr, math.sin(a) * rr * 0.8, -r * 0.6]
            xy = cam.proj(np.array([q]))[0][0]; sz = rg.uniform(5, 9) * cam.scale_at(np.array(q)) * 0.9
            th = np.linspace(0, 6.6, 14)
            ink.ribbon(ink.Lp, np.c_[xy[0] + sz * np.cos(th) * (1 + 0.2 * np.sin(3 * th)), xy[1] + sz * 0.7 * np.sin(th)], 1.3, 0.5, wob=1.5, tag='lf%d' % k)

# ------------------------------------------------------------------ ground
def ground_extra(ink, cam, t):
    rg = rng_for('gx', 0, 7)
    # sidewalk: curb (double line) and slab joints where he walks
    for zz, w in ((-150, 2.0), (95, 2.6), (105, 1.8)):
        xs = np.linspace(-2500, 2500, 50)
        _line(ink, cam, np.c_[xs, np.zeros(50), np.full(50, zz)], w=w, a=0.62, wob=2.6, tag='cb%d' % zz)
    for k, x in enumerate(np.arange(-2400, 2400, 160.0)):
        x = x + rg.uniform(-8, 8)
        _line(ink, cam, [[x, 0, -150], [x + rg.uniform(-10, 10), 0, 95]], w=1.4, a=0.5, wob=1.5, tag='sj%d' % k)
    for k in range(6):                                   # cracks
        x = rg.uniform(-900, 900); z = rg.uniform(-120, 70)
        pts = [[x, 0, z]]
        for j in range(5): pts.append([pts[-1][0] + rg.uniform(8, 22), 0, pts[-1][2] + rg.uniform(-14, 14)])
        _line(ink, cam, pts, w=1.1, a=0.45, wob=0.6, tag='ck%d' % k)
    for k in range(45):                                  # pebbles
        x = rg.uniform(-1600, 1600); z = rg.uniform(-600, 120)
        q = cam.proj(np.array([[x, 0, z]]))[0][0]; r = rg.uniform(2.0, 5.0) * ink.u
        th = np.linspace(0, 6.6, 10)
        ink.ribbon(ink.Lp, np.c_[q[0] + r * np.cos(th), q[1] + r * 0.55 * np.sin(th)], 1.1, 0.55, wob=0.5, tag='pb%d' % k, over=False)
    for k in range(70):                                  # grass tufts on the verges
        x = rg.uniform(-1800, 1800)
        z = rg.uniform(-700, -170) if k % 3 else rg.uniform(110, 145)
        base = np.array([x, 0, z]); n = int(rg.integers(3, 6))
        for j in range(n):
            a = (j - (n - 1) / 2) * 0.35 + rg.normal(0, 0.1); h = rg.uniform(6, 14)
            _line(ink, cam, [base + [j * 1.5, 0, 0], base + [j * 1.5 + math.sin(a) * h * 0.6, h, 0]], w=1.2, a=0.55, wob=0.5, tag='tf%d_%d' % (k, j))

def skyline_windows(ink, camS, xs, w_, h_, zb, bi, rgb):
    cols = max(2, int(w_ // 70)); rows = max(2, int((h_ - 40) // 70))
    for r in range(rows):
        for c in range(cols):
            if rgb.random() < 0.25: continue
            wx0 = xs + 25 + c * (w_ - 50) / cols; wy0 = h_ - 35 - r * 70
            if wy0 < 50: continue
            q = camS.proj(np.array([[wx0, wy0, zb], [wx0 + 32, wy0, zb], [wx0 + 32, wy0 - 34, zb], [wx0, wy0 - 34, zb]]))[0]
            ink.pencil_line(np.vstack([q, q[:2]]), w=1.3, alpha=0.45, wob=1.6, tag='bw%d_%d_%d' % (bi, r, c))
    if rgb.random() < 0.4:                               # antenna / water tank
        ax = xs + w_ * rgb.uniform(0.2, 0.8)
        ink.pencil_line(camS.proj(np.array([[ax, h_, zb], [ax, h_ + 70, zb]]))[0], w=1.6, alpha=0.6, wob=1.0, tag='an%d' % bi)
        ink.pencil_line(camS.proj(np.array([[ax - 18, h_ + 50, zb], [ax + 18, h_ + 50, zb]]))[0], w=1.4, alpha=0.55, wob=1.0, tag='an2%d' % bi)

# ------------------------------------------------------------------ car
def car_extra(ink, cam, x, z, heading, t):
    y = 1.0 * math.sin(t * 9.0); zs = z - 86
    P = lambda px, py: [x + heading * px, py + y, zs]
    for pts, tg in (([P(40, 80), P(28, 116), P(-6, 118), P(-6, 80)], 'wf'), ([P(-14, 80), P(-14, 118), P(-60, 120), P(-108, 82)], 'wr')):
        loose_loop(ink, cam.proj(np.array(pts))[0], tg, w=1.8, alpha=0.7)
    for px in (-10, 78):
        _line(ink, cam, [P(px, 26), P(px, 76)], w=1.4, a=0.55, tag='seam%d' % px)
    for px in (20, -40):
        _line(ink, cam, [P(px, 62), P(px - heading * 0 - 14, 62)], w=2.0, a=0.7, tag='hd%d' % px)
    loose_loop(ink, cam.proj(np.array([P(200, 56), P(214, 56), P(214, 68), P(200, 68)]))[0], 'hl', w=1.6, alpha=0.7)
    loose_loop(ink, cam.proj(np.array([P(-200, 52), P(-214, 52), P(-214, 64), P(-200, 64)]))[0], 'tl', w=1.6, alpha=0.7)
    _line(ink, cam, [P(-216, 30), P(216, 30)], w=1.6, a=0.55, wob=2.0, tag='bump')
    for wx in (-130, 130):
        th = np.linspace(0.15, math.pi - 0.15, 14)
        _line(ink, cam, [P(wx + 42 * math.cos(a), 33 + 42 * math.sin(a)) for a in th], w=1.6, a=0.6, tag='arch%d' % wx)

# ------------------------------------------------------------------ props
def lamp_solids(cam, x=330, z=125):
    S = [solid_cap(cam, (x, 0, z), (x, 12, z), 9, 8),
         solid_cap(cam, (x, 10, z), (x, 255, z), 4.0, 3.0),
         solid_cap(cam, (x, 251, z), (x + 30, 266, z), 2.5, 2.3),
         dict(solid_ell(cam, (x + 41, 259, z), (13, 8, 10)), round=False)]
    return S

def bin_solids(cam, x=-300, z=125):
    return [solid_cap(cam, (x, 0, z), (x, 62, z), 16, 19, flat=True), dict(solid_ell(cam, (x, 64, z), (21, 4.5, 19)), round=False)]

def birds(ink, W, H, t):
    u = ink.u
    for k, (bx, by, sp, sc) in enumerate(((0.62, 0.16, 26, 1.0), (0.68, 0.12, 24, 0.85), (0.72, 0.19, 28, 0.75))):
        x = (bx * W + sp * t * u) % (W + 200 * u) - 100 * u; y = by * H + 6 * u * math.sin(t * 1.3 + k)
        flap = math.sin(t * 9 + k * 1.7)
        s = 28 * u * sc; wy = s * (0.15 + 0.45 * flap)
        ink.ribbon(ink.Lp, [(x - s, y - wy), (x - s * 0.45, y - wy * 0.3 - 2 * u), (x, y)], 2.6, 0.8, wob=0.6, tag='bd%da' % k)
        ink.ribbon(ink.Lp, [(x, y), (x + s * 0.45, y - wy * 0.3 - 2 * u), (x + s, y - wy)], 2.6, 0.8, wob=0.6, tag='bd%db' % k)
