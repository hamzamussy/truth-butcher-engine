"""scene3d.py - tiny 3D layer: camera, hull silhouettes, ring-wrapped hatching (3D under 2D page)."""
import numpy as np, cv2, math
from tbink import round_poly

RADK = 1.0
LIGHT = np.array([-0.5, 0.8, -0.45]); LIGHT /= np.linalg.norm(LIGHT)

import os as _os
_CLEAN = _os.environ.get('TB_CLEAN', '1') == '1'

class Cam:
    def __init__(self, W, H, target=(0, 95, 0), yaw=25, pitch=7, dist=700, f=1800, shake=(0, 0)):
        self.W, self.H, self.f = W, H, f * W / 1920.0
        self.t = np.array(target, float)
        y, p = math.radians(yaw), math.radians(pitch)
        self.pos = self.t + dist * np.array([math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)])
        fw = self.t - self.pos; fw /= np.linalg.norm(fw)
        rt = np.cross([0, 1, 0], fw); rt /= np.linalg.norm(rt)
        up = np.cross(fw, rt)
        self.R = np.array([rt, up, fw])
        self.cx, self.cy = W / 2 + shake[0], H * 0.54 + shake[1]
    def proj(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        c = (P - self.pos) @ self.R.T
        z = np.maximum(c[:, 2], 20)
        x = self.cx + self.f * c[:, 0] / z; y = self.cy - self.f * c[:, 1] / z
        k = self.W / 1920.0
        if _CLEAN: return np.c_[x, y], z               # clean mode: straight lines stay straight (no page wobble)
        x = x + k * (7 * np.sin(y * 0.011 / k + 1.3) + 4 * np.sin(x * 0.0063 / k + y * 0.004 / k + 2.1))
        y = y + k * (6 * np.sin(x * 0.009 / k + 0.4) + 3 * np.sin(x * 0.004 / k - y * 0.007 / k + 1.7))
        return np.c_[x, y], z
    def scale_at(self, P): return self.f / self.proj(P)[1][0]
    def view(self, P): return self.pos - P

def sphere_pts(n=70):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)]
SP = sphere_pts()

def hull2d(xy):
    h = cv2.convexHull(np.asarray(xy, np.float32).reshape(-1, 1, 2))
    return h[:, 0, :]

def basis(a):
    a = a / (np.linalg.norm(a) + 1e-9)
    t = np.array([0, 0, 1.0]) if abs(a[1]) > 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t); u /= np.linalg.norm(u); v = np.cross(a, u)
    return u, v

def arcs(pts, mask):
    out, cur = [], []
    for p, m in zip(pts, mask):
        if m: cur.append(p)
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    return [np.array(c) for c in out if len(c) > 2]

# ---------------------------------------------------------------- solids
def solid_cap(cam, p0, p1, r0, r1, flat=False):
    p0, p1 = np.array(p0, float), np.array(p1, float); r0, r1 = r0 * RADK, r1 * RADK
    if flat:
        a = p1 - p0; u, v = basis(a); th = np.linspace(0, 6.283, 24, endpoint=False)
        ring = lambda p, r: p + r * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))
        pts = np.vstack([ring(p0, r0), ring(p1, r1)])
    else:
        pts = np.vstack([p0 + SP * r0, p1 + SP * r1])
    xy, z = cam.proj(pts)
    return dict(kind='cap', p0=p0, p1=p1, r0=r0, r1=r1, poly=hull2d(xy), z=float(z.mean()))

def solid_ell(cam, c, rad):
    c, rad = np.array(c, float), np.array(rad, float) * RADK
    xy, z = cam.proj(c + SP * rad)
    return dict(kind='ell', c=c, rad=rad, poly=hull2d(xy), z=float(z.mean()))

def solid_poly(cam, pts, faces):
    pts = np.array(pts, float)
    xy, z = cam.proj(pts)
    return dict(kind='poly', pts=pts, faces=faces, xy=xy, poly=hull2d(xy), z=float(z.mean()))

def box(cam, c, size, rot=0):
    sx, sy, sz = np.array(size) / 2
    P = np.array([[x, y, z] for y in (-1, 1) for z in (-1, 1) for x in (-1, 1)], float) * [sx, sy, sz]
    if rot:
        cr, sr = math.cos(rot), math.sin(rot); P = P @ np.array([[cr, 0, -sr], [0, 1, 0], [sr, 0, cr]]).T
    P += c
    # index = y*4 + z*2 + x  (y,z,x in 0/1)
    I = lambda x, y, z: y * 4 + z * 2 + x
    faces = [[I(0, 0, 0), I(1, 0, 0), I(1, 1, 0), I(0, 1, 0)], [I(0, 0, 1), I(1, 0, 1), I(1, 1, 1), I(0, 1, 1)],
             [I(0, 0, 0), I(0, 0, 1), I(0, 1, 1), I(0, 1, 0)], [I(1, 0, 0), I(1, 0, 1), I(1, 1, 1), I(1, 1, 0)],
             [I(0, 1, 0), I(1, 1, 0), I(1, 1, 1), I(0, 1, 1)], [I(0, 0, 0), I(1, 0, 0), I(1, 0, 1), I(0, 0, 1)]]
    return solid_poly(cam, P, faces)

# ---------------------------------------------------------------- drawing
def _rings_cap(s, cam, ink, nmax=40):
    a = s['p1'] - s['p0']; L = np.linalg.norm(a)
    if L < 1e-3: return
    u, v = basis(a); a = a / L
    x0 = cam.proj(s['p0'])[0][0]; x1 = cam.proj(s['p1'])[0][0]
    scr = np.hypot(*(x1 - x0))
    nr = int(np.clip(scr / (5.0 * ink.u), 3, nmax))
    th = np.linspace(0, 6.283, 28)
    for i in range(nr):
        t = (i + 0.5) / nr
        c = s['p0'] + a * L * t; r = s['r0'] + (s['r1'] - s['r0']) * t
        n = np.outer(np.cos(th), u) + np.outer(np.sin(th), v); pts = c + r * n
        vis = (n * (cam.pos - pts)).sum(1) > 0
        lit = n @ LIGHT
        sh = vis & (lit < 0.15 - 0.5 * (i % 2) * 0.0)
        xy = cam.proj(pts)[0]
        for arc in arcs(xy, sh):
            ink.pencil_line(arc, w=1.5, alpha=0.7, wob=0.7, tag='rc%d%d' % (i, int(s['z']) % 31))
        if i % 3 == 1:   # faint construction ring on the lit side
            for arc in arcs(xy, vis & ~sh):
                ink.pencil_line(arc, w=0.9, alpha=0.18, wob=0.8, tag='rl%d' % i)
    # axial cross-hatch in the deepest shadow
    for k in range(5):
        thk = k * 6.283 / 5 + 0.3; n = math.cos(thk) * u + math.sin(thk) * v
        pts = np.array([s['p0'] + a * L * t + n * (s['r0'] + (s['r1'] - s['r0']) * t) for t in np.linspace(0.12, 0.88, 8)])
        if (n @ LIGHT) < -0.3 and n @ (cam.pos - pts[4]) > 0:
            ink.pencil_line(cam.proj(pts)[0], w=1.0, alpha=0.35, wob=0.8, tag='ax%d' % k)

def _rings_ell(s, cam, ink, nmax=32):
    c, rad = s['c'], s['rad']
    scr = (rad[1] * cam.scale_at(c)) * 2
    nr = int(np.clip(scr / (5.0 * ink.u), 3, nmax))
    th = np.linspace(0, 6.283, 30)
    for i in range(nr):
        ph = -1.25 + 2.5 * (i + 0.5) / nr
        pts = c + np.c_[rad[0] * np.cos(ph) * np.cos(th), rad[1] * np.sin(ph) + 0 * th, rad[2] * np.cos(ph) * np.sin(th)]
        n = np.c_[np.cos(ph) * np.cos(th) / rad[0], np.sin(ph) / rad[1] + 0 * th, np.cos(ph) * np.sin(th) / rad[2]]
        n /= np.linalg.norm(n, axis=1)[:, None]
        vis = (n * (cam.pos - pts)).sum(1) > 0
        sh = vis & ((n @ LIGHT) < 0.12)
        xy = cam.proj(pts)[0]
        for arc in arcs(xy, sh):
            ink.pencil_line(arc, w=1.5, alpha=0.7, wob=0.7, tag='re%d%d' % (i, int(s['z']) % 31))
        if i % 3 == 1:
            for arc in arcs(xy, vis & ~sh):
                ink.pencil_line(arc, w=0.9, alpha=0.18, wob=0.8, tag='rl%d' % i)

def loose_loop(ink, poly, tag, w=2.8, alpha=0.85, passes=3):
    """sketchy hand-drawn loop: several slightly different passes, overshoot, random start"""
    poly = np.asarray(poly, np.float32)
    if len(poly) < 3: return
    if len(poly) <= 12: poly = round_poly(poly, max_px=30 * ink.u)
    loop = resample(np.vstack([poly, poly[:1]]), 5 * ink.u)[:-1]
    if len(loop) < 4: return
    c = loop.mean(0)
    for k in range(passes):
        rg = ink.r(tag + 'll%d' % k)
        sc = 1 + rg.uniform(-0.035, 0.05)
        q = c + (loop - c) * sc + rg.normal(0, 1.6, 2) * ink.u
        q = np.roll(q, -rg.integers(0, len(q)), axis=0)
        ov = int(len(q) * rg.uniform(0.04, 0.16))
        q = np.vstack([q, q[:ov]]) if k == 0 else q[:int(len(q) * rg.uniform(0.6, 0.95))]
        ink.ribbon(ink.Lp, q, w * (1 if k == 0 else 0.8), alpha * (1 if k == 0 else 0.65), wob=3.2, tag=tag + 'lp%d' % k, step=5, ns=7)

def resample(pts, step):
    pts = np.asarray(pts, np.float32)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if d[-1] < 1e-3: return pts
    n = max(2, int(d[-1] / step) + 1); t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])]

def construction_ring(s, cam, ink, t=0.5, alpha=0.32):
    a = s['p1'] - s['p0']; L = np.linalg.norm(a)
    if L < 1e-3: return
    u, v = basis(a); a = a / L
    th = np.linspace(0, 6.283, 26)
    c = s['p0'] + a * L * t; r = s['r0'] + (s['r1'] - s['r0']) * t
    n = np.outer(np.cos(th), u) + np.outer(np.sin(th), v); pts = c + r * n
    vis = (n * (cam.pos - pts)).sum(1) > 0
    xy = cam.proj(pts)[0]
    for arc in arcs(xy, vis):
        ink.ribbon(ink.Lp, arc, 1.6, alpha, wob=1.5, tag='cr%d' % int(s['z']), step=5, ns=6)

def draw_solid(s, cam, ink, contour=True, ring=True, fill=True):
    poly = s['poly']; tg = 'sd%d' % (int(s['z'] * 7) % 997)
    if s['kind'] in ('cap', 'ell'):
        ext = np.ptp(poly, 0); el = ext.max() / max(ext.min(), 1)
        if s.get('joint'): return
        if s.get('round', s['kind'] == 'ell' and el < 1.35 and not s.get('fillme')):
            # round part (head, hands): white inside, scribbled loose circles
            loose_loop(ink, poly, tg, w=2.0, alpha=0.7, passes=2)
            rg = ink.r(tg + 'scrib'); c = poly.mean(0)
            for k in range(int(rg.integers(1, 4))):
                q = c + (poly - c) * rg.uniform(0.55, 0.95) + rg.normal(0, 0.08, 2) * ext
                loose_loop(ink, q, tg + 'sc%d' % k, w=1.3, alpha=0.38, passes=1)
            return
        ink.shade(poly, 0.35)
        if s.get('edge'):          # near-side limb: its own pencil contour so it reads over the body
            loose_loop(ink, poly, tg + 'edge', w=1.9, alpha=0.75, passes=2)
        if fill:
            if s['kind'] == 'cap':
                a = cam.proj(s['p1'])[0][0] - cam.proj(s['p0'])[0][0]
                ang = math.atan2(a[1], a[0]) if np.hypot(*a) > 4 else math.pi / 2
            else:
                ang = math.pi / 2 + 0.06
            ink.fill(poly, ang, spacing=3.3, alpha=0.82, w=2.2, tag=tg + 'fill')
    elif s['kind'] == 'poly':
        P, xy = s['pts'], s['xy']; cen = P.mean(0)
        for fi, f in enumerate(s['faces']):
            q = P[f]; n = np.cross(q[1] - q[0], q[2] - q[0]); n /= (np.linalg.norm(n) + 1e-9)
            if n @ (q.mean(0) - cen) < 0: n = -n
            if n @ (cam.pos - q.mean(0)) <= 0: continue
            fp = round_poly(xy[f], max_px=30 * ink.u)
            loose_loop(ink, fp, tg + 'f%d' % fi, w=2.2, alpha=0.65)
            lit = n @ LIGHT
            if fill:
                ink.fill(fp, math.pi / 2 + 0.05, spacing=6.5 if lit > 0.15 else 4.5, alpha=0.4 if lit > 0.15 else 0.55, w=1.8, tag=tg + 'ff%d' % fi, dark_center=False)
            if lit < 0.15:
                ink.cur_tone_poly(fp, 0.10)
