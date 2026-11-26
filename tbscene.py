"""tbscene.py - shared helpers for Truth Butcher shots (v13 look)."""
import math, numpy as np, cv2
from tbink import Ink, to_u8, rng_for, round_poly, Layer
from scene3d import Cam, draw_solid, loose_loop, solid_cap, solid_ell, solid_poly, box, hull2d

W, H, FPS = 1920, 1080, 24

def group(ink, cam, solids, tag, wash=0.07, extra=None, out_w=None):
    """one object = one silhouette, charcoal fill, loose pencil, burgundy crayon outline"""
    for s in sorted(solids, key=lambda s: -s['z']): ink.sil(s['poly'])
    for s in sorted(solids, key=lambda s: -s['z']): draw_solid(s, cam, ink)
    for i, s in enumerate(solids):
        if wash: ink.inkwash(s['poly'], wash, tag=tag + 'w%d' % i, bloom=False, edge=0.7, wob=3)
    if extra: extra()
    if out_w: ink.end(out_w=out_w, tag=tag)
    else: ink.end(tag=tag)

def flat(ink, poly, tag, angle=math.pi / 2 + 0.05, spacing=4.0, alpha=0.6, wash=0.08, loop=True, fill=True, sil=True):
    """a 2D shape on the page: silhouette + charcoal fill + loose pencil loop (add to current group)"""
    poly = round_poly(np.asarray(poly, np.float32), max_px=24 * ink.u) if len(poly) <= 12 else np.asarray(poly, np.float32)
    if sil: ink.sil(poly)
    if fill: ink.fill(poly, angle, spacing=spacing, alpha=alpha, w=1.9, tag=tag + 'f')
    if loop: loose_loop(ink, poly, tag + 'l')
    if wash: ink.inkwash(poly, wash, tag=tag + 'w', bloom=False, edge=0.8, wob=3)

def rect(x0, y0, x1, y1): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)

def circle(cx, cy, r, n=28, ry=None):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False); ry = r if ry is None else ry
    return np.c_[cx + r * np.cos(th), cy + ry * np.sin(th)].astype(np.float32)

def line(ink, pts, w=1.8, a=0.7, wob=1.6, tag='ln'):
    ink.pencil_line(np.asarray(pts, np.float32), w=w, alpha=a, wob=wob, tag=tag)

def crayon(ink, pts, w=6.0, a=0.95, wob=2.5, tag='cr'):
    """free burgundy crayon stroke (strings, arrows, impact marks)"""
    ink.ribbon(ink.Lb, np.asarray(pts, np.float32), w, a, wob=wob, tag=tag)

def commit(ink):
    """flush free strokes of the current group without silhouette/outline (backgrounds)"""
    ink.P = np.maximum(ink.P, ink.Lp.a()); ink.Lp.clear()
    ink.B = np.maximum(ink.B, ink.Lb.a()); ink.Lb.clear()

def speckle(ink, n=320, seed=21):
    rgs = np.random.default_rng(seed); ink.D_dots = getattr(ink, 'D_dots', [])
    for _ in range(n):
        ink.D_dots.append((rgs.uniform(0, ink.W), rgs.uniform(0, ink.H), rgs.uniform(0.7, 2.2) * ink.u, rgs.uniform(0.3, 0.7)))

def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def eout(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ein(x): x = min(max(x, 0.0), 1.0); return x ** 3
def seg01(t, a, b): return min(max((t - a) / (b - a), 0.0), 1.0)
def spring(t, f=7.0, d=4.0): return 1 - math.exp(-d * t) * math.cos(f * t) if t > 0 else 0.0
