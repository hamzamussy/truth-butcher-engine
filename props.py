"""props.py - sets and props for the voiceover video (all hand-drawn, no text anywhere)."""
import math, numpy as np, cv2
from tbscene import *
from tbink import rng_for

class RCam:
    """turn one figure about its own vertical axis toward the viewer"""
    def __init__(self, cam, pivot, ang):
        self.c = cam; self.pv = np.array(pivot, float); a = math.radians(ang)
        self.R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        self.W, self.H, self.f = cam.W, cam.H, cam.f
        self.pos = (cam.pos - self.pv) @ self.R + self.pv
    def tw(self, P): return (np.atleast_2d(np.asarray(P, float)) - self.pv) @ self.R.T + self.pv
    def proj(self, P): return self.c.proj(self.tw(P))
    def scale_at(self, P): return self.c.scale_at(self.tw(P)[0])

def P3(cam, pts): return cam.proj(np.asarray(pts, float))[0]

def wallq(cam, x0, y0, x1, y1, z):
    return P3(cam, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])

# ------------------------------------------------------------------ room shell
def room(ink, cam, wallz=160.0, x0=-900, x1=900, top=420, seams=True, tag='room'):
    ink.begin(1e9)
    ink.inkwash(wallq(cam, x0, -5, x1, top, wallz), 0.09, tag=tag + 'wall', glob=True, streak=True, edge=0.5, wob=6)
    ink.inkwash(P3(cam, [[x0, 0, -400], [x1, 0, -400], [x1, 0, wallz], [x0, 0, wallz]]), 0.17, tag=tag + 'floor', glob=True, streak=True, edge=0.6, wob=5)
    xs = np.linspace(x0, x1, 40)
    for k, (y, w, a) in enumerate(((0, 2.6, 0.8), (3, 1.6, 0.5), (14, 2.0, 0.65))):
        line(ink, P3(cam, np.c_[xs, np.full(40, y), np.full(40, wallz)]), w=w, a=a, wob=2.4, tag=tag + 'bb%d' % k)
    for k, z in enumerate((110, 50, -20, -110, -220)):
        line(ink, P3(cam, np.c_[xs, np.zeros(40), np.full(40, z)]), w=1.4, a=0.35, wob=3.0, tag=tag + 'fb%d' % k)
    if seams:
        for k, x in enumerate(np.arange(x0 + 60, x1, 150.0)):
            line(ink, P3(cam, [[x, 16, wallz], [x + 2, top, wallz]]), w=1.0, a=0.16, wob=2.5, tag=tag + 'sm%d' % k)
    commit(ink)

def shadow(ink, cam, x, z, rx, rz, a=0.35, tag='shd'):
    th = np.linspace(0, 2 * math.pi, 28)
    poly = P3(cam, np.c_[x + rx * np.cos(th), np.zeros(28), z + rz * np.sin(th)])
    l = ink.Lm; l.clear(); l.fill(poly, 1.0)
    ink.C += cv2.GaussianBlur(l.a(), (0, 0), 9 * ink.u) * a * 2.2; l.clear()
    rg = ink.r(tag); bx0, by0 = poly.min(0); bx1, by1 = poly.max(0)
    for k in range(7):
        yy = by0 + (by1 - by0) * rg.uniform(0.2, 0.95)
        ink.ribbon(ink.Lp, [(bx0 + (bx1 - bx0) * rg.uniform(0, .3), yy), (bx1 - (bx1 - bx0) * rg.uniform(0, .3), yy + rg.normal(0, 2))], 1.4, 0.45, wob=1.5, tag=tag + '%d' % k, fibers=1)

# ------------------------------------------------------------------ icons (pencil + crayon, no text)
def icon(ink, kind, cx, cy, s, tag='ic', heavy=False):
    """little drawn pictograms. s = size in px"""
    w = 3.0 if heavy else 1.8
    L = lambda pts, ww=w, a=0.8: ink.pencil_line(np.asarray(pts, np.float32), w=ww, alpha=a, wob=1.0, tag=tag + str(len(pts)) + str(int(pts[0][0])))
    C = lambda x, y, r, ry=None, a=0.8: ink.pencil_line(circle(x, y, r, 22, ry)[list(range(22)) + [0, 1]], w=w, alpha=a, wob=0.9, tag=tag + 'c%d%d' % (int(x), int(y)))
    if kind == 'alarm':
        C(cx, cy, s * 0.42); C(cx - s * 0.32, cy - s * 0.42, s * 0.14); C(cx + s * 0.32, cy - s * 0.42, s * 0.14)
        L([(cx, cy), (cx, cy - s * 0.28)]); L([(cx, cy), (cx + s * 0.2, cy + s * 0.05)])
        L([(cx - s * 0.3, cy + s * 0.35), (cx - s * 0.4, cy + s * 0.5)]); L([(cx + s * 0.3, cy + s * 0.35), (cx + s * 0.4, cy + s * 0.5)])
    elif kind == 'phone':
        q = rect(cx - s * 0.22, cy - s * 0.42, cx + s * 0.22, cy + s * 0.42); L(np.vstack([q, q[:2]]))
        L([(cx - s * 0.15, cy - s * 0.3), (cx + s * 0.15, cy - s * 0.3)], 1.2, 0.6); C(cx, cy + s * 0.32, s * 0.05)
    elif kind == 'couch':
        L([(cx - s * .45, cy + s * .25), (cx - s * .45, cy - s * .1), (cx - s * .3, cy - s * .1), (cx - s * .3, cy - s * .3), (cx + s * .3, cy - s * .3), (cx + s * .3, cy - s * .1), (cx + s * .45, cy - s * .1), (cx + s * .45, cy + s * .25), (cx - s * .45, cy + s * .25)])
        L([(cx - s * .3, cy + s * .05), (cx + s * .3, cy + s * .05)], 1.4, 0.6)
    elif kind == 'pizza':
        L([(cx - s * .35, cy - s * .3), (cx + s * .38, cy - s * .2), (cx - s * .05, cy + s * .42), (cx - s * .35, cy - s * .3)])
        L([(cx - s * .35, cy - s * .3), (cx + s * .38, cy - s * .2)], 3.2, 0.7)
        for (dx, dy) in ((-.1, -.08), (.08, .0), (-.05, .15)): C(cx + s * dx, cy + s * dy, s * 0.05)
    elif kind == 'mountain':
        L([(cx - s * .45, cy + s * .35), (cx - s * .1, cy - s * .25), (cx + s * .05, cy - s * .02), (cx + s * .18, cy - s * .2), (cx + s * .45, cy + s * .35), (cx - s * .45, cy + s * .35)])
        L([(cx - s * .1, cy - s * .25), (cx - s * .1, cy - s * .48)], 1.6)
        ink.ribbon(ink.Lb, np.array([(cx - s * .1, cy - s * .48), (cx + s * .12, cy - s * .42), (cx - s * .1, cy - s * .36)], np.float32), 3.0, 0.95, wob=0.8, tag=tag + 'flag')
        C(cx + s * 0.28, cy - s * 0.32, s * 0.08, a=0.6)
    elif kind == 'dumbbell':
        L([(cx - s * .3, cy), (cx + s * .3, cy)], 3.0)
        for sx in (-1, 1):
            q = rect(cx + sx * s * .3 - s * .07, cy - s * .2, cx + sx * s * .3 + s * .07, cy + s * .2); L(np.vstack([q, q[:2]]))
    elif kind == 'coins':
        for k in range(4): C(cx, cy + s * 0.3 - k * s * 0.15, s * 0.3, s * 0.09)
    elif kind == 'handset':
        L([(cx - s * .35, cy - s * .15), (cx - s * .2, cy - s * .3), (cx + s * .2, cy - s * .3), (cx + s * .35, cy - s * .15)], 3.2)
        q = rect(cx - s * .22, cy - s * .05, cx + s * .22, cy + s * .3); L(np.vstack([q, q[:2]]))
        C(cx, cy + s * 0.12, s * 0.08)
    elif kind == 'apple':
        C(cx, cy + s * 0.05, s * 0.33); L([(cx, cy - s * 0.27), (cx + s * 0.06, cy - s * 0.42)])
        L([(cx + s * 0.04, cy - s * 0.32), (cx + s * 0.22, cy - s * 0.38), (cx + s * 0.08, cy - s * 0.27)], 1.4)
    elif kind == 'broom':
        L([(cx - s * .1, cy - s * .45), (cx + s * .05, cy + s * .1)], 2.6)
        L([(cx - s * .1, cy + s * .1), (cx + s * .25, cy + s * .05), (cx + s * .32, cy + s * .42), (cx - s * .2, cy + s * .45), (cx - s * .1, cy + s * .1)])
        for k in range(4): L([(cx - s * .1 + k * s * .1, cy + s * .14), (cx - s * .15 + k * s * .14, cy + s * .42)], 1.1, 0.6)
    elif kind == 'kettlebell':
        C(cx, cy + s * 0.1, s * 0.34)
        L([(cx - s * 0.2, cy - s * 0.18), (cx - s * 0.2, cy - s * 0.38), (cx + s * 0.2, cy - s * 0.38), (cx + s * 0.2, cy - s * 0.18)], 3.0)
    elif kind == 'check':
        L([(cx - s * .3, cy), (cx - s * .08, cy + s * .25), (cx + s * .35, cy - s * .3)], 3.0)
    elif kind == 'star':
        pts = [(cx + s * .4 * (0.45 if k % 2 else 1) * math.sin(k * math.pi / 5), cy - s * .4 * (0.45 if k % 2 else 1) * math.cos(k * math.pi / 5)) for k in range(11)]
        L(pts)

# ------------------------------------------------------------------ furniture (3D solids)
def bed(cam, x0=-110, x1=110, z=30):
    xm = (x0 + x1) / 2
    S = [box(cam, np.array([xm, 22, z]), (x1 - x0, 30, 150)),                 # frame
         box(cam, np.array([xm, 47, z]), (x1 - x0 - 6, 20, 144)),             # mattress
         box(cam, np.array([x0 - 6, 60, z + 4]), (12, 120, 150)),             # headboard
         box(cam, np.array([x1 + 5, 40, z + 4]), (10, 80, 150))]              # footboard
    for xx in (x0 + 6, x1 - 6):
        S.append(solid_cap(cam, (xx, 0, z - 60), (xx, 8, z - 60), 4, 4))
    return S

def pillow(cam, x, z=10):
    return [dict(solid_ell(cam, (x, 64, z), (24, 8, 38)), round=False)]

def blanket_poly(cam, xa, xb, z, top, t, rg_seed=3):
    """lumpy blanket profile over a lying body: top(x) -> y"""
    xs = np.linspace(xa, xb, 40)
    yt = np.array([top(x) for x in xs])
    hem = 38 + 2.5 * np.sin(xs / 11.0 + 1.2)
    pts = np.vstack([np.c_[xs, yt, np.full(40, z)], np.c_[xs[::-1] + 6, hem[::-1], np.full(40, z - 2)]])
    return P3(cam, pts)

def table(cam, x, z=20, w=50, h=58, d=44):
    return [box(cam, np.array([x, h / 2, z]), (w, h, d))]

def desk(cam, x0=-90, x1=90, z=30, h=74):
    xm = (x0 + x1) / 2
    S = [box(cam, np.array([xm, h - 2.5, z]), (x1 - x0, 5, 70))]
    for xx in (x0 + 6, x1 - 6):
        S.append(solid_cap(cam, (xx, 0, z - 28), (xx, h - 5, z - 28), 3.2, 3.2, flat=True))
    return S

def notebook(cam, x, y, z, rot=0.0, w=34, th=3.2, d=24):
    return box(cam, np.array([x, y + th / 2, z]), (w, th, d), rot=rot)

def couch(cam, x0=-120, x1=120, z=40):
    xm = (x0 + x1) / 2
    return [box(cam, np.array([xm, 30, z]), (x1 - x0, 32, 90)),               # seat base
            box(cam, np.array([xm, 50, z - 4]), (x1 - x0 - 30, 10, 80)),       # cushion
            box(cam, np.array([xm, 70, z + 36]), (x1 - x0, 60, 22)),           # back
            box(cam, np.array([x0 + 9, 46, z]), (18, 44, 92)),                 # arms
            box(cam, np.array([x1 - 9, 46, z]), (18, 44, 92))]

def tv(cam, x, z=-40, y=88, w=96, h=58):
    return [box(cam, np.array([x, y, z]), (w, h, 6)), box(cam, np.array([x, (y - h / 2) / 2, z]), (40, y - h / 2, 30))]

def crate(cam, x, z, y0=0.0, sq=1.0, s=70):
    h = s * sq; w = s / math.sqrt(max(sq, 0.3))
    return [box(cam, np.array([x, y0 + h / 2, z]), (w, h, s))]

def crate_marks(ink, cam, x, z, y0, sq, s, tag):
    h = s * sq; w = s / math.sqrt(max(sq, 0.3)); zf = z - s / 2 - 0.5
    for k in (0.28, 0.52, 0.76):
        line(ink, P3(cam, [[x - w / 2 + 3, y0 + h * k, zf], [x + w / 2 - 3, y0 + h * k, zf]]), w=1.4, a=0.55, tag=tag + 'pl%d' % int(k * 100))
    line(ink, P3(cam, [[x - w / 2 + 3, y0 + 3, zf], [x + w / 2 - 3, y0 + h - 3, zf]]), w=2.0, a=0.6, tag=tag + 'x1')
    c = P3(cam, [[x, y0 + h * 0.5, zf]])[0]; sc = cam.scale_at(np.array([x, y0 + h * 0.5, zf]))
    icon(ink, 'kettlebell', c[0], c[1], s * 0.5 * sc, tag=tag + 'kb', heavy=True)

def signpost(cam, x, z, face=-1.0):
    S = [solid_cap(cam, (x, 0, z), (x, 230, z), 4.0, 3.6, flat=True), box(cam, np.array([x + face * 34, 205, z - 3]), (90, 34, 5))]
    tip = np.array([[x + face * 79, 222, z - 6], [x + face * 100, 205, z - 6], [x + face * 79, 188, z - 6],
                    [x + face * 79, 222, z], [x + face * 100, 205, z], [x + face * 79, 188, z]], float)
    S.append(solid_poly(cam, tip, [[0, 1, 2, 2], [3, 4, 5, 5], [0, 1, 4, 3], [1, 2, 5, 4]]))
    return S

def general_extra(): return {'cap', 'medals'}


# ------------------------------------------------------------------ handwritten labels (v8.1)
# Only for things the picture alone cannot say (a jar that is SAVINGS, an envelope that is RENT, a door that is BOSS).
# One or two words, burgundy handwriting (Patrick Hand), written ON the object, sized and slanted with it.
_LBL = {}
def label(ink, cam, text, at, height=8.0, rotz=0.0, normal=(0.0, 0.0, -1.0), alpha=0.95):
    """write `text` on an object. at = world point (cm) at the centre of the writing; height = letter height (cm);
    normal = which way the surface faces (default: towards the camera) - the writing is foreshortened with it;
    rotz = extra slant in degrees. Goes into the burgundy layer, so it renders like the outlines."""
    import skia, os
    if 'tf' not in _LBL:
        _LBL['tf'] = skia.Typeface.MakeFromFile(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts', 'PatrickHand-Regular.ttf'))
    at = np.asarray(at, float)
    c0 = cam.proj(at[None])[0][0]
    # letter height in pixels from the projected height of a vertical segment at the spot
    py = cam.proj(np.array([at, at + [0, height, 0]]))[0]
    hp = float(np.linalg.norm(py[1] - py[0]))
    if hp < 3: return
    n = np.asarray(normal, float); n /= np.linalg.norm(n) + 1e-9
    side = np.cross(n, [0.0, 1.0, 0.0]); side /= np.linalg.norm(side) + 1e-9           # left-to-right across the surface
    px = cam.proj(np.array([at, at + side * height]))[0]
    squash = float(np.clip(np.linalg.norm(px[1] - px[0]) / hp, 0.25, 1.0))     # surface turned away: narrower writing
    ang = math.degrees(math.atan2(px[1][1] - px[0][1], px[1][0] - px[0][0])) if squash > 0.3 else 0.0
    if ang > 90: ang -= 180
    elif ang < -90: ang += 180                                                     # writing is never upside down
    f = skia.Font(_LBL['tf'], hp / 0.72)
    w = f.measureText(text)
    # drawn into the object's own burgundy layer (call it from the object's `post`), so it survives the object's
    # outline pass and sits on the object like the rest of its drawing
    c = ink.Lb.c
    c.save(); c.translate(float(c0[0]), float(c0[1])); c.rotate(float(ang + rotz)); c.scale(squash, 1.0)
    p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE); p.setAlphaf(alpha)
    c.drawString(text, -w / 2, hp / 2, f, p)
    c.restore()
