"""objects.py (v12) - the object library: full, finished, rounded things with their real parts and real sizes.

Every function returns an Obj (local cm). Place it, then hand its item to the shot:

    ph = OB.phone(ui=lambda s: (UI.status_bar(s), UI.contact_list(s), UI.home_bar(s)))
    it = ph.at((x, y, z), rot(0.2, 0.3, 0)).item(layer=120, tag='phone')
    sh.frame(f, t, [it, ...])

An Obj knows its mesh, its pencil style, its named spots (`obj.pt('screen')`, `obj.quad('screen')`), what is drawn on
its surfaces (screen UI, printed lines - foreshortened with it and hidden behind whatever is in front), and its solid
shape for the hand-grip system (`scene/grips.py`).

Local axes: x = width, y = up, z = depth; things with a front (screens, frames, paper) face -z, i.e. towards a
straight-on camera when R = identity. Things that lie on a table are built lying (their base at y = 0).

Devices: phone, tablet, laptop, monitor, tv, remote, keyboard, mouse (+ mousepad)
Paper:   paper, envelope, cheque, card, banknote, book, books_row
Things:  picture (frame), mug, glass, bottle, box (with tape), coin, pen, plate, book_open, suitcase, trolley,
         steering_wheel, umbrella, stamp, keys
"""
import math
import numpy as np
import shapes as S
from shapes import rot, I3, merge, place
import ui as UI

# labels (keep below 40: a held object's labels are shifted by 20 when it joins the person holding it)
LIGHT, MID, DARK, SOFT, WHITE, FINE, GLASS, LIT, BLACK, METAL, WOOD, WOODD, FABRIC, PAPER, LIQUID, CARD, TAPE, KEY, BEZEL, PAPERB, PICT = range(21)
STYLE = {
    LIGHT: dict(tone=0.04, hatch=None), MID: dict(tone=0.30, hatch=(0.8, 3.6, 0.55)), DARK: dict(tone=0.55, hatch=(0.6, 2.6, 0.75)),
    SOFT: dict(tone=0.14, hatch=(1.55, 4.5, 0.4)), WHITE: dict(tone=0.0, hatch=None), FINE: dict(tone=0.10, hatch=None, fine=True),
    GLASS: dict(tone=0.14, hatch=(0.8, 4.0, 0.30), refl=True),          # clear glass: navy shine
    LIT: dict(tone=0.015, hatch=None),                                   # a screen that is on (its content is drawn on it)
    BLACK: dict(tone=0.62, hatch=(0.8, 3.0, 0.6), refl=True),            # a screen that is off: dark and glossy
    METAL: dict(tone=0.20, hatch=(1.55, 3.5, 0.45)), WOOD: dict(tone=0.10, hatch=(0.05, 4.5, 0.35)), WOODD: dict(tone=0.26, hatch=(0.05, 3.8, 0.5)),
    FABRIC: dict(tone=0.20, hatch=(1.0, 4.2, 0.38)), PAPER: dict(tone=0.0, hatch=None), LIQUID: dict(tone=0.22, hatch=None, navy=0.55),
    CARD: dict(tone=0.09, hatch=None), TAPE: dict(tone=0.20, hatch=None), KEY: dict(tone=0.42, hatch=None, fine=True),
    BEZEL: dict(tone=0.58, hatch=None), PAPERB: dict(tone=0.07, hatch=None),
    PICT: dict(tone=0.03, hatch=None, refl=True),                        # the glass over a picture: clear, a faint navy shine
}

class Obj:
    def __init__(self, mesh, name='', anchors=None, prims=None, decals=None, size=None, style=None, screen=None):
        self.mesh0 = mesh; self.name = name; self.anchors0 = anchors or {}; self.prims = prims or []
        self.decals = decals or []; self.size = size; self.style = dict(style or STYLE)
        self.screen = screen                               # the screen's own surface (quad, size, radius), with or without content
        self.c = np.zeros(3); self.R = np.eye(3); self.scale = 1.0
    def decals_for_screen(self): return [self.screen] if self.screen else []
    # ---- placing
    def at(self, c=(0, 0, 0), R=I3):
        o = Obj(self.mesh0, self.name, self.anchors0, self.prims, self.decals, self.size, self.style, self.screen)
        o.c = np.asarray(c, float); o.R = np.asarray(R, float); o.scale = self.scale
        if getattr(self, 'post_draw', None) is not None: o.post_draw = self.post_draw
        return o
    @property
    def mesh(self): return place(self.mesh0, self.c, self.R)
    def w(self, p):
        """local point(s) -> world"""
        return np.asarray(p, float) @ self.R.T + self.c
    def pt(self, name): return self.w(self.anchors0[name])
    def quad(self, name='screen'): return self.w(self.anchors0[name]['quad'])
    # ---- drawing
    def details(self, ink, cam, ent, tag='', shift=0):
        """draw everything that sits ON the object's surfaces (screen content, printed lines). ent = the item's
        cached buffers ((y0, y1, x0, x1), depth, normals, labels): the content only shows where its own surface
        is really visible. shift = how much the labels were shifted (20 when held by a person)."""
        if not self.decals: return
        for k, d in enumerate(self.decals):
            mask = None
            if ent is not None and d.get('label') is not None:
                (y0, y1, x0, x1), _, _, pc = ent
                lab = d['label']; labs = lab if isinstance(lab, (tuple, list)) else (lab,)
                mm = np.zeros(pc.shape, bool)
                for l_ in labs: mm |= (pc == l_ + shift)
                mask = (y0, y1, x0, x1, mm)
            s = UI.Surf(ink, cam, self.w(d['quad']), size=d['size'], radius=d.get('radius', 0.0), mask=mask, tag='%s%s%d' % (tag, self.name, k))
            if not s.ok: continue
            d['draw'](s)
            s.finish(glare=d.get('glare', False))
    def item(self, layer, tag, **kw):
        V, N, T, I = self.mesh
        it = dict(layer=layer, V=V, N=N, T=T, I=I, style=self.style, tag=tag, crease=38, minlen=5, cache={})
        it.update(kw); user = it.get('post')
        def post(ink, cam, it=it):
            self.details(ink, cam, it['cache'].get(it['tag']), tag=it['tag'])
            pd_ = getattr(self, 'post_draw', None)
            if pd_ is not None: pd_(ink, cam, self)                  # v12.2: strokes drawn on top of the object (cobwebs)
            if user: user(ink, cam)
        it['post'] = post
        return it

def _quad(w, h, z, cx=0.0, cy=0.0):
    """corners of a front-facing rectangle (front = -z) as its viewer sees them: TL, TR, BR, BL"""
    return np.array([[cx - w / 2, cy + h / 2, z], [cx + w / 2, cy + h / 2, z], [cx + w / 2, cy - h / 2, z], [cx - w / 2, cy - h / 2, z]])

def _quad_top(w, d, y, cx=0.0, cz=0.0):
    """corners of a rectangle lying flat (seen from above, by someone standing at -z): TL, TR, BR, BL"""
    return np.array([[cx - w / 2, y, cz + d / 2], [cx + w / 2, y, cz + d / 2], [cx + w / 2, y, cz - d / 2], [cx - w / 2, y, cz - d / 2]])

def _decal(quad, size, draw, label=None, radius=0.0, glare=False):
    return dict(quad=quad, size=size, draw=draw, label=label, radius=radius, glare=glare)

def _screen_slab(w, h, t, corner, edge, bezel, body, on, c=(0, 0, 0), R=I3):
    scr = LIT if on else BLACK
    groups = [(body, S.fillet(t, edge)), (BEZEL, [(edge, -t / 2), (bezel, -t / 2)]), (scr, [(bezel, -t / 2), (bezel + 1e-3, -t / 2)])]
    return S.sweep(S.rrect_fn(w, h, corner, 7), groups, cap_front=scr, cap_back=body, c=c, R=R)

# ====================================================================== devices
def phone(ui=None, on=True, s=1.0, body=MID):
    """a real phone: 7.5 x 16 x 0.8 cm, corner radius 1.2, glass front with a thin even bezel, side buttons, a camera
    bump on the back. ui(surf) draws the screen (surf is 100 wide x ~218 high). s = scale (a giant phone)."""
    w, h, t, cr, ed, bz = 7.5 * s, 16.0 * s, 0.8 * s, 1.2 * s, 0.32 * s, 0.44 * s
    ms = [_screen_slab(w, h, t, cr, ed, bz, body, on)]
    for (x, y, L) in ((w / 2, 2.6 * s, 1.7 * s), (-w / 2, 3.6 * s, 1.1 * s), (-w / 2, 2.0 * s, 1.1 * s)):          # power; volume up / down
        ms.append(S.prbox((x, y, 0.02 * s), (0.20 * s, L, 0.30 * s), corner=0.09 * s, edge=0.08 * s, axis=0, label=METAL))
    ms.append(S.pslab((1.75 * s, 5.55 * s, t / 2 + 0.06 * s), (2.9 * s, 2.9 * s, 0.2 * s), corner=0.8 * s, edge=0.08 * s, label=body))     # camera bump (back)
    for (x, y) in ((1.2, 6.1), (2.3, 6.1), (1.2, 5.0)):
        ms.append(place(S.pcyl((0, 0, 0), 0.42 * s, 0.06 * s, label=BLACK, n=14), (x * s, y * s, t / 2 + 0.15 * s), rot(math.pi / 2, 0, 0)))
    sw, shh = w - 2 * bz, h - 2 * bz
    scr = _decal(_quad(sw, shh, -t / 2), (100.0, 100.0 * shh / sw), ui, label=LIT, radius=100.0 * (cr - bz) / sw, glare=True)
    dec = [scr] if (ui is not None and on) else []
    return Obj(merge(*ms), 'phone', screen=scr, anchors=dict(screen=dict(quad=_quad(sw, shh, -t / 2)), top=(0, h / 2, 0), bottom=(0, -h / 2, 0), ear=(0, h / 2 - 1.0 * s, -t / 2)),
               prims=[('rbox', (0, 0, 0), (w / 2, h / 2, t / 2), ed)], decals=dec, size=(w, h, t))

def tablet(ui=None, on=True, landscape=False):
    """a tablet: 17.9 x 24.8 x 0.65 cm, corner radius 1.5, bezel 0.8"""
    w, h, t, cr, ed, bz = 17.9, 24.8, 0.65, 1.5, 0.28, 0.8
    if landscape: w, h = h, w
    ms = [_screen_slab(w, h, t, cr, ed, bz, SOFT, on)]
    ms.append(place(S.pcyl((0, 0, 0), 0.35, 0.05, label=BLACK, n=12), (w / 2 - 1.6, h / 2 - 1.6, t / 2 + 0.0), rot(math.pi / 2, 0, 0)))
    ms.append(S.prbox((w / 2, h / 2 - 3.0, 0), (0.16, 1.4, 0.26), corner=0.07, edge=0.06, axis=0, label=METAL))
    sw, shh = w - 2 * bz, h - 2 * bz
    scr = _decal(_quad(sw, shh, -t / 2), (100.0, 100.0 * shh / sw), ui, label=LIT, radius=100.0 * (cr - bz) / sw, glare=True)
    dec = [scr] if (ui is not None and on) else []
    return Obj(merge(*ms), 'tablet', screen=scr, anchors=dict(screen=dict(quad=_quad(sw, shh, -t / 2))), prims=[('rbox', (0, 0, 0), (w / 2, h / 2, t / 2), ed)], decals=dec, size=(w, h, t))

def _keys(rows, x0, z0, pitch, key, y, sx=1.0, label=KEY, th=0.14):
    """rows of small rounded keys lying flat; rows = [n or list of widths (in keys)]"""
    ms = []
    for r_, row in enumerate(rows):
        ws = [1.0] * row if isinstance(row, int) else row
        x = x0
        for wk in ws:
            ww = wk * pitch - (pitch - key)
            ms.append(S.prbox((x + wk * pitch / 2, y + th / 2, z0 - r_ * pitch), (ww * sx, th, key), corner=0.22, edge=0.05, axis=1, label=label, n=2, m=1))
            x += wk * pitch
    return ms

def laptop(ui=None, on=True, open_deg=105.0):
    """a 14" laptop: 31 x 22 cm, a thin base with a real keyboard and trackpad, the lid hinged at the back.
    It lies on y = 0 with its front edge towards -z (the user sits at -z and looks at the screen).
    open_deg: 0 = shut, 105 = a normal working angle."""
    W_, D_, tb, tl = 31.0, 21.6, 1.05, 0.55
    ms = [S.prbox((0, tb / 2, 0), (W_, tb, D_), corner=1.2, edge=0.3, axis=1, label=SOFT)]
    kp = 1.86; kx0 = -kp * 7.0
    ms += _keys([14, [1.5] + [1.0] * 12 + [1.5], [1.8] + [1.0] * 11 + [2.2], [2.3] + [1.0] * 10 + [2.7], [1.3, 1.3, 1.3, 5.4, 1.3, 1.3, 1.1, 1.0]], kx0, D_ / 2 - 3.1, kp, 1.58, tb)
    ms.append(S.prbox((0, tb + 0.01, -D_ / 2 + 4.3), (10.5, 0.04, 6.4), corner=0.6, edge=0.015, axis=1, label=FINE))         # trackpad
    hz = D_ / 2 - 0.35; hy = tb + 0.05
    ms.append(place(S.pcyl((0, 0, 0), 0.42, 22.0, edge=0.2, label=METAL, n=12), (-11.0, hy, hz), rot(0, 0, -math.pi / 2)))  # hinge barrel
    a = math.radians(open_deg - 90.0); Rl = rot(a, 0, 0)
    lh = D_ - 0.6; bz = 0.55
    lc = np.array([0, hy, hz]) + Rl @ np.array([0, lh / 2 + 0.25, 0])
    ms.append(_screen_slab(W_, lh, tl, 1.2, 0.2, bz, SOFT, on, c=lc, R=Rl))
    sw, shh = W_ - 2 * bz, lh - 2 * bz
    q = _quad(sw, shh, -tl / 2) @ Rl.T + lc
    scr = _decal(q, (100.0, 100.0 * shh / sw), ui, label=LIT, radius=100.0 * (1.2 - bz) / sw, glare=True)
    dec = [scr] if (ui is not None and on) else []
    return Obj(merge(*ms), 'laptop', screen=scr, anchors=dict(screen=dict(quad=q), keys=(0, tb + 0.2, 2.0), trackpad=(0, tb + 0.05, -D_ / 2 + 4.3)),
               prims=[('rbox', (0, tb / 2, 0), (W_ / 2, tb / 2, D_ / 2), 0.3)], decals=dec, size=(W_, tb, D_))

def monitor(ui=None, on=True, w=54.0, h=32.0):
    """a 24" monitor on a stand (base on y = 0, screen faces -z): slim bezel, a back housing, a neck and a rounded
    foot. The screen's centre is at y = 12 + h / 2."""
    t, cr, bz = 1.3, 2.0, 0.7; cy = 12.0 + h / 2
    ms = [_screen_slab(w, h, t, cr, 0.4, bz, MID, on, c=(0, cy, 0))]
    ms.append(S.prbox((0, cy - 1.0, t / 2 + 1.3), (w * 0.52, h * 0.5, 2.6), corner=3.0, edge=1.1, axis=2, label=MID))              # back housing
    ms.append(S.prbox((0, cy * 0.48, t / 2 + 2.2), (5.2, cy * 0.96, 1.9), corner=0.8, edge=0.6, axis=2, label=METAL))              # neck
    ms.append(S.prbox((0, 0.55, t / 2 + 0.2), (24.0, 1.1, 17.0), corner=5.0, edge=0.45, axis=1, label=METAL))                       # foot
    ms.append(place(S.pcyl((0, 0, 0), 0.22, 0.05, label=LIGHT, n=10), (w / 2 - 2.2, cy - h / 2 + bz * 0.5, -t / 2 - 0.02), rot(math.pi / 2, 0, 0)))  # power light
    sw, shh = w - 2 * bz, h - 2 * bz; q = _quad(sw, shh, -t / 2, cy=cy)
    scr = _decal(q, (100.0, 100.0 * shh / sw), ui, label=LIT, radius=100.0 * (cr - bz) / sw, glare=True)
    dec = [scr] if (ui is not None and on) else []
    return Obj(merge(*ms), 'monitor', screen=scr, anchors=dict(screen=dict(quad=q), centre=(0, cy, 0)), prims=[('rbox', (0, cy, 0), (w / 2, h / 2, t / 2), 0.4)], decals=dec, size=(w, cy + h / 2, 17.0))

def tv(ui=None, on=True, inch=55, stand='feet'):
    """a slim TV (55" = 123 x 71 cm): thin bezel, a dark glossy screen, a back housing; stand = 'feet' (on a unit,
    feet on y = 0), 'pedestal' or 'wall' (bracket; its back at z = 0 and its centre at the origin)."""
    w = 123.0 * inch / 55.0; h = 71.0 * inch / 55.0; t, cr, bz = 2.6, 3.2, 0.9
    foot_h = 5.5 if stand != 'wall' else 0.0
    cy = foot_h + h / 2 if stand != 'wall' else 0.0; cz = 0.0 if stand != 'wall' else -(t / 2 + 4.5)
    ms = [_screen_slab(w, h, t, cr, 0.6, bz, MID, on, c=(0, cy, cz))]
    ms.append(S.prbox((0, cy - h * 0.12, cz + t / 2 + 1.6), (w * 0.62, h * 0.52, 3.2), corner=3.5, edge=1.3, axis=2, label=MID))
    if stand == 'feet':
        for sx in (-1, 1):
            ms.append(S.prbox((sx * w * 0.36, foot_h / 2 + 0.3, cz), (3.4, foot_h + 0.6, 2.2), corner=0.9, edge=0.6, axis=2, label=METAL))
            ms.append(S.prbox((sx * w * 0.36, 0.5, cz), (5.0, 1.0, 27.0), corner=1.6, edge=0.4, axis=1, label=METAL))
    elif stand == 'pedestal':
        ms.append(S.prbox((0, foot_h / 2 + 0.3, cz + 2.0), (9.0, foot_h + 0.6, 3.0), corner=1.2, edge=0.8, axis=2, label=METAL))
        ms.append(S.prbox((0, 0.6, cz + 1.0), (62.0, 1.2, 26.0), corner=6.0, edge=0.5, axis=1, label=METAL))
    else:
        ms.append(S.prbox((0, 0, -2.3), (34.0, 24.0, 4.4), corner=2.0, edge=1.0, axis=2, label=METAL))
    sw, shh = w - 2 * bz, h - 2 * bz; q = _quad(sw, shh, cz - t / 2, cy=cy)
    scr = _decal(q, (100.0, 100.0 * shh / sw), ui, label=LIT, radius=100.0 * (cr - bz) / sw, glare=True)
    dec = [scr] if (ui is not None and on) else []
    return Obj(merge(*ms), 'tv', screen=scr, anchors=dict(screen=dict(quad=q), centre=(0, cy, cz)), prims=[('rbox', (0, cy, cz), (w / 2, h / 2, t / 2), 0.6)], decals=dec, size=(w, h + foot_h, 27.0))

def remote():
    """a TV remote lying on y = 0, its top end towards +z: 4.6 x 17.5 x 1.6 cm, rounded, with real buttons"""
    w, L, t = 4.6, 17.5, 1.6
    ms = [S.prbox((0, t / 2, 0), (w, t, L), corner=1.5, edge=0.6, axis=1, label=DARK)]
    yb = t - 0.02
    ms.append(S.pcyl((1.2, yb, L / 2 - 1.8), 0.45, 0.16, label=LIGHT, n=12))                                    # power
    ms.append(S.pcyl((0, yb, L / 2 - 5.2), 1.55, 0.14, label=FINE, n=20)); ms.append(S.pcyl((0, yb + 0.1, L / 2 - 5.2), 0.62, 0.12, label=LIGHT, n=14))   # ring + OK
    for r_ in range(4):
        for c_ in range(3): ms.append(S.pcyl((-1.25 + c_ * 1.25, yb, L / 2 - 8.6 - r_ * 1.55), 0.42, 0.14, label=FINE, n=10))
    return Obj(merge(*ms), 'remote', anchors=dict(buttons=(0, t, L / 2 - 5.2)), prims=[('rbox', (0, t / 2, 0), (w / 2, t / 2, L / 2), 0.6)], size=(w, t, L))

def keyboard(dark=False):
    """a desktop keyboard lying on y = 0 (its user sits at -z): 44 x 13.5 cm, a slim rounded body, real rows of keys"""
    W_, D_, t = 44.0, 13.5, 1.5
    ms = [S.prbox((0, t / 2, 0), (W_, t, D_), corner=1.1, edge=0.4, axis=1, label=DARK if dark else LIGHT)]
    kp = 1.9; x0 = -kp * 7.5 - 4.6
    ms += _keys([15, [1.5] + [1.0] * 12 + [1.5], [1.8] + [1.0] * 11 + [2.2], [2.3] + [1.0] * 10 + [2.7], [1.3, 1.3, 1.3, 6.0, 1.3, 1.3, 1.25, 1.25]], x0, D_ / 2 - 2.2, kp, 1.6, t, label=KEY if not dark else FINE)
    ms += _keys([3, 3, 3, 3, 3], x0 + 15.6 * kp, D_ / 2 - 2.2, kp, 1.6, t, label=KEY if not dark else FINE)      # the block on the right
    return Obj(merge(*ms), 'keyboard', anchors=dict(home=(-2.0, t + 0.2, 0.0)), prims=[('rbox', (0, t / 2, 0), (W_ / 2, t / 2, D_ / 2), 0.4)], size=(W_, t, D_))

def mouse():
    """a mouse lying on y = 0 (pointing +z): a low rounded body 6.2 x 3.6 x 10.6 cm, highest at the back of the palm
    and sloping down to the buttons, a button split and a recessed wheel"""
    rx, rz, hh = 3.1, 5.3, 3.4
    def out(d):
        a = np.linspace(0, 2 * math.pi, 28, endpoint=False); k = max(rx - d, 1e-3) / rx
        return np.c_[rx * k * np.cos(a) * (1 - 0.10 * np.sin(a)), rz * k * np.sin(a)]
    prof = [(0.12, 0.0), (0.0, -0.25)] + [(rx * (1 - math.cos(a)) ** 1.25, -0.25 - (hh - 0.25) * math.sin(a) ** 0.85) for a in np.linspace(0.14, math.pi / 2 * 0.985, 9)]
    V, N, T, I = S.sweep(out, [(MID, prof)], cap_front=MID, cap_back=MID)
    V, N, T, I = place((V, N, T, I), (0, 0, 0), np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]))        # local z (towards viewer, negative) -> up
    k = 0.80 - 0.26 * (V[:, 2] / rz)                    # high at the back of the palm, low at the buttons
    V = V.copy(); V[:, 1] *= k
    hy = lambda z: hh * (0.80 - 0.26 * z / rz) * math.sqrt(max(0.0, 1 - (z / rz) ** 2)) ** 0.85
    wheel = place(S.pcyl((0, 0, 0), 0.52, 0.55, edge=0.12, label=DARK, n=14), (0.27, hy(2.9) - 0.20, 2.9), rot(0, 0, math.pi / 2))
    def split(s):
        s.line([(50, 3), (50, 26)], 1.4, 0.8); s.line([(50, 40), (50, 46)], 1.4, 0.8); s.line([(8, 50), (30, 46), (50, 47), (70, 46), (92, 50)], 1.2, 0.55)
    q = np.array([[-rx, hy(4.6), 5.0], [rx, hy(4.6), 5.0], [rx, hy(-1.0), -1.0], [-rx, hy(-1.0), -1.0]])
    return Obj(merge((V, N, T, I), wheel), 'mouse', anchors=dict(top=(0, hh * 0.8, -1.0)), prims=[('ell', (0, hh * 0.4, 0), (rx, hh * 0.62, rz))], size=(2 * rx, hh, 2 * rz),
               decals=[_decal(q, (100, 100), split, label=MID)])

def mousepad(w=25.0, d=21.0):
    return Obj(S.prbox((0, 0.15, 0), (w, 0.3, d), corner=1.8, edge=0.12, axis=1, label=DARK), 'mousepad', size=(w, 0.3, d))

# ====================================================================== paper things
def _scribble_page(lines=9, title=True, margin=11.0):
    def draw(s):
        y = margin
        if title: s.text(margin, y, s.w * 0.45, 1, 6.5, a=0.8, weight=1.7, ragged=False); y += 13
        n = min(lines, int((s.h - y - margin) / 7.5))
        s.text(margin, y, s.w - 2 * margin, n, 7.5, a=0.5, weight=1.1)
    return draw

def paper(w=21.0, h=29.7, draw='text', top=10.0, bottom=0.0, bow=6.0, lines=14, thick=0.05, kappa=None, label=PAPER):
    """a sheet of paper (A4 by default): slightly rounded corners, real thickness, a soft curl. draw = 'text'
    (scribbled lines), None (blank) or your own draw(surf) (surf is 100 wide)."""
    m = S.pcurl((0, 0, 0), w, h, top=top, bottom=bottom, bow=bow, thick=thick, label=label, back=PAPERB, kappa=kappa)
    dec = []
    fn = _scribble_page(lines) if draw == 'text' else draw
    if fn is not None:
        # a curled sheet is drawn in bands that each follow the bend
        nb = 1 if (abs(top) + abs(bottom) + abs(bow) < 8 and kappa is None) else 8
        def band(k):
            s0, s1 = h * (1 - k / nb), h * (1 - (k + 1) / nb)
            pa = [S.curl_frame(w, h, s_, x, top, bottom, bow, None, kappa)[0] for (x, s_) in ((-w / 2, s0), (w / 2, s0), (w / 2, s1), (-w / 2, s1))]
            return np.array(pa) + np.array([0, 0, -0.01])
        U = 100.0; Hh = U * h / w
        for k in range(nb):
            def dr(s, k=k):
                # each band shows its own slice of the whole page
                y0 = Hh * k / nb
                M0 = s.Hm.copy(); Tm = np.array([[1, 0, 0], [0, 1, -y0], [0, 0, 1.0]]); s.Hm = (M0 @ Tm).astype(np.float64)
                s.h = Hh; fn(s); s.Hm = M0
            dec.append(_decal(band(k), (U, Hh / nb), dr, label=label))
    # its solid shape follows the curl (strips), so fingers rest on the real surface
    ns = 1 if (abs(top) + abs(bottom) + abs(bow) < 3 and kappa is None) else 7; prims = []
    for k in range(ns):
        sm = h * (k + 0.5) / ns; pc, nrm = S.curl_frame(w, h, sm, 0.0, top, bottom, bow, None, kappa)
        pa = S.curl_frame(w, h, h * k / ns, 0.0, top, bottom, bow, None, kappa)[0]; pb = S.curl_frame(w, h, h * (k + 1) / ns, 0.0, top, bottom, bow, None, kappa)[0]
        yv = (pb - pa); ln = float(np.linalg.norm(yv)); yv = yv / (ln + 1e-9); zv = -np.asarray(nrm, float); zv = zv - yv * (zv @ yv); zv /= np.linalg.norm(zv) + 1e-9
        prims.append(('rbox', tuple(pc), (w / 2, ln / 2 + 0.05, 0.12), 0.05, np.c_[np.cross(yv, zv), yv, zv]))
    return Obj(m, 'paper', anchors=dict(top=(0, h / 2, 0), bottom=(0, -h / 2, 0), TL=(-w / 2 + 1.0, h / 2 - 1.0, 0), TR=(w / 2 - 1.0, h / 2 - 1.0, 0)),
               prims=prims, decals=dec, size=(w, h, thick))

def envelope(w=22.0, h=11.0, draw=None, flap_open=0.0):
    """an envelope: rounded corners, real thickness, the flap's V seam, a stamp box and address lines (or draw(surf))"""
    t = 0.35
    m = S.pslab((0, 0, 0), (w, h, t), corner=0.7, edge=0.12, label=PAPER)
    def face(s):
        sh = s.h
        s.line([(1.5, 1.0), (50, sh * 0.56), (98.5, 1.0)], 1.3, 0.65)                 # flap seam
        tt = np.linspace(-0.6, 0.6, 7); s.line(np.c_[50 + 9 * np.sin(tt), sh * 0.56 - 3.2 * (1 - np.cos(tt))], 1.3, 0.65)
        if draw: draw(s)
        else:
            s.text(30, sh * 0.70, 36, 2, 5.0, a=0.55, weight=1.1)
    return Obj(m, 'envelope', decals=[_decal(_quad(w, h, -t / 2 - 0.005), (100.0, 100.0 * h / w), face, label=PAPER)], prims=[('rbox', (0, 0, 0), (w / 2, h / 2, t / 2), 0.1)], size=(w, h, t))

def cheque(w=20.0, h=9.0, draw=None, bow=10.0, date_filled=0.0):
    """a cheque: a strip of paper with rounded corners and a soft bow; payee and amount lines, a rounded amount box,
    an EMPTY rounded date box top right (date_filled 0..1 scribbles it in), a signature line"""
    m = S.pcurl((0, 0, 0), w, h, bow=bow, top=6.0, thick=0.04, label=PAPER, back=PAPERB, ny=10, corner=0.55)
    def face(s):
        sh = s.h
        s.rrect(2.5, 2.5, 95, sh - 5, 2.0, stroke=1.0, a=0.45)
        UI.icon(s, 'bank', 11, sh * 0.26, 11, a=0.7)
        s.rrect(70, sh * 0.12, 24, sh * 0.2, 2.2, stroke=1.3, a=0.8)                    # date box
        if date_filled > 0: s.text(72.5, sh * 0.23, 19 * date_filled, 1, 4.0, a=0.95, weight=1.8, burg=True, ragged=False)
        s.line([(8, sh * 0.52), (62, sh * 0.52)], 1.0, 0.6); s.rrect(68, sh * 0.42, 26, sh * 0.18, 2.0, stroke=1.2, a=0.7)
        s.line([(8, sh * 0.70), (58, sh * 0.70)], 1.0, 0.5); s.line([(62, sh * 0.86), (94, sh * 0.86)], 1.0, 0.6)
        for k in range(9): s.line([(8 + k * 4.2, sh * 0.88), (10.2 + k * 4.2, sh * 0.88)], 1.6, 0.5)
        if draw: draw(s)
    q = np.array([S.curl_frame(w, h, s_, x, 6.0, 0, bow)[0] for (x, s_) in ((-w / 2, h), (w / 2, h), (w / 2, 0), (-w / 2, 0))]) + [0, 0, -0.01]
    return Obj(m, 'cheque', decals=[_decal(q, (100.0, 100.0 * h / w), face, label=PAPER)], prims=[('rbox', (0, 0, 0), (w / 2, h / 2, 0.1), 0.04)], size=(w, h, 0.04))

def card(draw=None):
    """a bank card: 8.6 x 5.4 cm, corner radius 0.3, a raised chip, a number scribble"""
    w, h, t = 8.6, 5.4, 0.09
    m = merge(S.pslab((0, 0, 0), (w, h, t), corner=0.32, edge=0.03, label=CARD), S.pslab((-2.4, 0.45, -t / 2 - 0.012), (1.15, 0.9, 0.03), corner=0.18, edge=0.01, label=METAL))
    def face(s):
        sh = s.h
        for k in range(4): s.text(10 + k * 21, sh * 0.66, 15, 1, 5.0, a=0.7, weight=1.4, ragged=False, seed=k)
        s.text(10, sh * 0.86, 34, 1, 4.0, a=0.5, weight=1.0, ragged=False); s.circle(80, sh * 0.26, 7, stroke=1.1, a=0.6); s.circle(88, sh * 0.26, 7, stroke=1.1, a=0.6)
        if draw: draw(s)
    return Obj(m, 'card', decals=[_decal(_quad(w, h, -t / 2 - 0.004), (100.0, 100.0 * h / w), face, label=CARD)], prims=[('rbox', (0, 0, 0), (w / 2, h / 2, t / 2), 0.03)], size=(w, h, t))

def banknote(w=15.0, h=7.0, bow=14.0):
    """a banknote: thin paper with a soft bow, an inner border, a portrait oval (faceless), value roundels"""
    m = S.pcurl((0, 0, 0), w, h, bow=bow, thick=0.03, label=LIGHT, back=LIGHT, ny=10, corner=0.45)
    def face(s):
        sh = s.h
        s.rrect(3, 3, 94, sh - 6, 2.5, stroke=1.1, a=0.6)
        s.circle(50, sh / 2, sh * 0.30, tone=0.08, stroke=1.3, ry=sh * 0.36); s.circle(50, sh * 0.42, sh * 0.11, tone=0.24, stroke=1.0)
        for (x, y) in ((12, sh * 0.26), (88, sh * 0.26), (12, sh * 0.74), (88, sh * 0.74)): s.circle(x, y, 5.2, stroke=1.2, a=0.7)
        s.text(22, sh * 0.82, 16, 1, 3.6, a=0.5, weight=1.0, ragged=False); s.text(64, sh * 0.2, 16, 1, 3.6, a=0.5, weight=1.0, ragged=False)
    q = np.array([S.curl_frame(w, h, s_, x, 0, 0, bow)[0] for (x, s_) in ((-w / 2, h), (w / 2, h), (w / 2, 0), (-w / 2, 0))]) + [0, 0, -0.01]
    return Obj(m, 'banknote', decals=[_decal(q, (100.0, 100.0 * h / w), face, label=LIGHT)], prims=[('rbox', (0, 0, 0), (w / 2, h / 2, 0.08), 0.03)], size=(w, h, 0.03))

def book(w=15.0, h=22.0, t=3.2, cover=MID, pages=PAPER):
    """a hardback: two cover boards a little bigger than the page block, a rounded spine, pages you can see.
    Local: spine at -x, covers face +-z, standing on its bottom edge (y = 0 .. h)."""
    cb = 0.28
    ms = [S.pslab((0, h / 2, -t / 2 + cb / 2), (w, h, cb), corner=0.6, edge=0.1, label=cover), S.pslab((0, h / 2, t / 2 - cb / 2), (w, h, cb), corner=0.6, edge=0.1, label=cover)]
    ms.append(S.prbox((-w / 2 + 0.25, h / 2, 0), (0.5, h, t), corner=min(0.24, t * 0.3), edge=0.1, axis=1, label=cover))            # spine
    ms.append(S.prbox((0.18, h / 2, 0), (w - 0.75, h - 0.55, t - 2 * cb + 0.02), corner=0.12, edge=0.05, axis=2, label=pages))     # page block
    return Obj(merge(*ms), 'book', prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, t / 2), 0.2)], size=(w, h, t))

def books_row(n=7, seed=0, lean_last=True, depth=15.0):
    """a row of hardbacks standing on y = 0 along x (starting at x = 0), spines towards the viewer (-z)"""
    rg = np.random.default_rng(seed); x = 0.0; ms = []
    Rs = rot(0, -math.pi / 2, 0)                      # spine (-x) -> towards -z
    for k in range(n):
        t = rg.uniform(2.2, 4.6); hh = rg.uniform(18.0, 26.0); ww = rg.uniform(depth - 2.0, depth)
        b = book(ww, hh, t, cover=(MID, DARK, SOFT, WOODD)[int(rg.integers(0, 4))])
        if lean_last and k == n - 1:                 # the last one leans against the row
            a = 0.26; ms.append(place(b.mesh0, (x + t / 2 * math.cos(a) + hh * math.sin(a) * 0.0 + 0.1, 0, 0), rot(0, 0, a) @ Rs @ rot(0, 0, 0)) if False else place(place(b.mesh0, (0, 0, 0), Rs), (x + t * 0.5 + hh * math.sin(a) + 0.2, 0, 0), rot(0, 0, a)))
            x += t + hh * math.sin(a) + 0.4
        else: ms.append(place(b.mesh0, (x + t / 2, 0, 0), Rs)); x += t + 0.12
    return Obj(merge(*ms), 'books', size=(x, 26.0, depth)), x

def picture(w=40.0, h=30.0, art='mountain', draw=None, border=None, stand=False):
    """a framed picture: moulded frame, mat, glass with a navy shine; art = 'mountain' | 'sun' | 'tree' | 'people'
    (a framed photo: faceless people) or draw(surf). Its back is at z = 0 (hang it on a wall). stand=True adds an
    easel leg and leans it back (for a shelf or desk)."""
    b = border if border is not None else float(np.clip(0.07 * min(w, h), 1.2, 5.0)); mat = 0.9 * b if min(w, h) > 14 else 0.0
    m = S.pframe((0, 0, 0), w, h, border=b, labels=(WOODD, WHITE, PICT), mat=mat)
    dp = float(np.clip(0.55 * b, 1.0, 3.5)); zi = -dp + 0.62 * dp + 0.08
    iw, ih = w - 2 * b - 2 * mat, h - 2 * b - 2 * mat
    def face(s):
        sh = s.h
        if draw: draw(s); return
        if art == 'mountain':
            s.line([(0, sh * 0.8), (28, sh * 0.3), (44, sh * 0.58), (62, sh * 0.18), (100, sh * 0.8)], 1.6, 0.8); s.fill([(0, sh * 0.8), (28, sh * 0.3), (44, sh * 0.58), (62, sh * 0.18), (100, sh * 0.8)], tone=0.16)
            s.circle(82, sh * 0.2, 6, stroke=1.2, a=0.6); s.line([(0, sh * 0.8), (100, sh * 0.8)], 1.2, 0.6)
        elif art == 'sun':
            s.circle(50, sh * 0.62, 16, tone=0.1, stroke=1.5); s.line([(0, sh * 0.62), (100, sh * 0.62)], 1.3, 0.7)
            for k in range(7):
                a = math.pi * (1.1 + 0.133 * k); s.line([(50 + 22 * math.cos(a), sh * 0.62 + 22 * math.sin(a)), (50 + 30 * math.cos(a), sh * 0.62 + 30 * math.sin(a))], 1.3, 0.7)
        elif art == 'tree':
            s.line([(50, sh * 0.9), (50, sh * 0.5)], 2.4, 0.8); s.circle(50, sh * 0.36, 20, tone=0.14, stroke=1.5, ry=sh * 0.26); s.line([(10, sh * 0.9), (90, sh * 0.9)], 1.2, 0.6)
        else:                                            # people: a framed photo of faceless friends
            for (x, k) in ((26, 0.85), (50, 1.0), (74, 0.9)):
                r = sh * 0.13 * k; cy = sh * 0.42
                s.circle(x, cy, r, tone=0.26, stroke=1.2)
                tt = np.linspace(math.pi, 2 * math.pi, 12); shd = np.c_[x + r * 1.9 * np.cos(tt), sh * 0.98 + r * 2.6 * np.sin(tt)]
                s.fill(np.vstack([shd, [(x + r * 1.9, sh), (x - r * 1.9, sh)]]), tone=0.18); s.line(shd, 1.2, 0.75)
    ms = [m]
    R0 = I3; c0 = np.zeros(3)
    if stand:
        lean = 0.20; R0 = rot(lean, 0, 0)
        ms = [place(m, (0, h / 2 * math.cos(lean), h / 2 * math.sin(lean)), R0)]
        ms.append(S.prbox((0, h * 0.26, h * 0.34), (w * 0.14, h * 0.62, 0.5), corner=0.5, edge=0.2, axis=2, R=rot(-0.42, 0, 0), label=WOODD))
        c0 = np.array([0, h / 2 * math.cos(lean), h / 2 * math.sin(lean)])
    q = _quad(iw, ih, zi) @ np.asarray(R0).T + c0
    return Obj(merge(*ms), 'picture', decals=[_decal(q, (100.0, 100.0 * ih / iw), face, label=PICT)], prims=[('rbox', tuple(c0 + np.asarray(R0) @ np.array([0, 0, -dp / 2])), (w / 2, h / 2, dp / 2), 0.3)], size=(w, h, dp))

# ====================================================================== things
def mug(liquid=True, r=4.0, h=9.5, handle_side=1.0):
    """a mug standing on y = 0: 8 cm wide, 9.5 high, a real wall and rim, a base ring, an ear handle (towards +x),
    navy coffee inside"""
    wl = 0.38
    prof = [(0, 0.28), (r - 1.2, 0.28), (r - 1.05, 0.0), (r - 0.55, 0.0), (r - 0.28, 0.14), (r - 0.08, 0.6), (r, 1.8), (r, h - 0.5), (r - 0.04, h - 0.18),
            (r - wl / 2, h), (r - wl + 0.04, h - 0.18), (r - wl, h - 0.5), (r - wl, 1.2), (r - wl - 0.4, 0.75), (0, 0.7)]
    ms = [S.plathe2(prof, label=LIGHT, n=30)]
    hx = handle_side
    path = [(hx * (r - 0.15), h * 0.91), (hx * (r + 1.9), h * 0.95), (hx * (r + 3.5), h * 0.89), (hx * (r + 3.95), h * 0.72), (hx * (r + 3.95), h * 0.54), (hx * (r + 3.95), h * 0.34), (hx * (r + 3.5), h * 0.17),
            (hx * (r + 1.9), h * 0.11), (hx * (r - 0.15), h * 0.13)]
    t = np.linspace(0, 1, len(path)); tt = np.linspace(0, 1, 19); P = np.c_[np.interp(tt, t, [p[0] for p in path]), np.interp(tt, t, [p[1] for p in path]), np.zeros(19)]
    P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    ms.append(S.ptube(P, 0.55, label=LIGHT, n=10, caps=False))
    if liquid: ms.append(S.pcyl((0, h * 0.80, 0), r - wl - 0.01, 0.06, edge=0.01, label=LIQUID, n=24))
    hc = (hx * (r + 1.7), h * 0.54, 0.0)
    return Obj(merge(*ms), 'mug', anchors=dict(handle=hc, bar=(hx * (r + 3.95), h * 0.54, 0.0), rim=(0, h, 0)), prims=[('cyl', (0, 0, 0), (0, h, 0), r)] + [('cap', tuple(P[i]), tuple(P[i + 1]), 0.55) for i in range(0, 18)], size=(2 * r, h, 2 * r))

def glass(h=12.0, r=3.4, fill=0.6):
    """a drinking glass on y = 0: a thick base, thin walls with a navy shine, the drink (navy) up to `fill`"""
    r0 = r * 0.86; fh = 1.1 + (h - 1.4) * fill
    rr = lambda y: r0 + (r - r0) * y / h
    prof = [(0, 0), (r0 - 0.3, 0), (r0, 0.3), (rr(1.1), 1.1)]; labs = [GLASS, GLASS, GLASS]
    if fill > 0: prof += [(rr(fh), fh)]; labs += [LIQUID]
    prof += [(rr(h - 0.15), h - 0.15), (r - 0.12, h), (r - 0.26, h - 0.15)]; labs += [GLASS, GLASS, GLASS]
    if fill > 0: prof += [(rr(fh) - 0.26, fh + 0.02), (0, fh + 0.02)]; labs += [GLASS, LIQUID]
    else: prof += [(rr(1.1) - 0.26, 1.1), (0, 1.1)]; labs += [GLASS, GLASS]
    return Obj(S.plathe2(prof, labels=labs, n=28), 'glass', anchors=dict(rim=(0, h, 0)), prims=[('cyl', (0, 0, 0), (0, h, 0), r)], size=(2 * r, h, 2 * r))

def box(w=40.0, h=30.0, d=30.0, tape=True, sticker=True):
    """a cardboard box standing on y = 0: bevelled edges, the top flaps' seam under a strip of tape that runs over the
    top and a hand's width down both ends, a rounded shipping label on the front"""
    bc = float(np.clip(0.05 * min(w, h, d), 0.9, 2.2)); ms = [S.prbox((0, h / 2, 0), (w, h, d), corner=bc, edge=min(bc, 1.1), axis=1, label=SOFT)]
    if tape:
        tw = min(6.0, d * 0.22)
        ms.append(S.prbox((0, h + 0.03, 0), (w + 0.06, 0.1, tw), corner=0.3, edge=0.04, axis=1, label=TAPE))
        for sx in (-1, 1): ms.append(S.prbox((sx * (w / 2 + 0.03), h - 4.2, 0), (0.1, 8.6, tw), corner=0.3, edge=0.04, axis=0, label=TAPE))
    dec = []
    if sticker:
        sw, shh = min(12.0, w * 0.34), min(8.0, h * 0.3)
        ms.append(S.pslab((w * 0.22, h * 0.62, -d / 2 - 0.02), (sw, shh, 0.05), corner=0.6, edge=0.02, label=PAPER))
        dec.append(_decal(_quad(sw, shh, -d / 2 - 0.05, cx=w * 0.22, cy=h * 0.62), (100.0, 100.0 * shh / sw), lambda s: (s.text(10, s.h * 0.3, 60, 3, s.h * 0.2, a=0.6, weight=1.1), None)[1], label=PAPER))
    def top(s):
        s.line([(0, s.h * 0.5), (100, s.h * 0.5)], 1.2, 0.5)
    return Obj(merge(*ms), 'box', anchors=dict(top=(0, h, 0), bottomL=(-w / 2, 0, 0), bottomR=(w / 2, 0, 0)), prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, d / 2), 0.9)], decals=dec, size=(w, h, d))

def coin(r=1.25, t=0.2):
    """a coin lying on y = 0: a rim and a rounded edge"""
    ms = [S.pcyl((0, 0, 0), r, t, edge=0.07, label=METAL, n=18), S.pcyl((0, t - 0.02, 0), r * 0.8, 0.04, edge=0.01, label=FINE, n=16)]
    return Obj(merge(*ms), 'coin', prims=[('cyl', (0, 0, 0), (0, t, 0), r)], size=(2 * r, t, 2 * r))

# ====================================================================== more things people hold (v12)
def bottle(h=22.0, r=3.2, fill=0.7):
    """a plastic drinks bottle on y = 0: rounded base, shoulders, a neck with a screw cap; the drink (navy) inside"""
    prof = [(0, 0.5), (r * 0.5, 0.35), (r - 0.5, 0.0), (r - 0.12, 0.25), (r, 0.9), (r, h * 0.56), (r - 0.25, h * 0.60), (r, h * 0.64), (r, h * 0.70),
            (r * 0.82, h * 0.80), (r * 0.48, h * 0.88), (1.25, h * 0.91), (1.25, h * 0.94), (1.5, h * 0.945), (1.5, h * 0.955), (1.25, h * 0.96)]
    labs = [GLASS] * 2 + [LIQUID] * (4 if fill > 0.5 else 0) + [GLASS] * (len(prof) - 1 - 2 - (4 if fill > 0.5 else 0))
    ms = [S.plathe2(prof, labels=labs, n=26), S.pcyl((0, h * 0.955, 0), 1.48, h * 0.045, edge=0.25, label=MID, n=18)]
    return Obj(merge(*ms), 'bottle', anchors=dict(rim=(0, h, 0)), prims=[('cyl', (0, 0, 0), (0, h * 0.72, 0), r), ('cap', (0, h * 0.72, 0), (0, h - 1.3, 0), 1.3)], size=(2 * r, h, 2 * r))

def pen(L=14.2, r=0.45):
    """a ballpoint pen standing on its tip (y = 0): a cone tip, a grip section, a barrel, a clip, a click button"""
    prof = [(0, 0), (0.07, 0.0), (0.12, 0.25), (r * 0.6, 1.3), (r, 1.9), (r + 0.06, 2.1), (r + 0.06, 4.6), (r, 4.8), (r, L - 1.4), (r - 0.05, L - 1.3), (r - 0.05, L - 0.9),
            (r * 0.62, L - 0.85), (r * 0.62, L - 0.15), (r * 0.5, L), (0, L)]
    labs = [METAL] * 4 + [DARK] * 4 + [MID] * 2 + [METAL] * 4
    ms = [S.plathe2(prof, labels=labs, n=14)]
    ms.append(S.prbox((0, L - 3.6, -r - 0.12), (0.34, 4.4, 0.12), corner=0.12, edge=0.04, axis=2, label=METAL))       # clip
    return Obj(merge(*ms), 'pen', anchors=dict(tip=(0, 0, 0), grip=(0, 3.2, 0), top=(0, L, 0)), prims=[('cap', (0, 0.9, 0), (0, L - 0.5, 0), r + 0.05), ('cap', (0, 0.1, 0), (0, 0.9, 0), 0.15)], size=(2 * r, L, 2 * r))

def plate(r=13.0, food=None):
    """a dinner plate on y = 0: a foot ring, a shallow well, a raised rim with a rolled edge. r = 7.5 is a saucer.
    food = 'rice' piles a rounded heap on it."""
    k = r / 13.0
    prof = [(0, 0.35 * k), (r * 0.52, 0.35 * k), (r * 0.55, 0.0), (r * 0.60, 0.0), (r * 0.64, 0.4 * k), (r * 0.80, 1.0 * k), (r * 0.97, 1.75 * k), (r, 1.95 * k), (r * 0.985, 2.12 * k),
            (r * 0.93, 2.0 * k), (r * 0.76, 1.3 * k), (r * 0.62, 0.78 * k), (r * 0.56, 0.7 * k), (0, 0.7 * k)]
    ms = [S.plathe2(prof, label=LIGHT, n=34)]
    if food == 'rice': ms.append(S.pball((0, 0.7 * k, 0), (r * 0.5, r * 0.26, r * 0.5), label=WHITE, n=16))
    return Obj(merge(*ms), 'plate', anchors=dict(rim=(r, 2.0 * k, 0), centre=(0, 0.7 * k, 0)),
               prims=[('cyl', (0, 0.0, 0), (0, 0.75 * k, 0), r * 0.64), ('ring', (0, 1.45 * k, 0), (0, 1, 0), r * 0.84, 0.62 * k)] + ([('ell', (0, 0.7 * k, 0), (r * 0.5, r * 0.26, r * 0.5))] if food else []), size=(2 * r, 2.1 * k, 2 * r))

def book_open(w=15.0, h=22.0, t=3.2):
    """an open hardback lying on y = 0, pages up, its spine along z at x = 0: two cover boards, two page blocks that
    hump up from the gutter the way real pages do, scribbled text on both pages"""
    cb = 0.28; ht = t / 2
    ms = []; dec = []
    for sx in (-1, 1):
        ms.append(S.prbox((sx * w / 2, cb / 2, 0), (w, cb, h), corner=0.35, edge=0.1, axis=1, label=MID))
        # the page block: a soft hump (thicker towards the gutter)
        nx = 9; xs = np.linspace(0.12, w - 0.5, nx); top = cb + ht * (0.55 + 0.45 * np.sin(np.clip((1 - xs / w), 0, 1) * math.pi * 0.62 + 0.25))
        top[0] = cb + ht * 0.55
        pts = [(sx * x_, y_) for x_, y_ in zip(xs, top)]
        V = []; Nn = []; T = []
        for k, (x_, y_) in enumerate(pts):
            for z_ in (-h / 2 + 0.3, h / 2 - 0.3): V.append((x_, y_, z_)); Nn.append((0, 1, 0))
        for k in range(nx - 1): T += [(2 * k, 2 * k + 1, 2 * k + 2), (2 * k + 1, 2 * k + 3, 2 * k + 2)]
        V = np.array(V, float); T = np.array(T); Nn = np.array(Nn, float)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); fl = fn[:, 1] < 0; T[fl] = T[fl][:, ::-1]
        ms.append((V, Nn, T, np.full(len(T), PAPER)))
        ms.append(S.prbox((sx * (w / 2 - 0.1), cb + ht * 0.38, 0), (w - 0.6, ht * 0.76, h - 0.55), corner=0.1, edge=0.05, axis=1, label=PAPERB))   # the page edges
        q = np.array([[sx * (0.6 if sx > 0 else w - 0.9), cb + ht + 0.02, h / 2 - 0.9], [sx * (w - 0.9 if sx > 0 else 0.6), cb + ht + 0.02, h / 2 - 0.9],
                      [sx * (w - 0.9 if sx > 0 else 0.6), cb + ht * 0.9, -h / 2 + 0.9], [sx * (0.6 if sx > 0 else w - 0.9), cb + ht * 0.9, -h / 2 + 0.9]])
        dec.append(_decal(q, (100.0, 100.0 * (h - 1.8) / (w - 1.5)), _scribble_page(13, title=False, margin=9.0), label=PAPER))
    return Obj(merge(*ms), 'book_open', anchors=dict(gutter=(0, cb + ht * 0.6, 0)), decals=dec, prims=[('rbox', (0, (cb + ht) / 2, 0), (w, (cb + ht) / 2, h / 2), 0.25)], size=(2 * w, cb + ht, h))

def suitcase(w=52.0, h=36.0, d=20.0):
    """a hard suitcase standing on y = 0: a rounded shell with ribs, a centre seam with latches, corner wheels, a top
    carry handle (a real loop you can put fingers through)"""
    ms = [S.prbox((0, h / 2 + 2.2, 0), (w, h, d), corner=5.0, edge=2.6, axis=2, label=MID)]
    ms.append(S.prbox((0, h / 2 + 2.2, 0), (w + 0.25, h + 0.25, 0.9), corner=5.1, edge=0.3, axis=2, label=DARK))                 # the seam band
    for x in (-w * 0.3, -w * 0.1, w * 0.1, w * 0.3):
        for sz in (-1, 1): ms.append(S.prbox((x, h / 2 + 2.2, sz * (d / 2 + 0.02)), (1.6, h * 0.78, 0.5), corner=0.7, edge=0.2, axis=2, label=MID))   # ribs
    for x in (-w * 0.26, w * 0.26): ms.append(S.prbox((x, h + 2.2 - 0.2, 0), (3.6, 1.0, 2.6), corner=0.5, edge=0.3, axis=1, label=METAL))   # latches
    for x in (-w / 2 + 5.5, w / 2 - 5.5):
        for sz in (-1, 1): ms.append(place(S.pcyl((0, 0, 0), 2.2, 1.6, edge=0.5, label=DARK, n=16), (x, 2.2, sz * (d / 2 - 2.6) - 0.8), rot(math.pi / 2, 0, 0)))
    hb = h + 2.2
    P = [(-7.0, hb - 0.2, 0), (-6.6, hb + 2.6, 0), (-4.8, hb + 4.3, 0), (0, hb + 4.6, 0), (4.8, hb + 4.3, 0), (6.6, hb + 2.6, 0), (7.0, hb - 0.2, 0)]
    tt = np.linspace(0, 1, len(P)); t2 = np.linspace(0, 1, 17); Pp = np.c_[np.interp(t2, tt, [p[0] for p in P]), np.interp(t2, tt, [p[1] for p in P]), np.zeros(17)]
    Pp[1:-1] = 0.25 * Pp[:-2] + 0.5 * Pp[1:-1] + 0.25 * Pp[2:]
    ms.append(S.ptube(Pp, 0.95, label=DARK, n=10, caps=False))
    return Obj(merge(*ms), 'suitcase', anchors=dict(handle=(0, hb + 4.5, 0)), prims=[('rbox', (0, h / 2 + 2.2, 0), (w / 2, h / 2, d / 2), 2.6), ('cap', (-4.6, hb + 4.5, 0), (4.6, hb + 4.5, 0), 0.95)], size=(w, h + 6.8, d))

def trolley(w=52.0, L=86.0, load=None):
    """a supermarket trolley standing on y = 0, pushed towards +z: a wire basket that narrows to the front, a frame on
    four castors, a push bar with a plastic sleeve at the back (towards -z), a child-seat flap. load = list of Objs."""
    ms = []; hb = 102.0; yb0, yb1 = 46.0, 98.0; zb, zf = -L / 2 + 6, L / 2; wf = w * 0.84
    def loop(y, w0, w1, z0, z1, r_=0.55, n_=5):
        c = [(-w0 / 2, y, z0), (w0 / 2, y, z0), (w1 / 2, y, z1), (-w1 / 2, y, z1)]; P = []
        for k in range(4):
            a, b_ = np.array(c[k], float), np.array(c[(k + 1) % 4], float); rr = 4.0
            d_ = (b_ - a) / np.linalg.norm(b_ - a); P += [a + d_ * rr, b_ - d_ * rr]
        return S.ptube(np.array(P), r_, label=METAL, n=8, closed=True)
    ms += [loop(yb1, w, wf, zb, zf, 0.7), loop(yb0, w * 0.86, wf * 0.82, zb + 4, zf - 5, 0.5)]
    for y in np.linspace(yb0, yb1, 6)[1:-1]:                           # the wires round the basket
        u = (y - yb0) / (yb1 - yb0); ms.append(loop(y, w * (0.86 + 0.14 * u), wf * (0.82 + 0.18 * u), zb + 4 * (1 - u), zf - 5 * (1 - u), 0.22))
    def wire(p0, p1, r_=0.22): ms.append(S.ptube(np.array([p0, p1], float), r_, label=METAL, n=6))
    for u in np.linspace(0.06, 0.94, 9):                               # uprights: two long sides, the front and the back
        for sx in (-1, 1):
            z0_ = zb + 4 + (zf - 5 - zb - 4) * u; z1_ = zb + (zf - zb) * u
            wire((sx * (w * 0.86 + (wf * 0.82 - w * 0.86) * u) / 2, yb0, z0_), (sx * (w + (wf - w) * u) / 2, yb1, z1_))
    for u in np.linspace(0.1, 0.9, 6):
        wire(((u - 0.5) * wf * 0.82, yb0, zf - 5), ((u - 0.5) * wf, yb1, zf)); wire(((u - 0.5) * w * 0.86, yb0, zb + 4), ((u - 0.5) * w, yb1, zb))
        wire(((u - 0.5) * w * 0.86, yb0, zb + 4), ((u - 0.5) * wf * 0.82, yb0, zf - 5))
    # the frame: two side tubes from the back castors up to the bar, a base rail to the front castors
    for sx in (-1, 1):
        P = np.array([(sx * w * 0.42, 12, zb - 2), (sx * w * 0.42, 40, zb - 5), (sx * w * 0.46, 84, zb - 9), (sx * w * 0.46, hb, zb - 12)], float)
        ms.append(S.ptube(P, 1.25, label=METAL, n=10))
        ms.append(S.ptube(np.array([(sx * w * 0.42, 12, zb - 2), (sx * w * 0.40, 13, 0), (sx * wf * 0.40, 15, zf - 12), (sx * wf * 0.40, 30, zf - 9), (sx * wf * 0.40, yb0, zf - 7)], float), 1.15, label=METAL, n=10))
        for z in (zb - 2, zf - 14):                                    # castors: a fork and a wheel
            ms.append(S.prbox((sx * w * 0.41 if z < 0 else sx * wf * 0.40, 8.2, z - 1.0), (2.6, 6.0, 4.6), corner=1.0, edge=0.5, axis=0, label=METAL))
            ms.append(place(S.pcyl((0, 0, 0), 5.0, 2.4, edge=0.8, label=DARK, n=18), ((sx * w * 0.41 if z < 0 else sx * wf * 0.40) - 1.2, 5.0, z - 2.2), rot(0, 0, math.pi / 2)))
    zbar = zb - 12
    ms.append(S.ptube(np.array([(-w * 0.46, hb, zbar), (w * 0.46, hb, zbar)], float), 1.25, label=METAL, n=10))
    ms.append(S.ptube(np.array([(-w * 0.36, hb, zbar), (w * 0.36, hb, zbar)], float), 1.6, label=DARK, n=12))                       # the plastic sleeve
    ms.append(S.prbox((0, 78.0, zb + 1.2), (w * 0.72, 30.0, 0.8), corner=3.0, edge=0.3, axis=2, R=rot(0.16, 0, 0), label=FINE))       # child-seat flap
    held = []
    if load:
        for o in load: ms.append(o.mesh); held.append(o)
    return Obj(merge(*ms), 'trolley', anchors=dict(bar=(0, hb, zbar), basket=(0, yb0 + 1, 4.0), barL=(-w * 0.25, hb, zbar), barR=(w * 0.25, hb, zbar)),
               prims=[('cap', (-w * 0.46, hb, zbar), (w * 0.46, hb, zbar), 1.6)], size=(w, hb + 2, L + 14))

def steering_wheel(r=19.0):
    """a steering wheel facing -z (towards the driver), centre at the origin: a thick rim, a hub with a horn pad, three
    spokes, the column behind it"""
    th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    ms = [S.ptube(np.c_[r * np.cos(th), r * np.sin(th), np.zeros(40)], 1.55, label=DARK, n=12, closed=True)]
    ms.append(place(S.pcyl((0, 0, 0), 6.2, 3.4, edge=1.4, label=DARK, n=22), (0, 0, 2.6), rot(-math.pi / 2, 0, 0)))
    ms.append(place(S.pcyl((0, 0, 0), 3.4, 0.5, edge=0.2, label=MID, n=18), (0, 0, -0.9), rot(-math.pi / 2, 0, 0)))
    for a in (0.0, math.pi, -math.pi / 2):
        P = np.array([(5.0 * math.cos(a), 5.0 * math.sin(a), 1.4), ((r - 1.0) * math.cos(a), (r - 1.0) * math.sin(a), 0.3)])
        ms.append(S.ptube(P, [2.0, 1.5], label=DARK, n=10, caps=False))
    ms.append(place(S.pcyl((0, 0, 0), 3.2, 16.0, edge=0.6, label=MID, n=16), (0, 0, 2.0), rot(math.pi / 2, 0, 0)))                 # the column
    return Obj(merge(*ms), 'wheel', anchors=dict(three=(r, 0, 0), nine=(-r, 0, 0)), prims=[('ring', (0, 0, 0), (0, 0, 1), r, 1.55)], size=(2 * r + 3, 2 * r + 3, 20.0))

def umbrella(open_=1.0, r=52.0, L=88.0, ribs=8, res=1):
    """an umbrella held by its handle (the handle's grip is centred on the origin, the shaft runs up +y): a curved
    crook handle, a thin shaft, a canopy of panels that sag between the ribs, a tip. open_ 0 = rolled, 1 = open."""
    ms = [S.ptube(np.array([(0, 6.5, 0), (0, L, 0)], float), 0.5, label=METAL, n=8)]
    hp = [(0, 7.0, 0), (0, -5.0, 0), (0.3, -7.6, 0), (1.6, -9.6, 0), (3.6, -10.3, 0), (5.6, -9.5, 0), (6.7, -7.6, 0), (6.9, -5.6, 0)]
    ms.append(S.ptube(np.array(hp, float), 1.25, label=WOODD, n=12))
    ms.append(S.pcyl((0, L, 0), 0.7, 5.0, edge=0.3, label=DARK, n=10))
    ro = r * (0.10 + 0.90 * open_); hc = L - 2.0; sag = (12.0 + 30.0 * (1 - open_)) * (r / 52.0) + (0 if open_ > 0.5 else 30)
    nu, nv = 8 * res + 1, ribs * 6 * res; V = []; Nn = []                 # v13: res = a finer canopy (round holes, prints)
    for i in range(nu):
        u = i / (nu - 1)
        for j in range(nv):
            a = 2 * math.pi * j / nv; scal = 1.0 - 0.07 * u * u * (1 - abs(math.cos(a * ribs / 2)))       # the edge dips in between the ribs
            rr_ = ro * math.sin(u * math.pi / 2) * scal; y_ = hc - sag * (1 - math.cos(u * math.pi / 2)) - 2.4 * u * u * (1 - abs(math.cos(a * ribs / 2)))
            V.append((rr_ * math.cos(a), y_, rr_ * math.sin(a))); Nn.append((math.cos(a) * u, 1.0 - 0.6 * u, math.sin(a) * u))
    V = np.array(V); Nn = np.array(Nn); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    i, j = np.mgrid[0:nu - 1, 0:nv]; a_ = (i * nv + j).ravel(); b_ = (i * nv + (j + 1) % nv).ravel()
    T = np.vstack([np.c_[a_, a_ + nv, b_], np.c_[b_, a_ + nv, b_ + nv]])
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); fl = (fn * Nn[T].sum(1)).sum(1) < 0; T[fl] = T[fl][:, ::-1]
    T2 = T[:, ::-1].copy()                                             # the underside too
    ms.append((np.vstack([V, V - Nn * 0.15]), np.vstack([Nn, -Nn]), np.vstack([T, T2 + len(V)]), np.r_[np.full(len(T), FABRIC), np.full(len(T2), SOFT)]))
    for k in range(ribs):                                              # ribs and stretchers
        a = 2 * math.pi * k / ribs; us = np.linspace(0, 1, 7)
        P = np.c_[ro * np.sin(us * math.pi / 2) * math.cos(a), hc - sag * (1 - np.cos(us * math.pi / 2)) - 0.25, ro * np.sin(us * math.pi / 2) * math.sin(a)]
        ms.append(S.ptube(P, 0.22, label=METAL, n=5))
        if open_ > 0.5: ms.append(S.ptube(np.array([(0, hc - sag * 1.35, 0), P[3]]), 0.18, label=METAL, n=5))
    if open_ > 0.5: ms.append(S.pcyl((0, hc - sag * 1.35 - 1.2, 0), 1.0, 2.4, edge=0.3, label=DARK, n=10))                               # the runner
    return Obj(merge(*ms), 'umbrella', anchors=dict(tip=(0, L + 5, 0), top=(0, hc, 0)), prims=[('cap', (0, -6.0, 0), (0, 7.0, 0), 1.25), ('cap', (0, 7.0, 0), (0, L, 0), 0.5)], size=(2 * ro, L + 15, 2 * ro))

def stamp(w=7.0, d=3.4, mark=None, hl=11.6):
    """a rubber stamp standing on y = 0: a rounded mount with a rubber pad under it, a turned handle long enough for a
    whole fist (hl = the length of its straight part, cm) with a knob on top. The grip is round the handle; anchor
    'face' is the middle of the rubber, 'handle' the middle of the part the fist closes on."""
    ms = [S.prbox((0, 0.3, 0), (w - 0.3, 0.6, d - 0.3), corner=0.5, edge=0.15, axis=1, label=DARK), S.prbox((0, 1.45, 0), (w, 1.9, d), corner=0.8, edge=0.5, axis=1, label=WOOD)]
    y0 = 3.6; y1 = y0 + hl                                             # the straight part of the handle
    prof = [(0, 2.3), (1.5, 2.3), (1.62, 2.55), (1.25, 3.0), (1.05, y0), (1.05, y1), (1.2, y1 + 0.5), (1.7, y1 + 1.2), (1.9, y1 + 2.1), (1.65, y1 + 3.1), (0.9, y1 + 3.7), (0, y1 + 3.8)]
    ms.append(S.plathe2(prof, label=WOODD, n=20))
    return Obj(merge(*ms), 'stamp', anchors=dict(face=(0, 0, 0), handle=(0, (y0 + y1) / 2.0, 0)),
               prims=[('rbox', (0, 1.2, 0), (w / 2, 1.2, d / 2), 0.5), ('cap', (0, y0, 0), (0, y1, 0), 1.05), ('ball', (0, y1 + 2.1, 0), 1.9)], size=(w, y1 + 3.8, d))

def keys(n=3):
    """a bunch of keys held by one key: that key lies in the x-y plane, its round bow at the origin, its blade towards
    +x; the ring hangs from the bow with the other keys and a fob on it"""
    def key(c, R, Lb=3.6):
        ms_ = [place(S.pcyl((0, 0, 0), 1.15, 0.22, edge=0.08, label=METAL, n=18), (0, 0, -0.11), rot(math.pi / 2, 0, 0))]
        ms_.append(S.prbox((1.0 + Lb / 2, 0, 0), (Lb, 0.62, 0.2), corner=0.2, edge=0.06, axis=2, label=METAL))
        for k_, hh in enumerate((0.22, 0.32, 0.18, 0.3)): ms_.append(S.prbox((2.0 + k_ * 0.62, -0.31 - hh / 2, 0), (0.4, hh, 0.18), corner=0.08, edge=0.04, axis=2, label=METAL))
        return place(merge(*ms_), c, R)
    ms = [key((0, 0, 0), I3)]
    th = np.linspace(0, 2 * math.pi, 22, endpoint=False); rc = np.array([-1.0, -1.7, 0.0])
    ms.append(S.ptube(np.c_[rc[0] + 1.45 * np.cos(th) * 0.35, rc[1] + 1.45 * np.sin(th), 1.45 * np.cos(th) * 0.94], 0.1, label=METAL, n=6, closed=True))
    for k in range(1, n):
        ms.append(key(rc + np.array([0.15 * k, -2.3, 0.5 * (k - 1.5)]), rot(0.5 * (k - 1.4), 0.25 * k, -math.pi / 2 + 0.22 * (k - 1.5))))
    ms.append(S.prbox(rc + np.array([-0.4, -4.4, -0.7]), (2.2, 3.4, 0.7), corner=0.8, edge=0.3, axis=2, R=rot(0, 0.5, 0.2), label=DARK))        # the fob
    # v12.2: the ring as a collision shape too (a finger can hook through it) and its centre as an anchor
    rax = np.array([0.35 * 1.45, 0.0, 0.94 * 1.45]); rax = np.cross(rax, [0, 1.0, 0]); rax /= np.linalg.norm(rax)
    return Obj(merge(*ms), 'keys', anchors=dict(tip=(4.6, 0, 0), ring=tuple(rc)),
               prims=[('rbox', (0, 0, 0), (1.15, 1.15, 0.11), 0.08), ('rbox', (2.8, 0, 0), (1.8, 0.31, 0.1), 0.06), ('ring', tuple(rc), tuple(rax), 1.45, 0.1)], size=(6.0, 7.0, 1.5))
