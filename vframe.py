"""vframe.py - framework for the 3D-realism voiceover video: sets, cached static geometry, one sun,
actors and 2D crayon overlays, drawn far-to-near in the Truth Butcher pencil look."""
import os
import sys, os, math, numpy as np, cv2
YAW3Q = float(os.environ.get('TB_YAW', 0))      # v7.3: straight-on (flat 2D stage) by default; TB_YAW=30 or yaw=30 per camera for a three-quarter shot
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ink')); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scene'))
from tbink import Ink, to_u8, rng_for, Layer
from scene3d import Cam, loose_loop
from draw3d import draw_mesh, buffers, ssao, crop_buffers, mesh_buffers
from shadow import Sun, unproject
PLATES = os.environ.get('TB_PLATES', '1') == '1'   # v16: reuse the drawn set between frames
FORCE_PLATE = os.environ.get('TB_FORCE_PLATE', '0') == '1'
import env as EV

W, H, FPS = int(os.environ.get('TB_W', 1920)), int(os.environ.get('TB_H', 1080)), 24
U = W / 1920.0                                  # multiply hand-placed pixel sizes by U so they scale with resolution
CLS = ['road', 'kerb', 'verge', 'slab', 'wall', 'glass', 'glass_lit', 'frame', 'door', 'roof', 'chimney', 'bark', 'leaves', 'metal', 'dark',
       'wood', 'woodd', 'floor', 'sheet', 'shade', 'rug', 'curtain', 'cork', 'paper', 'canvas', 'seam', 'mug', 'book', 'fabric', 'tv', 'screen',
       'pot', 'mapb', 'ceiling', 'tile', 'outside', 'plaster', 'art', 'glassb', 'cushion', 'coat']
STY = {
    'road': (0.05, None), 'kerb': (0.06, None), 'verge': (0.12, (1.55, 6.0, 0.30)), 'slab': (0.0, None), 'wall': (0.02, None),
    'glass': (0.34, (0.8, 3.6, 0.55)), 'glass_lit': (0.12, (0.8, 6.0, 0.3)), 'frame': (0.0, None), 'door': (0.18, (1.55, 4.2, 0.42)),
    'roof': (0.14, (0.25, 5.5, 0.35)), 'chimney': (0.10, (1.55, 5.0, 0.35)), 'bark': (0.30, (1.5, 3.4, 0.6)), 'leaves': (0.10, (0.9, 5.0, 0.35)),
    'metal': (0.18, (1.55, 3.5, 0.5)), 'dark': (0.55, (0.8, 3.0, 0.6)), 'wood': (0.10, (0.05, 4.5, 0.35)), 'woodd': (0.26, (0.05, 3.8, 0.5)),
    'floor': (0.06, (0.02, 7.0, 0.22)), 'sheet': (0.0, None), 'shade': (0.06, None), 'rug': (0.16, (0.7, 4.0, 0.35)), 'curtain': (0.12, (1.56, 4.5, 0.35)),
    'cork': (0.18, (0.9, 5.5, 0.28)), 'paper': (0.0, None), 'canvas': (0.06, None), 'seam': (0.25, None), 'mug': (0.05, None), 'book': (0.28, (1.55, 3.0, 0.5)),
    'fabric': (0.20, (1.0, 4.2, 0.38)), 'tv': (0.45, (0.3, 3.0, 0.6)), 'screen': (0.08, None), 'pot': (0.16, (1.55, 4.0, 0.4)), 'mapb': (0.04, None),
    'ceiling': (0.14, (0.0, 7.0, 0.22)), 'tile': (0.05, (0.02, 9.0, 0.18)), 'outside': (0.12, (1.57, 6.0, 0.28)), 'plaster': (0.10, None),
    'art': (0.45, (0.8, 2.6, 0.7)), 'glassb': (0.16, (0.8, 4.0, 0.35)), 'cushion': (0.14, (0.9, 4.4, 0.35)), 'coat': (0.30, (1.45, 3.6, 0.5)),
}
STYLE = {i: dict(tone=STY[c][0], hatch=STY[c][1], refl=c in ('glass', 'glassb')) for i, c in enumerate(CLS)}
STYLE[CLS.index('leaves')].update(tone=0.02, scribble=True, soft=True)      # v9: leafy crowns - scalloped outline, little leaf curls, few inner lines
import objects as _OB                               # v12: the object library's own materials are set classes too ('ob0' .. 'ob19')
OB0 = len(CLS)
for _k in sorted(_OB.STYLE):
    CLS.append('ob%d' % _k); STYLE[OB0 + _k] = dict(_OB.STYLE[_k])

SETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sets')
def set_path(name):
    """'bedroom' -> scene/sets/set_bedroom.npz ; 'street3d' -> scene/sets/street3d.npz ; full paths pass through"""
    if os.path.exists(name): return name
    for c in (name, 'set_%s' % name):
        p = os.path.join(SETS, c if c.endswith('.npz') else c + '.npz')
        if os.path.exists(p): return p
    raise FileNotFoundError(name)

def load_set(path):
    S = np.load(set_path(path)); out = {}
    for g in sorted({k.split('__')[0] for k in S.files}):
        C = S[g + '__C']
        out[g] = (S[g + '__V'], S[g + '__N'], S[g + '__T'], np.array([CLS.index(c) if c in CLS else 4 for c in C]))
    return out

# ------------------------------------------------------------------ simple meshes for moving props (world cm)
def _faces_box():
    I = lambda x, y, z: x * 4 + y * 2 + z
    return np.array([[I(0, 0, 0), I(0, 1, 0), I(0, 1, 1)], [I(0, 0, 0), I(0, 1, 1), I(0, 0, 1)], [I(1, 0, 0), I(1, 0, 1), I(1, 1, 1)], [I(1, 0, 0), I(1, 1, 1), I(1, 1, 0)],
                     [I(0, 0, 0), I(0, 0, 1), I(1, 0, 1)], [I(0, 0, 0), I(1, 0, 1), I(1, 0, 0)], [I(0, 1, 0), I(1, 1, 0), I(1, 1, 1)], [I(0, 1, 0), I(1, 1, 1), I(0, 1, 1)],
                     [I(0, 0, 0), I(1, 0, 0), I(1, 1, 0)], [I(0, 0, 0), I(1, 1, 0), I(0, 1, 0)], [I(0, 0, 1), I(0, 1, 1), I(1, 1, 1)], [I(0, 0, 1), I(1, 1, 1), I(1, 0, 1)]])
FB = _faces_box()

def rot(rx=0.0, ry=0.0, rz=0.0):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

ROUND = float(os.environ.get('TB_ROUND', '1'))      # v11.1: every box has soft rounded corners (TB_ROUND=0: sharp boxes)

def _rlist(h, r, m):
    """coordinates along one axis of a rounded-box face: bevel points spaced by equal angles, then the flat middle"""
    if r <= 1e-6: return np.array([-h, h])
    t = r * np.tan(np.linspace(math.pi / 4, 0, m + 1))        # offsets from the inner edge, 45 deg .. 0
    lo = -(h - r) - t
    return np.concatenate([lo, -lo[::-1]]) if h - r > 1e-6 else np.concatenate([lo, -lo[::-1][1:]])

def rounded_box(size, rad=None, m=2):
    """box centred at 0 with rounded edges and corners (ellipsoidal where the radii differ per axis); smooth normals"""
    h = np.asarray(size, float) / 2
    if rad is None:
        s = np.sort(np.asarray(size, float)); R0 = min(0.12 * s[1], 20.0) * ROUND
        rad = np.minimum(R0, 0.45 * np.asarray(size, float))
    r = np.maximum(np.asarray(rad, float), 1e-4)
    Vs, Ns, Ts, base = [], [], [], 0
    for a in range(3):
        b, c = [x for x in range(3) if x != a]
        Lb, Lc = _rlist(h[b], r[b], m), _rlist(h[c], r[c], m)
        for sg in (-1.0, 1.0):
            G = np.zeros((len(Lb), len(Lc), 3)); G[..., b] = Lb[:, None]; G[..., c] = Lc[None, :]; G[..., a] = sg * h[a]
            P = G.reshape(-1, 3); q = np.clip(P, -(h - r), h - r); d = P - q
            e = d / r; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            V = q + e * r; Nn = e / r; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
            nb, nc = len(Lb), len(Lc); i, j = np.mgrid[0:nb - 1, 0:nc - 1]; k = (i * nc + j).ravel()
            T = np.vstack([np.c_[k, k + nc, k + 1], np.c_[k + 1, k + nc, k + nc + 1]])
            fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            if (fn[:, a] * sg).sum() < 0: T = T[:, ::-1]
            Vs.append(V); Ns.append(Nn); Ts.append(T + base); base += len(V)
    return np.vstack(Vs), np.vstack(Ns), np.vstack(Ts)

def _SQUARE_LABEL(label):
    try: return CLS[int(label)] in ('road', 'kerb', 'verge', 'slab', 'wall', 'plaster', 'floor', 'ceiling', 'ground')
    except Exception: return False

def pbox(c, size, R=np.eye(3), label=0, sub=1, rad=None, r=None, corner=None, axis=None, square=False):
    """a box (centre c, size sx,sy,sz). v12: every box is a full rounded object - seen along its thinnest side it is
    a rounded rectangle, and all its edges are rounded. r = edge radius in cm (default: the radius guide - a soft
    1-3 cm bevel on furniture, ~8% on small things); corner = its own corner radius (cm) seen along `axis`.
    rad = the old per-axis radii (still works). square=True: a sharp box, ONLY for architecture (a piece of wall,
    floor, road or kerb). v11 left boxes with labels 0-4 square by mistake; v12 rounds every box."""
    if ROUND > 0 and not square:
        if rad is not None:
            V, N, T = rounded_box(size, rad)
            V = V @ np.asarray(R).T + np.asarray(c, float); N = N @ np.asarray(R).T
            return V, N, T, np.full(len(T), label)
        import shapes as _SH
        if r is not None and corner is None: corner = max(r, _SH.auto_radius(size)[0]) if min(size) < 0.2 * sorted(size)[1] else r
        return _SH.prbox(c, size, corner=corner, edge=r, axis=axis, R=R, label=label)
    P = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * np.asarray(size, float)
    P = P @ R.T + np.asarray(c, float)
    tri = P[FB]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(((tri.mean(1) - np.asarray(c, float)) * n).sum(1, keepdims=True) < 0, -n, n)      # v10: normals always point out of the box (some faces were lit from inside)
    V = tri.reshape(-1, 3); N = np.repeat(n, 3, 0); T = np.arange(len(V)).reshape(-1, 3)
    return V, N, T, np.full(len(T), label)

def plathe(prof, c, label=0, n=24):
    """a turned shape (bin, pot, post): prof = [(radius, height), ...] from the bottom up, around the vertical through c"""
    th = np.linspace(0, 2 * math.pi, n + 1); pr = np.asarray(prof, float); m = len(pr)
    P = np.zeros((m, n + 1, 3)); Nn = np.zeros((m, n + 1, 3))
    d = np.gradient(pr, axis=0); nr = np.c_[d[:, 1], -d[:, 0]]; nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    for i in range(m):
        P[i, :, 0] = c[0] + pr[i, 0] * np.cos(th); P[i, :, 1] = c[1] + pr[i, 1]; P[i, :, 2] = c[2] + pr[i, 0] * np.sin(th)
        Nn[i, :, 0] = nr[i, 0] * np.cos(th); Nn[i, :, 1] = nr[i, 1]; Nn[i, :, 2] = nr[i, 0] * np.sin(th)
    i, j = np.mgrid[0:m - 1, 0:n]; q = (i * (n + 1) + j).ravel()
    T = np.vstack([np.c_[q, q + n + 1, q + 1], np.c_[q + 1, q + n + 1, q + n + 2]])
    return P.reshape(-1, 3), Nn.reshape(-1, 3), T, np.full(len(T), label)

def pell(c, rad, label=0, n=14, R=np.eye(3)):
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, n), np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1))
    U = np.stack([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)], -1)
    P = (U * np.asarray(rad, float)) @ R.T + np.asarray(c, float); Nn = (U / np.asarray(rad, float)) @ R.T
    Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True)
    a, b = U.shape[:2]; V = P.reshape(-1, 3); N = Nn.reshape(-1, 3)
    i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    T = np.vstack([np.c_[q, q + b, q + 1], np.c_[q + 1, q + b, q + b + 1]])
    return V, N, T, np.full(len(T), label)

def merge(*ms):
    Vs, Ns, Ts, Is, base = [], [], [], [], 0
    for m_ in ms:
        if m_ is None: continue
        V, N, T, I = m_; Vs.append(V); Ns.append(N); Ts.append(T + base); Is.append(I); base += len(V)
    return np.vstack(Vs), np.vstack(Ns), np.vstack(Ts), np.concatenate(Is)

# v12: full rounded objects (docs/realism.md) - prbox, pslab, pframe, pcurl, pcyl, ptube, plathe2, pball, place
from shapes import prbox, pslab, pframe, pcurl, pcyl, ptube, plathe2, pball, place, rrect, sweep, curl_frame, relabel

PROP = {0: dict(tone=0.04, hatch=None), 1: dict(tone=0.30, hatch=(0.8, 3.6, 0.55)), 2: dict(tone=0.55, hatch=(0.6, 2.6, 0.75)), 5: dict(tone=0.10, hatch=None, fine=True),
        3: dict(tone=0.14, hatch=(1.55, 4.5, 0.4)), 4: dict(tone=0.0, hatch=None)}

# ------------------------------------------------------------------ the shot
LAST_BOXES = []
class Shot:
    def __init__(self, name, cam, set_env, layers, sun_dir=(0.45, 1.0, -0.55), extent=((-700, 700), (-400, 320)), static_casters=None, auto=True, skip=()):
        self.name, self.cam, self.env = name, cam, set_env
        layers = [L for L in layers if L[1] in set_env]        # a shot may list groups a set no longer has
        listed = {g for (_, g, _) in layers}
        self.layers = list(layers)
        if auto:                                   # every other set group, far to near by depth
            for g in set_env:
                if g in listed or g in skip: continue
                zc = float(np.median(set_env[g][0][:, 2]))
                self.layers.append((-4.0 * zc, g, dict(crease_deg=40, minlen=8)))
        self.cache = {}
        self.plates = {}                           # v16: static set drawn once per boil phase, reused every frame
        self.sun = Sun(direction=sun_dir, extent=extent)
        cs = static_casters if static_casters is not None else [g for g in set_env if not g.startswith('wall') and g not in ('floor', 'ground', 'ceiling', 'outside')]
        self.sun.build_static([(set_env[g][0], set_env[g][2]) for g in cs])
        # one depth image of the whole static set (for contact shadows)
        self.sdepth = np.full((H, W), np.inf, np.float32)
        for (_, g, _) in self.layers:
            V, N, T, I = set_env[g]
            key = name + g
            if key not in self.cache: self.cache[key] = crop_buffers(*buffers(cam, V, N, T, I, W, H))
            self._merge_depth(self.sdepth, self.cache[key])
        self.sao = ssao(self.sdepth, cam.f)        # contact shadows of the empty set
        self._sun_px = None

    @staticmethod
    def _merge_depth(dep, ent):
        if ent is None: return
        (y0, y1, x0, x1), dc, _, pc = ent
        sub = dep[y0:y1, x0:x1]; mk = (pc >= 0) & (dc < sub); sub[mk] = dc[mk]

    def _static_sun(self):
        """every visible static pixel as a world point, tested once against the static sun map"""
        if self._sun_px is None:
            nbuf = np.zeros((H, W, 3), np.float32)
            dbuf = np.full((H, W), np.inf, np.float32)
            for (_, g, _) in self.layers:
                ent = self.cache.get(self.name + g)
                if ent is None: continue
                (y0, y1, x0, x1), dc, nc, pc = ent
                sub = dbuf[y0:y1, x0:x1]; mk = (pc >= 0) & (dc < sub)
                sub[mk] = dc[mk]; nbuf[y0:y1, x0:x1][mk] = nc[mk]
            yy, xx = np.nonzero(np.isfinite(dbuf))
            Pw = unproject(self.cam, xx + 0.5, yy + 0.5, dbuf[yy, xx]) + nbuf[yy, xx] * 2.5
            uv, dep = self.sun._uv(Pw)
            iu = np.clip(np.round(uv[:, 0]).astype(int), 0, self.sun.res - 1); iv = np.clip(np.round(uv[:, 1]).astype(int), 0, self.sun.res - 1)
            in_static = dep > self.sun.static[iv, iu] + 4.0
            keep = ~in_static
            self._sun_px = (yy[keep], xx[keep], iu[keep], iv[keep], dep[keep])
        return self._sun_px

    def _moving_shadow(self, ink, items, ao_full):
        """shadows (and contact darkening) that the moving things throw onto the cached set"""
        casters = [(it['V'], it['T']) for it in items if it.get('cast', True)]
        if casters:
            yy, xx, iu, iv, dep = self._static_sun()
            self.sun.build(casters); mmap = self.sun.map
            S = np.zeros((H, W), np.uint8); hit = dep > mmap[iv, iu] + 4.0
            S[yy[hit], xx[hit]] = 1
            S = cv2.morphologyEx(S, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if S.any():
                ink.T += cv2.GaussianBlur(S.astype(np.float32), (0, 0), 1.2) * 0.34 * 0.85
                ink.Lp.clear()
                cs_, _ = cv2.findContours(S, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for ci, c in enumerate(cs_):
                    if cv2.contourArea(c) < 25: continue
                    ink.hatch_poly(c[:, 0, :].astype(np.float32), 0.85, 4.6, w=1.2, alpha=0.40, tag='mvsh%d' % ci, jitter=0.7, gap=0.08)
                ink.P = np.maximum(ink.P, ink.Lp.a()); ink.Lp.clear()
        if ao_full is not None:
            extra = np.clip(ao_full - self.sao, 0, 1) * np.isfinite(self.sdepth)
            ink.T += cv2.GaussianBlur((extra ** 1.3).astype(np.float32), (0, 0), 1.5) * 0.30

    def frame(self, f, t, items, under=None, over=None, sky=False, far=None, accent_ops=None, plate=None, bg=None):
        """items: list of dict(layer, V, N, T, I, style, tag, ...) moving things; layers: list of (layer, group, kw)
        bg='strokes' (or a dict of bgstrokes.field options): no environment - animated pencil strokes behind everything"""
        cam = self.cam
        use_plate = PLATES if plate is None else plate
        if bg: use_plate = False                   # the strokes move, so nothing can be reused between frames
        if (under is not None or far is not None) and not FORCE_PLATE: use_plate = use_plate and plate is True   # animated backdrops: only when the shot says they are still
        ink = Ink(W, H, accent='navy', seed=1, frame=f)
        lcut = min([it['layer'] for it in items], default=1e9)
        # a set part with its own drawing callback (post/after) may animate: it and everything in front of it is
        # drawn every frame, unless the shot marks it static=True
        dyn = [L for (L, g, kw) in self.layers if (kw.get('post') or kw.get('after')) and not kw.get('static')]
        lcut = min([lcut] + dyn)
        back = [(L, g, kw) for (L, g, kw) in self.layers if L < lcut] if use_plate else []
        # depth of moving things too, then contact shadows for everything
        dep = self.sdepth.copy()
        for it in items:
            c = it.get('cache')
            if c is None: c = it['cache'] = {}
            if it['tag'] not in c: mesh_buffers(cam, it['V'], it['N'], it['T'], it['I'], W, H, c, it['tag'])
            self._merge_depth(dep, c[it['tag']])
        ao = ssao(dep, cam.f)
        # v11: where every moving thing is on screen (people, props) - render.py saves it next to the frame, and
        # the narrator's space manager keeps him off these
        global LAST_BOXES
        LAST_BOXES = []
        for it in items:
            ent = it['cache'].get(it['tag']) if it.get('cache') is not None else None
            if ent is None: continue
            (y0_, y1_, x0_, x1_), _, _, pc_ = ent
            ys_, xs_ = np.nonzero(pc_ >= 0)
            if len(xs_) < 20: continue
            LAST_BOXES.append(dict(tag=it['tag'], box=[int(x0_ + xs_.min()), int(y0_ + ys_.min()), int(x0_ + xs_.max()), int(y0_ + ys_.max())],
                                   person=bool(it.get('person', it.get('style') is not None and 'MeshV' in type(it['V']).__name__)),
                                   _mask=(int(y0_), int(x0_), pc_ >= 0)))       # its silhouette (render.py saves it; effects can go behind it)
        if use_plate:
            ink.set_rate(4); key = (ink.boil, lcut)
            if key not in self.plates:
                pink = Ink(W, H, accent='navy', seed=1, frame=f)
                self.sun.map = self.sun.static
                if sky: EV.sky(pink, cam); EV.mountains(pink, cam)
                if far: far(pink, cam)
                if under: under(pink, cam)
                for L, g, kw in sorted(back, key=lambda x: x[0]):
                    self._draw_static(pink, L, g, kw, self.sao)
                self.plates[key] = {k: getattr(pink, k).astype(np.float16) for k in ('P', 'B', 'T', 'C', 'WA', 'D', 'WH', 'IW')}
                self.plates[key]['TN'] = {k: v.astype(np.float16) for k, v in pink.TN.items()}
                del pink
            pl = self.plates[key]
            for k in ('P', 'B', 'T', 'C', 'WA', 'D', 'WH', 'IW'): setattr(ink, k, pl[k].astype(np.float32))
            ink.TN = {k: v.astype(np.float32) for k, v in pl['TN'].items()}
            self._moving_shadow(ink, items, ao)
        else:
            if bg:
                import bgstrokes
                bgF = bgstrokes.field(W, H, t, **(bg if isinstance(bg, dict) else {}))
                ink.T += bgF
            if sky: EV.sky(ink, cam); EV.mountains(ink, cam)
            if far: far(ink, cam)
            if under: under(ink, cam)
        self.sun.add_moving([(it['V'], it['T']) for it in items if it.get('cast', True)])
        done = {g for (_, g, _) in back}
        todo = [(L, 's', g, kw) for (L, g, kw) in self.layers if g not in done] + [(it['layer'], 'm', it, None) for it in items]
        for L, kind, obj, kw in sorted(todo, key=lambda x: x[0]):
            if kind == 's':
                self._draw_static(ink, L, obj, kw, ao)
            else:
                it = obj
                ink.set_rate(2)
                ink.begin(-L)
                draw_mesh(ink, cam, it['V'], it['N'], it['T'], it['I'], it['tag'], style=it['style'], sun=self.sun if it.get('shade', True) else None,
                          crease_deg=it.get('crease', 60), minlen=it.get('minlen', 14), quiet_ids=it.get('quiet', ()), depth_jump=it.get('dj', 6.0),
                          sil_w=it.get('sil_w', 2.2), hatch=it.get('hatch', 1.0), cache=it.get('cache'), ao=ao, strong=it.get('strong', True))
                if it.get('post'): it['post'](ink, cam)
                ink.end(out_w=it.get('out_w', 4.5), tag=it['tag'], rain=False, shadow=False)
                if it.get('after'): it['after'](ink, cam)
        if over: over(ink, cam)
        if bg and not use_plate:                   # background strokes stay behind water too (not seen through a spill)
            ink.T = np.maximum(ink.T - bgF * np.clip(ink.WA * 2.5, 0, 1), 0)
        rgs = np.random.default_rng(21); ink.D_dots = getattr(ink, 'D_dots', [])
        for _ in range(200): ink.D_dots.append((rgs.uniform(0, W), rgs.uniform(0, H), rgs.uniform(0.7, 2.0) * ink.u, rgs.uniform(0.3, 0.6)))
        ink.set_rate(2)
        return ink.render()

    def _draw_static(self, ink, L, obj, kw, ao):
        cam = self.cam
        V, N, T, I = self.env[obj]
        kw = dict(kw)
        kw.pop('static', None)
        ow = kw.pop('out_w', 4.0); outline = kw.pop('outline', True); post = kw.pop('post', None); nosun = kw.pop('nosun', False); after = kw.pop('after', None)
        okey = 'wall' if obj.startswith('wall') else obj      # v12: rooms have four walls (wall, wall_l, wall_r, wall_f)
        if okey == 'wall': nosun = False
        if okey in ROOM_SOFT:                      # v15: room shell stays light paper (no grey haze, no tooth stripes)
            for k_, v_ in ROOM_SOFT[okey].items(): kw.setdefault(k_, v_)
        ink.set_rate(4)                            # sets boil slower than characters
        ink.begin(-L)
        draw_mesh(ink, cam, V, N, T, I, self.name + obj, style=STYLE, sun=None if nosun else self.sun, cache=self.cache, ao=ao, **kw)
        if okey == 'wall': wall_light(ink)
        if post: post(ink, cam)
        ink.end(out_w=ow, outline=outline, tag=obj, rain=False, shadow=False)
        if after: after(ink, cam)

_WL = {}
ROOM_SOFT = {'wall': dict(tone=0.3, hatch=0.45), 'floor': dict(tone=0.45, hatch=0.6), 'ceiling': dict(tone=0.25, hatch=0.3)}
from tbink import CLEAN as _CLEAN
if _CLEAN:                                         # clean look: whiter rooms, the furniture carries the drawing
    ROOM_SOFT = {'wall': dict(tone=0.16, hatch=0.3), 'floor': dict(tone=0.30, hatch=0.4), 'ceiling': dict(tone=0.10, hatch=0.2)}

def wall_light(ink):
    """room light falls off toward the ceiling and the corners (no flat empty wall)"""
    if 'g' not in _WL:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        top = np.clip(1 - yy / (H * 0.75), 0, 1) ** 1.6
        side = (np.abs(xx - W * 0.5) / (W * 0.5)) ** 2.2
        _WL['g'] = ((0.045 * top + 0.03 * side) * (0.5 if _CLEAN else 1.0)).astype(np.float32)
    m = ink.Lm.a()
    ink.cur_tone += _WL['g'] * m

# ------------------------------------------------------------------ overlay helpers (2D marks on 3D surfaces)
def P3(cam, pts): return cam.proj(np.asarray(pts, float))[0]
def commit(ink):
    ink.P = np.maximum(ink.P, ink.Lp.a()); ink.Lp.clear(); ink.B = np.maximum(ink.B, ink.Lb.a()); ink.Lb.clear()
def crayon(ink, pts, w=6.0, a=1.0, wob=1.5, tag='cr'):
    ink.ribbon(ink.Lb, np.asarray(pts, np.float32), w, a, wob=wob, tag=tag)
def pencil(ink, pts, w=1.8, a=0.8, wob=0.8, tag='pc'):
    ink.pencil_line(np.asarray(pts, np.float32), w=w, alpha=a, wob=wob, tag=tag)
def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def eout(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ein(x): x = min(max(x, 0.0), 1.0); return x ** 3
def seg(t, a, b): return min(max((t - a) / (b - a), 0.0), 1.0)
def win(t, a, b, r=0.3): return ease((t - a) / r) * (1 - ease((t - b) / r))
def burst(ink, c, r0, r1, n=6, a0=0.0, spread=2 * math.pi, w=5.5, tag='bu'):
    for k in range(n):
        a = a0 + (k + 0.5) * spread / n - spread / 2; d = np.array([math.cos(a), math.sin(a)])
        crayon(ink, [c + d * r0, c + d * r1], w, 1.0, 0.5, tag + '%d' % k)
