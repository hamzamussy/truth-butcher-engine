"""tbink.py - Truth Butcher ink engine (Skia + numpy + cv2).
All marks go into layers; layers are composited multiplicatively on the paper photo.
Look: rough burgundy crayon outline around each object's silhouette (offset from the pencil),
soft graphite interior, hatching that follows the form, smudges, dust, one dull accent wash."""
import os
import numpy as np, cv2, skia, zlib, math

BURG = np.array([0.30, 0.02, 0.06])
import os as _os
NO_BURG = _os.environ.get('TB_BURG', '0') != '1'   # v15: burgundy outline removed; leftover crayon accents draw in charcoal
if NO_BURG: BURG = np.array([0.16, 0.24, 0.42])   # leftover accent marks (strings, rays, anger lines) in navy
# v17 CLEAN mode (TB_CLEAN=1): neat look - one steady dark-burgundy outline per object, burgundy-brown inner lines,
# smooth soft graphite shading (no hatching, no scribbles, no smudges), still frames (no boil), navy only for liquids
CLEAN = _os.environ.get('TB_CLEAN', '1') == '1'   # v17: clean mode is the default; TB_CLEAN=0 = the old rough look
LINE = np.array([0.34, 0.13, 0.13])               # clean-mode line colour (inner lines)
# v8 PENCIL realism (TB_PENCIL=1, default): shading is laid down as real pencil hatching (layers of strokes that build
# up with the darkness: hatch, denser hatch, cross-hatch), stronger values, graphite inner lines and graphite
# outlines for things in the distance; burgundy outlines stay on the near subjects (people, vehicles, hero props).
PENCIL = _os.environ.get('TB_PENCIL', '1') == '1'
BURG_W = float(_os.environ.get('TB_BURG_W', '1.3'))   # burgundy outline thickness (v8: 2.0; v10: 1.3 = the reference drawing's line weight)
if PENCIL: LINE = np.array([0.22, 0.20, 0.21])
if CLEAN:
    NO_BURG = False; BURG = np.array([0.30, 0.07, 0.09]) if not PENCIL else np.array([0.25, 0.075, 0.095])   # v10: a shade darker, like the reference
GRAPH = np.array([0.12, 0.12, 0.14])
ACCENTS = {'navy': (0.16, 0.24, 0.42), 'mustard': (0.66, 0.50, 0.10), 'sage': (0.38, 0.50, 0.36),
           'teal': (0.12, 0.40, 0.42), 'rust': (0.62, 0.28, 0.12)}

_paper_cache = {}
_wash_cache = {}
# natural, muted tints (multiplied onto the paper like thin watercolour)
TINTS = {'sky': (0.66, 0.76, 0.88), 'haze': (0.74, 0.79, 0.86), 'grass': (0.66, 0.75, 0.52), 'foliage': (0.56, 0.68, 0.46),
         'bark': (0.66, 0.56, 0.45), 'clay': (0.82, 0.62, 0.52), 'wet': (0.70, 0.76, 0.84), 'glass': (0.74, 0.82, 0.90)}
def load_paper(W, H, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper4k.png')):
    k = (W, H)
    if k not in _paper_cache:
        im = cv2.imread(path)[:, :, ::-1].astype(np.float32) / 255
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        lum = im.mean(2)
        tooth = lum - cv2.GaussianBlur(lum, (0, 0), 5 * W / 1920)
        tooth = tooth / (tooth.std() + 1e-6)
        _paper_cache[k] = (im, tooth)
    return _paper_cache[k]

BOIL = 0.0 if CLEAN else 0.5   # how much each redraw differs (1.0 = old look; clean mode: none)
BSTAT = (1 - BOIL ** 2) ** 0.5  # the fixed part, so lines keep their hand-drawn roughness
BOIL_RATE = 2                   # drawings change every 2 frames (characters); sets can use 4
def rng_for(tag, boil, seed=0):
    return np.random.default_rng(zlib.crc32(str(tag).encode()) ^ (seed * 7919 + boil * 104729))

def snoise(rng, n, scale):
    k = max(3, int(n / max(scale, 1)) + 3)
    v = rng.standard_normal(k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), v)

def round_poly(poly, frac=0.18, max_px=45.0, iters=2):
    """soften corners of a few-sided shape (corner cutting), so boxes look hand drawn, not ruled"""
    p = np.asarray(poly, np.float32)
    if len(p) < 3 or len(p) > 12: return p
    for _ in range(iters):
        q = []
        n = len(p)
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            L = np.hypot(*(b - a)) + 1e-6
            t = min(frac, max_px / L)
            q += [a + (b - a) * t, a + (b - a) * (1 - t)]
        p = np.array(q, np.float32)
    return p

def resample(pts, step):
    pts = np.asarray(pts, np.float32)
    if len(pts) < 2: return pts
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    n = max(2, int(d[-1] / step) + 1)
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])]


class Layer:
    def __init__(self, W, H):
        self.buf = np.zeros((H, W, 4), np.uint8)
        self.s = skia.Surface(self.buf)
        self.c = self.s.getCanvas()
        self.p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, Style=skia.Paint.kStroke_Style,
                            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    def clear(self): self.buf[:] = 0
    def a(self): return self.buf[..., 3].astype(np.float32) / 255
    def line(self, pts, w, alpha):
        self.p.setStyle(skia.Paint.kStroke_Style); self.p.setStrokeWidth(max(w, 0.6)); self.p.setAlphaf(float(np.clip(alpha, 0, 1)))
        path = skia.Path(); path.moveTo(*map(float, pts[0]))
        for q in pts[1:]: path.lineTo(float(q[0]), float(q[1]))
        self.c.drawPath(path, self.p)
    def fill(self, pts, alpha):
        self.p.setStyle(skia.Paint.kFill_Style); self.p.setAlphaf(float(alpha))
        path = skia.Path(); path.moveTo(*map(float, pts[0]))
        for q in pts[1:]: path.lineTo(float(q[0]), float(q[1]))
        path.close(); self.c.drawPath(path, self.p)
    def clip_poly(self, pts):
        path = skia.Path(); path.moveTo(*map(float, pts[0]))
        for q in pts[1:]: path.lineTo(float(q[0]), float(q[1]))
        path.close(); self.c.save(); self.c.clipPath(path, doAntiAlias=True)
    def unclip(self): self.c.restore()


class Ink:
    def __init__(self, W, H, accent='navy', seed=1, frame=0, scale=None):
        self.W, self.H, self.seed, self.frame = W, H, seed, frame
        self.set_rate(BOIL_RATE)
        self.u = W / 1920.0                      # pixel unit relative to 1080p
        self.accent = np.array(ACCENTS[accent] if isinstance(accent, str) else accent)
        self.paper, self.tooth = load_paper(W, H)
        z = lambda: np.zeros((H, W), np.float32)
        self.P, self.B, self.T, self.C, self.WA, self.D, self.WH, self.IW = z(), z(), z(), z(), z(), z(), z(), z()
        self.TN, self.cur_tn = {}, {}  # pencil, burg, tone, charcoal, wash, dust
        self.Lp, self.Lb, self.Lm = Layer(W, H), Layer(W, H), Layer(W, H)
        self.gid = 0
        self.gpoly = []
        self.rng = rng_for('ink', self.boil, seed)
        self.static_rng = rng_for('static', 0, seed)

    # ---------------- marks (current group) ----------------
    def r(self, tag): return rng_for(tag, self.boil, self.seed)
    def s(self, tag): return rng_for(tag, 0, self.seed)
    def set_rate(self, rate):
        """cycle through 3 fixed redraws, changing every `rate` frames"""
        self.boil = 1 if CLEAN else (self.frame // rate) % 3 + 1
        self.wboil = self.boil % 3

    def ribbon(self, layer, pts, w, alpha, wob=1.2, tag='r', step=5.0, press=True, ns=5, fibers=None, rough=None, over=True, heavy=None):
        """hand-drawn stroke: slow drift + mid wobble + hand tremor, swelling pressure, tapered
        overshooting ends, fibrous crayon body (several grains), dry skips. Fresh every drawing."""
        u = self.u
        crayon = layer is self.Lb
        key = tag + str(len(pts)) + str(int(pts[0][0]) % 97)
        rg = self.r(key); rs = self.s(key)
        pts = np.asarray(pts, np.float32)
        if len(pts) < 2: return
        if fibers is None: fibers = 4 if crayon else (2 if w >= 1.8 else 1)
        if crayon: w = w * 0.7          # burgundy crayon thickness (-30%)
        if rough is None: rough = 0.87 if crayon else 1.3      # burgundy roughness -40% (was 1.45)
        if CLEAN: fibers = 1; rough = 0.10; over = False
        sp = 3.5 * u
        pts = resample(pts, sp)
        if len(pts) < 2: return
        # overshoot: run past the ends along the tangent, like a fast hand
        if over and press and len(pts) >= 3:
            t0 = pts[0] - pts[min(2, len(pts) - 1)]; t1 = pts[-1] - pts[max(-3, -len(pts))]
            t0 /= (np.hypot(*t0) + 1e-6); t1 /= (np.hypot(*t1) + 1e-6)
            e0, e1 = rs.uniform(0, 1) ** 2 * 14 * u * rough, rs.uniform(0, 1) ** 2 * 14 * u * rough
            pts = resample(np.vstack([pts[0] + t0 * e0, pts, pts[-1] + t1 * e1]), sp)
        n = len(pts)
        if n < 2: return
        d = np.gradient(pts, axis=0); nr = np.c_[-d[:, 1], d[:, 0]]
        nr /= (np.hypot(nr[:, 0], nr[:, 1])[:, None] + 1e-6)
        L = n * sp
        sc = lambda px: max(1.5, px * u / sp)
        nz = lambda r_: 1.0 * snoise(r_, n, sc(150)) + 0.55 * snoise(r_, n, sc(38)) + 0.30 * snoise(r_, n, sc(7))
        off = wob * u * rough * (BSTAT * nz(rs) + BOIL * nz(rg))
        dr = lambda r_: np.c_[snoise(r_, n, sc(260)), snoise(r_, n, sc(260))]
        drift = (BSTAT * dr(rs) + BOIL * dr(rg)) * wob * 0.5 * u * rough
        pts = pts + nr * off[:, None] + drift
        s = np.linspace(0, 1, n)
        if press and CLEAN:               # steady line, only a soft taper at the very ends
            ta = min(0.3, 6 * u / max(L, 1)); tp = np.clip(s / max(ta, 1e-3), 0, 1) * np.clip((1 - s) / max(ta, 1e-3), 0, 1)
            p = 0.55 + 0.45 * np.sqrt(tp)
        elif press:
            p = np.clip(0.74 + 0.30 * snoise(rs, n, sc(30)) + 0.10 * snoise(rs, n, sc(8)), 0.3, 1.3)
            ta = min(0.5, rs.uniform(10, 34) * u / max(L, 1)); tb = min(0.5, rs.uniform(10, 40) * u / max(L, 1))
            tp = np.clip(s / max(ta, 1e-3), 0, 1) * np.clip((1 - s) / max(tb, 1e-3), 0, 1)
            p = p * (0.25 + 0.75 * np.sqrt(tp))
        else:
            p = np.ones(n)
        if heavy is not None:             # v10: the line swells where it faces away from the light (heavy = (dx, dy, amount))
            p = p * (1.0 + heavy[2] * np.clip(nr[:, 0] * heavy[0] + nr[:, 1] * heavy[1], -0.35, 1.0))
        af = np.ones(n)
        if crayon and n > 20 and not CLEAN:
            for _ in range(int(rs.integers(0, 3))):          # dry skips
                c = rs.uniform(0.1, 0.9); wd = rs.uniform(20, 70) * u / max(L, 1)
                af *= 1 - 0.65 * np.exp(-((s - c) / max(wd, 1e-3)) ** 2)
        k = 5
        for f in range(fibers):
            if fibers > 1:
                across = ((f + 0.5) / fibers - 0.5) * w * u * 0.85 * p + (BSTAT * snoise(rs, n, sc(12)) + BOIL * snoise(rg, n, sc(12))) * 0.7 * u * rough
                fp = pts + nr * across[:, None]
                fw = w * u * p * (1.7 / fibers + 0.16)
                fa = alpha * rs.uniform(0.78, 1.0)
            else:
                fp, fw, fa = pts, w * u * p, alpha
            for i in range(0, n - 1, k):
                sl = slice(i, i + k + 1)
                layer.line(fp[sl], float(fw[sl].mean()) if np.ndim(fw) else fw, fa * float(af[sl].mean()) * (0.8 + 0.2 * float(p[sl].mean())))

    def pencil_line(self, pts, w=1.5, alpha=0.7, wob=1.0, tag='pl', ns=5):
        self.ribbon(self.Lp, pts, w, alpha, wob, tag, ns=ns)

    def hatch_poly(self, poly, angle, spacing, w=1.2, alpha=0.5, tag='h', jitter=1.0, gap=0.0, dash=None):
        """parallel hatching clipped to polygon (clean mode: a smooth soft tone instead)"""
        poly = np.asarray(poly, np.float32)
        if len(poly) < 3: return
        if CLEAN: self._soft_tone(poly, alpha * min(1.6, 4.5 / max(spacing, 1.0)) * 0.18); return
        x0, y0 = poly.min(0); x1, y1 = poly.max(0)
        x0, y0, x1, y1 = max(x0, -40), max(y0, -40), min(x1, self.W + 40), min(y1, self.H + 40)
        if x1 <= x0 or y1 <= y0: return
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        R = math.hypot(x1 - x0, y1 - y0) / 2 + 4
        rg = self.s(tag)
        ca, sa = math.cos(angle), math.sin(angle)
        self.Lp.clip_poly(poly)
        sp = spacing * self.u
        k = -R
        while k < R:
            kk = k + rg.uniform(-0.25, 0.25) * sp
            a = (cx - ca * R + (-sa) * kk, cy - sa * R + ca * kk)
            b = (cx + ca * R + (-sa) * kk, cy + sa * R + ca * kk)
            if gap > 0 and rg.random() < gap: k += sp; continue
            if dash is None:
                self.ribbon(self.Lp, [a, b], w * rg.uniform(0.7, 1.15), alpha * rg.uniform(0.6, 1.0), wob=jitter, tag=tag + str(k))
            else:
                a, b = np.array(a), np.array(b); Ln = np.linalg.norm(b - a); pos = rg.uniform(0, dash[1]) * self.u
                while pos < Ln:
                    dl = rg.uniform(*dash) * self.u
                    q0 = a + (b - a) * (pos / Ln); q1 = a + (b - a) * (min(pos + dl, Ln) / Ln)
                    self.ribbon(self.Lp, [q0, q1], w * rg.uniform(0.8, 1.3), alpha * rg.uniform(0.6, 1.0), wob=jitter, tag=tag + str(k) + str(int(pos)), step=6, press=False)
                    pos += dl + rg.uniform(0.3, 1.4) * dl
            k += sp
        self.Lp.unclip()

    # ---------------- groups (one object = one silhouette + one outline) ----------------
    def begin(self, depth):
        self.cur_depth = depth
        self.cur_polys = []
        self.Lp.clear(); self.Lb.clear(); self.Lm.clear()
        self.cur_tone = np.zeros((self.H, self.W), np.float32)
        self.cur_iw = np.zeros((self.H, self.W), np.float32)
        self.cur_tn = {}
        self.cur_wash = None
        self.in_group = True; self.cur_fz = 1.0
        self.cur_wa = np.zeros((self.H, self.W), np.float32)

    def sil(self, poly, tone=0.10):
        poly = np.asarray(poly, np.float32)
        if len(poly) < 3: return
        self.cur_polys.append(poly)
        self.Lm.fill(poly, 1.0)
        self.Lp.fill(poly, 0)  # no-op, keeps API symmetrical

    def shade(self, poly, a=0.45, shift=(-0.22, -0.26)):
        """soft graphite crescent on the shadow side of one round part (light from upper-left)"""
        poly = np.asarray(poly, np.float32)
        x0, y0 = np.floor(poly.min(0)).astype(int) - 20; x1, y1 = np.ceil(poly.max(0)).astype(int) + 20
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, self.W), min(y1, self.H)
        if x1 - x0 < 4 or y1 - y0 < 4: return
        w_, h_ = x1 - x0, y1 - y0
        m = np.zeros((h_, w_), np.float32); cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1.0)
        sz = max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))
        dx, dy = shift[0] * sz * 0.5, shift[1] * sz * 0.5
        m2 = np.zeros_like(m); cv2.fillPoly(m2, [np.round(poly - [x0, y0] + [dx, dy]).astype(np.int32)], 1.0)
        cr = np.clip(m - m2, 0, 1)
        cr = cv2.GaussianBlur(cr, (0, 0), max(1.5, sz * 0.08)) * m
        self.cur_tone[y0:y1, x0:x1] += cr * a

    def _wnoise(self):
        """cached watercolor noise fields (3 boil variants)"""
        key = (self.W, self.H, self.wboil)
        if key not in _wash_cache:
            rg = rng_for('wnoise', self.wboil, 77); W, H = self.W, self.H
            def field(sig, sx=1.0, sy=1.0):
                f = rg.standard_normal((H // 4 + 1, W // 4 + 1)).astype(np.float32)
                f = cv2.GaussianBlur(f, (0, 0), sig * sx / 4, sigmaY=sig * sy / 4)
                f = cv2.resize(f, (W, H)); return (f - f.mean()) / (f.std() + 1e-6)
            low = field(70 * self.u); mid = field(16 * self.u); streak = field(30 * self.u, 6.0, 0.5)
            grain = rg.standard_normal((H, W)).astype(np.float32)
            grain = cv2.GaussianBlur(grain, (0, 0), 1.8 * self.u); grain /= grain.std() + 1e-6
            _wash_cache[key] = (low, mid, streak, grain)
        return _wash_cache[key]

    def inkwash(self, poly, val, tag='iw', glob=False, streak=False, edge=0.9, bloom=True, feather=2.0, wob=7.0, colour=None):
        """grey ink-wash watercolour: uneven pigment, blooms (tide lines), pooled dark edges, granulation"""
        poly = np.asarray(poly, np.float32)
        if len(poly) < 3: return
        W, H, u = self.W, self.H, self.u
        rg = self.r(tag); rs = self.s(tag)
        loop = resample(np.vstack([poly, poly[:1]]), 6 * u)[:-1]
        if len(loop) >= 6:
            d = np.gradient(loop, axis=0); nr = np.c_[-d[:, 1], d[:, 0]]; nr /= (np.hypot(*nr.T)[:, None] + 1e-6)
            loop = loop + nr * ((BSTAT * snoise(rs, len(loop), 6) + BOIL * snoise(rg, len(loop), 6)) * wob * u)[:, None]
        x0, y0 = np.floor(loop.min(0)).astype(int) - 30; x1, y1 = np.ceil(loop.max(0)).astype(int) + 30
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 4 or y1 - y0 < 4: return
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(m, [np.round(loop - [x0, y0]).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), feather * u)
        low, mid, stk, grain = [f[y0:y1, x0:x1] for f in self._wnoise()]
        body = val * np.clip(0.78 + 0.30 * (stk if streak else low) + 0.10 * mid, 0.25, 1.6)
        er = cv2.GaussianBlur(cv2.erode((m > 0.5).astype(np.uint8), np.ones((int(11 * u) | 1,) * 2)).astype(np.float32), (0, 0), 5 * u)
        pool = np.clip(m - er, 0, 1) * val * edge
        v = body * m + pool
        if bloom:
            ring = np.exp(-((low + 0.6 * mid - 0.7) / 0.05) ** 2) * val * 0.28
            v = v + ring * m
        v = v * np.clip(0.90 + 0.10 * grain, 0.6, 1.2)
        if colour is not None:
            store = self.TN if glob else self.cur_tn
            if colour not in store: store[colour] = np.zeros((H, W), np.float32)
            tgt = store[colour]
        else:
            tgt = self.IW if glob else self.cur_iw
        tgt[y0:y1, x0:x1] = np.clip(tgt[y0:y1, x0:x1] + v * (1 - tgt[y0:y1, x0:x1] * 0.5), 0, 0.95)

    def cur_tone_poly(self, poly, a):
        cv2.fillPoly(self.cur_tone, [np.round(np.asarray(poly)).astype(np.int32)], a, lineType=cv2.LINE_AA) if False else None
        m = np.zeros_like(self.cur_tone); cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1.0)
        self.cur_tone += m * a

    def _soft_tone(self, poly, a):
        m = np.zeros((self.H, self.W), np.float32)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 1.6 * self.u) * a
        if getattr(self, 'cur_tone', None) is not None and getattr(self, 'in_group', False): self.cur_tone += m
        else: self.T += m

    def fill(self, poly, angle, spacing=6.0, alpha=0.6, w=1.9, tag='fl', dark_center=True, seg=(45, 150)):
        """full charcoal fill: dense hand strokes running in one direction (along the part), trimmed
        unevenly at the edges, redrawn every drawing"""
        poly = np.asarray(poly, np.float32)
        if len(poly) < 3: return
        if CLEAN: self._soft_tone(poly, alpha * 0.45); return
        u = self.u; rg = self.s(tag)
        x0, y0 = np.floor(poly.min(0)).astype(int) - 4; x1, y1 = np.ceil(poly.max(0)).astype(int) + 4
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, self.W - 1), min(y1, self.H - 1)
        if x1 - x0 < 3 or y1 - y0 < 3: return
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
        d = np.array([math.cos(angle), math.sin(angle)]); nrm = np.array([-d[1], d[0]])
        c = poly.mean(0); corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) - c
        tn = corners @ nrm; td = corners @ d
        half = max(abs(tn.min()), abs(tn.max())) + 1
        sp = spacing * u
        tt = np.arange(tn.min() + rg.uniform(0, sp), tn.max(), sp)
        ss = np.arange(td.min() - 4, td.max() + 4, 2.5 * u)
        for k, t in enumerate(tt):
            t = t + rg.normal(0, 0.25) * sp
            P = c + nrm * t + np.outer(ss, d) + np.outer(rg.normal(0, 0.6, len(ss)) * 0, nrm)
            ix = np.clip(np.round(P[:, 0] - x0).astype(int), 0, m.shape[1] - 1); iy = np.clip(np.round(P[:, 1] - y0).astype(int), 0, m.shape[0] - 1)
            ins = m[iy, ix] > 0
            ins &= (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
            if not ins.any(): continue
            idx = np.nonzero(ins)[0]; br = np.nonzero(np.diff(idx) > 1)[0]
            runs = np.split(idx, br + 1)
            for r_ in runs:
                if len(r_) < 3: continue
                a0, a1 = ss[r_[0]] + rg.uniform(-2, 7) * u, ss[r_[-1]] - rg.uniform(-2, 7) * u
                pos = a0
                while pos < a1 - 3 * u:            # break long runs into overlapping hand strokes
                    Ls = rg.uniform(*seg) * u
                    e = min(a1, pos + Ls)
                    fall = (1 - (abs(t) / half) ** 2 * 0.55) if dark_center else 1.0
                    p0 = c + nrm * t + d * pos; p1 = c + nrm * t + d * e
                    self.ribbon(self.Lp, [p0, (p0 + p1) / 2 + nrm * rg.normal(0, 1.2) * u, p1], w * rg.uniform(0.65, 1.25),
                                alpha * rg.uniform(0.45, 1.0) * fall, wob=2.4, tag=tag + '%d_%d' % (k, int(pos)), fibers=1, over=False)
                    if e >= a1: break
                    pos = e - rg.uniform(4, 16) * u

    def rain(self, mask, spacing=85, tag='rain', alpha=0.9, w=2.6):
        """clusters of thick parallel graphite strokes, hand-hatched"""
        ys, xs = np.nonzero(mask[::4, ::4] > 0.5)
        if len(xs) == 0: return
        n = int(len(xs) * 16 / (spacing * self.u) ** 2) + 1
        rs = rng_for(tag, 0, self.seed); rg = self.r(tag)
        for k, i in enumerate(rs.integers(0, len(xs), n)):
            if rg.random() < 0.12: continue
            x, y = xs[i] * 4.0 + rg.normal(0, 3) * self.u, ys[i] * 4.0 + rg.normal(0, 3) * self.u
            ang = 0.98 + rs.normal(0, 0.10) + rg.normal(0, 0.05)
            ca, sa = math.cos(ang), math.sin(ang); nx, ny = -sa, ca
            m = int(rg.integers(2, 6)); gap = rg.uniform(6, 10) * self.u
            L = rg.uniform(18, 48) * self.u
            for j in range(m):
                ox, oy = x + nx * gap * (j - m / 2) + ca * rg.normal(0, 4) * self.u, y + ny * gap * (j - m / 2) + sa * rg.normal(0, 4) * self.u
                Lj = L * rg.uniform(0.6, 1.15)
                self.ribbon(self.Lp, [(ox - ca * Lj / 2, oy - sa * Lj / 2), (ox + ca * Lj / 2, oy + sa * Lj / 2)],
                            w * rg.uniform(0.7, 1.3), alpha * rg.uniform(0.6, 1.0), wob=1.2, tag=tag + '%d_%d' % (k, j), fibers=2, over=False)

    def end(self, out_w=12.0, out_off=4.0, tone=0.10, outline=True, tag='o', rain=False, rain_sp=44, shadow=True, sil_pencil=True):
        W, H, u = self.W, self.H, self.u
        mask = self.Lm.a()
        if mask.max() < 0.01 and self.Lp.a().max() < 0.01: return
        # round the silhouette a little: no sharp boxy corners
        area = float((mask > 0.4).sum())
        rs = float(np.clip(0.03 * math.sqrt(max(area, 1)), 2.0 * u, 5.5 * u))
        if CLEAN: rs = 0.9 * u
        mb = (cv2.GaussianBlur((mask > 0.4).astype(np.float32), (0, 0), rs) > 0.5).astype(np.uint8)
        if mb.sum() < 10: mb = (mask > 0.4).astype(np.uint8)
        k = int(max(1, (1.5 + out_w * 0.3) * u))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        md = cv2.dilate(mb, ker)
        keep = (1 - cv2.GaussianBlur(md.astype(np.float32), (0, 0), 1.0))
        for arr in (self.P, self.B, self.T, self.C, self.WA, self.D, self.WH, self.IW): arr *= keep
        self.IW = np.maximum(self.IW, self.cur_iw); self.cur_iw[:] = 0
        if getattr(self, 'cur_wa', None) is not None: self.WA = np.maximum(self.WA, self.cur_wa); self.cur_wa[:] = 0
        for k_ in self.TN: self.TN[k_] *= keep
        for k_, v_ in self.cur_tn.items():
            self.TN[k_] = np.maximum(self.TN[k_], v_) if k_ in self.TN else v_
        self.cur_tn = {}
        mf = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 1.2)
        # paper-lift: soft dark drop shadow down-left, outside the shape
        if shadow:
            sh = cv2.GaussianBlur(np.roll(md.astype(np.float32), (int(9 * u), int(-8 * u)), (0, 1)), (0, 0), 11 * u)
            self.C += sh * 0.28 * (1 - md)
        # whitened interior, grey haze on the inner rim, crescents, pencil smear
        self.WH = np.maximum(self.WH, mf * 0.14)
        er = cv2.GaussianBlur(cv2.erode(mb, np.ones((int(14 * u) | 1,) * 2)).astype(np.float32), (0, 0), 9 * u)
        rim = np.clip(mf - er, 0, 1)
        if rain: self.rain(mask, rain_sp, tag=tag + 'rain')
        if CLEAN:
            self._end_clean(mb, mf, rim, out_w, outline)
            return
        if sil_pencil:
            cs0, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for ci, c in enumerate(cs0):
                if cv2.contourArea(c) < 60 * u * u or len(c) < 12: continue
                lp = resample(c[:, 0, :].astype(np.float32)[::2], 5 * u)
                cen = lp.mean(0)
                for pas in range(2):
                    rp = self.s(tag + 'sp%d%d' % (ci, pas)); rb = self.r(tag + 'sp%d%d' % (ci, pas))
                    q = cen + (lp - cen) * (1 + rp.uniform(-0.01, 0.025)) + (BSTAT * rp.normal(0, 2.5, 2) + BOIL * rb.normal(0, 2.5, 2)) * u
                    q = np.roll(q, -rp.integers(0, len(q)), axis=0)
                    q = q[:int(len(q) * rp.uniform(0.75, 1.05))] if pas else np.vstack([q, q[:len(q) // 10]])
                    self.ribbon(self.Lp, q, 1.7, 0.62 if pas == 0 else 0.42, wob=3.0, tag=tag + 'spl%d%d' % (ci, pas), fibers=1)
        pen = self.Lp.a()
        self.P = np.maximum(self.P, pen)
        sm = cv2.GaussianBlur(pen, (0, 0), 4 * u)
        kv = int(40 * u) | 1
        drag = cv2.blur(pen, (max(3, int(5 * u)) | 1, kv)); drag = np.roll(drag, int(12 * u), 0)
        self.T += drag * 0.5 * mf
        self.T += (rim * 0.42 + cv2.GaussianBlur(self.cur_tone, (0, 0), 2 * u) + sm * 0.45 + mf * 0.07) * mf
        # burgundy crayon outline, redrawn by hand every drawing: 3-5 overlapping strokes around the
        # shape, each with its own start, overshoot, pressure and drift; a looser second pass beside it
        pre_b = self.Lb.a()                 # the group's own crayon marks (rays, strings...) survive the outline pass
        if outline and not NO_BURG:
            self.Lb.clear()
            cs, _ = cv2.findContours(md, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for ci, c in enumerate(cs):
                if cv2.contourArea(c) < 60 * u * u: continue
                pts = c[:, 0, :].astype(np.float32)
                if len(pts) < 12: continue
                pad = min(10, len(pts) // 3)
                pts = cv2.GaussianBlur(np.vstack([pts[-pad:], pts, pts[:pad]]).reshape(-1, 1, 2), (1, 9), 0).reshape(-1, 2)[pad:-pad]
                loop = resample(np.vstack([pts, pts[:1]]), 4 * u)[:-1]
                n = len(loop)
                if n < 10: continue
                rg = self.r(tag + 'o%d' % ci); rs0 = self.s(tag + 'o%d' % ci)
                cen = loop.mean(0)
                loop = cen + (loop - cen) * (1 + BSTAT * rs0.normal(0, 0.006) + BOIL * rg.normal(0, 0.006)) + (BSTAT * rs0.normal(0, 1.2, 2) + BOIL * rg.normal(0, 1.2, 2)) * u
                for pas in range(2):
                    rp = self.s(tag + 'o%d_%d' % (ci, pas)); rb = self.r(tag + 'o%d_%d' % (ci, pas))
                    start = int(rp.integers(0, n))
                    cover = 1.0 if pas == 0 else rp.uniform(0.55, 0.9)
                    nseg = int(rp.integers(3, 6)) if pas == 0 else int(rp.integers(2, 4))
                    tot = int(n * cover)
                    cuts = np.sort(rp.choice(np.arange(4, max(5, tot - 4)), nseg - 1, replace=False)) if tot > 12 else []
                    bounds = [0] + list(cuts) + [tot]
                    base_off = np.zeros(2) if pas == 0 else np.array([rp.choice([-1, 1]) * rp.uniform(4, 9), rp.choice([-1, 1]) * rp.uniform(3, 8)])
                    for si in range(len(bounds) - 1):
                        a0 = bounds[si] - int(rp.integers(1, 6)); a1 = bounds[si + 1] + int(rp.integers(1, 7))
                        idx = (start + np.arange(a0, a1)) % n
                        seg = loop[idx] + (base_off + BSTAT * rp.normal(0, 1.6, 2) + BOIL * rb.normal(0, 1.6, 2)) * u
                        ww = out_w * (1.0 if pas == 0 else 0.55) * rp.uniform(0.7, 1.15)
                        self.ribbon(self.Lb, seg, ww, 1.0 if pas == 0 else 0.85, wob=3.6 if pas == 0 else 4.4,
                                    tag=tag + 's%d%d%d' % (ci, pas, si))
            self.B = np.maximum(self.B, self.Lb.a())
        self.B = np.maximum(self.B, pre_b); self.Lb.clear()
        self.cur_polys = []

    def _end_clean(self, mb, mf, rim, out_w, outline):
        """clean mode: smooth graphite, light rim, and ONE steady outline that hugs the silhouette"""
        u = self.u; fz = getattr(self, 'cur_fz', 1.0)
        pen = self.Lp.a()
        self.P = np.maximum(self.P, pen)
        self.T += (rim * 0.10 + cv2.GaussianBlur(self.cur_tone, (0, 0), 1.6 * u) + mf * 0.035) * mf
        pre_b = self.Lb.a()
        if outline:
            self.Lb.clear()
            cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ww = float(np.clip(2.5 * (out_w / 4.5) ** 0.35, 1.6, 3.2)) * (0.6 + 0.4 * fz) / 0.7   # ribbon thins crayon by 0.7
            far_ = PENCIL and fz < getattr(self, 'burg_fz', 0.0)     # v10: everything gets the dark-burgundy outline, thinner with distance (set ink.burg_fz = 0.8 for graphite far outlines)
            self.out_px = ww * BURG_W * 0.7                         # for inner lines drawn in the same hand
            for ci, c in enumerate(cs):
                if cv2.contourArea(c) < 30 * u * u or len(c) < 10: continue
                pts = c[:, 0, :].astype(np.float32)
                pad = min(8, len(pts) // 3)
                pts = cv2.GaussianBlur(np.vstack([pts[-pad:], pts, pts[:pad]]).reshape(-1, 1, 2), (1, 5), 0).reshape(-1, 2)[pad:-pad]
                loop = resample(np.vstack([pts, pts[:2]]), 3 * u)
                sa = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))     # > 0: clockwise on screen
                sg = -1.0 if sa > 0 else 1.0
                self.ribbon(self.Lb, loop, max(ww, 2.4) if far_ else ww * BURG_W, 1.0 if far_ else min(1.0, 0.70 + 0.30 * fz), wob=0.6, tag='co%d' % ci, press=False,
                            heavy=None if far_ else (0.45 * sg, 0.89 * sg, 0.30))
                if PENCIL and len(loop) > 30:                      # a light second pass beside it, like a pencil drawing
                    rs_ = self.s('co2%d' % ci); k0 = int(rs_.integers(0, len(loop))); k1 = k0 + int(len(loop) * rs_.uniform(0.35, 0.7))
                    idx = np.arange(k0, k1) % len(loop)
                    off = rs_.normal(0, 1.0, 2) * u
                    self.ribbon(self.Lp, loop[idx] + off, 1.0, 0.30, wob=0.8, tag='co2s%d' % ci, press=True)
            if far_: self.P = np.maximum(self.P, self.Lb.a() * 0.9)
            else: self.B = np.maximum(self.B, self.Lb.a())
            if PENCIL: self.P = np.maximum(self.P, self.Lp.a())
        self.B = np.maximum(self.B, pre_b); self.Lb.clear()
        self.cur_polys = []; self.in_group = False

    def _grain(self):
        """static pencil grain: fine strokes at one slant, so smooth tone still reads as graphite"""
        key = ('grain', self.W, self.H)
        if key not in _wash_cache:
            rg = rng_for('pgrain', 0, 11); W, H = self.W, self.H
            f = rg.standard_normal((H, W)).astype(np.float32)
            ang = 62.0; L = int(5 * self.u) | 1
            k = np.zeros((L, L), np.float32); cv2.line(k, (0, L - 1), (L - 1, 0), 1.0, 1); k /= k.sum()
            M = cv2.getRotationMatrix2D((L / 2, L / 2), ang - 45, 1.0); k = cv2.warpAffine(k, M, (L, L)); k /= k.sum() + 1e-6
            f = cv2.filter2D(f, -1, k); f = cv2.GaussianBlur(f, (0, 0), 0.6 * self.u)
            _wash_cache[key] = f / (f.std() + 1e-6)
        return _wash_cache[key]

    def _stain_noise(self):
        key = ('stain', self.W, self.H)
        if key not in _wash_cache:
            rg = rng_for('stainnoise', 0, 5); W, H = self.W, self.H
            def field(sig):
                f = rg.standard_normal((H // 4 + 1, W // 4 + 1)).astype(np.float32)
                f = cv2.resize(cv2.GaussianBlur(f, (0, 0), sig / 4), (W, H)); return (f - f.mean()) / (f.std() + 1e-6)
            _wash_cache[key] = (field(60 * self.u), field(14 * self.u), field(4 * self.u))
        return _wash_cache[key]

    def wash(self, poly, dx=12, dy=8, alpha=0.6, tag='w', blur=1.2, wobble=0.20, static=True):
        """accent watercolour stain, spilled off-register: uneven pigment, dark dried rim (tide line),
        lighter centre, blooms (backruns), paper-grain granulation, fibre fringe at the edge"""
        u = self.u
        poly = np.asarray(poly, np.float32)
        rgp = rng_for(tag + 'shape', 0 if static else self.boil, self.seed)
        poly = resample(np.vstack([poly, poly[:1]]), 6 * u)[:-1]; cen = poly.mean(0)
        if not CLEAN: poly = cen + (poly - cen) * (1 + wobble * snoise(rgp, len(poly), 6) + 0.05 * snoise(rgp, len(poly), 2))[:, None]
        p = poly + np.array([dx, dy], np.float32) * u
        x0, y0 = np.floor(p.min(0)).astype(int) - int(30 * u); x1, y1 = np.ceil(p.max(0)).astype(int) + int(30 * u)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if x1 - x0 < 4 or y1 - y0 < 4: return
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        low, mid, fine = [f[y0:y1, x0:x1] for f in self._stain_noise()]
        tooth = self.tooth[y0:y1, x0:x1]
        # edge pushed in/out by paper fibres -> irregular hard edge
        if CLEAN:                               # clean water: smooth edge, even colour, a soft lighter middle, a thin darker rim
            m = cv2.GaussianBlur(m, (0, 0), 1.0 * u)
            er = cv2.erode(m, np.ones((int(5 * u) | 1,) * 2))
            rim = np.clip(m - cv2.GaussianBlur(er, (0, 0), 2.0 * u), 0, 1)
            inner = cv2.GaussianBlur(er, (0, 0), 14 * u)
            v = np.clip((m * (0.80 + 0.06 * low - 0.22 * inner) + rim * 0.35) * alpha, 0, 1)
            self.WA[y0:y1, x0:x1] = np.maximum(self.WA[y0:y1, x0:x1], v)
            return
        m = cv2.GaussianBlur(m, (0, 0), 1.4 * u)
        m = np.clip((m - 0.5 + 0.10 * fine + 0.05 * tooth) * 6 + 0.5, 0, 1)
        er = cv2.erode(m, np.ones((int(7 * u) | 1,) * 2))
        rim = np.clip(m - cv2.GaussianBlur(er, (0, 0), 2.5 * u), 0, 1)
        inner = cv2.GaussianBlur(er, (0, 0), 10 * u)
        body = 0.62 + 0.22 * low + 0.10 * mid - 0.18 * inner          # lighter centre
        ring = np.exp(-((low + 0.5 * mid - 0.55) / 0.08) ** 2) * 0.35 * er     # bloom tide lines
        back = (1 / (1 + np.exp(-(low - 0.9) * 6))) * 0.30 * er               # backrun pale patches
        v = m * np.clip(body - back, 0.2, 1.2) + rim * 0.55 + ring
        v *= np.clip(0.86 + 0.16 * tooth + 0.08 * fine, 0.55, 1.25)            # granulation in the paper tooth
        fr = cv2.GaussianBlur(m, (0, 0), 3.5 * u) * (1 - m) * np.clip(0.5 + 0.5 * tooth, 0, 1) * 0.35   # fibre fringe
        v = np.clip((v + fr) * alpha, 0, 1)
        self.WA[y0:y1, x0:x1] = np.maximum(self.WA[y0:y1, x0:x1], v)

    def drop(self, x, y, vx, vy, r, alpha=0.9, landed=False, tag='dr'):
        """liquid droplet: in flight a tadpole stretched along its velocity; landed a small stain with a tail"""
        u = self.u
        if not hasattr(self, 'La'): self.La = Layer(self.W, self.H)
        sp = math.hypot(vx, vy) + 1e-6; dx, dy = vx / sp, vy / sp
        L = min(r * (1.5 + sp * 0.02), r * 7) if not landed else r * 2.2
        self.La.p.setStyle(skia.Paint.kStroke_Style); self.La.p.setStrokeCap(skia.Paint.kRound_Cap)
        for k in range(4):
            f = k / 3.0
            px, py = x - dx * L * f, y - dy * L * f
            self.La.p.setStrokeWidth(float(max(0.6, 2 * r * (1 - 0.75 * f)))); self.La.p.setAlphaf(float(alpha))
            self.La.c.drawLine(float(px), float(py), float(x - dx * L * (f + 0.34)), float(y - dy * L * (f + 0.34)), self.La.p)
        if landed:   # little satellite ahead of the stain
            self.La.p.setStyle(skia.Paint.kFill_Style)
            self.La.c.drawCircle(float(x + dx * r * 2.6), float(y + dy * r * 2.6), float(r * 0.4), self.La.p)

    def splat_a(self, x, y, spread, count, tag='sa', size=4.0):
        rg = self.r(tag); self.A_dots = getattr(self, 'A_dots', [])
        for _ in range(count):
            a = rg.uniform(0, 6.28); d = abs(rg.normal(0, spread))
            self.A_dots.append((x + math.cos(a) * d, y + math.sin(a) * d * 0.7, rg.uniform(0.5, 1.0) * size * rg.uniform(0.4, 1) * self.u, rg.uniform(0.5, 0.95)))

    def dust(self, x, y, spread, count, size=1.8, tag='d', alpha=0.5):
        rg = self.r(tag)
        l = self.Lm if False else self.Lp
        for _ in range(count):
            a = rg.uniform(0, 6.28); d = abs(rg.normal(0, spread))
            px, py = x + math.cos(a) * d, y + math.sin(a) * d * 0.7
            s = rg.uniform(0.6, 1.0) * size * self.u
            self.D_dots = getattr(self, 'D_dots', [])
            self.D_dots.append((px, py, s, alpha * rg.uniform(0.4, 1)))

    # ---------------- composite ----------------
    def render(self, final_noise=True):
        W, H, u = self.W, self.H, self.u
        img = self.paper.copy()
        if CLEAN: return self._render_clean(img, final_noise)
        # dust dots layer
        if getattr(self, 'D_dots', None):
            l = Layer(W, H)
            l.p.setStyle(skia.Paint.kFill_Style)
            for (x, y, s, a) in self.D_dots:
                l.p.setAlphaf(float(a)); l.c.drawCircle(float(x), float(y), float(s), l.p)
            self.D = np.maximum(self.D, l.a())
        # per-layer warp so layers sit slightly differently on the page
        def warp(a, amp, sd):
            rg = rng_for('warp' + str(sd), self.boil, self.seed); rs_ = rng_for('warp' + str(sd), 0, self.seed)
            f = (BSTAT * rs_.standard_normal((2, H // 40 + 2, W // 40 + 2)) + BOIL * rg.standard_normal((2, H // 40 + 2, W // 40 + 2))).astype(np.float32)
            f = [cv2.resize(cv2.GaussianBlur(x, (0, 0), 1.2), (W, H)) * amp * u for x in f]
            gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            return cv2.remap(a, gx + f[0], gy + f[1], cv2.INTER_LINEAR)
        P = warp(self.P, 2.2, 1); B = warp(self.B, 3.2, 2)
        B = np.roll(B, (int(2 * u), int(3 * u)), (0, 1))                         # off-register crayon
        gate = np.clip(0.66 + 0.10 * self.tooth, 0.2, 1.0)   # v15: paper grain no longer chops strokes into stripes
        img = img * (1 - self.WH[..., None]) + self.WH[..., None] * 0.985
        # grey ink wash (watercolour), sits on the paper under the pencil
        for k_, v_ in self.TN.items():            # natural colour washes, soaked into the paper tooth
            col = np.array(TINTS[k_])
            vv = np.clip(v_ * (0.9 + 0.15 * self.tooth), 0, 0.9)
            img *= (1 - vv[..., None] * (1 - col[None, None, :]) * 1.05)
        IWc = np.clip(self.IW * (1.0 + 0.12 * self.tooth), 0, 0.9)
        img *= (1 - IWc[..., None] * (1 - np.array([0.30, 0.30, 0.32])[None, None, :]) * 1.1)
        # tone / graphite haze
        T = cv2.GaussianBlur(self.T, (0, 0), 1.0)
        img *= (1 - np.clip(T * gate, 0, 0.85)[..., None] * (1 - GRAPH[None, None, :] * 2.2).clip(0, 1) * 0.65)
        Cc = cv2.GaussianBlur(self.C, (0, 0), 2.0 * u)
        img *= (1 - np.clip(Cc * (1.0 + 0.05 * self.tooth), 0, 0.92)[..., None] * (1 - GRAPH[None, None, :] * 0.6))
        if getattr(self, 'A_dots', None):
            la = Layer(W, H); la.p.setStyle(skia.Paint.kFill_Style)
            for (x, y, r_, a_) in self.A_dots:
                la.p.setAlphaf(float(a_)); la.c.drawCircle(float(x), float(y), float(r_), la.p)
            self.WA = np.maximum(self.WA, la.a())
        # accent wash (multiply)
        if hasattr(self, 'La'):
            la_ = self.La.a(); la_ = cv2.GaussianBlur(la_, (0, 0), 0.8 * u)
            rimd = np.clip(la_ - cv2.erode(la_, np.ones((3, 3))), 0, 1)
            self.WA = np.maximum(self.WA, np.clip(la_ * 0.85 + rimd * 0.4, 0, 1))
        wa = self.WA
        img *= (1 - wa[..., None] * (1 - self.accent[None, None, :]))
        # pencil
        P = cv2.GaussianBlur(P, (0, 0), 0.65 * u) * 0.92 + cv2.GaussianBlur(P, (0, 0), 3 * u) * 0.18
        Pm = np.clip(P * gate, 0, 1)
        img *= (1 - np.clip(Pm * 1.08, 0, 1)[..., None] * (1 - GRAPH[None, None, :]) * 0.95)
        # burgundy crayon: waxy, tooth catches
        bg = np.clip(0.92 + 0.10 * self.tooth, 0.7, 1.0)
        Bs = cv2.GaussianBlur(B, (0, 0), 1.2 * u); Bb = cv2.GaussianBlur(B, (0, 0), 6 * u)
        rgc = rng_for('cgrain', self.boil, 3)
        cg = cv2.GaussianBlur(rgc.standard_normal((H // 2, W // 2)).astype(np.float32), (0, 0), 0.8)
        cg = cv2.resize(cg / (cg.std() + 1e-6), (W, H))
        Bm = np.clip(Bs * bg * 1.25 * np.clip(0.90 + 0.18 * cg, 0.5, 1.15) + Bb * 0.22, 0, 1)
        img *= (1 - np.clip(Bm * 1.25, 0, 1)[..., None] * (1 - BURG[None, None, :]) * 0.98)
        # dust
        img *= (1 - self.D[..., None] * 0.55 * (1 - GRAPH[None, None, :]))
        if final_noise:
            rg = np.random.default_rng(self.frame * 13 + 5)
            img += rg.normal(0, 0.006, (H, W, 1)).astype(np.float32)
        return np.clip(img, 0, 1)


PENCIL_GAIN = 0.9
_HATCH = {}
def _hatch_layers(W, H, seed=17):
    """four layers of pencil strokes (0..1 coverage each), fixed to the page: two hatch directions that thicken, then
    two cross-hatch directions. Darker areas collect more layers, like shading built up by hand."""
    key = (W, H)
    if key in _HATCH: return _HATCH[key]
    rg = np.random.default_rng(seed); u = W / 1920.0
    # v9: fine, close strokes all leaning the same way (like the reference drawing), cross-hatch only in the darkest
    specs = [(56.0, 4.4, (0.6, 1.0), (0.45, 0.75)), (52.0, 3.4, (0.6, 1.0), (0.45, 0.75)),
             (60.0, 3.0, (0.6, 1.0), (0.45, 0.75)), (-40.0, 3.6, (0.6, 0.9), (0.40, 0.65))]
    out = []
    for ang, sp, wr, ar in specs:
        buf = np.zeros((H, W, 4), np.uint8); s = skia.Surface(buf); c = s.getCanvas()
        p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, Style=skia.Paint.kStroke_Style, StrokeCap=skia.Paint.kRound_Cap)
        a = math.radians(ang); d = np.array([math.cos(a), -math.sin(a)]); n = np.array([-d[1], d[0]])
        diag = math.hypot(W, H); spx = sp * u
        for k in range(int(diag / spx) + 2):
            off = (k - (diag / spx) / 2) * spx + rg.normal(0, 0.9 * u)
            base = np.array([W / 2, H / 2]) + n * off
            t0 = -diag / 2 + rg.uniform(0, 60 * u)
            while t0 < diag / 2:                                  # a row is made of separate strokes with small gaps
                L = rg.uniform(60, 240) * u
                q0 = base + d * t0; q1 = base + d * (t0 + L)
                bow = n * rg.normal(0, 1.2 * u)
                segs = 6
                for i in range(segs):
                    f0, f1 = i / segs, (i + 1) / segs
                    pr = math.sin(math.pi * (f0 + f1) / 2) ** 0.7
                    a0 = q0 + (q1 - q0) * f0 + bow * math.sin(math.pi * f0); a1 = q0 + (q1 - q0) * f1 + bow * math.sin(math.pi * f1)
                    p.setStrokeWidth(float(rg.uniform(*wr) * u * (0.55 + 0.45 * pr))); p.setAlphaf(float(rg.uniform(*ar) * (0.5 + 0.5 * pr)))
                    c.drawLine(float(a0[0]), float(a0[1]), float(a1[0]), float(a1[1]), p)
                t0 += L + rg.uniform(4, 22) * u
        h = buf[..., 3].astype(np.float32) / 255.0
        g = rg.standard_normal((H, W)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), 0.7 * u); g /= g.std() + 1e-6
        h = cv2.GaussianBlur(h, (0, 0), 0.45 * u) * np.clip(0.85 + 0.25 * g, 0.35, 1.2)
        out.append(np.clip(h, 0, 1).astype(np.float32))
    _HATCH[key] = out
    return out

def _render_clean(self, img, final_noise=True):
    """clean composite: paper, light interior lift, smooth graphite with fine grain, navy accent, burgundy lines"""
    W, H, u = self.W, self.H, self.u
    img = img * (1 - self.WH[..., None]) + self.WH[..., None] * 0.985
    for k_, v_ in self.TN.items():
        col = np.array(TINTS[k_]); vv = np.clip(v_, 0, 0.9)
        img *= (1 - vv[..., None] * (1 - col[None, None, :]))
    IWc = np.clip(cv2.GaussianBlur(self.IW, (0, 0), 2 * u) * 0.8, 0, 0.9)
    img *= (1 - IWc[..., None] * (1 - np.array([0.30, 0.30, 0.32])[None, None, :]))
    gr = self._grain()
    T = cv2.GaussianBlur(self.T, (0, 0), 1.2 * u)
    if PENCIL:
        v = np.clip(T * PENCIL_GAIN, 0, 1)
        Hs = _hatch_layers(W, H)
        ss = lambda a, b: np.clip((v - a) / (b - a), 0, 1) ** 1.2
        # v9: mostly smooth rubbed graphite, with fine pencil strokes showing through it
        D = (0.66 * v * np.clip(0.93 + 0.10 * gr + 0.07 * self.tooth, 0.6, 1.2)
             + 0.27 * (Hs[0] * ss(0.06, 0.34) + Hs[1] * ss(0.26, 0.56) + Hs[2] * ss(0.46, 0.76) + Hs[3] * ss(0.68, 0.96)))
        D = np.clip(D, 0, 0.93)
        dk = (1.3 - 1.0 * np.clip(v, 0, 1) ** 1.5)[..., None]          # v9: darks go properly dark (hair, tyres, deep shadow)
        img *= (1 - D[..., None] * (1 - GRAPH[None, None, :] * dk).clip(0, 1))
    else:
        Tg = np.clip(T * 0.82 * np.clip(0.95 + 0.07 * gr + 0.03 * self.tooth, 0.6, 1.2), 0, 0.85)
        img *= (1 - Tg[..., None] * (1 - GRAPH[None, None, :] * 2.2).clip(0, 1) * 0.70)
    Cc = cv2.GaussianBlur(self.C, (0, 0), 2.0 * u)
    img *= (1 - np.clip(Cc, 0, 0.92)[..., None] * (1 - GRAPH[None, None, :] * 0.6))
    if getattr(self, 'A_dots', None):
        la = Layer(W, H); la.p.setStyle(skia.Paint.kFill_Style)
        for (x, y, r_, a_) in self.A_dots:
            la.p.setAlphaf(float(a_)); la.c.drawCircle(float(x), float(y), float(r_), la.p)
        self.WA = np.maximum(self.WA, la.a())
    if hasattr(self, 'La'):
        la_ = cv2.GaussianBlur(self.La.a(), (0, 0), 0.6 * u)
        self.WA = np.maximum(self.WA, np.clip(la_ * 0.9, 0, 1))
    img *= (1 - self.WA[..., None] * (1 - self.accent[None, None, :]))
    P = cv2.GaussianBlur(self.P, (0, 0), 0.5 * u)
    img *= (1 - np.clip(P * 1.05, 0, 1)[..., None] * (1 - LINE[None, None, :]) * 0.95)
    B = cv2.GaussianBlur(self.B, (0, 0), 0.55 * u)
    img *= (1 - np.clip(B * 1.15, 0, 1)[..., None] * (1 - BURG[None, None, :]) * 0.97)
    if final_noise:
        img += np.random.default_rng(5).normal(0, 0.003, (H, W, 1)).astype(np.float32)
    return np.clip(img, 0, 1)
Ink._render_clean = _render_clean

def to_u8(img): return (img * 255 + 0.5).astype(np.uint8)
