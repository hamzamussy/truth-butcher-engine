"""title.py - the outro title: "TRUTH BUTCHER" slams in (in caps, one line) exactly when the narrator says it, then a
cleaver slices HORIZONTALLY through it from right to left, and both halves drop straight down out of the frame - fast,
like someone pulled the chair out from under them.

plan.json:
  "outro_title": {"truth": 38.75,          // the moment he says "Truth"   (from prep/words.txt)
                  "butcher": 39.05,        // the moment he says "Butcher" (default: truth + 0.3)
                  "slash": 39.6,           // the blade goes through (default: butcher + 0.5)
                  "fire": "cold"}          // the cut halves burst into flame: "cold" (blue, default) | "hot" (orange) | "none"
Drawn behind the narrator (he stands in front of his own title, like a poster), over the scene. sound.py adds a slam per word, the blade (whoosh + shing + chop)
and a low drop as the halves fall.
Look: Permanent Marker capitals, burgundy fill, black outline, soft shadow, a little rough like the counter.
"""
import math
import numpy as np, skia, cv2
import gfx
from gfx import ease, eback, ein, eout

FONT = 'PermanentMarker-Regular.ttf'
FILL = skia.Color(122, 18, 44)           # burgundy
EDGE = skia.Color(12, 8, 10)             # black outline
SLASH_LEN = 0.12                          # the blade crosses the frame in this long
BURN = 0.45                               # after the cut the halves burst into flame and burn in place this long...
FALL = BURN + 0.75                        # ...then drop; both are out of the frame this long after the cut
SOUND_WORD = [(0.0, 'punch', 0.6, 1.0), (0.01, 'thud', 0.35, 1.0)]
SOUND_SLASH = [(-0.10, 'whoosh_fast', 0.75, 0.9), (0.0, 'knife_sharpen', 0.65, 1.2), (0.01, 'chop', 0.8, 1.0),
               (0.04, 'FIRE', 0.75, 1.0), (BURN + 0.02, 'sub_drop', 0.6, 1.0), (BURN, 'whoosh_reverse', 0.35, 1.2)]


def times(cfg):
    tt = float(cfg.get('truth', cfg.get('t')))
    tb = float(cfg.get('butcher', tt + 0.3))
    ts = float(cfg.get('slash', tb + 0.5))
    return tt, tb, ts


def sound_cues(cfg):
    tt, tb, ts = times(cfg)
    out = [(t + dt, k, g, r) for t in (tt, tb) for (dt, k, g, r) in SOUND_WORD]
    out += [(ts + dt, k, g, r) for (dt, k, g, r) in SOUND_SLASH]
    return out


class Title:
    def __init__(self, plan, W, H):
        self.cfg = plan.get('outro_title')
        self.W, self.H, self.u = W, H, W / 1920.0
        if self.cfg: self.tt, self.tb, self.ts = times(self.cfg)

    def active(self, t):
        return bool(self.cfg) and self.tt <= t < self.ts + FALL

    def shake(self, t):
        if not self.cfg: return 0.0, 0.0
        u = self.u
        for tw in (self.tt, self.tb):
            k = t - tw - 0.06
            if 0 <= k < 0.16:
                a = 7 * u * (1 - k / 0.16); return a * math.sin(k * 90), a * 0.6 * math.cos(k * 70)
        k = t - self.ts
        if 0 <= k < 0.3:
            a = 14 * u * (1 - k / 0.3); return a * math.sin(k * 80), a * 0.5 * math.cos(k * 63)
        return 0.0, 0.0

    def _layout(self):
        u, W, H = self.u, self.W, self.H
        f = gfx.font(200 * u, FONT); sp = f.measureText(' ')
        ws = [f.measureText(w) for w in ('TRUTH', 'BUTCHER')]
        x = W / 2 - (ws[0] + sp + ws[1]) / 2; y = H * 0.32
        return {'TRUTH': (x + ws[0] / 2, y), 'BUTCHER': (x + ws[0] + sp + ws[1] / 2, y)}, f

    def draw(self, img, t, f):
        if not self.active(t): return img
        W, H, u = self.W, self.H, self.u
        seed = f // 2
        buf, s = gfx.layer(W, H); c = s.getCanvas()
        pos, fnt = self._layout()
        cap = fnt.getSize() * 0.72                                  # cap height (roughly)
        for w, tw in (('TRUTH', self.tt), ('BUTCHER', self.tb)):
            k = t - tw
            if k < 0: continue
            x, y = pos[w]
            sc = 1.9 - 0.9 * eback(k / 0.12, 1.2)                  # slams down from big
            a = min(1.0, k / 0.05)
            c.save(); c.translate(x, y - cap / 2); c.scale(sc, sc); c.translate(-x, -(y - cap / 2))
            sh = gfx.paint(skia.Color(20, 10, 20), 0.35 * a, 14 * u); sh.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 9 * u))
            c.drawTextBlob(skia.TextBlob(w, fnt), x - fnt.measureText(w) / 2 + 8 * u, y + 11 * u, sh)
            gfx.rough_text(c, w, x, y, fnt, FILL, u, seed, a, outline=EDGE, ow=13 * u)
            c.restore()
        # the cut: horizontal, through the middle of the letters
        cy = pos['TRUTH'][1] - cap / 2
        k = t - self.ts
        if k > 0:
            g = 9000 * u                                           # lost their seat: they drop, fast
            kb, kt = max(0.0, k - BURN), max(0.0, k - BURN - 0.06) # burn first, then bottom half goes, top half right after
            buf = gfx.split(buf, (W / 2, cy), (1.0, 0.0), 3 * u + 6 * u * min(1.0, k / 0.05),
                            shift=(-14 * u * min(1.0, k / 0.06), 0.0),                       # the bottom half is dragged by the blade
                            rot=(-4 * kb, 3 * kt), drop=(0.5 * g * kb * kb, 0.5 * g * kt * kt))
        if k > 0 and self.cfg.get('fire', 'cold') != 'none':
            fire_l, char = fire_layer(buf, k, f, u, seed=7, fall=max(0.0, k - BURN), palette=self.cfg.get('fire', 'cold'))
            if char > 0:                                           # the letters scorch as they burn
                a_ = buf[..., 3:4].astype(np.float32) / 255.0
                rgb = buf[..., :3].astype(np.float32)
                buf = np.concatenate([np.clip(rgb * (1 - 0.75 * char) + a_ * 10 * char, 0, 255), buf[..., 3:4].astype(np.float32)], -1).astype(np.uint8)
            img = gfx.over(img, buf)
            img = fire_l(img)
        else:
            img = gfx.over(img, buf)
        # the blade and its streak, on top: right to left
        fbuf, fs = gfx.layer(W, H); c = fs.getCanvas()
        kb_ = (t - (self.ts - SLASH_LEN * 0.5)) / SLASH_LEN
        p0 = np.array([W + 260 * u, cy]); p1 = np.array([-260 * u, cy])
        if -0.2 <= kb_ <= 1.8:
            gfx.slash_streak(c, p0 + np.array([0, 0]), p1, min(1.0, max(0.0, kb_)), u * 1.8, 1.0 - ease((kb_ - 1.0) / 0.8))
        if -0.5 <= kb_ <= 1.2:
            for lag, ga in ((0.24, 0.18), (0.14, 0.32), (0.06, 0.55), (0.0, 1.0)):          # motion-blur ghosts
                kk = kb_ - lag
                q = p0 + (p1 - p0) * (eout(kk) if kk >= 0 else kk * 0.25)
                gfx.cleaver(c, q[0], q[1], 3.0 * u, 90, ga, u, seed)                     # edge first, handle trailing
        return gfx.over(img, fbuf)


# ------------------------------------------------------------------ fire
_NZ = {}
def _noise(h, w, seed, sig):
    key = (h, w, seed, sig)
    if key not in _NZ:
        rg = np.random.default_rng(seed)
        n = cv2.GaussianBlur(rg.standard_normal((h * 2, w)).astype(np.float32), (0, 0), sig)
        _NZ[key] = n / (n.std() + 1e-6)
    return _NZ[key]

def _scroll(n, dy, dx=0.0):
    h, w = n.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(n, M, (w, h), borderMode=cv2.BORDER_WRAP)

# colour of flame by heat (BGR): deep red at the edges, orange, yellow, near white at the core
_RAMP_V = np.array([0.0, 0.22, 0.45, 0.66, 0.85, 1.0], np.float32)
_RAMP_C = np.array([[8, 10, 70], [10, 30, 180], [15, 85, 235], [30, 150, 255], [90, 210, 255], [190, 240, 255]], np.float32)
# cold fire (the default - icy, merciless): deep navy edges, electric blue, cyan, an icy white core
PALETTES = {
    'hot':  dict(ramp=_RAMP_C, glow=(10, 70, 190), ember=(80, 190, 255), smoke=(70, 66, 66)),
    'cold': dict(ramp=np.array([[70, 18, 8], [175, 45, 12], [240, 115, 30], [255, 190, 95], [255, 235, 195], [255, 250, 242]], np.float32),
                 glow=(200, 100, 20), ember=(255, 225, 160), smoke=(92, 84, 78)),
}

def _shift_up(a, n):
    """move an image up by n pixels (no wrap-around)"""
    if n <= 0: return a
    out = np.zeros_like(a); out[:-n] = a[n:]; return out

_NV = {}
def _streaks(h, w, seed):
    """vertically stretched noise: narrow licking tongues"""
    key = (h, w, seed)
    if key not in _NV:
        rg = np.random.default_rng(seed)
        n = cv2.GaussianBlur(rg.standard_normal((h * 2, w)).astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=9.0)
        _NV[key] = n / (n.std() + 1e-6)
    return _NV[key]

def fire_layer(buf, k, f, u, seed=7, fall=0.0, palette='cold'):
    """realistic flames engulfing whatever is drawn in `buf` (RGBA layer), k seconds after ignition: narrow tongues
    licking up off the tops of the shapes, flickering, hot yellow cores, red-orange tips, glowing cracks in the
    charring letters, grey smoke rising above, embers. Returns (apply(img) -> img, char amount)."""
    H, W = buf.shape[:2]
    S = 0.5; h, w = int(H * S), int(W * S)
    m = cv2.resize(buf[..., 3].astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    if m.max() <= 0.01: return (lambda img: img), 0.0
    t = f / 24.0
    grow = gfx.eout(min(1.0, k / 0.10))                      # bursts into flame in a few frames
    life = 1.0 - gfx.ease((k - (BURN + 0.55)) / 0.25)
    us = u * S * 2                                            # half-res pixel unit
    # where flames come from: the upward-facing edges (tops of letters), plus a little from the whole shape
    top = np.clip(m - np.roll(m, 0, axis=0) * 0 - _shift_up(m, -1) if False else m - np.vstack([np.zeros((int(5 * us), w), np.float32), m[:-int(5 * us)]]), 0, 1)
    src = np.clip(cv2.GaussianBlur(top, (0, 0), 1.2) * 1.6 + m * 0.25, 0, 1)
    # rise: the source smeared upward with decay (longer flames while falling - the fire trails)
    L = int((60 + 80 * min(1.0, fall * 3)) * us)
    rise = np.zeros_like(src); dec = 1.0; acc = src.copy()
    for i in range(1, L, 2):
        dec = math.exp(-i / (L * 0.30)); rise = np.maximum(rise, _shift_up(src, i) * dec)
    rise = np.maximum(rise, src)
    # tongues: vertical streak noise scrolling up fast, with sideways sway
    nv = _streaks(h, w, seed)
    def scroll(n, dy, dx):
        M = np.float32([[1, 0, dx], [0, 1, dy]]); return cv2.warpAffine(n, M, (w, n.shape[0]), borderMode=cv2.BORDER_WRAP)[:h]
    T1 = scroll(nv, t * 420 * us % (h * 2), 6 * math.sin(t * 3.1))
    T2 = scroll(_streaks(h, w, seed + 5), t * 700 * us % (h * 2), -4 * math.sin(t * 4.3 + 1))
    tong = np.clip(0.45 + 0.55 * (0.6 * T1 + 0.4 * T2), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sway = (0.6 * T1 + 0.4 * T2) * 3.0 * us
    rise = cv2.remap(rise, xx + sway, yy, cv2.INTER_LINEAR, borderValue=0)
    heat = rise * tong ** 1.6 * 1.7
    heat = np.clip(heat - 0.12, 0, 1) ** 0.9
    # the letters: charred, with glowing cracks
    crack = np.clip(T2 * 0.6 + 0.2, 0, 1) * m * 0.55
    heat = np.maximum(heat, crack) * grow * life
    # smoke: soft grey rising above the flames
    smk = cv2.GaussianBlur(_shift_up(rise, int(L * 0.7)), (0, 0), 8 * us) * np.clip(0.6 + 0.4 * scroll(nv, t * 120 * us % (h * 2), 0), 0, 1)
    smoke = np.clip(smk - 0.08, 0, 1) * 0.40 * grow * life
    hv = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
    sv = cv2.resize(smoke, (W, H), interpolation=cv2.INTER_LINEAR)
    col = np.stack([np.interp(hv, _RAMP_V, PALETTES[palette]['ramp'][:, c]) for c in range(3)], -1).astype(np.float32)
    a = np.clip(hv * 1.8, 0, 0.97)[..., None]
    glow = cv2.GaussianBlur(hv, (0, 0), 18 * u)[..., None]
    PAL = PALETTES[palette]
    rg = np.random.default_rng(int(k * 24) + 99)
    pts = np.argwhere(top > 0.3)
    def apply(img):
        img = img * (1 - sv[..., None] * 0.55) + np.array(PAL['smoke'], np.float32) * sv[..., None] * 0.55
        img = img + glow * np.array(PAL['glow'], np.float32) * 0.45
        img = img * (1 - a) + col * a
        for j in range(int(22 * grow * life)):                       # embers drifting up
            if not len(pts): break
            y0, x0 = pts[rg.integers(0, len(pts))] / S
            x = int(x0 + rg.normal(0, 25 * u)); y = int(y0 - rg.uniform(30, 200) * u)
            r = max(1, int(rg.uniform(1.2, 3.0) * u))
            if 0 <= x < W and 0 <= y < H: cv2.circle(img, (x, y), r, PAL['ember'], -1, lineType=cv2.LINE_AA)
        return np.clip(img, 0, 255)
    return apply, min(1.0, k / 0.30) * 0.95
