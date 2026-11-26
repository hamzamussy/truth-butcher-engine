"""ui.py (v12) - what is ON a surface: screen UI and printed details, drawn on the object's own surface in 3D.

Everything is drawn in the surface's own flat units, pushed through the surface's perspective (so it foreshortens
with the device), clipped to the screen's rounded glass and hidden wherever something is in front of it (a thumb, a
hand, another part). All shapes are rounded: pill bubbles with tails, rounded cards, circular avatars, round buttons.
Content is scribbles and icons, never readable words (except Mussy's short burgundy labels).

    s = Surf(ink, cam, quad, size=(100, 213), radius=14, mask=...)     # usually made for you by objects.Obj
    status_bar(s); contact_list(s, scroll=0.3); home_bar(s); s.finish()

Units: x right, y DOWN, a phone screen is 100 wide. Ready-made screens (each takes the Surf and fills it):
    status_bar, home_bar, contact_list, profile_card, thread, notification, call_screen, feed_post, keyboard,
    video_grid, battery_screen, lock_screen, tv_picture
"""
import math
import numpy as np, cv2
from tbink import Layer

def _rr(x, y, w, h, r, n=6):
    r = max(min(r, w / 2 - 1e-4, h / 2 - 1e-4), 1e-4); pts = []
    for (cx, cy, a0) in ((x + w - r, y + r, -90.0), (x + w - r, y + h - r, 0.0), (x + r, y + h - r, 90.0), (x + r, y + r, 180.0)):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts, np.float32)

def _circ(cx, cy, r, n=26, ry=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + (r if ry is None else ry) * np.sin(a)].astype(np.float32)

class Surf:
    """a flat drawing surface in 3D. quad = world corners (top-left, top-right, bottom-right, bottom-left) as the
    viewer of that surface sees them; size = (w, h) in its own units; radius = corner radius in the same units;
    mask = (y0, y1, x0, x1, bool array) of the pixels where this surface is really visible (None: the whole quad)."""
    def __init__(self, ink, cam, quad, size=(100.0, 100.0), radius=0.0, mask=None, tag='ui', both_sides=False):
        self.ink, self.cam, self.tag = ink, cam, tag
        self.w, self.h = float(size[0]), float(size[1]); self.radius = radius
        self.n = 0; self.ok = False
        q = cam.proj(np.asarray(quad, float))[0].astype(np.float32)
        if not np.isfinite(q).all(): return
        area = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))     # > 0: seen from the front (y is down)
        if area <= 4.0 and not both_sides: return
        if abs(area) <= 4.0: return
        self.q = q
        src = np.array([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]], np.float32)
        self.Hm = cv2.getPerspectiveTransform(src, q)
        self.k = math.sqrt(abs(area) / (self.w * self.h))              # pixels per unit
        W3 = np.asarray(quad, float); real = np.linalg.norm(W3[1] - W3[0]) * np.linalg.norm(W3[3] - W3[0])
        ctr = W3.mean(0); zc = cam.proj(ctr[None])[1][0]
        face_on = real * (cam.f / max(zc, 1e-3)) ** 2                  # the area it would cover seen straight on
        self.fs = float(np.clip(abs(area) / max(face_on, 1e-6), 0.0, 1.0))
        self.vis = float(np.clip((self.fs - 0.10) / 0.28, 0.0, 1.0))   # steep angles wash out like real glass
        H, Wd = ink.H, ink.W
        x0, y0 = np.floor(q.min(0)).astype(int) - 3; x1, y1 = np.ceil(q.max(0)).astype(int) + 4
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wd), min(y1, H)
        if x1 - x0 < 3 or y1 - y0 < 3: return
        self.box = (y0, y1, x0, x1)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        out = self.px(_rr(0, 0, self.w, self.h, radius, 8) if radius > 0 else src)
        cv2.fillPoly(m, [np.round(out - [x0, y0]).astype(np.int32)], 1, lineType=cv2.LINE_8)
        m = m > 0
        if mask is not None:
            my0, my1, mx0, mx1, mm = mask
            full = np.zeros_like(m)
            ya, yb, xa, xb = max(y0, my0), min(y1, my1), max(x0, mx0), min(x1, mx1)
            if yb > ya and xb > xa: full[ya - y0:yb - y0, xa - x0:xb - x0] = mm[ya - my0:yb - my0, xa - mx0:xb - mx0]
            m &= full
        if m.sum() < 6: return
        self.m = m
        if not hasattr(ink, '_ui_scr'): ink._ui_scr = (Layer(Wd, H), Layer(Wd, H))
        self.lp, self.lb = ink._ui_scr
        self.lp.buf[y0:y1, x0:x1] = 0; self.lb.buf[y0:y1, x0:x1] = 0
        self.tone = np.zeros(m.shape, np.float32); self.navy = np.zeros(m.shape, np.float32)
        self.ok = True

    # ---------------- mapping
    def px(self, pts):
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hm).reshape(-1, 2)
    def _t(self):
        self.n += 1; return '%s%d' % (self.tag, self.n)
    def lw(self, w):
        """a line width given for a screen ~300 px wide, scaled with the surface (never hair-thin, never fat)"""
        return float(np.clip(w * self.k * 100.0 / 300.0, 0.7 * self.ink.u, w * 2.2 * self.ink.u))
    def fine(self, units):
        """is a detail this big (in units) worth drawing at this size?"""
        return units * self.k >= 2.2

    # ---------------- primitives (all in surface units)
    def line(self, pts, w=1.6, a=0.85, burg=False, wob=0.5, close=False):
        if not self.ok: return
        p = np.asarray(pts, np.float32)
        if close: p = np.vstack([p, p[:2]])
        if len(p) < 2: return
        q = self.px(p)
        self.ink.ribbon(self.lb if burg else self.lp, q, self.lw(w) * (1.25 if burg else 1.0), a * (0.35 + 0.65 * self.vis), wob=wob * min(1.0, self.k / 2.0), tag=self._t(), press=not burg)
    def fill(self, pts, tone=0.0, burg=0.0, navy=0.0):
        if not self.ok: return
        y0, y1, x0, x1 = self.box
        q = np.round(self.px(pts) - [x0, y0]).astype(np.int32)
        if tone or navy:
            mm = np.zeros(self.m.shape, np.float32); cv2.fillPoly(mm, [q], 1.0, lineType=cv2.LINE_AA)
            if tone: self.tone = np.maximum(self.tone, mm * tone) if tone > 0 else self.tone + mm * tone
            if navy: self.navy = np.maximum(self.navy, mm * navy)
        if burg: self.lb.fill(self.px(pts), burg * (0.35 + 0.65 * self.vis))
    def rrect(self, x, y, w, h, r=None, tone=0.0, stroke=1.4, burg=False, fill_burg=0.0, a=0.8, navy=0.0):
        if r is None: r = 0.12 * h if h < w else 0.12 * w
        P = _rr(x, y, w, h, r)
        if tone or fill_burg or navy: self.fill(P, tone, fill_burg, navy)
        if stroke: self.line(P, stroke, a, burg, close=True)
        return P
    def pill(self, x, y, w, h, **kw): return self.rrect(x, y, w, h, r=min(w, h) / 2, **kw)
    def circle(self, cx, cy, r, tone=0.0, stroke=1.4, burg=False, fill_burg=0.0, a=0.8, ry=None, navy=0.0):
        P = _circ(cx, cy, r, 26, ry)
        if tone or fill_burg or navy: self.fill(P, tone, fill_burg, navy)
        if stroke: self.line(P, stroke, a, burg, close=True)
    def text(self, x, y, w, lines=1, lh=5.0, a=0.6, weight=1.3, ragged=True, burg=False, seed=0):
        """writing that is not meant to be read: soft scribbled lines, each word a little wave"""
        rg = np.random.default_rng(1000 + seed + int(x * 7 + y * 13))
        for i in range(lines):
            L = w * (rg.uniform(0.55, 1.0) if (ragged and (i == lines - 1 or lines == 1)) else rg.uniform(0.88, 1.0)) if ragged else w
            yy = y + i * lh; xx = x
            if not self.fine(lh * 0.5):
                self.line([(x, yy), (x + L, yy)], weight, a * 0.8, burg, wob=0.3); continue
            while xx < x + L - 1.0:
                wl = min(rg.uniform(0.9, 2.6) * lh, x + L - xx); n = max(3, int(wl / (lh * 0.32)))
                t = np.linspace(0, 1, n); amp = lh * 0.16
                self.line(np.c_[xx + t * wl, yy + amp * np.sin(t * wl / lh * 5.0 + rg.uniform(0, 6)) * rg.uniform(0.5, 1.0)], weight, a, burg, wob=0.4)
                xx += wl + lh * 0.45
    def avatar(self, cx, cy, r, tone=0.10, burg=False, kind='person', a=0.8):
        """a profile photo: always a circle, with a faceless head and shoulders (or an icon) inside"""
        self.circle(cx, cy, r, tone=tone, stroke=1.4, burg=burg, a=a)
        if not self.fine(r * 0.6): return
        if kind == 'person':
            self.circle(cx, cy - r * 0.22, r * 0.30, tone=0.26, stroke=1.1, a=0.7)
            t = np.linspace(math.pi, 2 * math.pi, 12)
            sh = np.c_[cx + r * 0.62 * np.cos(t), cy + r * 0.78 + r * 0.60 * np.sin(t)]
            sh = sh[sh[:, 1] < cy + r * 0.86]
            self.fill(np.vstack([sh, [(cx + r * 0.5, cy + r * 0.84), (cx - r * 0.5, cy + r * 0.84)]]), tone=0.26)
            self.line(sh, 1.1, 0.7)
        else: icon(self, kind, cx, cy, r * 1.25)
    def bubble(self, x, y, w, h, side='L', tone=None, lines=None, lh=None, burg=False):
        """a message bubble: pill-rounded with a small tail on the sender's side (L = them, R = me)"""
        r = min(h / 2, 5.5); P = _rr(x, y, w, h, r)
        tone = (0.04 if side == 'L' else 0.20) if tone is None else tone
        self.fill(P, tone); self.line(P, 1.3, 0.8, burg, close=True)
        ty = y + h - r * 0.55
        if side == 'L': tail = [(x + r * 0.55, ty - r * 0.15), (x - r * 0.75, y + h + r * 0.28), (x + r * 1.15, y + h - 0.2)]
        else: tail = [(x + w - r * 0.55, ty - r * 0.15), (x + w + r * 0.75, y + h + r * 0.28), (x + w - r * 1.15, y + h - 0.2)]
        if self.fine(r):
            self.fill(tail, tone); self.line([tail[0], tail[1], tail[2]], 1.2, 0.8, burg)
        if lines is None: lines = max(1, int((h - 3.0) / 4.6))
        lh = lh or (h - 3.2) / max(lines, 1)
        self.text(x + r * 0.8, y + 1.6 + lh * 0.55, w - r * 1.6, lines, lh, a=0.55, weight=1.1)
    def label(self, text, cx, cy, hgt, a=0.95, rot=0.0):
        """Mussy's label rule: one or two burgundy handwritten words (e.g. CLOSED, STATEMENT)"""
        if not self.ok: return
        import skia, os
        if not hasattr(Surf, '_tf'):
            Surf._tf = skia.Typeface.MakeFromFile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ink', 'fonts', 'PatrickHand-Regular.ttf'))
        f = skia.Font(Surf._tf, hgt / 0.72); tw = f.measureText(text)
        c = self.lb.c; c.save()
        M = skia.Matrix(); M.setAll(*[float(v) for v in self.Hm.ravel()]); c.concat(M)
        c.translate(float(cx), float(cy)); c.rotate(float(rot))
        p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE); p.setAlphaf(a * (0.35 + 0.65 * self.vis))
        c.drawString(text, -tw / 2, hgt / 2, f, p); c.restore()

    # ---------------- put it on the picture
    def finish(self, glare=True, final=False):
        """final=True: drawn after everything else (a room's screen that changes every frame): goes straight onto the
        finished picture instead of into the current object"""
        if not self.ok: return
        ink = self.ink; y0, y1, x0, x1 = self.box; m = self.m
        m3 = m[..., None]
        for scr, dst, acc in ((self.lp, ink.Lp, 'P'), (self.lb, ink.Lb, 'B')):
            sub = scr.buf[y0:y1, x0:x1] * m3
            if final:
                A = getattr(ink, acc); A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], sub[..., 3].astype(np.float32) / 255)
            else:
                d = dst.buf[y0:y1, x0:x1]; np.maximum(d, sub, out=d)
            scr.buf[y0:y1, x0:x1] = 0
        tone = self.tone
        if self.vis < 1.0: tone = tone * (0.4 + 0.6 * self.vis) + 0.16 * (1 - self.vis)        # washed out at a steep angle
        tgt = ink.T if final else ink.cur_tone
        tgt[y0:y1, x0:x1] += cv2.GaussianBlur(tone, (0, 0), 0.6) * m
        wa = ink.WA if final else ink.cur_wa
        if self.navy.max() > 0: wa[y0:y1, x0:x1] = np.maximum(wa[y0:y1, x0:x1], self.navy * m)
        if glare and self.k * self.w > 40:                 # a faint navy reflection streak across the glass
            yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
            span = max(8.0, float(m.shape[1])); q_ = (xx + 0.75 * yy) / span
            st = np.exp(-((q_ - 0.42) / 0.06) ** 2) + 0.6 * np.exp(-((q_ - 0.58) / 0.02) ** 2)
            wa[y0:y1, x0:x1] = np.maximum(wa[y0:y1, x0:x1], cv2.GaussianBlur((st * m).astype(np.float32), (0, 0), 1.5) * (0.10 + 0.10 * (1 - self.vis)))
        self.ok = False

# ====================================================================== 2D icons on a surface (all rounded, full shapes)
def icon(s, kind, cx, cy, z, burg=False, a=0.8, tone=0.0, t=0.0):
    """z = size in units. Rounded, full pictograms."""
    L = lambda pts, w=1.4, al=a, b=burg, close=False: s.line([(cx + x * z, cy + y * z) for x, y in pts], w, al, b, close=close)
    C = lambda x, y, r, tn=0.0, b=burg, fb=0.0, ry=None: s.circle(cx + x * z, cy + y * z, r * z, tone=tn, burg=b, a=a, fill_burg=fb, ry=None if ry is None else ry * z)
    RR = lambda x, y, w, h, r, tn=0.0, b=burg, fb=0.0: s.rrect(cx + x * z, cy + y * z, w * z, h * z, r * z, tone=tn, burg=b, a=a, fill_burg=fb)
    if kind == 'heart':
        tt = np.linspace(0, 2 * math.pi, 34)
        P = np.c_[0.40 * np.sin(tt) ** 3, -(0.34 * np.cos(tt) - 0.13 * np.cos(2 * tt) - 0.05 * np.cos(3 * tt) - 0.03 * np.cos(4 * tt)) - 0.03]
        pts = [(cx + x * z, cy + y * z) for x, y in P]
        if tone: s.fill(pts, tone=tone)
        s.line(pts, 1.6, a, burg, close=True)
        return pts
    if kind == 'battery':               # t = charge 0..1
        RR(-0.42, -0.22, 0.78, 0.44, 0.10); RR(0.38, -0.09, 0.08, 0.18, 0.03, tn=0.3)
        if t > 0: s.rrect(cx - 0.36 * z, cy - 0.16 * z, max(0.06, 0.66 * t) * z, 0.32 * z, 0.05 * z, stroke=0, fill_burg=0.95, burg=True)
    elif kind == 'handset':
        tt = np.linspace(0.15 * math.pi, 0.85 * math.pi, 12)
        arc = np.c_[0.36 * np.cos(tt), 0.18 - 0.42 * np.sin(tt)]
        L(arc.tolist(), 2.6); C(arc[0][0], arc[0][1] + 0.05, 0.11, tn=0.3); C(arc[-1][0], arc[-1][1] + 0.05, 0.11, tn=0.3)
    elif kind == 'missed':
        icon(s, 'handset', cx, cy, z, burg, a); s.line([(cx - 0.4 * z, cy + 0.38 * z), (cx + 0.4 * z, cy - 0.38 * z)], 2.2, 0.95, True)
    elif kind == 'share':
        L([(-0.35, 0.3), (-0.35, 0.0), (-0.2, -0.12), (0.2, -0.12)], 1.8); L([(0.02, -0.32), (0.26, -0.12), (0.02, 0.08)], 1.8)
    elif kind == 'bubble':
        s.bubble(cx - 0.4 * z, cy - 0.3 * z, 0.8 * z, 0.5 * z, 'L', lines=1)
    elif kind == 'addfriend':
        C(-0.1, -0.15, 0.18); tt = np.linspace(math.pi, 2 * math.pi, 10); L(np.c_[-0.1 + 0.3 * np.cos(tt), 0.36 + 0.3 * np.sin(tt)].tolist())
        L([(0.3, -0.25), (0.3, 0.05)], 1.8); L([(0.15, -0.1), (0.45, -0.1)], 1.8)
    elif kind == 'cake':
        RR(-0.34, 0.0, 0.68, 0.32, 0.07, tn=0.12); RR(-0.26, -0.2, 0.52, 0.22, 0.07, tn=0.06)
        for k in (-0.14, 0.0, 0.14):
            L([(k, -0.2), (k, -0.34)], 1.2); C(k, -0.39 + 0.012 * math.sin(t * 9 + k * 30), 0.035, b=True, fb=0.9)
    elif kind == 'mappin':
        tt = np.linspace(-0.25 * math.pi, 1.25 * math.pi, 16)
        L(np.vstack([[(0, 0.42)], np.c_[0.24 * np.cos(tt), -0.12 - 0.24 * np.sin(tt)][::-1], [(0, 0.42)]]).tolist(), 1.6); C(0, -0.12, 0.08)
    elif kind == 'sun':
        C(0, 0, 0.18)
        for k in range(8):
            an = k * math.pi / 4; L([(0.26 * math.cos(an), 0.26 * math.sin(an)), (0.4 * math.cos(an), 0.4 * math.sin(an))], 1.4)
    elif kind == 'clock':
        C(0, 0, 0.38); L([(0, 0), (0, -0.24)], 1.6); L([(0, 0), (0.16, 0.06)], 1.6)
    elif kind == 'house':
        L([(-0.36, 0.0), (0.0, -0.36), (0.36, 0.0)], 1.8); RR(-0.27, -0.02, 0.54, 0.4, 0.05); RR(-0.07, 0.14, 0.14, 0.24, 0.03)
    elif kind == 'plane':
        L([(-0.4, 0.05), (0.3, -0.1), (0.42, -0.02), (0.3, 0.06), (-0.4, 0.05)], 1.5); L([(0.0, -0.03), (-0.2, -0.3), (-0.08, -0.3), (0.16, -0.06)], 1.3); L([(-0.02, 0.05), (-0.2, 0.3), (-0.08, 0.3), (0.14, 0.04)], 1.3)
    elif kind == 'skyline':
        for (x, w, h) in ((-0.4, 0.16, 0.4), (-0.2, 0.14, 0.62), (-0.03, 0.2, 0.34), (0.2, 0.12, 0.5)): RR(x, 0.36 - h, w, h, 0.03, tn=0.08)
        L([(-0.13, -0.26), (-0.13, -0.42)], 1.2)
    elif kind == 'palm':
        L([(0.0, 0.4), (0.03, 0.1), (-0.02, -0.15)], 2.0)
        for an in (-2.6, -2.0, -1.2, -0.5, 0.2):
            tt = np.linspace(0, 1, 6); L(np.c_[-0.02 + 0.36 * tt * math.cos(an), -0.15 + 0.36 * tt * math.sin(an) + 0.2 * tt * tt].tolist(), 1.4)
    elif kind == 'ricecooker':
        RR(-0.34, -0.12, 0.68, 0.5, 0.14, tn=0.06); tt = np.linspace(math.pi, 2 * math.pi, 10)
        L(np.c_[0.34 * np.cos(tt), -0.12 + 0.16 * np.sin(tt)].tolist(), 1.6); C(0, -0.31, 0.04); RR(-0.1, 0.08, 0.2, 0.12, 0.04); C(0.2, 0.14, 0.03)
    elif kind == 'towtruck':
        RR(-0.42, -0.02, 0.5, 0.18, 0.04, tn=0.08); RR(0.08, -0.16, 0.3, 0.32, 0.07, tn=0.08); L([(-0.4, -0.02), (-0.1, -0.3), (-0.02, -0.3)], 1.8)
        L([(-0.1, -0.3), (-0.1, -0.12)], 1.0); C(-0.24, 0.2, 0.09, tn=0.3); C(0.22, 0.2, 0.09, tn=0.3)
    elif kind == 'play':
        L([(-0.15, -0.22), (0.24, 0.0), (-0.15, 0.22)], 1.8, close=True)
    elif kind == 'video':
        RR(-0.36, -0.2, 0.5, 0.4, 0.08); L([(0.14, -0.06), (0.36, -0.18), (0.36, 0.18), (0.14, 0.06)], 1.4)
    elif kind == 'mic':
        RR(-0.1, -0.36, 0.2, 0.42, 0.1); tt = np.linspace(0, math.pi, 10); L(np.c_[0.2 * np.cos(tt), 0.0 + 0.2 * np.sin(tt)].tolist()); L([(0, 0.2), (0, 0.36)])
    elif kind == 'speaker':
        L([(-0.3, -0.1), (-0.14, -0.1), (0.04, -0.26), (0.04, 0.26), (-0.14, 0.1), (-0.3, 0.1)], 1.5, close=True)
        tt = np.linspace(-0.9, 0.9, 8); L(np.c_[0.12 + 0.14 * np.cos(tt), 0.2 * np.sin(tt)].tolist(), 1.2)
    elif kind == 'person':
        C(0, -0.18, 0.15, tn=0.2); tt = np.linspace(math.pi, 2 * math.pi, 10); L(np.c_[0.3 * np.cos(tt), 0.36 + 0.3 * np.sin(tt)].tolist())
    elif kind == 'crowd':
        for (x, y, k) in ((-0.26, 0.04, 0.8), (0.26, 0.04, 0.8), (0.0, 0.0, 1.0)):
            C(x, y - 0.18 * k, 0.13 * k, tn=0.2); tt = np.linspace(math.pi, 2 * math.pi, 9); L(np.c_[x + 0.24 * k * np.cos(tt), y + 0.32 * k + 0.26 * k * np.sin(tt)].tolist())
    elif kind == 'wallet':
        RR(-0.38, -0.24, 0.76, 0.5, 0.1); RR(0.12, -0.08, 0.3, 0.2, 0.08); C(0.24, 0.02, 0.035)
    elif kind == 'cheque':
        RR(-0.42, -0.2, 0.84, 0.4, 0.05); L([(-0.32, -0.04), (0.1, -0.04)], 1.1); L([(-0.32, 0.08), (0.0, 0.08)], 1.1); RR(0.18, -0.12, 0.18, 0.1, 0.03)
    elif kind == 'scoreboard':
        RR(-0.4, -0.3, 0.8, 0.46, 0.06); L([(0, -0.3), (0, 0.16)], 1.2); L([(-0.26, 0.16), (-0.26, 0.38)], 1.4); L([(0.26, 0.16), (0.26, 0.38)], 1.4)
        for k in range(3): L([(-0.3 + k * 0.07, -0.18), (-0.3 + k * 0.07, 0.04)], 1.1)
        L([(0.14, -0.18), (0.14, 0.04)], 1.1)
    elif kind == 'envelope':
        RR(-0.4, -0.26, 0.8, 0.52, 0.06); L([(-0.38, -0.22), (0.0, 0.06), (0.38, -0.22)], 1.3)
    elif kind == 'signature':
        tt = np.linspace(0, 1, 40); L(np.c_[-0.4 + 0.8 * tt, 0.02 + 0.16 * np.sin(tt * 19) * (1 - tt) - 0.05 * np.sin(tt * 5)].tolist(), 1.4); L([(-0.42, 0.26), (0.42, 0.26)], 1.0, 0.5)
    elif kind == 'bank':
        L([(-0.42, -0.14), (0.0, -0.4), (0.42, -0.14)], 1.8, close=True); RR(-0.42, 0.28, 0.84, 0.1, 0.03)
        for k in (-0.26, 0.0, 0.26): RR(k - 0.06, -0.1, 0.12, 0.36, 0.04)
    elif kind == 'star':
        pts = [(0.4 * (0.45 if k % 2 else 1) * math.sin(k * math.pi / 5), -0.4 * (0.45 if k % 2 else 1) * math.cos(k * math.pi / 5)) for k in range(10)]
        L(pts, 1.5, close=True)
    elif kind == 'check':
        L([(-0.3, 0.0), (-0.08, 0.25), (0.35, -0.3)], 2.4)
    elif kind == 'x':
        L([(-0.28, -0.28), (0.28, 0.28)], 2.4); L([(0.28, -0.28), (-0.28, 0.28)], 2.4)
    elif kind == 'signal':
        for k in range(4): RR(-0.3 + k * 0.17, 0.2 - 0.14 * (k + 1), 0.11, 0.14 * (k + 1), 0.03, tn=0.3)
    elif kind == 'alarm':
        C(0, 0.04, 0.3); C(-0.26, -0.3, 0.1); C(0.26, -0.3, 0.1); L([(0, 0.04), (0, -0.14)]); L([(0, 0.04), (0.13, 0.08)])
    elif kind == 'cross':
        RR(-0.12, -0.36, 0.24, 0.72, 0.05); RR(-0.36, -0.12, 0.72, 0.24, 0.05)
    elif kind == 'fridge':
        RR(-0.22, -0.4, 0.44, 0.8, 0.07); L([(-0.22, -0.1), (0.22, -0.1)], 1.2); L([(-0.13, -0.3), (-0.13, -0.18)], 1.6); L([(-0.13, 0.0), (-0.13, 0.2)], 1.6)
    elif kind == 'suitcase':
        RR(-0.34, -0.2, 0.68, 0.52, 0.09); L([(-0.12, -0.2), (-0.12, -0.36), (0.12, -0.36), (0.12, -0.2)], 1.6)
    elif kind == 'bowl':
        tt = np.linspace(0, math.pi, 14); L(np.vstack([np.c_[0.38 * np.cos(tt), -0.02 + 0.34 * np.sin(tt)], [(0.38, -0.02)]]).tolist(), 1.6); C(0, -0.02, 0.38, ry=0.07)
    elif kind == 'car':
        RR(-0.42, -0.04, 0.84, 0.24, 0.09); L([(-0.26, -0.04), (-0.16, -0.26), (0.18, -0.26), (0.3, -0.04)], 1.5); C(-0.24, 0.2, 0.09, tn=0.3); C(0.24, 0.2, 0.09, tn=0.3)
    elif kind == 'briefcase':
        RR(-0.36, -0.14, 0.72, 0.46, 0.08); L([(-0.12, -0.14), (-0.12, -0.28), (0.12, -0.28), (0.12, -0.14)], 1.5); L([(-0.36, 0.06), (0.36, 0.06)], 1.0)
    elif kind == 'pram':
        tt = np.linspace(0, math.pi, 12); L(np.vstack([np.c_[0.3 * np.cos(tt), 0.0 + 0.26 * np.sin(tt)], [(0.3, 0.0)]]).tolist(), 1.6)
        L([(-0.3, 0.0), (-0.44, -0.3)], 1.6); C(-0.18, 0.34, 0.08); C(0.18, 0.34, 0.08)
    elif kind == 'textbubble':
        s.bubble(cx - 0.4 * z, cy - 0.28 * z, 0.8 * z, 0.46 * z, 'R', lines=1)

# ====================================================================== ready-made screens (phone: 100 wide)
def status_bar(s, y=0.0, dark=False, battery=0.8, low=False):
    """time scribble left, signal + battery right - always on"""
    if not s.ok: return
    s.text(9, y + 6.2, 13, 1, 3.6, a=0.7, weight=1.4, ragged=False)
    if s.fine(3):
        icon(s, 'signal', s.w - 27, y + 6.4, 7.5, a=0.7)
        icon(s, 'battery', s.w - 13.5, y + 6.0, 11.0, a=0.75, burg=low, t=battery if low else 0.0)
        if not low: s.rrect(s.w - 17.6, y + 4.4, 7.0 * battery, 3.3, 0.8, tone=0.45, stroke=0)

def home_bar(s):
    """the home bar at the bottom - always on"""
    if not s.ok: return
    s.pill(s.w / 2 - 17, s.h - 5.2, 34, 1.9, tone=0.5, stroke=0.9, a=0.7)

def contact_list(s, scroll=0.0, n=None, top=14.0, row=21.0, highlight=None, blur=0.0, kinds=None, grey=None):
    """a contact list: a search pill, then rows - circular avatar, a name scribble, a thinner second line, thin
    separators. scroll (in rows) slides it up; blur 0..1 streaks the rows (fast flick). grey: a function row -> 0..1,
    that row greyed out (v12.2: avatar and name fade to a pale grey, an 'away' dot on the avatar)."""
    if not s.ok: return
    s.pill(7, top, s.w - 14, 9, tone=0.07, stroke=1.1, a=0.6); s.circle(13, top + 4.5, 2.1, stroke=1.0, a=0.6)
    y0 = top + 13; n = n or int((s.h - y0) / row) + 2
    k0 = int(math.floor(scroll))
    for k in range(k0, k0 + n):
        y = y0 + (k - scroll) * row
        if y > s.h or y + row < top + 10: continue
        if y < top + 11: continue
        hl = highlight == k
        if hl: s.rrect(4, y + 1, s.w - 8, row - 2, 5, tone=0.05, stroke=1.6, burg=True)
        if blur > 0.3:
            s.line([(8, y + row * 0.5), (s.w - 10, y + row * 0.5)], 3.0, 0.25 + 0.2 * blur); s.line([(8, y + row * 0.3), (22, y + row * 0.7)], 5.0, 0.2); continue
        gk = float(grey(k)) if grey is not None else 0.0; fa = 1.0 - 0.72 * gk
        s.avatar(16, y + row * 0.5, row * 0.34, kind=(kinds or {}).get(k, 'person'), tone=(0.06 + 0.05 * ((k * 7) % 3)) * fa, a=0.8 * fa)
        if gk > 0.5: s.circle(16 + row * 0.25, y + row * 0.5 + row * 0.25, row * 0.09, tone=0.35, stroke=0.9, a=0.6)
        s.text(30, y + row * 0.36, 32 + ((k * 13) % 18), 1, 4.4, a=0.8 * fa, weight=1.5, seed=k, ragged=False)
        s.text(30, y + row * 0.66, 22 + ((k * 5) % 22), 1, 3.4, a=0.45 * fa, weight=1.0, seed=k + 50, ragged=False)
        s.line([(30, y + row), (s.w - 6, y + row)], 0.8, 0.3)

def profile_card(s, top=16.0, photo='person', name=True, empty_box=True, liked=0.0, circle_box=0.0, t=0.0, heart_right=False):
    """a profile card: a big circular photo, a name scribble and beside it an empty rounded box (the surname the man
    does not know), then a heart button and a share arrow. liked 0..1 pops the heart; circle_box 0..1 scribbles a
    burgundy circle round the empty box."""
    if not s.ok: return
    cw = s.w - 12
    s.rrect(6, top, cw, 150, 9, tone=0.03, stroke=1.5)
    cx = s.w / 2; r = 27
    s.avatar(cx, top + 36, r, kind=photo, tone=0.08)
    if photo != 'person' and s.fine(4): icon(s, 'cake', cx + r * 0.52, top + 36 + r * 0.42, r * 0.7, t=t)
    yb = top + 78
    if name: s.text(14, yb + 6.5, 32, 1, 6.0, a=0.85, weight=1.8, ragged=False)
    box = (52, yb, 36, 12)
    if empty_box: s.rrect(*box, 3.2, stroke=1.4, a=0.75)
    if circle_box > 0:
        tt = np.linspace(-0.3, -0.3 + 2 * math.pi * 1.08 * circle_box, max(4, int(40 * circle_box)))
        s.line(np.c_[box[0] + box[2] / 2 + (box[2] * 0.66) * np.cos(tt), box[1] + box[3] / 2 + (box[3] * 0.95) * np.sin(tt) * (1 + 0.03 * np.sin(3 * tt))], 2.6, 0.95, True)
    s.text(14, yb + 24, cw - 22, 2, 5.2, a=0.45, weight=1.0)
    hy = top + 128
    hx, sx_ = (s.w - 26, 26) if heart_right else (26, s.w - 26)      # heart_right: the heart under the right thumb
    s.circle(hx, hy, 9.5, stroke=1.3, a=0.7); pop = 1.0 + 0.45 * math.sin(min(liked, 1.0) * math.pi) if liked else 1.0
    icon(s, 'heart', hx, hy, 11.5 * pop, burg=liked > 0, tone=0.0 if not liked else 0.0)
    if liked > 0: s.fill(icon(s, 'heart', hx, hy, 11.5 * pop, burg=True), burg=0.9)
    s.circle(cx, hy, 9.5, stroke=1.3, a=0.7); icon(s, 'bubble', cx, hy + 0.5, 11)
    s.circle(sx_, hy, 9.5, stroke=1.3, a=0.7); icon(s, 'share', sx_, hy, 11)
    return dict(box=(box[0] + box[2] / 2, box[1] + box[3] / 2), heart=(hx, hy), share=(sx_, hy))

def thread(s, msgs=(('L', 2), ('R', 1), ('L', 1), ('R', 3)), top=24.0, typing=False, header=True, input_bar=True, scroll=0.0, reveal=None):
    """a message thread: header with a small avatar, pill bubbles with tails (theirs left / light, mine right / grey),
    an input pill at the bottom. msgs = [(side, lines) or (side, lines, 'burg')]; reveal = how many are shown."""
    if not s.ok: return
    if header:
        s.avatar(s.w / 2, 17, 6.5, tone=0.08); s.line([(4, 27), (s.w - 4, 27)], 0.8, 0.3); top = max(top, 32)
    y = top - scroll; out = []
    for i, m in enumerate(msgs):
        side, ln = m[0], m[1]; burg = len(m) > 2 and m[2] == 'burg'
        h = 5.0 + ln * 5.0; w = min(s.w * 0.68, 26 + ln * 14 + (i * 11) % 14)
        x = 8 if side == 'L' else s.w - 8 - w
        if (reveal is None or i < reveal) and y + h > top - 2 and y + h < s.h - 22: s.bubble(x, y, w, h, side, lines=ln, burg=burg)
        out.append((x + w / 2, y + h / 2)); y += h + 6.5
    if typing and y < s.h - 26:
        s.pill(8, y, 24, 10, tone=0.04, stroke=1.2)
        for k in range(3): s.circle(15 + k * 5, y + 5, 1.3, tone=0.5, stroke=0.8)
    if input_bar:
        s.pill(7, s.h - 21, s.w - 30, 11, stroke=1.2, a=0.65); s.circle(s.w - 13, s.h - 15.5, 5.5, tone=0.25, stroke=1.2)
    return out

def notification(s, y=20.0, lines=2, kind='bubble', burg=False, n=1):
    """notification cards: rounded, an app icon in a small rounded square, two lines of scribble"""
    if not s.ok: return
    for k in range(n):
        yy = y + k * 27
        s.rrect(6, yy, s.w - 12, 23, 6, tone=0.05, stroke=1.4, burg=burg and k == 0)
        s.rrect(11, yy + 5, 12, 12, 3.2, tone=0.16, stroke=1.0); icon(s, kind, 17, yy + 11, 9)
        s.text(28, yy + 8.5, s.w - 44, 1, 4.2, a=0.8, weight=1.4, seed=k, ragged=False); s.text(28, yy + 15.5, s.w - 52, 1, 3.4, a=0.45, weight=1.0, seed=k + 9)

def call_screen(s, state='calling', photo='person', t=0.0, name=True):
    """a call screen: a big circular contact photo with pulsing rings, a name scribble, round buttons.
    state: 'calling' (one burgundy hang-up button), 'incoming' (decline + accept), 'active' (mute, keypad, speaker
    round buttons + hang-up), 'ended'."""
    if not s.ok: return
    cx = s.w / 2; cy = s.h * 0.30; r = 24
    if state in ('calling', 'incoming'):
        for k in range(2):
            ph = (t * 0.9 + k * 0.5) % 1.0
            s.circle(cx, cy, r + 4 + 16 * ph, stroke=1.1, a=0.45 * (1 - ph))
    s.avatar(cx, cy, r, kind=photo, tone=0.08)
    if name: s.text(cx - 20, cy + r + 13, 40, 1, 6.0, a=0.85, weight=1.8, ragged=False)
    s.text(cx - 11, cy + r + 23, 22, 1, 3.6, a=0.45, weight=1.0, ragged=False)
    by = s.h - 42
    if state == 'incoming':
        s.circle(cx - 24, by, 11, stroke=1.6, burg=True, fill_burg=0.85); s.circle(cx + 24, by, 11, tone=0.12, stroke=1.6)
        icon(s, 'handset', cx + 24, by, 14)
    else:
        if state == 'active':
            for k, kind in enumerate(('mic', 'video', 'speaker')):
                s.circle(cx - 28 + 28 * k, by - 30, 9, tone=0.06, stroke=1.3); icon(s, kind, cx - 28 + 28 * k, by - 30, 10)
        s.circle(cx, by, 12, stroke=1.6, burg=True, fill_burg=0.0 if state == 'ended' else 0.85)
    return dict(photo=(cx, cy), hangup=(cx, by))

def feed_post(s, top=14.0, liked=0.0, picture='crowd', t=0.0, draw_pic=None):
    """a feed post: a rounded card with a small avatar + name, a picture with rounded corners, then heart, comment
    and share. picture = an icon name, or draw_pic(s, x, y, w, h) draws your own picture into the frame."""
    if not s.ok: return
    cw = s.w - 10
    s.rrect(5, top, cw, 132, 8, tone=0.03, stroke=1.5)
    s.avatar(15, top + 11, 5.5, tone=0.08); s.text(24, top + 11, 30, 1, 4.2, a=0.8, weight=1.4, ragged=False)
    px, py, pw, ph = 9, top + 20, cw - 8, 82
    s.rrect(px, py, pw, ph, 6, tone=0.10, stroke=1.4)
    if draw_pic: draw_pic(s, px, py, pw, ph)
    elif picture: icon(s, picture, px + pw / 2, py + ph / 2, 52, a=0.85)
    hy = top + 115; pop = 1.0 + 0.45 * math.sin(min(liked, 1.0) * math.pi) if liked else 1.0
    hp = icon(s, 'heart', 17, hy, 12 * pop, burg=liked > 0)
    if liked > 0: s.fill(hp, burg=0.9)
    icon(s, 'bubble', 34, hy + 0.5, 11); icon(s, 'share', 50, hy, 11)
    s.text(11, top + 127, cw - 30, 1, 3.6, a=0.45, weight=1.0)
    return dict(heart=(17, hy), share=(50, hy), pic=(px + pw / 2, py + ph / 2))

def keyboard(s, top=None, press=None):
    """the on-screen keyboard: rows of rounded keys, a wide space pill. press = (row, col) drawn darker."""
    if not s.ok: return
    kh = 11.0; top = s.h - 4 * (kh + 2.2) - 12 if top is None else top
    s.rrect(0, top - 3, s.w, s.h - top + 3, 0.5, tone=0.08, stroke=0); s.line([(0, top - 3), (s.w, top - 3)], 0.9, 0.4)
    for r_, n in enumerate((10, 9, 7)):
        kw = (s.w - 6) / 10.0; x0 = (s.w - n * kw) / 2
        for c_ in range(n):
            s.rrect(x0 + c_ * kw + 0.9, top + r_ * (kh + 2.2), kw - 1.8, kh, 2.0, tone=0.30 if press == (r_, c_) else 0.0, stroke=1.0, a=0.6)
    y = top + 3 * (kh + 2.2)
    s.rrect(4, y, 16, kh, 2.2, tone=0.14, stroke=1.0, a=0.6); s.pill(23, y, s.w - 50, kh, stroke=1.0, a=0.6); s.rrect(s.w - 24, y, 20, kh, 2.2, tone=0.22, stroke=1.0, a=0.6)
    return top

def video_grid(s, n=6, t=0.0, cols=None, nod=1.0, me=None):
    """a video call: rounded tiles, each with a faceless head and shoulders that nods now and then"""
    if not s.ok: return
    cols = cols or (3 if s.w > s.h else 2); rows = int(math.ceil(n / cols))
    gw = (s.w - 8) / cols; gh = (s.h - 22) / rows
    for k in range(n):
        x = 4 + (k % cols) * gw + 1.5; y = 5 + (k // cols) * gh + 1.5; w = gw - 3; h = gh - 3
        s.rrect(x, y, w, h, min(w, h) * 0.12, tone=0.07 + 0.04 * (k % 3), stroke=1.4, burg=me == k)
        nd = nod * 0.05 * h * max(0.0, math.sin(t * 5.0 + k * 1.7)) * (1.0 if math.sin(t * 0.9 + k * 2.3) > 0.2 else 0.0)
        hr = min(w, h) * 0.17; cx = x + w / 2; cy = y + h * 0.42 + nd
        s.circle(cx, cy, hr, tone=0.28, stroke=1.2)
        tt = np.linspace(math.pi, 2 * math.pi, 12); sh = np.c_[cx + hr * 2.0 * np.cos(tt), y + h - 1.0 + hr * 1.7 * np.sin(tt)]
        s.fill(np.vstack([sh, [(cx + hr * 2.0, y + h - 0.6), (cx - hr * 2.0, y + h - 0.6)]]), tone=0.22); s.line(sh, 1.2, 0.7)
        if s.fine(2): s.pill(x + 2, y + h - 5, w * 0.3, 3, tone=0.4, stroke=0)
    cy = s.h - 8.5
    for k, kind in enumerate(('mic', 'video', 'x')):
        s.circle(s.w / 2 - 14 + 14 * k, cy, 5.2, tone=0.06, stroke=1.1, burg=kind == 'x', fill_burg=0.8 if kind == 'x' else 0.0)
        if kind != 'x': icon(s, kind, s.w / 2 - 14 + 14 * k, cy, 6)

def battery_screen(s, level=0.09, circle=0.0, flick=1.0):
    """a big rounded battery icon with one thin burgundy bar (low battery); circle 0..1 scribbles a ring round it"""
    if not s.ok: return
    cx, cy = s.w / 2, s.h * 0.42; bw, bh = 56.0, 28.0
    s.rrect(cx - bw / 2, cy - bh / 2, bw, bh, 6.5, stroke=2.2); s.rrect(cx + bw / 2 + 1, cy - 5, 4.5, 10, 2, tone=0.3, stroke=1.4)
    if flick > 0: s.rrect(cx - bw / 2 + 4, cy - bh / 2 + 4, max(4.0, (bw - 8) * level * 1.6), bh - 8, 2.4, stroke=0, burg=True, fill_burg=0.95 * flick)
    if circle > 0:
        tt = np.linspace(-0.5, -0.5 + 2 * math.pi * 1.08 * circle, max(4, int(46 * circle)))
        s.line(np.c_[cx + 2 + 43 * np.cos(tt) * (1 + 0.03 * np.sin(2 * tt)), cy + 27 * np.sin(tt)], 2.8, 0.95, True)
    s.text(cx - 14, cy + bh / 2 + 14, 28, 1, 4.6, a=0.6, weight=1.3, ragged=False)

def lock_screen(s, n=0, t=0.0):
    """the lock screen: a big time scribble, then n notification cards"""
    if not s.ok: return
    s.text(s.w / 2 - 19, 44, 38, 1, 13.0, a=0.85, weight=2.6, ragged=False); s.text(s.w / 2 - 14, 58, 28, 1, 4.0, a=0.5, weight=1.1, ragged=False)
    if n: notification(s, y=74, n=n)

def tv_picture(s, kind='presenter', t=0.0, draw=None):
    """what a TV shows (units: 100 wide): a faceless presenter behind a desk with a rounded picture-in-picture box,
    or your own draw(s). Always with a rounded ticker bar."""
    if not s.ok: return
    if draw: draw(s)
    elif kind == 'presenter':
        cx = s.w * 0.36; by = s.h * 0.86
        s.rrect(s.w * 0.08, by - s.h * 0.20, s.w * 0.56, s.h * 0.2, 2.5, tone=0.22, stroke=1.5)
        hr = s.h * 0.10; hy = s.h * 0.30 + 0.5 * math.sin(t * 2.2)
        s.circle(cx, hy, hr, tone=0.10, stroke=1.5)
        tt = np.linspace(math.pi, 2 * math.pi, 14); sh = np.c_[cx + hr * 2.1 * np.cos(tt), by - s.h * 0.2 + hr * 2.1 * np.sin(tt)]
        s.fill(np.vstack([sh, [(cx + hr * 2.1, by - s.h * 0.2), (cx - hr * 2.1, by - s.h * 0.2)]]), tone=0.14); s.line(sh, 1.5, 0.8)
        s.rrect(s.w * 0.66, s.h * 0.12, s.w * 0.27, s.h * 0.4, 3.0, tone=0.05, stroke=1.5)
    if not draw or kind:
        s.pill(s.w * 0.05, s.h * 0.90, s.w * 0.9, s.h * 0.065, tone=0.3, stroke=1.0)
