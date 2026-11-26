"""progress.py - the points counter (v8.1).

At each new point, top-left (screen view):
  1. the number box DROPS in from above and SLAMS down (squash, little screen shake, bits fly)
  2. the big progress bar slides out of the box
  3. a blade SLASHES down through the new section of the bar - it splits for a moment and lands filled red
  4. the box disappears, the bar shrinks into a small strip that rests in the corner while the point plays out
Look: the narrator's flat full colour (cream, red, burgundy outline), a little rough (gfx.ROUGH): wobbly hand-cut
edges that shift slightly on twos, a faint second pencil pass, light grain inside. Number in Patrick Hand.

plan.json:
  "progress": {"total": 7, "points": [t1, t2, ...],          // the moment each point starts (the number is called)
               "hide": [[t0, t1], ...],                       // extra stretches with no strip (hook, outro, ...)
               "end": 312.4}                                  // after the last point: the strip flashes full and leaves
Rules it follows by itself: hidden before the first point and while the narrator is in a full-screen close-up
('alone...' segments); the narrator is always drawn on top of it; sound.py adds whoosh, slam, blade shing, fill thud.
"""
import math
import numpy as np, skia
import gfx
from gfx import ease, eback, ein, eout, CREAM, RED, LINE
import skia as _sk
BLUE_TB = _sk.Color(46, 122, 255)          # v11.1: box and bar in the Truth Butcher signature blue (was cream)
NUM_C = _sk.Color(252, 250, 244)            # the number in white on the blue box

FADE = 0.25
# timeline of one point (seconds after the number is called)
T_DROP, T_SLIDE, T_SLASH, T_SLASH_LEN, T_FILL, T_HOLD, T_GONE, T_SHRINK = 0.12, 0.26, 0.70, 0.12, 0.76, 2.45, 2.75, 3.15
SOUND = [(0.00, 'whoosh_fast', 0.45, 1.2), (T_DROP, 'punch', 0.55, 1.0), (T_DROP + 0.01, 'thud', 0.45, 1.0),
         (T_SLIDE + 0.02, 'whoosh_soft', 0.30, 1.3), (T_SLASH, 'knife_sharpen', 0.55, 1.35), (T_FILL, 'chop', 0.45, 1.15)]       # (t, sound, gain, rate)


def bar(c, x, y, w, h, total, filled, alpha, u, seed, glow=0.0, ow=5.0, flash=0.0):
    """the segmented bar: `filled` may be fractional (the newest section fills as it lands)"""
    path = gfx.rrect(x, y, w, h, h / 2)
    gfx.rough_shape(c, path, BLUE_TB, ow, u, seed, alpha, 0.0)
    seg = w / total
    c.save(); c.clipPath(path, doAntiAlias=True)
    fillp = skia.Path(); fillp.addRect(skia.Rect.MakeLTRB(x, y, x + seg * filled, y + h))
    c.drawPath(fillp, gfx.paint(RED, alpha))
    gfx.grain(c, fillp, u, alpha, 11, dark=True)
    if glow > 0 and filled >= 1:
        kk = math.floor(filled + 1e-6) - 1
        c.drawRect(skia.Rect.MakeLTRB(x + seg * kk, y, x + seg * (kk + 1), y + h), gfx.paint(skia.Color(255, 120, 110), alpha * glow * 0.7))
    if flash > 0: c.drawRect(skia.Rect.MakeLTRB(x, y, x + w, y + h), gfx.paint(skia.Color(255, 245, 230), alpha * flash * 0.7))
    c.restore()
    fx = gfx._fx(u, seed + 3, 0.6)
    for i in range(1, total): c.drawLine(x + seg * i, y + 1, x + seg * i, y + h - 1, gfx.paint(LINE, alpha, max(1.5, ow * 0.6), fx))
    c.drawPath(path, gfx.paint(LINE, alpha, ow, gfx._fx(u, seed)))


class Progress:
    def __init__(self, plan, W, H, narr=None):
        self.P = plan.get('progress') or {}
        self.W, self.H, self.u = W, H, W / 1920.0
        self.narr = narr
        self.points = sorted(self.P.get('points', []))
        self.total = int(self.P.get('total', len(self.points)))
        self.hide = [tuple(h) for h in self.P.get('hide', [])]
        if self.narr is not None:                                  # narrator close-ups: no strip
            for s in (getattr(self.narr, 'D', None) or {}).get('segments', []):
                if str(s.get('shot', '')).startswith('alone'): self.hide.append((s['t0'], s['t1']))
        if plan.get('outro_title'):                                # the counter is gone before the outro title arrives
            import title as _TI
            tt = _TI.times(plan['outro_title'])[0]
            self.P = dict(self.P); self.P.setdefault('end', tt - 1.0)
        if self.points:
            nxt = [h[0] for h in self.hide if h[0] > self.points[-1] + T_SHRINK]
            dur = float(plan.get('duration', 1e9))
            self.end = self.P.get('end', (min(nxt) - 1.2) if nxt else min(self.points[-1] + 8.0, dur - 1.6))

    def active(self):
        return bool(self.points) and self.total > 0

    def rest_rect(self):
        u = self.u; return 54 * u, 46 * u, 218 * u, 24 * u

    def _vis(self, t, k):
        if not self.points or t < self.points[0] or t > self.end + 0.9: return 0.0
        if k is not None and k < T_SHRINK: return 1.0                # the slam itself is never hidden
        v = 1.0
        for a, b in self.hide:
            if a - FADE < t < b + FADE:
                v = min(v, 1.0 - min(ease((t - (a - FADE)) / FADE), ease(((b + FADE) - t) / FADE)))
        return v

    def shake(self, t):
        """(dx, dy) screen shake for the slam (the editor shakes the whole picture under the narrator)"""
        for p in self.points:
            k = t - p - T_DROP
            if 0 <= k < 0.22:
                a = 9 * self.u * (1 - k / 0.22)
                return a * math.sin(k * 95), a * 0.7 * math.cos(k * 71)
        return 0.0, 0.0

    def draw(self, img, t, f):
        """img: float BGR 0..255 -> same with the counter on top (the narrator is drawn after it)"""
        if not self.active(): return img
        i = max([k for k, p in enumerate(self.points) if p <= t], default=-1)
        if i < 0: return img
        k = t - self.points[i]; n = i + 1
        vis = self._vis(t, k)
        if vis <= 0.003: return img
        W, H, u = self.W, self.H, self.u
        seed = f // 2                                            # roughness shifts on twos
        rx, ry, rw, rh = self.rest_rect()
        bs = 150 * u; bx, by = 50 * u, 40 * u                   # number box
        BW, BH = 560 * u, 44 * u
        bgx = bx + bs - 28 * u; bgy = by + bs / 2 - BH / 2
        if k >= T_SHRINK + 0.02:
            # ---------------- resting strip
            buf, s = gfx.layer(W, H); c = s.getCanvas()
            a = vis * 0.85; fl = 0.0
            if t > self.end:
                e = t - self.end; fl = max(0.0, 1 - abs(e - 0.15) / 0.25); a *= 1 - ease((e - 0.4) / 0.5)
            if a > 0.01: bar(c, rx, ry, rw, rh, self.total, n, a, u, seed, ow=3.5 * u, flash=fl)
            return gfx.over(img, buf)
        # ---------------- the bar (behind the box)
        bbuf, bs_ = gfx.layer(W, H); c = bs_.getCanvas()
        slide = eout((k - T_SLIDE) / 0.38)
        fillk = ease((k - T_FILL) / 0.12); filled = i + fillk
        pop = math.sin(min(1.0, max(0.0, (k - T_FILL) / 0.22)) * math.pi) * 0.12 if k > T_FILL else 0.0
        sh = ease((k - T_GONE) / (T_SHRINK - T_GONE))
        x = bgx * (1 - sh) + rx * sh; y = bgy * (1 - sh) + ry * sh
        w = BW * slide * (1 - sh) + rw * sh; h0 = BH * (1 - sh) + rh * sh; h = h0 * (1 + pop); y -= (h - h0) / 2
        if w > 4 * u:
            c.save(); c.clipRect(skia.Rect.MakeLTRB(bgx if sh <= 0 else -1e5, 0, W, H))
            bar(c, x, y, w, h, self.total, filled, vis, u, seed, glow=(max(0.0, 1 - abs(k - T_FILL - 0.2) / 0.5) if k >= T_FILL else 0.0), ow=5 * u * (1 - sh) + 3.5 * u * sh)
            c.restore()
        seg = BW / self.total; scx = bgx + seg * (i + 0.5); bcy = bgy + BH / 2
        kk = k - (T_SLASH + T_SLASH_LEN * 0.5)
        if 0 < kk < 0.28 and sh <= 0:                            # the bar splits where the blade went through
            gap = 9 * u * math.sin(min(1.0, kk / 0.28) * math.pi) ** 0.7
            bbuf = gfx.split(bbuf, (scx, bcy), (0.22, 1.0), gap, shift=(3 * u, -3 * u))
        img = gfx.over(img, bbuf)
        # ---------------- the box: drop, slam
        if k < T_GONE:
            xbuf, xs = gfx.layer(W, H); c = xs.getCanvas()
            drop = 1 - ein(k / T_DROP) if k < T_DROP else 0.0
            yoff = -(by + bs + 60 * u) * drop
            if k < T_DROP: sx, sy = 0.92, 1.18                   # falling: stretched
            else:
                q = (k - T_DROP) / 0.25; sq = math.sin(min(1.0, q) * math.pi) * math.exp(-2.5 * q) if q < 1 else 0.0
                sx, sy = 1 + 0.16 * sq, 1 - 0.16 * sq            # landed: squash and settle
            gone = 1 - ease((k - T_HOLD) / (T_GONE - T_HOLD))
            cxm, cym = bx + bs / 2, by + bs
            c.save(); c.translate(cxm, cym + yoff); c.rotate(-4 * gone); c.scale(sx * gone, sy * gone); c.translate(-cxm, -cym)
            gfx.rough_shape(c, gfx.rrect(bx, by, bs, bs, 20 * u), BLUE_TB, 7 * u, u, seed, vis, 1.0)
            gfx.rough_text(c, '#%d' % n, bx + bs / 2, by + bs / 2 + 40 * u, gfx.font(118 * u), NUM_C, u, seed, vis)
            c.restore()
            img = gfx.over(img, xbuf)
        # ---------------- effects on top: slam bits, the slash streak
        fbuf, fs = gfx.layer(W, H); c = fs.getCanvas()
        if T_DROP <= k < T_DROP + 0.6:
            gfx.bits(c, (bx + bs * 0.15, by + bs), 5, k - T_DROP, u, 7, 0.6, vis)
            gfx.bits(c, (bx + bs * 0.85, by + bs), 5, k - T_DROP, u, 8, 0.6, vis)
        ks = (k - T_SLASH) / T_SLASH_LEN
        if 0 <= ks <= 1.6 and sh <= 0:                           # the slash: top-right to bottom-left through the new section
            gfx.slash_streak(c, (scx + 34 * u, bcy - 120 * u), (scx - 34 * u, bcy + 120 * u), min(1.0, ks), u, vis * (1 - ease((ks - 1.0) / 0.6)))
        if T_FILL <= k < T_FILL + 0.5:
            gfx.bits(c, (scx, bcy), 6, k - T_FILL, u, 9 + i, 0.5, vis)
        return gfx.over(img, fbuf)
