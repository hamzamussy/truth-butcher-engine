"""subscribe.py (v11.1) - a red SUBSCRIBE button that pops up, a hand cursor glides in and clicks it on the cue word,
the button squashes, turns grey and reads SUBSCRIBED with a tick, then the whole thing shrinks away.
Plan: "subscribe": [{"t0": 416.4, "t_click": 417.0, "t1": 419.6, "x": 0.24, "y": 0.58, "size": 1.0}]
Drawn in the narrator's flat full-colour look (gfx), on top of the picture and UNDER the narrator."""
import math
import numpy as np, skia
import gfx
from gfx import ease, eback, ein, eout, LINE

RED_YT = skia.Color(226, 34, 40); GREY = skia.Color(150, 150, 154); WHITE = skia.Color(252, 250, 246)
SKIN = skia.Color(246, 236, 222)
SOUNDS = [(0.0, 'pop', 0.45, 1.0), ('click', 'mouse_click', 0.9, 1.0), ('click+', 'ding_correct', 0.35, 1.0)]

class Subscribe:
    def __init__(self, plan, W, H):
        self.items = plan.get('subscribe', []) or []; self.W, self.H = W, H
    def active(self, t):
        return any(e['t0'] - 0.01 <= t <= e['t1'] + 0.01 for e in self.items)

    def hand(self, c, x, y, s, u, seed, press):
        """a pointing hand (cursor), index finger up-left to the tip at (x, y)"""
        c.save(); c.translate(x, y); c.rotate(-18); c.scale(s * (1 - 0.08 * press), s * (1 - 0.08 * press))
        p = skia.Path()                                     # finger + fist in local units (tip at 0,0)
        p.moveTo(-9, 4); p.lineTo(-9, 70); p.cubicTo(-30, 62, -44, 72, -36, 86); p.lineTo(-4, 128)
        p.cubicTo(6, 142, 60, 144, 70, 120); p.lineTo(74, 76); p.cubicTo(74, 66, 60, 62, 54, 70)
        p.cubicTo(54, 58, 40, 54, 34, 64); p.cubicTo(32, 52, 18, 50, 12, 60); p.lineTo(12, 4); p.cubicTo(12, -8, -9, -8, -9, 4); p.close()
        gfx.rough_shape(c, p, SKIN, 5.0 / max(s, 0.2) * u, u / max(s, 0.2), seed, 1.0)
        for (xa, ya, xb, yb) in ((34, 66, 34, 84), (54, 72, 54, 88)):
            c.drawLine(xa, ya, xb, yb, gfx.paint(LINE, 0.8, 2.6 * u / max(s, 0.2)))
        c.restore()

    def draw(self, img, t, f):
        W, H = self.W, self.H; u = H / 1080.0
        for e in self.items:
            if not (e['t0'] <= t <= e['t1']): continue
            k = t - e['t0']; tc = e['t_click'] - e['t0']; kend = e['t1'] - t
            sz = e.get('size', 1.0)
            bw, bh = 430 * u * sz, 120 * u * sz
            cx, cy = e.get('x', 0.25) * W, e.get('y', 0.58) * H
            pop = eback(k / 0.28) if k < 0.28 else 1.0
            gone = ease(1 - kend / 0.3) if kend < 0.3 else 0.0
            done = t >= e['t_click']
            pk = (t - e['t_click']) / 0.22
            sq = math.sin(min(1.0, max(0.0, pk)) * math.pi) if 0 <= pk <= 1 else 0.0
            sc = pop * (1 - gone) * (1 - 0.08 * sq)
            if sc <= 0.01: continue
            buf, srf = gfx.layer(W, H); c = srf.getCanvas(); seed = f // 2
            c.save(); c.translate(cx, cy); c.scale(sc, sc)
            col = GREY if done and pk > 0.35 else RED_YT
            gfx.rough_shape(c, gfx.rrect(-bw / 2, -bh / 2, bw, bh, 26 * u * sz), col, 7 * u, u, seed, 1.0, shadow=0.35)
            txt = 'SUBSCRIBED' if done and pk > 0.35 else 'SUBSCRIBE'
            gfx.rough_text(c, txt, 0, 26 * u * sz, gfx.font(78 * u * sz), WHITE, u, seed, 1.0)
            if done and pk > 0.35:                         # a little tick pops in on the left
                tk = eout((pk - 0.35) / 0.8)
                pth = skia.Path(); pth.moveTo(-bw / 2 - 70 * u, -6 * u); pth.lineTo(-bw / 2 - 48 * u, 18 * u); pth.lineTo(-bw / 2 - 10 * u, -30 * u)
                c.drawPath(pth, gfx.paint(LINE, tk, 12 * u))
            c.restore()
            # the hand: glides in from the lower right, lands on the button just before the click, taps, then drifts off
            tip_on = np.array([cx + bw * 0.18 * sc, cy + bh * 0.12 * sc])
            start = np.array([cx + bw * 0.95, cy + bh * 2.4])
            a = ease((k - (tc - 0.55)) / 0.45)
            off = ease((k - (tc + 0.55)) / 0.5)
            if k > tc - 0.6 and gone < 0.95:
                p = start + (tip_on - start) * a + np.array([60 * u, 140 * u]) * off
                press = 1.0 if 0 <= (t - e['t_click']) < 0.12 else 0.0
                self.hand(c, float(p[0]), float(p[1] + 6 * u * press), 0.95 * u * sz, u, seed + 5, press)
                if 0 <= (t - e['t_click']) < 0.25:              # click burst
                    r0 = 30 * u + 60 * u * eout((t - e['t_click']) / 0.25)
                    for j in range(6):
                        an = -2.4 + j * 0.45
                        c.drawLine(float(tip_on[0] + math.cos(an) * r0 * 0.6), float(tip_on[1] + math.sin(an) * r0 * 0.6),
                                   float(tip_on[0] + math.cos(an) * r0), float(tip_on[1] + math.sin(an) * r0), gfx.paint(LINE, 1.0, 5 * u))
            img = gfx.over(img, buf)
        return img

def sound_cues(plan):
    out = []
    for e in plan.get('subscribe', []) or []:
        out.append(dict(t=e['t0'], kind='pop', gain=0.45, free=True))
        out.append(dict(t=e['t_click'], kind='mouse_click', gain=0.9, free=True))
        out.append(dict(t=e['t_click'] + 0.12, kind='ding_correct', gain=0.3, free=True))
    return out
