"""fxlayer.py - lays the realistic 3D effects (fx/lib/<name>/, rendered by fx/gas.py and fx/build_fx.py) over the
pencil picture, in the icy-blue accent. Under the counter, the title and the narrator; over the illustration.

plan.json:
  "fx": [{"name": "smoke_puff", "t": 12.4, "x": 0.52, "y": 0.62, "size": 0.45,
          "anchor": "center",          // center | bottom (the effect's floor line sits on y: dust, fire)
          "speed": 1.0, "flip": false, "rot": 0, "alpha": 1.0, "loop_until": null,     // fire loops until this time
          "glow": true,                // emissive effects light the paper around them a little (fire, sparks, explosion)
          "behind": ["man"]}]          // item tags (from shots.py) standing in FRONT of the effect: it is hidden behind their silhouettes
Library: smoke_puff, dust_burst, dust_fall, fire (loops), explosion, sparks, glass_shatter, mirror_shatter (built for its glass)
"""
import os, glob, math
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, 'fx', 'lib')
EMISSIVE = {'fire', 'sparks', 'explosion'}
BLUE = np.array([255, 122, 46], np.float32)        # BGR of the accent (for halos)
SOUND = {'smoke_puff': ('whoosh_soft', 0.0, 0.5), 'dust_burst': ('thud', 0.0, 0.5), 'explosion': ('boom_low', 0.0, 0.9),
         'glass_shatter': ('glass_break', 0.0, 0.8), 'sparks': ('whoosh_fast', 0.0, 0.3), 'dust_fall': ('whoosh_soft', 0.05, 0.25)}
def sound_for(name):
    if name in SOUND: return SOUND[name]
    if 'shatter' in name: return SOUND['glass_shatter']        # shatters built for one glass (mirror_shatter, ...)
    return None

_SEQ = {}
def seq(name):
    if name not in _SEQ:
        fs = sorted(glob.glob(os.path.join(LIB, name, 'f_*.png')))
        _SEQ[name] = [cv2.imread(p, cv2.IMREAD_UNCHANGED) for p in fs]
    return _SEQ[name]

class FX:
    def __init__(self, plan, W, H):
        self.items = plan.get('fx', []) or []; self.W, self.H = W, H
        # an effect belongs to the shot it starts in: it stops at that shot's cut (never bleeds into the next shot)
        vis = sorted([s for s in plan.get('shots', []) if s.get('t0', 0) < 1e5], key=lambda s: s['t0'])
        for e in self.items:
            if 'until' in e: continue
            for s in vis:
                if s['t0'] <= e['t'] < s['t1']: e['until'] = s['t1']; break

    def active(self, t):
        return any(self._k(e, t) is not None for e in self.items)

    def _k(self, e, t):
        s = seq(e['name'])
        if not s: return None
        dt = (t - e['t']) * e.get('speed', 1.0)
        if dt < 0 or (e.get('until') is not None and t >= e['until']): return None
        i = int(dt * 24)
        if e.get('loop_until') is not None:
            if t > e['loop_until']: return None
            return i % len(s)
        return i if i < len(s) else None

    def draw(self, img, t, f, mask=None):
        """mask(tags) -> 0-1 silhouette of those items in the drawing (for entries with \"behind\": [tags])"""
        out = img.astype(np.float32)
        for e in self.items:
            i = self._k(e, t)
            if i is None: continue
            sp = seq(e['name'])[i]
            if sp.shape[2] < 4: continue
            sz = e.get('size', 0.4) * self.H / sp.shape[0]
            S = cv2.resize(sp, None, fx=sz, fy=sz, interpolation=cv2.INTER_LINEAR if sz > 1 else cv2.INTER_AREA).astype(np.float32)
            if e.get('flip'): S = S[:, ::-1]
            if e.get('rot'):
                M = cv2.getRotationMatrix2D((S.shape[1] / 2, S.shape[0] / 2), e['rot'], 1.0); S = cv2.warpAffine(S, M, (S.shape[1], S.shape[0]))
            h, w = S.shape[:2]
            cx, cy = e['x'] * self.W, e['y'] * self.H
            x0 = int(round(cx - w / 2)); y0 = int(round(cy - (h if e.get('anchor') == 'bottom' else h / 2)))
            a = S[..., 3:4] / 255.0 * e.get('alpha', 1.0); c = S[..., :3]
            hide = mask(e['behind']) if (e.get('behind') and mask is not None) else None
            # clip to the frame
            X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(self.W, x0 + w), min(self.H, y0 + h)
            if X1 <= X0 or Y1 <= Y0: continue
            sa, sc_ = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], c[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
            if hide is not None: sa = sa * (1 - hide[Y0:Y1, X0:X1, None])          # the effect is behind this person/prop
            reg = out[Y0:Y1, X0:X1]
            if e['name'] in EMISSIVE and e.get('glow', True):
                # a light paper can't be brightened: the glow shows as a soft blue tint around the bright parts
                lum = (sc_.mean(-1, keepdims=True) / 255.0) * sa
                g = cv2.GaussianBlur(lum[..., 0], (0, 0), max(3.0, 0.05 * w))[..., None] * 0.55
                reg[:] = reg * (1 - g) + reg * (BLUE / 255.0) * g
            reg[:] = reg * (1 - sa) + sc_ * sa
        return out

def sound_cues(plan):
    out = []
    for e in plan.get('fx', []) or []:
        snd = sound_for(e['name'])
        if e.get('sfx') is False or snd is None: continue
        k, dt, g = snd; out.append(dict(t=e['t'] + dt, kind=k, gain=g))
    return out
