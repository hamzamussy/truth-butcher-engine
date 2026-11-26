"""edit.py - the editor. Takes rendered shot frames + the plan and makes the finished picture:
camera moves, transitions, live draw-on, freeze, replay, split screen, impacts, the chopping-block counter,
replay marks and the narrator on top. One output frame per 1/24 s.

Usage:  python3 edit.py plan.json OUTDIR [f0 f1]
"""
import os, sys, json, math, glob
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, 'ink'), os.path.join(ROOT, 'narr'), HERE):
    if p not in sys.path: sys.path.insert(0, p)
from tbink import load_paper
import sprites

FPS = 24
NAVY_BGR = np.array([0.42, 0.24, 0.16]) * 255

def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def eout(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ein(x): x = min(max(x, 0.0), 1.0); return x ** 3
def eback(x, k=1.7): x = min(max(x, 0.0), 1.0) - 1; return 1 + x * x * ((k + 1) * x + k)

def smooth_noise(seed, H, W, scale):
    rg = np.random.default_rng(seed)
    a = rg.standard_normal((max(2, H // scale + 2), max(2, W // scale + 2))).astype(np.float32)
    a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_CUBIC)
    return (a - a.mean()) / (a.std() + 1e-6)

def noise1(t, seed, freq):
    """smooth 1D noise in -1..1"""
    s = 0.0
    for k, (f, a) in enumerate(((freq, 1.0), (freq * 2.1, 0.5), (freq * 4.3, 0.25))):
        s += a * math.sin(2 * math.pi * f * t + seed * (1.7 + k) + k * 2.3)
    return s / 1.75

class Editor:
    def __init__(self, plan):
        self.P = plan
        self.W, self.H = plan.get('size', [1920, 1080])
        self.N = int(round(plan['duration'] * FPS))
        pap, _ = load_paper(self.W, self.H)
        self.paper = (pap[:, :, ::-1] * 255).astype(np.float32)        # BGR float
        self.shots = plan['shots']
        for i, s in enumerate(self.shots):
            s.setdefault('id', 's%d' % i); s.setdefault('type', 'render')
            if s['type'] == 'render':
                s['_files'] = {int(os.path.basename(p)[2:].split('.')[0]): p for p in glob.glob(os.path.join(s['frames'], 'f_*.png')) + glob.glob(os.path.join(s['frames'], 'f_*.jpg')) if not p.endswith('.mask.png')}
                s['_keys'] = np.array(sorted(s['_files']))
        self.by_id = {s['id']: s for s in self.shots}
        self._cache = {}
        self._drawon_fields = {}
        self.narr = None
        if plan.get('narrator'):
            import direct
            nd = plan['narrator']
            phones = json.load(open(plan['phones'])) if plan.get('phones') else []
            self.narr = direct.Director(nd, phones, plan.get('vo_final', plan.get('vo')), self.N, W=self.W, H=self.H)
        import progress
        self.progress = progress.Progress(plan, self.W, self.H, self.narr)      # v8 points counter (box -> corner strip)
        import subscribe as _SUB
        self.subscribe = _SUB.Subscribe(plan, self.W, self.H)                   # v11.1 subscribe-button click
        import title
        self.title = title.Title(plan, self.W, self.H)                          # v8.1 outro title slice
        import fxlayer
        self.fx = fxlayer.FX(plan, self.W, self.H)                              # v11 realistic 3D effects (icy blue)

    # ------------------------------------------------------------------ sources
    def shot_at(self, t):
        cur = None
        for s in self.shots:
            if s['t0'] <= t + 1e-6: cur = s
        return cur

    def load(self, path):
        if path not in self._cache:
            if len(self._cache) > 40: self._cache.clear()
            im = cv2.imread(path).astype(np.float32)
            if im.shape[1] != self.W: im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA)
            self._cache[path] = im
        return self._cache[path]

    def src_time(self, s, t):
        """which moment of the shot's own animation to show at timeline time t (freeze / replay change it)"""
        for e in s.get('effects', []):
            if e['type'] == 'freeze' and e['t0'] <= t < e['t1']: return e['t0'], e
            if e['type'] == 'replay' and e['t0'] <= t < e['t1']:
                rw = e.get('rewind', 0.45); k = t - e['t0']
                if k < rw: return e['src1'] - (e['src1'] - e['src0']) * ease(k / rw), dict(e, phase='rewind', k=k / rw)
                return min(e['src1'], e['src0'] + (k - rw) * e.get('slow', 0.5)), dict(e, phase='slow', k=(k - rw) / max(0.01, e['t1'] - e['t0'] - rw))
        return t, None

    def raw(self, s, t):
        if s['type'] == 'paper':
            if not s.get('strokes', True): return self.paper.copy()
            import bgstrokes                       # v17: soft drifting pencil strokes behind the narrator alone
            return bgstrokes.apply_rgb(self.paper[:, :, ::-1] / 255.0, t, speed=s.get('strokes_speed', 1.0),
                                       density=s.get('strokes_density', 1.0))[:, :, ::-1] * 255.0
        if s['type'] == 'split':
            L = self.raw(self.by_id[s['left']], t); R = self.raw(self.by_id[s['right']], t)
            return self.split(L, R, s, t)
        ts, _ = self.src_time(s, t)
        f = int(round(ts * FPS)) + s.get('src_offset', 0)
        keys = s['_keys']
        i = np.searchsorted(keys, f, side='right') - 1
        i = int(np.clip(i, 0, len(keys) - 1))
        return self.load(s['_files'][int(keys[i])]).copy()

    # ------------------------------------------------------------------ looks
    def split(self, L, R, s, t):
        W, H = self.W, self.H; hw = W // 2
        cl = int(W * s.get('left_center', 0.5)); cr = int(W * s.get('right_center', 0.5))
        out = self.paper.copy()
        out[:, :hw] = L[:, max(0, cl - hw // 2):max(0, cl - hw // 2) + hw][:, :hw]
        out[:, hw:] = R[:, max(0, cr - hw // 2):max(0, cr - hw // 2) + (W - hw)][:, :W - hw]
        # torn paper divider: a white jagged strip with pencil edges
        ys = np.arange(H)
        rg = np.random.default_rng(int(t * FPS) // 4 + 5)
        jag = (smooth_noise(11, H, 1, 40)[:, 0] * 6 + rg.normal(0, 1.2, H)).astype(np.float32)
        xl = hw - 9 + jag; xr = hw + 9 + jag * 0.8
        X = np.arange(W)[None, :]
        band = (X >= xl[:, None]) & (X <= xr[:, None])
        out[band] = self.paper[band] * 0.99
        for xx, a in ((xl, 0.75), (xr, 0.6)):
            for y in range(0, H, 1):
                x = int(xx[y])
                if 0 <= x < W: out[y, max(0, x - 1):x + 2] *= (1 - a * 0.55)
        return out

    def drawon(self, img, s, k):
        """live sketch-in: strong lines appear first, sweeping across the page, tone and shading after"""
        key = s['id']
        if key not in self._drawon_fields:
            W, H = self.W, self.H
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = s.get('drawon_dir', 'diag')
            sweep = {'diag': xx / W * 0.65 + yy / H * 0.35, 'left': xx / W, 'right': 1 - xx / W, 'down': yy / H,
                     'center': np.hypot(xx / W - 0.5, (yy / H - 0.5) * 0.6) * 1.6}[d]
            sweep = sweep + 0.12 * smooth_noise(hash(key) % 997, H, W, 90)
            sweep = (sweep - sweep.min()) / (sweep.max() - sweep.min())
            self._drawon_fields[key] = sweep.astype(np.float32)
        sweep = self._drawon_fields[key]
        lum = img.mean(2); plum = self.paper.mean(2)
        dark = np.clip((plum - lum) / np.maximum(plum, 1) * 2.2, 0, 1)
        hp = np.clip((cv2.GaussianBlur(lum, (0, 0), 3) - lum) / 40.0, 0, 1)            # thin dark marks = lines
        delay = 0.62 * sweep + 0.38 * (1 - np.clip(hp * 1.5 + 0.15 * dark, 0, 1))
        p = k * 1.25
        r = np.clip((p - delay) / 0.14, 0, 1)
        fresh = (r * (1 - r) * 4) * dark * 18                                            # wet graphite at the drawing front
        out = self.paper + (img - self.paper) * r[..., None] - fresh[..., None]
        return out

    def grey(self, img, amt):
        g = img.mean(2, keepdims=True)
        out = img * (1 - amt * 0.5) + g * amt * 0.5
        return out * (1 - amt * 0.45) + self.paper * amt * 0.45

    def rewind_look(self, img, k, f):
        rg = np.random.default_rng(f)
        H, W = self.H, self.W
        out = img.copy()
        nb = 7
        for b in range(nb):
            y0 = int(rg.uniform(0, H - 40)); h = int(rg.uniform(10, 60)); dx = int(rg.normal(0, 30))
            out[y0:y0 + h] = np.roll(out[y0:y0 + h], dx, axis=1)
        out = cv2.blur(out, (25, 1))
        out = out * 0.82 + self.paper * 0.18
        return out

    # ------------------------------------------------------------------ camera
    def camera(self, s, t, f):
        tl = t - s['t0']; dur = max(0.1, s['t1'] - s['t0'])
        keys = s.get('cam') or [[0, 1.0, 0.5, 0.5, 0.0], [dur, 1.06, 0.5, 0.5, 0.0]]
        keys = sorted(keys, key=lambda k: k[0])
        if tl <= keys[0][0]: z, fx, fy, r = keys[0][1:5]
        elif tl >= keys[-1][0]: z, fx, fy, r = keys[-1][1:5]
        else:
            for a, b in zip(keys[:-1], keys[1:]):
                if a[0] <= tl <= b[0]:
                    e = ease((tl - a[0]) / max(1e-6, b[0] - a[0]))
                    z, fx, fy, r = [a[i] + (b[i] - a[i]) * e for i in range(1, 5)]
                    break
        hh = s.get('handheld', 2.5)
        dx = hh * noise1(t, 3, 0.35); dy = hh * noise1(t, 7, 0.29); dr = hh * 0.04 * noise1(t, 11, 0.21)
        # impacts and snap zooms
        for e in s.get('effects', []):
            if e['type'] == 'shake' and 0 <= t - e['t'] < e.get('dur', 0.35):
                k = (t - e['t']) / e.get('dur', 0.35); a = e.get('amp', 14) * (1 - k) ** 2
                rg = np.random.default_rng(f * 7 + 1)
                dx += rg.uniform(-a, a); dy += rg.uniform(-a, a); dr += rg.uniform(-a, a) * 0.03
            if e['type'] == 'snapzoom':
                k = t - e['t']; hold = e.get('hold', 0.6)
                if 0 <= k < hold + 0.3:
                    zin = eout(k / 0.1) if k < 0.1 else (1.0 if k < hold else 1 - ease((k - hold) / 0.3))
                    z = z * (1 + (e.get('zoom', 1.35) - 1) * zin)
                    fx = fx + (e.get('x', fx) - fx) * zin; fy = fy + (e.get('y', fy) - fy) * zin
        zmin = 1.0 + abs(r + dr) * 0.02 + 2 * (abs(dx) + abs(dy)) / self.W
        z = max(z, zmin)
        return z, fx, fy, r + dr, dx, dy

    def apply_cam(self, img, z, fx, fy, rdeg, dx, dy):
        W, H = self.W, self.H
        if abs(z - 1) < 1e-4 and abs(rdeg) < 1e-3 and abs(dx) < 0.01 and abs(dy) < 0.01: return img
        cx, cy = fx * W, fy * H
        # keep the view inside the picture: the focus point may move only as far as the zoom allows
        cx = np.clip(cx, W / (2 * z), W - W / (2 * z)); cy = np.clip(cy, H / (2 * z), H - H / (2 * z))
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(rdeg), float(z))
        M[0, 2] += W / 2 - cx + dx; M[1, 2] += H / 2 - cy + dy
        return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # ------------------------------------------------------------------ one shot, fully looked
    def shot_frame(self, s, t, f):
        img = self.raw(s, t)
        _, eff = self.src_time(s, t)
        if s['type'] != 'paper' and s.get('drawon', 0) > 0 and t - s['t0'] < s['drawon']:
            img = self.drawon(img, s, (t - s['t0']) / s['drawon'])
        for e in s.get('effects', []):
            if e['type'] == 'freeze' and e['t0'] <= t < e['t1'] and e.get('grey', 0.45) > 0:
                k = min(1.0, (t - e['t0']) / 0.15) * min(1.0, (e['t1'] - t) / 0.15)
                img = self.grey(img, e.get('grey', 0.45) * k)
        if eff is not None and eff['type'] == 'replay':
            if eff['phase'] == 'rewind': img = self.rewind_look(img, eff['k'], f)
            else:
                img = self.grey(img, 0.12)
                m = eff.get('mark')
                if m:
                    m = dict(m)
                    if m.get('track'):
                        ts, _ = self.src_time(s, t); tr = sorted(m['track'])
                        xs = np.interp(ts, [q[0] for q in tr], [q[1] for q in tr]); ys = np.interp(ts, [q[0] for q in tr], [q[2] for q in tr])
                        m['x'], m['y'] = float(xs), float(ys)
                    img = self.mark(img, m, min(1.0, eff['k'] * 2.5), f)
        # effects belong to the picture: drawn before the camera so they zoom, pan and snap with it (v11)
        if s['type'] == 'render' and self.fx.active(t): img = self.fx.draw(img, t, f, mask=lambda tags: self.item_mask(s, t, tags))
        z, fx, fy, r, dx, dy = self.camera(s, t, f)
        return self.apply_cam(img, z, fx, fy, r, dx, dy)

    def item_mask(self, s, t, tags):
        """0-1 mask of the silhouettes of the named items (people, props) in this shot's drawing at time t - render.py
        saves them next to each frame. Effects behind a person are hidden there (\"behind\": [\"man\"] in an fx entry)."""
        keys = s.get('_keys', [])
        if not len(keys): return None
        ts, _ = self.src_time(s, t); fr = int(round(ts * 24)) + s.get('src_offset', 0)
        i = int(np.clip(np.searchsorted(keys, fr, side='right') - 1, 0, len(keys) - 1))
        p = s['_files'][int(keys[i])]; jp, mp = p[:-4] + '.json', p[:-4] + '.mask.png'
        if not (os.path.exists(jp) and os.path.exists(mp)): return None
        ck = (mp, tuple(tags))
        if getattr(self, '_mcache', None) is None: self._mcache = {}
        if ck not in self._mcache:
            ids = [b['mask_id'] for b in json.load(open(jp)) if b.get('mask_id') and b['tag'] in tags]
            mk = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
            m = np.isin(mk, ids).astype(np.float32)
            if m.shape != (self.H, self.W): m = cv2.resize(m, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0)
            if len(self._mcache) > 40: self._mcache.clear()
            self._mcache[ck] = m
        return self._mcache[ck]

    def mark(self, img, m, k, f):
        """burgundy marker circle drawn on around (x,y) + a short arrow (v17: navy is kept for liquids/reflections;
        "colour": "navy" in the mark brings the old colour back)"""
        import skia
        W, H = self.W, self.H
        surf = skia.Surface(W, H); c = surf.getCanvas(); c.clear(skia.ColorTRANSPARENT)
        p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=7, StrokeCap=skia.Paint.kRound_Cap,
                       Color=skia.Color(41, 61, 107) if m.get('colour') == 'navy' else skia.Color(77, 18, 23))
        x, y, r = m['x'] * W, m['y'] * H, m.get('r', 0.08) * W
        rg = np.random.default_rng(int(f // 2) + 3)
        n = 80; tot = int(n * 1.15 * k)
        th = np.linspace(-0.6, -0.6 + 2 * math.pi * 1.15, n)
        rr = r * (1 + 0.05 * np.sin(th * 3 + 1)) + rg.normal(0, 0.35, n)
        pts = np.c_[x + rr * np.cos(th) * 1.25, y + rr * np.sin(th)]
        if tot > 2:
            path = skia.Path(); path.moveTo(*pts[0])
            for q in pts[1:tot]: path.lineTo(*q)
            c.drawPath(path, p)
        if k > 0.85 and m.get('arrow', True):
            a = (k - 0.85) / 0.15
            sx, sy = x + r * 2.6, y - r * 1.9; ex, ey = x + r * 1.35, y - r * 0.95
            qx, qy = sx + (ex - sx) * a, sy + (ey - sy) * a
            c.drawLine(sx, sy, qx, qy, p)
            if a > 0.9:
                c.drawLine(qx, qy, qx + 30, qy - 4, p); c.drawLine(qx, qy, qx + 8, qy - 30, p)
        lay = surf.makeImageSnapshot().toarray().astype(np.float32) / 255.0
        a = lay[..., 3:4]
        return img * (1 - a) + lay[..., :3] * 255.0

    # ------------------------------------------------------------------ transitions
    def transition(self, A, B, kind, k, f, s):
        W, H = self.W, self.H
        if kind == 'whip':
            if k < 0.5:
                e = ein(k * 2); img = np.roll(A, -int(e * W * 0.55), axis=1); L = int(10 + 120 * e)
            else:
                e = 1 - eout((k - 0.5) * 2); img = np.roll(B, int(e * W * 0.55), axis=1); L = int(10 + 120 * e)
            return cv2.blur(img, (max(1, L), 1))
        if kind == 'tear':
            x = W * (1.05 - 1.15 * ease(k))
            jag = smooth_noise(5, H, 1, 30)[:, 0] * 14 + np.random.default_rng(3).normal(0, 2.5, H)
            X = np.arange(W)[None, :]; edge = (x + jag)[:, None]
            out = np.where((X < edge)[..., None], A, B)
            strip = (X >= edge) & (X < edge + 10)
            out[strip] = self.paper[strip]
            sh = np.clip(1 - (X - edge - 10) / 40.0, 0, 1) * (X >= edge + 10)
            out = out * (1 - 0.25 * sh[..., None])
            return out
        if kind == 'ink':
            key = 'inkfield'
            if key not in self._drawon_fields:
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                cx, cy = s.get('ink_at', [0.5, 0.5]); d = np.hypot(xx / W - cx, (yy / H - cy) * 0.56)
                self._drawon_fields[key] = (d / d.max() + 0.08 * smooth_noise(9, H, W, 60)).astype(np.float32)
            d = self._drawon_fields[key]
            grow = ease(min(1.0, k / 0.55)) * 1.2
            cover = np.clip((grow - d) / 0.03, 0, 1)
            base = A if k < 0.55 else B
            fade = 0 if k < 0.55 else ease((k - 0.55) / 0.45)
            if 'inktex' not in self._drawon_fields:
                self._drawon_fields['inktex'] = (0.64 + 0.04 * smooth_noise(17, H, W, 40) + 0.015 * smooth_noise(19, H, W, 5)).astype(np.float32)
            inkc = self.paper * self._drawon_fields['inktex'][..., None]
            rim = np.clip(1 - np.abs(grow - d) / 0.025, 0, 1) * (k < 0.55)
            a = cover * (1 - fade) * 0.92
            out = base * (1 - a[..., None]) + np.minimum(base, inkc) * a[..., None]
            return out * (1 - 0.30 * rim[..., None])
        if kind == 'cleaver':
            return self.cleaver_cut(A, B, k, f)
        return B

    def cleaver_cut(self, A, B, k, f):
        """a cleaver flies across the frame, slicing it; the two halves fall apart to show the next shot"""
        W, H = self.W, self.H
        d = np.array([-0.62, 0.78]); d /= np.linalg.norm(d); n = np.array([d[1], -d[0]])
        c0 = np.array([W * 0.5, H * 0.5])
        p0 = c0 - d * (H * 0.9); p1 = c0 + d * (H * 0.9)
        tf = 0.30                                   # time the blade takes to cross
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        side = (xx - c0[0]) * n[0] + (yy - c0[1]) * n[1]
        along = (xx - c0[0]) * d[0] + (yy - c0[1]) * d[1]
        if k < tf:
            out = A.copy()
            prog = k / tf
            tip = -H * 0.9 + prog * H * 1.8
            gash = (np.abs(side) < 3.5) & (along < tip)
            out[gash] *= 0.35
        else:
            e = ease((k - tf) / (1 - tf))
            off = e * W * 0.75
            out = B.copy()
            for sg in (1, -1):
                mx = np.float32([[1, 0, sg * n[0] * off * 0.6 - d[0] * off * 0.15 * sg], [0, 1, sg * n[1] * off * 0.6 - d[1] * off * 0.15 * sg]])
                half = cv2.warpAffine(A, mx, (W, H), borderMode=cv2.BORDER_CONSTANT)
                msk = ((side * sg) > 0).astype(np.float32)
                msk = cv2.warpAffine(msk, mx, (W, H), borderMode=cv2.BORDER_CONSTANT)
                # cut edge gets a pencil shadow on the next shot
                shadow = cv2.GaussianBlur(cv2.dilate(msk, np.ones((15, 15))), (0, 0), 10) - msk
                out = out * (1 - 0.35 * np.clip(shadow, 0, 1)[..., None])
                out = out * (1 - msk[..., None]) + half * msk[..., None]
        # the cleaver itself
        rgb, a = sprites.cleaver((f // 4) % 3)
        prog = min(1.0, k / tf) if k < tf else 1.0 + (k - tf) * 3
        pos = p0 + (p1 - p0) * min(prog, 1.6)
        if prog < 1.55:
            ang = math.degrees(math.atan2(d[1], d[0])) - 90 + 25 * (1 - min(prog, 1))
            sc = H * 0.62 / 520
            hgt, wid = a.shape
            M = cv2.getRotationMatrix2D((wid * 0.62, hgt * 0.62), -ang, sc)
            M[0, 2] += pos[0] - wid * 0.62; M[1, 2] += pos[1] - hgt * 0.62
            spr = cv2.warpAffine((rgb[:, :, ::-1] * 255).astype(np.float32), M, (W, H))
            al = cv2.warpAffine(a, M, (W, H))[..., None]
            # motion smear while flying
            if k < tf:
                ksz = 31
                kern = np.zeros((ksz, ksz), np.float32); cv2.line(kern, (ksz // 2 - int(d[0] * 12), ksz // 2 - int(d[1] * 12)), (ksz // 2, ksz // 2), 1, 2); kern /= kern.sum()
                al = cv2.filter2D(al[..., 0], -1, kern)[..., None]; spr = cv2.filter2D(spr, -1, kern) / np.maximum(cv2.filter2D(np.ones_like(al[..., 0]), -1, kern)[..., None], 1e-3)
            out = out * (1 - al) + spr * al
        return out

    # ------------------------------------------------------------------ chopping block counter
    def counter(self, img, t, f):
        evs = self.P.get('counter', [])
        cur = None
        for e in evs:
            if e[0] <= t < e[0] + e[2] if len(e) > 2 else e[0] <= t < e[0] + 2.4: cur = e
        if cur is None: return img
        t0, n = cur[0], cur[1]; dur = cur[2] if len(cur) > 2 else 2.4
        k = t - t0
        W, H = self.W, self.H
        slide = eback(k / 0.3) if k < 0.3 else (1 - ein((k - (dur - 0.3)) / 0.3) if k > dur - 0.3 else 1.0)
        phase = (f // 4) % 3
        chop_t = 0.55
        nn = n if k >= chop_t else n - 1
        brgb, ba = sprites.block(max(0, nn), phase)
        scale = 0.56 * W / 1920
        bw, bh = int(ba.shape[1] * scale), int(ba.shape[0] * scale)
        x0 = int(48 * W / 1920); y0 = int(-bh - 200 + (bh + 200 + 175 * H / 1080) * slide)
        def paste(img, rgb, a, x, y, ang=0.0, sc=1.0, pivot=(0.5, 0.5)):
            hh, ww = a.shape
            M = cv2.getRotationMatrix2D((ww * pivot[0], hh * pivot[1]), ang, sc)
            M[0, 2] += x - ww * pivot[0]; M[1, 2] += y - hh * pivot[1]
            spr = cv2.warpAffine((rgb[:, :, ::-1] * 255).astype(np.float32), M, (W, H))
            al = cv2.warpAffine(a, M, (W, H))[..., None]
            return img * (1 - al) + spr * al
        # a paper card behind the block (cut-out look) with a soft shadow
        card = np.zeros((H, W), np.float32)
        cx0, cy0 = x0 - int(18 * W / 1920), y0 - int(150 * H / 1080); cx1, cy1 = x0 + bw + int(18 * W / 1920), y0 + bh + int(14 * H / 1080)
        cv2.rectangle(card, (cx0, cy0), (cx1, cy1), 1.0, -1)
        card = cv2.GaussianBlur(card, (0, 0), 1.2)
        shd = cv2.GaussianBlur(np.roll(np.roll(card, int(10 * W / 1920), 1), int(12 * H / 1080), 0), (0, 0), 10)
        img = img * (1 - 0.30 * shd[..., None])
        img = img * (1 - card[..., None]) + self.paper * card[..., None]
        img = paste(img, brgb, ba, x0 + bw / 2, y0 + bh / 2, 0, scale)
        crgb, ca = sprites.cleaver(phase)
        # cleaver: raised, then slams into the block top, then rests stuck in it
        if k < chop_t - 0.12: lift = ease(k / (chop_t - 0.12))
        elif k < chop_t: lift = 1 - ein((k - chop_t + 0.12) / 0.12)
        else: lift = 0.0
        cx = x0 + bw * 0.60; cy = y0 + bh * 0.24 - lift * 62 * H / 1080
        img = paste(img, crgb, ca, cx, cy, -18 - 30 * lift, scale * 0.52, pivot=(0.62, 0.80))
        return img

    # ------------------------------------------------------------------ the whole frame
    def frame(self, f):
        t = f / FPS
        s = self.shot_at(t)
        img = self.shot_frame(s, t, f)
        tr = s.get('transition')
        if tr and tr.get('type', 'cut') != 'cut':
            dur = tr.get('dur', {'cleaver': 0.6, 'whip': 0.34, 'tear': 0.5, 'ink': 0.7}.get(tr['type'], 0.4))
            k = (t - s['t0']) / dur
            if 0 <= k < 1:
                i = self.shots.index(s)
                if i > 0:
                    prev = self.shots[i - 1]
                    A = self.shot_frame(prev, min(t, prev.get('t1', s['t0']) - 1e-3), f)
                    img = self.transition(A, img, tr['type'], k, f, s)
        dx, dy = self.progress.shake(t) if self.progress.active() else (0.0, 0.0)   # slams shake the picture (not the narrator)
        tx, ty = self.title.shake(t); dx += tx; dy += ty
        if dx or dy:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img.astype(np.float32), M, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)
        if self.progress.active(): img = self.progress.draw(img, t, f)          # the counter sits UNDER the narrator
        if self.title.active(t): img = self.title.draw(img, t, f)             # outro title: BEHIND the narrator (poster look)
        if self.subscribe.active(t): img = self.subscribe.draw(img, t, f)     # subscribe button: under the narrator
        if self.narr is not None:
            img = self.narr.draw(f, np.clip(img, 0, 255).astype(np.uint8)).astype(np.float32)
        if not self.progress.active(): img = self.counter(img, t, f)          # old chopping block (plans without "progress")
        return np.clip(img, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    plan = json.load(open(sys.argv[1]))
    out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    ed = Editor(plan)
    f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    f1 = int(sys.argv[4]) if len(sys.argv) > 4 else ed.N
    for f in range(f0, min(f1, ed.N)):
        if os.environ.get('TB_FRAME_FMT', 'jpg') == 'png': cv2.imwrite(os.path.join(out, 'e_%05d.png' % f), ed.frame(f))
        else: cv2.imwrite(os.path.join(out, 'e_%05d.jpg' % f), ed.frame(f), [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        if f % 48 == 0: print('frame', f, flush=True)
