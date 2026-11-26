# Narrator director: places, moves and performs the narrator over the edited picture.
import json, math, os, sys, wave
import numpy as np, cv2, skia
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import puppet
from puppet import default_pose, render, BROWS, FEET, SHOULDER, rot, body_mats, place_mat, apply, ROPE_ANCHOR, ROPE_DRAWN, ROPE_SLIDER, ROPE_TIP, DRAPE
from anim import *

# shot sizes at 1080p: (puppet scale = px per rig unit, page y that sits on the bottom edge of the frame)
# v11: smaller by default - he is an overlay that comments on the picture, never the spotlight over it
SHOTS = {'full': (0.86, None), 'half': (1.55, 560), 'bust': (2.20, 432),
         'alone_half': (2.15, 565), 'alone_bust': (3.10, 445), 'close': (4.2, 380)}

def shot_place(shot, H=1080, size=1.0):
    k = H / 1080.0
    sc, bottom = SHOTS[shot]; sc *= size
    if bottom is None: return sc * k, 1048 * k                       # full body: feet just above the frame edge
    return sc * k, H + (738 - bottom) * sc * k

def audio_env(path, n):
    if not path or not os.path.exists(path): return np.zeros(n)
    w = wave.open(path); sr = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    if w.getnchannels() == 2: a = a.reshape(-1, 2).mean(1)
    hop = sr / FPS; env = np.zeros(n)
    for i in range(n):
        s = a[int(i*hop):int((i+1)*hop)]
        env[i] = np.sqrt((s*s).mean()) if len(s) else 0
    return np.clip(env / (np.percentile(env, 97) + 1e-6), 0, 1.2)

# dangling parts: natural frequency (Hz), damping, how hard movement pushes them, how much they turn with the body
# when still (the tie lies on the belly, the rope hangs), the most they swing (deg), length (page units), where held
DANGLE = {
    'tie':  dict(f=1.7, z=0.42, gain=0.22, follow=0.85, lim=4.5, L=115.0, piv='TT', pt=(300.0, 324.0)),
    'rope': dict(f=1.1, z=0.30, gain=0.32, follow=0.35, lim=8.0, L=190.0, piv='H', pt=(300.0, 268.0)),
}

# ---------------------------------------------------------------- the hat rope: a real hanging rope (v11)
ROPE_N = 12                 # segments per strand
G_PAGE = 3900.0             # gravity in page units / s^2 (the figure is ~1.6 m tall = ~640 page units)

def _resample(pts, n):
    P = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n + 1)
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], d[-1] / n

class Rope:
    """two strands from under the hat brim to a sliding bead, a short tail hanging from the bead. Verlet chain in
    the figure's page space: gravity always points screen-down (so when he leans, the bead swings to hang straight
    down from the hat, and the strands slide over his round chest), the figure's own movement on screen pushes it
    (walks, entrances, bends, squats), and it settles when he stops. Strands lie over the chest (an ellipse in torso
    space) instead of sinking into it."""
    def __init__(self):
        self.rest = {}
        for s in ('R', 'L'):
            P, l = _resample(ROPE_DRAWN[s], ROPE_N); self.rest[s] = (P, l)
        T, lt = _resample([tuple(ROPE_SLIDER), (302.0, 488.0), tuple(ROPE_TIP)], 4); self.rest['tail'] = (T, lt)
        self.x = None

    def nodes(self):
        return np.vstack([self.x['R'], self.x['L'][:-1], self.x['tail'][1:]])

    def reset(self, TT, H):
        self.x = {}; self.xp = {}
        for s in ('R', 'L', 'tail'):
            P = apply(TT if s == 'tail' else TT, self.rest[s][0]) if True else None
            self.x[s] = P.copy(); self.xp[s] = P.copy()
        # put the anchors where the head says and let it settle
        for _ in range(240): self.step(TT, H, np.array([0.0, G_PAGE]), 1 / 240.0, damp=0.94)

    def step(self, TT, H, acc, dt, damp=0.992):
        x, xp = self.x, self.xp
        a = {s: apply(H, ROPE_ANCHOR[s][None])[0] for s in ('R', 'L')}
        for s in ('R', 'L', 'tail'):
            v = (x[s] - xp[s]) * damp; xp[s] = x[s].copy(); x[s] = x[s] + v + acc[None] * dt * dt
        Ti = np.linalg.inv(TT); c = np.array(DRAPE['c']); r = np.array(DRAPE['r'])
        for it in range(14):
            for s in ('R', 'L'):
                P = x[s]; P[0] = a[s]; l = self.rest[s][1]
                for i in range(ROPE_N):
                    d = P[i + 1] - P[i]; L = np.linalg.norm(d) + 1e-9; e = (L - l) / L
                    wa = 0.0 if i == 0 else (0.25 if i + 1 == ROPE_N else 0.5)          # the bead is heavier
                    wb = 0.25 if i + 1 == ROPE_N else 0.5
                    if i == 0: wb = 1.0
                    P[i] += d * e * wa; P[i + 1] -= d * e * wb
            # the bead is one point shared by both strands (and the top of the tail)
            m = (x['R'][-1] + x['L'][-1]) / 2; x['R'][-1] = m; x['L'][-1] = m; x['tail'][0] = m
            T = x['tail']; l = self.rest['tail'][1]
            for i in range(len(T) - 1):
                d = T[i + 1] - T[i]; L = np.linalg.norm(d) + 1e-9; e = (L - l) / L
                if i == 0: T[i + 1] -= d * e
                else: T[i] += d * e * 0.5; T[i + 1] -= d * e * 0.5
            # lie over the chest, never sink into it
            for s in ('R', 'L'):
                P = x[s]; q = apply(Ti, P[1:-1]); dd = (q - c) / r; k = np.sqrt((dd ** 2).sum(1))
                ins = k < 1.0
                if ins.any():
                    q[ins] = c + dd[ins] / k[ins, None] * r
                    P[1:-1][ins] = apply(TT, q[ins])
        x['R'][0] = a['R']; x['L'][0] = a['L']

    def state(self):
        return {s: self.x[s].copy() for s in ('R', 'L', 'tail')}

class Director:
    """D: the 'narrator' part of the plan (see SKILL.md). Times are final-timeline seconds."""
    def __init__(self, D, phones, vo_wav, n_frames, W=1920, H=1080):
        self.D = D; self.n = n_frames; self.W, self.H = W, H; self.k = H / 1080.0
        self.mouth = mouth_track(phones, n_frames)
        stares = [tuple(s) for s in D.get('stare', [])]
        extra = [s['t0'] + 0.15 for s in D['segments']] + [k[0] for k in D.get('look', []) if abs(k[1]) > 0.3]
        extra += [s[1] - 0.05 for s in stares]                          # the stare ends with a slow blink
        self.closed = blink_track(n_frames, seed=D.get('seed', 7), extra=extra, quiet=stares)
        self.env = np.convolve(audio_env(vo_wav, n_frames), np.ones(3)/3, 'same')
        self.stares = stares
        self.gestures = [self._resolve(g) for g in D.get('gestures', [])]

    # point_at: aim the arm at a spot in the frame
    def _resolve(self, g):
        g = dict(g)
        if g.get('pose') == 'point_at' and 'target' in g:
            seg = self.segment(g['t'] + 0.01)
            if seg is None: return g
            sc, fy = shot_place(seg['shot'], self.H, seg.get('size', 1.0))
            sx = seg['x'] if isinstance(seg['x'], (int, float)) else 0.5; x = sx * self.k if sx > 1.5 else sx * self.W
            tx, ty = g['target'][0] * self.W, g['target'][1] * self.H
            if 'side' not in g: g['side'] = 'R' if tx < x else 'L'
            S0 = SHOULDER[g['side']]
            sx, sy = x + (S0[0] - FEET[0]) * sc, fy + (S0[1] - FEET[1]) * sc
            a = math.degrees(math.atan2(ty - sy, tx - sx))
            aR = a if g['side'] == 'R' else 180 - a
            up = aR + (6 if abs(wrap(aR - 180)) < 90 else -6)
            # the upper arm stays in a comfortable range (never straight up past the hat, never jammed across the
            # chest); the forearm does the rest of the aiming
            u_ = up % 360.0
            if u_ < 20.0: u_ += 360.0
            g['up'] = min(max(u_, 62.0), 222.0); g['fore'] = aR
        g.setdefault('side', 'R')
        return g

    def segment(self, t):
        for s in self.D['segments']:
            if s['t0'] <= t < s['t1']: return s
        return None

    def frame_pose(self, f):
        t = f / FPS; D = self.D; W, H, k = self.W, self.H, self.k
        seg = self.segment(t)
        if seg is None: return None, None
        p = default_pose()
        sc, y = shot_place(seg['shot'], H, seg.get('size', 1.0))
        sx = seg['x'] if isinstance(seg['x'], (int, float)) else 0.5; x = sx * k if sx > 1.5 else sx * W
        info = dict(seg=seg, cam_s=1.0, lean_cam=0.0)
        walking = False; walk_phase = 0.0; walk_dir = 0
        en = seg.get('enter', 'cut'); ex = seg.get('exit', 'cut')
        # v11: side-free entrances/exits - from (to) the frame edge nearest to where the space manager put him
        near = 'left' if x < W / 2 else 'right'
        if en == 'peek': en = 'peek_' + near
        if en == 'walk_in': en = 'walk_from_' + near
        if ex == 'peek': ex = 'peek_' + near
        if ex == 'walk_out': ex = 'walk_to_' + near
        dt_in = t - seg['t0']; dt_out = seg['t1'] - t
        off = 300 * k + 330 * sc
        # ---- entrances
        if en == 'pop' and dt_in < 0.32: info['cam_s'] *= ease_out_back(dt_in / 0.32, 2.2)
        elif en == 'slide' and dt_in < 0.42: y += (1 - ease_out_back(dt_in / 0.42, 1.3)) * 900 * k
        elif en in ('walk_from_left', 'walk_from_right') and dt_in < seg.get('walk_in', 1.0):
            wd = seg.get('walk_in', 1.0); x0 = -off if en == 'walk_from_left' else W + off
            x = lerp(x0, x, 1 - (1 - dt_in / wd) ** 1.6); walking = True; walk_phase = dt_in * 1.6; walk_dir = 1 if x0 < 0 else -1
        elif en in ('peek_left', 'peek_right'):
            sgn = 1 if en == 'peek_left' else -1
            kk = ease_out_back(dt_in / 0.45, 1.4) if dt_in < 0.45 else 1.0
            x = lerp(x - sgn * off * 1.2, x, kk); info['lean_cam'] = sgn * 16 * (0.6 + 0.4 * kk)
        # ---- exits
        if ex == 'pop' and dt_out < 0.22: info['cam_s'] *= max(0.0, 1 - ease_io(1 - dt_out / 0.22))
        elif ex == 'slide' and dt_out < 0.3: y += ease_io(1 - dt_out / 0.3) * 900 * k
        elif ex in ('walk_to_left', 'walk_to_right') and dt_out < seg.get('walk_out', 1.0):
            wd = seg.get('walk_out', 1.0); kk = 1 - dt_out / wd
            x1 = -off if ex == 'walk_to_left' else W + off
            x = lerp(x, x1, kk ** 1.6); walking = True; walk_phase = (wd - dt_out) * 1.6; walk_dir = -1 if x1 < 0 else 1
        elif ex in ('peek_left', 'peek_right') and dt_out < 0.3:
            sgn = 1 if ex == 'peek_left' else -1
            x = lerp(x, x - sgn * off * 1.2, ease_io(1 - dt_out / 0.3)); info['lean_cam'] = sgn * 16
        if info['cam_s'] <= 0.01: return None, info
        p['x'], p['y'], p['scale'] = x, y, sc
        # ---- body life
        p['breathe'] = math.sin(t * 2*math.pi * 0.28)
        p['lean'] = 0.8 * math.sin(t * 0.9)
        stare = any(a <= t < b for a, b in self.stares)
        if walking:
            bob, lean, legs, swing = walk_offsets(walk_phase)
            p['bob'] = bob; p['lean'] += lean; p['legs'] = legs; p['turn'] = 0.45 * walk_dir
        e = 0.0 if stare else self.env[f]
        p['head_dy'] = -2.2 * e + 0.6*math.sin(t*3.1)
        p['head_rot'] = (0.3 if stare else 1.6)*math.sin(t*1.3) + 1.2*(e - 0.4)*math.sin(t*4.0)
        p['bob'] += 1.2 * e
        if not walking: p['turn'] = keyed(D.get('look', []), t, 0.0, 0.22)
        # v11 body: bend over from the hips, squat, extra lean, twist (all keyed tracks [[t, value], ...])
        p['bend'] = keyed(D.get('bend', []), t, 0.0, 0.38)
        p['squat'] = keyed(D.get('squat', []), t, 0.0, 0.40)
        p['lean'] += keyed(D.get('lean', []), t, 0.0, 0.38)
        # "toward" tracks: + = toward the segment's focus point (seg "focus": [fx, fy]), whichever side the space
        # manager put him on - so a bend or lean into the illustration survives an automatic placement
        fo = seg.get('focus')
        sgn_f = (1.0 if fo[0] * W > x else -1.0) if fo else 1.0
        p['bend'] += sgn_f * keyed(D.get('bend_to', []), t, 0.0, 0.38)
        p['lean'] += sgn_f * keyed(D.get('lean_to', []), t, 0.0, 0.38)
        if not walking and fo: p['turn'] += sgn_f * keyed(D.get('look_to', []), t, 0.0, 0.22)
        tw = keyed(D.get('twist', []), t, 0.0, 0.3) + sgn_f * keyed(D.get('twist_to', []), t, 0.0, 0.3) + 0.55 * p['turn']
        p['head_rot'] += keyed(D.get('tilt', []), t, 0.0, 0.3)
        b = [(kk[0], BROWS[kk[1]]) for kk in D.get('brows', [])]
        p['brows'] = keyed(b, t, BROWS['neutral'], 0.18)
        if stare: p['brows'] = BROWS['angry']
        bp = 0.0
        for (tt, *_) in D.get('brow_pops', []):
            if 0 <= t - tt < 0.4: bp = -6 * math.sin((t-tt)/0.4*math.pi)
        p['brows'] = (p['brows'][0]+bp, p['brows'][1], p['brows'][2]+bp, p['brows'][3])
        p['arm'] = {s_: arm_state(self.gestures, s_, t) for s_ in 'RL'}
        # pointing at something on one side turns the body a little toward it (and leans into it a touch)
        for g_ in self.gestures:
            if g_.get('pose') == 'point_at' and 'target' in g_ and g_['t'] - 0.1 <= t <= g_['t'] + g_.get('hold', 1.0) + 0.4:
                k_ = ease_io((t - g_['t'] + 0.1) / 0.3) * (1 - ease_io((t - g_['t'] - g_.get('hold', 1.0)) / 0.4))
                sgn = 1.0 if g_['target'][0] * self.W > x else -1.0
                tw += 0.45 * sgn * k_; p['lean'] += 2.5 * sgn * k_
        p['twist'] = max(-1.0, min(1.0, tw))
        # mannerisms that move other parts
        for s_ in 'RL':
            a = p['arm'][s_]
            if a['_target'] == 'adjust_glasses': p['glasses_dy'] = -5 * max(0.0, (a['_reach'] - 0.6) / 0.4) * (0.5 + 0.5 * math.sin(t * 9))
            pass   # hat_tip: the hand only touches the brim - the hat never lifts or comes off
            if a['_target'] == 'mustache': a['bend'] = a.get('bend', 0) + 12 * math.sin(t * 10)
        if walking:
            for s_, sg in (('R', 1), ('L', -1)):
                a = p['arm'][s_]
                if a['hand'] == 'Default':                   # walking arm swing: turn the arm about the shoulder
                    S0 = SHOULDER[s_]; a['E'] = S0 + rot(a['E'] - S0, swing * sg); a['W'] = S0 + rot(a['W'] - S0, swing * sg * 1.15)
        p['eyes'] = 'closed' if self.closed[f] else 'open'
        m = 'Neutral' if stare else self.mouth[f]
        if m == 'Neutral':
            for (a_, b_, v_) in D.get('mouth_hold', []):
                if a_ <= t < b_: m = v_
        p['mouth'] = m
        if stare:
            a_, b_ = [s for s in self.stares if s[0] <= t < s[1]][0]
            info['cam_s'] *= 1 + 0.07 * ease_io((t - a_) / max(0.1, b_ - a_))
        return p, info

    def _cam(self, p, info):
        cam = np.eye(3)
        s_ = info['cam_s']
        ax = p['x']; ay = p['y'] - (FEET[1] - 430) * p['scale']
        if s_ != 1.0: cam = np.array([[s_, 0, ax*(1-s_)], [0, s_, ay*(1-s_)], [0, 0, 1.]]) @ cam
        if info['lean_cam']:
            a = math.radians(info['lean_cam']); px, py = p['x'], self.H * 1.05
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
            cam = np.array([[1, 0, px], [0, 1, py], [0, 0, 1.]]) @ R @ np.array([[1, 0, -px], [0, 1, -py], [0, 0, 1.]]) @ cam
        return cam

    def _physics(self):
        """dangle for the hat rope and the tie: each is a damped pendulum hanging from a point on the head / chest.
        It is pushed only by how that point really moves on screen (walks, entrances, head turns and nods, leans),
        so it swings when he moves and settles when he stops - never on its own. Worked out once for the whole
        timeline, in order, so every frame (even when frames are drawn in separate processes) agrees."""
        if getattr(self, '_dang', None) is not None: return
        n = self.n; out = np.zeros((n, 2)); dt = 1.0 / FPS
        st = [None, None]                                  # per item: (theta, omega, hist of pivot x, segment)
        self._rope = [None] * n; rope = Rope(); rseg = None; hist = []
        for f in range(n):
            p, info = self.frame_pose(f)
            if p is None: st = [None, None]; rseg = None; continue
            M = place_mat(p, self._cam(p, info)); TT, Hh = body_mats(p)
            seg_id = id(info['seg'])
            # the rope: gravity points screen-down (turned into the figure's page space), plus the push of the
            # figure's own movement across the screen (it lags behind, swings, settles)
            Mi = np.linalg.inv(M[:2, :2]); pxu = math.sqrt(abs(np.linalg.det(M[:2, :2])))
            neck = M @ np.array([301.0, 342.0, 1.0])
            if rseg != seg_id:
                rope.reset(TT, Hh); rseg = seg_id; hist = [neck[:2], neck[:2]]
            acc_s = (neck[:2] - 2 * hist[-1] + hist[-2]) / (dt * dt) if abs(info['cam_s'] - 1) < 0.02 else np.zeros(2)
            acc_s = np.clip(acc_s, -9000 * pxu, 9000 * pxu)
            hist = [hist[-1], neck[:2]]
            gdir = Mi @ np.array([0.0, 1.0]); gdir = gdir / (np.linalg.norm(gdir) + 1e-9)
            acc = gdir * G_PAGE - (Mi @ acc_s)
            for _ in range(6): rope.step(TT, Hh, acc, dt / 6)
            self._rope[f] = rope.state()
            for i, (name, cfg) in enumerate(DANGLE.items()):
                A = M @ (Hh if cfg['piv'] == 'H' else TT)
                pv = A @ np.array([cfg['pt'][0], cfg['pt'][1], 1.0])
                body = math.degrees(math.atan2(A[1, 0], A[0, 0]))
                Lpx = cfg['L'] * math.sqrt(abs(np.linalg.det(A[:2, :2])))
                eq = cfg['follow'] * body
                s = st[i]
                if s is None or s[3] != seg_id or abs(pv[0] - s[4]) > 70 * self.k or abs(info['cam_s'] - 1) > 0.02:
                    s = [eq, 0.0, [pv[0], pv[0]], seg_id, pv[0]]    # cut / new shot / popping in: start at rest
                s[4] = pv[0]
                hx = s[2]
                xs = hx[-1] + 0.45 * (pv[0] - hx[-1])               # smoothed pivot (ignores step-by-step jitter)
                ax_ = (xs - 2 * hx[-1] + hx[-2]) / (dt * dt)
                w = 2 * math.pi * cfg['f']; th, om = math.radians(s[0]), s[1]
                for _ in range(4):                                     # four small steps per frame
                    h = dt / 4
                    acc = -w * w * (th - math.radians(eq)) - 2 * cfg['z'] * w * om + cfg['gain'] * ax_ / max(1.0, Lpx)
                    om += acc * h; th += om * h
                s[0], s[1] = math.degrees(th), om; s[2] = [hx[-1], xs]
                st[i] = s
                rel = s[0] - body
                out[f, i] = cfg['lim'] * math.tanh(rel / cfg['lim'])
        self._dang = out

    def draw(self, f, bg):
        p, info = self.frame_pose(f)
        if p is None: return bg
        self._physics()
        p['tie_swing'], p['rope_swing'] = float(self._dang[f, 0]), float(self._dang[f, 1])
        if getattr(self, '_rope', None) is not None and self._rope[f] is not None: p['rope'] = self._rope[f]
        W, H = self.W, self.H
        surf = skia.Surface(W, H); c = surf.getCanvas(); c.clear(skia.ColorTRANSPARENT)
        cam = self._cam(p, info)
        render(c, p, cam)
        rgba = surf.makeImageSnapshot().toarray().astype(np.float32) / 255.0
        a = rgba[..., 3:4]
        sh = cv2.GaussianBlur(rgba[..., 3], (0, 0), 9 * self.k)
        sh = cv2.warpAffine(sh, np.float32([[1, 0, 10 * self.k], [0, 1, 12 * self.k]]), (W, H))[..., None] * 0.22
        out = bg.astype(np.float32)
        out = out * (1 - sh) + np.array([40, 30, 45], np.float32) * sh
        out = out * (1 - a) + rgba[..., :3] * 255.0
        # v11: he can stand BEHIND things in the picture (a desk, a sofa, a doorway): segment "behind" =
        # [[x0, y0, x1, y1], ...] 0-1 boxes where the picture stays on top of him
        bh = info['seg'].get('behind') or []
        if bh:
            m = np.zeros((H, W), np.float32)
            for (x0, y0, x1, y1) in bh: m[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 1.0
            m = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]
            out = out * (1 - m) + bg.astype(np.float32) * m
        return np.clip(out, 0, 255).astype(np.uint8)
