# Narrator performance engine: lip sync, blinks, arm moves between gestures, keyed values, walk.
import math, random
import numpy as np
from puppet import ARM, REST_UP, REST_FORE, wrap, fk_points, ik_hint, front_amount, SHOULDER, UPPER, FORE, TORSO_BASE, rot

FPS = 24

# ------------------------------------------------------------------ easing
def ease_io(t): t = min(max(t, 0), 1); return t*t*(3-2*t)
def ease_out_back(t, k=1.6):
    t = min(max(t, 0), 1); t -= 1; return 1 + t*t*((k+1)*t + k)
def lerp(a, b, k): return a + (b-a)*k
def ease_pose(t):
    """into a gesture: quick out of the start, settles with a small overshoot (about 4%) - snappy but no one-frame jump"""
    t = min(max(t, 0.0), 1.0); return 1 - (1 - t) ** 2 + 0.55 * t * t * (1 - t)

# ------------------------------------------------------------------ lip sync
PH2VIS = {
    'M': 'M', 'B': 'M', 'P': 'M',
    'F': 'F', 'V': 'F',
    'L': 'L', 'TH': 'L', 'DH': 'L',
    'IY': 'Ee', 'IH': 'Ee', 'EY': 'Ee', 'EH': 'Ee', 'Y': 'Ee',
    'AA': 'Aa', 'AE': 'Aa', 'AY': 'Aa', 'AW': 'Aa',
    'AH': 'Uh', 'HH': 'Uh',
    'AO': 'Oh', 'OY': 'Oh', 'OW': 'O',
    'UW': 'W-oo', 'UH': 'W-oo', 'W': 'W-oo',
    'R': 'R', 'ER': 'R',
    'S': 'S', 'Z': 'S', 'SH': 'S', 'ZH': 'S', 'CH': 'S', 'JH': 'S',
    'D': 'D', 'T': 'D', 'N': 'D', 'K': 'D', 'G': 'D', 'NG': 'D',
    'SIL': 'Neutral', '+SPN+': 'Neutral', '+NSN+': 'Neutral',
}
STRONG = {'Aa', 'Oh', 'O', 'W-oo', 'Uh', 'Ee', 'M', 'F'}

def mouth_track(phones, n_frames, lead=1, min_hold=2):
    """One mouth shape per frame. lead = frames the mouth arrives early (reads as in sync)."""
    track = ['Neutral'] * n_frames
    for (a, b, ph, w) in phones:
        v = PH2VIS.get(ph, 'D')
        f0 = max(0, int(round(a*FPS)) - lead); f1 = max(f0+1, int(round(b*FPS)) - lead)
        for f in range(f0, min(f1, n_frames)):
            if v != 'Neutral': track[f] = v
    out = list(track)
    i = 0
    while i < n_frames:
        j = i
        while j < n_frames and track[j] == track[i]: j += 1
        if j - i < min_hold and track[i] != 'Neutral':
            prev = out[i-1] if i > 0 else 'Neutral'
            nxt = track[j] if j < n_frames else 'Neutral'
            pick = prev if prev in STRONG else nxt if nxt in STRONG else prev
            for k in range(i, j): out[k] = pick
        i = j
    return out

# ------------------------------------------------------------------ blinks
def blink_track(n_frames, seed=7, extra=(), quiet=()):
    """closed frames: 3-frame blinks every 2-5 s, sometimes double, plus forced ones (entrances, head turns).
    quiet: (t0,t1) spans with no random blinks (a hard stare)."""
    rnd = random.Random(seed)
    closed = np.zeros(n_frames, bool)
    t = rnd.uniform(0.6, 1.5); times = []
    while t < n_frames / FPS:
        if not any(a <= t < b for a, b in quiet):
            times.append(t)
            if rnd.random() < 0.18: times.append(t + 0.3)
        t += rnd.uniform(2.2, 4.8)
    times += list(extra)
    for bt in times:
        f = int(round(bt*FPS)); closed[f:f+3] = True
    return closed

# ------------------------------------------------------------------ arms
# How an arm moves from one gesture to the next (all angles authored for the R arm; the puppet mirrors L):
#  * the arm state is (up, rel, fore_len): upper-arm angle, elbow bend (forearm angle minus upper-arm angle), shortening
#  * the upper arm never swings through "pointing across the face" (it lives in 20..380 deg), like a real shoulder
#  * the elbow bend can go either way round; three candidate routes are scored (fold one way, fold the other way,
#    or slide the wrist in a straight line) and the most natural one wins: short travel, no elbow over the face,
#    no long time fully folded. A forearm that swings past fully-folded points at the camera, so it is shortened there.
#  * a move that is cut short starts the next one from where the arm really is (no jumps)
#  * depth: how far in front of the body (fa) and in front of the face (fh) the arm is drawn. Coming forward happens
#    early in a move, going back happens late, so a hand is never hidden behind the body while it crosses it.
REST = dict(name='rest', up=REST_UP, fore=REST_FORE, hand='Default', layer='auto')

def spec_of(g, side):
    """a gesture -> full arm spec (angles authored for the R arm; puppet mirrors L)"""
    if g is None or g == 'rest': return REST
    if isinstance(g, str): g = {'pose': g}
    a = ARM.get(g['pose']) or {}
    sp = dict(REST); sp.update({k: v for k, v in a.items()}); sp['name'] = g['pose']
    if 'up' in g: sp['up'] = g['up']
    if 'fore' in g: sp['fore'] = g['fore']
    if g['pose'] == 'please' and side == 'L': sp['hand'] = 'none'
    if 'layer' not in a: sp['layer'] = 'auto'      # (REST's layer must not leak into gestures)
    return sp

def _uw(a):
    """upper-arm angle in the shoulder's range 20..380: it never passes 'pointing across the face'"""
    a = a % 360.0
    return a + 360.0 if a < 20.0 else a

def _state(sp):
    up = _uw(sp['up'])
    return np.array([up, wrap(sp['fore'] - sp['up']), sp.get('fore_len', 1.0)])

def _fold_short(rel, fl):
    """a forearm swinging past fully folded points at the camera: draw it shorter there"""
    f = max(0.0, (abs(rel) - 150.0) / 30.0)
    return fl * (1.0 - 0.45 * min(1.0, f))

def _points(st, side='R'):
    up, rel, fl = st
    return fk_points(up, up + rel, side, _fold_short(rel, fl))

def _depth(sp, side):
    """(in front of body, in front of face) a pose is drawn at when the arm is still"""
    if sp['name'] == 'rest': return np.array([0.0, 0.0])
    d = sp.get('depth')
    if d is not None: return np.array(d, float)
    lay = sp.get('layer', 'auto')
    if lay == 'back': return np.array([0.0, 0.0])
    E, W = _points(_state(sp), side)
    fa = front_amount(E, W)
    if lay == 'front': fa = 1.0
    return np.array([fa, 1.0 if lay == 'head' else 0.0])

HEAD_C, HEAD_R = np.array([300.0, 256.0]), np.array([92.0, 86.0])
def _in_head(P):
    d = (np.atleast_2d(P) - HEAD_C) / HEAD_R
    return (d * d).sum(-1) < 1.0

def _route_cost(A, B, kind):
    ks = np.linspace(0, 1, 17); Ws, Es, cost = [], [], 0.0
    for k in ks:
        st = _blend(A, B, k, kind); E, W = _points(st)
        Es.append(E); Ws.append(W)
        if 0.12 < k < 0.88:
            if _in_head(E)[0]: cost += 40.0                        # elbow over the face: never
            if _in_head((E + W) / 2)[0]: cost += 6.0                # forearm across the face
            if abs(st[1]) > 165: cost += 1.0                        # long time fully folded
            lo, hi = min(A[0], B[0]) - 8.0, max(A[0], B[0]) + 8.0   # the shoulder swinging past both poses (a flail)
            cost += 0.15 * max(0.0, lo - st[0], st[0] - hi)
    Ws, Es = np.array(Ws), np.array(Es)
    # how far the hand wanders from the straight line between the two poses (wide windmill swings look wrong)
    a_, b_ = Ws[0], Ws[-1]; ab = b_ - a_; L2_ = max(1e-6, float(ab @ ab))
    tt = np.clip(((Ws - a_) @ ab) / L2_, 0, 1)
    cost += np.linalg.norm(Ws - (a_ + tt[:, None] * ab), axis=1).max() * 0.06
    cost += np.linalg.norm(np.diff(Ws, axis=0), axis=1).sum() * 0.06
    cost += np.linalg.norm(np.diff(Es, axis=0), axis=1).sum() * 0.03
    return cost

def _blend(A, B, k, kind):
    """arm state at progress k (k may overshoot a little past 1 for the settle)"""
    up = A[0] + (B[0] - A[0]) * k
    fl = A[2] + (B[2] - A[2]) * min(max(k, 0.0), 1.0)
    if kind == 'short' or kind == 'long':
        d = wrap(B[1] - A[1])
        if kind == 'long': d = d - 360.0 if d > 0 else d + 360.0
        # a big elbow swing turns the forearm through the camera a little: shorten it mid-swing (reads as depth,
        # and keeps the hand from sweeping out in a wide flat circle)
        kc = min(max(k, 0.0), 1.0)
        fl = fl * (1.0 - 0.38 * math.sin(math.pi * kc) * min(1.0, max(0.0, abs(d) - 50.0) / 100.0))
        return np.array([up, A[1] + d * k, fl])
    # 'line': the wrist slides on a straight line; the elbow keeps bending the same way the whole time
    EA, WA = _points(A); EB, WB = _points(B)
    W = WA + (WB - WA) * k
    sgn = _line_sign(A, B)
    S0 = SHOULDER['R']; L1 = UPPER['R']; L2 = FORE['R'] * fl
    d = W - S0; dist = float(np.linalg.norm(d))
    dist_c = min(max(dist, abs(L1 - L2) + 0.5), L1 + L2 - 0.3)
    d = d / max(dist, 1e-6) * dist_c
    a = math.degrees(math.acos(np.clip((L1 * L1 + dist_c * dist_c - L2 * L2) / (2 * L1 * dist_c), -1, 1)))
    base = math.degrees(math.atan2(d[1], d[0]))
    best = None
    for s_ in (1, -1):
        E = S0 + rot(np.array([L1, 0.0]), base + s_ * a)
        u = _uw(math.degrees(math.atan2(*(E - S0)[::-1])))
        if abs(u - up) > 180: u += 360.0 if u < up else -360.0
        r = wrap(math.degrees(math.atan2(*(S0 + d - E)[::-1])) - u)
        sc = (0 if (r >= 0) == (sgn >= 0) else 1000) + abs(u - up) * 0.01
        if best is None or sc < best[0]: best = (sc, u, r)
    return np.array([best[1], best[2], fl])

def _line_sign(A, B):
    """which way the elbow bends on a straight-wrist move (0 when the two poses bend opposite ways: no such move)"""
    sa = 0 if abs(A[1]) < 15 else (1 if A[1] > 0 else -1)
    sb = 0 if abs(B[1]) < 15 else (1 if B[1] > 0 else -1)
    if sa and sb and sa != sb: return 0
    return sa or sb or 1

_RC = {}
def _route(A, B):
    key = tuple(np.round(np.r_[A, B], 1))
    if key not in _RC:
        if np.allclose(A, B, atol=0.5): _RC[key] = 'short'
        else:
            kinds = ['short', 'long'] + (['line'] if _line_sign(A, B) else [])
            _RC[key] = min(kinds, key=lambda kd: _route_cost(A, B, kd) + (0.0 if kd == 'short' else 0.8))
        if len(_RC) > 4000: _RC.clear()
    return _RC[key]

def _ramp(d0, d1, k):
    """depth during a move: coming forward finishes early, going back starts late"""
    k = min(max(k, 0.0), 1.0)
    up = d1 > d0
    w = np.where(up, ease_io(min(1.0, k / 0.3)), ease_io(max(0.0, (k - 0.7) / 0.3)))
    return d0 + (d1 - d0) * w

def _timeline(gestures, side):
    evs = sorted([g for g in gestures if g['side'] == side], key=lambda g: g['t'])
    tl = []
    for g in evs:
        tl.append((g['t'], spec_of(g, side), g.get('dur', 0.24)))
        if g.get('hold') is not None: tl.append((g['t'] + g['hold'], REST, 0.32))
    tl.sort(key=lambda x: x[0])
    return tl

def _move(A, dA, sp, side, fr):
    """state + depth at fraction fr of a move from (A, dA) to pose sp"""
    B = _state(sp); dB = _depth(sp, side)
    e = ease_pose(fr) if sp['name'] != 'rest' else ease_io(fr)
    kind = _route(A, B)
    return _blend(A, B, e, kind), _ramp(dA, dB, fr)

def arm_state(gestures, side, t):
    tl = _timeline(gestures, side)
    # walk the keys in order; each move starts from where the arm really is when it begins
    A, dA = _state(REST), np.array([0.0, 0.0])
    s_from, s_to, t0, dur = REST, REST, -99.0, 0.3
    for (tt, sp, d) in tl:
        if tt > t: break
        if t0 > -99.0:
            A, dA = _move(A, dA, s_to, side, min(1.0, (tt - t0) / dur))
        s_from, s_to, t0, dur = s_to, sp, tt, d
    fr = min(1.0, max(0.0, (t - t0) / dur))
    st, dep = _move(A, dA, s_to, side, fr)
    # gentle life: the whole arm sways a touch about the shoulder
    st = st + np.array([1.5 * math.sin(t * 1.7 + (0 if side == 'R' else 2.1)), 0.0, 0.0])
    E, W = _points(st, side)
    show = s_to if fr > 0.45 else s_from
    cfg = dict(E=E, W=W, fore_len=_fold_short(st[1], st[2]), hand=show['hand'],
               layer=show.get('layer', 'auto') if show['name'] != 'rest' else 'auto', fa_min=float(dep[0]), fh_min=float(dep[1]))
    cfg['up'] = st[0]; cfg['fore'] = st[0] + st[1]
    for k_ in ('hand_scale', 'hand_off', 'tuck'):
        if k_ in show: cfg[k_] = show[k_]
    b0, b1 = s_from.get('bend', 0.0), s_to.get('bend', 0.0)        # the wrist turns smoothly
    cfg['bend'] = b0 + (b1 - b0) * ease_io(fr)
    cfg['_name'] = show['name']; cfg['_reach'] = fr if s_to['name'] != 'rest' else 1 - fr
    cfg['_target'] = s_to['name']
    return cfg

# ------------------------------------------------------------------ keyed values
def keyed(keys, t, default, dur=0.25):
    keys = sorted(keys, key=lambda k: k[0])
    v_prev, v_cur, t0 = default, default, -99.0
    for (tt, v) in keys:
        if tt <= t: v_prev, v_cur, t0 = v_cur, v, tt
    k = ease_io((t - t0) / dur)
    if isinstance(v_cur, (tuple, list)):
        return tuple(lerp(a, b, k) for a, b in zip(v_prev, v_cur))
    return lerp(v_prev, v_cur, k)

# ------------------------------------------------------------------ walk
def walk_offsets(phase):
    s = math.sin(phase * 2*math.pi)
    bob = abs(s) * 7; lean = s * 3.0
    legs = {'R': (-s*4, max(0.0, s) * 9), 'L': (-s*4, max(0.0, -s) * 9)}
    return bob, lean, legs, s * 10
