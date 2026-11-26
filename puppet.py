# Truth Butcher narrator puppet: cut-out rig built from TB_FINAL_RIG parts.
# Page coordinates = Illustrator artboard units (595.28 x 841.89). "R" = character's right = screen left.
import json, math, os
import numpy as np, cv2, skia

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.join(HERE, 'parts')
META = json.load(open(os.path.join(PD, 'meta.json')))
S = META['scale']

def rad(a): return math.radians(a)
def wrap(a):
    while a > 180: a -= 360
    while a < -180: a += 360
    return a
def ang(v): return math.degrees(math.atan2(v[1], v[0]))
def rot(v, a):
    c, s = math.cos(rad(a)), math.sin(rad(a)); return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1]])

# ---------------------------------------------------------------- skeleton (rest pose, page units)
SHOULDER = {'R': np.array([240., 350.]), 'L': np.array([362., 350.])}
ELBOW    = {'R': np.array([205., 412.]), 'L': np.array([400., 412.])}
WRIST    = {'R': np.array([178., 480.]), 'L': np.array([426., 480.])}
HIP      = {'R': np.array([262., 528.]), 'L': np.array([344., 528.])}
KNEE     = {'R': np.array([256., 615.]), 'L': np.array([352., 615.])}
ANKLE    = {'R': np.array([252., 700.]), 'L': np.array([356., 700.])}
NECK = np.array([301., 342.])
FEET = np.array([302., 738.])           # ground contact point between the shoes
TORSO_BASE = np.array([302., 552.])
UPPER = {k: float(np.linalg.norm(ELBOW[k]-SHOULDER[k])) for k in 'RL'}
FORE  = {k: float(np.linalg.norm(WRIST[k]-ELBOW[k])) for k in 'RL'}

# ---------------------------------------------------------------- hand library
# For every drawing: wrist point (u,v as a fraction of the drawing's box) and the forearm direction
# (screen degrees: 0 = right, 90 = down, -90 = up) that the drawing was made for.
# The puppet turns each hand so that this direction lines up with the actual forearm, and when the
# forearm points the other way it uses the mirrored drawing from the other hand's library instead,
# so a hand is never shown upside-down or pointing against its arm.
# Each drawing: the two ends of its cuff opening (u,v in % of the drawing's box). The puppet puts the
# middle of that opening on the wrist and turns the hand so it points straight out of the sleeve
# (at right angles to the opening). Measured on the drawings at large size.
CUFF_R = {
    'Four_Finger_Closed': ((9, 94), (84, 95)),
    'Stop':               ((13, 95), (71, 94)),
    'Five_Finger':        ((21, 96), (70, 95)),
    'Four_Finger':        ((20, 95), (88, 94)),
    'Three_Finger':       ((16, 95), (76, 94)),
    'Two_Finger':         ((10, 95), (92, 94)),
    'Pointing_Side':      ((2, 48), (6, 100)),
    'Finger_Crossed':     ((12, 96), (88, 94)),
    'Call_Me':            ((1, 46), (7, 97)),
    'Middle_Finger':      ((18, 96), (90, 95)),
    'One_Finger':         ((13, 96), (82, 95)),
    'Hold_Hand':          ((93, 44), (86, 99)),
    'Thumb_Up':           ((1, 49), (4, 98)),
}
def _cuff_entry(name, A, B, side):
    from math import atan2, degrees
    import numpy as _np
    A = _np.array(A, float)/100; B = _np.array(B, float)/100
    if side == 'L': A[0] = 1-A[0]; B[0] = 1-B[0]
    x, y, w, h = box(hand_part(side, name))
    Ap = _np.array([x+A[0]*w, y+A[1]*h]); Bp = _np.array([x+B[0]*w, y+B[1]*h])
    C = (Ap+Bp)/2; d = Bp-Ap; n = _np.array([-d[1], d[0]])
    ctr = _np.array([x+w/2, y+h/2])
    if n @ (ctr-C) < 0: n = -n
    return C, degrees(atan2(n[1], n[0]))
def _build(side):
    out = {}
    for k, (A, B) in CUFF_R.items():
        C, a = _cuff_entry(k, A, B, side); out[k] = ('pt', C, a)
    x, y, w, h = box(hand_part(side, 'Default'))
    out['Default'] = ('pt', WRIST[side].copy(), ang(WRIST[side]-ELBOW[side]))
    for k, (u, v) in (('Please', (50, 93)), ('Finger_Forward', (55, 55))):
        x, y, w, h = box(hand_part(side, k)); uu = u/100 if side == 'R' else 1-u/100
        out[k] = ('pt', np.array([x+uu*w, y+v/100*h]), None)
    return out
GESTURES = list(CUFF_R) + ['Please', 'Finger_Forward']

def hand_part(side, name):
    if name == 'Default':
        return 'hand_%s_Default_%s_Hand' % (side, 'Right' if side == 'R' else 'Left')
    return 'hand_%s_%s' % (side, name)

_HAND = {}
def HAND(side):
    if side not in _HAND: _HAND[side] = _build(side)
    return _HAND[side]

VISEMES = ['F', 'R', 'D', 'S', 'Aa', 'Oh', 'W-oo', 'O', 'Ee', 'L', 'Uh', 'M', 'Surprised', 'Smile', 'Neutral']

# ---------------------------------------------------------------- images
_IM = {}
def img(name):
    if name not in _IM:
        im = skia.Image.open(os.path.join(PD, name + '.png'))
        _IM[name] = im.withDefaultMipmaps()
    return _IM[name]
SAMP = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)

def box(name):
    p = META['parts'][name]; return p['x']/S, p['y']/S, p['w']/S, p['h']/S

# ---------------------------------------------------------------- drawing helpers
class Ctx:
    def __init__(self, canvas, M):
        self.c = canvas; self.M = M            # M: 3x3 page->screen
    def pt(self, P):
        P = np.asarray(P, float); q = P @ self.M[:2, :2].T + self.M[:2, 2]; return q

def affine(a=0.0, s=1.0, t=(0, 0), about=(0, 0), sx=None, sy=None):
    """3x3: rotate a deg and scale about 'about', then translate by t."""
    sx = s if sx is None else sx; sy = s if sy is None else sy
    c, sn = math.cos(rad(a)), math.sin(rad(a))
    A = np.array([[c*sx, -sn*sy, 0], [sn*sx, c*sy, 0], [0, 0, 1.]])
    T1 = np.array([[1, 0, -about[0]], [0, 1, -about[1]], [0, 0, 1.]])
    T2 = np.array([[1, 0, about[0]+t[0]], [0, 1, about[1]+t[1]], [0, 0, 1.]])
    return T2 @ A @ T1

def skm(M):
    return skia.Matrix.MakeAll(M[0,0], M[0,1], M[0,2], M[1,0], M[1,1], M[1,2], 0, 0, 1)

def draw_rigid(ctx, name, T=np.eye(3), alpha=1.0, blend=None):
    if alpha <= 0.003: return
    x, y, w, h = box(name)
    P = ctx.M @ T @ np.array([[1/S, 0, x], [0, 1/S, y], [0, 0, 1.]])
    ctx.c.save(); ctx.c.concat(skm(P))
    paint = skia.Paint(AntiAlias=True)
    if alpha < 1: paint.setAlphaf(alpha)
    if blend is not None: paint.setBlendMode(blend)
    ctx.c.drawImage(img(name), 0, 0, SAMP, paint)
    ctx.c.restore()

def draw_mesh(ctx, name, fn, nx=14, ny=22, alpha_fn=None, tint=None, off=(0.0, 0.0), blur=0.0):
    """Draw a part through a deformation fn(page points Nx2) -> page points Nx2.
    alpha_fn(rest points) -> 0..1 per point keeps only part of the drawing (used to bring the forearm forward)."""
    x, y, w, h = box(name)
    pad = 2.0
    xs = np.linspace(x-pad, x+w+pad, nx+1); ys = np.linspace(y-pad, y+h+pad, ny+1)
    G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    D = fn(G)
    Q = D @ ctx.M[:2, :2].T + ctx.M[:2, 2] + np.asarray(off, float)
    tex = (G - [x, y]) * S
    pos = [skia.Point(float(a), float(b)) for a, b in Q]
    tx = [skia.Point(float(a), float(b)) for a, b in tex]
    idx = []
    for j in range(ny):
        for i in range(nx):
            a = j*(nx+1)+i; b = a+1; c = a+nx+1; d = c+1
            idx += [a, b, c, b, d, c]
    cols = None; mode = skia.BlendMode.kDst
    if alpha_fn is not None:
        al = np.clip(alpha_fn(G), 0, 1)
        cols = [skia.ColorSetARGB(int(round(a*255)), 255, 255, 255) for a in al]
        mode = skia.BlendMode.kModulate
    V = skia.Vertices.MakeCopy(skia.Vertices.kTriangles_VertexMode, pos, tx, cols, idx)
    im = img(name)
    paint = skia.Paint(AntiAlias=True)
    paint.setShader(im.makeShader(skia.TileMode.kDecal, skia.TileMode.kDecal, SAMP))
    if tint is not None: paint.setColorFilter(skia.ColorFilters.Blend(tint, skia.BlendMode.kSrcIn))
    if blur > 0: paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    ctx.c.drawVertices(V, paint, mode)

SH_SKIN = (0.35, -12.0, 7.0)     # (turn at the very top, ramp start, ramp end) along the arm from the shoulder
FRONT_FADE = (24.0, 4.0)        # a sleeve in front of the body starts this far down the arm, with this soft edge

def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)

def apply(T, P):
    return P @ T[:2, :2].T + T[:2, 2]

# ---------------------------------------------------------------- IK
def ik(side, S0, target, elbow='out'):
    L1, L2 = UPPER[side], FORE[side]
    d = target - S0; dist = float(np.linalg.norm(d))
    dist_c = min(max(dist, abs(L1-L2)+1.0), L1+L2-0.5)
    if dist > 1e-6: d = d/dist*dist_c
    a = math.degrees(math.acos(np.clip((L1*L1+dist_c*dist_c-L2*L2)/(2*L1*dist_c), -1, 1)))
    base = ang(d)
    cands = []
    for sgn in (1, -1):
        E = S0 + rot(np.array([L1, 0.]), base + sgn*a)
        cands.append(E)
    out_dir = -1 if side == 'R' else 1
    key = (lambda E: E[0]*out_dir) if elbow == 'out' else (lambda E: -E[0]*out_dir) if elbow == 'in' else (lambda E: E[1])
    E = max(cands, key=key)
    W = S0 + d
    return E, W

def fk_points(up, fore, side, fore_len=1.0):
    """elbow and wrist (page units) for angles authored for the R arm (mirrored for L)"""
    if side == 'L': up, fore = 180 - up, 180 - fore
    E = SHOULDER[side] + rot(np.array([UPPER[side], 0.]), up)
    return E, E + rot(np.array([FORE[side] * fore_len, 0.]), fore)

def ik_hint(side, W, hint, fore_len=1.0):
    """elbow for a wrist target: of the two possible elbows, the one nearest 'hint' (keeps moves continuous)"""
    S0 = SHOULDER[side]; L1, L2 = UPPER[side], FORE[side] * fore_len
    d = np.asarray(W, float) - S0; dist = float(np.linalg.norm(d))
    dist_c = min(max(dist, abs(L1 - L2) + 0.5), L1 + L2 - 0.3)
    if dist > 1e-6: d = d / dist * dist_c
    a = math.degrees(math.acos(np.clip((L1 * L1 + dist_c * dist_c - L2 * L2) / (2 * L1 * dist_c), -1, 1)))
    base = ang(d)
    cands = [S0 + rot(np.array([L1, 0.]), base + sg * a) for sg in (1, -1)]
    E = min(cands, key=lambda c: float(np.linalg.norm(c - hint)))
    return E, S0 + d

_TM = {}
def torso_inside(P):
    """True where page points fall on the torso drawing (its opaque pixels)"""
    if 'm' not in _TM:
        a = img('torso').toarray()[:, :, 3] > 100
        x, y, w, h = box('torso'); _TM['m'] = (a, x, y)
    a, x, y = _TM['m']
    P = np.atleast_2d(np.asarray(P, float))
    ij = np.round((P - [x, y]) * S).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < a.shape[1]) & (ij[:, 1] < a.shape[0])
    out = np.zeros(len(P), bool); out[ok] = a[ij[ok, 1], ij[ok, 0]]
    return out

_HM = {}
def head_inside(P):
    """True where page points fall on the face or the hat (head at rest)"""
    if 'm' not in _HM:
        ms = []
        for nm in ('face', 'hat'):
            a = img(nm).toarray()[:, :, 3] > 60; x, y, w, h = box(nm); ms.append((a, x, y))
        _HM['m'] = ms
    P = np.atleast_2d(np.asarray(P, float)); out = np.zeros(len(P), bool)
    for a, x, y in _HM['m']:
        ij = np.round((P - [x, y]) * S).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < a.shape[1]) & (ij[:, 1] < a.shape[0])
        o = np.zeros(len(P), bool); o[ok] = a[ij[ok, 1], ij[ok, 0]]; out |= o
    return out

def _arm_samples(E, W, hand_len):
    d = W - E; n = max(1e-6, float(np.linalg.norm(d))); u = d / n
    return np.array([E + d * t for t in np.linspace(0.3, 1.0, 8)] + [W + u * hand_len * f for f in (0.25, 0.5, 0.75, 1.0)])

def head_amount(E, W, hand_len=26.0, S0=None):
    """1 when any part of the arm or hand lies over the face / hat: an arm is never behind the head, so it comes in
    front the moment it touches it (the overlap is tiny at that moment, so the switch never shows). 0 otherwise."""
    d = W - E; n_ = max(1e-6, float(np.linalg.norm(d))); u = d / n_; nr = np.array([-u[1], u[0]])
    pts = [E + d * t + nr * o for t in np.linspace(0.0, 1.0, 9) for o in (-18.0, 0.0, 18.0)]
    pts += [W + u * hand_len * f + nr * o for f in (0.3, 0.65, 1.0) for o in (-10.0, 0.0, 10.0)]
    if S0 is not None:
        e = E - S0; ne = max(1e-6, float(np.linalg.norm(e))); ue = e / ne; nre = np.array([-ue[1], ue[0]])
        pts += [S0 + e * t + nre * o for t in np.linspace(0.45, 1.0, 5) for o in (-20.0, 0.0, 20.0)]
    return 1.0 if head_inside(np.array(pts)).any() else 0.0

def front_amount(E, W, hand_len=26.0):
    """how much of the forearm + hand lies over the body: 0 = beside it (draw behind), 1 = across it (draw in front)"""
    fr = float(torso_inside(_arm_samples(E, W, hand_len)).mean())
    return float(smoothstep(0.1, 0.5, fr))


# ---------------------------------------------------------------- sleeve (drawn as a clean tube, any elbow bend)
# Measured from the arm drawing: ~51 units wide at the upper arm, ~49 at the elbow, ~42 at the cuff, a 2.35-unit
# burgundy outline, centre line ~2.5 units to the outside of the bones. Drawing it as one tube (the union of
# straight pieces plus a round elbow) means the elbow never pinches, folds or cuts, whatever the bend.
SLEEVE_FILL = skia.Color(29, 22, 63)
SLEEVE_LINE = skia.Color(86, 2, 42)
SLEEVE_OW = 2.35
ARMPIT = (27.3, 0.35)             # the sleeve's underside flares into the armpit above s=30 (width there, flare per unit)
ROOT_S = 32.0                     # a swung-away arm: from here up the sleeve keeps its width and ends in a round shoulder
ROOT_CAP = 1.0                    # how round the top of that shoulder is (1 = a full circle)
ROOT_START = 18.0                 # where the round shoulder sits along the arm
ROOT_SWAP = (37.0, 48.0)          # upper-arm turn (deg from rest) over which the drawn shoulder hands over to the round one
SLEEVE_CUT = 34.0                 # down to here the sleeve is the arm drawing (shoulder), below it the tube
# half-widths (outer side, inner side) measured off the arm drawing, by distance along the bones from the shoulder
def _measure_profile(side):
    """half-widths (outer, inner) of the arm drawing at its half-coverage edge, every 2 units along the bones from
    the shoulder (inner side capped where the drawing's hidden shoulder corner begins)"""
    al = img('arm_' + side).toarray()[..., 3].astype(np.float32) / 255.0
    x, y, w, h = box('arm_' + side)
    S0, E0, W0 = SHOULDER[side], ELBOW[side], WRIST[side]
    L1 = float(np.linalg.norm(E0 - S0)); d = np.arange(0, 60, 0.05, dtype=np.float32)
    rows = []
    for s in np.arange(-10, 146.1, 2.0):
        A_, B_, ss = (S0, E0, s) if s < L1 else (E0, W0, s - L1)
        u = (B_ - A_) / np.linalg.norm(B_ - A_); n = np.array([-u[1], u[0]]) * (1 if side == 'R' else -1)
        c = A_ + u * ss; ext = []
        for sg in (1, -1):
            P_ = c[None, :] + (n * sg)[None, :] * d[:, None]
            mx = ((P_[:, 0] - x) * S).astype(np.float32).reshape(1, -1); my = ((P_[:, 1] - y) * S).astype(np.float32).reshape(1, -1)
            v = cv2.remap(al, mx, my, cv2.INTER_LINEAR, borderValue=0)[0]
            k = np.nonzero((v[:-1] >= 0.5) & (v[1:] < 0.5))[0]
            if len(k) == 0: ext.append(0.0); continue
            k = k[0]; ext.append(float(d[k] + 0.05 * (v[k] - 0.5) / max(1e-6, v[k] - v[k + 1])))
        rows.append([s, ext[0], min(ext[1], ARMPIT[0] + ARMPIT[1] * (30.0 - s)) if s < 30 else ext[1]])
    return np.array(rows)

_PROFS = {}
def sleeve_profile(side):
    if side not in _PROFS: _PROFS[side] = _measure_profile(side)
    return _PROFS[side]

def _poly_cw(path, pts):
    pts = np.asarray(pts, float)
    a = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if a < 0: pts = pts[::-1]
    path.moveTo(*map(float, pts[0]))
    for q in pts[1:]: path.lineTo(*map(float, q))
    path.close()

class Sleeve:
    """the sleeve as one clean tube from the shoulder through the elbow to the cuff (page units), shaped like the
    arm drawing. Drawn as the union of straight pieces plus a round elbow, so it never pinches, folds or cuts at any
    bend. s = distance along the bones from the shoulder."""
    def __init__(self, side, S0, E, W):
        self.side = side
        self.P = [np.asarray(S0, float), np.asarray(E, float), np.asarray(W, float)]
        self.L1 = float(np.linalg.norm(self.P[1] - self.P[0])); self.L2 = float(np.linalg.norm(self.P[2] - self.P[1]))
        self.R1, self.R2 = UPPER[side], FORE[side]
        self.L = self.L1 + self.L2
        self.s0, self.s1 = -10.0, self.L + 1.5                      # top (tucked under the torso) .. cuff
    def frame(self, s):
        """bone point, direction, outward normal at s"""
        if s <= self.L1: A, B, ss = self.P[0], self.P[1], s
        else: A, B, ss = self.P[1], self.P[2], s - self.L1
        u = (B - A) / max(1e-6, float(np.linalg.norm(B - A)))
        n = np.array([-u[1], u[0]]) * (1 if self.side == 'R' else -1)
        return A + u * ss, u, n
    def width(self, s):
        """(outer, inner) half-width at s, from the drawing (a shortened forearm keeps its shape)"""
        r = s if s <= self.L1 else self.R1 + (s - self.L1) * self.R2 / max(1e-6, self.L2)
        pr = sleeve_profile(self.side)
        return float(np.interp(r, pr[:, 0], pr[:, 1])), float(np.interp(r, pr[:, 0], pr[:, 2]))
    def path(self, sa=None, sb=None, shrink=0.0, flat_start=False, taper=0.0, root=False):
        """union outline of the tube between sa and sb, edges pulled in by shrink"""
        sa = self.s0 if sa is None else max(self.s0, sa); sb = self.s1 if sb is None else min(self.s1, sb)
        p = skia.Path(); p.setFillType(skia.PathFillType.kWinding)
        if sb <= sa: return p
        for seg, (lo, hi) in enumerate(((self.s0, self.L1), (self.L1, self.s1))):
            a, b = max(sa, lo), min(sb, hi)
            if b <= a + 1e-6: continue
            eps = 1e-4 if seg == 1 else -1e-4
            n = self.frame(self.L1 + eps)[2]
            ss = np.linspace(a, b, max(2, int((b - a) / 4) + 2))
            for s_a, s_b in zip(ss[:-1], ss[1:]):
                ca = self.frame(max(s_a, self.L1 + eps) if seg == 1 else min(s_a, self.L1 + eps))[0]
                cb = self.frame(max(s_b, self.L1 + eps) if seg == 1 else min(s_b, self.L1 + eps))[0]
                (oa, ia), (ob, ib) = self.width(max(s_a, ROOT_S) if root else s_a), self.width(max(s_b, ROOT_S) if root else s_b)
                if taper:                                           # start slimmer (hides under the drawing above it)
                    ta, tb = taper * max(0.0, 1 - (s_a - sa) / 8.0), taper * max(0.0, 1 - (s_b - sa) / 8.0)
                    oa, ia, ob, ib = oa - ta, ia - ta, ob - tb, ib - tb
                _poly_cw(p, [ca + n * (oa - shrink), cb + n * (ob - shrink), cb - n * (ib - shrink), ca - n * (ia - shrink)])
        if sa < self.L1 < sb:                                       # round elbow (both bones' sides meet on it)
            o, i = self.width(self.L1)
            for eps in (-1e-3, 1e-3):
                c, _, n = self.frame(self.L1 + eps)
                cc = c + n * (o - i) / 2
                p.addCircle(float(cc[0]), float(cc[1]), (o + i) / 2 - shrink, skia.PathDirection.kCW)
        if root:                                                    # round shoulder: the arm swung well away from rest
            c, u, n = self.frame(sa); o, i = self.width(ROOT_S); cc = c + n * (o - i) / 2; hw = (o + i) / 2 - shrink
            ov = skia.Path(); ov.addOval(skia.Rect.MakeLTRB(-ROOT_CAP * hw, -hw, ROOT_CAP * hw, hw), skia.PathDirection.kCW)
            ov.transform(skia.Matrix.Concat(skia.Matrix.Translate(float(cc[0]), float(cc[1])), skia.Matrix.RotateDeg(math.degrees(math.atan2(u[1], u[0])))))
            p.addPath(ov)
        if sb >= self.s1 - 1e-6:                                    # cuff: a flattened round end
            c, u, n = self.frame(self.s1)
            o, i = self.width(self.s1); hw = (o + i) / 2 - shrink; cc = c + n * (o - i) / 2
            ang_ = math.degrees(math.atan2(u[1], u[0]))
            ov = skia.Path(); ov.addOval(skia.Rect.MakeLTRB(-0.3 * hw, -hw, 0.3 * hw, hw), skia.PathDirection.kCW)
            ov.transform(skia.Matrix.Concat(skia.Matrix.Translate(float(cc[0]), float(cc[1])), skia.Matrix.RotateDeg(ang_)))
            p.addPath(ov)
        return p

def draw_sleeve(canvas, sl, sa=None, sb=None, flat_start=False, alpha=1.0, ow=SLEEVE_OW, taper=0.0, root=False):
    if alpha <= 0.003: return
    pl = skia.Paint(AntiAlias=True, Color=SLEEVE_LINE); pf = skia.Paint(AntiAlias=True, Color=SLEEVE_FILL)
    if alpha < 1: canvas.saveLayerAlpha(None, int(round(alpha * 255)))
    canvas.drawPath(sl.path(sa, sb, 0.0 if ow == SLEEVE_OW else SLEEVE_OW - ow, flat_start, taper, root), pl)
    canvas.drawPath(sl.path(sa, sb, SLEEVE_OW, flat_start, taper, root), pf)
    if alpha < 1: canvas.restore()

# ---------------------------------------------------------------- pose
def default_pose():
    return dict(
        x=960, y=1040, scale=1.0, alpha=1.0,     # screen position of FEET and px per page unit
        lean=0.0, bob=0.0, breathe=0.0, squash=0.0,
        head_rot=0.0, head_dx=0.0, head_dy=0.0, turn=0.0,
        arm={'R': None, 'L': None},             # None = hanging; else dict(w=(x,y) wrist target page, elbow, hand, bend, front)
        legs={'R': (0.0, 0.0), 'L': (0.0, 0.0)},  # (swing deg, lift page units)
        eyes='open', brows=(0, 0, 0, 0), mouth='Neutral',
        twist=0.0,          # v11: the body turns a little toward screen right (+) / left (-): chest narrows, tie and rope slide over
        bend=0.0,           # v11: upper body leans over from the hips (deg, + = toward screen right)
        squat=0.0,          # v11: 0..1 knees bend outward, body lowers (feet stay planted)
        rope=None,          # v11: simulated hat rope (from direct.py): dict(L=pts, R=pts, tail=pts) in page units
    )

TIE_KNOT = np.array([300.0, 324.0])      # the tie swings from its knot
ROPE_TOP = (268.0, 300.0)                # the hat rope is held from here (y) and hangs free by here (y)

HIPC = np.array([302.0, 530.0])        # where the upper body bends over the legs
SQUAT_DROP = 88.0                       # how far the hips come down in a full squat (page units)
TWIST_SQ, TWIST_SH = 0.10, 4.0          # chest narrows by up to 10 %, the whole upper body slides a little

def base_mat(p):
    """the whole figure: lean about the feet, squash, bob"""
    sq = p['squash']
    return affine(p['lean'], sx=1+sq*0.6, sy=1-sq, about=FEET, t=(0, -p['bob']))

def body_mats(p):
    """torso and head transforms (page units) for a pose: squat lowers the upper body, bend turns it over the hips,
    twist narrows the chest toward where he faces (a flat cut-out made to read like a turn)"""
    B = base_mat(p)
    tw = float(np.clip(p.get('twist', 0.0), -1, 1))
    U = B @ affine(0, t=(0, SQUAT_DROP * p.get('squat', 0.0))) @ affine(p.get('bend', 0.0), about=HIPC)
    U = U @ affine(0, sx=1 - TWIST_SQ * abs(tw), about=(301.0, 450.0), t=(TWIST_SH * tw, 0))
    br = p['breathe']
    TT = U @ affine(0, sx=1+0.012*br, sy=1+0.018*br, about=TORSO_BASE)
    H = TT @ affine(p['head_rot'], t=(p['head_dx'], p['head_dy']), about=NECK)
    return TT, H

def _seg_map(P, S0, E0, S1, E1):
    """map points from segment S0-E0 to S1-E1 (along-length stretches, width kept)"""
    u0 = E0 - S0; L0 = np.linalg.norm(u0); u0 = u0 / L0; n0 = np.array([-u0[1], u0[0]])
    u1 = E1 - S1; n1 = np.array([-u1[1], u1[0]]); n1 = n1 / (np.linalg.norm(n1) + 1e-9)
    d = P - S0; a = (d @ u0) / L0; b = d @ n0
    return S1 + a[:, None] * u1[None] + b[:, None] * n1[None]

def leg_warp(side, p):
    """page -> page warp of one leg drawing for squat (knees bend out, thighs foreshorten) and twist"""
    sq = float(p.get('squat', 0.0)); tw = float(np.clip(p.get('twist', 0.0), -1, 1))
    Hh, K, A = HIP[side], KNEE[side], ANKLE[side]
    out = -1.0 if side == 'R' else 1.0                    # R leg is on screen left
    H1 = Hh + np.array([TWIST_SH * tw * 0.6 - out * 4 * sq, SQUAT_DROP * sq])
    A1 = A.copy()
    K1 = (H1 + A1) / 2 + np.array([out * 62 * sq + 2 * tw, -6 * sq])
    def f(P):
        P = np.asarray(P, float)
        if sq < 1e-3 and abs(tw) < 1e-3: return P
        th = _seg_map(P, Hh, K, H1, K1); sh = _seg_map(P, K, A, K1, A1)
        y = P[:, 1]
        w = smoothstep(K[1] - 10, K[1] + 10, y)[:, None]
        Q = (1 - w) * th + w * sh
        wf = smoothstep(A[1] - 14, A[1] + 2, y)[:, None]          # shoes stay flat on the ground
        return (1 - wf) * Q + wf * (P + (A1 - A))
    return f

def place_mat(p, cam=np.eye(3)):
    return cam @ np.array([[p['scale'], 0, p['x'] - FEET[0]*p['scale']],
                           [0, p['scale'], p['y'] - FEET[1]*p['scale']], [0, 0, 1.]])

def render(canvas, pose, cam=np.eye(3)):
    """cam: extra 3x3 applied after the puppet placement (shot framing)."""
    p = pose
    place = np.array([[p['scale'], 0, p['x'] - FEET[0]*p['scale']],
                      [0, p['scale'], p['y'] - FEET[1]*p['scale']], [0, 0, 1.]])
    ctx = Ctx(canvas, cam @ place)
    TT, H = body_mats(p)
    B = base_mat(p)

    # legs: squat/twist warp, then a rigid swing about the hip, lifted (walking)
    def leg_fn(side):
        sw, lift = p['legs'][side]
        T = B @ affine(sw, about=HIP[side], t=(0, -lift))
        wf = leg_warp(side, p)
        return lambda P: apply(T, wf(P))

    # arms
    arm_info = {}
    for side in 'RL':
        a = p['arm'][side]
        S0 = SHOULDER[side]
        if a is None:
            arm_info[side] = dict(E=ELBOW[side], W=WRIST[side], hand='Default', bend=0, front='back', fa=0.0, fh=0.0, T=TT)
        else:
            if 'E' in a and 'W' in a:                # solved by the animator (wrist path + elbow hint)
                E, W = np.asarray(a['E'], float), np.asarray(a['W'], float)
            elif 'w' in a:
                E, W = ik(side, S0, np.array(a['w'], float), a.get('elbow', 'out'))
            else:                                    # forward kinematics, angles authored for the R arm
                up, fo = a['up'], a['fore']
                if side == 'L': up, fo = 180 - up, 180 - fo
                E = S0 + rot(np.array([UPPER[side], 0.]), up)
                W = E + rot(np.array([FORE[side]*a.get('fore_len', 1.0), 0.]), fo)
            # depth: the animator's minimum (comes forward early, goes back late) or the geometry, whichever is more
            lay = a.get('layer', 'auto')
            fa = max(a.get('fa_min', 0.0), front_amount(E, W))
            fh = max(a.get('fh_min', 1.0 if lay == 'head' and 'fh_min' not in a else 0.0), head_amount(E, W, S0=SHOULDER[side]))
            if lay == 'front': fa = 1.0
            if lay == 'back': fa = fh = 0.0
            arm_info[side] = dict(E=E, W=W, fore_len=a.get('fore_len', 1.0), hand=a.get('hand', 'Default'), bend=a.get('bend', 0.0),
                                  front=lay, fa=min(1.0, fa), fh=min(1.0, fh), T=TT, cfg=a)

    def arm_fn(side):
        info = arm_info[side]; T = info['T']
        S0, E0, W0 = SHOULDER[side], ELBOW[side], WRIST[side]
        E1, W1 = info['E'], info['W']
        dU = wrap(ang(E1-S0) - ang(E0-S0)); dF = wrap(ang(W1-E1) - ang(W0-E0))
        axis = (W0-S0)/np.linalg.norm(W0-S0)
        fl = info.get('fore_len', 1.0)
        fdir = (W0-E0)/np.linalg.norm(W0-E0)
        def f(P):
            s = (P - E0) @ axis
            wF = smoothstep(-10, 10, s)[:, None]
            cF, sF = math.cos(rad(dF)), math.sin(rad(dF))
            RF = np.array([[cF, -sF], [sF, cF]])
            # shoulder skinning: the very top of the sleeve (tucked behind the torso) turns less than the rest, like
            # cloth at the armhole, so a big swing never flips the shoulder cap out past the body outline
            wS = SH_SKIN[0] + (1 - SH_SKIN[0]) * smoothstep(SH_SKIN[1], SH_SKIN[2], (P - S0) @ axis)
            aU = rad(dU) * wS; cU, sU = np.cos(aU), np.sin(aU)
            q0 = P - S0
            pu = np.stack([q0[:, 0] * cU - q0[:, 1] * sU, q0[:, 0] * sU + q0[:, 1] * cU], -1) + S0
            q = P - E0
            if fl != 1.0:                     # forearm pointing at the camera: shorten it along its length
                along = (q @ fdir)[:, None]; q = q - along*fdir + along*fl*fdir
            pf = q @ RF.T + E1
            return apply(T, (1-wF)*pu + wF*pf)
        return f

    def front_alpha(side, k):
        # the whole sleeve comes in front of the body; its top melts into the shoulder (same sweater) so there is
        # no seam where it leaves the torso. k = how much it is in front (fades in/out as the hand crosses the body edge)
        S0, E0, W0 = SHOULDER[side], ELBOW[side], WRIST[side]
        axis = (W0-S0)/np.linalg.norm(W0-S0)
        return lambda P: k * smoothstep(FRONT_FADE[0], FRONT_FADE[1], (P - S0) @ axis)

    def head_alpha(side, k):
        # in front of the face: the forearm only (the upper arm stays where it is); it melts in just past the elbow
        S0, E0, W0 = SHOULDER[side], ELBOW[side], WRIST[side]
        axis = (W0-S0)/np.linalg.norm(W0-S0)
        s_el = (E0 - S0) @ axis
        return lambda P: k * smoothstep(s_el - 2, s_el + 14, (P - S0) @ axis)

    def draw_hand(side, alpha=1.0):
        info = arm_info[side]
        W1, E1 = info['W'], info['E']
        name = info['hand']
        if name == 'Default' and p['arm'][side] is None:
            draw_rigid(ctx, hand_part(side, 'Default'), info['T'], alpha); return
        fa = ang(W1 - E1)
        best = None
        for lib in (side, 'L' if side == 'R' else 'R'):
            if name == 'Default' and lib != side: continue
            _, cuff, axis = HAND(lib)[name]
            r = 0.0 if axis is None else wrap(fa - axis + info['bend'] * (1 if side == 'R' else -1))
            score = abs(r) + (0 if lib == side else 8)        # prefer own drawing when equal
            if best is None or score < best[0]: best = (score, lib, cuff, r)
        _, lib, cuff, r = best
        part = hand_part(lib, name)
        cfg = info.get('cfg', {})
        if name == 'Please' and arm_info['L'].get('cfg', {}).get('hand') == 'none':
            W1 = (arm_info['R']['W'] + arm_info['L']['W'])/2
        sc = cfg.get('hand_scale', 1.0)
        # tuck the cuff slightly into the sleeve
        tuck = cfg.get('tuck', 4.0)
        dirv = (W1 - E1)/max(1e-6, np.linalg.norm(W1 - E1))
        at = W1 - dirv*tuck + np.array(cfg.get('hand_off', (0, 0)), float) * (1 if side == 'R' else np.array([-1, 1]))
        T = info['T'] @ affine(r, s=sc, about=cuff, t=at-cuff)
        draw_rigid(ctx, part, T, alpha)

    # ---- draw order
    if p.get('squat', 0.0) > 0.03 or any(abs(p['legs'][s_][0]) > 4 for s_ in 'RL'):
        # v11: the seat of the trousers between the legs - when the knees go out (squat) or the legs swing apart the
        # two leg drawings part at the top, so the inside of the trousers is filled in (in shadow) behind them
        fR, fL = leg_fn('R'), leg_fn('L')
        ptsR = fR(np.array([[296.0, 508.0], [318.0, 536.0], [319.0, 566.0], [308.0, 588.0]]))
        ptsL = fL(np.array([[296.0, 588.0], [289.0, 566.0], [290.0, 536.0], [310.0, 508.0]]))
        crotch = (ptsR[-1] + ptsL[0]) / 2
        poly = np.vstack([ptsR, [crotch], ptsL]); Q = poly @ ctx.M[:2, :2].T + ctx.M[:2, 2]
        path = skia.Path(); path.moveTo(*map(float, Q[0]))
        for q in Q[1:]: path.lineTo(*map(float, q))
        path.close()
        ctx.c.drawPath(path, skia.Paint(AntiAlias=True, Color=skia.Color(72, 60, 66)))
        seam = skia.Path(); e3 = np.vstack([ptsR[-2:], [crotch], ptsL[:2]]) @ ctx.M[:2, :2].T + ctx.M[:2, 2]
        seam.moveTo(*map(float, e3[0]))
        for q in e3[1:]: seam.lineTo(*map(float, q))
        pxu_ = float(np.sqrt(abs(np.linalg.det(ctx.M[:2, :2]))))
        ctx.c.drawPath(seam, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.4 * pxu_,
                                        StrokeJoin=skia.Paint.kRound_Join, Color=skia.Color(90, 14, 40)))
    for side in 'RL':
        draw_mesh(ctx, 'leg_' + side, leg_fn(side), 8, 16)
    pxu = float(np.sqrt(abs(np.linalg.det(ctx.M[:2, :2]))))      # screen px per page unit
    sleeves = {s_: Sleeve(s_, SHOULDER[s_], arm_info[s_]['E'], arm_info[s_]['W']) for s_ in 'RL'}
    def in_body(T):                              # draw in page units through the body transform
        ctx.c.save(); ctx.c.concat(skm(ctx.M @ T))
    for side in 'RL':                            # back pass: the whole sleeve and hand, behind the body
        info = arm_info[side]
        in_body(info['T'])
        # the top of the sleeve is the arm drawing itself (it shapes the shoulder line), turned with the upper arm;
        # from SLEEVE_CUT down it is the tube. The tube's profile was measured off the drawing, so they meet cleanly.
        S0 = SHOULDER[side]; dU = ang(info['E'] - S0) - ang(ELBOW[side] - S0)
        sl = sleeves[side]; _, u1, _ = sl.frame(0.0); nrm = np.array([-u1[1], u1[0]])
        # the round shoulder comes in quickly underneath, then the drawn one fades off over it (never two see-through
        # shapes at once)
        wr = float(smoothstep(ROOT_SWAP[0], ROOT_SWAP[0] + 4.0, abs(dU)))
        wx = (lambda X: X) if side == 'R' else (lambda X: 2 * 301.0 - X)        # the wedge between shoulder and neck
        wedge = skia.Path(); _poly_cw(wedge, [(wx(S0[0] + 8), 240.0), (wx(330.0), 240.0), (wx(330.0), 340.0), (wx(S0[0] + 8), 344.0)])
        wi = 1.0 - float(smoothstep(ROOT_SWAP[0] + 4.0, ROOT_SWAP[1], abs(dU)))
        if wr > 0.001:                                   # round shoulder for an arm swung well away from rest
            # (kept off the little wedge between the shoulder and the neck, where it would poke up as a bump)
            ctx.c.save()
            if abs(dU) < 85: ctx.c.clipPath(wedge, skia.ClipOp.kDifference, True)
            draw_sleeve(ctx.c, sl, ROOT_START, SLEEVE_CUT + 14.0, root=True, alpha=wr)
            ctx.c.restore()
        draw_sleeve(ctx.c, sl, SLEEVE_CUT - 4.0, None, flat_start=True, taper=1.2 * wi)
        if wi > 0.001:
            # the drawing on top, melting away over a few units below the cut so tiny edge differences never show
            g0, g1 = S0 + u1 * SLEEVE_CUT, S0 + u1 * (SLEEVE_CUT + 12.0)
            ctx.c.saveLayerAlpha(None, int(round(255 * wi)))
            if abs(dU) > 25: ctx.c.clipPath(wedge, skia.ClipOp.kDifference, True)
            if wr > 0.001:                               # while handing over, the drawing stays inside the round shoulder
                ctx.c.clipPath(sl.path(ROOT_START, SLEEVE_CUT + 14.0, 0.0, False, 0.0, True), skia.ClipOp.kIntersect, True)
            # (the drawing's hidden inner shoulder corner is trimmed to the sleeve's inner edge: it would show at the
            # armpit once the arm swings out)
            _, _, no = sl.frame(0.0); ni = -no
            edge = [S0 + u1 * s_ + ni * sl.width(s_)[1] for s_ in np.arange(-14.0, 60.1, 2.0)]
            cp = skia.Path(); pts = edge + [edge[-1] + u1 * 300, edge[-1] + u1 * 300 - ni * 400, edge[0] - u1 * 300 - ni * 400, edge[0] - u1 * 300]
            cp.moveTo(*map(float, pts[0]))
            for q in pts[1:]: cp.lineTo(*map(float, q))
            cp.close()
            ctx.c.clipPath(cp, skia.ClipOp.kIntersect, True)
            ce = S0 + u1 * (SLEEVE_CUT + 13.0)                   # nothing of the drawing below where it has melted away
            cq = skia.Path(); _poly_cw(cq, [ce + no * 400, ce - no * 400, ce - no * 400 - u1 * 500, ce + no * 400 - u1 * 500])
            ctx.c.clipPath(cq, skia.ClipOp.kIntersect, True)
            x, y, w, h = box('arm_' + side)
            ctx.c.save(); ctx.c.concat(skm(affine(dU, about=S0) @ np.array([[1/S, 0, x], [0, 1/S, y], [0, 0, 1.]])))
            ctx.c.drawImage(img('arm_' + side), 0, 0, SAMP, skia.Paint(AntiAlias=False))
            ctx.c.restore()
            gm = skia.GradientShader.MakeLinear([skia.Point(*map(float, g0)), skia.Point(*map(float, g1))],
                                                [skia.ColorSetARGB(255, 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)])
            ctx.c.drawPaint(skia.Paint(Shader=gm, BlendMode=skia.BlendMode.kDstIn))
            ctx.c.restore()
        ctx.c.restore()
        if info['hand'] != 'none': draw_hand(side)
    draw_rigid(ctx, 'torso', TT)
    tw = float(np.clip(p.get('twist', 0.0), -1, 1))
    draw_rigid(ctx, 'tie', TT @ affine(0, t=(16.0 * tw, 0)) @ affine(p.get('tie_swing', 0.0), about=TIE_KNOT))   # on the front of the chest: slides most
    if p.get('rope') is not None:
        draw_rope(ctx, p['rope']); rs = None
    else:
        rs = p.get('rope_swing', 0.0)
    def rope_fn(P):
        w = smoothstep(330, 470, P[:, 1])[:, None]
        Q = (1-w)*apply(H, P) + w*apply(TT, P)
        if abs(rs) > 1e-3:                        # the hanging part swings about where the rope is held
            piv = apply(H, np.array([[300.0, ROPE_TOP[0]]]))[0]
            a = np.radians(rs) * smoothstep(ROPE_TOP[0], ROPE_TOP[1] + 170, P[:, 1]) ** 1.3
            d = Q - piv; c_, s_ = np.cos(a), np.sin(a)
            Q = np.stack([c_ * d[:, 0] - s_ * d[:, 1], s_ * d[:, 0] + c_ * d[:, 1]], -1) + piv
        return Q
    if rs is not None: draw_mesh(ctx, 'rope', rope_fn, 10, 26)
    def tube_on_top(sl, s_c, alpha, soft=FRONT_FADE[1]):
        """redraw the sleeve from s_c down to the cuff on top of what is there, with a short soft start; a forearm
        that folds back past that start is put back whole (it is the same pixels as the tube at the elbow)"""
        c0, u0, _ = sl.frame(s_c)
        ctx.c.saveLayerAlpha(None, int(round(255 * alpha)))
        draw_sleeve(ctx.c, sl, s_c, None, flat_start=True)
        g = skia.GradientShader.MakeLinear([skia.Point(*map(float, c0)), skia.Point(*map(float, c0 + u0 * soft))],
                                           [skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(255, 0, 0, 0)])
        ctx.c.drawPaint(skia.Paint(Shader=g, BlendMode=skia.BlendMode.kDstIn))
        if s_c < sl.L1 + 3.0: draw_sleeve(ctx.c, sl, sl.L1 + 3.0, None, flat_start=True)
        ctx.c.restore()

    def cross_hits_head(sl, s_):
        c, u, n = sl.frame(s_); o, i = sl.width(s_)
        return bool(head_inside(np.array([c + n * o * f for f in (1.0, 0.5, 0.0)] + [c - n * i * f for f in (0.5, 1.0)])).any())

    for side in 'RL':                            # front pass: the sleeve and hand over the body
        info = arm_info[side]
        if info['fa'] <= 0.01: continue
        sl = sleeves[side]; s0 = FRONT_FADE[0]
        in_body(info['T'])
        ctx.c.restore()
        # a soft shadow on the sweater under the arm, kept on the body only (depth: same navy on navy)
        ctx.c.saveLayer()
        in_body(info['T'])
        sp = skia.Paint(AntiAlias=True, Color=skia.Color(6, 3, 16)); sp.setAlphaf(0.5 * info['fa'])
        sp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.2))
        ctx.c.translate(2.6, 4.2); ctx.c.drawPath(sl.path(s0, None, SLEEVE_OW, True), sp)
        ctx.c.restore()
        draw_rigid(ctx, 'torso', TT, blend=skia.BlendMode.kDstIn)
        ctx.c.restore()
        # the sleeve itself from just below the shoulder, flat start with a very short soft edge
        in_body(info['T']); tube_on_top(sl, s0, info['fa']); ctx.c.restore()
        if info['hand'] != 'none': draw_hand(side, info['fa'])
    # ---- head
    tn = float(np.clip(p['turn'] + 0.35 * tw, -1.2, 1.2))
    draw_rigid(ctx, 'face_back', H @ affine(t=(tn*5, 0)))
    draw_rigid(ctx, 'face', H)
    FE = H @ affine(t=(tn*13, 0), sx=1-abs(tn)*0.06, sy=1, about=(301, 270))
    m = p['mouth'] if p['mouth'] in VISEMES else 'Neutral'
    draw_rigid(ctx, 'mouth_' + m, FE)
    draw_rigid(ctx, 'mustache', FE)
    e = 'closed' if p['eyes'] == 'closed' else 'open'
    GL = FE @ affine(t=(0, p.get('glasses_dy', 0.0)))
    draw_rigid(ctx, 'eye_R_' + e, GL); draw_rigid(ctx, 'eye_L_' + e, GL)
    dyR, rR, dyL, rL = p['brows']
    draw_rigid(ctx, 'brow_R', FE @ affine(rR, t=(0, dyR), about=(260, 220)))
    draw_rigid(ctx, 'brow_L', FE @ affine(-rL, t=(0, dyL), about=(338, 220)))
    hdy, hrot = p.get('hat', (0.0, 0.0))
    draw_rigid(ctx, 'hat', H @ affine(hrot, t=(tn*7, -hdy), about=(300, 190)))
    for side in 'RL':                            # head pass: forearm and hand in front of the face / hat
        info = arm_info[side]
        if info['fh'] <= 0.01: continue
        sl = sleeves[side]
        ctx.c.save(); ctx.c.concat(skm(ctx.M @ info['T']))
        # the forearm only (same pixels as below at the elbow) - or, when the upper arm itself is up over the face or
        # the hat brim, from just before the point where it first touches the head (that start lies off the face, so
        # the soft start never shows on the face)
        s_hit = next((s_ for s_ in np.arange(-6.0, sl.L1 + 3.0, 2.0) if cross_hits_head(sl, s_)), None)
        s_c = sl.L1 + 3.0 if s_hit is None else max(-6.0, s_hit - FRONT_FADE[1] - 1.0)
        tube_on_top(sl, s_c, info['fh'])
        ctx.c.restore()
        if info['hand'] != 'none': draw_hand(side, info['fh'])
    return ctx

# ---------------------------------------------------------------- the hat rope (v11: a real hanging rope)
ROPE_COL = skia.Color(85, 2, 42); ROPE_W = 4.6
ROPE_ANCHOR = {'R': np.array([205.0, 262.0]), 'L': np.array([396.0, 262.0])}     # where it comes out from under the hat
ROPE_SLIDER = np.array([300.0, 461.0]); ROPE_TIP = np.array([305.0, 512.0])
ROPE_DRAWN = {'R': [(205, 262), (205, 271), (209.5, 311), (221, 361), (246, 411), (273, 441), (300, 461)]}
ROPE_DRAWN['L'] = [(601 - x, y) for x, y in ROPE_DRAWN['R']]
DRAPE = dict(c=(301.0, 285.0), r=(93.0, 152.0))              # the round chest/belly the rope lies over (torso space)

def _smooth_path(pts):
    pts = np.asarray(pts, float); path = skia.Path(); path.moveTo(*map(float, pts[0]))
    if len(pts) == 2: path.lineTo(*map(float, pts[1])); return path
    for i in range(1, len(pts) - 1):
        m = (pts[i] + pts[i + 1]) / 2; path.quadTo(*map(float, pts[i]), *map(float, m))
    path.lineTo(*map(float, pts[-1])); return path

def draw_rope(ctx, rope):
    c = ctx.c; c.save(); c.concat(skm(ctx.M))
    pl = skia.Paint(AntiAlias=True, Color=ROPE_COL, Style=skia.Paint.kStroke_Style, StrokeWidth=ROPE_W,
                    StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    for s in ('R', 'L'): c.drawPath(_smooth_path(rope[s]), pl)
    tail = np.asarray(rope['tail'], float)
    if len(tail) >= 3:                                   # the tail: a thin loop hanging from the slider
        d = tail[-1] - tail[0]; L = np.linalg.norm(d) + 1e-9; n = np.array([-d[1], d[0]]) / L
        bul = np.sin(np.linspace(0, np.pi, len(tail)))[:, None] * 4.2
        c.drawPath(_smooth_path(tail + n * bul), pl); c.drawPath(_smooth_path(tail - n * bul * 0.6), pl)
    s0 = np.asarray(rope['R'][-1], float)                # the slider bead, square to the tail
    d = (tail[1] - tail[0]) if len(tail) > 1 else np.array([0, 1.0]); a = math.degrees(math.atan2(d[1], d[0])) - 90
    c.save(); c.translate(*map(float, s0)); c.rotate(a)
    r = skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-14, -4.2, 14, 4.2), 4.2, 4.2)
    c.drawRRect(r, skia.Paint(AntiAlias=True, Color=ROPE_COL))
    c.drawRect(skia.Rect.MakeLTRB(-5.5, -1.4, 5.5, 1.4), skia.Paint(AntiAlias=True, Color=skia.Color(24, 22, 56)))
    c.restore(); c.restore()

def new_surface(W, H):
    return skia.Surface(W, H)

def to_numpy(surface):
    return surface.makeImageSnapshot().toarray()   # BGRA? -> RGBA premul depending on platform

# ---------------------------------------------------------------- arm pose library (authored for the R arm, mirrored for L)
# up / fore = screen angle of upper arm and forearm. layer: 'auto' (default: the arm comes in front of the body
# exactly when the hand crosses it), 'head' = the hand is drawn over the face, 'front' / 'back' to force it.
ARM = {
    'rest':        None,
    'stop':        dict(up=152, fore=-82, hand='Stop', layer='head'),
    'one':         dict(up=152, fore=-80, hand='One_Finger', layer='head'),
    'two':         dict(up=152, fore=-80, hand='Two_Finger', layer='head'),
    'three':       dict(up=152, fore=-80, hand='Three_Finger', layer='head'),
    'four':        dict(up=152, fore=-80, hand='Four_Finger', layer='head'),
    'five':        dict(up=152, fore=-84, hand='Five_Finger', layer='head'),
    'crossed':     dict(up=152, fore=-78, hand='Finger_Crossed', layer='head'),
    'point_out':   dict(up=168, fore=176, hand='Pointing_Side'),
    'point_up':    dict(up=-158, fore=-150, hand='Pointing_Side'),
    'point_down':  dict(up=150, fore=155, hand='Pointing_Side'),
    'point_across':dict(up=112, fore=-12, hand='Pointing_Side'),
    'point_viewer':dict(up=118, fore=-25, fore_len=0.45, hand='Finger_Forward', hand_scale=1.2, tuck=-6),
    'thumb_up':    dict(up=150, fore=-168, hand='Thumb_Up', hand_scale=1.1),
    'offer':       dict(up=142, fore=172, hand='Hold_Hand'),
    'shrug':       dict(up=150, fore=162, hand='Hold_Hand'),
    'salute':      dict(up=-170, fore=-55, hand='Four_Finger_Closed', layer='head'),
    'call_me':     dict(up=-165, fore=-5, hand='Call_Me', layer='head'),
    'please':      dict(up=108, fore=-32, hand='Please', hand_scale=1.3),
    'wave':        dict(up=150, fore=-100, hand='Five_Finger', layer='head'),
    # mannerisms
    'adjust_glasses': dict(up=-165, fore=-35, hand='One_Finger', layer='head', bend=-30),
    'mustache':    dict(up=118, fore=-40, hand='One_Finger', layer='head', bend=-35),
    'hat_tip':     dict(up=-168, fore=-62, hand='Four_Finger_Closed', layer='head'),
    'point_at':    dict(up=150, fore=150, hand='Pointing_Side'),
    'fist':        dict(up=135, fore=-70, hand='Thumb_Up', layer='head'),
}
REST_UP, REST_FORE = ang(ELBOW['R']-SHOULDER['R']), ang(WRIST['R']-ELBOW['R'])
BROWS = {'neutral': (0, 0, 0, 0), 'raised': (-8, -3, -8, -3), 'angry': (2, 8, 2, 8),
         'sad': (-3, -8, -3, -8), 'skeptic': (-9, -2, 2, 6), 'skeptic_l': (2, 6, -9, -2)}

def arm_pose(name, side, **over):
    a = ARM.get(name)
    if a is None: return None
    a = dict(a); a.update(over)
    if name == 'please' and side == 'L': a['hand'] = 'none'
    return a
