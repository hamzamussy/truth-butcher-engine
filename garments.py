"""v12.2 garments built from scratch on the skeleton (replaces the base figure's jacket top when a person has an outfit).

A garment is a rest-pose mesh with two bone weights per vertex, fitted once to the figure's own body (the old top's
outer envelope), then skinned to the pose every frame - so it bends with the spine and arms like the body does.
  torso: a lofted shell from the hem to the neck (crew neck ring or a collar), the front can grow (girth)
  sleeves: tubes along the arm bones, any length (short, rolled, long), with a hem / cuff / roll
  bare arms: slimmer skin tubes from the sleeve's end to the wrist (the hand mesh starts there)
  extras: button placket, collar, puffy quilting, an apron
Labels: 1 top, 0 skin, 10 band (collar, cuffs, roll, placket, rib), 9 extra (apron)."""
import math
import numpy as np

L_TOP, L_SKIN, L_BAND, L_EXTRA = 1, 0, 10, 9
NA = 28                     # points round the torso and the sleeves

_FIT = {}
def fit(model, tgt):
    """the body's clothed envelope in the rest pose, measured from the old top: torso radius by (height, angle),
    sleeve radius along the arm. Cached per model."""
    if model in _FIT: return _FIT[model]
    nm = tgt.names; G0 = tgt.world(tgt.local(None, 0.0)); P = lambda b: G0[nm.index(b)][:3, 3].copy()
    top = [p for p in tgt.pose() if p['node'] == 'Wolf3D_Outfit_Top'][0]
    V = top['verts']; d = np.array(top['dom'])
    torso = np.isin(d, ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'RightShoulder', 'LeftUpLeg', 'RightUpLeg'])
    torso &= np.abs(V[:, 0]) < 0.20
    y0, y1 = P('Hips')[1] - 0.04, P('Neck')[1] + 0.052                 # up over the shoulders to the base of the neck
    hs = np.linspace(y0, y1, 17)
    ang = np.linspace(0, 2 * math.pi, NA, endpoint=False)
    Q = V[torso]; cx = 0.0
    # centre line: the spine joints' z (the body leans a little)
    ys = np.array([P(b)[1] for b in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck')]); zs = np.array([P(b)[2] for b in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck')])
    zc = lambda y: np.interp(y, ys, zs)
    R = np.zeros((len(hs), NA))
    for i, h in enumerate(hs):
        m = np.abs(Q[:, 1] - h) < 0.035
        q = Q[m]; dx = q[:, 0] - cx; dz = q[:, 2] - zc(h); a = np.arctan2(dz, dx) % (2 * math.pi); r = np.hypot(dx, dz)
        for j, aj in enumerate(ang):
            da = np.abs(((a - aj + math.pi) % (2 * math.pi)) - math.pi)
            sel = da < 0.22
            R[i, j] = np.percentile(r[sel], 92) if sel.sum() > 2 else np.nan
    # fill gaps and smooth (a cloth shell, not every lump of the old jacket)
    for i in range(len(hs)):
        row = R[i]; ok = ~np.isnan(row)
        if ok.sum() < 3: R[i] = np.nanmean(R) if np.isfinite(np.nanmean(R)) else 0.15; continue
        R[i] = np.interp(np.arange(NA), np.arange(NA)[ok], row[ok], period=NA)
    for _ in range(3):
        R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
        R[1:-1] = 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:]
    # the shoulders and the neck: horizontal slices can't read them from the old jacket (shoulder pads, collar), so
    # the yoke follows a real shoulder line - full width to the shoulder points, sloping in to a round neck
    yN = P('Neck')[1]
    lat_tab = ((yN - 0.055, None), (yN - 0.025, 0.178), (yN - 0.003, 0.160), (yN + 0.017, 0.135), (yN + 0.037, 0.100), (yN + 0.052, 0.072))   # the shoulder points themselves are the sleeves' rounded caps
    fb_tab = ((yN - 0.055, None), (yN - 0.025, 0.135), (yN + 0.005, 0.105), (yN + 0.035, 0.080), (yN + 0.052, 0.068))
    for i, h in enumerate(hs):
        if h < yN - 0.055: continue
        r0 = R[i - 1] if i else R[i]
        lx = [lat_tab[0][0]] + [t[0] for t in lat_tab[1:]]; ly = [r0[0]] + [t[1] for t in lat_tab[1:]]
        fx = [fb_tab[0][0]] + [t[0] for t in fb_tab[1:]]; fy = [min(r0[NA // 4], r0[3 * NA // 4])] + [t[1] for t in fb_tab[1:]]
        la = float(np.interp(h, lx, ly)); fb = float(np.interp(h, fx, fy)); pw = 2.2
        R[i] = (np.abs(np.cos(ang)) ** pw / la ** pw + np.abs(np.sin(ang)) ** pw / fb ** pw) ** (-1.0 / pw)
    # sleeves: radius along the arm (s 0 shoulder .. 1 elbow .. 2 wrist)
    sl = {}
    for sd in ('Left', 'Right'):
        A_, E_, H_ = P(sd + 'Arm'), P(sd + 'ForeArm'), P(sd + 'Hand')
        ss = np.linspace(0.0, 2.0, 13); rr = []
        for s in ss:
            a, b = (A_, E_) if s <= 1 else (E_, H_); u = s if s <= 1 else s - 1
            c = a + (b - a) * u; ax = (b - a) / np.linalg.norm(b - a)
            m = np.isin(d, [sd + 'Arm', sd + 'ForeArm'])
            q = V[m]; t = (q - c) @ ax; near = np.abs(t) < 0.03
            rad = np.linalg.norm((q[near] - c) - np.outer(t[near], ax), axis=1)
            rr.append(np.percentile(rad, 90) if len(rad) > 3 else 0.045)
        rr = np.array(rr); rr = np.convolve(np.r_[rr[0], rr, rr[-1]], [0.25, 0.5, 0.25], 'valid')
        sl[sd] = (ss, rr)
    out = dict(G0=G0, hs=hs, R=R, zc=zc, ang=ang, sl=sl, P=P)
    _FIT[model] = out
    return out

# ---------------------------------------------------------------- building blocks (rest pose, with bone weights)
def _grid_tris(nr, nc, closed=True):
    T = []
    for i in range(nr - 1):
        for j in range(nc if closed else nc - 1):
            a = i * nc + j; b = i * nc + (j + 1) % nc; c = a + nc; d = b + nc
            T += [(a, c, b), (b, c, d)]
    return np.array(T, np.int64)

class _Mesh:
    def __init__(self): self.V, self.T, self.L, self.W = [], [], [], []; self.tubes = []
    def add(self, V, T, lab, W):
        n0 = sum(len(v) for v in self.V); self.V.append(np.asarray(V, float)); self.T.append(np.asarray(T, np.int64) + n0)
        self.L.append(np.full(len(T), lab)); self.W += list(W)
    def done(self): return np.vstack(self.V), np.vstack(self.T), np.concatenate(self.L), self.W

def _spine_w(y, F):
    """two-bone weights for a torso point at height y"""
    P = F['P']; bones = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck']; ys = [P(b)[1] for b in bones]
    if y <= ys[0]: return ((bones[0], 1.0),)
    for k in range(len(ys) - 1):
        if y <= ys[k + 1]:
            u = (y - ys[k]) / (ys[k + 1] - ys[k]); return ((bones[k], 1.0 - u), (bones[k + 1], u))
    return ((bones[-1], 1.0),)

def torso(F, M, hem=None, scale=1.0, girth=1.0, lab=L_TOP, neck='crew', front_only=None, outset=0.0, top_cut=None, bust=0.0):
    hs, R, zc, ang = F['hs'], F['R'] * scale, F['zc'], F['ang']
    hs = hs.copy()
    if hem is not None: hs = np.linspace(hem, hs[-1], len(hs))
    R = np.array([np.interp(h, F['hs'], np.arange(len(F['hs']))) for h in hs])            # row index
    Rr = np.array([F['R'][int(math.floor(ri))] * (1 - (ri % 1)) + F['R'][min(int(math.floor(ri)) + 1, len(F['R']) - 1)] * (ri % 1) for ri in R]) * scale
    if top_cut is not None: keep = hs <= top_cut; hs = hs[keep]; Rr = Rr[keep]
    if girth != 1.0:                                                     # heavier: the belly and chest grow, most in front
        mid = 0.5 * (hs[0] + hs[-1])
        for i, h in enumerate(hs):
            k = (girth - 1.0) * np.clip(1.0 - abs(h - mid) / (0.5 * (hs[-1] - hs[0]) + 1e-9) * 0.8, 0.25, 1.0)
            Rr[i] *= 1.0 + k * (0.75 + 0.55 * np.clip(np.sin(ang), 0, 1))
    if bust > 0:                                                         # a woman's figure: fuller at the chest, in front
        yb = F['P']('Spine2')[1] + 0.005
        for i, h in enumerate(hs):
            k = bust * math.exp(-((h - yb) / 0.055) ** 2)
            Rr[i] += k * np.clip(np.sin(ang), 0, 1) ** 1.5
    Rr = Rr + outset
    V, W = [], []
    for i, h in enumerate(hs):
        for j, a in enumerate(ang):
            r = Rr[i, j]; V.append((r * math.cos(a), h, zc(h) + r * math.sin(a))); W.append(_spine_w(h, F))
    V = np.array(V)
    T = _grid_tris(len(hs), NA)
    if front_only is not None:                                           # an apron bib / panel: just the front arc
        sel = np.array([abs(((a - math.pi / 2 + math.pi) % (2 * math.pi)) - math.pi) < front_only for a in ang])
        Tk = [t for t in T if sel[t % NA].all()]
        T = np.array(Tk, np.int64)
    M.add(V, T, lab, W)
    return hs, Rr

def ring(M, c_fn, r_fn, ys, lab, wfn, n=NA, tube=0.008):
    """a soft band round the body (rib, collar, waist tie): a short closed tube following the torso"""
    V, W = [], []
    for y in ys:
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            r = r_fn(y, a); c = c_fn(y); V.append((c[0] + r * math.cos(a), y, c[2] + r * math.sin(a))); W.append(wfn(y))
    M.add(np.array(V), _grid_tris(len(ys), n), lab, W)

def tube(M, F, sd, s0, s1, rfn, lab, n=16, ns=None, cap=False, drop=0.0):
    """a sleeve / bare arm along the arm bones from s0 to s1 (0 shoulder, 1 elbow, 2 wrist); radius rfn(s).
    Built fresh in every pose along a smooth path through the posed shoulder, elbow and wrist (a skinned tube
    ballooned and pinched at a bent elbow)."""
    ns = ns or max(4, int((s1 - s0) * 12) + 2)
    ss = np.linspace(s0, s1, ns); M.tubes.append(dict(side=sd, s=ss, r=np.array([rfn(s) for s in ss]), lab=lab, n=n, drop=drop, cap=cap))
    return
    # (the old skinned version, kept for reference)
    P = F['P']; A_, E_, H_ = P(sd + 'Arm'), P(sd + 'ForeArm'), P(sd + 'Hand')
    ns = ns or max(4, int((s1 - s0) * 9) + 2)
    ss = np.linspace(s0, s1, ns); V, W = [], []
    up = np.array([0, 0, 1.0])
    for s in ss:
        a, b = (A_, E_) if s <= 1 else (E_, H_); u = s if s <= 1 else s - 1
        c = a + (b - a) * u; ax = (b - a) / np.linalg.norm(b - a)
        e1 = np.cross(ax, up); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        if s < 0.25: w = ((sd + 'Arm', 0.6 + 1.6 * s), (sd + 'Shoulder', 0.4 - 1.6 * s)) if s < 0.25 else ((sd + 'Arm', 1.0),)
        elif s < 0.85: w = ((sd + 'Arm', 1.0),)
        elif s < 1.15: k = (s - 0.85) / 0.30; w = ((sd + 'Arm', 1 - k), (sd + 'ForeArm', k))
        else: w = ((sd + 'ForeArm', 1.0),)
        r = rfn(s)
        for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
            V.append(c + r * (math.cos(t) * e1 + math.sin(t) * e2)); W.append(w)
    M.add(np.array(V), _grid_tris(ns, n)[:, [0, 2, 1]], lab, W)          # (wound so the normals face out)

def sleeve_r(F, sd, k=1.0):
    ss, rr = F['sl'][sd]
    return lambda s: float(np.interp(s, ss, rr)) * k

def strip(M, F, x0, x1, ylo, yhi, lab, out=0.004):
    """a flat strip on the front of the torso (button placket)"""
    hs = np.linspace(ylo, yhi, 10); V, W = [], []
    for h in hs:
        ri = np.interp(h, F['hs'], np.arange(len(F['hs']))); i0 = int(ri); i1 = min(i0 + 1, len(F['hs']) - 1)
        for x in (x0, x1):
            a = math.atan2(1.0, x / 0.12) if False else None
            r = F['R'][i0] * (1 - ri % 1) + F['R'][i1] * (ri % 1)
            j = int(round((math.pi / 2) / (2 * math.pi) * NA)) % NA
            z = F['zc'](h) + r[j] + out
            V.append((x, h, z)); W.append(_spine_w(h, F))
    T = _grid_tris(len(hs), 2, closed=False)[:, [0, 2, 1]]
    M.add(np.array(V), T, lab, W)

# ---------------------------------------------------------------- the outfits
def build(model, tgt, of):
    """the rest-pose garment for an outfit dict (cached by its description)"""
    key = (model, tuple(sorted((k, str(v)) for k, v in of.items())))
    if key in _BUILT: return _BUILT[key]
    F = fit(model, tgt); M = _Mesh(); P = F['P']
    top = of.get('top', 'tee'); gi = float(of.get('girth', 1.0)); li = float(of.get('limb', 1.0))
    puffy = top == 'puffy'; sc = 1.13 if puffy else 1.0
    hem = P('Hips')[1] - (0.10 if puffy else 0.075)
    neck_y = F['hs'][-1]
    hs, Rr = torso(F, M, hem=hem, scale=sc, girth=gi, bust=float(of.get('bust', 0.0)))
    zc = F['zc']
    # neckline
    rn = lambda y, a: float(np.interp(y, hs, Rr[:, int(round(a / (2 * math.pi) * NA)) % NA]))
    if top in ('tee', 'dress', 'cardigan'):
        ring(M, lambda y: (0.0, 0, zc(y)), lambda y, a: rn(neck_y, a) + 0.003, [neck_y - 0.012, neck_y + 0.004], L_BAND, lambda y: (('Neck', 0.5), ('Spine2', 0.5)))
    else:                                                # a collar standing round the neck, a little open at the front
        cy = [neck_y - 0.01, neck_y + 0.022, neck_y + 0.034]
        ring(M, lambda y: (0.0, 0, zc(neck_y) - 0.004), lambda y, a: (0.066 if y < neck_y else 0.060) * (1.0 + (0.25 if puffy else 0.0)) + 0.004, cy, L_BAND, lambda y: (('Neck', 0.8), ('Spine2', 0.2)))
    if top in ('shirt', 'shirt_rolled', 'cardigan', 'polo'):            # a slim button placket (a blouse has none)
        ylo = hem + 0.02 if top != 'polo' else neck_y - 0.13
        strip(M, F, -0.0045, 0.0045, ylo, neck_y - 0.02, L_TOP, out=0.0018)
    # sleeves and bare arms
    cut = dict(tee=0.45, polo=0.45, dress=0.40, shirt=1.95, shirt_rolled=1.40, blouse=1.92, cardigan=1.95, puffy=1.95).get(top, 1.95)
    for sd in ('Left', 'Right'):
        rs = sleeve_r(F, sd, (1.18 if puffy else (1.06 if cut < 1.0 else 1.0)) * li)          # short sleeves stand a little off the arm
        tube(M, F, sd, 0.0, cut, lambda s: rs(s), L_TOP, cap=True)          # the sleeve starts with a rounded cap at the shoulder joint: the shoulder's round
        if top == 'shirt_rolled':
            tube(M, F, sd, cut - 0.10, cut + 0.02, lambda s: rs(s) * 1.16, L_BAND, ns=4)       # the roll
        elif cut < 1.9:
            tube(M, F, sd, cut - 0.05, cut + 0.005, lambda s: rs(s) * 1.035, L_BAND, ns=3)    # the hem
        else:
            tube(M, F, sd, 1.86, 1.955, lambda s: rs(s) * 1.02, L_BAND, ns=3)                 # the cuff
        if cut < 1.9:                                   # bare arm from inside the sleeve to the wrist
            rb = sleeve_r(F, sd, li)
            tube(M, F, sd, cut - 0.06, 2.02, lambda s: rb(s) * (0.80 if s < 1.0 else 0.74) * (1.0 - 0.10 * max(0.0, s - 1.55)), L_SKIN)
    if puffy:                                           # quilting: soft bands round the body and the arms
        for y in np.linspace(hem + 0.07, neck_y - 0.06, 5):                # quilting: a slight step in the padding, not a stripe
            ring(M, lambda yy: (0.0, 0, zc(yy)), lambda yy, a: rn(yy, a) + 0.0025, [y - 0.0015, y + 0.0015], L_TOP, lambda yy: _spine_w(yy, F), tube=0.002)
    if of.get('apron'):
        torso(F, M, hem=P('Hips')[1] - 0.03, scale=1.0, girth=gi, lab=L_EXTRA, front_only=0.85, outset=0.006, top_cut=P('Spine2')[1] + 0.06)
        # the panel below the waist: hangs from the hips to the knees, flat across the thighs
        V, W = [], []
        yt = P('Hips')[1] - 0.02; yb = P('LeftLeg')[1] + 0.05
        zt = zc(yt) + float(np.interp(yt, hs, Rr[:, NA // 4])) + 0.008
        for y in np.linspace(yt, yb, 8):
            u = (yt - y) / (yt - yb); wl = float(np.clip(u * 1.4, 0, 1))            # the lower part goes with the thighs
            for x in np.linspace(-0.20, 0.20, 9):
                V.append((x, y, zt + 0.03 * u - 0.02 * (x / 0.2) ** 2))
                if abs(x) < 0.03: W.append((('Hips', 1 - wl), ('LeftUpLeg', wl / 2), ('RightUpLeg', wl / 2)))
                else: W.append((('Hips', 1 - wl), ('LeftUpLeg' if x > 0 else 'RightUpLeg', wl)))
        M.add(np.array(V), _grid_tris(8, 9, closed=False), L_EXTRA, W)
        # neck straps from the bib's top corners round the back of the neck
        yb_ = P('Spine2')[1] + 0.06; zb_ = zc(yb_) + float(np.interp(yb_, hs, Rr[:, NA // 4])) + 0.006
        for sx in (-1, 1):
            pts = [(sx * 0.085, yb_, zb_), (sx * 0.075, yb_ + 0.07, zb_ - 0.02), (sx * 0.062, neck_y + 0.01, zc(neck_y) + 0.02), (sx * 0.05, neck_y + 0.02, zc(neck_y) - 0.03), (0.0, neck_y + 0.022, zc(neck_y) - 0.065)]
            Vs_, Ws_ = [], []
            for (x_, y_, z_) in pts:
                for t in np.linspace(0, 2 * math.pi, 6, endpoint=False): Vs_.append((x_ + 0.004 * math.cos(t), y_ + 0.004 * math.sin(t), z_)); Ws_.append((('Spine2', 0.5), ('Neck', 0.5)))
            M.add(np.array(Vs_), _grid_tris(len(pts), 6)[:, [0, 2, 1]], L_EXTRA, Ws_)
        ring(M, lambda y: (0.0, 0, zc(y)), lambda y, a: rn(y, a) + 0.010, [P('Hips')[1] + 0.02, P('Hips')[1] + 0.035], L_EXTRA, lambda y: (('Hips', 0.5), ('Spine', 0.5)))
    V, T, L, W = M.done()
    names = sorted({b for w in W for b, _ in w} | {sd + b for sd in ('Left', 'Right') for b in ('Arm', 'ForeArm', 'Hand')})
    out = dict(V=V, T=T, L=L, W=W, names=names, tubes=M.tubes)
    _BUILT[key] = out
    return out
_BUILT = {}

def pose(model, tgt, of, Gm):
    """the outfit's garment in this pose. Gm = the posed bone matrices (with the figure's shape changes).
    Returns a part dict for man() and its labels."""
    g = build(model, tgt, of); F = fit(model, tgt); nm = tgt.names
    A = {b: Gm[nm.index(b)] @ np.linalg.inv(F['G0'][nm.index(b)]) for b in g['names']}
    V = g['V']; Vh = np.c_[V, np.ones(len(V))]; out = np.zeros_like(V); dom = []
    # group vertices by their weight pattern for speed
    pat = {}
    for i, w in enumerate(g['W']): pat.setdefault(w, []).append(i)
    for w, idx in pat.items():
        Mx = sum(A[b] * k for b, k in w)
        out[idx] = (Vh[idx] @ Mx.T)[:, :3]
    for w in g['W']: dom.append(max(w, key=lambda bw: bw[1])[0])
    T = g['T']; L = g['L'].copy()
    # the arm tubes, swept along the posed arm
    Vs, Ts, Ls, Ds = [out], [T], [L], [dom]; base = len(out)
    for tb in g['tubes']:
        sd = tb['side']; Aj = Gm[nm.index(sd + 'Arm')][:3, 3]; Ej = Gm[nm.index(sd + 'ForeArm')][:3, 3]; Hj = Gm[nm.index(sd + 'Hand')][:3, 3]
        def path(s):
            if 0.78 < s < 1.22:                                      # a rounded elbow (a quadratic curve through the bend)
                p0 = Aj + (Ej - Aj) * 0.78; p2 = Ej + (Hj - Ej) * 0.22; u = (s - 0.78) / 0.44
                return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * Ej + u * u * p2
            return Aj + (Ej - Aj) * s if s <= 1 else Ej + (Hj - Ej) * (s - 1)
        ss = tb['s']; C = np.array([path(s) for s in ss]); n = tb['n']
        if tb.get('drop'):                                       # the cap's centre sits a little lower than the joint
            dn_ = Gm[nm.index('Spine2')][:3, :3] @ np.array([0, -1.0, 0]); dn_ /= np.linalg.norm(dn_)
            C = C + np.outer(np.clip(1.0 - (ss - ss[0]) / 0.30, 0, 1), dn_) * tb['drop']
        Tg = np.gradient(C, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-12
        ref = Gm[nm.index(sd + 'Arm')][:3, 2]                         # a stable reference across the arm (the bone's own axis)
        e1 = np.cross(Tg[0], ref); e1 /= np.linalg.norm(e1) + 1e-12
        ring_ = []
        if tb.get('cap'):                                        # a rounded end before the first ring (a shoulder cap)
            r0 = tb['r'][0]; e2_ = np.cross(Tg[0], e1); caps = []
            for ph in (math.radians(84), math.radians(62), math.radians(38)):
                cc = C[0] - Tg[0] * r0 * math.sin(ph); rr_ = r0 * math.cos(ph)
                for t in np.linspace(0, 2 * math.pi, n, endpoint=False): caps.append(cc + rr_ * (math.cos(t) * e1 + math.sin(t) * e2_))
            ncap = 3
        else: caps = []; ncap = 0
        ring_ += caps
        for i, s in enumerate(ss):
            if i: e1 = e1 - Tg[i] * (e1 @ Tg[i]); e1 /= np.linalg.norm(e1) + 1e-12      # parallel transport
            e2 = np.cross(Tg[i], e1)
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False): ring_.append(C[i] + tb['r'][i] * (math.cos(t) * e1 + math.sin(t) * e2))
        Vt = np.array(ring_); nr = len(ss) + ncap; Tt = _grid_tris(nr, n)[:, [0, 2, 1]]
        k0 = ncap * n                                            # test the facing on the first real ring
        if (np.cross(Vt[k0 + n] - Vt[k0], Vt[k0 + 1] - Vt[k0]) @ (Vt[k0] - C[0])) > 0: Tt = Tt[:, [0, 2, 1]]   # normals out whatever the frame's handedness
        Vs.append(Vt); Ts.append(Tt + base); Ls.append(np.full(len(Tt), tb['lab'])); Ds.append([sd + 'Arm'] * (ncap * n) + [sd + ('Arm' if s < 1 else 'ForeArm') for s in ss for _ in range(n)]); base += len(Vt)
    out = np.vstack(Vs); T = np.vstack(Ts); L = np.concatenate(Ls); dom = [d_ for D_ in Ds for d_ in D_]
    fn = np.cross(out[T[:, 1]] - out[T[:, 0]], out[T[:, 2]] - out[T[:, 0]])
    nn = np.zeros_like(out); np.add.at(nn, T[:, 0], fn); np.add.at(nn, T[:, 1], fn); np.add.at(nn, T[:, 2], fn)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    return dict(verts=out, normals=nn, tris=T, mat='', node='garment', dom=dom), L
