"""sedan.py - v10: a real-proportioned four-door sedan (world cm, front toward +x, ground y=0, camera side = -z).

One smooth lofted shell (bonnet, screen, roof, boot, doors, sills) with the side glass, windscreen and rear screen as
their own parts (so the window frames become drawn lines), cut-out wheel arches with dark liners, wheels with tyres,
rim lip and ten-spoke rims that really turn, mirrors; plus detail_lines(): door cuts, handles, lamps, grille, creases
and a hint of the seats, drawn ON the body surface. Same calls as before: sedan(...) -> V, N, T, labels.
Size: 488 long, 184 wide, 144 high, wheelbase 282 - an ordinary family saloon.
"""
import math, numpy as np

BODY, GLASS, TYRE, RIM, LIGHT, DARK, SPOKE, WELL = 0, 1, 2, 3, 4, 5, 6, 7
STYLE = {BODY: dict(tone=0.0, hatch=None), GLASS: dict(tone=0.17, hatch=None, refl=True), TYRE: dict(tone=0.62, hatch=None),
         RIM: dict(tone=0.04, hatch=None, fine=True), LIGHT: dict(tone=0.10, hatch=None, fine=True), DARK: dict(tone=0.80, hatch=None, fine=True),
         SPOKE: dict(tone=0.02, hatch=None, fine=True), WELL: dict(tone=0.95, hatch=None)}

HALF_W = 92.0
XF, XR, WR_, WY = 145.0, -137.0, 33.5, 33.5          # axles, wheel radius, axle height
ARCH = 39.5

def _interp(x, pts):
    p = np.asarray(pts, float); return np.interp(x, p[:, 0], p[:, 1])

def _smooth(x, pts, n=3):
    """piecewise-linear profile, rounded (so the body has no kinks)"""
    y = _interp(x, pts)
    for _ in range(n): y = np.convolve(np.pad(y, 2, mode='edge'), [0.1, 0.2, 0.4, 0.2, 0.1], mode='valid')
    return y

TOP = [(-244, 82), (-241, 91), (-234, 95.5), (-222, 97), (-200, 98), (-172, 100), (-150, 109), (-120, 126), (-96, 137.5), (-70, 142.5),
       (-35, 144.5), (0, 144), (25, 141.5), (38, 138.5), (60, 129), (85, 116.5), (106, 106.5), (120, 102.5), (150, 99.5), (185, 94.5),
       (212, 88), (230, 81.5), (240, 75.5), (244, 70)]
BELT = [(-244, 80), (-236, 92.5), (-200, 96.5), (-172, 98.5), (-150, 100.5), (-100, 99.5), (0, 97.5), (100, 95.5), (120, 97.5), (150, 96.5),
        (185, 92), (212, 86), (230, 79.5), (244, 68)]
SILL = [(-244, 37), (-240, 31), (-228, 26.5), (-200, 23), (-178, 21), (-97, 20.5), (105, 20.5), (186, 21), (210, 22.5), (232, 26), (241, 30), (244, 35)]

def _half_w(x):
    s = np.clip((np.abs(x) - 150.0) / 94.0, 0, 1)
    return HALF_W * (1 - 0.30 * s ** 3.0) * (1 - 0.015 * np.clip(-x / 244, 0, 1))

SEG = [3, 5, 6, 3, 8, 6, 6]          # points per stretch of the cross-section: tuck, rocker->door, door->shoulder, ->belt, glass, rail->roof, roof
V_BELT = sum(SEG[:4]); V_RAIL = sum(SEG[:5])

def _sections(xs):
    """half cross-sections (z >= 0 side) for every station: (nu, nv, 3)"""
    yt = _smooth(xs, TOP); yb = np.minimum(_smooth(xs, BELT), yt - 1.2); ys = _smooth(xs, SILL, 2)
    W = _half_w(xs); gh = np.clip((yt - yb - 3.0) / 34.0, 0, 1)
    Wr = W - 5.0 - 19.0 * gh
    nv = sum(SEG) + 1; P = np.zeros((len(xs), nv, 3))
    for i in range(len(xs)):
        c = [(W[i] - 15, ys[i] - 1.5), (W[i] - 1.0, ys[i] + 3.0), (W[i] + 1.3, ys[i] + 0.42 * (yb[i] - ys[i])), (W[i] + 0.2, yb[i] - 9.0),
             (W[i] - 3.6, yb[i]), (Wr[i] + 2.0 * gh[i], yt[i] - 4.6 * gh[i] - 1.0), (0.56 * Wr[i], yt[i] - 0.5), (0.0, yt[i])]
        zz, yy = [], []
        for k, n in enumerate(SEG):
            t = np.linspace(0, 1, n, endpoint=False)
            zz += list(c[k][0] + (c[k + 1][0] - c[k][0]) * t); yy += list(c[k][1] + (c[k + 1][1] - c[k][1]) * t)
        zz.append(c[-1][0]); yy.append(c[-1][1])
        zz = np.array(zz); yy = np.array(yy)
        pin = np.zeros(nv, bool); pin[[0, V_BELT, nv - 1]] = True; pin[V_RAIL] = gh[i] > 0.3
        for _ in range(3):
            z2 = zz.copy(); y2 = yy.copy()
            z2[1:-1] = 0.25 * zz[:-2] + 0.5 * zz[1:-1] + 0.25 * zz[2:]; y2[1:-1] = 0.25 * yy[:-2] + 0.5 * yy[1:-1] + 0.25 * yy[2:]
            zz = np.where(pin, zz, z2); yy = np.where(pin, yy, y2)
        P[i, :, 0] = xs[i]; P[i, :, 1] = yy; P[i, :, 2] = zz
    return P, gh

def _grid(P, lab):
    """P (nu, nv, 3), lab (nu-1, nv-1) -> verts, tris, tri labels (label < 0 = hole)"""
    nu, nv = P.shape[:2]
    i, j = np.mgrid[0:nu - 1, 0:nv - 1]; a = (i * nv + j).ravel(); b = a + nv; c = a + 1; d = b + 1
    L = lab.ravel(); keep = L >= 0
    T = np.vstack([np.c_[a, b, c][keep], np.c_[c, b, d][keep]])
    return P.reshape(-1, 3), T, np.concatenate([L[keep], L[keep]])

_SHELL = {}
def shell():
    if 'm' in _SHELL: return _SHELL['m']
    xs = np.unique(np.concatenate([np.linspace(-244, 244, 150), [-9.0, -1.5, -88.0, -84.5]]))
    P, gh = _sections(xs)
    def cap(sec, dx):                                        # rounded ends: the last section pulled in, then closed
        c = np.array([sec[0, 0], sec[:, 1].mean(), 0.0]); out = []
        for k, (f, fy, d) in enumerate(((0.95, 0.99, 0.35), (0.80, 0.965, 0.75), (0.45, 0.94, 1.0), (0.02, 0.93, 1.0))):
            q = c + (sec - c) * np.array([1, fy, f]); q[:, 0] = sec[0, 0] + dx * d * 3.0; out.append(q)
        return out
    P = np.concatenate([np.array(cap(P[0], -1.0))[::-1], P, np.array(cap(P[-1], 1.0))]); gh = np.concatenate([[gh[0]] * 4, gh, [gh[-1]] * 4])
    xs = P[:, 0, 0].copy(); nu, nv = P.shape[:2]
    xc = 0.5 * (P[:-1, :-1, 0] + P[1:, 1:, 0]); yc = 0.25 * (P[:-1, :-1, 1] + P[1:, 1:, 1] + P[1:, :-1, 1] + P[:-1, 1:, 1])
    ghc = 0.5 * (gh[:-1] + gh[1:])[:, None] * np.ones((1, nv - 1))
    vi = np.arange(nv - 1)[None, :] * np.ones((nu - 1, 1))
    lab = np.zeros((nu - 1, nv - 1), int)
    # side glass: between belt and roof rail, minus frames and pillars
    sg = (vi >= V_BELT + 1) & (vi < V_RAIL - 1) & (ghc > 0.30) & (xc > -132) & (xc < 104)
    sg &= ~((xc > -9.0) & (xc < -1.5)) & ~((xc > -88.0) & (xc < -84.5))
    lab[sg] = GLASS
    # windscreen and rear screen: the sloping parts of the top surface
    ws = (vi >= V_RAIL + 1) & (((xc > 41) & (xc < 114)) | ((xc > -160) & (xc < -99)))
    lab[ws] = GLASS
    V, T, L = _grid(P, lab)
    # mirror to the other side (z -> -z) and weld nothing: the centre seam is smooth because the roof is flat there
    V2 = V * np.array([1, 1, -1.0]); n0 = len(V)
    Vs = np.vstack([V, V2]); Ts = np.vstack([T, T[:, ::-1] + n0]); Ls = np.concatenate([L, L])
    N = _normals(Vs, Ts)
    # shared normals across the centre seam
    ctr = np.arange(nu) * nv + (nv - 1)
    nn = N[ctr] + N[ctr + n0] * 1.0; nn[:, 2] = 0; nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); N[ctr] = nn; N[ctr + n0] = nn
    _SHELL['m'] = (Vs, N, Ts, Ls); _SHELL['P'] = P; _SHELL['xs'] = xs
    return _SHELL['m']

def _normals(V, T):
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3): np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

def side_z(x, y):
    """lateral position (z >= 0) of the body side at side-view point (x, y)"""
    if 'P' not in _SHELL: shell()
    P, xs = _SHELL['P'], _SHELL['xs']
    i = int(np.clip(np.searchsorted(xs, x), 1, len(xs) - 1)); t = (x - xs[i - 1]) / max(xs[i] - xs[i - 1], 1e-6)
    out = []
    for k in (i - 1, i):
        yy = P[k, :V_RAIL + 1, 1]; zz = P[k, :V_RAIL + 1, 2]
        j = int(np.argmin(np.abs(yy - y))); out.append(zz[j])
    return out[0] * (1 - t) + out[1] * t

# ------------------------------------------------------------------ small parts
def _fan(pts, c=None):
    P = np.asarray(pts, float); c = P.mean(0) if c is None else np.asarray(c, float)
    V = np.vstack([c, P]); n = len(P)
    return V, np.c_[np.zeros(n, int), np.arange(1, n + 1), np.r_[np.arange(2, n + 1), 1]]

def _revolve(prof, cx, cy, cz, nseg=44):
    th = np.linspace(0, 2 * math.pi, nseg + 1)
    P = np.zeros((len(prof), nseg + 1, 3))
    for i, (rr, zz) in enumerate(prof):
        P[i, :, 0] = cx + rr * np.cos(th); P[i, :, 1] = cy + rr * np.sin(th); P[i, :, 2] = cz + zz
    nu, nv = P.shape[:2]; i, j = np.mgrid[0:nu - 1, 0:nv - 1]; a = (i * nv + j).ravel(); b = a + nv; c = a + 1; d = b + 1
    return P.reshape(-1, 3), np.vstack([np.c_[a, b, c], np.c_[c, b, d]])

def wheel(cx, cz, out=-1.0, spin=0.0, r=WR_, w=21.5):
    """out = -1: outer face toward -z (camera side). Ten spokes in five pairs, dished rim, rim lip, hub cap."""
    parts = []; o = out; rr = 24.2
    zf = o * w / 2                                           # outer face (relative to wheel centre)
    V, T = _revolve([(rr - 0.5, zf - o * 1.5), (rr + 1.2, zf + o * 0.3), (r - 3.2, zf + o * 0.2), (r - 0.8, zf - o * 2.2), (r, zf - o * 5.0), (r, -zf + o * 5.0),
                     (r - 0.8, -zf + o * 2.2), (r - 3.2, -zf - o * 0.2), (rr, -zf)], cx, WY, cz)
    parts.append((V, T if o < 0 else T[:, ::-1], TYRE))
    V, T = _revolve([(rr - 3.0, zf - o * 3.5), (rr - 2.2, zf + o * 0.6), (rr - 0.4, zf + o * 0.5), (rr - 0.5, zf - o * 1.5)], cx, WY, cz)    # rim lip
    parts.append((V, T if o < 0 else T[:, ::-1], RIM))
    th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    def disc(rad, dz, lab, a0=0.0, n=40):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False) + a0
        V, T = _fan(np.c_[cx + rad * np.cos(a), WY + rad * np.sin(a), np.full(n, cz + zf - o * dz)])
        parts.append((V, T if o > 0 else T[:, ::-1], lab))
    disc(rr - 2.6, 4.0, DARK)                                # the shadowed dish behind the spokes
    for k in range(5):
        for dq in (-0.17, 0.17):
            a = spin + k * 2 * math.pi / 5 + dq; ah = spin + k * 2 * math.pi / 5 + dq * 0.45
            d1 = np.array([math.cos(ah), math.sin(ah)]); d2 = np.array([math.cos(a), math.sin(a)])
            n1 = np.array([-d1[1], d1[0]]); n2 = np.array([-d2[1], d2[0]])
            p0 = d1 * 5.0; p1 = d2 * (rr - 2.4)
            q = np.array([p0 + n1 * 1.5, p0 - n1 * 1.5, p1 - n2 * 1.05, p1 + n2 * 1.05])
            V = np.c_[cx + q[:, 0], WY + q[:, 1], np.array([cz + zf - o * 1.0] * 2 + [cz + zf - o * 2.4] * 2)]
            T = np.array([[0, 1, 2], [0, 2, 3]]); parts.append((V, T if o > 0 else T[:, ::-1], SPOKE))
    disc(6.2, 0.6, SPOKE, spin); disc(2.6, 0.3, RIM, spin)
    for k in range(5):                                       # wheel nuts
        a = spin + (k + 0.5) * 2 * math.pi / 5
        a2 = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        V, T = _fan(np.c_[cx + 4.3 * math.cos(a) + 0.7 * np.cos(a2), WY + 4.3 * math.sin(a) + 0.7 * np.sin(a2), np.full(6, cz + zf - o * 0.4)])
        parts.append((V, T if o > 0 else T[:, ::-1], DARK))
    return parts

def _ell(c, rad, n=12):
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1))
    U = np.stack([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)], -1)
    P = U * np.asarray(rad, float) + np.asarray(c, float)
    a, b = U.shape[:2]; i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    return P.reshape(-1, 3), np.vstack([np.c_[q, q + 1, q + b], np.c_[q + 1, q + b + 1, q + b]])

_STATIC = {}
def _static_parts():
    """everything that does not turn: shell, arch liners, mirrors, the dark underside"""
    if 'p' in _STATIC: return _STATIC['p']
    V, N, T, L = shell()
    parts = [(V, T, L, N)]
    for xw in (XF, XR):                                      # wheel housings: a dark opening laid on the body side
        for sg in (-1.0, 1.0):
            W = float(_half_w(np.array([xw]))[0])
            a0 = math.asin((21.0 - WY) / ARCH); a = np.linspace(a0, math.pi - a0, 44); zz = sg * (W + 1.9)
            ri = WR_ - 1.5; ai = np.linspace(math.asin(max(-1.0, (21.0 - WY) / ri)), math.pi - math.asin(max(-1.0, (21.0 - WY) / ri)), 44)
            Vb = np.vstack([np.c_[xw + ARCH * np.cos(a), WY + ARCH * np.sin(a), np.full(44, zz)], np.c_[xw + ri * np.cos(ai), WY + ri * np.sin(ai), np.full(44, zz)]])
            q = np.arange(43); Tb = np.vstack([np.c_[q, q + 44, q + 1], np.c_[q + 1, q + 44, q + 45]])
            parts.append((Vb, Tb, np.full(len(Tb), WELL), np.tile([0, 0, sg], (len(Vb), 1)).astype(float)))
    for sg in (-1.0, 1.0):                                   # door mirrors
        Wm = float(_half_w(np.array([96.0]))[0])
        Vm, Tm = _ell((98.0, 102.8, sg * (Wm + 3.5)), (9.0, 5.0, 4.2)); parts.append((Vm, Tm, np.full(len(Tm), BODY), None))
    # dark floor pan so nothing shows through under the car
    fl = np.array([[-196, 23, -70], [196, 23, -70], [196, 23, 70], [-196, 23, 70]], float)
    parts.append((fl, np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]), np.full(4, DARK), None))
    _STATIC['p'] = parts
    return parts

def _orient(V, T, ref, sign=1.0, N=None):
    """vertex normals that point away from `ref` (sign +1) or toward it (-1); ref may be per-vertex"""
    N = _normals(V, T) if N is None else N
    d = ((V - ref) * N).sum(1) * sign
    return np.where(d[:, None] < 0, -N, N)

def sedan(x=0.0, z=0.0, dist=0.0, heading=1.0, bob=0.0):
    spin = -dist / WR_
    if 'full' not in _STATIC:
        Vs, Ns, Ts, Ls, base = [], [], [], [], 0
        for k, (V, T, L, N) in enumerate(_static_parts()):
            if k == 0: Nn = _orient(V, T, np.c_[V[:, 0], np.full(len(V), 70.0), np.zeros(len(V))], 1.0, N)
            elif N is not None: Nn = N
            elif len(V) == 4: Nn = np.tile([0, -1.0, 0], (4, 1))
            else: Nn = _orient(V, T, V.mean(0), 1.0)
            Vs.append(V); Ts.append(T + base); Ls.append(L); Ns.append(Nn); base += len(V)
        _STATIC['full'] = (np.vstack(Vs), np.vstack(Ns), np.vstack(Ts), np.concatenate(Ls))
    V0, N0, T0, L0 = _STATIC['full']
    Vs, Ns, Ts, Ls, base = [V0], [N0], [T0], [L0], len(V0)
    for wx in (XF, XR):
        for o in (-1.0, 1.0):
            W = float(_half_w(np.array([wx]))[0]); cz = o * (W + 2.6 - 10.75)
            for V, T, lab in wheel(wx, cz, out=o, spin=spin):
                Vs.append(V); Ts.append(T + base); Ls.append(np.full(len(T), lab)); base += len(V)
                Ns.append(_orient(V, T, np.array([wx, WY, cz - o * 2.0]), 1.0) if lab == TYRE else np.tile([0, 0, o], (len(V), 1)).astype(float))
    V = np.vstack(Vs); N = np.vstack(Ns); T = np.vstack(Ts); L = np.concatenate(Ls)
    V = V.copy(); N = N.copy()
    if heading < 0:                                          # turn the car round (a half turn about the vertical axis keeps left/right right)
        V[:, 0] *= -1; V[:, 2] *= -1; N[:, 0] *= -1; N[:, 2] *= -1
    V += np.array([x, bob, z])
    return V, N, T, L

# ------------------------------------------------------------------ drawn details on the body side
def _sp(px, py, near=-1.0):
    return [px, py, near * (side_z(px, py) + 0.6)]

def detail_lines(ink, cam, x=0.0, z=0.0, heading=1.0, bob=0.0, tag='sd'):
    """door cuts, handles, lamps, grille, creases, arch lips, seats behind the glass - on the side that faces the camera"""
    near = -1.0 if cam.pos[2] < z else 1.0                   # which side of the car the camera sees
    def P(pts):
        out = []
        for (px, py) in pts:
            q = _sp(px, py, near * heading)                  # model side that ends up facing the camera
            out.append([x + heading * q[0], q[1] + bob, z + heading * q[2]])
        return cam.proj(np.array(out, float))[0]
    k = [0]
    def B(pts, w=2.3, a=0.95):                               # firm dark-burgundy line (door cuts, lamp outlines)
        k[0] += 1; ink.ribbon(ink.Lb, P(pts), w, a, wob=0.5, tag='%sb%d' % (tag, k[0]), press=True)
    def G(pts, w=1.4, a=0.7):                                # graphite detail
        k[0] += 1; ink.pencil_line(P(pts), w=w, alpha=a, wob=0.5, tag='%sg%d' % (tag, k[0]))
    def arc(cx, cy, r, a0, a1, n=18): return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, n)]
    def sm(pts, n=16):
        p = np.asarray(pts, float); t = np.linspace(0, 1, len(p)); tt = np.linspace(0, 1, n)
        q = np.c_[np.interp(tt, t, p[:, 0]), np.interp(tt, t, p[:, 1])]
        for _ in range(2): q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
        return [tuple(v) for v in q]
    def tone(pts, a):
        q = P(pts); ink.cur_tone_poly(q.astype(np.float32), a)
    tone(sm([(101, 50), (0, 53), (-93, 57), (-97, 28), (0, 25.5), (99, 25), (101, 50)], 30), 0.13)          # the sills and lower doors turn under
    tone(sm([(-150, 88), (-236, 86), (-242, 60), (-185, 52), (-178, 70), (-150, 88)], 16), 0.10)
    tone(sm([(190, 80), (238, 66), (243, 46), (200, 40), (186, 62), (190, 80)], 16), 0.09)
    # door cuts
    B(sm([(104, 95.5), (104.5, 78), (102, 55), (99, 36), (97.5, 22.5)]), 2.0)
    B([(-5.2, 97.0), (-5.2, 22.5)], 2.0)
    B(sm([(-99, 99.5), (-93, 86), (-90, 70), (-92, 54), (-96.5, 40), (-98, 30), (-98.5, 22.5)], 20), 2.0)
    B([(-98.5, 22.8), (97.5, 22.8)], 1.8, 0.9)
    # handles
    for hx in (-22.0, -78.0):
        loop = [(hx - 9, 88.2), (hx + 8, 88.6), (hx + 9.5, 86.6), (hx + 7.5, 84.8), (hx - 8, 84.6), (hx - 9.8, 86.3), (hx - 9, 88.2)]
        B(loop, 1.7, 0.95); G([(hx - 7, 86.6), (hx + 7, 86.9)], 1.2, 0.6)
    # creases along the side, sill shadow line
    G(sm([(196, 86.5), (120, 88), (0, 88.6), (-120, 90.5), (-205, 91.5)], 24), 1.5, 0.65)
    G(sm([(96, 41), (0, 43.5), (-92, 46)], 12), 1.3, 0.5)
    G(sm([(100, 30.5), (0, 31.5), (-95, 32.5)], 12), 1.1, 0.4)
    # arch lips
    for xw in (XF, XR):
        G(arc(xw, WY, ARCH + 3.2, 0.02, math.pi - 0.02, 26), 1.3, 0.6)
    # head lamp (slim, swept back) and its inner lines
    B(sm([(243.5, 73.0), (226, 80.0), (200, 86.0), (188, 84.5), (204, 79.0), (226, 73.0), (243.6, 67.5)], 22), 1.8)
    G(sm([(238, 72.0), (216, 79.0), (196, 84.0)], 10), 1.1, 0.6); G([(228, 73.6), (225, 79.4)], 1.1, 0.6); G([(213, 77.2), (210, 82.6)], 1.1, 0.6)
    # tail lamp
    B(sm([(-244.4, 90.0), (-222, 94.0), (-198, 94.6), (-190, 91.5), (-206, 87.0), (-226, 83.5), (-244.5, 80.5)], 22), 1.8)
    G(sm([(-238, 86.6), (-218, 89.8), (-198, 91.6)], 10), 1.1, 0.6)
    # front: grille slats and lower intake seen from the side, bumper cuts
    B(sm([(244.5, 61), (230, 59.5), (212, 54), (203, 45)], 12), 1.7, 0.9)
    for gy in (52.5, 47.5, 42.5, 37.5):
        G([(244.6, gy), (226 - (60 - gy) * 0.9, gy - 1.5)], 1.2, 0.65)
    G(sm([(243, 38), (222, 33), (198, 28.5)], 8), 1.3, 0.6)
    B(sm([(-244.6, 64), (-226, 60), (-206, 51), (-197, 41)], 12), 1.6, 0.85)
    G(sm([(-244, 44), (-220, 37), (-200, 32.5)], 8), 1.2, 0.55)
    # fuel flap
    G(arc(-176, 78.5, 6.2, 0, 2 * math.pi, 20), 1.1, 0.5)
    # behind the glass: front seat with head rest, rear head rest, wheel
    def I(pts, w=1.3, a=0.5):
        out = []
        for (px, py) in pts: out.append([x + heading * px, py + bob, z + heading * near * heading * 46.0])
        k[0] += 1; ink.pencil_line(cam.proj(np.array(out, float))[0], w=w, alpha=a, wob=0.5, tag='%si%d' % (tag, k[0]))
    I(sm([(-10, 99), (-13, 112), (-19, 120.5), (-26, 121.5), (-29, 116), (-27, 106), (-28, 99)], 16))
    I(sm([(-17, 121), (-18, 127.5), (-25, 128.5), (-27, 122)], 8))
    I(sm([(-104, 100.5), (-108, 112), (-114, 119), (-120, 118), (-121, 108)], 12), 1.2, 0.42)
    I(arc(52, 104, 9.5, 0.5, 2.5, 10), 1.5, 0.5)
    return k[0]


def ground_shadow(ink, cam, x=0.0, z=0.0, heading=1.0, y=0.0, tone=0.42):
    """the dark, soft contact shadow under the car (call it after the car is drawn: after=...)"""
    import cv2
    near = -1.0 if cam.pos[2] < z else 1.0
    q = cam.proj(np.array([[x - 238, y, z + near * 30], [x + 238, y, z + near * 30], [x + 226, y, z + near * 104], [x - 226, y, z + near * 104]], float))[0]
    m = np.zeros((ink.H, ink.W), np.float32); cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    ink.T += cv2.GaussianBlur(m, (0, 0), 5.0 * ink.u) * tone
