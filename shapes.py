"""shapes.py (v12) - full, finished, rounded object meshes for the realism standard (docs/realism.md).

No object is a sharp box or a flat slab any more. Everything here returns the engine's mesh tuple (V, N, T, I) in world
cm (x right, y up, z into the room) with smooth normals, so the pencil renderer draws soft edges instead of hard corners.

    rrect(w, h, r)                       outline of a rounded rectangle (helper)
    sweep(outline, groups, ...)          the general builder: an outline swept through a profile, with caps
    prbox(c, size, corner, edge, axis)   rounded box: its own corner radius (seen along `axis`) and edge radius
    pslab(c, (w, h, t), corner, edge)    a thin rounded slab with real thickness (phones, cards, tablets, table tops)
    pframe(c, w, h, ...)                 a moulded picture frame with mat and glass
    pcurl(c, w, h, ...)                  a sheet of paper: rounded corners, thickness, a soft curl that never stretches
    pcyl(c, r, h, edge)                  a cylinder / disc with rounded rims (coins, cans, legs, buttons)
    ptube(pts, r)                        a round tube along a path (handles, cables, rails)
    plathe2(prof, c)                     a turned shape with smooth normals and optional wall (cups, glasses, pots)
    place(mesh, c, R)                    move / turn a mesh
Local axes of flat things (slab, frame, paper): x = width, y = height, z = thickness; the FRONT faces -z (towards a
straight-on camera) so `R = identity` shows the front to the viewer.
"""
import math
import numpy as np

I3 = np.eye(3)

def rot(rx=0.0, ry=0.0, rz=0.0):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def place(mesh, c=(0, 0, 0), R=I3):
    V, N, T, I = mesh; R = np.asarray(R, float)
    return V @ R.T + np.asarray(c, float), N @ R.T, T, I

def merge(*ms):
    Vs, Ns, Ts, Is, base = [], [], [], [], 0
    for m in ms:
        if m is None: continue
        V, N, T, I = m
        Vs.append(np.asarray(V)); Ns.append(N); Ts.append(T + base); Is.append(I); base += len(V)
    return np.vstack(Vs), np.vstack(Ns), np.vstack(Ts), np.concatenate(Is)

def relabel(mesh, label):
    V, N, T, I = mesh; return V, N, T, np.full(len(T), label)

# ------------------------------------------------------------------ outlines
def rrect(w, h, r, n=6):
    """closed outline of a rounded rectangle centred on 0 (x right, y up), counter-clockwise, 4 * (n + 1) points"""
    r = max(min(r, w / 2 - 1e-5, h / 2 - 1e-5), 1e-5)
    pts = []
    for (cx, cy, a0) in ((w / 2 - r, h / 2 - r, 0.0), (-w / 2 + r, h / 2 - r, 90.0), (-w / 2 + r, -h / 2 + r, 180.0), (w / 2 - r, -h / 2 + r, 270.0)):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)

def circle(r, n=28, ry=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), (r if ry is None else ry) * np.sin(a)]

def rrect_fn(w, h, r, n=6, rmin=0.02):
    """outline(d): the rounded rectangle inset by d (its corners stay round)"""
    return lambda d: rrect(max(w - 2 * d, 1e-4), max(h - 2 * d, 1e-4), max(r - d, rmin), n)

def circle_fn(r, n=28):
    return lambda d: circle(max(r - d, 1e-4), n)

def fillet(t, e, m=4, d0=0.0):
    """profile of a slab edge: from the back face (z = +t/2) round the side to the front face (z = -t/2).
    Points are (inset, z). e = edge radius."""
    e = max(min(e, t / 2 - 1e-5), 1e-5); out = []
    for k in range(m + 1):
        a = math.pi / 2 * k / m; out.append((d0 + e * (1 - math.sin(a)), t / 2 - e * (1 - math.cos(a))))
    for k in range(m + 1):
        a = math.pi / 2 * k / m; out.append((d0 + e * (1 - math.cos(a)), -t / 2 + e * (1 - math.sin(a))))
    return out

# ------------------------------------------------------------------ the general builder
def sweep(outline, groups, cap_front=None, cap_back=None, c=(0, 0, 0), R=I3):
    """outline(d) -> (M, 2) closed counter-clockwise outline inset by d.
    groups: [(label, [(d, z), ...]), ...] - each group is one smooth surface; a new group starts a crease or a new
    part (a label border draws a line). Profiles run from the BACK (z > 0) round to the FRONT (z < 0).
    cap_front / cap_back: label for a flat cap on the last / first ring (None = open)."""
    Vs, Ns, Ts, Is, base = [], [], [], [], 0
    first = last = None
    for label, prof in groups:
        rings = np.array([np.c_[outline(d), np.full(len(outline(d)), z)] for (d, z) in prof])          # (K, M, 3)
        K, M = rings.shape[:2]
        Tj = np.roll(rings, -1, 1) - np.roll(rings, 1, 1)
        Ts_ = np.gradient(rings, axis=0) if K > 2 else np.repeat((rings[-1] - rings[0])[None], K, 0)
        Nn = np.cross(Ts_, Tj)
        ln = np.linalg.norm(Nn, axis=2, keepdims=True)
        Nn = np.where(ln > 1e-9, Nn / np.maximum(ln, 1e-12), np.array([0, 0, -1.0]))
        k, j = np.mgrid[0:K - 1, 0:M]; a = (k * M + j).ravel(); b = (k * M + (j + 1) % M).ravel(); a2 = a + M; b2 = b + M
        T = np.vstack([np.c_[a, a2, b], np.c_[b, a2, b2]])
        Vs.append(rings.reshape(-1, 3)); Ns.append(Nn.reshape(-1, 3)); Ts.append(T + base); Is.append(np.full(len(T), label)); base += K * M
        if first is None: first = rings[0]
        last = rings[-1]
    for ring, lab, nz in ((last, cap_front, -1.0), (first, cap_back, 1.0)):
        if lab is None or ring is None: continue
        M = len(ring); cen = ring.mean(0)
        V = np.vstack([cen[None], ring]); Nn = np.tile([0, 0, nz], (M + 1, 1))
        j = np.arange(M); j2 = (j + 1) % M
        T = np.c_[np.zeros(M, int), 1 + j2, 1 + j] if nz < 0 else np.c_[np.zeros(M, int), 1 + j, 1 + j2]
        Vs.append(V); Ns.append(Nn); Ts.append(T + base); Is.append(np.full(M, lab)); base += M + 1
    V = np.vstack(Vs); N = np.vstack(Ns); T = np.vstack(Ts); I = np.concatenate(Is)
    # make every triangle wind the way its normals point (the renderer lights by the stored normals)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vn = N[T].sum(1)
    flip = (fn * vn).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    R = np.asarray(R, float)
    return V @ R.T + np.asarray(c, float), N @ R.T, T, I

# ------------------------------------------------------------------ rounded boxes and slabs
_AX = {0: np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]),        # slab thickness along world x
       1: np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),        # ... along y (lying flat)
       2: I3}

def auto_radius(size):
    """the v12 radius guide: (corner, edge, axis) for a box of this size (cm)"""
    s = np.asarray(size, float); ax = int(np.argmin(s)); o = np.sort(s)
    corner = float(np.clip(0.07 * o[1], 0.25, 3.0)); corner = min(corner, 0.45 * o[1])
    edge = min(corner, 0.45 * o[0])
    return corner, edge, ax

def prbox(c, size, corner=None, edge=None, axis=None, R=I3, label=0, n=5, m=3):
    """a rounded box: seen along `axis` it is a rounded rectangle with radius `corner`; all its edges are rounded with
    radius `edge`. Defaults follow the radius guide (soft bevel on furniture, ~8% on devices)."""
    size = np.asarray(size, float)
    ac, ae, aa = auto_radius(size)
    axis = aa if axis is None else axis
    corner = ac if corner is None else corner
    if edge is None: edge = min(corner, 0.45 * size[axis])
    others = [k for k in range(3) if k != axis]
    w, h, t = size[others[0]], size[others[1]], size[axis]
    edge = max(min(edge, t / 2 - 1e-4, corner), 1e-4)
    mesh = sweep(rrect_fn(w, h, corner, n), [(label, fillet(t, edge, m))], cap_front=label, cap_back=label)
    # local (w, h, t) -> box axes
    P = np.zeros((3, 3)); P[others[0], 0] = 1; P[others[1], 1] = 1; P[axis, 2] = 1
    if np.linalg.det(P) < 0: P[axis, 2] = -1
    return place(mesh, c, np.asarray(R, float) @ P)

def pslab(c, size, corner=None, edge=None, R=I3, label=0, n=6, m=3, front=None, bezel=0.0, back=None):
    """a thin rounded slab (w, h, t): rounded-rectangle outline, rounded edges, real thickness; front faces -z.
    front = label of the front face inside `bezel` cm (a screen in its bezel, a card's printed face)."""
    w, h, t = [float(x) for x in size]
    if corner is None: corner = min(0.08 * min(w, h), 3.0)
    if edge is None: edge = min(0.4 * t, corner)
    edge = max(min(edge, t / 2 - 1e-4), 1e-4)
    groups = [(label, fillet(t, edge, m))]
    capf = label
    if front is not None:
        b = max(bezel, edge + 1e-3)
        groups.append((label, [(edge, -t / 2), (b, -t / 2)])); groups.append((front, [(b, -t / 2), (b + 1e-3, -t / 2)])); capf = front
    return sweep(rrect_fn(w, h, corner, n), groups, cap_front=capf, cap_back=label if back is None else back, c=c, R=R)

def pcyl(c, r, h, edge=None, label=0, n=24, R=I3, top=None):
    """a cylinder standing on c (its base centre) with rounded rims; top = label of the top face"""
    if edge is None: edge = min(0.12 * r, 0.3 * h, 1.0)
    e = max(min(edge, r - 1e-4, h / 2 - 1e-4), 1e-4)
    prof = [(e * (1 - math.sin(a)), h / 2 - e * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 4)] + \
           [(e * (1 - math.cos(a)), -h / 2 + e * (1 - math.sin(a))) for a in np.linspace(0, math.pi / 2, 4)]
    m = sweep(circle_fn(r, n), [(label, prof)], cap_front=label, cap_back=label if top is None else top)
    # local z (thickness) -> world y, with the "back" (z+) as the top
    return place(m, np.asarray(c, float) + np.asarray(R, float) @ np.array([0, h / 2, 0]), np.asarray(R, float) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))

def plathe2(prof, c=(0, 0, 0), label=0, n=28, R=I3, labels=None):
    """a turned shape: prof = [(radius, height), ...] from the bottom centre up the outside (and, for a cup, down the
    inside again). Smooth normals; labels = one label per profile segment (optional)."""
    pr = np.asarray(prof, float); m = len(pr)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    d = np.gradient(pr, axis=0); nr = np.c_[d[:, 1], -d[:, 0]]; nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    P = np.zeros((m, n, 3)); Nn = np.zeros((m, n, 3))
    P[..., 0] = pr[:, 0, None] * np.cos(th); P[..., 1] = pr[:, 1, None]; P[..., 2] = pr[:, 0, None] * np.sin(th)
    Nn[..., 0] = nr[:, 0, None] * np.cos(th); Nn[..., 1] = nr[:, 1, None]; Nn[..., 2] = nr[:, 0, None] * np.sin(th)
    i, j = np.mgrid[0:m - 1, 0:n]; a = (i * n + j).ravel(); b = (i * n + (j + 1) % n).ravel()
    T = np.vstack([np.c_[a, a + n, b], np.c_[b, a + n, b + n]])
    I = np.full(len(T), label)
    if labels is not None:
        seg = np.tile(np.repeat(np.arange(m - 1), n), 2); I = np.asarray(labels)[seg]
    V = P.reshape(-1, 3); N = Nn.reshape(-1, 3)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vn = N[T].sum(1)
    flip = (fn * vn).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    return place((V, N, T, I), c, R)

def ptube(pts, r, label=0, n=10, closed=False, caps=True):
    """a round tube along a 3D path (r = one radius or one per point)"""
    P = np.asarray(pts, float); m = len(P); rr = np.broadcast_to(np.asarray(r, float), (m,)) if np.ndim(r) else np.full(m, float(r))
    if closed: tg = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    else: tg = np.gradient(P, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    # a frame carried along the path without twisting
    u = np.cross(tg[0], [0, 1.0, 0])
    if np.linalg.norm(u) < 1e-3: u = np.cross(tg[0], [1.0, 0, 0])
    u /= np.linalg.norm(u); Us = []
    for k in range(m):
        u = u - tg[k] * (u @ tg[k]); u /= np.linalg.norm(u) + 1e-12; Us.append(u.copy())
    Us = np.array(Us); Ws = np.cross(tg, Us)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.cos(th)[None, :, None] * Us[:, None, :] + np.sin(th)[None, :, None] * Ws[:, None, :]
    V = (P[:, None, :] + ring * rr[:, None, None]).reshape(-1, 3); N = ring.reshape(-1, 3)
    K = m if closed else m - 1
    i, j = np.mgrid[0:K, 0:n]; a = (i * n + j).ravel(); b = (i * n + (j + 1) % n).ravel(); a2 = (((i + 1) % m) * n + j).ravel(); b2 = (((i + 1) % m) * n + (j + 1) % n).ravel()
    T = np.vstack([np.c_[a, a2, b], np.c_[b, a2, b2]])
    Vs, Ns, Ts = [V], [N], [T]; base = len(V)
    if caps and not closed:                              # rounded ends
        for k, sg in ((0, -1.0), (m - 1, 1.0)):
            cap = P[k] + tg[k] * sg * rr[k] * 0.6
            Vs.append(cap[None]); Ns.append((tg[k] * sg)[None])
            j = np.arange(n); Ts.append(np.c_[np.full(n, base), k * n + j, k * n + (j + 1) % n]); base += 1
    V = np.vstack(Vs); N = np.vstack(Ns); T = np.vstack(Ts)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vn = N[T].sum(1)
    flip = (fn * vn).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    return V, N, T, np.full(len(T), label)

def pball(c, rad, label=0, n=16, R=I3):
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1))
    Uu = np.stack([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)], -1)
    rad = np.broadcast_to(np.asarray(rad, float), (3,))
    P = (Uu * rad) @ np.asarray(R, float).T + np.asarray(c, float); Nn = (Uu / rad) @ np.asarray(R, float).T
    Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True)
    a, b = Uu.shape[:2]; i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    T = np.vstack([np.c_[q, q + b, q + 1], np.c_[q + 1, q + b, q + b + 1]])
    V = P.reshape(-1, 3); N = Nn.reshape(-1, 3)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vn = N[T].sum(1)
    flip = (fn * vn).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    return V, N, T, np.full(len(T), label)

# ------------------------------------------------------------------ picture frame
def pframe(c, w, h, border=None, depth=None, R=I3, labels=(0, 1, 2), mat=None, corner=None, glass=True):
    """a picture frame, outer size w x h: a moulded profile (rounded outer edge, raised lip, step down to the rebate),
    a mat and glass set back inside it. labels = (frame, mat, glass/picture). Front faces -z; its back is at z = 0
    (hang it with c on the wall surface)."""
    lf, lm, lg = labels
    if border is None: border = float(np.clip(0.07 * min(w, h), 1.2, 5.0))
    if depth is None: depth = float(np.clip(0.55 * border, 1.0, 3.5))
    if corner is None: corner = float(np.clip(0.3 * border, 0.6, 1.6))
    if mat is None: mat = 0.9 * border if min(w, h) > 14 else 0.0
    b, dp = border, depth; e = min(0.3 * dp, 0.35 * b)
    prof = [(0.0, 0.0), (0.0, -dp + e)]
    prof += [(e * (1 - math.cos(a)), -dp + e * (1 - math.sin(a))) for a in np.linspace(0.3, math.pi / 2, 4)]      # rounded outer edge
    prof += [(0.45 * b, -dp), (0.62 * b, -dp + 0.10 * dp), (0.74 * b, -dp + 0.36 * dp)]                           # flat top, then the cove
    prof += [(0.86 * b, -dp + 0.44 * dp), (b - 0.06 * b, -dp + 0.44 * dp), (b, -dp + 0.60 * dp)]                    # inner bead, down to the rebate
    out = rrect_fn(w, h, corner, 4, rmin=0.08)
    ms = [sweep(out, [(lf, prof)], cap_back=lf)]
    zi = -dp + 0.62 * dp
    inner_w, inner_h = w - 2 * b, h - 2 * b
    if mat > 0:
        ms.append(sweep(rrect_fn(inner_w, inner_h, 0.1, 2), [(lm, [(0.0, zi), (mat, zi - 0.12)]), (lg if glass else lm, [(mat, zi - 0.12 + 0.2), (mat + 1e-3, zi - 0.12 + 0.2)])],
                        cap_front=lg if glass else lm))
    else:
        ms.append(sweep(rrect_fn(inner_w, inner_h, 0.1, 2), [(lg, [(0.0, zi), (1e-3, zi)])], cap_front=lg))
    return place(merge(*ms), c, R)

# ------------------------------------------------------------------ paper
def _grid_rr(w, h, r, nx, ny, nc=4):
    """grid over a rounded rectangle: coordinates bunch up in the corner zones and the corner squares are pulled onto
    quarter circles, so the outline is round"""
    def axis(L, n):
        r_ = min(r, L / 2 - 1e-6)
        cz = -L / 2 + r_ * (1 - np.cos(np.linspace(0, math.pi / 2, nc + 1)))
        mid = np.linspace(-L / 2 + r_, L / 2 - r_, max(n, 2))
        return np.concatenate([cz[:-1], mid, -cz[::-1][1:]])
    xs, ys = axis(w, nx), axis(h, ny)
    X, Y = np.meshgrid(xs, ys); P = np.stack([X, Y], -1)
    lo = np.array([-w / 2 + r, -h / 2 + r]); hi = -lo
    Q = np.clip(P, lo, hi); D = P - Q; L = np.linalg.norm(D, axis=-1, keepdims=True)
    P = np.where(L > r, Q + D * r / np.maximum(L, 1e-9), P)
    return P, ys

def pcurl(c, w, h, top=0.0, bottom=0.0, bow=0.0, curl_len=None, kappa=None, corner=None, thick=0.06, R=I3, label=0, back=None, nx=6, ny=24, wave=0.0):
    """a sheet of paper w x h (front faces -z, top is +y) that curls like paper: it bends but never stretches.
    top / bottom = degrees the top / bottom end curls towards the viewer (negative: away) over `curl_len` cm;
    bow = degrees of gentle bend over the whole sheet; kappa(s) = your own curvature (radians per cm) at s cm from
    the bottom; wave = a slight corner lift (cm). Returns the mesh; the sheet's middle stays at c."""
    if corner is None: corner = float(np.clip(0.026 * min(w, h), 0.3, 0.6)) if min(w, h) < 60 else 0.6
    if curl_len is None: curl_len = 0.22 * h
    P2, ys = _grid_rr(w, h, corner, nx, ny)
    s = ys + h / 2                                       # distance from the bottom edge
    def kap(si):
        k = math.radians(bow) / h
        if kappa is not None: k += kappa(si)
        if top and si > h - curl_len: k += math.radians(top) / curl_len
        if bottom and si < curl_len: k -= math.radians(bottom) / curl_len
        return k
    # integrate the centre line: angle, then position (y up, z towards the viewer is negative)
    fine = np.linspace(0, h, 400); kf = np.array([kap(x) for x in fine])
    th = np.concatenate([[0], np.cumsum((kf[1:] + kf[:-1]) / 2 * np.diff(fine))])
    th -= np.interp(h / 2, fine, th)                     # the middle of the sheet stands upright
    yy = np.concatenate([[0], np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2 * np.diff(fine))])
    zz = np.concatenate([[0], np.cumsum((-np.sin(th[1:]) - np.sin(th[:-1])) / 2 * np.diff(fine))])
    yy -= np.interp(h / 2, fine, yy); zz -= np.interp(h / 2, fine, zz)
    S = P2[..., 1] + h / 2
    Y = np.interp(S, fine, yy); Z = np.interp(S, fine, zz); TH = np.interp(S, fine, th)
    X = P2[..., 0]
    if wave: Z = Z - wave * (np.abs(X) / (w / 2)) ** 2 * ((S / h) ** 2)
    Nf = np.stack([np.zeros_like(X), -np.sin(TH), -np.cos(TH)], -1)          # the front's normal
    F = np.stack([X, Y, Z], -1)
    a, b = X.shape; i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    Tq = np.vstack([np.c_[q, q + 1, q + b], np.c_[q + 1, q + b + 1, q + b]])
    Vf = F.reshape(-1, 3); Nfr = Nf.reshape(-1, 3)
    Vb = (F - Nf * thick).reshape(-1, 3)
    nV = len(Vf)
    # the edge strip all round
    border = np.concatenate([np.arange(b), (np.arange(1, a) * b + b - 1), ((a - 1) * b + np.arange(b - 2, -1, -1)), (np.arange(a - 2, 0, -1) * b)])
    e0 = border; e1 = np.roll(border, -1)
    Te = np.vstack([np.c_[e0, e0 + nV, e1], np.c_[e1, e0 + nV, e1 + nV]])
    V = np.vstack([Vf, Vb]); N = np.vstack([Nfr, -Nfr]); T = np.vstack([Tq, Tq[:, ::-1] + nV, Te])
    I = np.concatenate([np.full(len(Tq), label), np.full(len(Tq), label if back is None else back), np.full(len(Te), label)])
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vn = N[T].sum(1)
    flip = (fn * vn).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    return place((V, N, T, I), c, R)

def curl_frame(w, h, s, x=0.0, top=0.0, bottom=0.0, bow=0.0, curl_len=None, kappa=None):
    """where a point of that sheet is: local (position, normal) of the spot x cm from the centre line and s cm from
    the bottom - for drawing or writing on a curled sheet"""
    if curl_len is None: curl_len = 0.22 * h
    def kap(si):
        k = math.radians(bow) / h
        if kappa is not None: k += kappa(si)
        if top and si > h - curl_len: k += math.radians(top) / curl_len
        if bottom and si < curl_len: k -= math.radians(bottom) / curl_len
        return k
    fine = np.linspace(0, h, 400); kf = np.array([kap(x_) for x_ in fine])
    th = np.concatenate([[0], np.cumsum((kf[1:] + kf[:-1]) / 2 * np.diff(fine))]); th -= np.interp(h / 2, fine, th)
    yy = np.concatenate([[0], np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2 * np.diff(fine))])
    zz = np.concatenate([[0], np.cumsum((-np.sin(th[1:]) - np.sin(th[:-1])) / 2 * np.diff(fine))])
    yy -= np.interp(h / 2, fine, yy); zz -= np.interp(h / 2, fine, zz)
    t_ = float(np.interp(s, fine, th))
    return np.array([x, float(np.interp(s, fine, yy)), float(np.interp(s, fine, zz))]), np.array([0.0, -math.sin(t_), -math.cos(t_)])
