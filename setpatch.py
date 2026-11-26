"""setpatch.py - fix props inside the prebuilt interior sets (sets/set_*.npz) without Blender.

Builds small meshes in numpy (same conventions as build_sets2.export: Blender metres, Z up, Y = depth, exported
as cm with y up and z = depth) and swaps them into the set files. Run once:  python setpatch.py
Fixes (v7.3):
  * chairs: real chairs everywhere (four legs, back posts, rails, normal back height) - the war-room chairs had no legs
  * desk lamps: one connected lamp (base, two arms with joints, shade on the end) - the old parts floated apart
  * plants: proper snake-plant leaves (tapered, pointed, curving out of the pot) instead of flat sticks
  * hanging coats: flattened like garments on a hook instead of round cones
The originals are kept as sets/set_<name>.orig.npz the first time.
"""
import os, math, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = os.path.join(HERE, 'sets')
WALL = 2.0
CLOCK_POS = (-235.0, -15.0)    # cm moved: left of the picture, clear of the man's raised fist

def cv(A): return np.c_[A[:, 0], A[:, 2], A[:, 1]]          # blender (x, y, z) -> engine (x, z, y)
def icv(A): return np.c_[A[:, 0], A[:, 2], A[:, 1]]         # its own inverse

class Mesh:
    def __init__(self): self.V, self.N, self.T, self.C = [], [], [], []; self.n = 0
    def add(self, V, N, T, cls):
        V = np.asarray(V, float); N = np.asarray(N, float); T = np.asarray(T, np.int64)
        self.V.append(V); self.N.append(N); self.T.append(T + self.n); self.C.append(np.full(len(T), cls, dtype=object)); self.n += len(V)
    def arrays(self):
        """engine arrays (cm)"""
        V = np.vstack(self.V); N = np.vstack(self.N)
        return cv(V) * 100.0, cv(N), np.vstack(self.T), np.concatenate(self.C).astype(str)

def _rotz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def box(m, c, size, cls, R=np.eye(3)):
    """v11.1: rounded box (blender coords) - soft corners like everything else"""
    import sys as _s; _s.path.insert(0, HERE)
    from vframe import rounded_box
    sz = np.asarray(size, float); s = np.sort(sz); rad = np.minimum(min(0.12 * s[1], 0.2), 0.45 * sz)
    V, N, T = rounded_box(sz, rad)
    m.add(V @ np.asarray(R).T + np.asarray(c, float), N @ np.asarray(R).T, T, cls)

def tube(m, p0, p1, r0, r1, cls, n=14, caps=True):
    """smooth cylinder / cone between two points"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0; L = np.linalg.norm(ax); ax /= L
    t = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ax, t); u /= np.linalg.norm(u); v = np.cross(ax, u)
    th = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    ring = np.outer(np.cos(th), u) + np.outer(np.sin(th), v)
    slope = (r0 - r1) / L
    nr = ring + ax * slope; nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    V = np.vstack([p0 + ring * r0, p1 + ring * r1]); N = np.vstack([nr, nr])
    i = np.arange(n); j = (i + 1) % n
    T = np.vstack([np.c_[i, j, i + n], np.c_[j, j + n, i + n]])
    m.add(V, N, T, cls)
    if caps:
        for p, r, s in ((p0, r0, -1), (p1, r1, 1)):
            if r <= 1e-6: continue
            V = np.vstack([[p], p + ring * r]); N = np.tile(ax * s, (n + 1, 1))
            T = np.c_[np.zeros(n, int), 1 + i, 1 + j] if s > 0 else np.c_[np.zeros(n, int), 1 + j, 1 + i]
            m.add(V, N, T, cls)

def ball(m, c, r, cls, seg=10):
    a, b = np.meshgrid(np.linspace(0, 2 * math.pi, seg + 1), np.linspace(0, math.pi, seg // 2 + 1))
    P = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3)
    A, B = seg + 1, seg // 2 + 1
    q = (np.arange(B - 1)[:, None] * A + np.arange(A - 1)[None, :]).ravel()
    T = np.vstack([np.c_[q, q + A, q + 1], np.c_[q + 1, q + A, q + A + 1]])
    m.add(c + P * r, P, T, cls)

# ------------------------------------------------------------------ props
def chair(m, cx, cy, back=(-1.0, 0.0), rz=0.0, cls_dark='woodd', cls='wood'):
    """a plain wooden chair. back = direction (blender x, y) from the seat centre to the backrest"""
    bx, by = back; ang = math.atan2(by, bx)
    R = _rotz(ang)                                     # local +x points to the back
    c0 = np.array([cx, cy, 0.0])
    P = lambda x, y, z: c0 + R @ np.array([x, y, z])
    seat_h, half, leg = 0.45, 0.21, 0.034
    box(m, P(0, 0, seat_h), (0.46, 0.46, 0.04), cls_dark, R)
    box(m, P(0, 0, seat_h - 0.045), (0.40, 0.40, 0.05), cls_dark, R)               # apron under the seat
    for lx in (-half + 0.02, half - 0.02):
        for ly in (-half + 0.02, half - 0.02):
            top = 0.93 if lx > 0 else seat_h - 0.02                               # back legs run up as the back posts
            box(m, P(lx, ly, top / 2), (leg, leg, top), cls_dark, R)
    for z, hgt in ((0.88, 0.09), (0.70, 0.05)):                                    # top rail and a lower rail
        box(m, P(half - 0.02, 0, z), (0.026, 2 * half - 0.01, hgt), cls_dark, R)
    for ly in (-0.07, 0.0, 0.07):                                                  # three slats between the rails
        box(m, P(half - 0.02, ly, 0.785), (0.018, 0.035, 0.14), cls, R)
    for lx in (-half + 0.02, half - 0.02):                                         # stretchers low between the legs
        box(m, P(lx, 0, 0.14), (0.022, 2 * half - 0.05, 0.022), cls_dark, R)

def desk_lamp(m, x, y, z, facing=1.0):
    """base, lower arm, elbow, upper arm, shade - all connected"""
    f = facing
    base = np.array([x, y, z])
    tube(m, base, base + [0, 0, 0.022], 0.078, 0.07, 'metal', 20)
    j0 = base + [0, 0, 0.035]; ball(m, j0, 0.018, 'metal')
    j1 = j0 + [-0.09 * f, 0.0, 0.34]; ball(m, j1, 0.017, 'metal')
    tube(m, j0, j1, 0.009, 0.009, 'metal', 8, caps=False)
    j2 = j1 + [0.25 * f, 0.0, 0.08]; ball(m, j2, 0.016, 'metal')
    tube(m, j1, j2, 0.008, 0.008, 'metal', 8, caps=False)
    d = np.array([0.55 * f, 0.0, -0.83]); d /= np.linalg.norm(d)
    tube(m, j2 - d * 0.01, j2 + d * 0.05, 0.026, 0.03, 'metal', 14)                # shade neck
    tube(m, j2 + d * 0.05, j2 + d * 0.17, 0.03, 0.088, 'shade', 22, caps=False)
    tube(m, j2 + d * 0.165, j2 + d * 0.17, 0.088, 0.088, 'shade', 22, caps=False)

def snake_plant(m, x, y, s, seed=11, zb=0.0):
    """tapered pointed blades curving out of the pot (pot rim top at 0.3525 s)"""
    rr = np.random.default_rng(seed)
    z0 = zb + 0.33 * s
    nb = 12
    for k in range(nb):
        a = k * 2.399 + rr.uniform(-0.3, 0.3)
        hh = (0.42 + 0.38 * rr.random()) * s * (0.8 if k % 4 == 0 else 1.0)
        lean = math.radians(rr.uniform(4, 20) + (10 if k > 7 else 0))
        w = (0.042 + 0.018 * rr.random()) * s
        out = np.array([math.cos(a), math.sin(a), 0.0])
        face = np.array([-math.sin(a + 1.2), math.cos(a + 1.2), 0.0])            # blade width direction (twisted)
        r0 = 0.05 * s * rr.random()
        base = np.array([x, y, z0]) + out * r0
        segs = 9; L = []
        for i in range(segs + 1):
            t = i / segs
            ang = lean * (0.35 + 1.1 * t)                                          # curls out more near the top
            p = base + out * (hh * t * math.sin(ang)) + np.array([0, 0, hh * t * math.cos(ang) * 0.98])
            ww = w * (1.0 - t ** 2.4) * (0.75 + 0.25 * math.sin(math.pi * min(1, t * 1.3)))
            tw = face * math.cos(0.5 * t) + out * math.sin(0.5 * t) * 0.3
            L.append((p, ww, tw))
        V, N, T = [], [], []
        for i, (p, ww, tw) in enumerate(L):
            V += [p - tw * ww, p + tw * ww]
            nn = np.cross(tw, np.array([0, 0, 1.0])); nn /= np.linalg.norm(nn) + 1e-9
            N += [nn, nn]
        for i in range(segs):
            q = 2 * i; T += [(q, q + 1, q + 3), (q, q + 3, q + 2)]
        V = np.array(V); N = np.array(N); T = np.array(T)
        m.add(V, N, T, 'leaves')
        m.add(V + N * 0.004 * s, -N, T[:, ::-1], 'leaves')                        # the back face (blades have some body)

# ------------------------------------------------------------------ set file helpers
def _fn(name): return ('%s.npz' % name) if name.startswith('street') else ('set_%s.npz' % name)

def load(name):
    path = os.path.join(SETS, _fn(name))
    orig = os.path.join(SETS, _fn(name).replace('.npz', '.orig.npz'))
    if not os.path.exists(orig): shutil.copy(path, orig)
    S = np.load(orig); out = {}
    for g in sorted({k.split('__')[0] for k in S.files}):
        out[g] = dict(V=S[g + '__V'], N=S[g + '__N'], T=S[g + '__T'], C=S[g + '__C'])
    return out

def save(name, G):
    arrs = {}
    for g, d in G.items():
        for k in ('V', 'N', 'T', 'C'): arrs['%s__%s' % (g, k)] = d[k]
    np.savez_compressed(os.path.join(SETS, _fn(name)), **arrs)

def drop_tris(d, keep):
    d = dict(d); d['T'] = d['T'][keep]; d['C'] = d['C'][keep]; return d

def tris_in_box(d, lo, hi):
    """triangles whose 3 vertices all lie in a blender-coords box"""
    P = icv(d['V'] / 100.0)[d['T']]                   # (n, 3, 3) blender coords
    return np.all((P >= np.asarray(lo)) & (P <= np.asarray(hi)), axis=(1, 2))

def append(d, m):
    V, N, T, C = m.arrays()
    n0 = len(d['V'])
    return dict(V=np.vstack([d['V'], V]), N=np.vstack([d['N'], N]), T=np.vstack([d['T'], T + n0]), C=np.concatenate([d['C'].astype(str), C]))

def fresh(m):
    V, N, T, C = m.arrays(); return dict(V=V, N=N, T=T, C=C)

def pot_spots(d):
    """(x, y, s) of every pot in a group, from its 'pot' triangles"""
    sel = d['C'] == 'pot'
    if not sel.any(): return []
    P = icv(d['V'][np.unique(d['T'][sel])] / 100.0)
    spots = []; used = np.zeros(len(P), bool)
    for i in range(len(P)):
        if used[i]: continue
        near = (np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1]) < 0.3) & ~used
        used |= near; Q = P[near]
        cx, cy = (Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2
        s = (Q[:, 2].max() - Q[:, 2].min()) / 0.3525
        if s > 0.15: spots.append((cx, cy, s, Q[:, 2].min()))
    return spots

def fix_plants(G):
    for g, d in G.items():
        if not (d['C'] == 'leaves').any() or not (d['C'] == 'pot').any(): continue
        spots = pot_spots(d)
        d = drop_tris(d, d['C'] != 'leaves')
        m = Mesh()
        for k, (x, y, s, zb) in enumerate(spots):
            snake_plant(m, x, y, s, seed=11 + k, zb=zb)                            # (pots may stand on furniture)
        G[g] = append(d, m)
    return G

def coat(m, cx, cy_front, ztop, w=0.36, L=0.86, depth=0.11, seed=0):
    """a coat hanging from a hook: shoulders, a straight body with a slight flare, sleeves down the sides, a collar.
    Built as a front-view outline pushed out in depth (blender coords; cy_front = its front face)."""
    rr = np.random.default_rng(seed)
    hw = w / 2
    prof = [(0.0, 0.0), (0.05, -0.02), (hw * 0.95, -0.09), (hw, -0.16), (hw * 1.02, -0.45), (hw * 1.08, -L + 0.03),
            (hw * 1.02, -L), (-hw * 1.02, -L), (-hw * 1.08, -L + 0.03), (-hw * 1.02, -0.45), (-hw, -0.16), (-hw * 0.95, -0.09), (-0.05, -0.02)]
    P = np.array([(cx + x, ztop + z) for x, z in prof])
    yb, yf = cy_front + depth, cy_front
    n = len(P)
    Vf = np.c_[P[:, 0], np.full(n, yf), P[:, 1]]; Vb = np.c_[P[:, 0], np.full(n, yb), P[:, 1]]
    c = P.mean(0)
    # front and back faces (fan from the centre)
    for V_, yv, s in ((Vf, yf, -1), (Vb, yb, 1)):
        cc = np.array([[c[0], yv + s * 0.035, c[1]]])                              # the cloth bulges a little
        VV = np.vstack([cc, V_]); NN = np.tile([0, s, 0], (n + 1, 1)).astype(float)
        rim = V_ - cc; rim[:, 1] = 0; rim /= np.linalg.norm(rim, axis=1, keepdims=True) + 1e-9
        NN[1:] = NN[1:] * 0.55 + rim * 0.45; NN /= np.linalg.norm(NN, axis=1, keepdims=True)
        i = np.arange(n); j = (i + 1) % n
        T = np.c_[np.zeros(n, int), 1 + i, 1 + j] if s < 0 else np.c_[np.zeros(n, int), 1 + j, 1 + i]
        m.add(VV, NN, T, 'coat')
    # sides
    for i in range(n):
        j = (i + 1) % n
        e = P[j] - P[i]; nn = np.array([e[1], 0.0, -e[0]]); nn /= np.linalg.norm(nn) + 1e-9
        V = [Vf[i], Vf[j], Vb[j], Vb[i]]
        m.add(V, [nn] * 4, [(0, 2, 1), (0, 3, 2)], 'coat')
    # sleeves hanging down each side, a touch in front of the body
    for sx in (-1, 1):
        tube(m, [cx + sx * (hw - 0.02), yf + 0.02, ztop - 0.12], [cx + sx * (hw - 0.005), yf + 0.005, ztop - 0.66], 0.042, 0.036, 'coat', 12)
    # the front opening, a little proud of the cloth
    box(m, np.array([cx + 0.012, yf - 0.03, ztop - L / 2 - 0.04]), (0.012, 0.012, L - 0.12), 'coat')

def fix_coats(G):
    for g, d in G.items():
        sel = d['C'] == 'coat'
        if not sel.any(): continue
        P = icv(d['V'][np.unique(d['T'][sel])] / 100.0)
        order = np.argsort(P[:, 0]); groups = []; cur = [order[0]]
        for a_, b_ in zip(order[:-1], order[1:]):
            if P[b_, 0] - P[a_, 0] > 0.06: groups.append(cur); cur = []
            cur.append(b_)
        groups.append(cur)
        d = drop_tris(d, ~sel)
        m = Mesh()
        for k, gg in enumerate(groups):
            Q = P[np.array(gg)]
            x0, x1 = Q[:, 0].min(), Q[:, 0].max(); nc = max(1, int(round((x1 - x0) / 0.36)))   # touching coats
            ztop = Q[:, 2].max(); L = ztop - Q[:, 2].min()
            yb = Q[:, 1].max()                                                      # wall side
            for j in range(nc):
                cx = x0 + (x1 - x0) * (j + 0.5) / nc
                coat(m, cx, yb - 0.12, ztop, w=0.31, L=L, depth=0.10, seed=k * 7 + j)
        G[g] = append(d, m)
    return G

def leafy_crown(m, c, r, n=40, seed=5):
    """a tree crown built from clumps of leaves (many overlapping balls): a scalloped outline and visible clumps,
    like a drawn tree, instead of one smooth blob. c, r: centre and radii (blender metres)."""
    rg = np.random.default_rng(seed)
    c = np.asarray(c, float); r = np.asarray(r, float)
    for k in range(n):
        while True:
            q = rg.uniform(-1, 1, 3)
            if 0.45 < np.linalg.norm(q) < 1.0: break
        q[2] = abs(q[2]) * 0.9 if rg.random() < 0.6 else q[2]                   # fuller at the top
        rad = rg.uniform(0.15, 0.29) * r.mean() * (1.1 - 0.3 * np.linalg.norm(q))
        ball(m, c + q * r * 0.78, rad, 'leaves', seg=14)

def apartment(m, xc, w, floors, yd, seed, floor_h=2.9, depth=9.0):
    """a plain apartment block seen from the street (v10, like the reference drawing): flat front, a regular grid of
    small square windows with frames, an entrance, a parapet, a stair-head box and an aerial on the roof"""
    rg = np.random.default_rng(seed)
    h = floors * floor_h + 0.9
    box(m, (xc, yd + depth / 2, h / 2), (w, depth, h), 'wall')
    box(m, (xc, yd + depth / 2, h + 0.14), (w + 0.36, depth + 0.36, 0.28), 'wall')                 # parapet cap
    box(m, (xc, yd - 0.05, 0.25), (w + 0.1, 0.12, 0.5), 'kerb')                                      # plinth
    cols = max(3, int((w - 1.0) / 1.9)); pitch = (w - 1.2) / cols
    door_c = cols // 2 if rg.random() < 0.6 else int(rg.integers(0, cols))
    for f in range(floors):
        zc = f * floor_h + 1.75
        for c in range(cols):
            x = xc - w / 2 + 0.6 + pitch * (c + 0.5)
            if f == 0 and c == door_c:
                box(m, (x, yd - 0.06, 1.25), (1.7, 0.14, 2.5), 'frame')
                box(m, (x - 0.38, yd - 0.12, 1.2), (0.7, 0.08, 2.2), 'door'); box(m, (x + 0.38, yd - 0.12, 1.2), (0.7, 0.08, 2.2), 'door')
                box(m, (x, yd - 0.3, 2.62), (2.3, 0.6, 0.12), 'wall')                                 # little canopy
                continue
            box(m, (x, yd - 0.05, zc), (1.16, 0.12, 1.26), 'frame')
            box(m, (x, yd - 0.10, zc), (0.86, 0.08, 0.96), 'glass' if rg.random() < 0.16 else 'glass_lit')
            box(m, (x, yd - 0.09, zc - 0.70), (1.30, 0.18, 0.07), 'frame')                           # sill
    sx = xc + rg.uniform(-0.25, 0.25) * w
    box(m, (sx, yd + 3.0, h + 1.2), (2.6, 3.0, 2.0), 'wall'); box(m, (sx, yd + 3.0, h + 2.26), (2.9, 3.3, 0.14), 'wall')
    ax = xc + rg.uniform(-0.35, 0.35) * w
    tube(m, (ax, yd + 2.0, h + 0.2), (ax, yd + 2.0, h + 3.4), 0.05, 0.04, 'metal', 6)
    for k, zz in enumerate((h + 3.1, h + 2.6)):
        tube(m, (ax - 0.55 + 0.15 * k, yd + 2.0, zz), (ax + 0.55 - 0.15 * k, yd + 2.0, zz), 0.035, 0.035, 'metal', 5)

def street_lamp(m, x, y, h=3.1):
    """a street lamp like the reference: stepped base, slim tapered pole, a curved swan-neck arm, a lantern head"""
    c = 'shade'                                                                                       # light painted metal
    tube(m, (x, y, 0.0), (x, y, 0.40), 0.095, 0.085, c, 14); tube(m, (x, y, 0.40), (x, y, 0.47), 0.085, 0.055, c, 14)
    tube(m, (x, y, 0.47), (x, y, h - 0.55), 0.050, 0.038, c, 12)
    tube(m, (x, y, h - 0.61), (x, y, h - 0.55), 0.052, 0.052, c, 12)                                 # collar
    pts = []
    for t in np.linspace(0, 1, 9):                                                                    # the swan neck: up, over, out to the left
        a = t * math.pi * 0.56
        pts.append((x - 0.44 * (1 - math.cos(a)) - 0.26 * t, y, h - 0.55 + 0.46 * math.sin(a)))
    for a_, b_ in zip(pts[:-1], pts[1:]): tube(m, a_, b_, 0.034, 0.034, c, 8, caps=False)
    for p in pts[1:-1]: ball(m, np.array(p), 0.035, c, 8)
    ex, _, ez = pts[-1]
    tube(m, (ex + 0.05, y, ez - 0.01), (ex - 0.46, y, ez - 0.06), 0.062, 0.078, c, 12)               # lantern body
    tube(m, (ex - 0.08, y, ez - 0.075), (ex - 0.42, y, ez - 0.10), 0.055, 0.066, 'glass_lit', 10)    # the lens underneath

def main():
    # street (v10): apartment blocks with window grids far behind the house, a proper street lamp
    G = load('street3d')
    for g in [g for g in G if g.startswith('apt')]: del G[g]
    for k, (xc, w, fl) in enumerate(((-47.5, 10.5, 5), (-34.0, 12.0, 6), (-21.0, 9.5, 4), (15.5, 10.5, 5), (28.5, 12.0, 4), (42.0, 10.0, 5), (-58.5, 9.5, 6), (54.0, 10.0, 4))):
        m = Mesh(); apartment(m, xc, w, fl, 125.0, 40 + k); G['apt%d' % k] = fresh(m)
    m = Mesh(); street_lamp(m, 3.95, -0.95, h=2.85); G['lamp'] = fresh(m)
    d = G['tree']; d = drop_tris(d, d['C'] != 'leaves')
    m = Mesh()
    leafy_crown(m, (-8.85, 18.08, 4.12), (1.85, 1.72, 1.65), n=110)
    for (ex, ey, ez) in ((-10.0, 17.6, 4.3), (-7.9, 18.3, 4.5), (-8.6, 18.6, 4.9), (-9.3, 17.9, 4.7)):     # branches into it
        tube(m, (-9.5, 18.03, 3.0), (ex, ey, ez), 0.07, 0.03, 'bark', 8)
    G['tree'] = append(d, m); save('street3d', G)
    # desk set
    G = load('desk')
    m = Mesh(); chair(m, -0.50, 1.22, back=(-1.0, 0.0)); G['chair'] = fresh(m)          # pulled up to the desk
    d = G['desk']; d = drop_tris(d, ~tris_in_box(d, (1.18, 1.36, 0.76), (1.58, 1.64, 1.40)))
    m = Mesh(); desk_lamp(m, 1.3, 1.5, 0.765, facing=1.0); G['desk'] = append(d, m)
    save('desk', fix_coats(fix_plants(G)))
    # evidence
    G = load('evidence')
    m = Mesh(); chair(m, -0.3, 0.35, back=(1.0, 0.0)); G['chair'] = fresh(m)
    d = G['desk']; d = drop_tris(d, ~tris_in_box(d, (0.43, 0.86, 0.39), (0.83, 1.14, 1.02)))
    m = Mesh(); desk_lamp(m, 0.55, 1.0, 0.4, facing=1.0); G['desk'] = append(d, m)
    save('evidence', fix_coats(fix_plants(G)))
    # war room: chairs with legs
    G = load('warroom')
    m = Mesh(); chair(m, -0.8, 1.45, back=(0.0, 1.0)); chair(m, 0.7, 1.5, back=(math.sin(-0.15), math.cos(0.15))); G['chairs'] = fresh(m)
    save('warroom', G)
    # bedroom: the wall clock moves off the spot where the man raises his fist (it read as him holding the clock)
    G = load('bedroom')
    d = dict(G['decor']); P = icv(d['V'] / 100.0)
    sel = (P[:, 0] > 0.05) & (P[:, 0] < 0.55) & (P[:, 2] > 1.93) & (P[:, 2] < 2.43) & (P[:, 1] > 1.9)
    V = d['V'].copy(); V[sel, 0] += CLOCK_POS[0]; V[sel, 1] += CLOCK_POS[1]; d['V'] = V; G['decor'] = d
    save('bedroom', fix_coats(fix_plants(G)))
    for name in ('living', 'closet', 'hallway'):
        G = load(name); save(name, fix_coats(fix_plants(G)))
    print('sets patched')

if __name__ == '__main__':
    main()
