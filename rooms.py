"""rooms.py (v12) - real rooms, laid out the way real rooms are, with camera setups that see the action.

A room is built in the engine's own units (cm; x right, y up, z into the room; origin = middle of the floor) from the
full rounded objects of `shapes.py` / `objects.py`. All four walls exist; a camera setup leaves out the wall (and the
things on it) that the camera looks through.

    import rooms
    sh = rooms.shot('living', 'A')                 # camera setup A, B or 'cut' (see docs/realism.md section 3)
    sh.set_screen('tv', lambda s: UI.tv_picture(s, t=t))            # what the TV shows this frame
    r = A2.man('idle', t, **sh.seat('sofa', 1))                     # a person in a real seat, facing the right way
    sh.frame(f, t, [mitem(r, sh.L['sofa_base'] + 1, 'man')])        # sh.L[group] = that group's layer

    python3 scene/rooms.py            # writes sets/set_living.npz and sets/set_office.npz (+ .meta.json) for load_set

Rooms: living (TV on the back wall facing the sofa; sofa back to camera, turned 18 deg) - office (desk across the
frame, the person behind it facing the camera, monitor angled 25 deg towards them).
New rooms for a video are built the same way: a function that returns a Room, registered in ROOMS.
"""
import os, sys, math, json, fnmatch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), 'ink')):
    if _p not in sys.path: sys.path.insert(0, _p)
import shapes as S
from shapes import rot, merge, place, I3
import objects as OB
import ui as UI
import setpatch as SP

def Ry(deg): return rot(0, math.radians(deg), 0)

class Room:
    def __init__(self, name, w, d, h):
        self.name, self.w, self.d, self.h = name, w, d, h
        self.G = {}; self.objs = {}; self.anchors = {}; self.setups = {}; self.screens = {}; self.seats = {}
        self.after = {}                                   # group -> the group it must be drawn right after (curtains after their window)
        self.rests = []                                   # v12.1: (group, vertices) of things standing on furniture - they get a contact shadow
        self.hooks = {}                                   # group -> fn(ink, cam) drawn right after that group (glass panes, floor grout)
    def add(self, g, mesh, cls=None):
        if mesh is None: return
        V, N, T, I = mesh
        C = np.full(len(T), cls, dtype=object) if cls is not None else np.array(['ob%d' % int(i) for i in I], dtype=object)
        self.G.setdefault(g, []).append((np.asarray(V, float), np.asarray(N, float), np.asarray(T), C))
    def put(self, g, obj, screen=None, rest=None):
        """a placed object; its printed details are drawn with the group. screen = a name: its screen can be set per
        frame with shot.set_screen(name, draw). rest: it stands on furniture and gets a soft contact shadow where it
        touches (None = decide from its shape: anything off the floor whose base is not a thin edge - a cup, a phone, a
        book, a monitor's foot; not a picture on a wall)"""
        self.add(g, obj.mesh)
        V = np.asarray(obj.mesh[0], float)
        if rest is None: rest = _rests_on_base(V)
        if rest: self.rests.append((g, V))
        if screen: self.screens[screen] = (g, obj)
        elif obj.decals: self.objs.setdefault(g, []).append(obj)
        return obj
    def env(self):
        from vframe import CLS
        out = {}
        for g, parts in self.G.items():
            Vs, Ns, Ts, Cs, base = [], [], [], [], 0
            for V, N, T, C in parts: Vs.append(V); Ns.append(N); Ts.append(T + base); Cs.append(C); base += len(V)
            C = np.concatenate(Cs)
            out[g] = (np.vstack(Vs), np.vstack(Ns), np.vstack(Ts), np.array([CLS.index(c) if c in CLS else 4 for c in C]))
        return out
    def save(self, d=None):
        d = d or os.path.join(HERE, 'sets'); arrs = {}
        for g, parts in self.G.items():
            Vs, Ns, Ts, Cs, base = [], [], [], [], 0
            for V, N, T, C in parts: Vs.append(V); Ns.append(N); Ts.append(T + base); Cs.append(C); base += len(V)
            arrs[g + '__V'] = np.vstack(Vs).astype(np.float32); arrs[g + '__N'] = np.vstack(Ns).astype(np.float32); arrs[g + '__T'] = np.vstack(Ts); arrs[g + '__C'] = np.concatenate(Cs).astype(str)
        np.savez_compressed(os.path.join(d, 'set_%s.npz' % self.name), **arrs)
        js = lambda o: o.tolist() if isinstance(o, np.ndarray) else o
        json.dump(dict(size=[self.w, self.d, self.h], anchors={k: js(np.asarray(v)) for k, v in self.anchors.items()}, setups=self.setups,
                       seats=self.seats, groups=sorted(self.G)), open(os.path.join(d, 'set_%s.meta.json' % self.name), 'w'), indent=1)

# ====================================================================== architecture (stays straight)
def quad(p0, p1, p2, p3):
    """one flat rectangle (two triangles), normal by the right-hand rule p0 -> p1 -> p2"""
    P = np.array([p0, p1, p2, p3], float); n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n) + 1e-12
    return P, np.tile(n, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]), np.zeros(2, int)

def wall(room, g, axis, at, a0, a1, y0=0.0, y1=None, inward=1.0, openings=(), thick=14.0, cls='wall'):
    """a straight wall. axis='z': a wall across the room at z = at, from x = a0 to a1 (inward = -1: it faces -z, the
    back wall; +1: it faces +z). axis='x': a side wall at x = at from z = a0 to a1 (inward = +1 faces +x).
    openings = [(u0, u1, v0, v1)]: holes (along the wall, and in height) for windows and doors, with their reveals."""
    y1 = room.h if y1 is None else y1
    def P(u, v, off=0.0):
        return (u, v, at + off) if axis == 'z' else (at + off, v, u)
    us = sorted({a0, a1} | {o[0] for o in openings} | {o[1] for o in openings}); vs = sorted({y0, y1} | {o[2] for o in openings} | {o[3] for o in openings})
    ms = []
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            ua, ub, va, vb = us[i], us[i + 1], vs[j], vs[j + 1]; um, vm = (ua + ub) / 2, (va + vb) / 2
            if any(o[0] < um < o[1] and o[2] < vm < o[3] for o in openings): continue
            q = quad(P(ua, va), P(ub, va), P(ub, vb), P(ua, vb))
            want = np.array([0, 0, inward]) if axis == 'z' else np.array([inward, 0, 0])
            if q[1][0] @ want < 0: q = quad(P(ua, va), P(ua, vb), P(ub, vb), P(ub, va))
            ms.append(q)
    for (u0, u1, v0, v1) in openings:                      # the reveals: the wall's thickness shows in the opening
        off = -inward * thick
        for (pa, pb) in (((u0, v0), (u0, v1)), ((u1, v1), (u1, v0)), ((u0, v1), (u1, v1)), ((u1, v0), (u0, v0))):
            if pa[1] == y0 and pb[1] == y0: continue       # no sill under a door
            q = quad(P(*pa), P(*pb), P(*pb, off=off), P(*pa, off=off))
            cen = np.array(P((u0 + u1) / 2, (v0 + v1) / 2)); mid = q[0].mean(0)
            if q[1][0] @ (cen - mid) < 0: q = quad(P(*pb), P(*pa), P(*pa, off=off), P(*pb, off=off))
            ms.append(q)
    room.add(g, merge(*ms), cls)

def shell(room, floor='floor', planks=True, skip=()):
    """floor (plank lines), ceiling, cornice and skirting on every wall"""
    w, d, h = room.w, room.d, room.h
    room.add('floor', quad((-w / 2, 0, -d / 2), (-w / 2, 0, d / 2), (w / 2, 0, d / 2), (w / 2, 0, -d / 2)), 'floor' if planks else 'tile')
    room.add('ceiling', quad((-w / 2, h, -d / 2), (w / 2, h, -d / 2), (w / 2, h, d / 2), (-w / 2, h, d / 2)), 'ceiling')

def trim(room, g, axis, at, a0, a1, inward, gaps=()):
    """skirting board and cornice along one wall (rounded profiles), broken at doors"""
    spans = [(a0, a1)]
    for (g0, g1) in gaps:
        nxt = []
        for (s0, s1) in spans:
            if g1 <= s0 or g0 >= s1: nxt.append((s0, s1)); continue
            if g0 > s0: nxt.append((s0, g0))
            if g1 < s1: nxt.append((g1, s1))
        spans = nxt
    for (s0, s1) in spans:
        L = s1 - s0; mid = (s0 + s1) / 2
        for (yc, hh, tt) in ((5.0, 10.0, 1.6),):
            if axis == 'z': room.add(g, S.prbox((mid, yc, at + inward * tt / 2), (L, hh, tt), corner=0.6, edge=0.5, axis=0, label=0), 'frame')
            else: room.add(g, S.prbox((at + inward * tt / 2, yc, mid), (tt, hh, L), corner=0.6, edge=0.5, axis=2, label=0), 'frame')
    L = a1 - a0; mid = (a0 + a1) / 2; yc = room.h - 4.0
    if axis == 'z': room.add(g, S.prbox((mid, yc, at + inward * 2.5), (L, 8.0, 5.0), corner=1.8, edge=1.6, axis=0, label=0), 'frame')
    else: room.add(g, S.prbox((at + inward * 2.5, yc, mid), (5.0, 8.0, L), corner=1.8, edge=1.6, axis=2, label=0), 'frame')

def _on_wall(axis, at, inward, u, v, off=0.0):
    """world point on a wall + the rotation that makes a front-facing (-z) thing face into the room from that wall"""
    if axis == 'z':
        return np.array([u, v, at + inward * off]), (I3 if inward < 0 else Ry(180))
    return np.array([at + inward * off, v, u]), (Ry(-90) if inward > 0 else Ry(90))

def window(room, g, axis, at, inward, u, v, w=150.0, h=130.0, curtains=True, blinds=False, gc=None):
    """a window in a wall opening: a rounded frame, two sashes with a glazing bar, glass with a navy shine, a sill;
    curtains on a pole (their own group) or slatted blinds"""
    c, R = _on_wall(axis, at, inward, u, v)
    fr = 6.0
    ms = []
    for (ox, oy, sx, sy) in ((0, h / 2 - fr / 2, w, fr), (0, -h / 2 + fr / 2, w, fr), (-w / 2 + fr / 2, 0, fr, h), (w / 2 - fr / 2, 0, fr, h), (0, 0, 4.5, h - fr)):
        ms.append(S.prbox((ox, oy, 4.0), (sx, sy, 7.0), corner=1.0, edge=1.0, axis=2, label=0))
    room.add(g, place(merge(*ms), c, R), 'frame')
    if blinds: room.add(g, place(S.pslab((0, 0, 6.5), (w - fr, h - fr, 0.6), corner=0.5, edge=0.2, label=0), c, R), 'ob%d' % OB.GLASS)   # behind blinds: glass with a navy shine
    # (an open window has no pane mesh: the rooftops outside show through, as in every older room)
    room.add(g, place(S.prbox((0, -h / 2 - 2.0, -3.0), (w + 16, 4.0, 14.0), corner=1.6, edge=1.4, axis=1, label=0), c, R), 'frame')      # sill
    if blinds:
        ms = [S.prbox((0, h / 2 - 3.0, 1.0), (w - fr + 2, 5.0, 5.0), corner=1.2, edge=1.0, axis=0, label=0)]
        n = int((h - fr - 8) / 6.4); sl = []
        for k in range(n):
            sl.append(S.prbox((0, h / 2 - 9.0 - k * 6.4, 1.0), (w - fr - 1.0, 0.4, 4.6), corner=0.2, edge=0.18, axis=0, R=rot(0.45, 0, 0), label=0))
        room.add((gc or g) + '_blinds', place(merge(*sl), c, R), 'ob%d' % OB.FINE)
        for sx in (-0.3, 0.3): ms.append(S.ptube([(sx * w, h / 2 - 5, -1.2), (sx * w, -h / 2 + 7, -1.2)], 0.25, n=6))
        room.add((gc or g) + '_blinds', place(merge(*ms), c, R), 'frame'); room.after[(gc or g) + '_blinds'] = g
    if curtains:
        gc = gc or 'curtain'; ms = []
        pole_y = h / 2 + 16.0
        ms.append(S.ptube([(-w / 2 - 34, pole_y, -9.0), (w / 2 + 34, pole_y, -9.0)], 1.5, n=10))
        for sx in (-1, 1): ms.append(S.pball((sx * (w / 2 + 35), pole_y, -9.0), 3.2, n=10))
        room.add(gc, place(merge(*ms), c, R), 'metal')
        ms = []
        Lc = pole_y + v - 6.0                             # to just above the floor
        for sx in (-1, 1):
            for k in range(6):                            # soft vertical folds: overlapping rounded columns
                x = sx * (w / 2 - 4 + k * 6.6); zz = -9.0 - 2.4 * (k % 2)
                ms.append(S.prbox((x, pole_y - Lc / 2 - 1.5, zz), (8.6, Lc, 5.6), corner=2.6, edge=2.4, axis=1, label=0))
        room.add(gc, place(merge(*ms), c, R), 'curtain'); room.after[gc] = g

def outside(room, axis, at, inward, seed=3, g='outside'):
    """rooftops seen through a window (far behind the wall)"""
    rg = np.random.default_rng(seed); ms, gs = [], []
    u = -900.0
    while u < 900.0:
        wb = rg.uniform(140, 260); hb = rg.uniform(200, 340); off = -inward * rg.uniform(650, 800)
        c, R = _on_wall(axis, at, inward, u + wb / 2, hb / 2 - 50)
        c = c + (np.array([0, 0, off]) if axis == 'z' else np.array([off, 0, 0]))
        ms.append(place(S.prbox((0, 0, 0), (wb, hb, 100), corner=1.0, edge=1.0, axis=2), c, R))
        for k in range(int(hb / 90)):
            for j in range(int(wb / 70)):
                gs.append(place(S.pslab((-wb / 2 + 35 + j * 70, -hb / 2 + 60 + k * 90, -52), (30, 42, 2), corner=2, edge=0.5), c, R))
        u += wb + rg.uniform(20, 80)
    room.add(g, merge(*ms), 'outside'); room.add(g, merge(*gs), 'glass')

def door(room, g, axis, at, inward, u, w=90.0, h=205.0, knob_side=1.0):
    """a panelled door in its casing (on the wall; the leaf has rounded panel mouldings, a round knob on a rose,
    hinges)"""
    c, R = _on_wall(axis, at, inward, u, 0.0)
    ms = [S.prbox((0, h / 2, -2.0), (w, h, 4.4), corner=0.8, edge=0.7, axis=2, label=0)]
    room.add(g, place(merge(*ms), c, R), 'door')
    ms = []
    for (py, ph) in ((0.72, 0.40), (0.26, 0.30)):
        ms.append(S.pframe((0, h * py, -4.2), w * 0.66, h * ph, border=4.5, depth=1.4, labels=(0, 0, 0), mat=0.0, corner=0.9, glass=False))
    for (ox, oy, sx, sy) in ((-w / 2 - 4.5, h / 2 + 2.2, 9.0, h + 4.5), (w / 2 + 4.5, h / 2 + 2.2, 9.0, h + 4.5), (0, h + 4.5, w + 18, 9.0)):
        ms.append(S.prbox((ox, oy, -2.6), (sx, sy, 5.2), corner=1.4, edge=1.2, axis=2, label=0))
    room.add(g, place(merge(*ms), c, R), 'frame')
    kx = knob_side * (w / 2 - 8.5); ms = []
    ms.append(place(S.pcyl((0, 0, 0), 3.2, 1.0, label=0, n=14), (kx, 100.0, -4.2), rot(-math.pi / 2, 0, 0)))
    ms.append(S.ptube([(kx, 100.0, -5.0), (kx, 100.0, -8.5)], 1.1, n=8)); ms.append(S.pball((kx, 100.0, -10.0), (3.0, 3.0, 2.4), n=12))
    for hy in (26.0, h - 26.0): ms.append(S.prbox((-knob_side * (w / 2 - 0.6), hy, -4.6), (1.6, 9.0, 1.0), corner=0.4, edge=0.3, axis=2, label=0))
    room.add(g, place(merge(*ms), c, R), 'metal')

def socket(room, g, axis, at, inward, u, v=30.0, switch=False):
    c, R = _on_wall(axis, at, inward, u, v)
    room.add(g, place(S.pslab((0, 0, -0.5), (8.6, 8.6 if not switch else 12.0, 1.0), corner=1.2, edge=0.4, label=0), c, R), 'frame')
    if switch: room.add(g, place(S.pslab((0, 0.6, -1.2), (2.6, 4.6, 0.8), corner=0.6, edge=0.3, label=0), c, R), 'frame')
    else:
        for dx in (-1.9, 1.9): room.add(g, place(S.pslab((dx, 0, -1.02), (0.9, 2.0, 0.1), corner=0.3, edge=0.04, label=0), c, R), 'dark')

# ====================================================================== furniture (all rounded, full)
def legs(pts, r0, r1, h, cls_label=OB.WOODD, y0=0.0):
    return merge(*[S.plathe2([(0, 0), (r1 * 0.8, 0), (r1, 0.4), (r0, h - 0.3), (r0 * 0.6, h)], (x, y0, z), label=cls_label, n=12) for (x, z) in pts])

def sofa(seats=3, w=210.0):
    """a three-seat sofa (local: the sitter faces -z; origin on the floor under its middle): legs, a base, seat cushions
    with piping seams, padded arms, a back with back cushions, two loose cushions. Returns {part: mesh}: base, back,
    armL, armR, cushions - separate so a person can sit IN it (the back in front of them from behind)."""
    D = 90.0; arm = 20.0; sw = (w - 2 * arm) / seats; F = OB.FABRIC
    P = {}
    base = [S.prbox((0, 17.5, 2.0), (w - 4, 15.0, D - 6), corner=5.0, edge=3.0, axis=1, label=F)]
    base.append(legs([(sx * (w / 2 - 9), sz) for sx in (-1, 1) for sz in (-D / 2 + 10, D / 2 - 9)], 2.6, 1.7, 10.2))
    for k in range(seats):                               # seat cushions: fat, soft-edged, a touch crowned
        x = -w / 2 + arm + sw * (k + 0.5)
        base.append(S.prbox((x, 36.0, -6.0), (sw - 0.8, 18.0, D - 30), corner=6.5, edge=5.5, axis=1, label=OB.SOFT))
    P['base'] = merge(*base)
    back = [S.prbox((0, 52.0, D / 2 - 9.0), (w - 2 * arm + 4, 62.0, 16.0), corner=7.0, edge=6.0, axis=0, label=F)]
    for k in range(seats):
        x = -w / 2 + arm + sw * (k + 0.5)
        back.append(S.prbox((x, 66.0, D / 2 - 23.5), (sw - 1.2, 44.0, 17.0), corner=7.5, edge=7.0, axis=2, R=rot(0.20, 0, 0), label=OB.SOFT))
    P['back'] = merge(*back)
    for nm, sx in (('armL', -1), ('armR', 1)):           # L = the sitter's left... named by where it is seen from the FRONT (-x = armL)
        a = [S.prbox((sx * (w / 2 - arm / 2), 38.0, 0.0), (arm, 50.0, D - 2), corner=8.0, edge=7.0, axis=2, label=F)]
        P[nm] = merge(*a)
    cu = [S.prbox((-w / 2 + arm + 24, 60.0, D / 2 - 40.0), (42.0, 42.0, 13.0), corner=9.0, edge=6.0, axis=2, R=rot(0.34, -0.3, 0.12), label=OB.LIGHT),
          S.prbox((w / 2 - arm - 22, 59.0, D / 2 - 40.0), (40.0, 40.0, 13.0), corner=9.0, edge=6.0, axis=2, R=rot(0.36, 0.34, -0.10), label=OB.MID)]
    P['cushions'] = merge(*cu)
    return P

def tv_unit(w=160.0, h=52.0, d=42.0):
    """a low TV unit (front faces -z, origin on the floor under its middle, back against the wall at z = +d/2):
    a rounded carcass on short legs, two doors with rounded panels and bar handles, an open niche with a set-top box"""
    ms = [S.prbox((0, 8 + (h - 8) / 2, 0), (w, h - 8, d), corner=2.2, edge=2.0, axis=1, label=OB.WOODD)]
    ms.append(legs([(sx * (w / 2 - 10), sz) for sx in (-1, 1) for sz in (-d / 2 + 7, d / 2 - 7)], 2.2, 1.5, 8.2))
    dw = w * 0.31
    for sx in (-1, 1):
        ms.append(S.prbox((sx * (w / 2 - dw / 2 - 3.5), 8 + (h - 8) / 2, -d / 2 - 0.7), (dw, h - 15, 1.6), corner=1.6, edge=0.7, axis=2, label=OB.WOOD))
        ms.append(S.ptube([(sx * (w / 2 - dw - 0.5 + 4.0), 8 + (h - 8) / 2 - 7, -d / 2 - 2.6), (sx * (w / 2 - dw - 0.5 + 4.0), 8 + (h - 8) / 2 + 7, -d / 2 - 2.6)], 0.7, label=OB.METAL, n=8))
    nw = w - 2 * dw - 12
    ms.append(S.prbox((0, 8 + (h - 8) / 2, -d / 2 + 1.2), (nw, h - 16, 2.0), corner=1.5, edge=0.6, axis=2, label=OB.BEZEL))            # the open niche (dark inside)
    ms.append(S.prbox((0, 8 + (h - 8) / 2, -d / 2 + 0.6), (nw + 1.0, 1.4, 2.6), corner=0.5, edge=0.5, axis=2, label=OB.WOODD))           # its shelf
    ms.append(S.prbox((0, 8 + (h - 8) / 2 - 6.5, -d / 2 - 0.4), (nw * 0.62, 5.2, 3.0), corner=1.2, edge=0.9, axis=2, label=OB.DARK))     # set-top box
    return merge(*ms)

def coffee_table(w=110.0, d=58.0, h=42.0):
    """a coffee table with a rounded top (big corner radius), a lower shelf and four turned legs"""
    ms = [S.prbox((0, h - 2.0, 0), (w, 4.0, d), corner=10.0, edge=1.6, axis=1, label=OB.WOOD)]
    ms.append(S.prbox((0, 14.0, 0), (w - 18, 2.4, d - 16), corner=7.0, edge=1.0, axis=1, label=OB.WOOD))
    ms.append(legs([(sx * (w / 2 - 9), sz * (d / 2 - 8)) for sx in (-1, 1) for sz in (-1, 1)], 2.6, 1.8, h - 3.8))
    return merge(*ms)

def round_table(r=24.0, h=56.0):
    ms = [S.pcyl((0, h - 2.6, 0), r, 2.6, edge=1.1, label=OB.WOOD, n=30), S.plathe2([(0, 0), (r * 0.62, 0), (r * 0.66, 1.2), (r * 0.5, 2.6), (3.2, 4.4), (2.6, h * 0.5), (3.4, h - 4.0), (7.0, h - 2.6), (0, h - 2.6)], label=OB.WOODD, n=20)]
    return merge(*ms)

def table_lamp(h=44.0):
    """a table lamp: a turned base, a neck, a fabric drum shade (open top)"""
    base = S.plathe2([(0, 0), (7.5, 0), (8.0, 0.8), (7.0, 2.2), (3.2, 4.0), (5.8, 11.0), (6.6, 16.0), (4.0, 22.0), (1.4, 24.0), (1.2, h - 18), (0, h - 18)], label=OB.LIGHT, n=20)
    shade = S.plathe2([(11.5, h - 20.0), (11.9, h - 19.6), (15.0, h - 1.0), (14.6, h - 0.4), (14.2, h - 1.0), (11.2, h - 19.6)], label=0, n=26)
    return base, shade

def floor_lamp(h=158.0):
    base = merge(S.pcyl((0, 0, 0), 15.0, 2.4, edge=1.0, label=OB.METAL, n=24), S.ptube([(0, 2.0, 0), (0, h - 30, 0)], 1.1, label=OB.METAL, n=8))
    shade = S.plathe2([(13.0, h - 34.0), (13.5, h - 33.5), (20.0, h - 1.0), (19.5, h - 0.4), (19.0, h - 1.0), (12.6, h - 33.5)], label=0, n=26)
    return base, shade

def plant(room, g, x, z, s=1.0, y0=0.0, seed=11):
    """a snake plant in a tapered pot with a rolled rim"""
    pr = [(0, 0), (12.5 * s, 0), (13.5 * s, 1.0 * s), (17.5 * s, 30.0 * s), (19.0 * s, 31.0 * s), (19.2 * s, 33.5 * s), (17.8 * s, 34.2 * s), (16.5 * s, 33.0 * s), (16.0 * s, 31.0 * s), (0, 31.0 * s)]
    room.add(g, S.plathe2(pr, (x, y0, z), label=0, n=24), 'pot')
    m = SP.Mesh(); SP.snake_plant(m, x / 100.0, z / 100.0, s, seed=seed, zb=y0 / 100.0 - 0.02 * s)
    V, N, T, C = m.arrays(); room.add(g, (V, N, T, np.zeros(len(T), int)), 'leaves')

def rug(w=250.0, d=170.0):
    return merge(S.prbox((0, 0.6, 0), (w, 1.2, d), corner=7.0, edge=0.5, axis=1, label=0)), merge(S.prbox((0, 1.25, 0), (w - 26, 0.2, d - 26), corner=4.0, edge=0.08, axis=1, label=0))

def wall_clock(room, g, axis, at, inward, u, v, r=17.0, hour=10.0, minute=10.0):
    """a round wall clock: a rounded rim, a white face, hour marks, two hands"""
    c, R = _on_wall(axis, at, inward, u, v)
    rim = place(S.plathe2([(0, 0), (r, 0), (r + 0.4, 0.8), (r + 0.3, 3.2), (r - 1.2, 4.0), (r - 2.0, 3.0), (r - 2.2, 2.2), (0, 2.2)], label=0, n=40), (0, 0, 0), rot(-math.pi / 2, 0, 0))
    V, N, T, I = rim
    lab = np.where(np.linalg.norm(V[T].mean(1)[:, :2], axis=1) < r - 2.1, 1, 0)
    room.add(g, place((V, N, T[lab == 0], I[lab == 0]), c, R), 'frame'); room.add(g, place((V, N, T[lab == 1], I[lab == 1]), c, R), 'canvas')
    ms = []
    for k in range(12):
        a = k * math.pi / 6; ms.append(S.pslab(((r - 4.4) * math.sin(a), (r - 4.4) * math.cos(a), -2.5), (0.9, 2.6 if k % 3 == 0 else 1.5, 0.3), corner=0.3, edge=0.1, R=rot(0, 0, -a)))
    for (ang, L, wd) in (((hour % 12 + minute / 60.0) * math.pi / 6, r * 0.5, 1.3), (minute * math.pi / 30, r * 0.76, 0.9)):
        ms.append(S.pslab((L / 2 * math.sin(ang), L / 2 * math.cos(ang), -2.9), (wd, L, 0.3), corner=0.4, edge=0.1, R=rot(0, 0, -ang)))
    ms.append(place(S.pcyl((0, 0, 0), 1.1, 0.6, label=0, n=10), (0, 0, -2.6), rot(-math.pi / 2, 0, 0)))
    room.add(g, place(merge(*ms), c, R), 'dark')
    room.anchors[g + '_clock'] = c

def shelf_wall(room, g, axis, at, inward, u, v, w=110.0, seed=3, photo=True):
    """a wall shelf on two brackets with a row of books and a framed photo standing on it"""
    c, R = _on_wall(axis, at, inward, u, v)
    ms = [S.prbox((0, 0, -11.0), (w, 3.0, 22.0), corner=1.4, edge=1.2, axis=1, label=OB.WOODD)]
    for sx in (-1, 1):
        ms.append(S.prbox((sx * (w / 2 - 12), -5.5, -1.2), (2.0, 11.0, 2.4), corner=0.6, edge=0.5, axis=0, label=OB.METAL))
        ms.append(S.prbox((sx * (w / 2 - 12), -1.6, -9.0), (2.0, 1.6, 17.0), corner=0.5, edge=0.4, axis=0, label=OB.METAL))
    room.add(g, place(merge(*ms), c, R))
    bk, L = OB.books_row(7, seed=seed, depth=15.0)
    room.add(g, place(bk.mesh0, c + R @ np.array([-w / 2 + 6, 1.5, -10.0]), R))
    if photo:
        ph = OB.picture(22.0, 17.0, 'people', stand=True)
        room.put(g, ph.at(c + R @ np.array([w / 2 - 20, 1.5, -15.0]), R @ Ry(-8)))

def ceiling_light(room, g, x, z):
    h = room.h
    room.add(g, merge(S.pcyl((x, h - 3.0, z), 7.0, 3.0, edge=1.0, n=18), S.ptube([(x, h - 3, z), (x, h - 24, z)], 0.5, n=6)), 'metal')
    room.add(g, S.plathe2([(4.5, h - 24.0), (5.2, h - 24.4), (18.0, h - 40.0), (17.4, h - 40.6), (16.8, h - 40.0), (4.4, h - 25.0)], label=0, n=26), 'shade')

def desk(w=160.0, d=80.0, h=75.0, drawers=1.0):
    """an office desk (the sitter is on the +z side; the front panel faces -z; origin on the floor under its middle):
    a rounded top, slab legs / a drawer pedestal on one side (three drawers with bar handles, facing the sitter), a
    modesty panel, a cable grommet"""
    ms = [S.prbox((0, h - 2.0, 0), (w, 4.0, d), corner=4.0, edge=1.6, axis=1, label=OB.WOOD)]
    px = drawers * (w / 2 - 24.0)
    ms.append(S.prbox((px, (h - 4.0) / 2 + 1.0, 4.0), (40.0, h - 6.0, d - 14), corner=1.8, edge=1.6, axis=1, label=OB.WOODD))                 # pedestal
    for k in range(3):
        y = 12.0 + k * 20.5
        ms.append(S.prbox((px, y + 9.0, d / 2 - 2.6), (36.0, 18.6, 1.6), corner=1.5, edge=0.7, axis=2, label=OB.WOOD))                        # drawer fronts (sitter's side)
        ms.append(S.ptube([(px - 7, y + 12.0, d / 2 - 0.8), (px + 7, y + 12.0, d / 2 - 0.8)], 0.7, label=OB.METAL, n=8))
    ms.append(S.prbox((-drawers * (w / 2 - 4.0), (h - 4.0) / 2, 0), (3.6, h - 4.0, d - 8), corner=1.4, edge=1.2, axis=0, label=OB.WOODD))     # slab leg
    ms.append(S.prbox((-drawers * 22.0, h - 22.0, -d / 2 + 5.0), (w - 52.0, 32.0, 2.0), corner=1.6, edge=0.8, axis=2, label=OB.WOODD))         # modesty panel
    ms.append(S.pcyl((-drawers * (w / 2 - 20), h - 0.1, d / 2 - 12), 3.0, 0.4, edge=0.15, label=OB.DARK, n=14))
    return merge(*ms)

def office_chair(seat_h=47.0):
    """a real office chair (the sitter faces -z; origin on the floor under the column): a five-star base on castors,
    a gas column, a padded seat, padded armrests on supports, a high curved back with a lumbar bulge.
    Returns {'base': ..., 'back': ...} so a person can sit in it."""
    b = []
    for k in range(5):
        a = k * 2 * math.pi / 5 + 0.3; dx, dz = math.sin(a), math.cos(a)
        b.append(S.ptube([(0, 9.0, 0), (dx * 14, 7.6, dz * 14), (dx * 29, 6.0, dz * 29)], [2.6, 2.2, 1.6], label=OB.METAL, n=8))
        b.append(place(S.pcyl((0, 0, 0), 2.7, 2.4, edge=0.8, label=OB.DARK, n=12), (dx * 29 - 1.2, 2.7, dz * 29), rot(0, 0, math.pi / 2)))      # castor
        b.append(S.ptube([(dx * 29, 6.0, dz * 29), (dx * 29, 3.4, dz * 29)], 0.9, label=OB.METAL, n=6))
    b.append(S.plathe2([(0, 7.0), (3.6, 7.0), (3.8, 9.5), (2.4, 11.0), (2.2, seat_h - 16), (3.0, seat_h - 14), (3.0, seat_h - 9), (0, seat_h - 9)], label=OB.METAL, n=14))
    b.append(S.prbox((0, seat_h - 7.5, 0), (30, 3.5, 30), corner=5, edge=1.5, axis=1, label=OB.DARK))                                         # mechanism plate
    b.append(S.prbox((0, seat_h - 3.0, -1.0), (50, 8.0, 48), corner=9.0, edge=3.6, axis=1, label=OB.FABRIC))                                  # seat pad
    for sx in (-1, 1):
        b.append(S.ptube([(sx * 22, seat_h - 6, 6), (sx * 28, seat_h - 4, 6), (sx * 29, seat_h + 17, 2)], 1.5, label=OB.METAL, n=8))
        b.append(S.prbox((sx * 29, seat_h + 19.0, -3.0), (7.5, 3.4, 27), corner=3.0, edge=1.5, axis=1, label=OB.DARK))                           # arm pad
    back = [S.ptube([(0, seat_h - 6, 20), (0, seat_h + 2, 27), (0, seat_h + 30, 27.5)], [2.2, 2.0, 1.8], label=OB.METAL, n=8)]
    # the back: a tall rounded pad, curved to hug the spine (bent about the vertical axis) and leaning back a little
    V, N, T, I = S.prbox((0, 0, 0), (47, 66, 6.5), corner=11.0, edge=3.0, axis=2, label=OB.FABRIC, n=6, m=3)
    Vb = V.copy(); bend = (V[:, 0] / 23.5) ** 2 * 5.0 - 2.2 * np.exp(-((V[:, 1] + 16) / 13.0) ** 2); Vb[:, 2] = V[:, 2] - bend
    back.append(place((Vb, N, T, I), (0, seat_h + 39.0, 24.5), rot(0.10, 0, 0)))
    return dict(base=merge(*b), back=merge(*back))

def bookcase(w=90.0, h=190.0, d=32.0, seed=0, folders=True):
    """a bookcase (front faces -z, back at z = +d/2): rounded carcass, five shelves, rows of books and lever-arch
    folders with finger holes, a storage box"""
    ms = [S.prbox((sx * (w / 2 - 1.3), h / 2, 0), (2.6, h, d), corner=1.0, edge=0.9, axis=0, label=OB.WOODD) for sx in (-1, 1)]
    ms.append(S.prbox((0, h / 2, d / 2 - 0.8), (w - 2, h - 2, 1.4), corner=1.0, edge=0.5, axis=2, label=OB.WOODD))
    ms.append(S.prbox((0, h - 1.3, 0), (w, 2.6, d), corner=1.0, edge=0.9, axis=1, label=OB.WOODD)); ms.append(S.prbox((0, 4.0, 0), (w, 8.0, d - 2), corner=1.0, edge=0.9, axis=1, label=OB.WOODD))
    rg = np.random.default_rng(seed); n = 5
    for k in range(n):
        y = 8.0 + k * (h - 10.6) / n
        if k: ms.append(S.prbox((0, y - 1.1, 0), (w - 5, 2.2, d - 2), corner=0.8, edge=0.7, axis=1, label=OB.WOODD))
        x = -w / 2 + 4.0
        if folders and k in (1, 3):
            while x < w / 2 - 12:
                fw = 7.2; ms.append(S.prbox((x + fw / 2, y + 16.0, -d / 2 + 15.0), (fw - 0.5, 32.0, 28.0), corner=1.0, edge=0.8, axis=1, label=OB.MID if int(x) % 3 else OB.SOFT))
                ms.append(place(S.pcyl((0, 0, 0), 1.3, 0.3, label=OB.BEZEL, n=10), (x + fw / 2, y + 7.0, -d / 2 + 0.9), rot(-math.pi / 2, 0, 0)))
                ms.append(S.pslab((x + fw / 2, y + 22.0, -d / 2 + 0.92), (4.2, 9.0, 0.12), corner=0.7, edge=0.04, label=OB.PAPER)); x += fw
        elif k == 0:
            ms.append(S.prbox((-w / 4, y + 11.0, -d / 2 + 15.0), (w * 0.38, 22.0, 26.0), corner=1.8, edge=1.5, axis=1, label=OB.SOFT)); ms.append(S.prbox((w / 4, y + 9.0, -d / 2 + 15.0), (w * 0.34, 18.0, 26.0), corner=1.8, edge=1.5, axis=1, label=OB.LIGHT))
        else:
            bk, L = OB.books_row(int(rg.integers(9, 13)), seed=seed * 7 + k, depth=22.0, lean_last=bool(k % 2))
            V, N, T, I = bk.mesh0; sc = min(1.0, (w - 9) / L)
            ms.append(place((V * np.array([sc, 1.0, 1.0]), N, T, I), (x, y, -d / 2 + 14.0)))
    return merge(*ms)

def filing_cabinet(w=46.0, h=102.0, d=60.0):
    ms = [S.prbox((0, h / 2, 0), (w, h, d), corner=1.6, edge=1.4, axis=1, label=OB.METAL)]
    for k in range(3):
        y = 4.0 + k * (h - 6) / 3
        ms.append(S.prbox((0, y + (h - 6) / 6, -d / 2 - 0.5), (w - 4, (h - 6) / 3 - 2.4, 1.4), corner=1.4, edge=0.6, axis=2, label=OB.SOFT))
        ms.append(S.ptube([(-7, y + (h - 6) / 3 - 9, -d / 2 - 2.2), (7, y + (h - 6) / 3 - 9, -d / 2 - 2.2)], 0.7, label=OB.METAL, n=8))
        ms.append(S.pslab((0, y + (h - 6) / 3 - 16.5, -d / 2 - 1.3), (9.0, 4.0, 0.2), corner=0.6, edge=0.06, label=OB.PAPER))
    return merge(*ms)

def bin_(r=13.0, h=30.0):
    return S.plathe2([(0, 0), (r * 0.82, 0), (r * 0.86, 0.8), (r, h - 0.6), (r - 0.4, h), (r - 0.9, h - 0.6), (r * 0.82, 1.2), (0, 1.2)], label=OB.METAL, n=22)

def pen_pot():
    ms = [S.plathe2([(0, 0), (3.6, 0), (3.9, 0.5), (3.9, 9.4), (3.6, 9.8), (3.3, 9.4), (3.3, 0.8), (0, 0.8)], label=OB.DARK, n=16)]
    for k, (dx, dz, tl) in enumerate(((-1.2, 0.4, 0.18), (0.9, -0.8, -0.14), (0.2, 1.3, 0.05), (1.6, 0.8, 0.22))):
        ms.append(S.ptube([(dx, 1.0, dz), (dx + tl * 14, 14.5 + k, dz + tl * 4)], 0.36, label=OB.LIGHT if k % 2 else OB.MID, n=6))
    return merge(*ms)

def desk_lamp():
    """an anglepoise desk lamp in one piece: weighted base, two arms with a joint, a cone shade"""
    ms = [S.pcyl((0, 0, 0), 8.0, 2.2, edge=0.9, label=OB.METAL, n=20)]
    j0, j1, j2 = np.array([0, 2.2, 0]), np.array([-7.0, 26.0, 0]), np.array([13.0, 42.0, 0])
    ms.append(S.ptube([j0, j1], 0.8, label=OB.METAL, n=8)); ms.append(S.ptube([j1, j2], 0.8, label=OB.METAL, n=8))
    ms.append(S.pball(j1, 1.5, label=OB.METAL, n=8)); ms.append(S.pball(j2, 1.4, label=OB.METAL, n=8))
    sh = S.plathe2([(2.4, 0), (2.9, 0.3), (8.5, 10.5), (8.1, 10.9), (7.7, 10.5), (2.2, 0.7)], label=OB.LIGHT, n=20)
    ms.append(place(sh, j2 + np.array([1.0, -1.0, 0]), rot(0, 0, math.pi + 0.75)))
    return merge(*ms)

# ====================================================================== the living room (v12)
def living(tv_on=True, lamp_on=True):
    """5.5 m wide x 4.5 m deep x 2.7 m high. The TV (55") stands on a low unit against the back wall, facing the
    camera; the three-seat sofa is in the foreground with its back to the camera, turned 18 deg and set left of
    centre so the TV is clear; coffee table between them on a rug; side table with a lamp; floor plant; curtained
    window on the left wall; a shelf with books and a framed photo, a picture and a round clock on the back wall;
    a door on the right wall; a sideboard, pictures and a floor lamp on the front wall (seen in Setup B)."""
    R = Room('living', 550.0, 450.0, 270.0); w2, d2 = 275.0, 225.0
    shell(R)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1, openings=[(-35.0, 115.0, 90.0, 220.0)]); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    trim(R, 'wall', 'z', d2, -w2, w2, -1); trim(R, 'wall_f', 'z', -d2, -w2, w2, 1); trim(R, 'wall_l', 'x', -w2, -d2, d2, 1); trim(R, 'wall_r', 'x', w2, -d2, d2, -1, gaps=[(-175.0, -67.0)])
    window(R, 'window', 'x', -w2, 1, 40.0, 155.0, w=150.0, h=130.0, curtains=True); outside(R, 'x', -w2, 1)
    door(R, 'door', 'x', w2, -1, -121.0, knob_side=1.0)
    socket(R, 'b_decor', 'z', d2, -1, -120.0); socket(R, 'b_decor', 'z', d2, -1, 120.0); socket(R, 'door', 'x', w2, -1, -55.0, 120.0, switch=True)
    ceiling_light(R, 'lights', -30.0, 40.0)
    # --- the TV wall
    R.add('tvunit', place(tv_unit(), (0, 0, d2 - 21.0)))
    tv = OB.tv(on=tv_on, stand='feet').at((0, 52.0, d2 - 21.0))
    R.put('tv', tv, screen='tv'); R.anchors['tv_screen'] = tv.quad('screen'); R.anchors['tv'] = tv.pt('centre')
    R.add('tvunit', S.prbox((-71.0, 52.0 + 10.0, d2 - 22.0), (11.0, 20.0, 12.0), corner=2.0, edge=1.6, axis=1, label=OB.DARK))           # a small speaker
    plant(R, 'tvunit', 70.0, d2 - 22.0, s=0.34, y0=52.0, seed=5)
    pic = OB.picture(64.0, 48.0, 'mountain')
    c, Rw = _on_wall('z', d2, -1, -172.0, 150.0); R.put('b_picture', pic.at(c, Rw))
    shelf_wall(R, 'b_shelf', 'z', d2, -1, 178.0, 136.0, w=112.0, seed=4)
    wall_clock(R, 'b_clock', 'z', d2, -1, 178.0, 214.0, r=17.0)
    plant(R, 'plant', 226.0, 178.0, s=1.25, seed=11)
    # --- the sofa: back to the camera, turned 18 deg towards the TV, left of centre
    sp = np.array([-62.0, 0.0, -58.0]); Rs = Ry(198.0)
    for nm, m in sofa().items(): R.add('sofa_' + nm, place(m, sp, Rs))
    sw = (210.0 - 40.0) / 3
    for k in range(3):
        loc = np.array([-105.0 + 20.0 + sw * (k + 0.5), 45.0, 6.0])
        R.seats['sofa%d' % k] = dict(p=(sp + Rs @ loc).tolist(), dir=(Rs @ np.array([0, 0, -1.0])).tolist(), y=45.0, on=['sofa_base'], back=['sofa_back', 'sofa_cushions'])
    R.anchors['sofa'] = sp
    f = Rs @ np.array([0, 0, -1.0]); side = Rs @ np.array([1.0, 0, 0])
    Rt = Ry(18.0); tc = sp + f * 102.0
    R.add('rug', place(rug(262.0, 184.0)[0], sp + f * 92.0, Rt), 'rug'); R.add('rug', place(rug(262.0, 184.0)[1], sp + f * 92.0, Rt), 'cushion')
    R.add('table', place(coffee_table(), tc, Rt))
    R.put('table', OB.mug().at(tc + Rt @ np.array([-34.0, 42.0, -8.0]), Rt @ Ry(40)))
    R.put('table', OB.remote().at(tc + Rt @ np.array([6.0, 42.0, 8.0]), Rt @ Ry(-28)))      # v12.1: mid-table, not on its far edge
    R.put('table', OB.book(21.0, 28.0, 2.2, cover=OB.SOFT).at(tc + Rt @ np.array([33.0, 43.1, 6.0]), Rt @ rot(-math.pi / 2, 0.25, 0)))
    R.put('table', OB.book(17.0, 24.0, 1.8, cover=OB.MID).at(tc + Rt @ np.array([32.0, 45.2, 5.0]), Rt @ rot(-math.pi / 2, -0.15, 0)))
    R.anchors['table'] = tc + np.array([0, 42.0, 0])
    st = sp + side * 137.0 + f * 4.0                      # the side table at the sofa's end (camera-left)
    R.add('sidetable', place(round_table(), st)); lb, ls = table_lamp()
    R.add('lamp', place(lb, st + np.array([0, 56.0, 0]))); R.add('lamp', place(ls, st + np.array([0, 56.0, 0])), 'shade')
    R.anchors['lamp'] = st + np.array([0, 90.0, 0])
    # --- the front wall (behind the sofa; seen from the TV side in Setup B)
    R.add('f_sideboard', place(tv_unit(150.0, 80.0, 40.0), (-70.0, 0, -d2 + 20.0), Ry(180)))
    for k, (u, art) in enumerate(((-112.0, 'sun'), (-30.0, 'tree'))):
        c, Rw = _on_wall('z', -d2, 1, u, 158.0); R.put('f_pictures', OB.picture(50.0, 62.0, art).at(c, Rw))
    R.put('f_sideboard', OB.picture(24.0, 18.0, 'people', stand=True).at((-110.0, 80.0, -d2 + 22.0), Ry(180 + 12)))
    fb, fs = floor_lamp(); R.add('f_lamp', place(fb, (150.0, 0, -d2 + 34.0))); R.add('f_lamp', place(fs, (150.0, 0, -d2 + 34.0)), 'shade')
    plant(R, 'f_plant', -228.0, -d2 + 40.0, s=1.1, seed=23)
    wall_clock(R, 'f_clock', 'z', -d2, 1, 150.0, 205.0, r=15.0, hour=8.0, minute=20.0)
    # --- camera setups (docs/realism.md section 3)
    R.setups = {
        'A': dict(note='watching: behind and right of the sofa, looking at the TV', target=[-28.0, 96.0, 70.0], yaw=15.0, pitch=7.0, dist=640.0, f=2400.0,
                  skip=['wall_f', 'f_*'], sun=[0.35, 1.0, -0.6]),
        'B': dict(note='reverse: from the TV side, the sofa front', target=[-58.0, 80.0, -50.0], yaw=188.0, pitch=6.0, dist=560.0, f=2400.0,
                  skip=['wall', 'b_*', 'tv', 'tvunit', 'plant'], sun=[-0.3, 1.0, 0.6]),
        'cut': dict(note='cut-in: the TV screen', target=[0.0, 93.0, d2 - 21.0], yaw=0.0, pitch=0.0, dist=240.0, f=2500.0,
                    skip=['wall_f', 'f_*', 'sofa_*', 'table', 'rug', 'sidetable', 'lamp', 'lights'], sun=[0.35, 1.0, -0.6]),
    }
    return R

# ====================================================================== the office (v12)
def office(monitor_on=True, phone=True, mug=True):
    """5 m wide x 4 m deep x 2.7 m high. The desk runs across the frame; the person sits behind it facing the camera
    in a real office chair; the monitor stands on the desk angled 25 deg towards them (the camera sees its back and
    one edge); keyboard, mouse on a pad, desk lamp, mug, phone, papers, pen pot (phone=False / mug=False leave
    those two out so a shot can bring its own to pick up or put down). Behind: a bookcase with folders and
    books, a framed picture, a plant, a window with blinds. Front wall (Setup B): a door, a cork board, a cabinet."""
    R = Room('office', 500.0, 400.0, 270.0); w2, d2 = 250.0, 200.0
    shell(R)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1, openings=[(85.0, 215.0, 95.0, 215.0)]); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    trim(R, 'wall', 'z', d2, -w2, w2, -1); trim(R, 'wall_f', 'z', -d2, -w2, w2, 1, gaps=[(-194.0, -86.0)]); trim(R, 'wall_l', 'x', -w2, -d2, d2, 1); trim(R, 'wall_r', 'x', w2, -d2, d2, -1)
    window(R, 'b_window', 'z', d2, -1, 150.0, 155.0, w=130.0, h=120.0, curtains=False, blinds=True); outside(R, 'z', d2, -1, seed=8)
    R.add('b_bookcase', place(bookcase(seed=2), (-165.0, 0, d2 - 16.0)))
    c, Rw = _on_wall('z', d2, -1, -42.0, 172.0); R.put('b_picture', OB.picture(58.0, 44.0, 'sun').at(c, Rw))
    plant(R, 'b_plant', 232.0, d2 - 26.0, s=1.15, seed=17)
    socket(R, 'b_decor', 'z', d2, -1, -95.0); ceiling_light(R, 'lights', 0.0, 20.0)
    wall_clock(R, 'r_clock', 'x', w2, -1, 20.0, 205.0, r=16.0, hour=9.0, minute=42.0)
    R.add('l_cabinet', place(filing_cabinet(), (-w2 + 31.0, 0, 110.0), Ry(-90)))
    c, Rw = _on_wall('x', -w2, 1, -20.0, 160.0); R.put('l_picture', OB.picture(46.0, 58.0, 'tree').at(c, Rw))
    # --- the desk and what is on it
    R.add('desk', desk()); top = 75.0
    mR = Ry(155.0); mon = OB.monitor(on=monitor_on).at((38.0, top, -16.0), mR)
    R.put('monitor', mon, screen='monitor'); R.anchors['monitor_screen'] = mon.quad('screen'); R.anchors['monitor'] = mon.pt('centre')
    R.anchors['monitor_normal'] = mR @ np.array([0, 0, -1.0])
    kR = Ry(180.0 - 14.0); kb = OB.keyboard().at((16.0, top, 14.0), kR); R.put('deskthings', kb); R.anchors['keyboard'] = kb.pt('home')
    R.add('deskthings', OB.mousepad().at((-26.0, top, 15.0), Ry(180)).mesh); ms = OB.mouse().at((-25.0, top + 0.3, 15.0), Ry(180.0 + 8)); R.put('deskthings', ms); R.anchors['mouse'] = ms.pt('top')
    R.add('desklamp', place(desk_lamp(), (-64.0, top, -14.0), Ry(-25)))
    if mug: R.put('deskthings', OB.mug().at((-46.0, top, 4.0), Ry(200)))             # v12.1: mid-depth on the clear stretch between the lamp's base and the mousepad, nothing behind it (at the far edge it read as perched behind the desk)
    R.anchors['mug'] = np.array([-46.0, top, 20.0])
    ph = OB.phone(on=False).at((-8.0, top + 0.61, -22.0), Ry(14) @ rot(math.pi / 2, 0, 0)); R.anchors['phone'] = ph.c
    if phone: R.put('deskthings', ph)          # phone=False / mug=False: the shot brings its own (to pick up, to put down)
    for k in range(3): R.put('deskthings', OB.paper(top=0.0, bow=0.0, lines=12, thick=0.12).at((60.0 + 0.8 * k, top + 0.1 + 0.14 * k, 14.0 - 0.6 * k), Ry(180 + 6 - 5 * k) @ rot(math.pi / 2, 0, 0)))
    R.add('deskthings', place(pen_pot(), (66.0, top, -20.0)))
    R.anchors['desk_top'] = np.array([0, top, 0])
    # --- the chair (the sitter faces the camera)
    cp = np.array([-8.0, 0.0, 64.0]); Rc = Ry(-5.0)          # pulled in: the sitter can reach the keyboard, the mouse and the mug
    for nm, m in office_chair().items(): R.add('chair_' + nm, place(m, cp, Rc))
    R.seats['chair'] = dict(p=(cp + Rc @ np.array([0, 51.0, 3.0])).tolist(), dir=(Rc @ np.array([0, 0, -1.0])).tolist(), y=51.0, on=['chair_base'], back=['chair_back'])
    R.add('bin', place(bin_(), (118.0, 0, 62.0)))
    # --- the front wall (seen over the shoulder in Setup B)
    door(R, 'f_door', 'z', -d2, 1, -140.0)
    c, Rw = _on_wall('z', -d2, 1, 40.0, 150.0)
    def board(s):
        for k, (x, y, w_, h_) in enumerate(((8, 10, 24, 30), (38, 14, 20, 26), (64, 8, 28, 36), (12, 52, 30, 22), (50, 50, 22, 28), (78, 54, 16, 20))):
            if y + h_ < s.h - 4: s.rrect(x, y, w_, h_, 1.5, tone=0.0, stroke=1.2, a=0.7); s.text(x + 3, y + 7, w_ - 6, max(1, int(h_ / 9)), 6.0, a=0.4, weight=0.9, seed=k); s.circle(x + w_ / 2, y + 2.5, 1.3, stroke=0, fill_burg=0.9, burg=True)
    cork = OB.Obj(S.pframe((0, 0, 0), 120.0, 80.0, border=4.0, depth=2.4, labels=(OB.WOODD, OB.CARD, OB.CARD), mat=0.0, glass=False), 'cork',
                  decals=[dict(quad=OB._quad(112.0, 72.0, -1.0), size=(100.0, 100.0 * 72 / 112), draw=board, label=OB.CARD, radius=0.0, glare=False)])
    R.put('f_board', cork.at(c, Rw))
    R.add('f_cabinet', place(filing_cabinet(), (175.0, 0, -d2 + 31.0), Ry(180)))
    plant(R, 'f_plant', 222.0, -d2 + 34.0, s=1.0, seed=31)
    socket(R, 'f_door', 'z', -d2, 1, -72.0, 120.0, switch=True)
    n = R.anchors['monitor_normal']; yawc = math.degrees(math.atan2(n[0], -n[2]))
    R.setups = {
        'A': dict(note='front: straight-on over the desk, the person facing the camera', target=[0.0, 102.0, 30.0], yaw=0.0, pitch=5.0, dist=590.0, f=2400.0,
                  skip=['wall_f', 'f_*'], sun=[0.4, 1.0, -0.6]),
        'B': dict(note='over the shoulder: behind and to the side of the chair, the screen visible', target=[20.0, 104.0, -6.0], yaw=169.0, pitch=7.0, dist=430.0, f=2300.0,
                  skip=['wall', 'b_*', 'outside'], sun=[-0.3, 1.0, 0.6]),
        'cut': dict(note='cut-in: the monitor screen', target=[float(v) for v in R.anchors['monitor']], yaw=float(yawc), pitch=0.0, dist=100.0, f=2500.0,
                    skip=['wall', 'b_*', 'outside', 'chair_*', 'lights'], sun=[-0.3, 1.0, 0.6]),
    }
    return R

# ====================================================================== the bedroom (v12; replaces the old flat 'bedroom' set)
def _hfield(X, Y, Z, label=0):
    """a soft surface from a grid of points (X, Y, Z all [na, nb]); smooth normals"""
    P = np.stack([X, Y, Z], -1); na, nb = X.shape
    du = np.gradient(P, axis=0); dv = np.gradient(P, axis=1); Nn = np.cross(dv, du); Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
    if Nn[na // 2, nb // 2, 1] < 0: Nn = -Nn
    i, j = np.mgrid[0:na - 1, 0:nb - 1]; q = (i * nb + j).ravel()
    T = np.vstack([np.c_[q, q + nb, q + 1], np.c_[q + 1, q + nb, q + nb + 1]])
    V = P.reshape(-1, 3); N = Nn.reshape(-1, 3)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); flip = (fn * N[T].sum(1)).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    return V, N, T, np.full(len(T), label)

def _drape(s, flat, rc, hang, flare=2.5):
    """along a soft edge: s = distance from the middle. Returns (out, drop): flat to the edge, a round shoulder, then hanging"""
    s = np.asarray(s, float); a = flat - rc; q = rc * math.pi / 2
    th = np.clip((s - a) / rc, 0.0, math.pi / 2); k = np.clip(s - a - q, 0.0, None)
    out = np.where(s <= a, s, a + rc * np.sin(th) + flare * (k / max(hang, 1e-6)) ** 1.5)
    return out, rc * (1 - np.cos(th)) + k

BED_L, BED_W, BED_TOP = 205.0, 150.0, 52.0
def duvet(x0=-36.0, body=0.0, zc=0.0, cover=0.0, turn=0.0, thick=3.6, label=OB.LIGHT, fold=OB.SOFT):
    """the duvet of the bed (bed-local: the head at -x, the mattress top at y = BED_TOP): a soft cover with a folded-back
    band at its top edge, round shoulders, hanging down both long sides and the foot (lower at the corners, like a
    real one). body 0..1 raises the shape of someone lying under it (zc = where they lie across the bed, turn -1..1 =
    rolled onto a side: narrower and higher); cover 0..1 pulls the top edge up towards the headboard (over the head).
    Returns {'duvet': mesh, 'fold': mesh} to place like the bed."""
    hw = BED_W / 2 + 2.0; hang = 21.0; rc = 6.0
    xa = x0 - 40.0 * cover; xb = BED_L / 2 + 2.0
    def sheet(x_from, x_to, lift, hw_, na):
        nb = 44; smax = hw_ + hang
        sv = np.linspace(-smax, smax, nb); zo, zd = _drape(np.abs(sv), hw_, rc, hang); zz = np.sign(sv) * zo
        foot = True
        if foot:
            su = np.linspace(0.0, (x_to - x_from) + hang, na); xo, xd = _drape(su, x_to - x_from, rc, hang)
        else:
            su = np.linspace(0.0, x_to - x_from, na); xo, xd = su, np.zeros(na)
        X = x_from + xo[:, None] + 0 * zz[None, :]; Z = 0 * xo[:, None] + zz[None, :]
        drop = np.minimum(xd[:, None] + zd[None, :], hang + rc + 1.5)
        Y = BED_TOP + thick + lift - drop
        top = (drop < 0.5)
        crown = 1.6 * np.cos(np.clip(Z / hw_, -1, 1) * math.pi / 2)
        if body > 0:
            u = np.clip((X - (x0 - 14.0)) / (BED_L / 2 - 6.0 - (x0 - 14.0)), 0.0, 1.0)             # 0 = the shoulders ... 1 = the feet
            prof = np.interp(u, [0.0, 0.07, 0.2, 0.42, 0.62, 0.86, 0.95, 1.0], [0.0, 21.0, 23.5, 20.5, 18.0, 17.0, 29.0, 0.0])
            wid = np.interp(u, [0.0, 0.15, 0.45, 0.9, 1.0], [27.0, 27.0, 22.0, 14.0, 11.0]) * (1.0 - 0.28 * abs(turn))
            crown = crown + body * prof * (1.0 + 0.35 * abs(turn)) * np.exp(-0.5 * ((Z - zc) / wid) ** 2)
        Y = Y + crown * np.clip(1.0 - drop / 6.0, 0.0, 1.0)
        return X, Y, Z
    X, Y, Z = sheet(xa, xb, 0.0, hw, 80)
    m1 = _hfield(X, Y, Z, label=label)
    top = np.c_[X[0], Y[0] - 0.4, Z[0]]                                                             # the top edge: a soft thick roll (the duvet's own thickness turned over)
    hem = np.vstack([np.c_[X[:, 0], Y[:, 0], Z[:, 0]][1:], np.c_[X[-1], Y[-1], Z[-1]][1:], np.c_[X[:, -1], Y[:, -1], Z[:, -1]][::-1][1:-1]])   # the free edges down the sides and round the foot
    m2 = merge(S.ptube(top, 3.1, label=fold, n=10), S.ptube(hem, 1.5, label=fold, n=8))
    return dict(duvet=m1, fold=m2)

def bed():
    """a double bed (local: the head at -x; origin on the floor under its middle; 205 x 150): turned legs, a frame with
    soft edges, a padded headboard, a low footboard, a thick mattress, two pillows. The duvet is separate (duvet())
    so a shot can bring its own with someone under it. Returns {part: mesh}: frame, mattress, pillows."""
    L, Wd = BED_L, BED_W; P = {}
    fr = [S.prbox((0, 22.0, 0), (L + 6, 16.0, Wd + 6), corner=4.0, edge=2.5, axis=1, label=OB.WOODD)]
    fr.append(legs([(sx * (L / 2 - 6), sz * (Wd / 2 - 6)) for sx in (-1, 1) for sz in (-1, 1)], 3.0, 2.0, 14.4))
    fr.append(S.prbox((-L / 2 - 4.5, 62.0, 0), (9.0, 98.0, Wd + 12), corner=12.0, edge=3.6, axis=0, label=OB.FABRIC))            # padded headboard
    for k in (-1, 0, 1): fr.append(S.prbox((-L / 2 - 0.2, 76.0, k * (Wd + 12) / 3.0), (2.4, 54.0, (Wd + 12) / 3.0 - 5.0), corner=7.0, edge=1.1, axis=0, label=OB.SOFT))   # its three panels
    fr.append(S.prbox((L / 2 + 3.5, 31.0, 0), (6.0, 34.0, Wd + 8), corner=5.0, edge=2.6, axis=0, label=OB.WOODD))                # footboard
    P['frame'] = merge(*fr)
    P['mattress'] = S.prbox((1.0, 41.0, 0), (L - 3, 22.0, Wd), corner=8.0, edge=5.0, axis=1, label=OB.WHITE)
    pl = [S.prbox((-L / 2 + 33.0, BED_TOP + 6.2, sz * 37.0), (44.0, 15.0, 64.0), corner=13.0, edge=7.2, axis=1, R=rot(0, 0.05 * sz, 0.07), label=OB.WHITE) for sz in (-1, 1)]
    P['pillows'] = merge(*pl)
    return P

def nightstand(w=46.0, d=40.0, h=50.0):
    """a bedside table (front faces -z; origin on the floor under its middle): a rounded carcass on turned legs, a top
    with a soft edge, one drawer with a round knob, an open shelf under it"""
    ms = [legs([(sx * (w / 2 - 5), sz * (d / 2 - 5)) for sx in (-1, 1) for sz in (-1, 1)], 2.2, 1.5, 12.4)]
    ms.append(S.prbox((0, 12 + (h - 15) / 2, 0), (w - 2, h - 15, d - 2), corner=2.4, edge=2.0, axis=1, label=OB.WOOD))
    ms.append(S.prbox((0, h - 1.6, 0), (w, 3.2, d), corner=3.0, edge=1.4, axis=1, label=OB.WOODD))
    ms.append(S.prbox((0, h - 12.5, -d / 2 + 0.2), (w - 8, 13.0, 1.8), corner=1.6, edge=0.7, axis=2, label=OB.WOODD))             # drawer front
    ms.append(S.pball((0, h - 12.5, -d / 2 - 1.6), 1.4, label=OB.METAL, n=12))
    ms.append(S.prbox((0, 12 + (h - 30) / 2 + 1.0, -d / 2 + 1.3), (w - 9, h - 32, 2.0), corner=1.6, edge=0.6, axis=2, label=OB.BEZEL))   # the open shelf (dark inside)
    return merge(*ms)

def wardrobe(w=120.0, h=200.0, d=58.0):
    """a two-door wardrobe (front faces -z; origin on the floor under its middle, back at z = +d/2): a rounded carcass on
    a plinth, a top with a soft cornice, two doors with rounded panels and long bar handles"""
    ms = [S.prbox((0, 4.0, 1.0), (w - 6, 8.0, d - 6), corner=2.0, edge=1.5, axis=1, label=OB.DARK)]
    ms.append(S.prbox((0, 8 + (h - 12) / 2, 0), (w, h - 12, d), corner=2.6, edge=2.2, axis=1, label=OB.WOOD))
    ms.append(S.prbox((0, h - 2.4, -0.8), (w + 3.5, 4.8, d + 2.5), corner=3.0, edge=2.0, axis=1, label=OB.WOODD))
    dw = w / 2 - 2.6
    for sx in (-1, 1):
        ms.append(S.prbox((sx * (dw / 2 + 0.6), 8 + (h - 14) / 2, -d / 2 - 0.8), (dw, h - 18, 1.8), corner=2.2, edge=0.8, axis=2, label=OB.WOODD))
        ms.append(S.prbox((sx * (dw / 2 + 0.6), 8 + (h - 14) / 2, -d / 2 - 1.85), (dw - 14, h - 34, 0.7), corner=4.0, edge=0.3, axis=2, label=OB.WOOD))
        ms.append(S.ptube([(sx * 5.2, 92.0, -d / 2 - 3.6), (sx * 5.2, 122.0, -d / 2 - 3.6)], 0.8, label=OB.METAL, n=8))
    return merge(*ms)

def slippers():
    one = lambda x, a: merge(S.prbox((x, 1.2, 0), (9.5, 2.4, 25.0), corner=4.5, edge=1.1, axis=1, R=Ry(a), label=OB.SOFT),
                             S.prbox((x + 0.3 * a, 4.2, -5.5), (10.5, 5.6, 13.0), corner=4.8, edge=2.6, axis=1, R=Ry(a), label=OB.FABRIC))
    return merge(one(-6.5, 6.0), one(6.5, -4.0))

def bedroom(lamp_on=False, phone=True, duvet_on=True, hour=1.0, minute=0.0):
    """4.6 m wide x 3.8 m deep x 2.7 m high, seen straight-on with the BED IN PROFILE. The bed's head is against the
    left wall, its long side to the camera. The bedside table with the phone (and a glass of water) is on the camera
    side of the head - low, so the sleeper's head on the pillow stays clear above it; a second one with the lamp is on
    the far side. Back wall: the round clock over the bed (hour/minute), the curtained window, the door (people leave
    through it). Right wall: the wardrobe. A rug and slippers beside the bed.
    phone=False / duvet_on=False leave those out so a shot brings its own (a lit phone to grab, a duvet with someone
    under it: rooms.duvet(body=1.0) placed at room.anchors['bed'])."""
    R = Room('bedroom', 460.0, 380.0, 270.0); w2, d2 = 230.0, 190.0
    shell(R)
    WIN = (-2.0, 152.0, 130.0, 126.0); DOOR_U = 174.0
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1, openings=[(WIN[0] - WIN[2] / 2, WIN[0] + WIN[2] / 2, WIN[1] - WIN[3] / 2, WIN[1] + WIN[3] / 2)]); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    trim(R, 'wall', 'z', d2, -w2, w2, -1, gaps=[(DOOR_U - 54.0, DOOR_U + 54.0)]); trim(R, 'wall_f', 'z', -d2, -w2, w2, 1); trim(R, 'wall_l', 'x', -w2, -d2, d2, 1); trim(R, 'wall_r', 'x', w2, -d2, d2, -1)
    window(R, 'window', 'z', d2, -1, WIN[0], WIN[1], w=WIN[2], h=WIN[3], curtains=True); outside(R, 'z', d2, -1, seed=5)
    door(R, 'door', 'z', d2, -1, DOOR_U, knob_side=-1.0); socket(R, 'door', 'z', d2, -1, DOOR_U - 62.0, 120.0, switch=True)
    R.anchors['door'] = np.array([DOOR_U, 0.0, d2]); R.anchors['window'] = np.array([WIN[0], WIN[1], d2])
    ceiling_light(R, 'lights', -20.0, 10.0)
    wall_clock(R, 'clock', 'z', d2, -1, -128.0, 204.0, r=18.0, hour=hour, minute=minute)
    # --- the bed: head against the left wall, in profile
    bp = np.array([-w2 + 11.0 + BED_L / 2, 0.0, 52.0])
    for nm, m in bed().items(): R.add('bed' if nm != 'pillows' else 'bed_pillows', place(m, bp))
    if duvet_on:
        dv = duvet(); R.add('bed_duvet', place(dv['duvet'], bp)); R.add('bed_duvet', place(dv['fold'], bp))
    R.anchors['bed'] = bp; R.anchors['bed_top'] = bp + np.array([0, BED_TOP, 0]); R.anchors['pillow'] = bp + np.array([-BED_L / 2 + 33.0, BED_TOP + 13.0, -37.0])
    R.seats['bed_edge'] = dict(p=(bp + np.array([-18.0, BED_TOP - 3.0, -BED_W / 2 + 20.0])).tolist(), dir=[0.0, 0.0, -1.0], y=BED_TOP - 3.0, on=['bed', 'bed_pillows', 'bed_duvet'], back=[])
    R.anchors['lie'] = bp + np.array([-BED_L / 2 + 30.0 + 168.0, BED_TOP + 13.0, -37.0])   # someone lying on the near side, head on the pillow: A2.man(anim, t, lie[0], lie[2], lie=True, y0=lie[1])
    # --- bedside tables
    ns = np.array([-w2 + 28.0, 0.0, bp[2] - BED_W / 2 - 27.0])
    R.add('stand', place(nightstand(), ns)); top = 50.0
    R.put('stand', OB.glass(h=11.0, r=3.1, fill=0.7).at(ns + np.array([-7.0, top, -11.0])))    # v12.1: towards the front of the top (at its far edge it read as perched behind the table)
    ph = OB.phone(on=False).at(ns + np.array([7.0, top + 0.61, -7.0]), Ry(18) @ rot(math.pi / 2, 0, 0)); R.anchors['phone'] = ph.c; R.anchors['phone_R'] = Ry(18) @ rot(math.pi / 2, 0, 0)
    if phone: R.put('stand_phone', ph); R.after['stand_phone'] = 'stand'
    R.anchors['stand_top'] = ns + np.array([0, top, 0])
    nf = np.array([-w2 + 28.0, 0.0, bp[2] + BED_W / 2 + 27.0])
    R.add('stand_far', place(nightstand(), nf)); lb, ls = table_lamp(40.0)
    R.add('lamp', place(lb, nf + np.array([0, top, 0]))); R.add('lamp', place(ls, nf + np.array([0, top, 0])), 'shade'); R.anchors['lamp'] = nf + np.array([0, top + 30.0, 0])
    # --- the rest
    R.add('wardrobe', place(wardrobe(), (w2 - 31.0, 0, -62.0), Ry(90)))
    rg = rug(190.0, 110.0); rp = np.array([-92.0, 0.0, bp[2] - BED_W / 2 - 62.0])
    R.add('rug', place(rg[0], rp), 'rug'); R.add('rug', place(rg[1], rp), 'cushion')
    R.add('slippers', place(slippers(), (bp[0] + 30.0, 1.2, bp[2] - BED_W / 2 - 22.0), Ry(8)))     # beside the bed, clear of the feet of someone sitting on its edge (seat bed_edge)
    plant(R, 'plant', 100.0, d2 - 28.0, s=0.95, seed=7)
    R.after['bed_duvet'] = 'bed'; R.after['bed_pillows'] = 'bed'
    R.setups = {
        'A': dict(note='straight-on, the bed in profile', target=[-34.0, 98.0, 40.0], yaw=0.0, pitch=5.0, dist=700.0, f=2400.0, skip=['wall_f'], sun=[0.4, 1.0, -0.6]),
        'B': dict(note='closer: the head of the bed and the bedside table', target=[-140.0, 78.0, 20.0], yaw=0.0, pitch=6.0, dist=400.0, f=2400.0, skip=['wall_f'], sun=[0.4, 1.0, -0.6]),
        'cut': dict(note='cut-in: the phone on the bedside table', target=[float(v) for v in R.anchors['phone']], yaw=0.0, pitch=38.0, dist=95.0, f=2500.0, skip=['wall_f', 'lights'], sun=[0.4, 1.0, -0.6]),
    }
    return R


# ====================================================================== overlays: glass you can see through, floor grout
def _rr_outline(w, h, r, n=6):
    """a rectangle (x 0..w, y 0..h) with its two TOP corners rounded (radius r), as a closed polyline"""
    pts = [(0.0, 0.0), (w, 0.0)] + [(w - r + r * math.cos(t), h - r + r * math.sin(t)) for t in np.linspace(0.0, math.pi / 2, n + 1)] + \
          [(r + r * math.cos(t), h - r + r * math.sin(t)) for t in np.linspace(math.pi / 2, math.pi, n + 1)]
    return np.array(pts, float)

def glass_pane_hook(panes, tag='gp', tint=0.045, edge_a=0.38):
    """see-through glass (a mesh would paint over whoever stands behind it): panes = [(origin, u_axis, v_axis, w, h, r,
    hole)] - each a flat pane from origin along u (width) and v (height) with rounded top corners r; hole = (u0, u1,
    v1) a cut-out at the bottom (the transaction gap). Drawn as: a faint navy tint, two diagonal navy shine streaks,
    and thin graphite lines along its polished edges. Whatever is drawn after it (a person in front) covers it."""
    import cv2
    def hook(ink, cam):
        Hh, Ww = ink.H, ink.W
        for k, (o, ua, va, w, h, r, hole) in enumerate(panes):
            o, ua, va = np.asarray(o, float), np.asarray(ua, float), np.asarray(va, float)
            ol = _rr_outline(w, h, r)
            P = o[None] + ol[:, :1] * ua[None] + ol[:, 1:2] * va[None]
            xy, z = cam.proj(P)
            if (z <= 25).any(): continue
            m = np.zeros((Hh, Ww), np.uint8); cv2.fillPoly(m, [np.round(xy).astype(np.int32)], 1)
            hp = None
            if hole is not None:
                u0, u1, v1 = hole
                Q = np.array([o + u0 * ua, o + u1 * ua, o + u1 * ua + v1 * va, o + u0 * ua + v1 * va])
                hp, _ = cam.proj(Q); cv2.fillPoly(m, [np.round(hp).astype(np.int32)], 0)
            if m.sum() < 40: continue
            ys, xs = np.nonzero(m); bx0, bx1, by0 = xs.min(), xs.max(), ys.min()
            yy, xx = np.mgrid[0:Hh, 0:Ww].astype(np.float32)
            span = max(8.0, float(bx1 - bx0))
            q = ((xx - bx0) + 0.75 * (yy - by0)) / span
            streak = np.exp(-((q - 0.22) / 0.035) ** 2) + 0.7 * np.exp(-((q - 0.31) / 0.012) ** 2) + 0.8 * np.exp(-((q - 0.66) / 0.028) ** 2)
            mf = m.astype(np.float32)
            wa = cv2.GaussianBlur(mf * (tint + 0.24 * np.clip(streak, 0, 1)), (0, 0), 1.4)
            ink.WA = np.maximum(ink.WA, wa.astype(ink.WA.dtype))
            u_ = ink.W / 1920.0
            ink.pencil_line(np.vstack([xy, xy[:1]]).astype(np.float32), w=1.3 * u_, alpha=edge_a, wob=0.4, tag='%s%d' % (tag, k))
            if hp is not None: ink.pencil_line(hp[[0, 3, 2, 1]].astype(np.float32), w=1.3 * u_, alpha=edge_a, wob=0.4, tag='%s%dh' % (tag, k))
    return hook

def grout_hook(room, tile=60.0, a=0.16, tag='gr'):
    """soft grout lines on a tiled floor (drawn on the floor; everything standing on it covers them)"""
    w2, d2 = room.w / 2, room.d / 2
    def hook(ink, cam):
        u_ = ink.W / 1920.0
        for k, x in enumerate(np.arange(-w2 + tile, w2, tile)):
            P = np.array([[x, 0.05, zz] for zz in np.linspace(-d2, d2, 24)]); xy, z = cam.proj(P); ok = z > 30
            if ok.sum() > 1: ink.pencil_line(xy[ok].astype(np.float32), w=1.0 * u_, alpha=a, wob=0.3, tag='%sx%d' % (tag, k))
        for k, zz in enumerate(np.arange(-d2 + tile, d2, tile)):
            P = np.array([[x, 0.05, zz] for x in np.linspace(-w2, w2, 30)]); xy, z = cam.proj(P); ok = z > 30
            if ok.sum() > 1: ink.pencil_line(xy[ok].astype(np.float32), w=1.0 * u_, alpha=a, wob=0.3, tag='%sz%d' % (tag, k))
    return hook

# ====================================================================== the bank hall (B1, "Why You Have 500 Friends")
def printer(w=45.0, d=35.0, h=25.0):
    """a counter printer (front faces -z; origin on the counter under its middle): a rounded body, a recessed top with
    a paper-roll lid seam, a front output slot with a tear bar, a small panel with two round buttons and a light.
    anchors: 'out' = where the paper comes out (world via Obj.pt)"""
    ms = [S.prbox((0, h / 2, 0), (w, h, d), corner=5.0, edge=3.4, axis=1, label=OB.LIGHT)]
    ms.append(S.prbox((0, h - 0.4, 4.0), (w - 10, 1.2, d - 14), corner=4.0, edge=0.5, axis=1, label=OB.SOFT))          # the lid
    ms.append(S.prbox((0, h - 7.0, -d / 2 - 0.2), (w - 12, 1.6, 1.2), corner=0.8, edge=0.5, axis=0, label=OB.BEZEL))     # output slot
    ms.append(S.prbox((0, h - 8.8, -d / 2 - 0.9), (w - 10, 0.8, 1.4), corner=0.4, edge=0.35, axis=0, label=OB.METAL))     # tear bar
    ms.append(S.prbox((w / 2 - 8.0, 6.5, -d / 2 - 0.3), (10.0, 6.0, 1.0), corner=1.2, edge=0.4, axis=2, label=OB.DARK))  # panel
    for k in range(2): ms.append(place(S.pcyl((0, 0, 0), 1.0, 0.5, label=OB.LIGHT, n=12), (w / 2 - 11.0 + k * 3.4, 6.0, -d / 2 - 0.9), rot(-math.pi / 2, 0, 0)))
    ms.append(S.pball((w / 2 - 4.6, 7.6, -d / 2 - 0.9), 0.55, label=OB.LIT, n=8))
    return OB.Obj(merge(*ms), 'printer', anchors=dict(out=(0.0, h - 7.6, -d / 2 - 1.0), top=(0.0, h, 0.0)), size=(w, h, d))

def bank_counter(L=600.0, h=110.0, d=70.0):
    """the bank counter (customers on the -z side; origin on the floor under its middle): a plinth, a wood front with
    soft bevelled panels, a top with a 2 cm rounded edge, the teller's side open with a shelf; returns {part: mesh}"""
    P = {}
    fr = [S.prbox((0, 5.0, 2.0), (L - 6, 10.0, d - 6), corner=2.0, edge=1.5, axis=1, label=OB.DARK)]                         # plinth
    fr.append(S.prbox((0, 10 + (h - 14) / 2, -d / 2 + 2.0), (L, h - 14, 4.0), corner=2.0, edge=1.6, axis=2, label=OB.WOODD))   # front
    for sx in (-1, 1): fr.append(S.prbox((sx * (L / 2 - 2.0), 10 + (h - 14) / 2, 0), (4.0, h - 14, d - 2), corner=2.0, edge=1.6, axis=0, label=OB.WOODD))
    n = 8; pw = (L - 24.0) / n
    for k in range(n):                                    # soft bevelled panels on the front
        x = -L / 2 + 12.0 + pw * (k + 0.5)
        fr.append(S.prbox((x, 10 + (h - 14) / 2, -d / 2 - 0.6), (pw - 9.0, h - 34.0, 1.6), corner=4.0, edge=1.0, axis=2, label=OB.WOOD))
    P['front'] = merge(*fr)
    P['top'] = S.prbox((0, h - 2.0, 0), (L + 6, 4.0, d + 4), corner=3.0, edge=2.0, axis=1, label=OB.WOOD)
    bk = [S.prbox((0, 10 + (h - 16) / 2, d / 2 - 2.0), (L - 4, h - 16, 3.0), corner=1.6, edge=1.2, axis=2, label=OB.WOOD)]       # the teller's side: cupboard doors
    nd = 10; dw = (L - 20.0) / nd
    for k in range(nd):
        x = -L / 2 + 10.0 + dw * (k + 0.5)
        bk.append(S.prbox((x, 10 + (h - 20) / 2, d / 2 + 0.2), (dw - 2.0, h - 26, 1.4), corner=1.6, edge=0.6, axis=2, label=OB.LIGHT))
        bk.append(S.ptube([(x + (dw / 2 - 7) * (1 if k % 2 else -1), 74.0, d / 2 + 1.8), (x + (dw / 2 - 7) * (1 if k % 2 else -1), 88.0, d / 2 + 1.8)], 0.6, label=OB.METAL, n=8))
    P['back'] = merge(*bk)
    return P

def queue_post(h=100.0):
    """a chrome queue post: a round weighted base, a pole, a domed cap with the rope's clip"""
    return merge(S.plathe2([(0, 0), (16.0, 0), (16.5, 0.8), (15.5, 2.6), (6.0, 4.2), (3.0, 6.0), (0, 6.0)], label=OB.METAL, n=28),
                 S.ptube([(0, 5.0, 0), (0, h - 4.0, 0)], 2.6, label=OB.METAL, n=12),
                 S.plathe2([(0, h - 5.5), (3.6, h - 5.5), (4.2, h - 3.2), (3.4, h - 0.6), (0, h)], label=OB.METAL, n=16))

def sag_rope(p0, p1, sag=14.0, r=1.4, n=14):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    pts = [p0 + (p1 - p0) * u - np.array([0, sag * 4 * u * (1 - u), 0]) for u in np.linspace(0, 1, n)]
    return S.ptube(pts, r, label=OB.DARK, n=8)

def bank_logo(s=1.0):
    """the bank's logo on the wall, no words: three columns under a roof on a base (raised, rounded; faces -z)"""
    ms = [S.prbox((0, 0, -1.2), (70 * s, 6 * s, 2.4), corner=1.2, edge=0.9, axis=2, label=OB.METAL),
          S.prbox((0, 7.0 * s, -1.0), (60 * s, 3.5 * s, 2.0), corner=1.0, edge=0.8, axis=2, label=OB.METAL)]
    for k in (-1, 0, 1):
        ms.append(S.prbox((k * 20 * s, 23.0 * s, -1.4), (7.5 * s, 29 * s, 2.8), corner=2.6, edge=1.0, axis=2, label=OB.METAL))
    ms.append(S.prbox((0, 39.5 * s, -1.0), (64 * s, 3.5 * s, 2.0), corner=1.0, edge=0.8, axis=2, label=OB.METAL))
    for sx in (-1, 1):                                    # the roof: two rounded bars meeting at the top
        ms.append(S.prbox((sx * 17.5 * s, 49.0 * s, -1.2), (40 * s, 5.0 * s, 2.4), corner=2.2, edge=0.9, axis=2, R=rot(0, 0, -sx * math.radians(27)), label=OB.METAL))
    return merge(*ms)

def jar(r=6.0, h=14.0):
    """a glass sweet jar with a rounded lid (body = glass, sweets inside as little rounded balls)"""
    body = S.plathe2([(0, 0), (r - 1.0, 0), (r, 1.0), (r, h - 3.0), (r - 1.4, h - 1.6), (r - 1.6, h), (0, h)], label=OB.GLASS, n=24)
    lid = S.plathe2([(0, h), (r - 1.2, h), (r - 0.9, h + 0.8), (r - 1.0, h + 2.4), (r - 2.2, h + 2.8), (1.2, h + 3.2), (1.4, h + 4.6), (0, h + 4.8)], label=OB.METAL, n=20)
    rg = np.random.default_rng(4); sw = []
    for k in range(18):
        a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(0, r - 2.2); y = 1.6 + (k // 6) * 2.4 + rg.uniform(0, 0.8)
        sw.append(S.pball((rr * math.cos(a), y, rr * math.sin(a)), 1.2, label=[OB.MID, OB.SOFT, OB.DARK][k % 3], n=8))
    return OB.Obj(merge(body, lid, *sw), 'jar', anchors=dict(rim=(0, h * 0.55, 0)),                  # v12.2: graspable (grip 'tub_side')
                  prims=[('cyl', (0, 0, 0), (0, h - 1.6, 0), r), ('cyl', (0, h - 1.6, 0), (0, h + 4.8, 0), r - 1.0)], size=(2 * r, h + 4.8, 2 * r))

def ink_pad():
    return merge(S.prbox((0, 0.9, 0), (11.0, 1.8, 7.5), corner=1.4, edge=0.8, axis=1, label=OB.DARK), S.prbox((0, 1.85, 0), (9.0, 0.2, 5.5), corner=1.0, edge=0.1, axis=1, label=OB.BLACK))

def bank(shutter=0.0, printer_on=True):
    """B1 - 9 m wide x 6 m deep x 3.5 m high (storyboard section 4). The counter runs across the frame (x -300..300,
    i.e. 1.5 m to 7.5 m from the left wall), its front 2.5 m from the back wall; a glass partition on it (80 cm high,
    rounded top corners, a 40 cm gap at the bottom centre). The teller stands behind it at x 0 facing the camera; the
    customer stands in front of it facing her. Printer on the counter at x -150 (x 3 m, the teller's side, paper out of
    its front); the deposit slot in the counter front at x +200 (6.5 m), 90 cm up; the queue posts with a sagging rope
    4 m from the back wall; the roller shutter rolled up above the counter (rooms.bank_shutter(k) brings it down).
    Back wall: round clock (60 cm) at x 0, 2.8 m up; the bank logo at x -300; a staff door; a picture; a plant. Tiled
    floor with soft grout. Front wall (Setup B): the glass entrance doors, a bench, a plant, a leaflet stand.
    Groups the shots use: counter_front, counter_top, counter_back, glass (posts), printer, slot, queue, shutter,
    teller_desk (monitor, keyboard, stamp, ink pad, jar, pens)."""
    R = Room('bank', 900.0, 600.0, 350.0); w2, d2 = 450.0, 300.0
    shell(R, planks=False)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1, openings=[(-110.0, 110.0, 0.0, 240.0)])
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1, openings=[(-150.0, 10.0, 90.0, 250.0), (60.0, 220.0, 90.0, 250.0)]); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    for (axis_, at_, a0_, a1_, inw_, gaps_) in (('z', d2, -w2, w2, -1, [(276.0, 384.0)]), ('z', -d2, -w2, w2, 1, [(-110.0, 110.0)]), ('x', -w2, -d2, d2, 1, []), ('x', w2, -d2, d2, -1, [])):
        trim(R, 'wall' if (axis_ == 'z' and inw_ < 0) else ('wall_f' if axis_ == 'z' else ('wall_l' if at_ < 0 else 'wall_r')), axis_, at_, a0_, a1_, inw_, gaps=gaps_)
    for k, u in enumerate((-70.0, 140.0)):
        window(R, 'l_window%d' % k, 'x', -w2, 1, u, 170.0, w=160.0, h=160.0, curtains=False, blinds=True)
    outside(R, 'x', -w2, 1, seed=12)
    R.hooks['floor'] = grout_hook(R, 60.0)
    for (x, z) in ((-150.0, 150.0), (150.0, 150.0), (-200.0, -150.0), (200.0, -150.0)): ceiling_light(R, 'lights', x, z)
    # --- back wall
    wall_clock(R, 'b_clock', 'z', d2, -1, 0.0, 280.0, r=30.0, hour=10.0, minute=40.0)
    c, Rw = _on_wall('z', d2, -1, -300.0, 215.0); R.add('b_logo', place(bank_logo(1.25), c, Rw), 'metal')
    door(R, 'b_door', 'z', d2, -1, 330.0, knob_side=-1.0)
    c, Rw = _on_wall('z', d2, -1, 175.0, 190.0); R.put('b_picture', OB.picture(70.0, 52.0, 'sun').at(c, Rw))
    plant(R, 'b_plant', -405.0, d2 - 30.0, s=1.3, seed=19)
    R.add('b_cabinet', place(filing_cabinet(46.0, 102.0, 60.0), (-215.0, 0, d2 - 31.0), Ry(180)))
    R.add('b_cabinet', place(filing_cabinet(46.0, 102.0, 60.0), (-165.0, 0, d2 - 31.0), Ry(180)))
    # --- the counter (front face at z = 50) and its glass
    cz = 85.0; ch = 110.0; cd = 70.0
    for nm, m in bank_counter(600.0, ch, cd).items(): R.add('counter_' + nm, place(m, (0, 0, cz)))
    gz = 80.0; gy0 = ch + 0.2; gh = 80.0
    posts = []
    for x in (-300.0, -150.0, 150.0, 300.0):
        posts.append(S.ptube([(x, gy0 - 0.4, gz), (x, gy0 + gh - (6.0 if abs(x) > 299 else 1.0), gz)], 1.1, label=OB.METAL, n=10))
        posts.append(S.prbox((x, gy0 + 3.0, gz), (6.0, 6.0, 4.0), corner=1.4, edge=1.0, axis=1, label=OB.METAL))           # the clamp shoe
    posts.append(S.prbox((0, gy0 + 0.6, gz - 9.0), (44.0, 1.2, 18.0), corner=6.0, edge=0.5, axis=1, label=OB.METAL))      # the dished tray under the gap
    R.add('glass', merge(*posts))
    ex = np.array([1.0, 0, 0]); ey = np.array([0, 1.0, 0])
    R.hooks['glass'] = glass_pane_hook([((-300.0, gy0, gz), ex, ey, 150.0, gh, 6.0, None), ((-150.0, gy0, gz), ex, ey, 300.0, gh, 0.0, (130.0, 170.0, 12.0)),
                                        ((150.0, gy0, gz), ex, ey, 150.0, gh, 6.0, None)], tag='bkg')
    R.anchors.update(counter_top=np.array([0, ch, cz]), gap=np.array([0.0, gy0 + 6.0, gz]), customer=np.array([-55.0, 0.0, 12.0]), teller=np.array([0.0, 0.0, 152.0]),
                     glass_z=gz, counter_front_z=cz - cd / 2, counter_back_z=cz + cd / 2)
    # --- on the counter, the teller's side
    pr = printer().at((-150.0, ch, 102.0)); R.put('printer', pr); R.anchors['printer_out'] = pr.pt('out')
    mon = OB.monitor(on=True, w=46.0, h=28.0).at((74.0, ch, 98.0), Ry(180.0 + 24.0)); R.put('teller_desk', mon, screen='bank_monitor'); R.anchors['bank_monitor'] = mon.pt('centre')   # faces the teller
    kb = OB.keyboard().at((42.0, ch, 106.0), Ry(180.0 + 10.0)); R.put('teller_desk', kb); R.anchors['bank_keyboard'] = kb.pt('home')
    ms_ = OB.mouse().at((72.0, ch + 0.3, 110.0), Ry(180.0 + 6.0)); R.put('teller_desk', ms_); R.anchors['bank_mouse'] = ms_.pt('top')
    R.add('teller_desk', place(ink_pad(), (-42.0, ch, 104.0), Ry(8.0)))
    st = OB.stamp().at((-56.0, ch, 104.0)); R.put('teller_desk', st); R.anchors['stamp'] = st.c
    R.put('teller_desk', jar().at((28.0, ch, 92.0))); R.anchors['jar'] = np.array([28.0, ch, 92.0])
    R.add('teller_desk', place(pen_pot(), (-82.0, ch, 106.0)))
    # --- the deposit slot in the counter front (x +200, 90 cm up), its own group
    sz_ = cz - cd / 2 - 1.2
    R.add('slot', merge(S.prbox((200.0, 90.0, sz_), (40.0, 13.0, 1.6), corner=6.0, edge=0.7, axis=2, label=OB.METAL),
                        S.prbox((200.0, 90.0, sz_ - 0.9), (30.0, 5.0, 0.4), corner=2.5, edge=0.2, axis=2, label=OB.BLACK)))
    R.anchors['slot'] = np.array([200.0, 90.0, sz_ - 1.0])
    # --- the roller shutter, rolled up above the counter (its own group)
    R.add('shutter', merge(S.prbox((0, 203.0, gz - 4.0), (612.0, 13.0, 17.0), corner=5.0, edge=4.0, axis=0, label=OB.LIGHT),        # a slim housing just above the glass
                           *[S.ptube([(sx * 303.0, 196.0, gz - 10.0), (sx * 303.0, ch + 1.0, gz - 10.0)], 1.0, label=OB.METAL, n=8) for sx in (-1, 1)]))
    R.anchors['shutter_bottom'] = np.array([0, 196.0, gz - 10.0])
    # --- the queue: four posts, a sagging rope, 4 m from the back wall (its own group)
    qz = d2 - 400.0; qx = [-410.0, -330.0, -250.0, -170.0]              # the lane leads in from the left: the customer at the counter stands clear of it
    R.add('queue', merge(*[place(queue_post(), (x, 0, qz)) for x in qx], *[sag_rope((qx[k] + 3.5, 96.0, qz), (qx[k + 1] - 3.5, 96.0, qz)) for k in range(3)]))
    R.anchors['queue'] = np.array([qx[0], 0, qz]); R.anchors['queue_posts'] = [np.array([x, 0, qz]) for x in qx]
    # --- the front wall (Setup B): entrance doors, a bench, a plant, a leaflet stand
    ms = []
    for sx in (-1, 1):                                    # two glass doors: slim rounded metal frames, light glass
        cx_ = sx * 55.0
        for (ox, oy, wx, hy) in ((cx_ - 50.0, 120.0, 6.0, 236.0), (cx_ + 50.0, 120.0, 6.0, 236.0), (cx_, 235.0, 106.0, 6.0), (cx_, 5.0, 106.0, 10.0)):
            ms.append(S.prbox((ox, oy, -d2 + 3.0), (wx, hy, 5.0), corner=1.5, edge=1.2, axis=2, label=OB.METAL))
    R.add('f_doors', merge(*ms))
    # (no street behind the doors: bright daylight through the glass keeps the customer clear in Setup B)
    R.hooks['f_doors'] = glass_pane_hook([((sx * 55.0 - 47.0, 3.0, -d2 + 4.0), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 94.0, 228.0, 0.0, None) for sx in (-1, 1)], tag='bkd', tint=0.03)
    R.add('f_doors', merge(*[S.ptube([(sx * 10.0, 80.0, -d2 + 9.0), (sx * 10.0, 150.0, -d2 + 9.0)], 1.3, label=OB.METAL, n=8) for sx in (-1, 1)]))
    bench = [S.prbox((0, 44.0, 0), (180.0, 6.0, 42.0), corner=3.0, edge=2.0, axis=1, label=OB.WOOD)]
    bench.append(legs([(sx * 78.0, sz * 15.0) for sx in (-1, 1) for sz in (-1, 1)], 2.2, 1.6, 41.0, cls_label=OB.METAL))
    R.add('f_bench', place(merge(*bench), (230.0, 0, -d2 + 40.0)))
    plant(R, 'f_plant', -230.0, -d2 + 40.0, s=1.2, seed=29)
    ls = [S.prbox((0, 70.0, 0), (40.0, 140.0, 24.0), corner=3.0, edge=2.0, axis=1, label=OB.METAL)]
    for k in range(3): ls.append(S.pslab((0, 40.0 + k * 38.0, -12.8), (32.0, 30.0, 0.4), corner=1.5, edge=0.1, label=OB.PAPER))
    R.add('f_leaflets', place(merge(*ls), (-380.0, 0, -d2 + 30.0), Ry(180)))
    R.add('r_bench', place(merge(*bench), (w2 - 26.0, 0, -40.0), Ry(90)))
    plant(R, 'r_plant', w2 - 40.0, 160.0, s=1.1, seed=41)
    c, Rw = _on_wall('x', w2, -1, 60.0, 180.0); R.put('r_picture', OB.picture(80.0, 60.0, 'tree').at(c, Rw))
    R.setups = {
        'A': dict(note='behind and right of the customer (turned 20 deg, set left), the teller clear behind the glass', target=[-20.0, 132.0, 70.0], yaw=16.0, pitch=10.0, dist=760.0, f=2400.0,
                  skip=['wall_f', 'f_*'], sun=[0.35, 1.0, -0.6]),
        'B': dict(note='reverse: over the teller\'s shoulder, the customer\'s front through the glass', target=[-50.0, 132.0, 40.0], yaw=194.0, pitch=6.0, dist=470.0, f=2300.0,
                  skip=['wall', 'b_*', 'outside'], sun=[-0.3, 1.0, 0.6]),          # (the street beyond the left windows would show through the doors)
        'wide': dict(note='the whole hall straight-on (the hall draws itself in)', target=[0.0, 140.0, 40.0], yaw=0.0, pitch=6.0, dist=900.0, f=2400.0,
                     skip=['wall_f', 'f_*'], sun=[0.35, 1.0, -0.6]),
        'cut_paper': dict(note='cut-in: the counter top at the gap (the statement on it)', target=[0.0, ch, 70.0], yaw=0.0, pitch=55.0, dist=130.0, f=2500.0,
                          skip=['wall_f', 'f_*', 'lights', 'shutter'], sun=[0.35, 1.0, -0.6]),
        'cut_slot': dict(note='cut-in: the deposit slot in the counter front', target=[200.0, 92.0, 48.0], yaw=0.0, pitch=4.0, dist=120.0, f=2500.0,
                         skip=['wall_f', 'f_*', 'lights'], sun=[0.35, 1.0, -0.6]),
        'cut_stamp': dict(note='cut-in: the counter top on the teller\'s side (the stamp, the statement), from above the glass', target=[-30.0, ch, 100.0], yaw=0.0, pitch=78.0, dist=140.0, f=2500.0,
                          skip=['wall_f', 'f_*', 'lights', 'shutter'], sun=[0.35, 1.0, -0.6]),
    }
    R.after['counter_top'] = 'counter_front'
    return R

def bank_shutter(k, L=604.0, top=196.0, bottom=110.0, gz=84.0):
    """the roller shutter coming down (k 0 = rolled up, 1 = closed on the counter): horizontal rounded slats with a
    bottom bar; a mesh to draw as an item in front of the glass"""
    yb = top - (top - bottom) * float(np.clip(k, 0, 1))
    if yb > top - 1.0: return None
    ms = []; y = top
    while y - 7.6 > yb:
        ms.append(S.prbox((0, y - 3.8, gz - 14.0), (L, 7.2, 1.6), corner=0.8, edge=0.7, axis=0, R=rot(0.06, 0, 0), label=OB.METAL)); y -= 7.6
    ms.append(S.prbox((0, yb + 3.0, gz - 14.0), (L, 6.0, 3.4), corner=1.4, edge=1.2, axis=0, label=OB.DARK))
    return merge(*ms)


# ====================================================================== the wedding hall corner (B2)
def banquet_table(r=80.0, h=76.0):
    """a round banquet table with a white cloth falling in soft folds to the floor (origin on the floor, centre)"""
    n = 48; th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    prof = [(0, 0.0), (r + 6.4, 0.0), (r + 7.0, 1.2), (r + 4.0, h * 0.55), (r + 2.2, h - 4.0), (r + 0.6, h - 0.8), (r - 2.0, h + 0.4), (0, h + 0.4)]   # bottom up (outward normals)
    cloth = S.plathe2(prof, label=OB.WHITE, n=n)
    V, N, T, I = cloth; V = V.copy()
    a = np.arctan2(V[:, 2], V[:, 0]); rr = np.hypot(V[:, 0], V[:, 2])
    hang = np.clip((h - 4.0 - V[:, 1]) / (h - 4.0), 0, 1)                   # the folds grow towards the floor
    wob = 1.0 + 0.035 * hang * np.sin(a * 14.0)
    V[:, 0] *= wob; V[:, 2] *= wob
    return (V, N, T, I)

def banquet_chair(seat_h=46.0):
    """a banquet chair in a fitted cover with a sash bow at the back (sitter faces -z; origin on the floor). {'seat', 'back'}"""
    seat = [S.prbox((0, seat_h / 2, 0), (44.0, seat_h, 44.0), corner=4.0, edge=3.0, axis=1, label=OB.WHITE)]          # the cover falls to the floor
    seat.append(S.prbox((0, seat_h + 2.0, -1.0), (45.0, 5.0, 45.0), corner=6.0, edge=2.6, axis=1, label=OB.LIGHT))   # the cushion
    back = [S.prbox((0, seat_h + 26.0, 20.0), (43.0, 52.0, 6.0), corner=10.0, edge=3.0, axis=2, R=rot(-0.10, 0, 0), label=OB.WHITE)]
    back.append(S.prbox((0, seat_h + 14.0, 23.6), (44.5, 8.0, 1.8), corner=1.0, edge=0.8, axis=2, R=rot(-0.10, 0, 0), label=OB.SOFT))   # sash band
    for sx in (-1, 1):                                    # the bow
        back.append(S.pball((sx * 6.0, seat_h + 14.5, 25.0), (6.5, 4.2, 2.0), label=OB.SOFT, n=10))
        back.append(S.prbox((sx * 3.5, seat_h + 4.0, 25.2), (3.2, 16.0, 1.0), corner=1.2, edge=0.4, axis=2, R=rot(0, 0, sx * 0.18), label=OB.SOFT))
    back.append(S.pball((0, seat_h + 14.5, 25.4), (2.6, 2.6, 1.8), label=OB.SOFT, n=8))
    return dict(seat=merge(*seat), back=merge(*back))

def rice_pot(r=30.0, h=45.0, rice=True):
    """a big round cooking pot (60 cm wide x 45 high): a rounded base, straight sides, a rolled rim, two loop handles,
    rice heaped inside"""
    prof = [(0, 0), (r - 4.0, 0), (r - 0.6, 1.6), (r, 5.0), (r, h - 3.0), (r + 1.3, h - 1.2), (r + 1.0, h + 0.4), (r - 0.6, h + 0.2), (r - 1.2, h - 2.0), (r - 1.2, 6.0), (0, 6.0)]
    ms = [S.plathe2(prof, label=OB.METAL, n=40)]
    for sx in (-1, 1):
        pts = [(sx * (r - 0.5), h - 9.0, -7.0), (sx * (r + 6.0), h - 7.5, -6.0), (sx * (r + 7.5), h - 6.0, 0.0), (sx * (r + 6.0), h - 7.5, 6.0), (sx * (r - 0.5), h - 9.0, 7.0)]
        ms.append(S.ptube(pts, 1.5, label=OB.METAL, n=8))
    if rice: ms.append(S.pball((0, h - 4.0, 0), (r - 2.5, 7.0, r - 2.5), label=OB.WHITE, n=24))
    return OB.Obj(merge(*ms), 'rice_pot', anchors=dict(rice=(0, h + 2.5, 0), rim=(r, h, 0)), size=(2 * r, h, 2 * r))

def ladle(L=45.0):
    """a serving ladle lying along +x from its bowl at the origin: a deep round bowl, a long round handle with a hooked end"""
    bowl = S.plathe2([(0, -4.5), (3.0, -4.2), (5.2, -2.8), (6.2, -0.6), (6.4, 0.0), (6.0, 0.1), (5.6, -0.4), (4.7, -2.4), (2.6, -3.6), (0, -3.9)], label=OB.METAL, n=24)
    hd = S.ptube([(6.0, 0.0, 0), (12.0, 3.0, 0), (L - 4.0, 9.0, 0), (L, 8.0, 0), (L + 1.5, 6.0, 0)], 0.75, label=OB.METAL, n=8)
    return OB.Obj(merge(bowl, hd), 'ladle', anchors=dict(grip=(L - 10.0, 7.8, 0.0), bowl=(0, -2.0, 0)), size=(L, 10.0, 12.0),
                  prims=[('cap', (6.0, 0.0, 0), (12.0, 3.0, 0), 0.75), ('cap', (12.0, 3.0, 0), (L - 4.0, 9.0, 0), 0.75), ('cap', (L - 4.0, 9.0, 0), (L, 8.0, 0), 0.75),
                         ('ell', (0, -2.2, 0), (6.4, 2.6, 6.4))])                     # v13: what fingers touch

def chafing_dish(w=52.0, d=34.0):
    ms = [S.prbox((0, 7.0, 0), (w, 10.0, d), corner=7.0, edge=2.6, axis=1, label=OB.METAL)]
    ms.append(S.pball((0, 12.0, 0), (w / 2 - 1.0, 6.0, d / 2 - 1.0), label=OB.METAL, n=18))
    ms.append(S.ptube([(-5.0, 18.0, 0), (-3.0, 20.5, 0), (3.0, 20.5, 0), (5.0, 18.0, 0)], 0.9, label=OB.METAL, n=8))
    for sx in (-1, 1): ms.append(S.ptube([(sx * (w / 2 - 4), 2.0, -d / 2 + 4), (sx * (w / 2 - 4), 0.0, -d / 2 + 4)], 0.8, label=OB.METAL, n=6))
    return merge(*ms)

def drapes(room, g, at, x0, x1, top, inward=-1.0, k=7.0):
    """soft draped fabric along a back wall from near the ceiling to the floor, with a swag along the top"""
    ms = []; x = x0; i = 0
    while x < x1:
        ms.append(S.prbox((x, top / 2, at + inward * (4.0 + 2.6 * (i % 2))), (k * 1.25, top, 5.0), corner=2.8, edge=2.5, axis=1, label=0)); x += k; i += 1
    room.add(g, merge(*ms), 'curtain')
    sw = []
    for xs in np.arange(x0, x1, 140.0):                   # swags: soft loops along the top
        pts = [(xs + u * 140.0, top - 6.0 - 26.0 * math.sin(math.pi * u), at + inward * 11.0) for u in np.linspace(0, 1, 12)]
        sw.append(S.ptube(pts, 4.0, label=0, n=10))
    room.add(g, merge(*sw), 'shade')

def wedding_hall():
    """B2 - 8 m wide x 6 m deep x 3.5 m high. Drapes along the back wall; two round tables (1.6 m, white cloths) at x
    -200 (2 m from the left wall, the far one, z +80 - the uncle sits there) and x +50 (4.5 m, z -10), 4 seated guests
    each in covered chairs, facing their table; the buffet table (2 x 0.8 m, rounded corners, long side towards the
    guests) at x +280 (6.8 m) with the big rice pot, a ladle, chafing dishes and a stack of plates; the server stands
    behind it facing the guests. Seats: tableA0..3 (far table), tableB0..3. Anchors: server, pot_rice, ladle, plates,
    man (where the man stands, centre-left)."""
    R = Room('wedding', 800.0, 600.0, 350.0); w2, d2 = 400.0, 300.0
    shell(R)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    trim(R, 'wall_l', 'x', -w2, -d2, d2, 1); trim(R, 'wall_r', 'x', w2, -d2, d2, -1)
    drapes(R, 'b_drapes', d2, -w2, w2, 330.0)
    for (x, z) in ((-160.0, 40.0), (160.0, 40.0)): ceiling_light(R, 'lights', x, z)
    # string lights hanging in loops across the drapes
    bulbs = []
    for xs in np.arange(-w2 + 20, w2 - 20, 120.0):
        pts = [(xs + u * 120.0, 285.0 - 22.0 * math.sin(math.pi * u), d2 - 16.0) for u in np.linspace(0, 1, 9)]
        bulbs.append(S.ptube(pts, 0.4, label=OB.DARK, n=6))
        for u in np.linspace(0.1, 0.9, 5): bulbs.append(S.pball((xs + u * 120.0, 285.0 - 22.0 * math.sin(math.pi * u) - 2.0, d2 - 16.0), 1.6, label=OB.LIT, n=8))
    R.add('b_lights', merge(*bulbs))
    plant(R, 'b_plant', -w2 + 40.0, d2 - 50.0, s=1.4, seed=13)
    # --- the tables, chairs, place settings
    for tn, (tx, tz) in (('A', (-200.0, 80.0)), ('B', (50.0, -10.0))):
        R.add('table' + tn, place(banquet_table(), (tx, 0, tz)))
        ctr = np.array([tx, 0, tz])
        vase = merge(S.plathe2([(0, 0), (6.0, 0), (6.5, 1.0), (5.0, 12.0), (3.4, 20.0), (4.2, 24.0), (0, 24.0)], label=OB.GLASS, n=20),
                     *[S.pball((math.cos(a_) * 5.5, 27.0 + 3.0 * math.sin(a_ * 3), math.sin(a_) * 5.5), 4.4, label=[OB.SOFT, OB.LIGHT, OB.MID][k_ % 3], n=10) for k_, a_ in enumerate(np.linspace(0, 2 * math.pi, 7, endpoint=False))])
        R.add('table' + tn, place(vase, ctr + np.array([0, 76.4, 0])))
        for k in range(4):
            ang = math.radians(45.0 + 90.0 * k)
            dvec = np.array([math.cos(ang), 0, math.sin(ang)])           # from the table centre out to the chair
            cp = ctr + dvec * 108.0
            face = -dvec                                                  # the sitter faces the table
            Rc = Ry(math.degrees(math.atan2(-face[0], -face[2])) + 180.0) if False else None
            yaw = math.degrees(math.atan2(face[0], face[2]))               # chair local -z must point along `face`
            Rc = Ry(180.0 - yaw) if False else Ry(-(yaw + 180.0))
            if np.linalg.norm(Rc @ np.array([0, 0, -1.0]) - face) > 1e-3: Rc = Ry(yaw + 180.0)
            ch_ = banquet_chair()
            R.add('chair%s%d_seat' % (tn, k), place(ch_['seat'], cp, Rc)); R.add('chair%s%d_back' % (tn, k), place(ch_['back'], cp, Rc))
            R.seats['table%s%d' % (tn, k)] = dict(p=(cp + Rc @ np.array([0, 48.0, 3.0])).tolist(), dir=face.tolist(), y=48.0,
                                                  on=['chair%s%d_seat' % (tn, k)], back=['chair%s%d_back' % (tn, k)])
            pl = OB.plate(13.0).at(ctr + dvec * 58.0 + np.array([0, 76.4, 0]))
            R.put('table' + tn, pl)
            gl = OB.glass(h=13.0, r=3.2, fill=0.5).at(ctr + dvec * 58.0 + Ry(-60) @ dvec * 0 + np.cross([0, 1.0, 0], dvec) * 17.0 + np.array([0, 76.4, 0]))
            R.put('table' + tn, gl)
    # --- the buffet: long side towards the guests (the server behind it at +x)
    bx, bz = 280.0, 40.0
    top = 78.0
    bt = [S.prbox((bx, top - 1.5, bz), (80.0, 3.0, 200.0), corner=6.0, edge=1.4, axis=1, label=OB.WHITE),
          S.prbox((bx, (top - 3.0) / 2, bz), (82.0, top - 3.0, 202.0), corner=6.0, edge=2.0, axis=1, label=OB.WHITE)]   # cloth to the floor
    for k in range(9): bt.append(S.prbox((bx - 41.5, (top - 6) / 2, bz - 92.0 + k * 23.0), (1.6, top - 8, 9.0), corner=1.6, edge=0.7, axis=1, label=OB.LIGHT))   # pleats on the guests' side
    R.add('buffet', merge(*bt))
    pot = rice_pot().at((bx, top, bz + 30.0)); R.put('buffet_pot', pot); R.anchors['pot_rice'] = pot.pt('rice')
    ld = ladle().at((bx + 12.0, top + 48.0, bz + 30.0), rot(0, 0, -0.5) @ Ry(-90)); R.anchors['ladle'] = ld.c
    R.put('buffet_ladle', ld)                                            # v13: its own group (skip it when the server holds it)
    R.add('buffet', place(chafing_dish(), (bx, top, bz - 45.0), Ry(90))); R.add('buffet', place(chafing_dish(), (bx, top, bz - 88.0), Ry(90)))
    for k in range(8): R.add('buffet', OB.plate(13.0).at((bx - 14.0, top + k * 1.15, bz + 82.0)).mesh)
    R.anchors['plates'] = np.array([bx - 14.0, top + 9.2, bz + 82.0])
    R.after['buffet_pot'] = 'buffet'; R.after['buffet_ladle'] = 'buffet_pot'
    R.anchors['server'] = np.array([bx + 70.0, 0, bz + 30.0]); R.anchors['server_dir'] = np.array([-1.0, 0, 0])
    R.anchors['man'] = np.array([-70.0, 0, -150.0])
    R.anchors['buffet_front'] = np.array([bx - 70.0, 0, bz + 30.0])
    # --- the front wall (not seen in the wide; for completeness)
    plant(R, 'f_plant', w2 - 50.0, -d2 + 50.0, s=1.2, seed=33)
    R.setups = {
        'A': dict(note='wide straight-on: two round tables, the buffet on the right', target=[40.0, 118.0, 30.0], yaw=0.0, pitch=8.0, dist=980.0, f=2400.0,
                  skip=['wall_f', 'f_*'], sun=[0.35, 1.0, -0.6]),
        'cut_plate': dict(note='cut-in: the plate held over the rice pot at the buffet (from the guests\' side)', target=[bx - 30.0, top + 38.0, bz + 30.0], yaw=70.0, pitch=24.0, dist=190.0, f=2500.0,
                          skip=['wall_f', 'f_*', 'lights'], sun=[0.35, 1.0, -0.6]),
    }
    return R


# ====================================================================== the supermarket aisle (B3)
def shelf_unit(L=960.0, h=200.0, d=50.0, shelves=5, seed=5):
    """a long gondola shelf unit against a wall (front faces -z; origin on the floor under its middle, back at z = +d/2):
    a rounded kick plinth, a back panel, uprights every 120 cm, five shelves with rounded front edges and a thin
    label strip each, stocked with rounded boxes, cans and bottles (no words). Returns {'unit', 'stock', 'bottles'}"""
    rg = np.random.default_rng(seed); U, St, Bt = [], [], []
    def long_(cx, y, z, size, **kw):                       # long thin parts in 120 cm sections (one 9.6 m sliver splits into millions of pieces when drawn close)
        n_ = max(1, int(math.ceil(size[0] / 120.0))); sw = size[0] / n_
        return [S.prbox((cx - size[0] / 2 + sw * (k + 0.5), y, z), (sw + 0.02, size[1], size[2]), **kw) for k in range(n_)]
    U += long_(0, 6.0, -2.0, (L, 12.0, d - 4), corner=2.0, edge=1.6, axis=1, label=OB.DARK)
    U += long_(0, h / 2, d / 2 - 1.5, (L, h, 3.0), corner=1.0, edge=0.8, axis=2, label=OB.LIGHT)
    for x in np.arange(-L / 2, L / 2 + 1, 120.0): U.append(S.prbox((x, h / 2, d / 2 - 6.0), (4.0, h, 8.0), corner=1.2, edge=1.0, axis=0, label=OB.METAL))
    U += long_(0, h + 3.0, 0, (L + 4, 6.0, d + 2), corner=2.0, edge=1.8, axis=1, label=OB.LIGHT)
    ys = [12.0 + k * (h - 26.0) / (shelves - 1) for k in range(shelves)]
    for y in ys:
        U += long_(0, y, -1.0, (L - 2, 2.4, d - 2), corner=1.0, edge=1.0, axis=1, label=OB.LIGHT)
        U += long_(0, y - 1.0, -d / 2 + 0.4, (L - 2, 4.2, 1.4), corner=0.7, edge=0.6, axis=2, label=OB.WHITE)     # the label strip
        for xt in np.arange(-L / 2 + 20, L / 2 - 20, 60.0 + rg.uniform(0, 30)):                                               # little blank tags
            U.append(S.pslab((xt, y - 1.0, -d / 2 - 0.4), (5.0, 3.0, 0.2), corner=0.6, edge=0.05, label=OB.CARD))
    for si, y in enumerate(ys[:-1] + [ys[-1]]):
        top = (ys[si + 1] if si + 1 < len(ys) else h) - y - 4.0
        x = -L / 2 + 3.0
        kind = rg.integers(0, 3)
        while x < L / 2 - 8.0:
            if rg.random() < 0.12: kind = rg.integers(0, 3)
            if kind == 0:                                 # boxes, front-facing, in a row of the same size
                bw = rg.uniform(9, 16); bh = min(top - 2, rg.uniform(14, 30)); bd = rg.uniform(6, 12); lab = [OB.LIGHT, OB.MID, OB.SOFT, OB.WHITE][rg.integers(0, 4)]
                for _ in range(rg.integers(2, 6)):
                    if x + bw > L / 2 - 3: break
                    St.append(S.prbox((x + bw / 2, y + 1.2 + bh / 2, -d / 2 + 4 + bd / 2), (bw - 0.8, bh, bd), corner=1.2, edge=0.8, axis=1, label=lab, n=3, m=2))
                    St.append(S.pslab((x + bw / 2, y + 1.2 + bh * 0.62, -d / 2 + 3.9), (bw * 0.6, bh * 0.3, 0.1), corner=1.0, edge=0.05, label=OB.WHITE)); x += bw
            elif kind == 1:                               # cans
                r = rg.uniform(3.2, 4.4); ch = min(top - 2, r * rg.uniform(2.4, 3.2)); lab = [OB.METAL, OB.MID, OB.SOFT][rg.integers(0, 3)]
                for _ in range(rg.integers(3, 8)):
                    if x + 2 * r > L / 2 - 3: break
                    St.append(S.plathe2([(0, 0), (r - 0.4, 0), (r, 0.5), (r, ch - 0.5), (r - 0.4, ch), (0, ch)], (x + r, y + 1.2, -d / 2 + 4 + r), label=lab, n=12)); x += 2 * r + 0.3
            else:                                         # bottles (a navy shine)
                r = rg.uniform(2.8, 3.6); bh = min(top - 2, rg.uniform(20, 30)); drinks_ = rg.random() < 0.4
                for _ in range(rg.integers(3, 7)):
                    if x + 2 * r > L / 2 - 3: break
                    prof_ = [(0, 0.4), (r - 0.4, 0.0), (r, 0.8), (r, bh * 0.30), (r, bh * 0.62), (r * 0.8, bh * 0.76), (r * 0.42, bh * 0.86), (1.1, bh * 0.9), (1.1, bh), (0, bh)]
                    if drinks_: labs_ = [OB.GLASS] * 2 + [OB.LIQUID] + [OB.GLASS] * 4 + [OB.MID] * 2             # a drink in the lower third, clear glass above it
                    else: labs_ = [OB.LIGHT] * 7 + [OB.MID] * 2                                                       # plastic bottles (washing-up liquid, shampoo)
                    Bt.append(S.plathe2(prof_, (x + r, y + 1.2, -d / 2 + 4 + r), labels=labs_, n=10)); x += 2 * r + 0.4
            x += rg.uniform(1.0, 5.0)
    return dict(unit=merge(*U), stock=St, bottles=Bt)

def strip_light(L=240.0):
    return merge(S.prbox((0, 0, 0), (L, 4.0, 16.0), corner=2.0, edge=1.8, axis=0, label=OB.LIGHT), S.prbox((0, -2.2, 0), (L - 6, 0.6, 12.0), corner=1.6, edge=0.3, axis=0, label=OB.LIT))

def floor_shine_hook(room, x0, x1, z_wall, tag='fs', a=0.10):
    """a polished floor: soft navy reflections of the shelves, smeared towards the camera (supermarket)"""
    import cv2
    def hook(ink, cam):
        Hh, Ww = ink.H, ink.W
        P = np.array([[x0, 0.1, z_wall - 30.0], [x1, 0.1, z_wall - 30.0], [x1, 0.1, z_wall - 190.0], [x0, 0.1, z_wall - 190.0]])
        xy, z = cam.proj(P)
        if (z < 25).any(): return
        m = np.zeros((Hh, Ww), np.uint8); cv2.fillPoly(m, [np.round(xy).astype(np.int32)], 1)
        yy, xx = np.mgrid[0:Hh, 0:Ww].astype(np.float32)
        rs = np.random.default_rng(7); st = np.zeros((Hh, Ww), np.float32)
        span = max(10.0, float(xy[:, 0].max() - xy[:, 0].min()))
        for k in range(26):
            cx = xy[:, 0].min() + rs.uniform(0, 1) * span; wd = rs.uniform(4, 22) * Ww / 1920.0
            st += np.exp(-((xx - cx) / wd) ** 2) * rs.uniform(0.3, 1.0)
        top = float(xy[:2, 1].min()); bot = float(xy[2:, 1].max())
        fade = np.clip(1.0 - (yy - top) / max(1.0, bot - top), 0, 1) ** 1.6
        wa = cv2.GaussianBlur(m * np.clip(st, 0, 1) * fade * a, (0, 0), 2.0)
        ink.WA = np.maximum(ink.WA, wa.astype(ink.WA.dtype))
    return hook

def supermarket():
    """B3 - 10 m wide x 4 m deep x 3 m high. One long shelf unit along the back wall (five shelves, stocked, no words);
    a shiny tiled floor; long strip lights; the aisle runs left-right in front of it (people walk in profile with their
    trolleys). Anchors: aisle_z (the walking line), left/right (where trolleys come in)."""
    R = Room('supermarket', 1000.0, 400.0, 300.0); w2, d2 = 500.0, 200.0
    shell(R, planks=False)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    R.hooks['floor'] = (lambda gh, fh: (lambda ink, cam: (gh(ink, cam), fh(ink, cam))))(grout_hook(R, 50.0, a=0.14), floor_shine_hook(R, -w2 + 20, w2 - 20, d2 - 25.0))
    su = shelf_unit(L=960.0, h=200.0, d=50.0)
    R.add('shelves', place(su['unit'], (0, 0, d2 - 25.0)))
    for part, lst in (('stock', su['stock']), ('bottles', su['bottles'])):          # in four sections along the unit (smaller groups draw lighter)
        for q in range(4):
            sel = [m for m in lst if -480.0 + q * 240.0 <= float(np.asarray(m[0])[:, 0].mean()) < -480.0 + (q + 1) * 240.0 + (1 if q == 3 else 0)]
            if sel: R.add('shelf_%s%d' % (part, q), place(merge(*sel), (0, 0, d2 - 25.0))); R.after['shelf_%s%d' % (part, q)] = 'shelves'
    for x in (-360.0, -120.0, 120.0, 360.0):
        for z in (40.0, -80.0): R.add('lights', place(strip_light(), (x, R.h - 6.0, z)))
    # a hanging aisle sign (blank: no words) and wall graphics above the shelves
    R.add('b_sign', merge(S.ptube([(-40.0, R.h, 60.0), (-40.0, 250.0, 60.0)], 0.4, label=OB.METAL, n=6), S.ptube([(40.0, R.h, 60.0), (40.0, 250.0, 60.0)], 0.4, label=OB.METAL, n=6),
                          S.prbox((0, 240.0, 60.0), (110.0, 26.0, 2.4), corner=6.0, edge=1.0, axis=2, label=OB.SOFT)))
    R.anchors['aisle_z'] = 70.0; R.anchors['left'] = np.array([-w2 + 40.0, 0, 70.0]); R.anchors['right'] = np.array([w2 - 40.0, 0, 70.0])
    R.anchors['shelf_front_z'] = d2 - 50.0
    R.setups = {
        'A': dict(note='wide straight-on: the aisle, people in profile', target=[0.0, 112.0, 90.0], yaw=0.0, pitch=4.0, dist=980.0, f=2400.0, skip=['wall_f'], sun=[0.3, 1.0, -0.6]),
        'mid': dict(note='mid on the two men at the trolleys', target=[0.0, 118.0, 70.0], yaw=0.0, pitch=4.0, dist=470.0, f=2400.0, skip=['wall_f', 'wall_l', 'wall_r'], sun=[0.3, 1.0, -0.6]),   # (side walls out of frame: they pass right by the camera)
    }
    return R


# ====================================================================== the hospital waiting room (B4)
def beam_seats(n=4, pitch=56.0, seat_h=45.0):
    """joined waiting-room seats: moulded plastic shells with rounded backs on a metal beam with two T-legs (sitters
    face -z; origin on the floor under the middle). Returns (mesh, [seat centres local])"""
    ms = []; L = n * pitch
    ms += [S.prbox((x0, seat_h - 9.0, 2.0), (L / 2 + 0.02, 5.0, 6.0), corner=1.5, edge=1.4, axis=0, label=OB.METAL) for x0 in (-L / 4, L / 4)]
    for sx in (-1, 1):
        x = sx * (L / 2 - pitch * 0.6)
        ms.append(S.ptube([(x, 1.0, 2.0), (x, seat_h - 9.0, 2.0)], 2.4, label=OB.METAL, n=10))
        ms.append(S.prbox((x, 1.2, 2.0), (6.0, 2.4, 52.0), corner=2.4, edge=1.1, axis=1, label=OB.METAL))
    cs = []
    for k in range(n):
        x = -L / 2 + pitch * (k + 0.5)
        ms.append(S.prbox((x, seat_h - 2.0, -2.0), (pitch - 6.0, 4.0, 44.0), corner=10.0, edge=1.8, axis=1, R=rot(-0.05, 0, 0), label=OB.SOFT))   # seat pan
        ms.append(S.prbox((x, seat_h + 22.0, 20.0), (pitch - 8.0, 42.0, 3.4), corner=12.0, edge=1.6, axis=2, R=rot(-0.17, 0, 0), label=OB.SOFT))  # back shell
        ms.append(S.prbox((x, seat_h + 1.0, 18.0), (pitch - 10.0, 8.0, 3.0), corner=3.0, edge=1.2, axis=2, R=rot(0.6, 0, 0), label=OB.SOFT))      # the curve between
        if 0 < k < n:
            pass
        cs.append(np.array([x, seat_h, 0.0]))
    for k in range(1, n):                                 # armrests between seats
        x = -L / 2 + pitch * k
        ms.append(S.ptube([(x, seat_h - 6.0, 10.0), (x, seat_h + 16.0, 8.0), (x, seat_h + 18.0, -10.0), (x, seat_h + 12.0, -18.0)], 1.3, label=OB.METAL, n=8))
    return merge(*ms), cs

def water_cooler():
    """a water cooler: a rounded cabinet, a drip tray, two taps, the big upturned bottle on top (water, navy), a cup tube"""
    ms = [S.prbox((0, 50.0, 0), (32.0, 100.0, 32.0), corner=5.0, edge=3.2, axis=1, label=OB.LIGHT)]
    ms.append(S.prbox((0, 70.0, -16.6), (22.0, 16.0, 1.4), corner=3.0, edge=0.6, axis=2, label=OB.MID))           # the recess
    ms.append(S.prbox((0, 63.0, -18.5), (20.0, 1.6, 6.0), corner=1.4, edge=0.7, axis=1, label=OB.METAL))         # drip tray
    for sx in (-1, 1): ms.append(S.pcyl((sx * 5.0, 75.0, -18.0), 1.4, 2.6, label=[OB.SOFT, OB.LIGHT][sx > 0], n=10))
    prof = [(0, 100.0), (4.5, 100.0), (4.5, 104.0), (13.0, 110.0), (14.0, 114.0), (14.0, 140.0), (13.0, 144.0), (0, 145.0)]
    ms.append(S.plathe2(prof, labels=[OB.GLASS, OB.GLASS, OB.LIQUID, OB.LIQUID, OB.LIQUID, OB.GLASS, OB.GLASS], n=26))
    ms.append(S.ptube([(17.5, 30.0, 0), (17.5, 75.0, 0)], 3.6, label=OB.LIGHT, n=12))
    return merge(*ms)

def vending_machine():
    """a vending machine (front faces -z; origin on the floor): a rounded cabinet, a big glass front (navy shine) with
    five rows of snacks in coils, a keypad, the pick-up flap"""
    w, h, d = 82.0, 182.0, 76.0
    ms = [S.prbox((0, h / 2, 0), (w, h, d), corner=6.0, edge=3.0, axis=1, label=OB.DARK)]
    ms.append(S.prbox((-8.0, 108.0, -d / 2 - 0.2), (60.0, 132.0, 1.0), corner=4.0, edge=0.4, axis=2, label=OB.LIGHT))      # the lit inside
    rg = np.random.default_rng(3)
    for row in range(5):
        y = 56.0 + row * 25.0
        ms.append(S.prbox((-8.0, y, -d / 2 - 2.0), (58.0, 1.4, 6.0), corner=0.6, edge=0.6, axis=1, label=OB.METAL))
        for k in range(5):
            x = -8.0 - 23.0 + k * 11.5; lab = [OB.SOFT, OB.MID, OB.WHITE, OB.LIGHT][rg.integers(0, 4)]
            ms.append(S.prbox((x, y + 8.0, -d / 2 - 4.0), (8.6, 13.0, 3.6), corner=2.0, edge=1.0, axis=2, label=lab, n=3, m=2))
    # (the glass front itself is drawn see-through by the room: vending_glass())
    ms.append(S.prbox((30.0, 118.0, -d / 2 - 0.6), (14.0, 26.0, 1.6), corner=2.0, edge=0.6, axis=2, label=OB.MID))       # keypad
    for r_ in range(4):
        for c_ in range(3): ms.append(S.prbox((26.0 + c_ * 4.0, 126.0 - r_ * 5.0, -d / 2 - 1.6), (3.0, 3.6, 0.8), corner=0.8, edge=0.3, axis=2, label=OB.LIGHT))
    ms.append(S.prbox((-8.0, 24.0, -d / 2 - 0.8), (56.0, 20.0, 2.0), corner=3.0, edge=0.8, axis=2, label=OB.BLACK))      # pick-up flap
    return merge(*ms)

def hospital():
    """B4 - 7 m wide x 5 m deep x 3 m high. A row of four joined plastic seats along the back wall; a small table with
    magazines; a water cooler; a vending machine (glass front: navy) at right; a door to the right with a round window;
    the wall clock above the seats. Seats: wait0..3 (left to right). Straight-on medium."""
    R = Room('hospital', 700.0, 500.0, 300.0); w2, d2 = 350.0, 250.0
    shell(R, planks=False)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_f', 'z', -d2, -w2, w2, inward=1)
    wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    trim(R, 'wall', 'z', d2, -w2, w2, -1, gaps=[(185.0, 285.0)]); trim(R, 'wall_l', 'x', -w2, -d2, d2, 1)
    R.hooks['floor'] = grout_hook(R, 50.0, a=0.12)
    # a dado rail along the back wall (hospitals have one to stop chairs marking the wall)
    R.add('wall', merge(*[S.prbox((x0, 92.0, d2 - 1.5), (180.0 + 0.02, 6.0, 3.0), corner=1.4, edge=1.2, axis=0, label=OB.LIGHT) for x0 in (-260.0, -80.0, 100.0)]), 'trim')
    for (x, z) in ((-150.0, 0.0), (150.0, 0.0)): ceiling_light(R, 'lights', x, z)
    bs, cs = beam_seats(4)
    sx0 = -70.0; R.add('seats', place(bs, (sx0, 0, d2 - 50.0)))
    for k, c in enumerate(cs):
        p = np.array([sx0, 0, d2 - 50.0]) + c + np.array([0, 0, -2.0])
        R.seats['wait%d' % k] = dict(p=p.tolist(), dir=[0, 0, -1.0], y=45.0, on=['seats'], back=[])
    wall_clock(R, 'b_clock', 'z', d2, -1, sx0, 215.0, r=17.0, hour=10.0, minute=10.0); R.anchors['clock'] = np.array([sx0, 215.0, d2 - 2.0])
    # small table with magazines, left of the seats
    tb = [S.prbox((0, 46.0, 0), (60.0, 3.0, 40.0), corner=6.0, edge=1.4, axis=1, label=OB.WOOD)]
    tb.append(legs([(sx * 26.0, sz * 16.0) for sx in (-1, 1) for sz in (-1, 1)], 1.8, 1.4, 44.6, cls_label=OB.METAL))
    for k in range(4): tb.append(S.pslab((-12.0 + k * 9.0, 47.8 + k * 0.45, -2.0 + (k % 2) * 4.0), (21.0, 0.4, 28.0), corner=1.2, edge=0.1, R=Ry(-14.0 + k * 11.0), label=[OB.CARD, OB.SOFT, OB.LIGHT, OB.CARD][k]))
    R.add('table', place(merge(*tb), (-240.0, 0, d2 - 50.0)))
    R.add('cooler', place(water_cooler(), (-310.0, 0, d2 - 26.0)))
    Rv = Ry(8.0); pv = np.array([255.0, 0, d2 - 44.0])
    R.add('vending', place(vending_machine(), pv, Rv)); R.anchors['vending'] = np.array([255.0, 110.0, d2 - 90.0])
    R.hooks['vending'] = glass_pane_hook([(pv + Rv @ np.array([-39.0, 41.0, -45.0]), Rv @ np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 62.0, 134.0, 3.0, None)], tag='vmg', tint=0.08)
    # the door to the right (a round window in it)
    door(R, 'b_door', 'z', d2, -1, 235.0 - 300.0 + 300.0, knob_side=-1.0) if False else None
    door(R, 'r_door', 'x', w2, -1, -40.0, knob_side=1.0)
    c, Rw = _on_wall('x', w2, -1, -40.0, 150.0)
    R.add('r_door', place(merge(S.plathe2([(9.5, -1.0), (12.5, -1.0), (13.0, 0.0), (12.5, 1.0), (9.5, 1.0)], label=OB.METAL, n=30), S.pcyl((0, -0.4, 0), 9.6, 0.8, label=OB.GLASS, n=30)),
                          c + Rw @ np.array([0, 0, -3.5]), Rw @ rot(math.pi / 2, 0, 0)))
    c, Rw = _on_wall('z', d2, -1, -230.0, 175.0); R.put('b_board', OB.picture(70.0, 50.0, 'tree').at(c, Rw))
    plant(R, 'b_plant', 135.0, d2 - 30.0, s=1.0, seed=7)
    R.anchors['man_seat'] = 'wait1'
    R.setups = {
        'A': dict(note='straight-on medium: the joined seats, the clock above, the vending machine at right', target=[0.0, 112.0, 120.0], yaw=0.0, pitch=4.0, dist=700.0, f=2400.0,
                  skip=['wall_f'], sun=[0.3, 1.0, -0.6]),
        'half': dict(note='for the split screen: tighter on the seats and the clock', target=[-70.0, 118.0, 150.0], yaw=0.0, pitch=4.0, dist=520.0, f=2400.0,
                     skip=['wall_f', 'wall_l', 'wall_r'], sun=[0.3, 1.0, -0.6]),
    }
    return R

# ====================================================================== the stairwell (B5)
def stairwell():
    """B5 - a tall stairwell seen from the side: three flights zig-zagging up (each 12 steps of 17.5 x 28 cm, rounded
    nosings), landings between, a metal handrail on round posts, a window on the top landing (navy glass). The
    flights run along x; the camera looks along +z from the open side and rises with the climb. Anchors:
    flight0..2 (bottom-step start, top-step end), landing0..2."""
    R = Room('stairwell', 600.0, 300.0, 1000.0); w2, d2 = 300.0, 150.0
    shell(R, planks=False)
    wall(R, 'wall', 'z', d2, -w2, w2, inward=-1); wall(R, 'wall_l', 'x', -w2, -d2, d2, inward=1); wall(R, 'wall_r', 'x', w2, -d2, d2, inward=-1)
    rise, run, nst = 17.5, 28.0, 12; fw = 110.0
    lw = 120.0                                            # landing depth along x
    x_lo, x_hi = -w2 + lw, w2 - lw                        # flights run between the two landings
    y = 0.0; fl = []
    for k in range(3):
        dirx = 1.0 if k % 2 == 0 else -1.0
        x0 = x_lo if dirx > 0 else x_hi
        zc = 60.0 if k % 2 == 0 else -40.0                # alternate flights sit at different depths (the near one, then the far one)
        ms = []
        for s in range(nst):
            xs = x0 + dirx * (s * run + run / 2)
            ys = y + rise * (s + 1)
            ms.append(S.prbox((xs, ys - rise / 2 - 3.0, zc), (run + 2.0, rise + 6.0, fw), corner=1.5, edge=1.4, axis=2, label=OB.LIGHT))
            ms.append(S.prbox((xs + dirx * (-run / 2 + 1.0), ys + 0.4, zc), (4.0, 1.6, fw - 2), corner=0.8, edge=0.7, axis=2, label=OB.MID))   # nosing strip
        L_ = nst * run; H_ = nst * rise
        xm = x0 + dirx * L_ / 2; ang = math.atan2(H_, L_)
        ms.append(S.prbox((xm, y + H_ / 2 - 16.0, zc), (math.hypot(L_, H_), 12.0, fw), corner=2.0, edge=1.6, axis=2, R=rot(0, 0, dirx * ang), label=OB.LIGHT))   # the stringer underneath
        R.add('flight%d' % k, merge(*ms))
        # handrail on the open (camera) side: posts on every third step, a round rail
        rz = zc - fw / 2 + 4.0; rp = []
        for s in range(0, nst + 1, 3):
            xs = x0 + dirx * (s * run + (run / 2 if s < nst else 0)); ys = y + rise * min(s + 1, nst)
            rp.append(S.ptube([(xs, ys, rz), (xs, ys + 90.0, rz)], 1.6, label=OB.METAL, n=8))
        rp.append(S.ptube([(x0 + dirx * run / 2, y + rise + 90.0, rz), (x0 + dirx * (L_ - run / 2), y + H_ + 90.0, rz)], 2.2, label=OB.METAL, n=10))
        R.add('rail%d' % k, merge(*rp))
        R.anchors['flight%d' % k] = (np.array([x0 + dirx * run / 2, y + rise, zc]), np.array([x0 + dirx * (L_ - run / 2), y + H_, zc]))
        y += H_
        xl = x_hi + lw / 2 if dirx > 0 else x_lo - lw / 2
        R.add('landing%d' % k, S.prbox((xl, y - 8.0, 10.0), (lw, 16.0, 280.0), corner=2.0, edge=1.8, axis=1, label=OB.LIGHT))
        R.anchors['landing%d' % k] = np.array([xl, y, zc])
        fl.append(y)
    # the top landing's window (navy glass) and a light on each landing
    window(R, 'top_window', 'z', d2, -1, (x_hi + lw / 2) if 3 % 2 else (x_lo - lw / 2), fl[-1] + 140.0, w=90.0, h=110.0, curtains=False, blinds=False)
    for k, yy in enumerate(fl): ceiling_light(R, 'lights', [x_hi + lw / 2, x_lo - lw / 2, x_hi + lw / 2][k], 20.0) if False else None
    R.setups = {
        'A': dict(note='side view of the bottom flight (the camera rises with the climb: pass target/dist per frame)', target=[0.0, 120.0, 20.0], yaw=0.0, pitch=2.0, dist=760.0, f=2400.0,
                  skip=[], sun=[0.3, 1.0, -0.6]),
    }
    return R

ROOMS = {'living': living, 'office': office, 'bedroom': bedroom, 'bank': bank, 'wedding': wedding_hall, 'supermarket': supermarket, 'hospital': hospital, 'stairwell': stairwell}

# ====================================================================== shots in a room
def _turn_for(d):
    """A2.man(face=1, turn=...) so the person faces world direction d"""
    from draw3d import roty
    best = None
    for tn in np.arange(-180.0, 180.0, 0.5):
        v = roty(90.0 + tn) @ np.array([0, 0, 1.0])
        e = (v[0] - d[0]) ** 2 + (v[2] - d[2]) ** 2
        if best is None or e < best[0]: best = (e, tn)
    return float(best[1])

_ROOMC = {}
def shot(name, setup='A', key=None, room=None, target=None, yaw=None, pitch=None, dist=None, f=None, skip=None, **opts):
    """a Shot in a v12 room with one of its camera setups. Options override the setup's camera (target, yaw, pitch,
    dist, f) or add to what is left out (skip=[...]); other options go to the room builder (tv_on=False, ...)."""
    from vframe import Shot, Cam, W, H, OB0
    ck = (name, tuple(sorted(opts.items())))
    if room is None:
        if ck not in _ROOMC: _ROOMC[ck] = ROOMS[name](**opts)
        room = _ROOMC[ck]
    su = dict(room.setups[setup])
    cam = Cam(W, H, target=tuple(target if target is not None else su['target']), yaw=su['yaw'] if yaw is None else yaw, pitch=su['pitch'] if pitch is None else pitch,
              dist=su['dist'] if dist is None else dist, f=su['f'] if f is None else f)
    pats = list(su.get('skip', [])) + list(skip or [])
    env = {g: v for g, v in room.env().items() if not any(fnmatch.fnmatch(g, p) for p in pats)}
    fw = cam.R[2]; layers = []; L = {}
    FIX = {'outside': -9000.0, 'f_outside': -9000.0, 'ceiling': -8000.0, 'floor': -7000.0, 'rug': -6500.0}
    sh = RoomShot.__new__(RoomShot)
    for g, (V, N, T, I) in env.items():
        dpt = float(np.median((V - cam.pos) @ fw))
        if g.startswith('wall'): lay = -8500.0 - dpt * 0.01
        elif g in FIX: lay = FIX[g]
        else: lay = -dpt
        kw = dict(crease_deg=40, minlen=8)
        if g.startswith('wall'): kw = dict(crease_deg=40, minlen=12, nosun=True)
        if g == 'floor': kw = dict(crease_deg=40, minlen=12, hatch=0.5, outline=False)
        if g in room.objs:
            kw['post'] = (lambda ink, cam_, g=g: [o.details(ink, cam_, sh.cache.get(sh.name + g), tag=g, shift=OB0) for o in room.objs[g]]); kw['static'] = True
        layers.append((lay, g, kw)); L[g] = lay
    for i_, (lay, g, kw) in enumerate(layers):            # the room's own overlays (glass shine, floor grout) right after their group
        if g in room.hooks:
            kw = dict(kw); prev = kw.get('after'); fn = room.hooks[g]
            def aft(ink, cam_, fn=fn, prev=prev):
                if prev: prev(ink, cam_)
                fn(ink, cam_)
            kw['after'] = aft; kw['static'] = True; layers[i_] = (lay, g, kw)
    for g, base in room.after.items():                    # e.g. curtains hang in front of their window whatever the camera
        if g in L and base in L:
            L[g] = L[base] + 0.5; layers = [(L[g] if g_ == g else l_, g_, k_) for (l_, g_, k_) in layers]
    Shot.__init__(sh, key or '%s_%s' % (name, setup), cam, env, layers, sun_dir=tuple(su.get('sun', (0.45, 1.0, -0.55))), auto=False)
    sh.room, sh.L, sh.setup, sh.ui = room, L, setup, {}
    # v12.1: contact shadows under everything standing on furniture, added right after whichever of the thing and the
    # surface it stands on is drawn last (so nothing drawn later paints over them, and they never darken the thing)
    hook = {}
    for g, V in room.rests:
        if g not in L: continue
        lo = float(V[:, 1].min()); (bx0, bz0), (bx1, bz1) = V[:, [0, 2]].min(0) - 2.0, V[:, [0, 2]].max(0) + 2.0
        cands = [g]
        for g2, (V2, _, _, _) in env.items():
            m = (V2[:, 1] > lo - 1.5) & (V2[:, 1] < lo + 0.2) & (V2[:, 0] > bx0) & (V2[:, 0] < bx1) & (V2[:, 2] > bz0) & (V2[:, 2] < bz1)
            if m.any(): cands.append(g2)
        gl = max(cands, key=lambda k: L[k])
        cs = contact_shadow(cam, sh.sdepth, V, W, H, sun=tuple(su.get('sun', (0.45, 1.0, -0.55))))
        hook[gl] = cs if gl not in hook else hook[gl] + cs
    if hook:
        new = []
        for (lay, g, kw) in sh.layers:
            if g in hook:
                kw = dict(kw); prev = kw.get('after'); img = hook[g]
                def aft(ink, cam_, img=img, prev=prev):
                    if prev: prev(ink, cam_)
                    add_contact(ink, img)
                kw['after'] = aft; kw['static'] = True
            new.append((lay, g, kw))
        sh.layers = new
    sh.contact = lambda V, tone=1.0: contact_shadow(cam, sh.sdepth, V, W, H, tone, sun=tuple(su.get('sun', (0.45, 1.0, -0.55))))
    return sh

def _rests_on_base(V):
    lo = V[:, 1].min()
    if lo < 15.0: return False                            # on the floor: the room's own shading grounds it
    B = V[V[:, 1] < lo + 0.6]
    ex = B[:, [0, 2]].max(0) - B[:, [0, 2]].min(0)
    return bool(ex.min() >= 2.5)                          # a real base (a picture hanging on a wall only touches along a thin edge)

def contact_shadow(cam, sdepth, V, W, H, tone=1.0, ycut=None, sun=(0.45, 1.0, -0.55)):
    """v12.1 (Mussy: "why is the phone and the cup not sitting on the table?"): a thing standing on a table needs a dark
    soft shadow where it touches, or it reads as floating - the sun map is far too coarse for a cup or a phone. Returns a
    float image (add it to ink.T): a dark core hugging the base and a wider soft falloff, only on pixels where the
    surface it stands on is what shows (not on the thing itself, not on anything in front)."""
    import cv2
    from shadow import unproject
    V = np.asarray(V, float); lo = float(V[:, 1].min())
    B = V[V[:, 1] < lo + 0.6][:, [0, 2]]
    hull = cv2.convexHull((B * 20).astype(np.float32)).reshape(-1, 2) / 20.0
    c = hull.mean(0); size = float(np.sqrt(max(cv2.contourArea(hull.astype(np.float32)), 1.0)))
    sx = np.array([sun[0], sun[2]], float); sx = -sx / (np.linalg.norm(sx) + 1e-9)          # the shadow leans away from the light
    def ring(grow, lean=0.0):
        d = hull - c; n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        P2 = c + d + d / n * grow + sx * lean
        q, _ = cam.proj(np.c_[P2[:, 0], np.full(len(P2), lo), P2[:, 1]]); return q
    q0 = ring(0.0); px = max(float(np.linalg.norm(cam.proj(np.array([[c[0], lo, c[1]], [c[0] + 1.0, lo, c[1]]]))[0][1] - cam.proj(np.array([[c[0], lo, c[1]]]))[0][0])), 0.3)   # pixels per cm there
    pad = int(size * 1.2 * px + 30)
    x0 = int(max(q0[:, 0].min() - pad, 0)); x1 = int(min(q0[:, 0].max() + pad, W)); y0 = int(max(q0[:, 1].min() - pad, 0)); y1 = int(min(q0[:, 1].max() + pad, H))
    out = np.zeros((H, W), np.float32)
    if x1 <= x0 + 2 or y1 <= y0 + 2: return out
    def poly(q, sig):
        m = np.zeros((y1 - y0, x1 - x0), np.float32); cv2.fillPoly(m, [np.round(q - [x0, y0]).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        return cv2.GaussianBlur(m, (0, 0), max(sig, 0.6))
    core = poly(ring(0.6), 0.55 * px)                                     # right at the base: dark
    soft = poly(ring(0.45 * size, 0.30 * size), 0.28 * size * px)       # spreads out on the side away from the light, and fades
    m = np.maximum(core * 0.9, soft * 0.5) * tone
    d = sdepth[y0:y1, x0:x1]; yy, xx = np.mgrid[y0:y1, x0:x1]
    ok = np.isfinite(d)
    vis = np.zeros_like(m)
    if ok.any():
        Pw = unproject(cam, xx[ok] + 0.5, yy[ok] + 0.5, d[ok])
        from matplotlib.path import Path as _P
        own = _P(hull).contains_points(Pw[:, [0, 2]], radius=0.05)        # never on the thing itself (a sheet of paper, a pad)
        vis[ok] = ((np.abs(Pw[:, 1] - lo) < 0.9) & ~own).astype(np.float32)      # the table top at the height the thing stands on
    out[y0:y1, x0:x1] = m * vis
    return out

def add_contact(ink, img):
    """put a contact_shadow image into the drawing: the dark part as a cast shadow, the soft part as graphite haze"""
    ink.C += np.clip(img - 0.35, 0, None) * 0.9
    ink.T += img * 0.9

def _shot_cls():
    from vframe import Shot, OB0, W as W_, H as H_
    import cv2 as cv2_
    class RoomShot(Shot):
        """a Shot in a v12 room: screens that change every frame, seats, layers by name"""
        def set_screen(self, name, draw):
            """what a screen of the room (e.g. 'tv', 'monitor') shows this frame: draw(surf), surf is 100 wide"""
            self.ui[name] = draw
        def seat(self, name, k=None, turn=0.0):
            """where and how a person sits: use as A2.man(anim, t, **sh.seat('sofa', 1))"""
            s = self.room.seats[name if k is None else '%s%d' % (name, k)]
            return dict(x=s['p'][0], z=s['p'][2], face=1.0, turn=_turn_for(s['dir']) + turn, seat=(s['y'], 1.0))
        def seat_layer(self, name, k=None):
            """the drawing layer of someone sitting on this seat, whatever the camera: ALWAYS use this for a seated person.
            They are drawn after what they sit ON (the seat cushions - or they look sunk inside the sofa), and after the
            backrest when the camera sees their front, before it when the camera is behind them."""
            s = self.room.seats[name if k is None else '%s%d' % (name, k)]
            on = [self.L[g] for g in s.get('on', []) if g in self.L]; back = [self.L[g] for g in s.get('back', []) if g in self.L]
            cam = self.cam; fwd = np.asarray(cam.t, float) - np.asarray(cam.pos, float)
            from_front = float(np.dot(np.asarray(s['dir'], float), fwd)) < 0.0
            if from_front or not back: return max(on + back) + 0.7
            lo, hi = max(on), min(back)
            if lo >= hi: raise ValueError('seat %s: from this camera the backrest is drawn before the seat - move the camera or split the furniture' % name)
            return (lo + hi) / 2.0
        def between(self, a, b):
            return (self.L[a] + self.L[b]) / 2.0
        def _screens(self, ink, cam, items):
            for name, draw in self.ui.items():
                if draw is None or name not in self.room.screens: continue
                g, obj = self.room.screens[name]
                ent = self.cache.get(self.name + g)
                if ent is None: continue
                (y0, y1, x0, x1), dc, _, pc = ent
                vis = (pc == OB0 + OB.LIT) & (dc <= self.sdepth[y0:y1, x0:x1] + 0.6)        # not behind other furniture
                for it in items:                                                             # not behind people and props
                    c = it.get('cache') or {}; e2 = c.get(it['tag'])
                    if e2 is None: continue
                    (a0, a1, b0, b1), d2, _, p2 = e2
                    ya, yb, xa, xb = max(y0, a0), min(y1, a1), max(x0, b0), min(x1, b1)
                    if yb <= ya or xb <= xa: continue
                    sub = vis[ya - y0:yb - y0, xa - x0:xb - x0]
                    sub &= ~((p2[ya - a0:yb - a0, xa - b0:xb - b0] >= 0) & (d2[ya - a0:yb - a0, xa - b0:xb - b0] < dc[ya - y0:yb - y0, xa - x0:xb - x0]))
                for d in obj.decals_for_screen():
                    s = UI.Surf(ink, cam, obj.w(d['quad']), size=d['size'], radius=d.get('radius', 0.0), mask=(y0, y1, x0, x1, vis), tag='scr' + name)
                    if not s.ok: continue
                    draw(s); s.finish(glare=True, final=True)
        def frame(self, f, t, items, under=None, over=None, rests=None, **kw):
            """rests: vertices of things the shot brings that are standing on furniture THIS frame (a phone before it is
            picked up, a cup after it is put down) - they get the same contact shadow as the room's own things"""
            def ov(ink, cam):
                if rests:
                    cover = np.zeros((H_, W_), bool)                               # never on a person or anything they hold
                    for it in items:
                        e2 = (it.get('cache') or {}).get(it['tag'])
                        if e2 is None: continue
                        (a0, a1, b0, b1), _, _, p2 = e2; cover[a0:a1, b0:b1] |= (p2 >= 0)
                    cv = cv2_.dilate(cover.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    for V in rests: add_contact(ink, self.contact(V) * (~cv))
                self._screens(ink, cam, items)
                if over: over(ink, cam)
            return Shot.frame(self, f, t, items, under=under, over=ov, **kw)
    return RoomShot

class _Lazy:
    def __getattr__(self, k): return getattr(_shot_cls(), k)
RoomShot = None
def _init():
    global RoomShot
    if RoomShot is None: RoomShot = _shot_cls()

_shot_inner = shot
def shot(*a, **k):
    _init(); return _shot_inner(*a, **k)
shot.__doc__ = _shot_inner.__doc__

if __name__ == '__main__':
    for nm in (sys.argv[1:] or list(ROOMS)):
        r = ROOMS[nm](); r.save(); print(nm, {g: sum(len(p[2]) for p in ps) for g, ps in r.G.items()})
