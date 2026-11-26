"""v12.2 props for "500 Friends" (storyboard Build List) - all rounded, full, real parts. Same conventions as objects.py:
x = width, y = up, z = depth; fronts face -z; things that stand or lie are built with their base on y = 0; things
held by a handle have the handle's middle at anchor 'handle'."""
import math
import numpy as np
import shapes as S
from shapes import merge, place, rot, I3
from objects import Obj, _decal, LIGHT, MID, DARK, SOFT, WHITE, FINE, GLASS, LIT, BLACK, METAL, WOOD, WOODD, FABRIC, PAPER, LIQUID, CARD, TAPE, KEY, BEZEL, PAPERB, PICT
import objects as OB
import ui as UI

def Ry(d): return rot(0, math.radians(d), 0)

def see_through(o, panes, tint=0.05, tag='gl'):
    """glass you can see through on a prop: panes in the object's own frame [(origin, u, v, w, h, r)], drawn after the
    object as a faint navy tint with shine streaks and polished edges (rooms.glass_pane_hook); whoever stands behind
    stays visible."""
    def pd(ink, cam, ob, panes=panes):
        import rooms
        P_ = [(ob.w(p[0]), ob.R @ np.asarray(p[1], float), ob.R @ np.asarray(p[2], float), p[3], p[4], p[5], None) for p in panes]
        rooms.glass_pane_hook(P_, tag=tag + ob.name, tint=tint)(ink, cam)
    o.post_draw = pd
    return o

def two_sided(V, Nn, T, front, back, thick=0.06):
    """a thin sheet seen from both sides: the back is its own copy of the vertices with the normals flipped (sharing
    the normals made the back side shade black)"""
    V = np.asarray(V, float); Nn = np.asarray(Nn, float); T = np.asarray(T, np.int64); n = len(V)
    Nu = Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12)
    return (np.vstack([V, V - Nu * thick]), np.vstack([Nn, -Nn]), np.vstack([T, T[:, ::-1] + n]), np.r_[np.full(len(T), front), np.full(len(T), back)])


# ------------------------------------------------------------------------------------------------ hand-held, small
def magnifier(r=6.5, L=13.0):
    """a magnifying glass (25 cm): a round metal rim with the glass (navy shine), a neck, a turned wooden handle.
    The handle runs down -y from the rim; anchor 'handle' = the middle of the grip, 'lens' = the glass's centre."""
    rim = S.plathe2([(r - 0.9, -0.7), (r + 0.4, -0.7), (r + 0.75, 0.0), (r + 0.4, 0.7), (r - 0.9, 0.7), (r - 0.9, -0.7)], label=METAL, n=40)
    rim = place(rim, (0, 0, 0), rot(math.pi / 2, 0, 0))
    lens = place(S.pcyl((0, -0.25, 0), r - 0.8, 0.5, edge=0.2, label=GLASS, n=40), (0, 0, 0), rot(math.pi / 2, 0, 0))
    neck = S.ptube([(0, -r - 0.4, 0), (0, -r - 2.6, 0)], 0.75, label=METAL, n=10)
    y0 = -r - 2.4
    hp = [(0, y0), (1.05, y0), (1.2, y0 - 0.6), (1.0, y0 - 1.3), (1.15, y0 - L * 0.5), (1.25, y0 - L + 1.2), (1.05, y0 - L + 0.2), (0.5, y0 - L), (0, y0 - L)]
    hd = S.plathe2([(x, y) for x, y in hp][::-1], label=WOODD, n=18)
    return Obj(merge(rim, lens, neck, hd), 'magnifier', anchors=dict(handle=(0, y0 - L * 0.55, 0), lens=(0, 0, 0)),
               prims=[('cap', (0, y0 - 1.0, 0), (0, y0 - L + 0.8, 0), 1.2), ('cyl', (0, 0, -0.7), (0, 0, 0.7), r + 0.75)], size=(2 * r + 1.5, 2 * r + L + 3, 1.5))

def piggy_bank(L=30.0, label='FRIENDS', tone=LIGHT):
    """a pale ceramic piggy bank (30 cm long, facing -x... no: its snout to +x), standing on four short legs: an egg
    body, a snout disc with two nostrils, ears, a curly tail, a coin slot on its back; the label printed on its side
    (facing -z). anchors: slot (the middle of the slot, on top), side (the label's centre)."""
    k = L / 30.0
    body = S.pball((0, 11.5 * k, 0), (14.0 * k, 10.5 * k, 10.0 * k), label=tone, n=26)
    snout = place(S.pcyl((0, 0, 0), 3.6 * k, 3.0 * k, edge=1.1 * k, label=tone, n=22), (13.0 * k, 12.5 * k, 0), rot(0, 0, -math.pi / 2))
    nos = [place(S.pcyl((0, 0, 0), 0.65 * k, 0.4, edge=0.15, label=DARK, n=10), (16.05 * k, 12.5 * k, sz * 1.2 * k), rot(0, 0, -math.pi / 2)) for sz in (-1, 1)]
    ears = [S.pball((8.5 * k, 20.0 * k, sz * 4.8 * k), (2.0 * k, 3.4 * k, 2.6 * k), R=rot(0.0, 0.0, -0.4) @ rot(sz * 0.35, 0, 0), label=tone, n=12) for sz in (-1, 1)]
    legs = [S.pcyl((sx * 7.5 * k, 0.0, sz * 5.0 * k), 2.2 * k, 3.5 * k, edge=0.8 * k, label=tone, n=14) for sx in (-1, 1) for sz in (-1, 1)]
    tail = S.ptube([(-13.6 * k, 13.0 * k, 0), (-15.6 * k, 14.2 * k, 0.8 * k), (-16.2 * k, 15.8 * k, -0.6 * k), (-15.2 * k, 16.4 * k, -1.2 * k), (-14.6 * k, 15.2 * k, -0.2 * k)], 0.55 * k, label=tone, n=8)
    slot = S.prbox((0, 21.95 * k, 0), (6.0 * k, 0.4, 0.9 * k), corner=0.45 * k, edge=0.15, axis=1, label=BLACK)
    eyes = [S.pball((10.6 * k, 16.0 * k, sz * 3.6 * k), 0.55 * k, label=DARK, n=8) for sz in (-1, 1)]
    def face(s):
        s.label(label, 50, s.h * 0.52, s.h * 0.62) if label else None
    w_, h_ = 15.0 * k, 5.6 * k
    zf = -10.0 * k * math.sqrt(max(0.0, 1 - 0.0)) + 0.25
    q = np.array([(-w_ / 2, 13.5 * k, zf - 0.0), (w_ / 2, 13.5 * k, zf - 0.0), (w_ / 2, 13.5 * k - h_, zf), (-w_ / 2, 13.5 * k - h_, zf)])
    q[:, 2] = -10.0 * k * np.sqrt(np.clip(1 - (q[:, 0] / (14.0 * k)) ** 2 - ((q[:, 1] - 11.5 * k) / (10.5 * k)) ** 2, 0, 1)) - 0.12
    o = Obj(merge(body, snout, *nos, *ears, *legs, tail, slot, *eyes), 'piggy_bank', anchors=dict(slot=(0, 22.0 * k, 0), side=(0, 11.5 * k, -10.0 * k)),
            prims=[('ell', (0, 11.5 * k, 0), (14.0 * k, 10.5 * k, 10.0 * k))], size=(32 * k, 22 * k, 20 * k))
    if label: o.decals = [_decal(q, (100.0, 100.0 * h_ / w_), face, label=tone)]
    return o

def badge(w=8.0, h=5.0):
    """a name badge: a rounded card in a clear sleeve with a clip on top (lies in the x-y plane, faces -z)"""
    ms = [S.pslab((0, 0, 0), (w, h, 0.25), corner=0.7, edge=0.1, label=CARD), S.pslab((0, 0.15, -0.16), (w + 0.4, h + 0.6, 0.08), corner=0.9, edge=0.04, label=PICT)]
    ms.append(S.prbox((0, h / 2 + 0.9, 0.0), (1.8, 1.6, 0.5), corner=0.5, edge=0.2, axis=2, label=METAL))
    def face(s): s.circle(18, s.h * 0.5, s.h * 0.28, tone=0.12); s.text(38, s.h * 0.35, 52, 2, s.h * 0.24, a=0.7, weight=1.6)
    q = np.array([(-w / 2 + 0.3, h / 2 - 0.3, -0.22), (w / 2 - 0.3, h / 2 - 0.3, -0.22), (w / 2 - 0.3, -h / 2 + 0.3, -0.22), (-w / 2 + 0.3, -h / 2 + 0.3, -0.22)])
    o = Obj(merge(*ms), 'badge', anchors=dict(pinch=(w / 2 - 0.6, 0, 0), clip=(0, h / 2 + 1.4, 0)), prims=[('rbox', (0, 0, 0), (w / 2, h / 2, 0.2), 0.6)], size=(w, h + 2, 0.5))
    o.decals = [_decal(q, (100.0, 100.0 * (h - 0.6) / (w - 0.6)), face, label=CARD)]
    return o

def stopwatch(r=4.0, t=0.0):
    """a stopwatch (8 cm): a round metal case, a crown with a button on top, a white dial with tick marks and one
    hand that sweeps (t = seconds). Faces -z; anchor 'handle' = the middle of the case (held in the palm)."""
    case = place(S.pcyl((0, -0.9, 0), r, 1.8, edge=0.8, label=METAL, n=40), (0, 0, 0), rot(math.pi / 2, 0, 0))
    crown = S.ptube([(0, r - 0.2, 0), (0, r + 1.0, 0)], 0.7, label=METAL, n=12)
    btn = S.pcyl((0, r + 1.0, 0), 1.1, 0.8, edge=0.3, label=METAL, n=14)
    ring = S.plathe2([(r + 0.2, r + 1.6), (r + 0.9, r + 1.6), (r + 1.4, r + 2.6), (r + 0.9, r + 3.6), (r + 0.2, r + 3.6)], label=METAL, n=6)
    ring = place(S.ptube([(math.cos(a) * 1.3, r + 2.7 + math.sin(a) * 1.3, 0) for a in np.linspace(-0.3, math.pi + 0.3, 10)], 0.35, label=METAL, n=6), (0, 0, 0))
    def face(s):
        c = 50; s.circle(c, c, 46, tone=0.0, stroke=1.0, a=0.6)
        for k in range(60):
            a = 2 * math.pi * k / 60; L = 6 if k % 5 == 0 else 3
            s.line([(c + 44 * math.sin(a), c - 44 * math.cos(a)), (c + (44 - L) * math.sin(a), c - (44 - L) * math.cos(a))], 1.6 if k % 5 == 0 else 0.9, 0.7)
        a = 2 * math.pi * (t % 60.0) / 60.0
        s.line([(c - 8 * math.sin(a), c + 8 * math.cos(a)), (c + 38 * math.sin(a), c - 38 * math.cos(a))], 1.8, 0.95, burg=True)
        s.circle(c, c, 3, tone=0.6)
    rr = r - 0.6
    q = np.array([(-rr, rr, -0.95), (rr, rr, -0.95), (rr, -rr, -0.95), (-rr, -rr, -0.95)])
    o = Obj(merge(case, crown, btn, ring), 'stopwatch', anchors=dict(handle=(0, 0, 0.2), button=(0, r + 1.8, 0)), prims=[('cyl', (0, 0, -0.9), (0, 0, 0.9), r)], size=(2 * r, 2 * r + 4, 1.8))
    glass = place(S.pcyl((0, -0.1, 0), rr, 0.2, edge=0.08, label=PICT, n=36), (0, 0, -0.85), rot(math.pi / 2, 0, 0))
    o.mesh0 = merge(o.mesh0, glass)
    o.decals = [_decal(q, (100.0, 100.0), face, label=PICT)]
    return o

def hourglass(h=40.0, k_sand=0.5):
    """an hourglass (40 cm): two glass bulbs (navy shine) joined at a waist, in a turned wooden frame (two discs and
    four turned posts, two each side); sand in both bulbs (k_sand = how much has run down, 0..1). Stands on y = 0."""
    ms = [S.pcyl((0, 0, 0), 8.5, 2.4, edge=0.9, label=WOODD, n=30), S.pcyl((0, h - 2.4, 0), 8.5, 2.4, edge=0.9, label=WOODD, n=30)]
    PR = 6.4; posts = []
    for a in (math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4):   # four posts, two on each side (the hands hold them)
        x, z = PR * math.cos(a), PR * math.sin(a); posts.append((x, z))
        prof = [(0.75, 2.4), (1.0, 4.0), (0.6, 6.0), (0.6, h / 2 - 3), (0.95, h / 2), (0.6, h / 2 + 3), (0.6, h - 6), (1.0, h - 4.0), (0.75, h - 2.4)]
        ms.append(S.plathe2([(0, 2.4)] + prof + [(0, h - 2.4)], (x, 0, z), label=WOODD, n=12))
    hb = (h - 4.8) / 2; ym = h / 2
    bulb = lambda y0, up: [(0, y0), (3.0, y0), (4.9, y0 + up * 1.6), (5.6, y0 + up * hb * 0.30), (5.2, y0 + up * hb * 0.55), (3.4, y0 + up * hb * 0.80), (1.4, y0 + up * hb * 0.94), (0.7, ym)]
    pl = bulb(2.4, 1)
    ms.append(S.plathe2(pl + [(0, ym)], label=GLASS, n=28))
    pu = [(x, 2 * ym - y) for x, y in bulb(2.4, 1)]
    ms.append(S.plathe2([(0, ym)] + pu[::-1][:-1] + [(0, h - 2.4)], label=GLASS, n=28))
    # sand: a heap in the bottom bulb, the rest in the top bulb (below its shoulder)
    sb = 1.0 + 6.0 * k_sand; st = 6.5 * (1 - k_sand)
    ms.append(S.plathe2([(0, 2.6), (4.6, 2.6), (4.8, 2.6 + sb * 0.35), (0.6, 2.6 + sb), (0, 2.6 + sb)], label=SOFT, n=24))
    if st > 0.3: ms.append(S.plathe2([(0, ym + 1.2), (0.7, ym + 1.2), (3.2, ym + 1.2 + st * 0.6), (4.6, ym + 1.2 + st), (0, ym + 1.2 + st)], label=SOFT, n=24))
    if 0.0 < k_sand < 1.0: ms.append(S.ptube([(0, ym + 0.8, 0), (0, 2.6 + sb, 0)], 0.12, label=SOFT, n=6))
    prims = [('cyl', (0, 0, 0), (0, 2.4, 0), 8.5), ('cyl', (0, h - 2.4, 0), (0, h, 0), 8.5),
             ('ell', (0, 2.4 + hb * 0.40, 0), (5.6, hb * 0.42, 5.6)), ('ell', (0, h - 2.4 - hb * 0.40, 0), (5.6, hb * 0.42, 5.6))]
    prims += [('cap', (x, 2.4, z), (x, h - 2.4, z), 0.75) for x, z in posts]
    # side_r: where the right palm lies on the frame (grip sides_both); post_rf: the centre of the right front post, the one
    # the right hand's fingers wrap round (grip frame_both)
    return Obj(merge(*ms), 'hourglass', anchors=dict(handle=(0, h / 2, 0), side_r=(PR * 0.7071 + 0.75, h / 2, 0.0), post_rf=(PR * 0.7071, h * 0.32, -PR * 0.7071)), prims=prims, size=(17, h, 17))

def trophy(h=40.0):
    """a trophy cup (40 cm): a round stepped base, a turned stem, a deep rounded cup with a rolled lip and two loop
    handles. anchors: stem (one hand round it), base_under (the other hand under the base)"""
    # v12.2: a stem long enough for a full fist (9.6 cm clear between the base and the collar under the cup)
    prof = [(0, 0), (8.0, 0), (8.4, 0.6), (8.0, 2.6), (6.0, 3.0), (5.4, 4.2), (2.6, 4.8), (1.6, 5.6), (1.4, 7.0), (1.4, 15.2), (2.3, 16.0), (1.5, 17.0),
            (1.8, 17.6), (5.5, 18.8), (8.6, 22.0), (10.2, 27.0), (10.6, 33.0), (11.1, h - 2.8), (11.2, h - 2.2), (10.7, h - 2.2), (10.0, 34.0), (9.5, 27.5), (0, 26.0)]
    cup = S.plathe2(prof, label=METAL, n=36)
    hs = []
    for sx in (-1, 1):
        c0 = np.array([sx * 10.6, (h - 6.0 + 23.5) / 2, 0.0]); ry = (h - 6.0 - 23.5) / 2       # a smooth C loop
        pts = [c0 + np.array([sx * 5.2 * math.sin(t), ry * math.cos(t), 0]) for t in np.linspace(0.12, math.pi - 0.12, 16)]
        hs.append(S.ptube(pts, 0.9, label=METAL, n=10))
    return Obj(merge(cup, *hs), 'trophy', anchors=dict(stem=(0, 11.3, 0), handle=(0, 11.3, 0), base_under=(0, 0, 0), rim=(0, h - 2.2, 0)),
               prims=[('cap', (0, 5.6, 0), (0, 15.2, 0), 1.45), ('cap', (0, 15.6, 0), (0, 16.6, 0), 2.3), ('cyl', (0, 0, 0), (0, 4.8, 0), 8.2),
                      ('cyl', (0, 17.6, 0), (0, h - 2, 0), 10.6)], size=(32, h, 22))

def hand_fan(open_=1.0, r=22.0):
    """a folding hand fan: paper pleats on thin ribs spread over 110 deg (open_), a rounded handle where they meet.
    The handle runs down -y; anchor 'handle'."""
    sp = math.radians(110.0) * open_ + math.radians(8.0); n = 14
    ms = []
    for k in range(n):
        a0 = -sp / 2 + sp * k / n; a1 = -sp / 2 + sp * (k + 1) / n
        P = []; T = []
        pts = []
        for (a, z) in ((a0, 0.0), ((a0 + a1) / 2, 0.35 if k % 2 else -0.35), (a1, 0.0)):
            pts.append((math.sin(a), math.cos(a), z))
        V = []
        for rr in (r * 0.38, r):
            for (sa, ca, z) in pts: V.append((sa * rr, ca * rr, z))
        V = np.array(V, float); Tt = np.array([[0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5]], np.int64)
        fn = np.cross(V[Tt[:, 1]] - V[Tt[:, 0]], V[Tt[:, 2]] - V[Tt[:, 0]]); Nn = np.zeros_like(V)
        for i_, t_ in enumerate(Tt): Nn[t_] += fn[i_]
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
        ms.append(two_sided(V, Nn, Tt, PAPER, PAPERB))
        ms.append(S.ptube([(0, 0, 0), (math.sin(a0) * r * 0.40, math.cos(a0) * r * 0.40, 0)], 0.32, label=WOODD, n=5))
    ms.append(S.ptube([(0, 0, 0), (math.sin(sp / 2) * r * 0.40, math.cos(sp / 2) * r * 0.40, 0)], 0.32, label=WOODD, n=5))
    ms.append(S.prbox((0, -4.0, 0), (2.2, 10.0, 1.4), corner=1.0, edge=0.6, axis=1, label=WOODD))
    ms.append(S.pball((0, 0.6, 0), 0.8, label=METAL, n=8))
    return Obj(merge(*ms), 'hand_fan', anchors=dict(handle=(0, -4.0, 0)), prims=[('rbox', (0, -4.0, 0), (1.1, 5.0, 0.7), 0.5)], size=(2 * r, r + 9, 1.5))

def tissue():
    """a crumpled-soft paper tissue held at a nose: a puffy, folded square"""
    V, N, T, I = S.pball((0, 0, 0), (5.0, 4.2, 3.2), label=WHITE, n=18)          # a soft folded wad, lumpy where it creases
    V = V.copy(); rg = np.random.default_rng(5)
    a1, a2 = rg.uniform(0, 6.28, 2)
    V *= (1.0 + 0.10 * np.sin(V[:, :1] * 1.3 + a1) * np.cos(V[:, 1:2] * 1.1 + a2) + 0.06 * np.sin(V[:, 2:3] * 2.0))
    flap = S.pcurl((1.5, 3.0, -1.0), 6.0, 5.0, top=6.0, bow=10.0, thick=0.08, label=WHITE, back=PAPERB, corner=1.2, R=rot(0.4, 0.3, -0.5))
    return Obj(merge((V, N, T, I), flap), 'tissue', anchors=dict(handle=(0, -1.0, 2.0)), prims=[('ell', (0, 0, 0), (5.0, 4.2, 3.2))], size=(10, 9, 7))

def torch(L=22.0, on=False):
    """a torch (flashlight): a ribbed round body, a wider head with a glass lens, a rubber switch; it points to -z.
    anchor 'handle' = the middle of the body (a full fist)"""
    prof = [(0, 0), (1.6, 0), (1.9, 0.4), (1.9, L - 7.0), (2.9, L - 4.5), (3.0, L - 0.5), (2.7, L), (0, L)]
    body = place(S.plathe2(prof, label=DARK, n=24), (0, 0, 0), rot(-math.pi / 2, 0, 0))
    lens = place(S.pcyl((0, L, 0), 2.6, 0.2, edge=0.05, label=LIT if on else GLASS, n=24), (0, 0, 0), rot(-math.pi / 2, 0, 0))
    grip = [place(S.pcyl((0, y, 0), 1.98, 0.35, edge=0.15, label=MID, n=24), (0, 0, 0), rot(-math.pi / 2, 0, 0)) for y in np.arange(2.0, L - 8.0, 1.2)]
    sw = S.prbox((0, 1.95, -(L - 9.0)), (1.2, 0.6, 2.0), corner=0.5, edge=0.3, axis=1, label=MID)
    Ru = rot(math.pi / 2, 0, 0)                               # stood up: the beam points +y, the body along y (a fist closes round it)
    m = place(merge(body, lens, sw, *grip), (0, 0, 0), Ru)
    return Obj(m, 'torch', anchors=dict(handle=(0, (L - 7.0) / 2, 0), beam=(0, L, 0)), prims=[('cap', (0, 1.0, 0), (0, L - 7.5, 0), 1.9)], size=(6, L, 6))

def notepad(w=15.0, h=21.0, doodle=0.0):
    """a spiral notepad lying flat (top towards +z): card back, pages, a wire spiral along the top; doodle 0..1 draws
    a scribbled doodle on the page"""
    ms = [S.prbox((0, 0.25, 0), (w, 0.5, h), corner=0.6, edge=0.15, axis=1, label=CARD), S.prbox((0, 0.7, -0.4), (w - 0.4, 0.5, h - 1.4), corner=0.5, edge=0.12, axis=1, label=PAPER)]
    for k in range(14):
        x = -w / 2 + 1.2 + k * (w - 2.4) / 13
        ms.append(S.ptube([(x, 0.2, h / 2 - 0.5), (x, 1.2, h / 2 - 0.2), (x, 1.5, h / 2 - 0.9), (x, 1.0, h / 2 - 1.4)], 0.12, label=METAL, n=5, caps=False))
    def page(s):
        for k in range(12): s.line([(6, 14 + k * 9.5), (94, 14 + k * 9.5)], 0.7, 0.3)
        if doodle > 0:
            n = int(60 * doodle); tt = np.linspace(0, 6 * math.pi * doodle, max(2, n))
            s.line([(50 + 22 * math.cos(t) * (0.4 + 0.1 * t), 70 + 18 * math.sin(t) * (0.4 + 0.1 * t)) for t in tt], 1.4, 0.85)
    y = 0.96; hw, hh = (w - 1.0) / 2, (h - 2.4) / 2
    q = np.array([(-hw, y, -0.4 + hh), (hw, y, -0.4 + hh), (hw, y, -0.4 - hh), (-hw, y, -0.4 - hh)])
    o = Obj(merge(*ms), 'notepad', anchors=dict(page=(0, 1.0, 0)), prims=[('rbox', (0, 0.5, 0), (w / 2, 0.5, h / 2), 0.5)], size=(w, 1.5, h))
    o.decals = [_decal(q, (100.0, 100.0 * h / w), page, label=PAPER)]
    return o

def bowl(r=7.5, food=True):
    """a round soup bowl (15 cm) on a foot ring, a rolled rim; food = a lumpy stew inside (anchor 'food')"""
    prof = [(0, 0.4), (3.4, 0.4), (3.6, 0.0), (4.0, 0.0), (4.3, 0.6), (6.2, 2.4), (7.3, 4.8), (r, 6.4), (r - 0.15, 6.7), (r - 0.55, 6.5), (6.6, 4.8), (5.5, 2.9), (3.6, 1.4), (0, 1.1)]
    ms = [S.plathe2(prof, label=LIGHT, n=36)]
    if food:
        ms.append(S.plathe2([(0, 4.6), (6.3, 4.6), (6.7, 4.9), (0, 5.2)], label=MID, n=30))
        rg = np.random.default_rng(3)
        for k in range(9):
            a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(0, 4.5)
            ms.append(S.pball((rr * math.cos(a), 5.1, rr * math.sin(a)), (rg.uniform(0.7, 1.2), 0.5, rg.uniform(0.6, 1.0)), label=[DARK, SOFT, MID][k % 3], n=8))
    return Obj(merge(*ms), 'bowl', anchors=dict(food=(0, 5.1, 0), rim=(r, 6.5, 0), handle=(0, 0.4, 0)), prims=[('cyl', (0, 0, 0), (0, 6.6, 0), r)], size=(2 * r, 6.7, 2 * r))

def spoon(L=17.0):
    """a soup spoon lying along +x from the middle of its bowl at the origin; anchor 'handle' (tripod grip)"""
    bowl_ = S.pball((0, 0.55, 0), (2.4, 0.55, 1.7), label=METAL, n=14)
    hd = S.ptube([(2.2, 0.7, 0), (5.0, 1.4, 0), (L - 3.0, 2.2, 0), (L - 0.6, 2.3, 0)], 0.35, label=METAL, n=8)
    end = S.pball((L - 0.6, 2.3, 0), (0.9, 0.3, 0.75), label=METAL, n=10)
    return Obj(merge(bowl_, hd, end), 'spoon', anchors=dict(handle=(L * 0.62, 2.0, 0), bowl=(0, 0.6, 0)), prims=[('cap', (3.0, 0.9, 0), (L - 0.6, 2.3, 0), 0.4), ('ell', (0, 0.55, 0), (2.4, 0.55, 1.7))], size=(L + 2, 3, 3.4))

def walking_stick(L=90.0):
    """a walking stick: a round shaft, a curved crook handle, a rubber tip; standing on its tip at the origin"""
    sh = S.ptube([(0, 3.0, 0), (0, L - 6.0, 0)], 1.1, label=WOODD, n=12)
    crook = S.ptube([(0, L - 6.5, 0), (0, L - 2.5, 0), (1.5, L, 0), (5.0, L + 0.8, 0), (8.5, L, 0), (10.2, L - 2.5, 0), (10.4, L - 4.6, 0)], 1.15, label=WOODD, n=12)
    tip = S.pcyl((0, 0, 0), 1.35, 3.2, edge=0.6, label=BLACK, n=14)
    return Obj(merge(sh, crook, tip), 'walking_stick', anchors=dict(handle=(5.0, L + 0.7, 0)),
               prims=[('cap', (0, 0, 0), (0, L - 4, 0), 1.2), ('cap', (1.2, L - 0.1, 0), (5.0, L + 0.75, 0), 1.15), ('cap', (5.0, L + 0.75, 0), (8.8, L - 0.1, 0), 1.15),
                      ('cap', (8.8, L - 0.1, 0), (10.4, L - 4.6, 0), 1.15)], size=(12, L + 2, 2.4))

def tiny_chair(h=25.0):
    """a normal dining chair at shoebox size (25 cm high): a seat with rounded edges, four turned legs, rails, a back
    with two rails. anchor 'seat_under' (both hands under the seat), 'finger' (one fingertip under the seat edge)"""
    k = h / 90.0
    sh = 45.0 * k; sw = 42.0 * k
    ms = [S.prbox((0, sh, 0), (sw, 3.0 * k, sw), corner=4.0 * k, edge=1.2 * k, axis=1, label=WOOD)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            top = h if sz > 0 else sh
            ms.append(S.plathe2([(0, 0), (1.3 * k, 0), (1.6 * k, sh * 0.15), (1.2 * k, sh * 0.5), (1.5 * k, sh * 0.85), (1.3 * k, top - 0.1), (0, top)], (sx * (sw / 2 - 2.0 * k), 0, sz * (sw / 2 - 2.0 * k)), label=WOODD, n=10))
        ms.append(S.ptube([(sx * (sw / 2 - 2.0 * k), sh * 0.35, -(sw / 2 - 2.0 * k)), (sx * (sw / 2 - 2.0 * k), sh * 0.35, sw / 2 - 2.0 * k)], 0.7 * k, label=WOODD, n=6))
    for y in (h - 5.0 * k, h - 17.0 * k):
        ms.append(S.prbox((0, y, sw / 2 - 2.0 * k), (sw - 3 * k, 5.5 * k, 2.0 * k), corner=1.5 * k, edge=0.8 * k, axis=2, label=WOOD))
    return Obj(merge(*ms), 'tiny_chair', anchors=dict(seat_under=(0, sh - 1.6 * k, 0), finger=(0, sh - 1.6 * k, -sw / 2 + 0.5)), prims=[('rbox', (0, sh, 0), (sw / 2, 1.5 * k, sw / 2), 0.5)], size=(sw, h, sw))

def football(r=11.0, spin=0.0):
    """a football (22 cm): a sphere with the classic panels - dark pentagons on light hexagons, drawn as seams"""
    V, N, T, I = S.pball((0, r, 0), r, label=LIGHT, n=40)
    phi = (1 + 5 ** 0.5) / 2                                 # the 12 dark pentagons sit at an icosahedron's corners
    vs = np.array([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)], float)
    vs /= np.linalg.norm(vs, axis=1, keepdims=True); vs = vs @ rot(spin, spin * 0.6, 0.3).T
    m = (V, N, T, I); caps = []
    for v in vs:                                             # each pentagon: a thin patch lying just on the ball's skin
        a1 = np.cross(v, [0.3, 1.0, 0.1]); a1 /= np.linalg.norm(a1); a2 = np.cross(v, a1)
        th = np.linspace(0, 2 * math.pi, 41)[:-1]; nt = len(th)
        rp = 0.30 * math.cos(math.pi / 5) / np.cos((th % (2 * math.pi / 5)) - math.pi / 5)
        P = [v * (r * 1.006)]
        for u in (0.25, 0.5, 0.75, 1.0):
            for t_, rr in zip(th, rp):
                a = rr * u; d = v * math.cos(a) + (a1 * math.cos(t_) + a2 * math.sin(t_)) * math.sin(a)
                P.append(d * r * 1.006)
        P = np.array(P); Nn = P / np.linalg.norm(P, axis=1, keepdims=True); P = P + np.array([0, r, 0])
        Tt = [[0, 1 + i, 1 + (i + 1) % nt] for i in range(nt)]
        for k in range(3):
            b0, b1 = 1 + k * nt, 1 + (k + 1) * nt
            for i in range(nt):
                j = (i + 1) % nt; Tt += [[b0 + i, b1 + i, b0 + j], [b0 + j, b1 + i, b1 + j]]
        Tt = np.array(Tt, np.int64)
        if (np.cross(P[Tt[0, 1]] - P[Tt[0, 0]], P[Tt[0, 2]] - P[Tt[0, 0]]) @ v) < 0: Tt = Tt[:, [0, 2, 1]]
        caps.append((P, Nn, Tt, np.full(len(Tt), DARK)))
    return Obj(merge(m, *caps), 'football', anchors=dict(centre=(0, r, 0)), prims=[('ball', (0, r, 0), r)], size=(2 * r, 2 * r, 2 * r))

def saucer_bill():
    """a round saucer (14 cm) with a folded bill on it (15 cm, the fold standing a little open). anchor 'rim' (one fingertip)"""
    sa = OB.plate(7.0).mesh0
    bill = S.pcurl((0, 0, 0), 7.0, 15.0, top=3.0, bow=4.0, thick=0.05, label=PAPER, back=PAPERB, corner=0.4)
    bill = place(bill, (0.5, 1.0, -1.0), rot(-math.pi / 2 + 0.05, 0.25, 0))
    def face(s):
        for k in range(7): s.line([(10, 12 + k * 13), (90 - (k % 3) * 18, 12 + k * 13)], 1.0, 0.5)
        s.line([(10, 112), (90, 112)], 1.6, 0.8); s.text(55, 120, 35, 1, 8, a=0.9, weight=2.0, ragged=False)
    return Obj(merge(sa, bill), 'saucer_bill', anchors=dict(rim=(-6.9, 1.5, 0)), prims=[('cyl', (0, 0, 0), (0, 1.6, 0), 7.0)], size=(15, 2, 15))

def handset(cord=0.0, cord_end=None):
    """an old telephone handset (rounded, 22 cm): earpiece and mouthpiece cups joined by a curved grip; a curly cord
    hangs from the mouthpiece end. cord = how many cm of curly cord, cord_end = where it ends (local)."""
    path = [(-9.5, 0.0, 0), (-7.0, 1.4, 0), (-3.0, 2.3, 0), (3.0, 2.3, 0), (7.0, 1.4, 0), (9.5, 0.0, 0)]
    grip = S.ptube(path, 1.5, label=DARK, n=14)
    cups = [place(S.pcyl((0, -1.5, 0), 2.9, 2.2, edge=1.0, label=DARK, n=22), (sx * 10.2, -0.5, 0), rot(0, 0, sx * 0.35)) for sx in (-1, 1)]
    holes = [S.pball((sx * 10.5 + dx, -2.55, dz), 0.25, label=BLACK, n=6) for sx in (-1, 1) for (dx, dz) in ((0, 0), (0.8, 0.8), (-0.8, 0.8), (0.8, -0.8), (-0.8, -0.8))]
    ms = [grip] + cups + holes
    if cord > 0:
        end = np.array(cord_end if cord_end is not None else (11.5, -cord * 0.4, 0.0), float); st = np.array([11.8, -1.0, 0.0])
        n = int(cord * 1.4); pts = []
        d = end - st; Ld = np.linalg.norm(d) + 1e-9; ax = d / Ld; e1 = np.cross(ax, [0, 0, 1.0]); e1 /= np.linalg.norm(e1) + 1e-9; e2 = np.cross(ax, e1)
        for i in range(n * 6 + 1):
            u = i / (n * 6); th = 2 * math.pi * n * u
            sag = math.sin(math.pi * u) * Ld * 0.12
            pts.append(st + d * u + (e1 * math.cos(th) + e2 * math.sin(th)) * 0.9 + np.array([0, -sag, 0]))
        ms.append(S.ptube(pts, 0.22, label=BLACK, n=5))
    return Obj(merge(*ms), 'handset', anchors=dict(handle=(0, 2.0, 0), ear=(-10.2, -2.5, 0), mouth=(10.2, -2.5, 0)), prims=[('cap', (-6, 1.6, 0), (6, 1.6, 0), 1.5)], size=(26, 8, 6))

def arm_sling():
    """a fabric arm sling: a soft pouch cradling the forearm and a strap round the neck. Built for a forearm lying
    along +x at the origin (the person's arm folded across the chest); the strap rises from both ends."""
    pouch = []
    for i, x in enumerate(np.linspace(-14.0, 14.0, 8)):
        pass
    V = []; nu, nv = 9, 9
    for i in range(nu):
        x = -15.0 + 30.0 * i / (nu - 1)
        for j in range(nv):
            a = math.pi * (0.05 + 0.9 * j / (nv - 1))
            V.append((x, -5.0 * math.sin(a) - 0.6 * math.sin(math.pi * i / (nu - 1)), 5.4 * math.cos(a)))
    V = np.array(V); T = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j; T += [(a, a + nv, a + 1), (a + 1, a + nv, a + nv + 1)]
    T = np.array(T, np.int64); fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); Nn = np.zeros_like(V)
    for i_, t_ in enumerate(T): Nn[t_] += fn[i_]
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    m = two_sided(V, Nn, T, FABRIC, FABRIC)
    return Obj(m, 'arm_sling', anchors=dict(forearm=(0, -2.5, 0)), size=(30, 6, 11))

# ------------------------------------------------------------------------------------------------ on tables, mid-size
def stove_pan(smoke=0.0):
    """a cooker top (60 cm, four round burners with pan supports, two round knobs at the front) with a frying pan
    (28 cm, rolled rim, a long handle) on the front-left burner. anchor 'pan' (the pan's middle)"""
    ms = [S.prbox((0, 45.0, 0), (60.0, 90.0, 60.0), corner=3.0, edge=2.0, axis=1, label=LIGHT), S.prbox((0, 90.6, 0), (60.0, 1.2, 60.0), corner=3.0, edge=0.5, axis=1, label=MID)]
    ms.append(S.prbox((0, 45.0, -30.4), (52.0, 34.0, 1.0), corner=3.0, edge=0.4, axis=2, label=BLACK))                 # the oven door glass
    ms.append(S.ptube([(-22.0, 66.0, -33.0), (22.0, 66.0, -33.0)], 1.0, label=METAL, n=8))
    for k, sx in enumerate((-20.0, -7.0, 7.0, 20.0)):
        ms.append(place(S.pcyl((0, 0, 0), 2.4, 2.0, edge=0.6, label=DARK, n=16), (sx, 80.0, -31.0), rot(math.pi / 2, 0, 0)))
    for (bx, bz, br) in ((-14, -12, 9.0), (14, -12, 7.0), (-14, 14, 7.0), (14, 14, 9.0)):
        ms.append(S.pcyl((bx, 91.2, bz), br * 0.55, 0.8, edge=0.3, label=DARK, n=20))
        for a in np.linspace(0, 2 * math.pi, 5)[:-1]:
            ms.append(S.ptube([(bx + math.cos(a) * br * 0.35, 92.6, bz + math.sin(a) * br * 0.35), (bx + math.cos(a) * br * 1.05, 92.6, bz + math.sin(a) * br * 1.05)], 0.5, label=BLACK, n=5))
    pr = 14.0
    pan = S.plathe2([(0, 0.2), (pr - 2.0, 0.2), (pr - 0.6, 0.8), (pr, 4.2), (pr + 0.5, 4.6), (pr - 0.5, 4.5), (pr - 1.1, 1.5), (pr - 2.4, 0.9), (0, 0.9)], label=DARK, n=36)
    pan = place(pan, (-14.0, 93.0, -12.0))
    hd = S.ptube([(-14.0 - pr + 0.3, 96.0, -12.0), (-14.0 - pr - 6.0, 97.5, -12.0 - 5.0), (-14.0 - pr - 20.0, 99.5, -12.0 - 14.0)], 1.1, label=WOODD, n=10)
    return Obj(merge(*ms, pan, hd), 'stove_pan', anchors=dict(pan=(-14.0, 94.0, -12.0)), size=(60, 100, 60))

def time_clock(on_pole=True):
    """a time-clock machine (40 x 30 x 60 head on a pole): a rounded box with a round clock face, a card slot, and a
    big round button with a heart icon; a coin cup below. anchors: button, cup, slot"""
    ph = 110.0 if on_pole else 0.0
    ms = []
    if on_pole:
        ms.append(S.pcyl((0, 0, 0), 18.0, 3.0, edge=1.2, label=DARK, n=28))
        ms.append(S.ptube([(0, 2.0, 0), (0, ph, 0)], 3.0, label=METAL, n=12))
    ms.append(S.prbox((0, ph + 30.0, 0), (40.0, 60.0, 30.0), corner=6.0, edge=4.0, axis=2, label=LIGHT))
    ms.append(place(S.plathe2([(13.0, 0), (14.5, 0), (15.0, 1.0), (14.5, 2.0), (13.0, 2.0)], label=METAL, n=40), (0, ph + 44.0, -15.0), rot(-math.pi / 2, 0, 0)))
    ms.append(S.prbox((0, ph + 23.0, -15.3), (16.0, 1.4, 1.2), corner=0.6, edge=0.3, axis=2, label=BLACK))
    ms.append(place(S.pcyl((0, 0, 0), 6.0, 3.0, edge=1.4, label=SOFT, n=30), (0, ph + 12.0, -15.0), rot(-math.pi / 2, 0, 0)))
    ms.append(S.prbox((0, ph - 6.0, -10.0), (14.0, 6.0, 10.0), corner=3.0, edge=1.2, axis=1, label=METAL))
    def dial(s):
        c = 50; s.circle(c, c, 46, tone=0.0, stroke=1.2, a=0.7)
        for k in range(12): a = k * math.pi / 6; s.line([(c + 40 * math.sin(a), c - 40 * math.cos(a)), (c + 44 * math.sin(a), c - 44 * math.cos(a))], 1.6, 0.8)
        s.line([(c, c), (c + 22, c - 10)], 2.4, 0.9); s.line([(c, c), (c - 6, c - 34)], 1.6, 0.9)
    def btn(s): UI.icon(s, 'heart', 50, 52, 70, burg=True, a=0.95)
    q1 = np.array([(-12.5, ph + 56.5, -17.1), (12.5, ph + 56.5, -17.1), (12.5, ph + 31.5, -17.1), (-12.5, ph + 31.5, -17.1)])
    q2 = np.array([(-4.5, ph + 16.5, -18.1), (4.5, ph + 16.5, -18.1), (4.5, ph + 7.5, -18.1), (-4.5, ph + 7.5, -18.1)])
    o = Obj(merge(*ms), 'time_clock', anchors=dict(button=(0, ph + 12.0, -18.0), cup=(0, ph - 3.0, -10.0), slot=(0, ph + 23.0, -16.0)), size=(40, ph + 60, 30))
    o.decals = [_decal(q1, (100.0, 100.0), dial, label=LIGHT), _decal(q2, (100.0, 100.0), btn, label=SOFT)]
    return o

def scissors(open_=0.4):
    """a pair of scissors (20 cm) lying flat: two blades pivoting on a screw, two round finger loops"""
    ms = []
    for sg in (-1, 1):
        a = sg * open_ * 0.5
        Rb = rot(0, a, 0)
        blade = S.prbox((5.0, 0.3, 0), (10.0, 0.5, 1.4), corner=0.6, edge=0.2, axis=1, label=METAL)
        V, N, T, I = blade; V = V.copy(); V[:, 2] *= np.clip(1.0 - (V[:, 0] - 0.0) / 11.0 * 0.85, 0.15, 1.0)
        ms.append(place((V, N, T, I), (0, 0, 0), Rb))
        loop = S.ptube([(-6.5 + 2.6 * math.cos(t), 0.3, sg * 1.6 + 2.6 * math.sin(t) * 0.8) for t in np.linspace(0, 2 * math.pi, 16)], 0.55, label=BLACK, n=8, closed=True)
        arm = S.ptube([(0, 0.3, 0), (-4.0, 0.3, sg * 1.2)], 0.6, label=BLACK, n=8)
        ms += [place(loop, (0, 0, 0), Rb), place(arm, (0, 0, 0), Rb)]
    ms.append(S.pcyl((0, 0.55, 0), 0.5, 0.35, edge=0.1, label=METAL, n=10))
    return Obj(merge(*ms), 'scissors', anchors=dict(handle=(-6.5, 0.3, 0)), size=(20, 1, 8))

def film_strip(L=300.0, h=14.0, frames=None, cut_at=None):
    """a film strip (300 cm): a dark band with rounded sprocket holes along both edges and rounded frame windows;
    frames = list of draw(s) for the windows (None = plain grey pictures). Lies in the x-y plane, faces -z."""
    m = S.pslab((0, 0, 0), (L, h, 0.2), corner=0.6, edge=0.05, label=BLACK)
    fw = h * 0.95; n = int(L // (fw + 1.6))
    o = Obj(m, 'film_strip', size=(L, h, 0.2))
    def strip(s):
        U = s.w / L
        for k in range(int(L / 2.2)):
            x = (k + 0.5) * 2.2 * U
            for y in (0.09, 0.91): s.rrect(x - 0.45 * U, s.h * y - 0.5 * U, 0.9 * U, 1.0 * U, 0.3 * U, tone=0.0, stroke=0.6, a=0.6)
        for k in range(n):
            x0 = (1.0 + k * (fw + 1.6)) * U
            s.rrect(x0, s.h * 0.2, fw * U, s.h * 0.6, 1.0 * U, tone=0.08, stroke=1.0, a=0.8)
            if frames and k < len(frames) and frames[k]: frames[k](s, x0, s.h * 0.2, fw * U, s.h * 0.6)
    q = np.array([(-L / 2, h / 2, -0.12), (L / 2, h / 2, -0.12), (L / 2, -h / 2, -0.12), (-L / 2, -h / 2, -0.12)])
    o.decals = [_decal(q, (400.0, 400.0 * h / L), strip, label=BLACK)]
    return o

# ------------------------------------------------------------------------------------------------ paper things
def _sheet_prims(w, h, top, bow, cuts=(0.0, 0.35, 0.6, 0.75, 0.86, 0.94, 1.0)):
    """v12.2: a curled sheet as thin flat pieces following its curl (it was one flat box shifted half a sheet up)"""
    out = []
    for a_, b_ in zip(cuts[:-1], cuts[1:]):
        p0 = np.asarray(S.curl_frame(w, h, h * a_, 0.0, top, 0, bow)[0], float); p1 = np.asarray(S.curl_frame(w, h, h * b_, 0.0, top, 0, bow)[0], float)
        d = p1 - p0; L = float(np.linalg.norm(d)); yv = d / (L + 1e-9); xv = np.array([1.0, 0.0, 0.0]); zv = np.cross(xv, yv)
        out.append(('rbox', tuple((p0 + p1) / 2.0), (w / 2.0, L / 2.0 + 0.05, 0.06), 0.04, np.array([xv, yv, zv]).T))
    return out
def statement(w=25.0, h=60.0, reveal=6.0, circles=(), stamp=0.0, bow=8.0, top=14.0, stamp_rot=-8.0, rows_icons=('crowd', 'heart', 'cheque', 'scoreboard', 'envelope', 'signature'), bal_circle=0.0, crowd_pulse=0.0):
    """the Friendship Statement: continuous printer paper (25 x 60) with rounded corners and a soft curl. Printed:
    the bank logo, LABEL STATEMENT, a balance box (crowd icon + empty wallet icon), six rows each with one icon and
    scribbled text. reveal = how many rows are printed (0..6, fractions grow the next row from the left);
    circles = rows (1..6) with a burgundy circle round them; stamp 0..1 = the CLOSED stamp mark slammed on.
    bal_circle 0..1 = a burgundy circle scribbling itself round the balance box (v13); crowd_pulse 0..1 = the crowd
    icon swelling once (0 -> 1 -> 0 over the pulse; pass sin(pi*k)).
    The sprocket strips of continuous paper run down both edges. Faces -z, top at +y."""
    m = S.pcurl((0, 0, 0), w, h, top=top, bow=bow, thick=0.05, label=PAPER, back=PAPERB, ny=32, corner=0.7)
    def face(s):
        sh = s.h; U = s.w / w
        for k in range(int(h / 1.27)):                                     # tractor-feed holes down both edges
            y = (k + 0.5) * 1.27 * U
            for x in (1.0 * U, s.w - 1.0 * U): s.circle(x, y, 0.22 * U, tone=0.0, stroke=0.7, a=0.45)
        for x in (2.0 * U, s.w - 2.0 * U):
            for k in range(int(h / 0.9)): s.line([(x, k * 0.9 * U), (x, (k + 0.45) * 0.9 * U)], 0.6, 0.25)
        UI.icon(s, 'bank', 14, 9, 12, a=0.8)
        s.label('STATEMENT', 58, 9.5, 7.0)
        s.line([(7, 18), (93, 18)], 1.0, 0.5)
        s.rrect(8, 22, 84, 20, 3.0, stroke=1.4, a=0.85)                       # the balance box
        UI.icon(s, 'crowd', 26, 32, 13 * (1.0 + 0.28 * crowd_pulse), a=0.85); s.line([(42, 32), (52, 32)], 1.6, 0.8); s.line([(48, 28.5), (52, 32), (48, 35.5)], 1.6, 0.8)
        if bal_circle > 0:                                                     # drawn by hand: starts top-left, a little past a full turn
            tt = np.linspace(math.pi * 1.15, math.pi * 1.15 + 2 * math.pi * 1.1 * bal_circle, max(3, int(48 * bal_circle)))
            s.line([(50 + 47 * math.cos(t) + 1.2 * math.sin(3 * t), 32 + 15.5 * math.sin(t) + 0.8 * math.cos(2 * t)) for t in tt], 2.4, 0.95, burg=True)
        UI.icon(s, 'wallet', 70, 32, 13, a=0.85)
        y0 = 50.0; dy = (sh - 62.0) / 6.0
        for i in range(6):
            k = min(1.0, max(0.0, reveal - i))
            if k <= 0: break
            y = y0 + i * dy
            s.rrect(8, y, 84, dy - 3.0, 2.5, stroke=0.9, a=0.35 * k)
            UI.icon(s, rows_icons[i], 18, y + (dy - 3) / 2, 9, a=0.85 * min(1, k * 2))
            s.text(30, y + (dy - 3) * 0.32, 56 * k, 2, (dy - 3) * 0.32, a=0.6, weight=1.4, seed=i)
            if (i + 1) in circles:
                tt = np.linspace(0, 2 * math.pi * 1.08, 40)
                s.line([(50 + 46 * math.cos(t), y + (dy - 3) / 2 + ((dy - 3) / 2 + 2.5) * math.sin(t)) for t in tt], 2.2, 0.95, burg=True)
        if stamp > 0:
            a_ = min(1.0, stamp * 1.4); cx, cy = 52, sh * 0.62
            if abs(((stamp_rot + 90.0) % 180.0) - 90.0) > 45.0: s.rrect(cx - 9, cy - 33, 18, 66, 3.0, stroke=2.4, burg=True, a=0.9 * a_)   # turned sideways
            else: s.rrect(cx - 33, cy - 9, 66, 18, 3.0, stroke=2.4, burg=True, a=0.9 * a_)
            s.label('CLOSED', cx, cy, 11.0, a=0.95 * a_, rot=stamp_rot)          # v12.2: the angle the stamp came down at
    q = np.array([S.curl_frame(w, h, s_, x, top, 0, bow)[0] for (x, s_) in ((-w / 2, h), (w / 2, h), (w / 2, 0), (-w / 2, 0))]) + [0, 0, -0.02]
    o = Obj(m, 'statement', anchors=dict(top_l=S.curl_frame(w, h, h - 3, -w / 2 + 3, top, 0, bow)[0], top_r=S.curl_frame(w, h, h - 3, w / 2 - 3, top, 0, bow)[0],
                                         row6=S.curl_frame(w, h, 6.0, 0, top, 0, bow)[0]),
            prims=_sheet_prims(w, h, top, bow), size=(w, h, 0.1))
    o.decals = [_decal(q, (100.0, 100.0 * h / w), face, label=PAPER)]
    return o

def contact_ribbon(L=120.0, w=10.0, coil=0.0, seed=1):
    """the contact ribbon: a long soft paper strip (10 wide) printed with contact rows (round avatar + scribbled
    name), rounded corners. coil 0 = a gentle wave lying across the floor; 1 = coiled up in loops. The strip runs
    along +x from the origin, lying on y = 0."""
    n = int(L / 1.5) + 2; P = []
    for i in range(n):
        u = i / (n - 1); x = L * u
        if coil > 0:
            th = u * 2 * math.pi * 2.6 * coil; R_ = 18.0 * (1 - 0.5 * u)
            p_ = np.array([x * (1 - coil) + R_ * math.sin(th) * coil, R_ * (1 - math.cos(th)) * coil * 0.9, 0.0])
        else: p_ = np.array([x, 1.6 * (1 - math.cos(u * 9.0)), 6.0 * math.sin(u * 3.3)])
        P.append(p_)
    P = np.array(P); Tg = np.gradient(P, axis=0); Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-9
    side = np.array([0, 0, 1.0]); V = []; Nn = []
    for i in range(n):
        nn = np.cross(side, Tg[i]); nn /= np.linalg.norm(nn) + 1e-9
        for s_ in (-w / 2, 0.0, w / 2): V.append(P[i] + side * s_); Nn.append(nn)
    V = np.array(V); Nn = np.array(Nn); T = []
    for i in range(n - 1):
        for j in range(2):
            a = i * 3 + j; T += [(a, a + 3, a + 1), (a + 1, a + 3, a + 4)]
    T = np.array(T, np.int64)
    m = two_sided(V, Nn, T, PAPER, PAPERB)
    o = Obj(m, 'contact_ribbon', size=(L, 4, w))
    rows = []
    rg = np.random.default_rng(seed)
    for k in range(int(L / 8.0)):                                            # one row of print every 8 cm, each on its own little quad
        i0 = int(k * 8.0 / L * (n - 1)) + 1; i1 = min(n - 2, i0 + int(6.5 / L * (n - 1)))
        if i1 <= i0: continue
        def nrm(i): nn = np.cross(side, Tg[i]); return nn / (np.linalg.norm(nn) + 1e-9)
        q = np.array([P[i0] - side * w / 2 + nrm(i0) * 0.03, P[i0] + side * w / 2 + nrm(i0) * 0.03, P[i1] + side * w / 2 + nrm(i1) * 0.03, P[i1] - side * w / 2 + nrm(i1) * 0.03])
        sd = int(rg.integers(0, 999))
        def row(s, sd=sd): s.avatar(16, s.h / 2, s.h * 0.32, tone=0.1); s.text(34, s.h * 0.38, 52, 1, s.h * 0.3, a=0.65, weight=1.5, seed=sd)
        rows.append(_decal(q, (100.0, 100.0 * 6.5 / w), row, label=PAPER))
    o.decals = rows
    return o

def planner_page(w=100.0, h=70.0, xs=(0.0, 0.0, 0.0), crumple=0.0):
    """a big planner page (100 x 70) with three rounded boxes (sun, clock, map-pin icons); xs = how far each burgundy
    X is drawn (0..1); crumple 0..1 crushes it into a lumpy ball. Faces -z, base at y = 0."""
    if crumple > 0.02:
        V, N, T, I = S.pball((0, 0, 0), (w / 2 * (1 - crumple * 0.82), h / 2 * (1 - crumple * 0.8), 4.0 + 16.0 * crumple), label=PAPER, n=20)
        V = V.copy(); rg = np.random.default_rng(2)
        f = 1.0 + crumple * 0.16 * np.sin(V[:, 0:1] * 0.5 + 1.0) * np.sin(V[:, 1:2] * 0.6 + 2.0) * np.cos(V[:, 2:3] * 0.4)
        V = V * f + np.array([0, h / 2 * (1 - crumple * 0.8), 0])
        return Obj((V, N, T, I), 'planner_page', size=(w, h, 10))
    m = S.pcurl((0, 0, 0), w, h, top=4.0, bow=3.0, thick=0.08, label=PAPER, back=PAPERB, corner=2.0)
    def face(s):
        sh = s.h; s.line([(6, 10), (94, 10)], 1.2, 0.5)
        for k, ic in enumerate(('sun', 'clock', 'mappin')):
            x = 6 + k * 30.5
            s.rrect(x, 16, 27, sh - 26, 4.0, stroke=1.5, a=0.8); UI.icon(s, ic, x + 13.5, 16 + (sh - 26) * 0.42, 14, a=0.85)
            s.text(x + 4, 16 + (sh - 26) * 0.75, 19, 2, 4.0, a=0.5, seed=k)
            if xs[k] > 0:
                a1 = min(1.0, xs[k] * 2); a2 = max(0.0, xs[k] * 2 - 1)
                s.line([(x + 3, 19), (x + 3 + 21 * a1, 19 + (sh - 32) * a1)], 3.0, 0.95, burg=True)
                if a2 > 0: s.line([(x + 24, 19), (x + 24 - 21 * a2, 19 + (sh - 32) * a2)], 3.0, 0.95, burg=True)
    q = np.array([S.curl_frame(w, h, s_, x, 4.0, 0, 3.0)[0] for (x, s_) in ((-w / 2, h), (w / 2, h), (w / 2, 0), (-w / 2, 0))]) + [0, 0, -0.04]
    o = Obj(m, 'planner_page', anchors=dict(top_l=(-w / 2 + 4, h - 4, 0), top_r=(w / 2 - 4, h - 4, 0)), prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, 0.1), 0.05)], size=(w, h, 0.2))
    o.decals = [_decal(q, (100.0, 100.0 * h / w), face, label=PAPER)]
    return o

def wall_calendar(w=50.0, h=70.0, flip=0.0, circled=None, page=0):
    """a wall calendar (50 x 70): a picture half (a soft landscape, no words) over a month grid of rounded squares
    (no numbers or words); hung from a nail by a wire loop. flip 0..1 = the top page turning up and over;
    circled = the index (0..34) of a square circled in burgundy. Faces -z, hangs with its top edge at y = 0."""
    ms = [S.ptube([(-6, -1.0, 0.4), (0, 2.0, 0.4), (6, -1.0, 0.4)], 0.15, label=METAL, n=5), S.pcyl((0, 1.2, 0.5), 0.35, 1.2, label=METAL, n=8, R=rot(math.pi / 2, 0, 0))]
    ms.append(S.prbox((0, -0.8, 0.2), (w, 1.6, 0.8), corner=0.6, edge=0.3, axis=0, label=METAL))
    under = S.pslab((0, -h / 2, 0.15), (w, h, 0.12), corner=1.0, edge=0.04, label=PAPER)
    ms.append(under)
    def month(s, seed=page, circ=circled):
        sh = s.h; rg = np.random.default_rng(seed)
        s.rrect(4, 3, 92, sh * 0.46, 2.0, tone=0.06, stroke=1.0, a=0.6)                      # the picture: hills and a sun
        s.line([(4, sh * 0.36), (25, sh * 0.25 + rg.uniform(-3, 3)), (45, sh * 0.33), (70, sh * 0.20 + rg.uniform(-3, 3)), (96, sh * 0.32)], 1.4, 0.7)
        s.circle(76 + rg.uniform(-10, 10), sh * 0.12, 4.0, stroke=1.2, a=0.6)
        for r_ in range(5):
            for c_ in range(7):
                x = 5 + c_ * 12.9; y = sh * 0.53 + r_ * (sh * 0.088)
                s.rrect(x, y, 11.4, sh * 0.078, 1.4, stroke=0.9, a=0.45)
                if circ is not None and r_ * 7 + c_ == circ:
                    tt = np.linspace(0, 2 * math.pi * 1.1, 30)
                    s.line([(x + 5.7 + 9.0 * math.cos(t), y + sh * 0.039 + sh * 0.06 * math.sin(t)) for t in tt], 2.2, 0.95, burg=True)
    q0 = np.array([(-w / 2, 0, 0.08), (w / 2, 0, 0.08), (w / 2, -h, 0.08), (-w / 2, -h, 0.08)])
    decs = [_decal(q0, (100.0, 140.0), lambda s: month(s, page + 1, None), label=PAPER)]
    if flip < 0.999:                                                         # the top page, hinged at the top edge, swinging up and over towards the viewer
        a = math.pi * min(1.0, flip * 1.05); nu, nv = 5, 14
        Vp = []
        for j in range(nv):
            u = j / (nv - 1); L_ = h * u; ang = a * (1 - 0.18 * math.sin(a) * u)     # the free end lags a little (paper bends)
            for i in range(nu):
                Vp.append((-w / 2 + w * i / (nu - 1), -L_ * math.cos(ang), -0.06 - L_ * math.sin(ang)))
        Vp = np.array(Vp); Tp = []
        for j in range(nv - 1):
            for i in range(nu - 1):
                k0 = j * nu + i; Tp += [(k0, k0 + nu, k0 + 1), (k0 + 1, k0 + nu, k0 + nu + 1)]
        Tp = np.array(Tp, np.int64); fn = np.cross(Vp[Tp[:, 1]] - Vp[Tp[:, 0]], Vp[Tp[:, 2]] - Vp[Tp[:, 0]]); Np = np.zeros_like(Vp)
        for i_, t_ in enumerate(Tp): Np[t_] += fn[i_]
        Np /= np.linalg.norm(Np, axis=1, keepdims=True) + 1e-9
        if a < math.pi / 2 and Np[nu * 2, 2] > 0: Np = -Np; Tp = Tp[:, [0, 2, 1]]
        ms.append(two_sided(Vp, Np, Tp, PAPER, PAPERB))
        if a < 0.08:
            q1 = np.array([(-w / 2, 0, -0.12), (w / 2, 0, -0.12), (w / 2, -h, -0.12), (-w / 2, -h, -0.12)])
            decs.append(_decal(q1, (100.0, 140.0), month, label=PAPER))
    o = Obj(merge(*ms), 'wall_calendar', anchors=dict(nail=(0, 1.2, 0)), size=(w, h, 1))
    o.decals = decs
    return o

def envelope_pile(n=12, topple=0.0, seed=4):
    """a pile of envelopes (22 x 11 each, rounded corners), each with a phone-handset icon and a burgundy slash.
    topple 0..1 slides the upper ones off to the right. Lies on y = 0."""
    rg = np.random.default_rng(seed); obs = []
    ms = []; decs = []
    for k in range(n):
        y = 0.25 + k * 0.42; dx = rg.uniform(-1.5, 1.5) + topple * max(0.0, k - n * 0.35) * 3.2; dz = rg.uniform(-1.0, 1.0)
        yaw = rg.uniform(-12, 12) + topple * k * 3.0; tilt = topple * min(1.0, max(0.0, (k - n * 0.35) / 4)) * 0.5
        dy = -topple * max(0.0, k - n * 0.35) * 0.35
        Rk = Ry(yaw) @ rot(0, 0, -tilt); ck = np.array([dx, max(0.25, y + dy), dz])
        e = OB.envelope(); m = e.mesh0
        Rlie = Rk @ rot(-math.pi / 2, 0, 0)
        ms.append(place(m, ck, Rlie))
        def icon(s): UI.icon(s, 'handset', 30, s.h * 0.5, 24, a=0.85); s.line([(14, s.h * 0.8), (46, s.h * 0.2)], 3.0, 0.95, burg=True)
        hw, hh = 11.0, 5.5
        q = np.array([(-hw + 1, hh - 1, -0.1), (hw - 1, hh - 1, -0.1), (hw - 1, -hh + 1, -0.1), (-hw + 1, -hh + 1, -0.1)]) @ Rlie.T + ck
        decs.append(_decal(q, (100.0, 45.0), icon, label=PAPER))
    o = Obj(merge(*ms), 'envelope_pile', size=(30, n * 0.42, 16)); o.decals = decs
    return o

def group_photo(w=40.0, h=30.0, cut=(1, 1, 1, 1)):
    """a group photo in a frame with moulding and glass (navy shine): four people stand in a row; cut = which of
    the four are still there (0 = cut out / blown away: a white silhouette hole). Stands on its easel back."""
    fr = S.pframe((0, h / 2, 0), w, h, border=3.2, depth=2.4, labels=(WOODD, WOOD, PICT), mat=None, corner=1.2)
    leg = S.prbox((0, h * 0.35, 6.0), (4.0, h * 0.7, 1.0), corner=0.8, edge=0.4, axis=2, R=rot(-0.35, 0, 0), label=WOODD)
    def pic(s):
        sh = s.h; s.rrect(0, 0, 100, sh, 0.5, tone=0.07, stroke=0.0, a=0.0)
        s.line([(0, sh * 0.62), (100, sh * 0.58)], 1.0, 0.4)
        for k in range(4):
            cx = 17 + k * 22
            if cut[k]:
                s.circle(cx, sh * 0.28, 6.5, tone=0.30); s.rrect(cx - 9, sh * 0.40, 18, sh * 0.52, 7, tone=0.22, stroke=1.2, a=0.8)
            else:
                s.circle(cx, sh * 0.28, 6.5, tone=0.0, stroke=1.4, a=0.85); s.rrect(cx - 9, sh * 0.40, 18, sh * 0.52, 7, tone=0.0, stroke=1.4, a=0.85)
    iw, ih = w - 6.4, h - 6.4
    q = np.array([(-iw / 2, h / 2 + ih / 2, -0.6), (iw / 2, h / 2 + ih / 2, -0.6), (iw / 2, h / 2 - ih / 2, -0.6), (-iw / 2, h / 2 - ih / 2, -0.6)])
    o = Obj(merge(fr, leg), 'group_photo', anchors=dict(fig0=(-iw * 0.33, h / 2, -0.8), fig1=(-iw * 0.11, h / 2, -0.8), fig2=(iw * 0.11, h / 2, -0.8), fig3=(iw * 0.33, h / 2, -0.8)), size=(w, h, 3))
    o.decals = [_decal(q, (100.0, 100.0 * ih / iw), pic, label=PICT)]
    return o

def cutout(kind='briefcase', h=14.0):
    """a flat paper cut-out figure (a person holding a briefcase / with a partner / pushing a pram / with a suitcase),
    stiff card with soft rounded edges; stands on its feet at the origin, faces -z"""
    ms = [S.pball((0, h * 0.86, 0), (h * 0.11, h * 0.11, 0.08), label=CARD, n=12), S.prbox((0, h * 0.52, 0), (h * 0.30, h * 0.40, 0.16), corner=h * 0.12, edge=0.07, axis=2, label=CARD)]
    for sx in (-1, 1): ms.append(S.prbox((sx * h * 0.07, h * 0.17, 0), (h * 0.10, h * 0.34, 0.16), corner=h * 0.04, edge=0.07, axis=2, label=CARD))
    if kind == 'briefcase': ms.append(S.prbox((h * 0.24, h * 0.30, 0), (h * 0.20, h * 0.15, 0.2), corner=h * 0.03, edge=0.08, axis=2, label=MID))
    if kind == 'suitcase': ms.append(S.prbox((h * 0.28, h * 0.22, 0), (h * 0.20, h * 0.30, 0.2), corner=h * 0.04, edge=0.08, axis=2, label=MID)); ms.append(S.ptube([(h * 0.28, h * 0.37, 0), (h * 0.28, h * 0.50, 0)], 0.15, label=DARK, n=5))
    if kind == 'pram':
        ms.append(S.pball((h * 0.42, h * 0.32, 0), (h * 0.18, h * 0.14, 0.12), label=MID, n=12))
        for sx in (0.32, 0.52): ms.append(place(S.pcyl((0, 0, 0), h * 0.05, 0.2, label=DARK, n=12), (h * sx, h * 0.06, 0), rot(math.pi / 2, 0, 0)))
    if kind == 'partner':
        ms.append(S.pball((h * 0.30, h * 0.83, 0), (h * 0.10, h * 0.10, 0.08), label=CARD, n=12)); ms.append(S.prbox((h * 0.30, h * 0.48, 0), (h * 0.26, h * 0.62, 0.16), corner=h * 0.11, edge=0.07, axis=2, label=SOFT))
    return Obj(merge(*ms), 'cutout_' + kind, size=(h * 0.6, h, 0.3))

# ------------------------------------------------------------------------------------------------ big set pieces
def giant_cheque(w=120.0, h=50.0, bounce=0.0, date_filled=0.0):
    """the giant cheque: a stiff card (120 x 50) with rounded corners and an EMPTY rounded date box; bounce bends it
    like rubber (-1..1). Faces -z, centred on the origin (y -25..25), its back at z = 0. anchors: left / right (the
    middles of its side edges, for grip 'cheque_sides')"""
    c = OB.cheque(w=w, h=h, bow=0.0, date_filled=date_filled)
    V, N, T, I = c.mesh0; V = np.asarray(V).copy()
    if bounce:
        u = V[:, 0] / (w / 2); V[:, 1] += bounce * 8.0 * (1 - u * u); V[:, 2] += -bounce * 4.0 * (1 - u * u)
    zt = float(V[:, 2].min())                                  # its thickness (the board's back is at z = 0)
    o = Obj((V, N, T, I), 'giant_cheque', anchors=dict(left=(-w / 2 + 2, 0, 0), right=(w / 2 - 2, 0, 0)), decals=c.decals,
            prims=[('rbox', (0, 0, zt / 2), (w / 2, h / 2, abs(zt) / 2 + 0.03), 0.03)], size=(w, h, 1))
    if bounce:
        for d in o.decals:
            q = np.asarray(d['quad']).copy(); u = q[:, 0] / (w / 2); q[:, 1] += bounce * 8.0 * (1 - u * u); q[:, 2] += -bounce * 4.0 * (1 - u * u); d['quad'] = q
    return o

def giant_pen(L=90.0, r=3.0):
    """a giant ballpoint pen (90 cm): a round barrel, a grip section, a clip, a click button and a cone tip; lying
    along +x with the tip at +x. anchors: grip0, grip1 (two fists on the barrel), tip"""
    prof = [(0, 0), (r * 0.9, 0), (r, 1.0), (r, L * 0.62), (r * 1.08, L * 0.64), (r * 1.08, L * 0.82), (r * 0.98, L * 0.84), (r * 0.6, L * 0.95), (r * 0.15, L), (0, L)]
    body = place(S.plathe2(prof, label=LIGHT, n=26, labels=[LIGHT, LIGHT, LIGHT, MID, MID, MID, METAL, METAL, METAL]), (0, 0, 0), rot(0, 0, -math.pi / 2))
    btn = place(S.pcyl((0, -3.5, 0), r * 0.55, 3.5, edge=0.6, label=MID, n=18), (0, 0, 0), rot(0, 0, -math.pi / 2))
    clip = S.prbox((L * 0.14, r + 0.8, 0), (L * 0.22, 1.0, 1.6), corner=0.5, edge=0.4, axis=1, label=METAL)
    return Obj(merge(body, btn, clip), 'giant_pen', anchors=dict(grip0=(L * 0.35, 0, 0), grip1=(L * 0.55, 0, 0), tip=(L, 0, 0)), prims=[('cap', (1, 0, 0), (L * 0.84, 0, 0), r)], size=(L, 2 * r, 2 * r))

def pedestal(h=110.0, w=45.0, top=None):
    """a museum plinth (110 high): a rounded box with a moulded top and base; top = an Obj placed on it"""
    ms = [S.prbox((0, 4.0, 0), (w + 6, 8.0, w + 6), corner=3.0, edge=2.0, axis=1, label=LIGHT), S.prbox((0, h / 2, 0), (w, h - 12, w), corner=3.0, edge=1.6, axis=1, label=WHITE),
          S.prbox((0, h - 3.0, 0), (w + 6, 6.0, w + 6), corner=3.0, edge=2.0, axis=1, label=LIGHT)]
    if top is not None: ms.append(top.at((0, h, 0)).mesh)
    return Obj(merge(*ms), 'pedestal', anchors=dict(top=(0, h, 0)), size=(w + 6, h, w + 6))

def pinky_statue(crack=0.0):
    """a stone statue of two hands locking little fingers (a pinky promise), on a round base. crack 0..1 opens a jagged
    crack down the middle (the halves lean apart)."""
    ms = [S.pcyl((0, 0, 0), 14.0, 5.0, edge=1.5, label=SOFT, n=28)]
    for sx in (-1, 1):
        sp = sx * crack * 2.0; lean = sx * crack * 0.06
        R_ = rot(0, 0, -lean)
        arm = [S.ptube([(sx * 10.0, 5.0, 0), (sx * 9.0, 18.0, 0), (sx * 6.0, 30.0, 0)], 4.2, label=SOFT, n=16)]
        arm.append(S.pball((sx * 5.0, 34.0, 0), (4.8, 5.8, 3.8), label=SOFT, n=14))                 # the fist
        for k in range(3): arm.append(S.pball((sx * 2.4, 31.5 + k * 2.7, -2.4), (1.9, 1.5, 1.6), label=SOFT, n=10))   # curled fingers
        arm.append(S.ptube([(sx * 1.6, 39.0, 0), (sx * 0.4, 41.5, 0), (-sx * 1.6, 41.8, 0)], 1.1, label=SOFT, n=10))   # the little finger hooking over
        arm.append(S.pball((sx * 7.6, 34.0, -3.0), (1.5, 2.6, 1.6), label=SOFT, n=10))                 # thumb
        ms.append(place(merge(*arm), (sp, 0, 0), R_))
    return Obj(merge(*ms), 'pinky_statue', size=(30, 44, 28))

def dumbbell(L=35.0):
    """a dumbbell (35 cm): a knurled round bar and two stacks of rounded weight plates. Lies along x."""
    bar = place(S.pcyl((0, -L / 2, 0), 1.6, L, edge=0.3, label=METAL, n=14), (0, 0, 0), rot(0, 0, math.pi / 2))
    pl = []
    for sx in (-1, 1):
        for k, (r_, t_) in enumerate(((10.0, 3.0), (8.0, 2.4))):
            x = sx * (L / 2 - 6.0 - k * 2.9)
            pl.append(place(S.pcyl((0, -t_ / 2, 0), r_, t_, edge=0.9, label=DARK, n=30), (x, 0, 0), rot(0, 0, math.pi / 2)))
    return Obj(merge(bar, *pl), 'dumbbell', anchors=dict(handle=(0, 0, 0)), size=(L, 20, 20))

def headstone(w=40.0, h=55.0):
    """a rounded stone headstone with a heart icon carved on it (a soft raised heart), on a low base slab, in grass"""
    ms = [S.prbox((0, 4.0, 0), (w + 14, 8.0, 26.0), corner=3.0, edge=1.6, axis=1, label=MID)]
    V, N, T, I = S.prbox((0, 8.0 + h / 2, 0), (w, h, 9.0), corner=3.0, edge=2.2, axis=2, label=SOFT)
    V = np.asarray(V).copy(); top = V[:, 1] > 8.0 + h * 0.62                                  # a round arched top
    xx = V[top, 0] / (w / 2); V[top, 1] = np.minimum(V[top, 1], 8.0 + h * 0.62 + (h * 0.38) * np.sqrt(np.clip(1 - xx ** 2, 0, 1)) + 0.0)
    ms.append((V, N, T, I))
    tt = np.linspace(0, 2 * math.pi, 34)
    hx = 0.40 * np.sin(tt) ** 3; hy = -(0.34 * np.cos(tt) - 0.13 * np.cos(2 * tt) - 0.05 * np.cos(3 * tt) - 0.03 * np.cos(4 * tt))
    pts = [(x * 22.0, 8.0 + h * 0.62 + y * 22.0, -4.9) for x, y in zip(hx, hy)]
    ms.append(S.ptube(pts, 0.9, label=MID, n=6, closed=True))
    return Obj(merge(*ms), 'headstone', anchors=dict(front=(0, 2.0, -16.0)), size=(w + 14, h + 8, 26))

def flowers(n=9, seed=2):
    """a small bunch of flowers lying down (heads at the origin end, stems along +x): round flower heads spread a
    little, the stems gathered into a bundle where the hand holds them (anchor 'handle'), leaves, a paper wrap"""
    rg = np.random.default_rng(seed); ms = []
    B = np.array([27.0, 2.6, 0.0])                                    # where the stems gather (the fist)
    for k in range(n):
        a = 2 * math.pi * k / n + rg.uniform(-0.3, 0.3); rr = 0.0 if k == 0 else rg.uniform(2.4, 4.4)
        p0 = np.array([rg.uniform(-1.0, 1.5) - (1.2 if k == 0 else 0.0), 2.6 + rr * math.sin(a) * 0.9, rr * math.cos(a)])
        end = B + np.array([6.0 + rg.uniform(0, 1.5), rg.uniform(-0.5, 0.5), rg.uniform(-0.5, 0.5)])
        mid = p0 + (B - p0) * 0.5
        ms.append(S.ptube([p0, mid, B + np.array([0, rg.uniform(-0.4, 0.4), rg.uniform(-0.4, 0.4)]), end], 0.3, label=MID, n=5))
        ms.append(S.pball(p0 - np.array([1.5, 0, 0]), (2.6, 2.9, 2.9), label=[LIGHT, SOFT, WHITE][k % 3], n=12))
        ms.append(S.pball(p0 + (B - p0) * 0.3 + np.array([0, 0.6, 0.8]), (2.8, 0.4, 1.0), R=rot(0.3 * k, 0.5 * k, 0), label=MID, n=8))
    wrap = S.plathe2([(0.0, 2.5), (6.4, 2.5), (5.2, 7.0), (3.4, 13.0), (1.7, 20.0), (1.1, 23.5), (0.0, 23.5)], label=PAPER, n=20)
    ms.append(place(wrap, (0, 2.6, 0), rot(0, 0, -math.pi / 2)))          # a paper cone round the stems, wide at the heads
    return Obj(merge(*ms), 'flowers', anchors=dict(handle=(B[0] + 1.8, B[1], 0.0)),
               prims=[('cap', (B[0] - 2.0, B[1], 0), (B[0] + 6.5, B[1], 0), 1.0), ('ell', (12.0, 2.6, 0), (11.0, 5.4, 5.4)), ('ell', (-1.5, 2.6, 0), (3.4, 7.0, 7.0))],
               size=(34, 10, 12))

def scoreboard(w=300.0, h=200.0, tallies=(3, 0), t_new=0.0):
    """a scoreboard (300 x 200) with rounded corners on two round posts: two phone icons side by side, tally marks
    under each (tallies = counts; t_new 0..1 draws one more under the right phone). Front faces -z."""
    ms = [S.prbox((0, 150.0 + h / 2, 0), (w, h, 14.0), corner=12.0, edge=4.0, axis=2, label=DARK)]
    ms.append(S.prbox((0, 150.0 + h / 2, -7.4), (w - 16, h - 16, 1.0), corner=8.0, edge=0.4, axis=2, label=WHITE))
    for sx in (-1, 1): ms.append(S.ptube([(sx * w * 0.32, 0, 6.0), (sx * w * 0.32, 160.0, 6.0)], 6.0, label=METAL, n=14))
    def face(s):
        sh = s.h
        s.line([(50, sh * 0.1), (50, sh * 0.9)], 1.6, 0.5)
        for k, cx in enumerate((25, 75)):
            s.rrect(cx - 8, sh * 0.12, 16, sh * 0.30, 3.0, tone=0.0, stroke=1.8, a=0.9)                  # a phone icon
            s.line([(cx - 3, sh * 0.37), (cx + 3, sh * 0.37)], 1.4, 0.8)
            n_ = tallies[k] + (1 if (k == 1 and t_new > 0) else 0)
            for j in range(n_):
                kk = t_new if (k == 1 and j == n_ - 1 and t_new > 0) else 1.0
                x = cx - 14 + (j % 5) * 6; y0 = sh * 0.55
                if j % 5 == 4: s.line([(cx - 16, y0 + sh * 0.2), (cx - 16 + 26 * kk, y0)], 2.6, 0.95, burg=True)
                else: s.line([(x, y0), (x, y0 + sh * 0.25 * kk)], 2.6, 0.95)
    q = np.array([(-w / 2 + 10, 150 + h - 10, -8.0), (w / 2 - 10, 150 + h - 10, -8.0), (w / 2 - 10, 160.0, -8.0), (-w / 2 + 10, 160.0, -8.0)])
    o = Obj(merge(*ms), 'scoreboard', size=(w, 150 + h, 14)); o.decals = [_decal(q, (100.0, 100.0 * (h - 20) / (w - 20)), face, label=WHITE)]
    return o

def paper_shield(h=60.0, holes=0):
    """a paper shield (60): a rounded heater shape, stiff card with a rolled rim, a strap behind; holes = how many
    ragged holes have been poked through (shown as dark round holes). Faces -z, centre at the origin."""
    th = np.linspace(0, 2 * math.pi, 48, endpoint=False); w = h * 0.78
    def outline(t):
        x = math.sin(t); y = math.cos(t)
        return (x * w / 2 * (1.0 if y > -0.2 else (1.0 + y * 0.6)), y * h / 2 * (0.75 if y > 0 else 1.0))
    P = [outline(t) for t in th]
    V = [(0, 0, -1.6)] + [(x, y, -1.6 + 1.2 * ((x / (w / 2)) ** 2)) for x, y in P]
    V = np.array(V); T = np.array([[0, 1 + i, 1 + (i + 1) % 48] for i in range(48)], np.int64)
    Nn = np.tile([0, 0, -1.0], (len(V), 1))
    ms = [two_sided(V, Nn, T, CARD, PAPERB)]
    ms.append(S.ptube([(x, y, -1.6 + 1.2 * ((x / (w / 2)) ** 2)) for x, y in P], 0.6, label=CARD, n=6, closed=True))
    ms.append(S.ptube([(-w * 0.25, 0, 0.0), (-w * 0.2, 0, 3.5), (w * 0.2, 0, 3.5), (w * 0.25, 0, 0.0)], 1.0, label=MID, n=6))
    rg = np.random.default_rng(9)
    for k in range(holes):
        x, y = rg.uniform(-w * 0.3, w * 0.3), rg.uniform(-h * 0.25, h * 0.25)
        ms.append(S.pcyl((x, y, -1.8), rg.uniform(1.5, 2.6), 0.15, label=BLACK, n=10, R=rot(math.pi / 2, 0, 0)))
    return Obj(merge(*ms), 'paper_shield', anchors=dict(handle=(0, 0, 3.0)), size=(w, h, 4))

def paper_plane(L=24.0):
    """a folded paper plane (nose at +x): a centre keel and two wings, each a thin folded sheet"""
    V = np.array([(L, 0, 0), (0, 0, -L * 0.38), (L * 0.05, 0, 0), (0, 0, L * 0.38), (0.0, -L * 0.18, 0), (L * 0.9, -0.5, 0)], float)
    T = np.array([[0, 1, 2], [0, 2, 3], [2, 4, 5], [2, 5, 0]], np.int64)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); Nn = np.zeros_like(V)
    for i_, t_ in enumerate(T): Nn[t_] += fn[i_]
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    return Obj(two_sided(V, Nn, T, PAPER, PAPERB), 'paper_plane', size=(L, L * 0.2, L * 0.76))

# ------------------------------------------------------------------------------------------------ vehicles
def _wheel(r=38.0, w=24.0, label_tyre=BLACK):
    """a car wheel lying along z (axle on z): a rounded tyre, a hub with five round bolts"""
    tyre = S.plathe2([(r * 0.62, -w / 2), (r * 0.92, -w / 2), (r, -w / 2 + 3.0), (r, w / 2 - 3.0), (r * 0.92, w / 2), (r * 0.62, w / 2)], label=label_tyre, n=32)
    hub = S.plathe2([(0, -w / 2 - 0.6), (r * 0.60, -w / 2 - 0.6), (r * 0.64, -w / 2 + 1.5), (r * 0.62, w / 2 - 1.0), (0, w / 2 - 1.0)], label=METAL, n=24)
    bolts = [S.pball((r * 0.22 * math.cos(a), -w / 2 - 0.9, r * 0.22 * math.sin(a)), 1.4, label=DARK, n=8) for a in np.linspace(0, 2 * math.pi, 6)[:-1]]
    return place(merge(tyre, hub, *bolts), (0, 0, 0), rot(math.pi / 2, 0, 0))

def tow_truck(spin=0.0, light=0.0):
    """a tow truck facing +x (drives right): a rounded cab (200 x 200 x 200) with a big windscreen and side window
    (navy glass), wheel arches, a flat bed (400 long) behind it, a crane arm with a hook on a chain at the back, a
    roof light bar (light 0..1 = which half is lit). Origin on the ground under the cab's back."""
    ms = []
    ms.append(S.prbox((100.0, 110.0, 0), (200.0, 160.0, 200.0), corner=22.0, edge=14.0, axis=2, label=LIGHT))           # cab
    ms.append(S.prbox((168.0, 175.0, 0), (64.0, 50.0, 186.0), corner=14.0, edge=10.0, axis=2, label=LIGHT))             # cab top
    ms.append(S.prbox((206.0, 150.0, 0), (4.0, 62.0, 170.0), corner=10.0, edge=1.2, axis=0, R=rot(0, 0, 0.25), label=GLASS))   # windscreen
    ms.append(S.prbox((145.0, 150.0, -101.0), (80.0, 52.0, 3.0), corner=10.0, edge=1.0, axis=2, label=GLASS))         # side window
    ms.append(S.prbox((145.0, 150.0, 101.0), (80.0, 52.0, 3.0), corner=10.0, edge=1.0, axis=2, label=GLASS))
    ms.append(S.prbox((70.0, 95.0, -101.5), (70.0, 110.0, 2.0), corner=10.0, edge=0.6, axis=2, label=SOFT))           # the door panel
    ms.append(S.prbox((70.0, 120.0, -103.0), (14.0, 3.0, 3.0), corner=1.4, edge=1.0, axis=0, label=METAL))            # handle
    ms.append(S.prbox((206.0, 60.0, 0), (16.0, 36.0, 200.0), corner=8.0, edge=6.0, axis=2, label=MID))                # bumper
    for sz in (-1, 1): ms.append(place(S.pcyl((0, 0, 0), 9.0, 3.0, edge=1.2, label=LIT, n=16), (210.0, 92.0, sz * 70.0), rot(0, 0, -math.pi / 2)))   # headlamps
    ms.append(S.prbox((-200.0, 70.0, 0), (400.0, 20.0, 200.0), corner=8.0, edge=6.0, axis=2, label=MID))             # the bed
    ms.append(S.prbox((-200.0, 44.0, 0), (400.0, 32.0, 140.0), corner=6.0, edge=4.0, axis=2, label=DARK))            # chassis
    for x in (130.0, -110.0, -290.0):                                                                                 # wheels and arches
        for sz in (-1, 1):
            ms.append(place(_wheel(), (x, 38.0, sz * 88.0), rot(0, 0, spin)))
            arch = [(x + 48.0 * math.cos(t), 38.0 + 48.0 * math.sin(t), sz * 101.0) for t in np.linspace(0.05, math.pi - 0.05, 12)]
            ms.append(S.ptube(arch, 4.0, label=DARK, n=8))
    # crane: an arm rising from the back of the bed, a chain and a hook
    ms.append(S.prbox((-330.0, 120.0, 0), (30.0, 80.0, 40.0), corner=8.0, edge=5.0, axis=2, label=DARK))
    ms.append(S.prbox((-370.0, 175.0, 0), (120.0, 18.0, 22.0), corner=8.0, edge=5.0, axis=2, R=rot(0, 0, 0.35), label=METAL))
    chain = [S.ptube([(-422.0 + 1.5 * math.sin(k), 192.0 - k * 7.0 + 3.5 * math.cos(t), 2.5 * math.sin(t) * (1 if k % 2 else 0) + 2.5 * math.cos(t) * (0 if k % 2 else 0))
                      for t in np.linspace(0, 2 * math.pi, 9)], 0.9, label=METAL, n=5, closed=True) for k in range(12)]
    ms += chain
    hook = [(-422.0, 106.0, 0), (-422.0, 98.0, 0), (-418.0, 92.0, 0), (-411.0, 92.0, 0), (-408.0, 98.0, 0), (-410.0, 103.0, 0)]
    ms.append(S.ptube(hook, 2.2, label=METAL, n=10))
    # roof light bar
    ms.append(S.prbox((150.0, 206.0, 0), (36.0, 10.0, 130.0), corner=4.0, edge=3.5, axis=2, label=DARK))
    for sz in (-1, 1): ms.append(S.prbox((150.0, 213.0, sz * 32.0), (30.0, 9.0, 56.0), corner=4.0, edge=3.6, axis=2, label=LIT if (light > 0.5) == (sz > 0) else SOFT))
    return Obj(merge(*ms), 'tow_truck', anchors=dict(hook=(-415.0, 92.0, 0), cab_door=(70.0, 95.0, -102.0)), size=(640, 220, 220))

def moving_van(doors=0.0, spin=0.0):
    """a box van (500 x 200 x 250) facing +x: a cab with rounded front, a tall box body with rounded roof edges,
    two rear doors (doors 0 closed .. 1 swung open), wheels and arches. Origin on the ground under the box's back."""
    ms = []
    ms.append(S.prbox((180.0, 255.0 / 2 + 20, 0), (360.0, 230.0, 210.0), corner=10.0, edge=16.0, axis=2, label=WHITE))          # the box
    ms.append(S.prbox((430.0, 100.0, 0), (140.0, 150.0, 200.0), corner=24.0, edge=14.0, axis=2, label=LIGHT))                     # cab
    ms.append(S.prbox((500.0, 140.0, 0), (4.0, 50.0, 170.0), corner=10.0, edge=1.2, axis=0, R=rot(0, 0, 0.3), label=GLASS))
    ms.append(S.prbox((450.0, 140.0, -101.0), (70.0, 46.0, 3.0), corner=10.0, edge=1.0, axis=2, label=GLASS))
    ms.append(S.prbox((505.0, 50.0, 0), (14.0, 30.0, 200.0), corner=7.0, edge=5.0, axis=2, label=MID))
    for x in (90.0, 270.0, 450.0):
        for sz in (-1, 1): ms.append(place(_wheel(36.0, 22.0), (x, 36.0, sz * 90.0), rot(0, 0, spin)))
    for sz in (-1, 1):                                                                                                         # the rear doors
        hinge = np.array([0.0, 20.0, sz * 104.0]); a = doors * math.radians(100.0) * sz
        Rd = rot(0, -a, 0)
        d = S.prbox((0, 125.0, -sz * 52.0), (4.0, 210.0, 102.0), corner=6.0, edge=1.6, axis=0, label=LIGHT)
        dh = S.ptube([(-3.0, 95.0, -sz * 92.0), (-3.0, 145.0, -sz * 92.0)], 1.2, label=METAL, n=8)
        ms.append(place(merge(d, dh), hinge + np.array([-2.0, 0, 0]), Rd))
    ms.append(S.prbox((-6.0, 30.0, 0), (14.0, 12.0, 200.0), corner=5.0, edge=4.0, axis=2, label=DARK))                          # step bumper
    return Obj(merge(*ms), 'moving_van', anchors=dict(back=(-4.0, 30.0, 0)), size=(520, 255, 215))

# ------------------------------------------------------------------------------------------------ furniture and set pieces
def fridge(w=70.0, d=70.0, h=180.0):
    """a fridge (70 x 70 x 180) with rounded edges: two doors (freezer on top), long rounded handles, a kick plate.
    Front faces -z. anchors: corners under the bottom (for carrying)."""
    ms = [S.prbox((0, h / 2 + 3.0, 0), (w, h - 6.0, d), corner=6.0, edge=4.0, axis=1, label=WHITE)]
    ms.append(S.prbox((0, 4.0, -d / 2 + 6.0), (w - 6, 8.0, 4.0), corner=2.0, edge=1.5, axis=0, label=DARK))
    ms.append(S.prbox((0, h * 0.66, -d / 2 - 0.4), (w - 2, 1.0, 1.0), corner=0.4, edge=0.4, axis=0, label=MID))      # the gap between the doors
    for (y0, y1) in ((h * 0.70, h * 0.92), (h * 0.30, h * 0.60)):
        ms.append(S.ptube([(w / 2 - 7.0, y0, -d / 2 - 1.0), (w / 2 - 7.0, y0, -d / 2 - 4.0), (w / 2 - 7.0, y1, -d / 2 - 4.0), (w / 2 - 7.0, y1, -d / 2 - 1.0)], 1.4, label=METAL, n=10))
    return Obj(merge(*ms), 'fridge', anchors=dict(bl=(-w / 2, 0, -d / 2), br=(w / 2, 0, -d / 2), bbl=(-w / 2, 0, d / 2), bbr=(w / 2, 0, d / 2)),
               prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, d / 2), 4.0)], size=(w, h, d))

def smoke_alarm_ceiling(nx=10, nz=6, w=400.0, d=150.0, doors=1.0):
    """a ceiling panel (400 x 150) covered in 60 round smoke alarms (12 cm), every battery door hanging open on its
    hinge (a dark battery bay shows). Seen from below: built hanging under y = 0, facing -y.
    v13: doors = 0..1 (how far every door has swung open) or a function (i, j) -> 0..1 (row by row...)"""
    ms = [S.prbox((0, 2.0, 0), (w + 20, 4.0, d + 20), corner=4.0, edge=1.0, axis=1, label=LIGHT)]
    rg = np.random.default_rng(6)
    for i in range(nx):
        for j in range(nz):
            x = -w / 2 + (i + 0.5) * w / nx; z = -d / 2 + (j + 0.5) * d / nz
            ms.append(S.plathe2([(0, 0), (6.0, 0), (6.0, -1.6), (5.4, -3.0), (0, -3.4)], (x, 0, z), label=WHITE, n=24))
            ms.append(S.pcyl((x, -3.5, z), 1.2, 0.3, edge=0.1, label=DARK, n=10))
            # the battery door: hinged on one side, hanging down 70-110 deg
            a = math.radians(rg.uniform(70, 110)) * (doors(i, j) if callable(doors) else doors); hx = x - 2.4
            door = S.prbox((2.4, -0.25, 0), (4.8, 0.5, 3.6), corner=0.8, edge=0.2, axis=1, label=WHITE)
            ms.append(place(door, (hx, -3.0, z - 4.0), rot(0, 0, -a)))
            if a > 0.05: ms.append(S.prbox((x, -3.15, z - 4.0), (4.6, 0.3, 3.4), corner=0.6, edge=0.1, axis=1, label=BLACK))     # the empty bay shows once it opens
    return Obj(merge(*ms), 'smoke_alarm_ceiling', size=(w + 20, 8, d + 20))

STAND_SEAT = 45.0                     # seat top above its tier (v13)
def stadium_seats(w=1200.0, rows=8):
    """every seat of stadium_stand as (x, seat_top_y, seat_z, tier_floor_y): who sits where"""
    out = []; rd, rh = 80.0, 45.0
    for r in range(rows):
        for x in np.arange(-w / 2 + 30, w / 2 - 20, 50.0):
            if abs(((x + w / 2) % 300.0) - 150.0) < 30: continue
            out.append((float(x), r * rh + rh + STAND_SEAT, r * rd + rd * 0.55, r * rh + rh))
    return out
def stadium_stand(w=1200.0, rows=8):
    """an empty stadium stand (1200 wide): stepped concrete tiers with rounded nosings, a row of rounded seat shells
    on each tier, aisle steps, a rail along the front. Front faces -z, front edge at z = 0."""
    ms = []; rd, rh = 80.0, 45.0
    for r in range(rows):
        y = r * rh; z = r * rd
        ms.append(S.prbox((0, y + rh / 2, z + rd / 2), (w, rh, rd), corner=4.0, edge=3.0, axis=0, label=LIGHT))
        for x in np.arange(-w / 2 + 30, w / 2 - 20, 50.0):
            if abs(((x + w / 2) % 300.0) - 150.0) < 30: continue                          # an aisle every 3 m
            ms.append(S.prbox((x, y + rh + STAND_SEAT - 3.0, z + rd * 0.55), (40.0, 6.0, 38.0), corner=10.0, edge=2.5, axis=1, label=SOFT, n=3, m=2))   # v13: a real 45 cm seat
            ms.append(S.ptube([(x, y + rh, z + rd * 0.55), (x, y + rh + STAND_SEAT - 6.0, z + rd * 0.55)], 2.2, label=METAL, n=8))             # its stem
            ms.append(S.prbox((x, y + rh + STAND_SEAT + 20.0, z + rd * 0.80), (40.0, 36.0, 4.0), corner=12.0, edge=2.0, axis=2, R=rot(-0.15, 0, 0), label=SOFT, n=3, m=2))
    ms.append(S.ptube([(-w / 2, 105.0, -10.0), (w / 2, 105.0, -10.0)], 2.4, label=METAL, n=10))
    for x in np.arange(-w / 2, w / 2 + 1, 150.0): ms.append(S.ptube([(x, 0, -10.0), (x, 105.0, -10.0)], 1.8, label=METAL, n=8))
    return Obj(merge(*ms), 'stadium_stand', size=(w, rows * rh + 80, rows * rd))

def avatar_umbrella(open_=1.0, holes=True, n_av=46, seed=12, L=150.0):
    """the umbrella of 'friends' (2 m wide): its canopy printed with round avatar badges (a circle with a head and
    shoulders) and - holes=True - full of round holes (rain falls through them). Shape and handle as objects.umbrella
    (handle grip at the origin, shaft up +y). anchors: handle (0,0,0), top, runner(open_) where the runner sits"""
    r = 100.0
    u = OB.umbrella(open_=open_, r=r, L=L, res=3)
    V, N, T, I = u.mesh0; V = np.asarray(V); N = np.asarray(N); I = np.asarray(I).copy(); T = np.asarray(T)
    rg = np.random.default_rng(seed)
    hole_c = []
    if holes and open_ > 0.5:                                             # holes='mark' = where they are, the cloth left whole
        cen = V[T].mean(1); keep = np.ones(len(T), bool); canopy = cen[:, 1] > L * 0.55
        for k in range(16):
            a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(25, 88); c = np.array([rr * math.cos(a), 0, rr * math.sin(a)])
            hr = rg.uniform(5.0, 8.0); hole_c.append((c, hr))
            keep &= ~(canopy & (np.hypot(cen[:, 0] - c[0], cen[:, 2] - c[2]) < hr))
        if holes != 'mark': T = T[keep]; I = I[keep]
    ms = [(V, N, T, I)]
    if open_ > 0.6:                                                       # the avatar badges, laid on the top of the canopy
        top = V[(V[:, 1] > L * 0.55)]
        for k in range(n_av):
            a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(14, 90 * open_)
            if any(np.hypot(rr * math.cos(a) - c[0], rr * math.sin(a) - c[2]) < hr + 7.0 for c, hr in hole_c): continue
            d = np.hypot(top[:, 0] - rr * math.cos(a), top[:, 2] - rr * math.sin(a)); p = top[np.argmin(d)]
            nrm = np.array([p[0], 0, p[2]]) / max(1e-6, math.hypot(p[0], p[2])) * min(1.0, rr / 120.0) + np.array([0, 1.0, 0]); nrm /= np.linalg.norm(nrm)
            Rb = S.rot(0, 0, 0) if False else None
            z_ = np.cross(nrm, [1.0, 0, 0]); z_ /= np.linalg.norm(z_); x_ = np.cross(z_, nrm); R = np.c_[x_, nrm, z_]
            ms.append(place(S.pcyl((0, 0, 0), 5.2, 0.25, edge=0.1, label=LIGHT, n=18), p + nrm * 0.4, R))
            ms.append(place(S.pball((0, 0.3, 1.2), (1.5, 0.3, 1.5), label=MID, n=8), p + nrm * 0.4, R))
            ms.append(place(S.pball((0, 0.3, -1.8), (2.6, 0.3, 1.4), label=MID, n=8), p + nrm * 0.4, R))
    hc = L - 2.0; sag = (12.0 + 30.0 * (1 - open_)) * (r / 52.0) + (0 if open_ > 0.5 else 30)
    o = Obj(merge(*ms), 'avatar_umbrella', anchors=dict(handle=(0, 0, 0), top=(0, hc, 0), runner=(0, hc - sag * 1.35 - 1.2, 0) if open_ > 0.5 else (0, 50.0 + 40.0 * open_, 0)),
            prims=u.prims, size=(2 * r * (0.1 + 0.9 * open_), L + 15, 2 * r * (0.1 + 0.9 * open_)))
    o.holes = hole_c
    def hole_ring(c, hr, n=28):                                           # a hole's edge on the cloth (umbrella coords)
        aa = np.linspace(0, 2 * math.pi, n, endpoint=False); P = []
        for a_ in aa:
            x, z = c[0] + hr * math.cos(a_), c[2] + hr * math.sin(a_); rr = math.hypot(x, z)
            u = 2.0 / math.pi * math.asin(min(1.0, rr / r)); P.append((x, hc - sag * (1 - math.cos(u * math.pi / 2)), z))
        return np.array(P)
    o.hole_ring = hole_ring
    return o

def deckchair(lean=0.0):
    """a wooden deckchair: two frames, a striped fabric sling sagging between the top rail and the front rail,
    lean 0..1 tips the back further. Sitter faces -z; origin on the ground at the front. anchor 'seat'"""
    ms = []; back = math.radians(38.0 + 14.0 * lean)
    for sx in (-1, 1):
        x = sx * 30.0
        ms.append(S.prbox((x, 45.0, 30.0), (4.0, 4.0, 110.0), corner=1.6, edge=1.2, axis=2, R=rot(-0.48, 0, 0), label=WOOD))      # the long rail
        ms.append(S.prbox((x, 30.0, 10.0), (4.0, 4.0, 70.0), corner=1.6, edge=1.2, axis=2, R=rot(0.62, 0, 0), label=WOOD))       # the leg frame
        ms.append(S.prbox((x, 25.0, 60.0), (4.0, 4.0, 55.0), corner=1.6, edge=1.2, axis=2, R=rot(-1.1 + back - 0.66, 0, 0), label=WOOD))
    for z, y in ((0.0, 22.0), (75.0, 82.0)): ms.append(S.ptube([(-31.0, y, z), (31.0, y, z)], 1.8, label=WOOD, n=8))
    # the sling: from the top rail down to a sag and up to the front rail
    nv = 12; Vs = []
    for j in range(nv):
        u = j / (nv - 1); z = 75.0 * (1 - u); y = 82.0 * (1 - u) + 22.0 * u - 28.0 * math.sin(math.pi * u) ** 1.2
        for x in np.linspace(-28.0, 28.0, 8): Vs.append((x, y, z))
    Vs = np.array(Vs); Ts = []
    for j in range(nv - 1):
        for i in range(7): k0 = j * 8 + i; Ts += [(k0, k0 + 8, k0 + 1), (k0 + 1, k0 + 8, k0 + 9)]
    Ts = np.array(Ts, np.int64); fn = np.cross(Vs[Ts[:, 1]] - Vs[Ts[:, 0]], Vs[Ts[:, 2]] - Vs[Ts[:, 0]]); Ns = np.zeros_like(Vs)
    for i_, t_ in enumerate(Ts): Ns[t_] += fn[i_]
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True) + 1e-9
    sl = two_sided(Vs, Ns, Ts, FABRIC, FABRIC)
    lab = np.asarray(sl[3]).copy(); cx = Vs[Ts].mean(1)[:, 0]
    lab[:len(Ts)] = np.where((np.floor((cx + 28.0) / 8.0) % 2) == 0, SOFT, WHITE)          # stripes
    ms.append((sl[0], sl[1], sl[2], lab))
    return Obj(merge(*ms), 'deckchair', anchors=dict(seat=(0, 32.0, 35.0)), size=(66, 90, 110))

def tightrope(w=800.0, h=300.0):
    """a tightrope between two round poles (each with guy wires, a little platform and a round cap); the rope sags a
    little. anchors: left_top, right_top, along(u) via rope_at"""
    ms = []
    for sx in (-1, 1):
        x = sx * w / 2
        ms.append(S.ptube([(x, 0, 0), (x, h + 20.0, 0)], 7.0, label=WOODD, n=14))
        ms.append(S.pball((x, h + 22.0, 0), 9.0, label=DARK, n=12))
        ms.append(S.prbox((x - sx * 22.0, h - 4.0, 0), (50.0, 6.0, 50.0), corner=6.0, edge=2.0, axis=1, label=WOOD))
        for sz in (-1, 1): ms.append(S.ptube([(x, h, 0), (x + sx * 120.0, 0, sz * 90.0)], 0.6, label=DARK, n=5))
    pts = [(-w / 2 + w * u, h + 4.0 - 14.0 * math.sin(math.pi * u), 0) for u in np.linspace(0, 1, 30)]
    ms.append(S.ptube(pts, 1.1, label=DARK, n=8))
    return Obj(merge(*ms), 'tightrope', anchors=dict(left_top=(-w / 2 + 30, h + 4, 0), right_top=(w / 2 - 30, h + 4, 0)), size=(w + 240, h + 30, 180))

def rope_at(u, w=800.0, h=300.0):
    return np.array([-w / 2 + w * u, h + 4.0 - 14.0 * math.sin(math.pi * u) + 1.1, 0.0])

def bentwood_chair():
    """a cafe bentwood chair: a round seat, four splayed legs with a ring, a curved back hoop. {'seat', 'back'}; sitter faces -z"""
    seat = [S.pcyl((0, 44.0, 0), 20.0, 3.0, edge=1.2, label=WOODD, n=28)]
    for (sx, sz) in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        seat.append(S.ptube([(sx * 13.0, 44.0, sz * 13.0), (sx * 17.0, 0.5, sz * 17.0)], 1.4, label=WOODD, n=8))
    seat.append(S.ptube([(15.0 * math.cos(t), 18.0, 15.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24)], 0.9, label=WOODD, n=6, closed=True))
    back = [S.ptube([(17.0 * math.cos(t), 47.0 + 42.0 * math.sin(t * 0.5 + 0.2) ** 0.5 if False else 47.0, 0) for t in [0]], 1.0, label=WOODD)] if False else []
    hoop = [(-15.0, 46.0, 14.0), (-17.0, 66.0, 18.0), (-14.0, 86.0, 21.0), (0.0, 92.0, 22.0), (14.0, 86.0, 21.0), (17.0, 66.0, 18.0), (15.0, 46.0, 14.0)]
    back.append(S.ptube(hoop, 1.3, label=WOODD, n=8))
    back.append(S.ptube([(-11.0, 64.0, 19.0), (0.0, 61.0, 19.5), (11.0, 64.0, 19.0)], 1.0, label=WOODD, n=6))
    return dict(seat=merge(*seat), back=merge(*back))

def cafe_table(r=35.0, h=74.0):
    """a round cafe table (70 cm): a rounded top with a lip, a turned pedestal, a cross foot"""
    ms = [S.pcyl((0, h - 3.0, 0), r, 3.0, edge=1.2, label=LIGHT, n=36)]
    ms.append(S.plathe2([(0, 2.0), (2.6, 2.0), (2.0, 10.0), (2.0, h - 10.0), (4.0, h - 4.5), (6.0, h - 3.0), (0, h - 3.0)], label=METAL, n=16))
    for a in (0, math.pi / 2):
        ms.append(S.prbox((0, 1.5, 0), (52.0, 3.0, 5.0), corner=2.0, edge=1.2, axis=1, R=rot(0, a, 0), label=METAL))
    return Obj(merge(*ms), 'cafe_table', anchors=dict(top=(0, h, 0)), size=(2 * r, h, 2 * r))

def popcorn(h=18.0, r=8.5):
    """a popcorn tub: a striped paper tub with a rolled rim, heaped with lumpy popcorn"""
    prof = [(0, 0), (r * 0.72, 0), (r, h), (r + 0.4, h + 0.4), (r - 0.3, h + 0.6), (0, h)]
    tub = S.plathe2(prof, label=WHITE, n=24)
    V, N, T, I = tub; I = np.asarray(I).copy(); cen = np.asarray(V)[np.asarray(T)].mean(1)
    I[(np.floor((np.arctan2(cen[:, 2], cen[:, 0]) + math.pi) / (2 * math.pi) * 12) % 2 == 0) & (cen[:, 1] < h)] = SOFT
    ms = [(V, N, T, I)]
    rg = np.random.default_rng(3)
    for k in range(40):
        a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(0, r - 1.0)
        ms.append(S.pball((rr * math.cos(a), h + 1.0 + rg.uniform(0, 4.5) * (1 - rr / r), rr * math.sin(a)), (1.3, 1.1, 1.2), label=WHITE, n=7))
    rad = lambda y: r * (0.72 + 0.28 * y / h)
    prims = [('cyl', (0, y0, 0), (0, y1, 0), rad(y1)) for y0, y1 in ((0, h * 0.34), (h * 0.34, h * 0.67), (h * 0.67, h))]
    prims += [('cyl', (0, h, 0), (0, h + 0.6, 0), r + 0.4), ('ell', (0, h + 1.0, 0), (r - 0.8, 4.2, r - 0.8))]
    return Obj(merge(*ms), 'popcorn', anchors=dict(handle=(0, h * 0.4, -r * 0.85), rim=(0, h * 0.70, 0), top=(0, h + 3.0, 0)), prims=prims, size=(2 * r, h + 6, 2 * r))

def cinema_seat(flip=0.0):
    """an upholstered cinema seat: padded back, two armrests with cup holders, a flip-up cushion (flip 0 = down,
    1 = folded up). Sitter faces -z; origin on the floor. {'seat', 'back'}"""
    a = flip * math.radians(80)
    cush = place(S.prbox((0, 0, -24.0), (50.0, 10.0, 48.0), corner=8.0, edge=4.0, axis=1, label=FABRIC), (0, 44.0, 2.0), rot(a, 0, 0))
    back = [S.prbox((0, 72.0, 22.0), (52.0, 66.0, 12.0), corner=10.0, edge=5.0, axis=2, R=rot(-0.12, 0, 0), label=FABRIC)]
    for sx in (-1, 1):
        back.append(S.prbox((sx * 30.0, 32.0, 2.0), (8.0, 64.0, 50.0), corner=4.0, edge=2.5, axis=1, label=DARK))
        back.append(S.pcyl((sx * 30.0, 62.0, -18.0), 3.6, 2.4, edge=0.6, label=BLACK, n=14))
    return dict(seat=merge(cush), back=merge(*back))

def cinema_screen(w=400.0, h=200.0, bright=0.0):
    """a cinema screen (400 x 200) with rounded corners in a dark frame and soft curtains at both sides"""
    ms = [S.prbox((0, h / 2, 2.0), (w + 30, h + 30, 4.0), corner=10.0, edge=2.0, axis=2, label=BLACK),
          S.prbox((0, h / 2, 0), (w, h, 1.0), corner=8.0, edge=0.4, axis=2, label=LIT if bright > 0.5 else LIGHT)]
    for sx in (-1, 1):
        for k in range(6): ms.append(S.prbox((sx * (w / 2 + 25.0 + k * 9.0), h / 2, -4.0 + (k % 2) * 3.0), (12.0, h + 60.0, 5.0), corner=2.8, edge=2.4, axis=1, label=FABRIC))
    return Obj(merge(*ms), 'cinema_screen', size=(w + 160, h + 60, 10))

def freestanding_door(cob=0.0):
    """a freestanding door (250 x 240): a piece of wall on its own with a door in it - rounded panel moulding, a round
    knob, a frame. cob 0..1 grows cobwebs in its corners (fine graphite strands). Front faces -z, on the ground."""
    ms = [S.prbox((0, 120.0, 6.0), (250.0, 240.0, 12.0), corner=3.0, edge=2.0, axis=2, label=LIGHT)]
    ms.append(S.prbox((0, 101.0, -0.6), (100.0, 206.0, 4.0), corner=2.0, edge=1.0, axis=2, label=WOOD))
    for (x0, y0, ww, hh) in ((0, 150.0, 70.0, 70.0), (0, 58.0, 70.0, 80.0)):
        ms.append(S.prbox((x0, y0, -3.0), (ww, hh, 1.6), corner=6.0, edge=0.8, axis=2, label=WOOD))
    for (ox, oy, ww, hh) in ((-54.0, 104.0, 8.0, 212.0), (54.0, 104.0, 8.0, 212.0), (0, 210.0, 116.0, 8.0)):
        ms.append(S.prbox((ox, oy, -2.0), (ww, hh, 6.0), corner=2.0, edge=1.6, axis=2, label=LIGHT))
    ms.append(S.pball((38.0, 100.0, -6.0), 3.4, label=METAL, n=12)); ms.append(S.pcyl((38.0, 100.0, -3.0), 4.0, 1.0, label=METAL, n=14, R=rot(math.pi / 2, 0, 0)))
    o = Obj(merge(*ms), 'freestanding_door', anchors=dict(knob=(38.0, 100.0, -9.0)), size=(250, 240, 14))
    if cob > 0:
        def webs(ink, cam, o, cob=cob):
            for (cx, cy, sx, sy) in ((-50.0, 206.0, 1, -1), (50.0, 206.0, -1, -1)):
                for k in range(7):
                    a = (k / 6.0) * math.pi / 2; L = 34.0 * cob
                    p0 = o.w((cx, cy, -4.5)); p1 = o.w((cx + sx * L * math.cos(a), cy + sy * L * math.sin(a), -4.5))
                    xy, z = cam.proj(np.array([p0, p1]))
                    if (z > 1).all(): ink.pencil_line(xy.astype(np.float32), w=0.8 * ink.W / 1920.0, alpha=0.45, wob=0.3, tag='cw%d%d' % (sx, k))
                for r_ in np.linspace(0.3, 1.0, 4) * 34.0 * cob:
                    pts = [o.w((cx + sx * r_ * math.cos(a), cy + sy * r_ * math.sin(a) - 1.5 * math.sin(a * 2), -4.5)) for a in np.linspace(0, math.pi / 2, 9)]
                    xy, z = cam.proj(np.array(pts))
                    if (z > 1).all(): ink.pencil_line(xy.astype(np.float32), w=0.7 * ink.W / 1920.0, alpha=0.4, wob=0.3, tag='cr%d%d' % (sx, int(r_)))
        o.post_draw = webs
    return o

def bus_shelter(w=300.0, d=150.0, h=250.0):
    """a bus stop shelter (300 x 150 x 250): four rounded posts, a curved roof, a glass back panel (navy shine), a
    bench. The open side faces -z."""
    ms = []
    for sx in (-1, 1):
        for sz in (-1, 1): ms.append(S.ptube([(sx * (w / 2 - 6), 0, sz * (d / 2 - 6)), (sx * (w / 2 - 6), h - 8, sz * (d / 2 - 6))], 4.0, label=METAL, n=12))
    nr = 10; Vr = []
    for j in range(nr):
        u = j / (nr - 1); z = -d / 2 - 10 + (d + 20) * u; y = h + 10.0 * math.sin(math.pi * u)
        for x in (-w / 2 - 8, w / 2 + 8): Vr.append((x, y, z))
    roof = S.prbox((0, h + 4.0, 0), (w + 16, 6.0, d + 20), corner=6.0, edge=2.6, axis=1, label=LIGHT)
    V_, N_, T_, I_ = roof; V_ = np.asarray(V_).copy(); V_[:, 1] += 10.0 * np.sin(np.pi * np.clip((V_[:, 2] + d / 2 + 10) / (d + 20), 0, 1))
    ms.append((V_, N_, T_, I_))
    ms.append(S.prbox((0, 45.0, d / 2 - 28.0), (w - 40, 5.0, 36.0), corner=3.0, edge=2.0, axis=1, label=WOOD))
    for sx in (-1, 1): ms.append(S.prbox((sx * (w / 2 - 40), 22.0, d / 2 - 28.0), (5.0, 44.0, 30.0), corner=2.0, edge=1.4, axis=1, label=METAL))
    o = Obj(merge(*ms), 'bus_shelter', anchors=dict(bench=(0, 48.0, d / 2 - 28.0)), size=(w + 16, h + 20, d + 20))
    return see_through(o, [((-w / 2 + 8, h * 0.15, d / 2 - 6), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), w - 16, h * 0.8, 6.0)], tint=0.05, tag='bsh')

def street_clock(hour=10.0, minute=10.0, h=300.0):
    """a street clock: a round face (50) in a rounded case on top of a fluted post with a moulded base. The face
    shows the time (hands creep). Front faces -z."""
    ms = [S.plathe2([(0, 0), (22.0, 0), (22.0, 6.0), (14.0, 10.0), (12.0, 30.0), (9.0, 36.0), (9.0, h - 40.0), (12.0, h - 34.0), (12.0, h - 30.0), (0, h - 30.0)], label=DARK, n=24)]
    ms.append(place(S.pcyl((0, -9.0, 0), 31.0, 18.0, edge=5.0, label=DARK, n=40), (0, h, 0), rot(math.pi / 2, 0, 0)))
    ms.append(S.pball((0, h + 34.0, 0), 5.0, label=DARK, n=12))
    def face(s):
        c = 50; s.circle(c, c, 47, tone=0.0, stroke=1.4, a=0.8)
        for k in range(12): a = k * math.pi / 6; s.line([(c + 40 * math.sin(a), c - 40 * math.cos(a)), (c + 45 * math.sin(a), c - 45 * math.cos(a))], 2.0, 0.85)
        am = minute / 60 * 2 * math.pi; ah = (hour % 12 + minute / 60) / 12 * 2 * math.pi
        s.line([(c, c), (c + 26 * math.sin(ah), c - 26 * math.cos(ah))], 3.2, 0.95); s.line([(c, c), (c + 40 * math.sin(am), c - 40 * math.cos(am))], 2.0, 0.95)
        s.circle(c, c, 2.5, tone=0.6)
    r_ = 25.0
    q = np.array([(-r_, h + r_, -9.3), (r_, h + r_, -9.3), (r_, h - r_, -9.3), (-r_, h - r_, -9.3)])
    ms.append(place(S.pcyl((0, -0.5, 0), r_, 0.6, edge=0.2, label=WHITE, n=40), (0, h, -9.0), rot(math.pi / 2, 0, 0)))
    o = Obj(merge(*ms), 'street_clock', anchors=dict(face=(0, h, -9.5)), size=(62, h + 40, 62)); o.decals = [_decal(q, (100.0, 100.0), face, label=WHITE)]
    return o

def brick_wall(cols=6, rows=4, built=1.0, icons=('alarm', 'cross', 'fridge', 'suitcase', 'bowl', 'car')):
    """the wall of favours (300 x 200): big bricks with rounded edges stacked in a running bond, each with an icon
    on its face (cycling through icons); built 0..1 = how many bricks are stacked (bottom row first)."""
    bw, bh, bd = 300.0 / cols, 200.0 / rows, 30.0
    ms = []; decs = []; n_all = cols * rows; n = int(round(built * n_all)); k = 0
    for r in range(rows):
        for c in range(cols + (1 if r % 2 else 0)):
            if k >= n: break
            off = -bw / 2 if r % 2 else 0.0
            x0 = -150.0 + off + c * bw; x1 = x0 + bw
            x0c, x1c = max(x0, -150.0), min(x1, 150.0)
            if x1c - x0c < 10: continue
            cx = (x0c + x1c) / 2; cy = r * bh + bh / 2
            ms.append(S.prbox((cx, cy, 0), (x1c - x0c - 1.5, bh - 1.5, bd), corner=5.0, edge=3.0, axis=2, label=LIGHT))
            ic = icons[k % len(icons)]
            def draw(s, ic=ic): UI.icon(s, ic, 50, s.h / 2, s.h * 0.62, a=0.85)
            hw = (x1c - x0c) / 2 - 4; hh = bh / 2 - 4
            q = np.array([(cx - hw, cy + hh, -bd / 2 - 0.1), (cx + hw, cy + hh, -bd / 2 - 0.1), (cx + hw, cy - hh, -bd / 2 - 0.1), (cx - hw, cy - hh, -bd / 2 - 0.1)])
            decs.append(_decal(q, (100.0, 100.0 * hh / hw), draw, label=LIGHT)); k += 1
    o = Obj(merge(*ms) if ms else S.prbox((0, 0, 0), (1, 1, 1), label=LIGHT), 'brick_wall', size=(300, 200, bd)); o.decals = decs
    return o

def party_decorations(fall=0.0):
    """a pennant string (triangular flags with rounded corners on a sagging cord) and three balloons on strings;
    fall 0..1 drops them (the cord slackens and slides down, the balloons sink)."""
    ms = []; sag = 30.0 + 120.0 * fall
    cord = [(-150.0 + 300.0 * u, 200.0 - sag * math.sin(math.pi * u) - 120.0 * fall * (1 - abs(2 * u - 1)) ** 0.5, 0) for u in np.linspace(0, 1, 30)]
    ms.append(S.ptube(cord, 0.5, label=DARK, n=5))
    for k in range(11):
        u = (k + 0.5) / 11; p = np.array(cord[int(u * 29)], float)
        fl = S.prbox((0, -9.0, 0), (14.0, 18.0, 0.3), corner=2.0, edge=0.1, axis=2, label=[SOFT, LIGHT, MID][k % 3])
        V, N, T, I = fl; V = np.asarray(V).copy(); V[:, 0] *= np.clip((V[:, 1] + 18.0) / 18.0, 0.08, 1.0)
        ms.append(place((V, N, T, I), p, rot(0, 0, (k % 2 - 0.5) * 0.15 * (1 + fall))))
    for k, (x, y) in enumerate(((-110.0, 180.0), (-90.0, 205.0), (-70.0, 186.0))):
        yy = y - 160.0 * fall * (0.6 + 0.2 * k)
        ms.append(S.pball((x, yy, 10.0), (14.0, 17.0, 14.0), label=[SOFT, LIGHT, MID][k], n=18))
        ms.append(S.pball((x, yy - 17.5, 10.0), (1.4, 1.6, 1.4), label=[SOFT, LIGHT, MID][k], n=8))
        ms.append(S.ptube([(x, yy - 19.0, 10.0), (x + 4.0, yy - 50.0, 10.0), (x - 2.0, yy - 85.0, 10.0)], 0.25, label=DARK, n=4))
    return Obj(merge(*ms), 'party_decorations', size=(300, 220, 30))

def glass_box(w=120.0, d=120.0, h=220.0):
    """a glass box (120 x 120 x 220): glass panes (navy shine) with rounded vertical edges, a thin metal top and base"""
    ms = [S.prbox((0, 2.0, 0), (w + 4, 4.0, d + 4), corner=6.0, edge=1.6, axis=1, label=METAL), S.prbox((0, h - 2.0, 0), (w + 4, 4.0, d + 4), corner=6.0, edge=1.6, axis=1, label=METAL)]
    for sx in (-1, 1):
        for sz in (-1, 1): ms.append(S.ptube([(sx * w / 2, 4.0, sz * d / 2), (sx * w / 2, h - 4.0, sz * d / 2)], 2.2, label=PICT, n=10))
    o = Obj(merge(*ms), 'glass_box', anchors=dict(front=(0, 140.0, -d / 2 - 1.0)), size=(w + 4, h, d + 4))
    ex, ey, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    return see_through(o, [((-w / 2, 4.0, -d / 2), ex, ey, w, h - 8, 0.0), ((-w / 2, 4.0, d / 2), ez * -1, ey, d, h - 8, 0.0), ((w / 2, 4.0, -d / 2), ez, ey, d, h - 8, 0.0),
                           ((-w / 2, 4.0, d / 2), ex, ey, w, h - 8, 0.0)], tint=0.05, tag='gbx')

def smooth_pod(h=200.0):
    """a seamless egg-shaped pod (200 tall), polished (a soft navy shine); stickers slide off it"""
    prof = [(0, 0)] + [(h * 0.36 * math.sin(math.pi * u) ** 0.8 * (1.0 - 0.18 * u), h * (0.5 - 0.5 * math.cos(math.pi * u))) for u in np.linspace(0.04, 0.96, 20)] + [(0, h)]
    return Obj(S.plathe2(prof, label=LIGHT, n=40), 'smooth_pod', size=(h * 0.72, h, h * 0.72))

def sticker(kind='heart', s=15.0):
    """a sticker (15): a thin rounded card shape - heart, star or little person - with a printed icon"""
    if kind == 'star':
        th = np.linspace(0, 2 * math.pi, 11)[:-1]; P = [((s / 2) * (1.0 if k % 2 == 0 else 0.48) * math.sin(t), (s / 2) * (1.0 if k % 2 == 0 else 0.48) * math.cos(t)) for k, t in enumerate(th)]
    elif kind == 'person':
        P = [(math.cos(t) * s * 0.42, math.sin(t) * s * 0.5) for t in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
    else:
        tt = np.linspace(0, 2 * math.pi, 30, endpoint=False)
        P = [(0.40 * s * math.sin(t) ** 3 * 1.25, -s * (0.34 * math.cos(t) - 0.13 * math.cos(2 * t) - 0.05 * math.cos(3 * t) - 0.03 * math.cos(4 * t))) for t in tt]
    n = len(P); V = np.array([(0, 0, 0)] + [(x, y, 0) for x, y in P], float)
    T = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], np.int64)
    if np.cross(V[T[0, 1]] - V[T[0, 0]], V[T[0, 2]] - V[T[0, 0]])[2] > 0: T = T[:, [0, 2, 1]]
    m = two_sided(V, np.tile([0, 0, -1.0], (len(V), 1)), T, SOFT if kind == 'heart' else LIGHT, PAPERB, thick=0.08)
    rim = S.ptube([(x, y, -0.02) for x, y in P], 0.35, label=CARD, n=5, closed=True)
    return Obj(merge(m, rim), 'sticker_' + kind, anchors=dict(pinch=(s * 0.35, 0, 0)), prims=[('rbox', (0, 0, 0), (s * 0.45, s * 0.45, 0.2), 0.15)], size=(s, s, 0.3))

def pigeon(flap=0.0, sit=False):
    """a carrier pigeon (30 cm), facing +x: a plump body, a small round head with a beak, real wing shape (primary
    feathers fanning; flap 0..1 raises the wings), a fan tail, pink legs; a little message tube on one leg."""
    ms = [S.pball((0, 14.0, 0), (11.0, 8.5, 7.5), label=SOFT, n=20), S.pball((9.0, 21.0, 0), (5.0, 5.0, 4.6), label=MID, n=16),
          S.pball((13.5, 21.5, 0), 3.4, label=SOFT, n=14)]
    ms.append(S.ptube([(16.4, 21.4, 0), (18.6, 20.6, 0)], 0.6, label=DARK, n=6))
    for sz in (-1, 1): ms.append(S.pball((14.6, 22.6, sz * 2.4), 0.6, label=BLACK, n=8))
    for sz in (-1, 1):
        lift = flap * 1.3
        root = np.array([2.0, 18.0, sz * 6.5])
        for k in range(6):
            a = (-0.25 + k * 0.10)
            L = 15.0 - k * 1.2
            d = np.array([-math.cos(a) * math.cos(lift), math.sin(lift) * 0.9 + 0.1 * k * 0.0, sz * (0.25 + math.sin(lift) * 0.4)])
            d /= np.linalg.norm(d)
            pts = [root + np.array([k * 1.4, -k * 0.6, 0]) + d * L * u for u in np.linspace(0, 1, 5)]
            ms.append(S.ptube(pts, 1.1 - k * 0.05, label=[SOFT, MID, MID, DARK, DARK, DARK][k], n=6))
    for k in range(7):
        a = -0.45 + k * 0.15
        ms.append(S.prbox((-13.5 - 2.6 * math.cos(a), 12.8, 3.0 * math.sin(a) * 2.2), (9.5, 1.1, 2.8), corner=1.2, edge=0.45, axis=1, R=rot(0, a, -0.22), label=MID))   # v12.2: the fan tail tucked into the body (no gap)
    for sz in (-1, 1):
        ms.append(S.ptube([(1.0, 7.0, sz * 2.5), (1.5, 2.0 if not sit else 4.0, sz * 2.8), (3.8, 0.6, sz * 3.0)], 0.5, label=SOFT, n=5))
    ms.append(S.pcyl((1.2, 3.0, 2.6), 0.9, 3.0, edge=0.3, label=METAL, n=10))
    return Obj(merge(*ms), 'pigeon', size=(36, 26, 40))

def cork_board(w=90.0, h=60.0, pin=True):
    """a cork board (90 x 60) in a rounded wooden frame, a few pinned notes, and a round push-pin"""
    ms = [S.pframe((0, 0, 0), w, h, border=3.0, depth=2.6, labels=(WOOD, WOOD, SOFT), mat=None, corner=1.4, glass=False)]
    ms.append(S.pslab((0, 0, 0.8), (w - 6, h - 6, 1.0), corner=0.8, edge=0.2, label=SOFT))
    for k, (x, y, a) in enumerate(((-25.0, 12.0, 0.08), (8.0, 8.0, -0.05), (28.0, -10.0, 0.06), (-12.0, -14.0, -0.04))):
        ms.append(S.pslab((x, y, 0.1), (16.0, 12.0, 0.1), corner=0.6, edge=0.03, R=rot(0, 0, a), label=PAPER))
    if pin:
        ms.append(S.pcyl((0, 0, 0), 1.6, 1.4, edge=0.6, label=SOFT, n=14, R=rot(math.pi / 2, 0, 0)))
    return Obj(merge(*ms), 'cork_board', anchors=dict(pin=(0, 0, -1.4)), size=(w, h, 3))

def rope_slabs(gap=0.0, strands=4):
    """two stone slabs (200 x 100) with rounded edges joined by a rope of four strands; gap 0..1 drifts them apart
    (the strands snap one by one: strands = how many are still whole)."""
    ms = []
    for sx in (-1, 1):
        x = sx * (130.0 + 120.0 * gap)
        ms.append(S.prbox((x, 0, 0), (200.0, 40.0, 100.0), corner=10.0, edge=8.0, axis=1, label=SOFT))
    L = 60.0 + 240.0 * gap; x0 = -(30.0 + 120.0 * gap); x1 = -x0
    for k in range(4):
        dz = (k - 1.5) * 3.0
        if k < strands:
            pts = [(x0 + (x1 - x0) * u, 22.0 - 8.0 * math.sin(math.pi * u) * (1 - gap), dz + 1.2 * math.sin(u * 14 + k)) for u in np.linspace(0, 1, 18)]
            ms.append(S.ptube(pts, 1.1, label=WOOD, n=6))
        else:
            for side in (-1, 1):
                xs = x0 if side < 0 else x1
                pts = [(xs + side * -1 * 18.0 * u, 22.0 - 12.0 * u * u, dz) for u in np.linspace(0, 1, 6)]
                ms.append(S.ptube(pts, 1.1, label=WOOD, n=6))
    return Obj(merge(*ms), 'rope_slabs', size=(460 + 240 * gap, 40, 100))

# ======================================================================== v12.2 batch A: the held props still missing
def covered_pot(r=13.0, h=15.0):
    """a cooking pot with its lid on (26 cm across): a rounded-bottom body, a rolled rim, a domed lid with a round knob,
    two loop side handles at +-x. anchors: handle_r / handle_l (the middle of each loop, for grip 'pot_handles'),
    under (the middle of its bottom), knock (the lid's side, for knuckles)"""
    prof = [(0, 0.0), (r - 3.0, 0.0), (r - 0.8, 0.8), (r, 3.0), (r, h - 1.2), (r + 0.5, h - 0.6), (r + 0.4, h), (r - 0.3, h), (r - 0.3, h - 1.0), (0, h - 1.0)]
    body = S.plathe2(prof, label=METAL, n=40)
    lid = S.plathe2([(0, h - 0.2), (r - 0.1, h - 0.2), (r + 0.2, h + 0.4), (r - 1.0, h + 1.4), (r * 0.6, h + 3.0), (2.4, h + 3.6), (1.4, h + 3.8),
                     (1.5, h + 5.0), (2.4, h + 5.6), (2.0, h + 6.4), (0, h + 6.5)], label=DARK, n=40)
    hs = []; yh = h - 3.5
    for sx in (-1, 1):
        P = [(sx * (r - 0.4), yh + 1.6, -4.0), (sx * (r + 3.0), yh + 1.2, -3.9), (sx * (r + 4.4), yh, 0.0), (sx * (r + 3.0), yh + 1.2, 3.9), (sx * (r - 0.4), yh + 1.6, 4.0)]   # room for the fingers inside
        tt = np.linspace(0, 1, len(P)); t2 = np.linspace(0, 1, 15)
        Pp = np.c_[[np.interp(t2, tt, [p[i] for p in P]) for i in range(3)]].T
        Pp[1:-1] = 0.25 * Pp[:-2] + 0.5 * Pp[1:-1] + 0.25 * Pp[2:]
        hs.append(S.ptube(Pp, 0.85, label=DARK, n=10, caps=False))
    return Obj(merge(body, lid, *hs), 'covered_pot',
               anchors=dict(handle_r=(r + 4.2, yh + 0.2, 0.0), handle_l=(-(r + 4.2), yh + 0.2, 0.0), under=(0, 0, 0), knock=(0, h + 1.6, -(r - 0.6))),
               prims=[('cyl', (0, 0, 0), (0, h, 0), r), ('cyl', (0, h, 0), (0, h + 3.0, 0), r - 0.6), ('cap', (0, h + 3.0, 0), (0, h + 6.3, 0), 2.3),
                      ('cap', (r + 4.2, yh + 0.2, -2.4), (r + 4.2, yh + 0.2, 2.4), 0.85), ('cap', (-(r + 4.2), yh + 0.2, -2.4), (-(r + 4.2), yh + 0.2, 2.4), 0.85)],
               size=(2 * r + 10, h + 6.5, 2 * r))

def wallet(open_=1.0, w=11.0, h=9.0):
    """a leather bifold wallet: two rounded leaves hinged along a spine (the y axis at x = 0), cards peeking from the
    slots inside. open_ 0 = shut, 1 = opened to 150 deg (held in both hands, thumbs inside the fold). Opened, the leaves
    lie close to the x-y plane, bent back towards +z; the inside faces -z. anchors: in_r / in_l (on the inside of each
    leaf, for the thumbs), spine"""
    a = math.radians(75.0 * float(open_))                   # each leaf's angle from shut; 75 -> 150 deg between them
    ms = []; t = 0.45; prims = []; anc = {}
    for sx in (-1, 1):
        R = rot(0, -sx * (math.pi / 2 - a), 0)
        leaf = S.prbox((sx * w / 2, 0, 0), (w, h, t), corner=1.1, edge=0.2, axis=2, label=DARK)
        stitch = S.prbox((sx * w / 2, 0, -t / 2 - 0.02), (w - 1.0, h - 1.0, 0.04), corner=0.8, edge=0.01, axis=2, label=MID)
        cards = [S.prbox((sx * (w / 2 + 0.3), h / 2 - 2.2 - k * 1.3, -t / 2 - 0.08 - 0.04 * k), (w - 2.2, 3.0, 0.08), corner=0.3, edge=0.02, axis=2,
                         label=[LIGHT, SOFT, CARD][k]) for k in range(3)]
        pocket = S.prbox((sx * w / 2, -h / 2 + 2.4, -t / 2 - 0.22), (w - 0.8, 4.6, 0.12), corner=0.7, edge=0.04, axis=2, label=DARK)
        ms.append(place(merge(leaf, stitch, *cards, pocket), (0, 0, 0), R))
        prims.append(('rbox', tuple(R @ np.array([sx * w / 2, 0, -0.1])), (w / 2, h / 2, t / 2 + 0.35), 0.3, R))
        anc['in_r' if sx > 0 else 'in_l'] = tuple(R @ np.array([sx * w * 0.62, 0.0, -t / 2 - 0.45]))
    ms.append(S.pcyl((0, -h / 2 + 0.2, 0), 0.5, h - 0.4, edge=0.2, label=DARK, n=10))       # the rounded spine
    anc['spine'] = (0, 0, 0)
    ca, sa = math.cos(math.pi / 2 - a), math.sin(math.pi / 2 - a)
    return Obj(merge(*ms), 'wallet', anchors=anc, prims=prims, size=(2 * w * ca + 1, h, w * sa + 1))

def sandwich(s=11.0):
    """a sandwich cut corner to corner (one triangle, 11 cm sides): two soft bread slices with a crust edge, lettuce
    peeking out in a wavy frill, a tomato slice and a cheese corner; the cut face to -z. Lies flat (y up)."""
    P = [(-s / 2, -s / 2 * 0.9), (s / 2, -s / 2 * 0.9), (-s / 2, s / 2 * 1.1)]
    # each layer: a rounded triangle swept from a smooth outline (corners rounded), extruded with soft edges
    def layer(y, th, lab, grow=0.0, wav=0.0, seed=0):
        c = np.mean(P, 0); out = []
        rg = np.random.default_rng(seed)
        for k in range(3):
            a0, a1 = np.array(P[k], float), np.array(P[(k + 1) % 3], float)
            for u in np.linspace(0.08, 0.92, 9):
                q = a0 + (a1 - a0) * u
                out.append(q + (q - c) / (np.linalg.norm(q - c) + 1e-9) * (grow + wav * math.sin(u * 19.0 + k * 2.1 + rg.uniform(0, 0.3))))
        out = np.array(out)
        return S.ptube(np.c_[out[:, 0], np.full(len(out), y), out[:, 1]], th / 2, label=lab, n=8, closed=True), out
    ms = []
    for y, th, lab, grow, wav, sd in ((0.7, 1.4, PAPER, 0.0, 0.0, 1), (1.75, 0.5, SOFT, 0.55, 0.35, 2), (2.2, 0.45, MID, 0.15, 0.0, 3), (3.4, 1.4, PAPER, 0.0, 0.0, 4)):
        rim, out = layer(y, th, lab, grow, wav, sd)
        c = np.mean(out, 0); fill = []
        for k in range(len(out)):
            a0, a1 = out[k], out[(k + 1) % len(out)]
            for yy in (y - th / 2 + 0.02, y + th / 2 - 0.02):
                fill.append((c, a0, a1, yy))
        V = []; T = []
        for (cc, a0, a1, yy) in fill:
            b = len(V); V += [(cc[0], yy, cc[1]), (a0[0], yy, a0[1]), (a1[0], yy, a1[1])]
            T.append([b, b + 1, b + 2] if yy < y else [b, b + 2, b + 1])
        V = np.array(V, float); T = np.array(T, np.int64)
        Nn = np.zeros_like(V); Nn[:, 1] = np.where(V[:, 1] < y, -1.0, 1.0)
        ms += [rim, (V, Nn, T, np.full(len(T), lab, np.int64))]
    o = Obj(merge(*ms), 'sandwich', anchors=dict(under=(-s * 0.1, 0.0, -s * 0.05), top=(-s * 0.1, 4.1, -s * 0.05)),
            prims=[('rbox', (-s * 0.15, 2.05, 0.0), (s * 0.32, 2.05, s * 0.32), 1.0)], size=(s, 4.1, s))
    return o

def ticket(w=14.0, h=5.6):
    """a cinema/bus ticket: thin card with rounded corners, a perforated stub line, printed rows; lies in x-y, face -z"""
    t = 0.06
    body = S.pslab((0, 0, 0), (w, h, t), corner=0.4, edge=0.02, label=LIGHT)
    def face(s):
        sh = s.h; xs = 100 * (w - 3.6) / w
        for k in range(12): s.circle(xs, 6 + k * (sh - 12) / 11, 0.9, stroke=0.9, a=0.6)
        s.rrect(4, 5, xs - 9, sh - 10, 2.0, stroke=1.0, a=0.55)
        for k in range(3): s.text(9, sh * (0.32 + 0.2 * k), 30 - 6 * k, 1, 4.2, a=0.6, weight=1.2, ragged=False, seed=k + 3)
        s.text(xs + 4, sh * 0.5, 7, 1, 4.0, a=0.55, weight=1.1, ragged=False, seed=9)
    return Obj(body, 'ticket', decals=[_decal(OB._quad(w, h, -t / 2 - 0.004), (100.0, 100.0 * h / w), face, label=LIGHT)],
               anchors=dict(pinch=(w / 2 - 1.3, 0, 0)), prims=[('rbox', (0, 0, 0), (w / 2, h / 2, t / 2), 0.02)], size=(w, h, t))

def flask(h=26.0, r=4.0):
    """a steel vacuum flask (thermos): a rounded body with a grip band, a shoulder, a cup-lid on top; stands on y = 0.
    anchor 'handle' = the grip band (a whole hand round it)"""
    prof = [(0, 0), (r - 0.6, 0), (r, 0.6), (r, h - 6.5), (r - 0.4, h - 5.6), (r - 1.4, h - 4.8), (r - 1.4, h - 4.4), (0, h - 4.4)]
    body = S.plathe2(prof, label=METAL, n=32)
    band = S.plathe2([(0, h * 0.30), (r + 0.18, h * 0.30), (r + 0.25, h * 0.32), (r + 0.25, h * 0.58), (r + 0.18, h * 0.60), (0, h * 0.60)], label=DARK, n=32)
    cup = S.plathe2([(0, h - 4.6), (r - 0.9, h - 4.6), (r - 0.6, h - 4.2), (r - 0.5, h - 0.6), (r - 0.9, h), (0, h)], label=DARK, n=28)
    return Obj(merge(body, band, cup), 'flask', anchors=dict(handle=(0, h * 0.45, 0)),
               prims=[('cyl', (0, 0, 0), (0, h - 4.4, 0), r + 0.25), ('cyl', (0, h - 4.6, 0), (0, h, 0), r - 0.5)], size=(2 * r + 0.5, h, 2 * r + 0.5))

def magnet(d=4.4):
    """a fridge magnet: a thick rounded disc with a little printed house icon; face to -z, its back (the magnet) +z"""
    m = place(S.pcyl((0, 0, 0), d / 2, 0.7, edge=0.3, label=SOFT, n=24), (0, 0, 0.35), rot(-math.pi / 2, 0, 0))
    def face(s):
        s.line([(30, 62), (50, 40), (70, 62), (70, 80), (30, 80), (30, 62)], 3.0, 0.85); s.line([(46, 80), (46, 68), (54, 68), (54, 80)], 2.4, 0.8)
    return Obj(m, 'magnet', decals=[_decal(OB._quad(d * 0.8, d * 0.8, -0.03), (100.0, 100.0), face, label=SOFT)],
               anchors=dict(back=(0, 0, 0.7), press=(0, 0, -0.05)), prims=[('cyl', (0, 0, 0), (0, 0, 0.7), d / 2)], size=(d, d, 0.7))

def grocery_bag(w=30.0, h=34.0, d=17.0):
    """a brown paper grocery bag, its top rolled down once, groceries showing: a long loaf leaning out, a leafy bunch,
    a carton corner. Stands on y = 0. anchors: hug (its front middle, the arms go round it)"""
    bag = S.prbox((0, h / 2, 0), (w, h, d), corner=1.2, edge=0.6, axis=1, label=CARD)
    roll = S.prbox((0, h - 0.2, 0), (w + 0.5, 1.8, d + 0.5), corner=1.4, edge=0.8, axis=1, label=CARD)
    creases = [S.ptube([(sx * (w / 2 + 0.02), 2.0, 0.0), (sx * (w / 2 + 0.02), h - 2.4, 0.0)], 0.05, label=CARD, n=4) for sx in (-1, 1)]   # the side gussets
    # a long loaf leaning out (rounded ends, three diagonal cuts on top)
    a0 = np.array([-6.0, h - 8.0, 1.0]); a1 = np.array([-13.0, h + 17.0, 3.0]); ax = (a1 - a0) / np.linalg.norm(a1 - a0)
    loaf = S.ptube([a0 + (a1 - a0) * u for u in np.linspace(0, 1, 9)], 3.3, label=LIGHT, n=16)
    cuts = [S.ptube([a0 + (a1 - a0) * u + np.array([1.7, 0.0, -2.8]), a0 + (a1 - a0) * (u + 0.05) + np.array([-1.3, 0.0, -2.9])], 0.25, label=DARK, n=4) for u in (0.55, 0.72, 0.88)]
    rgl = np.random.default_rng(11)
    leaf = [S.pball((5.0 + rgl.uniform(-2, 4), h + 2.0 + rgl.uniform(0, 7), rgl.uniform(-3, 3)), (rgl.uniform(3.4, 4.8), rgl.uniform(4.6, 6.6), 1.1),
                    R=rot(rgl.uniform(-0.5, 0.5), rgl.uniform(0, 3.1), rgl.uniform(-0.7, 0.7)), label=LIGHT, n=12) for k in range(7)]
    leaf += [S.ptube([(6.0 + 1.5 * k, h - 3.0, 0.5 * k), (6.5 + 1.8 * k, h + 3.0, 0.6 * k)], 0.5, label=LIGHT, n=6) for k in range(3)]    # the stalks
    box = S.prbox((2.0, h + 1.0, 4.0), (8.0, 8.0, 5.0), corner=0.6, edge=0.3, axis=1, label=LIGHT)
    return Obj(merge(bag, roll, *creases, loaf, *cuts, *leaf, box), 'grocery_bag', anchors=dict(hug=(0, h * 0.55, -d / 2)),
               prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, d / 2), 2.0)], size=(w, h + 18, d))

def briefcase(w=44.0, h=32.0, d=10.0):
    """a leather briefcase standing on y = 0: a soft rounded box, a flap with two latches, a carry handle on top (a real
    loop for the fingers). anchor 'handle' (grip 'handle', like the suitcase)"""
    ms = [S.prbox((0, h / 2, 0), (w, h, d), corner=3.0, edge=2.2, axis=2, label=DARK)]
    ms.append(S.prbox((0, h - 5.0, -d / 2 - 0.15), (w - 2.0, 10.0, 0.4), corner=2.5, edge=0.2, axis=2, label=MID))    # the flap
    for x in (-w * 0.28, w * 0.28): ms.append(S.prbox((x, h - 9.5, -d / 2 - 0.45), (3.2, 2.0, 0.5), corner=0.5, edge=0.2, axis=2, label=METAL))
    hb = h
    P = [(-7.0, hb - 0.2, 0), (-6.6, hb + 2.6, 0), (-4.8, hb + 4.3, 0), (0, hb + 4.6, 0), (4.8, hb + 4.3, 0), (6.6, hb + 2.6, 0), (7.0, hb - 0.2, 0)]   # room for four fingers
    tt = np.linspace(0, 1, len(P)); t2 = np.linspace(0, 1, 17); Pp = np.c_[np.interp(t2, tt, [p[0] for p in P]), np.interp(t2, tt, [p[1] for p in P]), np.zeros(17)]
    Pp[1:-1] = 0.25 * Pp[:-2] + 0.5 * Pp[1:-1] + 0.25 * Pp[2:]
    ms.append(S.ptube(Pp, 0.95, label=DARK, n=10, caps=False))
    for x in (-7.0, 7.0): ms.append(S.prbox((x, hb + 0.2, 0), (2.0, 1.0, 2.2), corner=0.4, edge=0.3, axis=1, label=METAL))
    return Obj(merge(*ms), 'briefcase', anchors=dict(handle=(0, hb + 4.5, 0)),
               prims=[('rbox', (0, h / 2, 0), (w / 2, h / 2, d / 2), 2.2), ('cap', (-4.6, hb + 4.5, 0), (4.6, hb + 4.5, 0), 0.95)], size=(w, h + 5, d))

def _cushion(w, h, t, e=0.6, n=40, label=WHITE):
    """a plump cushion lying in x-y: a squared-off (superellipse) outline, thickest in the middle, thin at the edge"""
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1))
    X, Y, Z = np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)
    P = np.stack([np.sign(X) * np.abs(X) ** e * w / 2, np.sign(Y) * np.abs(Y) ** e * h / 2, Z * t / 2], -1)
    a, b = P.shape[:2]; i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    T = np.vstack([np.c_[q, q + b, q + 1], np.c_[q + 1, q + b, q + b + 1]]); V = P.reshape(-1, 3)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    out = (fn * (V[T].mean(1) / np.array([w, h, t]))).sum(1) < 0; T[out] = T[out][:, ::-1]           # every face outwards
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3): np.add.at(N, T[:, k], fn)
    # the grid's seam and poles repeat points: share their normals so the shading has no crease
    key = np.round(V, 4); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    Ns = np.zeros((inv.max() + 1, 3)); np.add.at(Ns, inv, N); N = Ns[inv]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return V, N, T, np.full(len(T), label)

def pillow(w=50.0, h=34.0, t=13.0):
    """a soft bed pillow: a plump cushion with squared-off corners and a piped seam round its edge; lies in x-y (its
    flat faces +-z). anchors: under (the middle of its bottom edge, for hands under it)"""
    body = _cushion(w, h, t, e=0.55, n=48, label=WHITE)
    th = np.linspace(0, 2 * math.pi, 96, endpoint=False); e = 0.55
    seam = S.ptube(np.c_[np.sign(np.cos(th)) * np.abs(np.cos(th)) ** e * (w / 2 + 0.1), np.sign(np.sin(th)) * np.abs(np.sin(th)) ** e * (h / 2 + 0.1), np.zeros(96)],
                   0.45, label=FINE, n=6, closed=True)
    return Obj(merge(body, seam), 'pillow', anchors=dict(under=(0, -h / 2, 0)), prims=[('ell', (0, 0, 0), (w / 2, h / 2, t / 2))], size=(w, h, t))

def push_pin(L=2.2):
    """a push pin: a round coloured head with a grip ring, a short steel needle along -z"""
    head = S.plathe2([(0, 0), (0.55, 0), (0.6, 0.2), (0.35, 0.5), (0.35, 0.9), (0.55, 1.1), (0.55, 1.4), (0, 1.45)], label=SOFT, n=16)
    m = place(head, (0, 0, 0), rot(math.pi / 2, 0, 0))
    ndl = S.ptube([(0, 0, 0.05), (0, 0, -0.95)], 0.05, label=METAL, n=6)
    return Obj(merge(m, ndl), 'push_pin', anchors=dict(pinch=(0, 0, 0.8), tip=(0, 0, -0.95)),
               prims=[('cap', (0, 0, 0.1), (0, 0, 1.35), 0.55)], size=(1.2, 1.2, L))

# ======================================================================== v12.2: snow scene (hook-04)
def pine_tree(h=520.0, r=150.0, tiers=7, seed=4):
    """a snowy pine: tiers of drooping, jagged boughs (each a turned skirt with a ragged hem), snow caps on top of
    each tier, a short trunk. Stands on y = 0."""
    rg = np.random.default_rng(seed); ms = []
    ms.append(S.pcyl((0, 0, 0), r * 0.07, h * 0.22, edge=2.0, label=WOODD, n=12))
    for k in range(tiers):
        u = k / (tiers - 1); y0 = h * (0.12 + 0.78 * u); rr = r * (1.0 - 0.82 * u) + 8.0; hh = h * 0.26 * (1.0 - 0.45 * u)
        n = 36; th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        prof = [(0.0, y0 + hh), (rr * 0.25, y0 + hh * 0.72), (rr * 0.62, y0 + hh * 0.35), (rr, y0)]
        V, N, T, I = S.plathe2(prof, label=DARK, n=n)
        V = V.copy(); a = np.arctan2(V[:, 2], V[:, 0]); rad = np.hypot(V[:, 0], V[:, 2]) / max(rr, 1)
        jag = 1.0 + 0.10 * np.sin(a * 11 + k) * rad ** 3 + rg.normal(0, 0.015, len(V)) * rad
        V[:, 0] *= jag; V[:, 2] *= jag; V[:, 1] -= 9.0 * rad ** 4 * (1 + 0.6 * np.sin(a * 11 + k) ** 2)   # the hem droops between boughs
        ms.append((V, N, T, I))
        snow = S.plathe2([(0.0, y0 + hh + 1.5), (rr * 0.22, y0 + hh * 0.76 + 1.5), (rr * 0.55, y0 + hh * 0.42 + 1.0), (rr * 0.5, y0 + hh * 0.36)], label=WHITE, n=n)
        ms.append(snow)
    return Obj(merge(*ms), 'pine_tree', anchors=dict(top=(0, h, 0)), size=(2 * r, h, 2 * r))

def cabin(w=300.0, d=240.0, h=180.0, seed=6):
    """a small log cabin in the snow: walls of stacked round logs (their rounded ends crossing at the corners), a
    roof with a soft rounded snow line along its ridge and eaves, a door and a lit four-pane window, a stone
    chimney. Front faces -z, stands on y = 0."""
    ms = []; rl = 9.0; n = int(h / (2 * rl))
    for k in range(n):                                                     # logs
        y = rl + k * 2 * rl
        for (a0, a1) in (((-w / 2 - 12, y, -d / 2), (w / 2 + 12, y, -d / 2)), ((-w / 2 - 12, y + rl * 0.0, d / 2), (w / 2 + 12, y, d / 2))):
            ms.append(S.ptube([a0, a1], rl, label=WOOD, n=10))
        for (a0, a1) in (((-w / 2, y + rl * 0.9, -d / 2 - 12), (-w / 2, y + rl * 0.9, d / 2 + 12)), ((w / 2, y + rl * 0.9, -d / 2 - 12), (w / 2, y + rl * 0.9, d / 2 + 12))):
            ms.append(S.ptube([a0, a1], rl * 0.95, label=WOOD, n=10))
    ms.append(S.prbox((0, h / 2, 0), (w - 6, h, d - 6), corner=4.0, edge=2.0, axis=1, label=WOODD))          # the wall behind the logs (no gaps)
    rh = 105.0; ov = 28.0                                                    # roof: two slopes, eaves overhanging
    for sx in (-1, 1):
        a = math.atan2(rh, w / 2 + ov)
        L = math.hypot(w / 2 + ov, rh)
        ms.append(place(S.prbox((0, 0, 0), (L, 7.0, d + 2 * ov), corner=3.0, edge=2.5, axis=1, label=DARK), (sx * (w / 2 + ov) / 2, h + rh / 2 + 2.0, 0), rot(0, 0, -sx * a)))
        ms.append(place(S.prbox((0, 0, 0), (L, 9.0, d + 2 * ov + 4), corner=4.5, edge=4.0, axis=1, label=WHITE), (sx * (w / 2 + ov) / 2, h + rh / 2 + 9.0, 0), rot(0, 0, -sx * a)))
    ms.append(S.ptube([(0, h + rh + 9.0, -d / 2 - ov - 2), (0, h + rh + 9.0, d / 2 + ov + 2)], 9.0, label=WHITE, n=14))    # the rounded snow along the ridge
    for gx in (-w / 2 - ov, w / 2 + ov):                                      # rounded snow along each eave
        ms.append(S.ptube([(gx * 0.98, h - 2.0 + 6.0, -d / 2 - ov), (gx * 0.98, h - 2.0 + 6.0, d / 2 + ov)], 6.0, label=WHITE, n=12))
    ms.append(S.prbox((-w * 0.22, 95.0 / 2, -d / 2 - 10.5), (64.0, 112.0, 5.0), corner=5.0, edge=2.0, axis=2, label=WOODD))        # door
    ms.append(S.pcyl((-w * 0.22 + 22.0, 52.0, -d / 2 - 14.0), 2.2, 2.6, edge=1.0, label=METAL, n=10))
    wx, wy = w * 0.2, 100.0                                                  # window: frame, cross bars, lit glass
    for (fx, fy, fw_, fh_) in ((wx, wy + 28.0, 74.0, 6.0), (wx, wy - 28.0, 74.0, 6.0), (wx - 34.0, wy, 6.0, 62.0), (wx + 34.0, wy, 6.0, 62.0)):
        ms.append(S.prbox((fx, fy, -d / 2 - 11.5), (fw_, fh_, 4.0), corner=2.0, edge=1.2, axis=2, label=WOOD))
    ms.append(S.prbox((wx, wy, -d / 2 - 10.0), (62.0, 50.0, 1.0), corner=1.5, edge=0.4, axis=2, label=LIT))
    ms.append(S.prbox((wx, wy, -d / 2 - 12.5), (3.0, 52.0, 2.0), corner=0.8, edge=0.5, axis=2, label=WOOD)); ms.append(S.prbox((wx, wy, -d / 2 - 12.5), (64.0, 3.0, 2.0), corner=0.8, edge=0.5, axis=2, label=WOOD))
    ms.append(S.prbox((w * 0.3, h + rh * 0.8, 20.0), (42.0, 120.0, 42.0), corner=6.0, edge=3.0, axis=1, label=MID))                # chimney
    ms.append(S.prbox((w * 0.3, h + rh * 0.8 + 62.0, 20.0), (48.0, 10.0, 48.0), corner=5.0, edge=4.0, axis=1, label=WHITE))
    ms.append(S.pball((0, -4.0, 0), (w * 0.85, 9.0, d * 0.9), label=WHITE, n=24))                                                  # a soft snow drift round its base
    return Obj(merge(*ms), 'cabin', anchors=dict(door=(-w * 0.22, 0, -d / 2 - 14.0), window=(wx, wy, -d / 2 - 12.0)), size=(w + 2 * ov, h + rh + 20, d + 2 * ov))

def stool(h=46.0, r=17.0):
    """a round wooden stool (46 cm): a thick round seat with a soft rounded edge, three splayed turned legs and a ring
    of rungs between them. Stands on y = 0; anchor 'seat' = the middle of the seat top (sit on it: seat=(h, 1))."""
    ms = [S.pcyl((0, h - 3.6, 0), r, 3.6, edge=1.4, label=WOOD, n=40)]
    feet, tops = [], []
    for k in range(3):
        a = math.pi / 2 + 2 * math.pi * k / 3
        tops.append((math.cos(a) * r * 0.62, h - 3.0, math.sin(a) * r * 0.62)); feet.append((math.cos(a) * (r + 3.5), 0.6, math.sin(a) * (r + 3.5)))
        ms.append(S.ptube([tops[-1], feet[-1]], 1.9, label=WOODD, n=12))
        ms.append(S.pball(feet[-1], 1.9, label=WOODD, n=10))
    ring = []
    for k in range(3):                                         # rungs at 40 % up the legs
        p = np.array(tops[k]) * 0.4 + np.array(feet[k]) * 0.6; q = np.array(tops[(k + 1) % 3]) * 0.4 + np.array(feet[(k + 1) % 3]) * 0.6
        ms.append(S.ptube([tuple(p), tuple(q)], 1.2, label=WOODD, n=10))
    prims = [('cyl', (0, h - 3.6, 0), (0, h, 0), r)] + [('cap', tops[k], feet[k], 1.9) for k in range(3)]
    return Obj(merge(*ms), 'stool', anchors=dict(seat=(0, h, 0)), prims=prims, size=(2 * r + 7, h, 2 * r + 7))

def smartwatch(on=True):
    """a smartwatch (4.4 cm face): a rounded-square case with a crown, a dark screen showing the time, and a soft strap
    looping round underneath as if round a wrist. Screen faces -z; anchor 'centre'."""
    ms = [S.prbox((0, 0, 0), (3.8, 4.4, 1.2), corner=1.0, edge=0.45, axis=2, label=METAL)]
    ms.append(S.ptube([(1.9, 0.6, 0.1), (2.4, 0.6, 0.1)], 0.35, label=METAL, n=10))          # the crown
    strap = [(0, 2.2, 0.3), (0, 3.6, 1.0), (0, 4.2, 2.6), (0, 3.6, 4.3), (0, 0.0, 5.0), (0, -3.6, 4.3), (0, -4.2, 2.6), (0, -3.6, 1.0), (0, -2.2, 0.3)]
    for dx in (-1.1, -0.4, 0.4, 1.1):
        ms.append(S.ptube([(dx, y, z) for (_, y, z) in strap], 0.45, label=DARK, n=8))
    o = Obj(merge(*ms), 'smartwatch', anchors=dict(centre=(0, 0, -0.6)), prims=[('box', (0, 0, 0), (1.9, 2.2, 0.6))], size=(3.8, 8.4, 5.6))
    def face(s):
        s.rrect(4, 4, 92, 92, 18, tone=0.85)                    # the dark glass
        if on:                                                   # a lit watch face: a ring of ticks and two hands at 2:10
            for k in range(12):
                a = 2 * math.pi * k / 12
                s.line([(50 + 36 * math.sin(a), 50 - 36 * math.cos(a)), (50 + 31 * math.sin(a), 50 - 31 * math.cos(a))], 1.4, 0.15)
            s.line([(50, 50), (50 + 20 * math.sin(2.1), 50 - 20 * math.cos(2.1))], 2.2, 0.1)
            s.line([(50, 50), (50 + 30 * math.sin(1.05), 50 - 30 * math.cos(1.05))], 1.6, 0.1)
    q = np.array([(-1.6, 1.9, -0.62), (1.6, 1.9, -0.62), (1.6, -1.9, -0.62), (-1.6, -1.9, -0.62)])
    o.decals = [_decal(q, (100.0, 100.0), face, label=PICT)]
    return o

ROOF_A = -0.55
def porch_house(gate_open=0.0):
    """the front of a small house with a wooden porch, seen from the street (front faces -z). Origin on the yard ground
    at the middle of the bottom step's front edge. Parts: the yard (a flat lawn slab from the fence to the wall), a
    picket fence with a gate 100 wide at z = -230 (gate_open 0..1 swings it inwards), a path to two steps, the porch deck
    (top at y 45, z 60..300) on a skirt, four posts, a railing either side of the steps, a sloping porch roof, and the
    house wall behind with a door (with a round knob) and a window. Anchors: 'gate' (the gate opening, ground),
    'step_foot' (in front of the steps), 'deck_edge' (top of the steps, deck level), 'deck' (porch floor centre)."""
    ms = []
    ms.append(S.prbox((0, -0.6, 40.0), (900.0, 1.2, 560.0), corner=6.0, edge=0.5, axis=1, label=SOFT))            # the lawn
    ms.append(S.prbox((0, 0.4, -100.0), (110.0, 1.0, 260.0), corner=4.0, edge=0.4, axis=1, label=LIGHT))           # the path
    # steps (two) and the deck on its skirt
    ms.append(S.prbox((0, 7.5, 15.0), (170.0, 15.0, 30.0), corner=2.5, edge=1.5, axis=1, label=WOOD))
    ms.append(S.prbox((0, 22.5, 45.0), (170.0, 15.0, 30.0), corner=2.5, edge=1.5, axis=1, label=WOOD))
    ms.append(S.prbox((0, 21.0, 180.0), (520.0, 42.0, 240.0), corner=3.0, edge=1.5, axis=1, label=WOODD))          # skirt
    ms.append(S.prbox((0, 43.0, 178.0), (540.0, 4.0, 248.0), corner=4.0, edge=1.6, axis=1, label=WOOD))            # deck boards
    for k in range(1, 18): ms.append(S.prbox((-270.0 + 30.0 * k, 45.05, 178.0), (0.6, 0.1, 244.0), corner=0.1, edge=0.05, axis=1, label=WOODD))
    # posts and roof
    for x in (-255.0, -95.0, 95.0, 255.0):
        ms.append(S.prbox((x, 45.0 + 110.0, 72.0), (13.0, 220.0, 13.0), corner=3.0, edge=1.5, axis=1, label=LIGHT))
        ms.append(S.prbox((x, 47.5, 72.0), (18.0, 5.0, 18.0), corner=3.0, edge=1.5, axis=1, label=LIGHT))
    ms.append(S.prbox((0, 270.0, 170.0), (590.0, 10.0, 290.0), corner=5.0, edge=3.0, axis=1, R=rot(-0.12, 0, 0), label=MID))
    ms.append(S.prbox((0, 262.0, 64.0), (580.0, 12.0, 8.0), corner=3.0, edge=2.5, axis=2, label=LIGHT))           # fascia
    # railings either side of the steps
    for sx in (-1.0, 1.0):
        x0, x1 = sx * 101.0, sx * 249.0
        ms.append(S.prbox(((x0 + x1) / 2, 45.0 + 86.0, 72.0), (abs(x1 - x0), 5.0, 8.0), corner=2.0, edge=1.6, axis=2, label=LIGHT))
        ms.append(S.prbox(((x0 + x1) / 2, 45.0 + 12.0, 72.0), (abs(x1 - x0), 4.0, 6.0), corner=1.6, edge=1.2, axis=2, label=LIGHT))
        for k in range(1, 10):
            x = x0 + (x1 - x0) * k / 10.0
            ms.append(S.ptube([(x, 59.0, 72.0), (x, 129.0, 72.0)], 1.6, label=LIGHT, n=8))
    # the house wall, door and window
    ms.append(S.prbox((0, 170.0, 312.0), (760.0, 340.0, 24.0), corner=3.0, edge=2.0, axis=2, label=LIGHT))
    ms.append(S.prbox((0, 345.0, 330.0), (800.0, 14.0, 70.0), corner=3.0, edge=3.0, axis=1, label=LIGHT))             # eave board along the top of the wall
    ms.append(S.prbox((0, 420.0, 430.0), (840.0, 10.0, 300.0), corner=6.0, edge=3.5, axis=1, R=rot(ROOF_A, 0, 0), label=MID))   # the main roof sloping back from the eave
    for k in range(1, 9): ms.append(S.prbox((0, 420.0 + (k - 4.5) * 33.0 * math.sin(abs(ROOF_A)) + 5.5, 430.0 + (k - 4.5) * 33.0 * math.cos(ROOF_A)), (836.0, 1.2, 1.4), corner=0.5, edge=0.4, axis=1, R=rot(ROOF_A, 0, 0), label=DARK))
    ms.append(S.prbox((-40.0, 45.0 + 102.0, 299.0), (96.0, 204.0, 4.0), corner=4.0, edge=1.2, axis=2, label=MID))   # door
    for (dy, h_) in ((150.0, 70.0), (60.0, 70.0)):
        ms.append(S.prbox((-40.0, 45.0 + dy, 296.8), (70.0, h_, 0.8), corner=3.0, edge=0.4, axis=2, label=WOODD))
    ms.append(S.pball((-4.0, 45.0 + 100.0, 295.0), 3.2, label=METAL, n=12))
    ms.append(S.pframe((150.0, 45.0 + 130.0, 300.0), 120.0, 110.0, border=7.0, depth=4.0, labels=(LIGHT, LIGHT, GLASS), corner=3.0, glass=True))
    ms.append(S.prbox((150.0, 45.0 + 130.0, 297.0), (3.0, 100.0, 1.0), corner=1.0, edge=0.4, axis=2, label=LIGHT))
    # the picket fence with the gate in the middle
    zf = -230.0
    for sx in (-1.0, 1.0):
        xs = np.arange(sx * 62.0, sx * 452.0, sx * 14.0)
        for x in xs:
            ms.append(S.prbox((x, 46.0, zf), (8.0, 92.0, 2.4), corner=3.8, edge=0.8, axis=2, label=LIGHT))
        for y in (25.0, 70.0):
            ms.append(S.prbox((sx * 257.0, y, zf + 2.8), (390.0, 7.0, 3.0), corner=1.4, edge=1.0, axis=2, label=LIGHT))
        ms.append(S.prbox((sx * 56.0, 52.0, zf), (10.0, 104.0, 10.0), corner=2.5, edge=1.5, axis=1, label=LIGHT))
    gate = []
    for k in range(7):
        gate.append(S.prbox((-44.0 + 14.0 * k + 4.0, 44.0, 0.0), (8.0, 84.0, 2.4), corner=3.8, edge=0.8, axis=2, label=LIGHT))
    for y in (22.0, 66.0): gate.append(S.prbox((5.0, y, 2.8), (100.0, 7.0, 3.0), corner=1.4, edge=1.0, axis=2, label=LIGHT))
    g = S.merge(*gate); hinge = np.array([-50.0, 0.0, zf])
    ms.append(S.place(S.place(g, (45.0, 0.0, 0.0)), hinge, rot(0, -1.4 * gate_open, 0)))          # hinged on the left gate post
    return Obj(S.merge(*ms), 'porch_house', anchors=dict(gate=(0.0, 0.0, zf), step_foot=(0.0, 0.0, -25.0), deck_edge=(0.0, 45.0, 80.0), deck=(0.0, 45.0, 180.0)),
               size=(900.0, 340.0, 560.0))

def paper_stack(h=40.0, w=72.0, d=52.0, seed=3):
    """a tall stack of big paper sheets (72 x 52 cm) h cm high: layers of sheets with rounded corners, each layer a
    little off square and the edges curling up a touch, the top sheet covered in rows of tiny avatar circles (the
    'friends' on paper). Stands on y = 0; anchor 'top' = the middle of the top sheet (stand on it)."""
    rng = np.random.default_rng(seed); ms = []
    n = max(2, int(round(h / 1.6))); th = h / n
    for k in range(n):
        y = th * (k + 0.5)
        dx, dz, a = rng.uniform(-2.8, 2.8), rng.uniform(-2.2, 2.2), rng.uniform(-0.05, 0.05)
        ms.append(S.prbox((dx, y, dz), (w, th * 0.92, d), corner=3.0, edge=min(0.6, th * 0.4), axis=1, R=rot(0, a, 0), label=PAPER))
    top = S.paper_sheet if hasattr(S, 'paper_sheet') else None
    o = Obj(S.merge(*ms), 'paper_stack', anchors=dict(top=(0.0, h, 0.0)), size=(w, h, d), prims=[('box', (0.0, h / 2, 0.0), (w / 2, h / 2, d / 2))])
    def face(s):
        s.rrect(2, 2, 96, 96, 4, tone=0.0, stroke=0.0, a=0.0) if False else None
        for r_ in range(9):
            for c_ in range(12):
                s.avatar(7 + c_ * 7.8, 8 + r_ * 10.6, 2.6, tone=0.05 + 0.04 * ((r_ * 5 + c_) % 3), a=0.55)
    q = np.array([(-w / 2 + 3, h + 0.05, d / 2 - 3), (w / 2 - 3, h + 0.05, d / 2 - 3), (w / 2 - 3, h + 0.05, -d / 2 + 3), (-w / 2 + 3, h + 0.05, -d / 2 + 3)])
    o.decals = [_decal(q, (100.0, 100.0), face, label=PICT)]
    return o

# ---------------------------------------------------------------- v13: the crowd icon as big as a table (e1-02)
def crowd_heads(r=62.0, step=4.2):
    """where the tiny printed heads sit on crowd_table's top (x, z), a staggered grid inside the circle"""
    out = []; rr = r - 5.0
    for j, z in enumerate(np.arange(-rr, rr + 0.1, step * 0.87)):
        for x in np.arange(-rr + (step / 2 if j % 2 else 0.0), rr + 0.1, step):
            if x * x + z * z < rr * rr: out.append((float(x), float(z)))
    return out

def crowd_table(r=62.0, h=72.0):
    """the balance box's crowd icon grown to the size of a round table: a soft drum (rounded edges) with a lip.
    Its printed top is crowd_top() (kept separate so part of it can be hidden). anchor 'top' (0, h, 0)"""
    ms = [S.pcyl((0, h - 4.0, 0), r, 4.0, edge=1.6, label=LIGHT, n=56),
          S.plathe2([(0, 0), (r - 6.0, 0), (r - 5.0, 1.5), (r - 9.0, 6.0), (r - 9.0, h - 8.0), (r - 4.0, h - 4.0), (0, h - 4.0)], label=SOFT, n=40)]
    return Obj(merge(*ms), 'crowd_table', anchors=dict(top=(0, h, 0)), prims=[('cyl', (0, 0, 0), (0, h, 0), r)], size=(2 * r, h, 2 * r))

def crowd_top(r=62.0, h=72.0, step=4.2):
    """the printed top of crowd_table: hundreds of tiny heads-and-shoulders (the crowd icon, at table size)"""
    rr = r - 0.8; m = S.pcyl((0, h + 0.05, 0), rr, 0.1, edge=0.03, label=PAPER, n=56)
    heads = crowd_heads(r, step)
    def face(s):
        k = 100.0 / (2 * rr)
        for (x, z) in heads:
            u, v = 50.0 + x * k, 50.0 - z * k                     # v runs down the picture = away from the camera's side
            s.circle(u, v - 0.9, 0.95, tone=0.0, stroke=0.8, a=0.7)
            s.line([(u - 1.5, v + 1.2), (u - 1.0, v + 0.35), (u + 1.0, v + 0.35), (u + 1.5, v + 1.2)], 0.8, 0.6)
    q = np.array([(-rr, h + 0.16, rr), (rr, h + 0.16, rr), (rr, h + 0.16, -rr), (-rr, h + 0.16, -rr)])
    o = Obj(m, 'crowd_top', size=(2 * rr, 0.2, 2 * rr))
    o.decals = [_decal(q, (100.0, 100.0), face, label=PAPER)]
    return o

def rice_heap(k=1.0, r=13.0, seed=4):
    """a heap of cooked rice for a plate of radius r: k 0..1 a normal serving, up to ~1.8 piled far past the rim
    (a lumpy dome with a few clumps), sitting on y = 0 at its centre"""
    if k <= 0.02: return None
    rg = np.random.default_rng(seed); ms = []
    R0 = r * (0.30 + 0.42 * min(k, 1.8)); H0 = r * (0.18 + 0.36 * min(k, 1.8))
    ms.append(S.pball((0, H0 * 0.38, 0), (R0, H0 * 0.62, R0 * 0.94), label=WHITE, n=18))
    for j in range(int(5 + 6 * min(k, 1.8))):                          # lumps on the surface
        a = rg.uniform(0, 2 * math.pi); rr = rg.uniform(0.2, 0.85) * R0
        y = H0 * 0.38 + H0 * 0.6 * math.sqrt(max(0.0, 1 - (rr / R0) ** 2))
        ms.append(S.pball((rr * math.cos(a), y, rr * math.sin(a)), rg.uniform(0.16, 0.26) * R0, label=WHITE, n=10))
    if k > 1.2:                                                          # spilling: clumps over the rim
        for j in range(5):
            a = rg.uniform(0, 2 * math.pi); rr = r * rg.uniform(0.92, 1.06)
            ms.append(S.pball((rr * math.cos(a), r * 0.08, rr * math.sin(a)), (r * 0.16, r * 0.11, r * 0.14), label=WHITE, n=10))
    return Obj(merge(*ms), 'rice', size=(2 * R0, H0, 2 * R0))

def travelator(L=3000.0, w=110.0, h=14.0):
    """an airport moving walkway (v13): a long low deck with rounded ends, a ribbed belt, low side skirts and on the far
    side a glass balustrade with a rounded rubber handrail on top (on rounded posts). Runs along x, centred at x=0,
    its belt top at y=h, its middle at z=0; the near side has a skirt only (people in front stay clear)"""
    ms = [S.prbox((0, h / 2, 0), (L, h, w + 16.0), corner=8.0, edge=3.0, axis=1, label=METAL),
          S.prbox((0, h + 0.3, 0), (L - 30.0, 0.6, w), corner=4.0, edge=0.3, axis=1, label=DARK)]           # the belt
    for x in np.arange(-L / 2 + 30.0, L / 2 - 20.0, 9.0):                                                        # ribs across the belt
        ms.append(S.prbox((x, h + 0.75, 0), (1.6, 0.5, w - 6.0), corner=0.25, edge=0.2, axis=1, label=MID))
    zb = w / 2 + 6.0
    ms.append(S.prbox((0, h + 48.0, zb), (L - 10.0, 80.0, 1.2), corner=6.0, edge=0.5, axis=2, label=GLASS))     # glass balustrade
    ms.append(S.prbox((0, h + 92.0, zb), (L - 4.0, 8.0, 9.0), corner=4.0, edge=2.0, axis=0, label=BLACK))       # the rubber handrail
    for x in np.arange(-L / 2 + 40.0, L / 2, 300.0):
        ms.append(S.ptube([(x, h, zb), (x, h + 88.0, zb)], 2.2, label=METAL, n=10))
    return Obj(merge(*ms), 'travelator', anchors=dict(belt=(0, h + 1.0, 0)), size=(L, h + 96.0, w + 16.0))

def umbrella_base(r=24.0, h=11.0):
    """a heavy round umbrella stand (a parasol base): a domed weighted disc with a collar the pole goes into"""
    ms = [S.plathe2([(0, 0), (r, 0), (r, h * 0.35), (r * 0.85, h * 0.75), (5.0, h), (0, h)], label=DARK, n=36),
          S.ptube([(0, h - 1.0, 0), (0, h + 42.0, 0)], 9.5, label=METAL, n=18),                 # the tube the pole (and its handle) sits in
          S.pcyl((0, h + 42.0, 0), 10.2, 1.6, edge=0.6, label=METAL, n=18)]
    return Obj(merge(*ms), 'umbrella_base', anchors=dict(top=(0, h + 43.0, 0)), size=(2 * r, h + 43, 2 * r))
