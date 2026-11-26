"""figures.py - more realistic mannequin, dog, tree, car and mug, with grounded physics.
Feet are planted by solving each leg (2-bone IK) toward a fixed footprint, so nothing slides."""
import math, numpy as np
from scene3d import solid_cap, solid_ell, solid_poly, box, hull2d

D = -1.0                    # walking direction (-x)
X0 = 520.0                  # walker start x
T_STOP, T_FALL = 5.0, 5.7
HAND_UP = 100

def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)
def deg(a): return math.radians(a)
def seg(o, ang, L): return o + np.array([D * L * math.sin(ang), -L * math.cos(ang), 0.0])
def man_x(t): s = min(t / T_STOP, 1); return X0 - 470 * (s * (2 - s))

def moving(t): return max(0.0, 1 - ease((t - (T_STOP - 0.6)) / 0.6))

def ik(hip, foot, L1, L2, bend):
    """2-bone leg: returns knee, ankle (ankle clamped to reach). bend = direction the knee points"""
    d = foot - hip; dist = np.linalg.norm(d) + 1e-6
    dirn = d / dist; dist = min(dist, L1 + L2 - 0.05)
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist); h = math.sqrt(max(L1 * L1 - a * a, 0))
    b = bend - dirn * (bend @ dirn); b /= (np.linalg.norm(b) + 1e-9)
    return hip + dirn * a + b * h, hip + dirn * dist

def footprint(s, cyc, off, stance, side_z, lift_h, x0=X0):
    """foot world position along the walk: planted during stance, swings to next print"""
    c = s / cyc + off; k = math.floor(c); ph = c - k
    P = (k - off + 0.3) * cyc
    if ph < stance:
        fp, lift, u = P, 0.0, 0.0
    else:
        u = (ph - stance) / (1 - stance); fp = P + cyc * ease(u); lift = lift_h * math.sin(math.pi * u)
    return np.array([x0 + D * fp, lift, side_z]), ph, u

# ------------------------------------------------------------------ man
CYC_MAN = 470.0 / 4.55          # stride chosen so both feet end planted when he stops (no sliding)
DOG_LEAD = 125.0
CYC_DOG = 470.0 / 7.02

def rot_fwd(v, a):
    """rotate a (forward, up) 2D vector by angle a (positive = toe down / heel up)"""
    c, s_ = math.cos(a), math.sin(a)
    return np.array([v[0] * c + v[1] * s_, -v[0] * s_ + v[1] * c])

def W3(base, fw_up, z=0.0):
    return base + np.array([D * fw_up[0], fw_up[1], z])

def F(o, sol, **kw):
    sol.update(kw); return sol

def mannequin(cam, t):
    x = man_x(t); s = X0 - x; mv = moving(t); cyc = CYC_MAN
    c0 = s / cyc
    hold = ease((t - 3.9) / 1.0) * (1 - ease((t - T_FALL - 0.1) / 0.5))
    look = ease((t - T_FALL - 0.15) / 0.35)                 # looks down at the dropped mug
    te = t - (T_STOP - 0.1)
    settle = deg(2.5) * math.exp(-3.0 * te) * math.sin(8.0 * te) if te > 0 else 0.0
    lean = deg(4.5) * mv + settle + deg(3) * look
    # pelvis rises over the planted leg (twice per stride) and shifts toward it
    bob = 1.8 * math.cos(4 * math.pi * (c0 - 0.28))
    sway = 2.0 * math.sin(2 * math.pi * (c0 - 0.05))
    breathe = 0.35 * math.sin(t * 2.1) * (1 - mv)
    hip = np.array([x, 92.0 + bob * mv, sway * mv])
    up = np.array([D * math.sin(lean), math.cos(lean), 0.0])
    twist = deg(6) * math.sin(2 * math.pi * c0) * mv          # shoulders counter-rotate to hips
    S = []
    # ---- torso
    rib = hip + up * (44 + breathe)
    S.append(F(0, solid_ell(cam, hip + [0, 1.5, 0], (11, 10, 15.5)), round=False))                    # pelvis
    S.append(F(0, solid_ell(cam, rib, (11.5, 15.5, 16.5 + breathe)), round=False))                    # rib cage  (M[1])
    S.append(F(0, solid_ell(cam, rib + up * 5 + [D * 3.5, 0, 0], (8.5, 9.5, 15.5)), round=False))     # chest
    S.append(F(0, solid_ell(cam, hip + up * 22 + [D * 0.5, 0, 0], (9.5, 11, 13.5)), round=False))     # abdomen
    S.append(F(0, solid_ell(cam, hip + [-D * 5, -3, 0], (8, 9, 14)), round=False))                    # glutes
    nb = hip + up * 59; nt = nb + up * 9 + [D * 2.2 * (1 + look), 0, 0]
    S.append(solid_cap(cam, nb + [-D * 1, 0, 0], nt, 5.6, 4.6))                                       # neck
    for side in (-1, 1):
        S.append(solid_cap(cam, nb, nb + [0, -2.5, side * 17], 5.2, 4.2))                             # trapezius
    head = nt + up * 11.5 + [D * (2.5 + 2.5 * look), -2.5 * look, 0]
    S.append(F(0, solid_ell(cam, head, (10.3, 11.6, 9.6)), round=True))                               # cranium
    S.append(F(0, solid_ell(cam, head + [D * 3.2, -7.8 - 0.5 * look, 0], (6.0, 4.8, 6.8)), round=True))  # jaw
    hands = {}
    for side in (-1, 1):
        off = 0.0 if side < 0 else 0.5
        hz = side * 11.5
        hj = hip + [0, -3, hz]
        c = c0 + off; k = math.floor(c); ph = c - k
        P = (k - off + 0.3) * cyc; stance = 0.6
        # foot frame (forward, up) relative to ankle: heel, toe
        A_, Hh, Tt = np.array([0.0, 8.5]), np.array([-4.5, 2.5]), np.array([14.0, 1.5])
        if ph < stance:
            pitch = deg(32) * ease((ph - 0.42) / 0.18) * mv           # heel lifts, roll over the toe
            fx = X0 + D * P
            toe = np.array([fx + D * Tt[0], Tt[1], hz * 1.05])
            rel = lambda q: W3(toe, rot_fwd(q - Tt, pitch), 0.0) if pitch else W3(np.array([fx, 0, hz * 1.05]), q)
        else:
            u = (ph - stance) / (1 - stance)
            fx = X0 + D * (P + cyc * ease(u))
            lift = 9.0 * math.sin(math.pi * u) * mv
            pitch = (deg(32) * (1 - u) * 1.6 - deg(14) * ease((u - 0.55) / 0.45)) * mv if u < 0.62 else -deg(14) * (1 - ease((u - 0.62) / 0.38) * 0.0) * mv
            pitch = deg(32) * max(0, 1 - u / 0.35) - deg(14) * ease((u - 0.5) / 0.5)
            pitch *= mv
            anc = np.array([fx, lift, hz * 1.05])
            rel = lambda q: W3(anc + [0, 8.5, 0], rot_fwd(q - A_, pitch), 0.0)
        ankle_t = rel(A_); heel = rel(Hh); toe_w = rel(Tt)
        knee, ankle = ik(hj, ankle_t, 44.5, 43.5, np.array([D, 0.15, 0]))
        S.append(solid_cap(cam, hj, knee, 7.8, 5.2))                                                # thigh
        S.append(solid_cap(cam, hj + (knee - hj) * 0.15 + [D * 2.2, 0, 0], hj + (knee - hj) * 0.8 + [D * 1.6, 0, 0], 6.4, 5.0))  # quads
        S.append(solid_cap(cam, knee, ankle, 4.6, 3.0))                                             # shin
        S.append(solid_cap(cam, knee + (ankle - knee) * 0.12 - [D * 1.8, 0, 0], knee + (ankle - knee) * 0.55 - [D * 1.2, 0, 0], 5.6, 3.9))  # calf
        S.append(solid_cap(cam, heel + [0, 1.5, 0], toe_w + [0, 1.0, 0], 3.9, 2.9))                  # foot
        S.append(solid_ell(cam, heel + [0, 2.2, 0], (4.0, 3.2, 3.6)))                               # heel
        # ---- arm, swings opposite to the same-side leg
        sh = rib + up * 11 + [0, 0, side * 19.5] + np.array([D * side * 1.5 * twist / deg(6), 0, 0]) * 0
        swing = -deg(18) * math.cos(2 * math.pi * (c0 + off)) * mv
        b = swing; fo = b + deg(10) + deg(16) * mv
        if side < 0:
            b = b * (1 - hold) + deg(48) * hold; fo = fo * (1 - hold) + deg(HAND_UP) * hold
        el = seg(sh, b, 29.5) + [0, 0, side * 3]; wr = seg(el, fo, 25.5) + [0, 0, side * 3]
        S.append(F(0, solid_ell(cam, sh + [0, -2, 0], (6.5, 8.0, 6.5)), round=False))                  # deltoid
        S.append(solid_cap(cam, sh, el, 5.0, 3.8))                                                  # upper arm
        S.append(solid_cap(cam, sh + (el - sh) * 0.25 + [D * 1.2, 0, 0], sh + (el - sh) * 0.75 + [D * 1.0, 0, 0], 4.6, 3.6))  # biceps
        S.append(solid_cap(cam, el, wr, 4.1, 2.6))                                                  # forearm
        S.append(solid_cap(cam, el + (wr - el) * 0.08, el + (wr - el) * 0.5, 4.6, 3.3))              # forearm muscle
        hdir = (wr - el) / (np.linalg.norm(wr - el) + 1e-6)
        curl = 0.35 if side > 0 or hold < 0.5 else 0.6
        hp = wr + hdir * 5.0
        S.append(solid_cap(cam, wr, hp, 2.9, 3.2))                                                  # palm
        S.append(solid_cap(cam, hp, hp + hdir * 4.5 + np.array([D, 0, 0]) * 2.5 * curl, 2.6, 1.7))   # fingers
        S.append(solid_cap(cam, wr + hdir * 1.5 + [0, 0, -side * 2.2], wr + hdir * 4.5 + [D * 2.5, 0, -side * 2.8], 1.4, 1.0))  # thumb
        hands[side] = hp + hdir * 1.0 + [D * 1, 2, 0]
    return S, hands[-1], hip

# ------------------------------------------------------------------ dog
def dog(cam, t):
    x = man_x(t); s = X0 - x; mv = moving(t)
    xd = x + D * DOG_LEAD; zd = -34; cyc = CYC_DOG
    cd = s / cyc
    bob = 1.0 * math.cos(4 * math.pi * cd) * mv
    breathe = 0.5 * math.sin(t * 5.0) * (1 - mv)                       # panting
    c = np.array([xd, 47 + bob, zd])
    S = []
    R = lambda o, r: F(0, solid_ell(cam, c + o, r), round=False)
    S.append(R([D * 15, 2.5, 0], (15, 14 + breathe, 11)))                # deep chest
    S.append(R([D * 4, 5.5, 0], (13, 10.5, 10)))                          # rib cage
    S.append(R([-D * 7, 7.5, 0], (11, 7.5, 8.5)))                         # tucked belly / loin
    S.append(R([-D * 19, 6.5, 0], (11, 10.5, 9.5)))                       # croup / hindquarters
    S.append(R([D * 15, 7, 0], (7, 10, 10.5)))                            # shoulder blades
    nod = deg(6) * math.sin(4 * math.pi * cd) * mv + deg(8) * (1 - mv) * math.sin(t * 0.9)
    withers = c + [D * 19, 13, 0]
    hc = c + [D * (33 + 2 * math.cos(nod)), 25 + 2 * (1 - mv) + 3 * math.sin(nod), 0]
    S.append(solid_cap(cam, withers, hc + [-D * 2, -2, 0], 8.0, 5.6))      # neck
    S.append(F(0, solid_ell(cam, hc, (7.2, 6.4, 6.0)), round=False))      # skull
    mz0 = hc + [D * 5, -1.5, 0]; mz1 = mz0 + [D * 10, -3.5 - 2 * math.sin(nod), 0]
    S.append(solid_cap(cam, mz0, mz1, 3.9, 2.4))                           # muzzle
    S.append(solid_cap(cam, mz0 + [0, -2.6, 0], mz1 + [-D * 1.5, -2.6 - 0.8 * (1 - mv) * (0.5 + 0.5 * math.sin(t * 10)), 0], 2.6, 1.5))  # jaw (pants when stopped)
    S.append(solid_ell(cam, mz1 + [D * 0.8, 0.4, 0], (1.9, 1.6, 1.8)))     # nose
    for sd in (-1, 1):
        e0 = hc + [-D * 2, 4.5, sd * 3.6]
        S.append(solid_cap(cam, e0, e0 + [-D * 2.5, 7.5, sd * 1.6], 2.6, 0.7, flat=True))      # ear
    wag = math.sin(t * (10 if mv > 0.5 else 15)) * (0.4 + 0.6 * (1 - mv))
    t0 = c + [-D * 28, 9, 0]; t1 = t0 + [-D * 8, 7, wag * 5]; t2 = t1 + [-D * 5, 9, wag * 8]; t3 = t2 + [D * 0.5, 6, wag * 9]
    S.append(solid_cap(cam, t0, t1, 3.0, 2.3)); S.append(solid_cap(cam, t1, t2, 2.3, 1.7)); S.append(solid_cap(cam, t2, t3, 1.7, 0.7))
    for front in (1, 0):
        for sd in (-1, 1):
            off = 0.0 if (front == 1) == (sd < 0) else 0.5
            lz = zd + sd * 6.5
            hx = D * (17 if front else -21)
            hj = c + [hx, 0 if front else 1, sd * 6.5]
            cph = cd + off; k = math.floor(cph); ph = cph - k
            P = (k - off + 0.3) * cyc; stance = 0.55
            if ph < stance:
                px = X0 + D * DOG_LEAD + hx + D * P; lift = 0.0; flex = 0.0
            else:
                u = (ph - stance) / (1 - stance); px = X0 + D * DOG_LEAD + hx + D * (P + cyc * ease(u))
                lift = 6.5 * math.sin(math.pi * u) * mv; flex = math.sin(math.pi * u) * mv
            paw = np.array([px, lift, lz])
            if front:
                wrist = paw + [-D * (1.5 + 3 * flex), 6.5 + 1.5 * flex, 0]              # pastern
                elbow, wr_ = ik(hj, wrist, 15.0, 17.0, np.array([-D, 0, 0]))
                S.append(solid_cap(cam, hj, elbow, 6.0, 3.8)); S.append(solid_cap(cam, elbow, wr_, 3.1, 2.3))
                S.append(solid_cap(cam, wr_, paw + [0, 1.5, 0], 2.3, 2.0))
            else:
                hock = paw + [-D * (3.5 + 2 * flex), 10.5, 0]                            # metatarsus
                stifle, hk = ik(hj, hock, 18.0, 17.5, np.array([D, -0.2, 0]))
                S.append(solid_cap(cam, hj, stifle, 7.8, 4.4))                            # thigh
                S.append(solid_cap(cam, stifle, hk, 3.8, 2.4))                            # shank
                S.append(solid_cap(cam, hk, paw + [0, 1.5, 0], 2.4, 2.0))
            S.append(solid_ell(cam, paw + [D * 2.2, 1.6, 0], (3.8, 2.0, 3.0)))            # paw
    return S, c

# ------------------------------------------------------------------ tree, car, mug
def tree(cam, t=0.0):
    sway = 3.0 * math.sin(t * 1.3)
    S = [solid_cap(cam, (480, 0, 430), (480 + sway * 0.3, 160, 430), 15, 9)]
    S.append(solid_cap(cam, (480, 120, 430), (440 + sway * 0.6, 195, 425), 6, 3))
    S.append(solid_cap(cam, (480, 130, 430), (525 + sway * 0.6, 200, 435), 5.5, 3))
    for (dx, dy, dz, r) in [(0, 245, 0, 62), (-62, 210, -15, 48), (60, 212, 12, 50), (-30, 285, 5, 46), (35, 292, -8, 44), (-85, 250, 10, 34), (88, 252, 0, 32)]:
        S.append(solid_ell(cam, (480 + dx + sway, dy, 430 + dz), (r, r * 0.82, r)))
    return S

def car_body(cam, x, z, t, heading=1.0):
    """profile written with the FRONT (hood) toward +x; heading = sign of travel flips it"""
    y = 1.0 * math.sin(t * 9.0)             # suspension bob
    prof = [(215, 22), (218, 52), (140, 66), (85, 72), (45, 122), (-68, 124), (-120, 80), (-205, 74), (-218, 50), (-214, 22)]   # hood at +x
    n = len(prof); P = []
    for zz in (z - 84, z + 84):
        for (px, py) in prof: P.append([x + heading * px, py + y, zz])
    P = np.array(P, float)
    faces = [list(range(n)), list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return solid_poly(cam, P, faces)

def mug_solids(cam, pos, rot):
    cr, sr = math.cos(rot), math.sin(rot)
    Rm = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    a = Rm @ np.array([0, 1, 0.0]); side = Rm @ np.array([D, 0, 0.0]); c = np.array(pos)
    body = solid_cap(cam, c - a * 6, c + a * 6, 5.6, 5.9, flat=True)
    h0 = c + a * 3.5 + side * 5.5; h1 = c + side * 9.5; h2 = c - a * 3.5 + side * 5.5
    return [body, solid_cap(cam, h0, h1, 1.6, 1.6), solid_cap(cam, h1, h2, 1.6, 1.6)]

def simulate_shard(v0, spin0, ts, g=981.0, e=0.35, mu=0.55, dt=1 / 240):
    """ballistic shard with bounces and ground friction; returns displacement, height, angle"""
    vx, vy, vz = v0; p = np.zeros(3); p[1] = 2.0; ang = 0.0; w = spin0; tt = 0.0
    while tt < ts:
        h = min(dt, ts - tt)
        vy -= g * h; p += np.array([vx, vy, vz]) * h; ang += w * h
        if p[1] < 0.8:
            p[1] = 0.8
            if abs(vy) > 25: vy = -vy * e; vx *= mu; vz *= mu; w *= 0.5
            else: vy = 0; vx *= (1 - 6 * h); vz *= (1 - 6 * h); w *= (1 - 8 * h)
        tt += h
    return p, ang
