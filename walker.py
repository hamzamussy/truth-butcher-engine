"""walker.py - natural human walk for the mannequin (side profile).

Rules that make it read as a person, not a robot:
  * the standing leg is nearly straight (knee ~170-175 deg); the pelvis height is SOLVED from the planted
    leg(s) each frame, so it rises over the standing leg and dips in double support by itself
  * heel strike -> foot flat -> heel lifts and the foot rolls over the toe -> toe off -> swing
  * feet are planted (never slide); the stop is a real last step: the trailing foot comes up beside
    the front foot, then the weight settles onto one leg (relaxed contrapposto)
  * arms hang loose and swing opposite the legs with a soft elbow; no forward lean when standing
"""
import math, numpy as np
from scene3d import solid_cap, solid_ell

D = -1.0                       # walking direction (-x)
X0 = 520.0
V = 125.0                      # relaxed walking speed, cm/s
CYC = 135.0                    # one full stride (two steps) = 2 x 67.5 cm
T_A = 4.0 * CYC / V            # moment the front (left) foot lands for the last time
DD = 0.25 * CYC + 1.0           # pelvis travel after that, to arrive over the front foot
TD = 2 * DD / V                # deceleration time (uniform)
T_STOP = T_A + TD
T_FALL = 5.7
HAND_UP = 100
L1, L2 = 44.5, 43.5            # thigh, shin
ANK = 8.5                      # ankle height above the sole
REACH = 0.999 * (L1 + L2)
OFFS = 0.25                    # heel strikes this fraction of a stride ahead of the pelvis
WALK_CAP = 1.0                 # pelvis rides this much lower while walking (soft knee at mid-stance)      # how straight the standing leg gets
HIPJ = 3.0                     # hip joints sit 3 cm below the pelvis centre

def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)
def deg(a): return math.radians(a)
def seg(o, ang, L): return o + np.array([D * L * math.sin(ang), -L * math.cos(ang), 0.0])

def man_s(t):
    if t <= T_A: return V * max(t, 0.0)
    tau = min(t - T_A, TD)
    return 4.0 * CYC + V * (tau - tau * tau / (2 * TD))

def man_x(t): return X0 + D * man_s(t)
def moving(t): return 1.0 - ease((t - T_A) / TD)
def turn_deg(t): return 4.0 + 24.0 * ease((t - T_FALL - 0.05) / 0.7)     # turns a little toward the dropped mug

def _t_at_s(target):
    lo, hi = 0.0, T_STOP
    for _ in range(50):
        m = (lo + hi) / 2
        if man_s(m) < target: lo = m
        else: hi = m
    return (lo + hi) / 2

T_LIFT = _t_at_s(4.1 * CYC)            # trailing (right) foot lifts for the closing step
CLOSE_DUR = 0.50
T_LAND = T_LIFT + CLOSE_DUR
P_LEFT_FINAL = 4.25 * CYC
P_RIGHT_FINAL = P_LEFT_FINAL + 17.0    # free foot rests a little ahead of the standing foot

def ik(hip, foot, bend):
    d = foot - hip; dist = np.linalg.norm(d) + 1e-6
    dirn = d / dist; dist = min(dist, L1 + L2 - 0.05)
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist); h = math.sqrt(max(L1 * L1 - a * a, 0))
    b = bend - dirn * (bend @ dirn); b /= (np.linalg.norm(b) + 1e-9)
    return hip + dirn * a + b * h, hip + dirn * dist

# foot frame in (forward, up) cm relative to the ankle ground point
A_, HEEL, TOE = np.array([0.0, ANK]), np.array([-5.0, 2.5]), np.array([15.0, 1.5])

def _rot(v, a):                          # a > 0: heel up / toe down
    c, s = math.cos(a), math.sin(a)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c])

def _foot(t, s, side):
    """returns ankle, heel, toe (world), planted flag"""
    off = 0.0 if side < 0 else 0.5
    c = s / CYC + off; k = math.floor(c); ph = c - k
    P = (k - off + OFFS) * CYC
    stance = 0.6
    w = ease((t - T_LAND) / 0.5)          # weight settling onto the left leg after the stop
    zf = side * (6.5 + 3.5 * ease((t - T_A) / (T_STOP - T_A + 0.3)))
    if side > 0: zf += 2.0 * w
    def place(px, lift, pitch, pivot):
        g = np.array([X0 + D * px, lift, zf])
        piv = {'heel': HEEL, 'toe': TOE, 'ank': A_}[pivot]
        loc = lambda q: g + np.array([D * (piv + _rot(q - piv, pitch))[0], (piv + _rot(q - piv, pitch))[1], 0.0])
        return loc(A_), loc(HEEL), loc(TOE)
    def swing(a0, a1, u, lift_h, p0, p1):
        # continuous swing: ankle travels from push-off to landing, the foot turns about the ankle
        pitch = p0 * (1 - u) ** 1.6 + p1 * ease((u - 0.45) / 0.55)
        a = a0 + (a1 - a0) * ease(u) + np.array([0.0, lift_h * math.sin(math.pi * u) ** 0.8, 0.0])
        rel = lambda q: a + np.array([D * _rot(q - A_, pitch)[0], _rot(q - A_, pitch)[1], 0.0])
        return rel(A_), rel(HEEL), rel(TOE)
    PUSH, LAND = deg(34), -deg(12)
    # closing step of the trailing foot when he stops
    if side > 0 and t >= T_LIFT:
        u = min(1.0, (t - T_LIFT) / CLOSE_DUR)
        if u < 1.0:
            a0 = place(3.75 * CYC, 0.0, PUSH, 'toe')[0]; a1 = place(P_RIGHT_FINAL, 0.0, 0.0, 'ank')[0]
            return (*swing(a0, a1, u, 5.0, PUSH, 0.0), False)
        if w > 0:                        # free leg relaxes: heel eases up a little
            return (*place(P_RIGHT_FINAL, 0.0, deg(5) * w, 'toe'), True)
        return (*place(P_RIGHT_FINAL, 0.0, 0.0, 'ank'), True)
    if side < 0 and s >= 4.0 * CYC - 1e-6:
        return (*place(P_LEFT_FINAL, 0.0, 0.0, 'ank'), True)
    if ph < stance:
        if ph < 0.07:
            return (*place(P, 0.0, LAND * (1 - ph / 0.07), 'heel'), True)       # foot rolls down off the heel
        pitch = PUSH * ease((ph - 0.38) / 0.22)                                   # heel rises, roll over the toe
        return (*place(P, 0.0, pitch, 'toe'), True)
    u = (ph - stance) / (1 - stance)
    a0 = place(P, 0.0, PUSH, 'toe')[0]; a1 = place(P + CYC, 0.0, LAND, 'heel')[0]
    return (*swing(a0, a1, u, 6.5, PUSH, LAND), False)

def F(sol, **kw):
    sol.update(kw); return sol

def mannequin(cam, t, hold_on=True, look_on=True):
    s = man_s(t); x = X0 + D * s; mv = moving(t)
    c0 = s / CYC
    hold = ease((t - 3.9) / 1.0) * (1 - ease((t - T_FALL - 0.1) / 0.5)) * hold_on
    look = ease((t - T_FALL - 0.15) / 0.35) * look_on
    w = ease((t - T_LAND) / 0.5)
    breathe = 0.35 * math.sin(t * 2.0) * (1 - mv)
    feet = {sd: _foot(t, s, sd) for sd in (-1, 1)}
    # pelvis height solved from the planted leg(s): standing leg nearly straight
    hz = {sd: sd * 9.0 for sd in (-1, 1)}
    hip_z = -2.6 * w + 1.0 * math.sin(2 * math.pi * c0) * mv
    drop = {-1: 0.0, 1: 1.4 * w}                      # free-side hip drops in the relaxed stand
    ys = []
    for sd in (-1, 1):
        a, _, _, planted = feet[sd]
        if planted and not (sd > 0 and w > 0.5):   # pelvis rides on the planted leg(s) only
            dx = a[0] - x; dz = a[2] - (hip_z + hz[sd])
            ys.append(a[1] + math.sqrt(max(REACH ** 2 - dx * dx - dz * dz, 1.0)) + HIPJ + drop[sd])
    hip_y = min(ys) if ys else (ANK + REACH + HIPJ)
    hip_y = min(hip_y, ANK + REACH + HIPJ - WALK_CAP * mv)
    hip = np.array([x, hip_y, hip_z])
    lean = deg(2.0) * mv + deg(2.5) * look
    up = np.array([D * math.sin(lean), math.cos(lean), 0.0])
    tilt = deg(2.0) * w                                # shoulders tilt opposite the pelvis
    S = []
    rib = hip + up * (44 + breathe)
    S.append(F(solid_ell(cam, hip + [0, 1.5, 0], (11, 10, 15.5)), round=False))                   # pelvis
    S.append(F(solid_ell(cam, rib, (11.5, 15.5, 16.5 + breathe)), round=False))                   # rib cage (M[1])
    S.append(F(solid_ell(cam, rib + up * 5 + [D * 3.5, 0, 0], (8.5, 9.5, 15.5)), round=False))    # chest
    S.append(F(solid_ell(cam, hip + up * 22 + [D * 0.5, 0, 0], (9.5, 11, 13.5)), round=False))    # abdomen
    S.append(F(solid_ell(cam, hip + [-D * 5, -3, 0], (8, 9, 14)), round=False))                   # glutes
    nb = hip + up * 59; nt = nb + up * 9 + [D * (1.8 + 2.0 * look), 0, 0]
    S.append(solid_cap(cam, nb + [-D * 1, 0, 0], nt, 5.6, 4.6))                                   # neck
    for sd in (-1, 1):
        S.append(solid_cap(cam, nb, nb + [0, -2.5 + sd * 1.2 * math.sin(tilt) * 10, sd * 17], 5.2, 4.2))
    head = nt + up * 11.5 + [D * (2.2 + 2.5 * look), -2.5 * look, 0]
    S.append(F(solid_ell(cam, head, (10.3, 11.6, 9.6)), round=True))                              # cranium
    S.append(F(solid_ell(cam, head + [D * 3.2, -7.8 - 0.5 * look, 0], (6.0, 4.8, 6.8)), round=True))   # jaw
    hands = {}
    for sd in (-1, 1):
        off = 0.0 if sd < 0 else 0.5
        a_t, heel, toe, planted = feet[sd]
        hj = hip + [0, -HIPJ - drop[sd], hz[sd]]
        knee, ankle = ik(hj, a_t, np.array([D, 0.12, 0]))
        if np.linalg.norm(a_t - ankle) > 0.01:          # swing foot out of reach: the foot follows the leg
            heel = heel + (ankle - a_t); toe = toe + (ankle - a_t)
        E = dict(edge=(sd < 0))
        S.append(F(solid_cap(cam, hj, knee, 7.8, 5.2), **E))                                              # thigh
        S.append(solid_cap(cam, hj + (knee - hj) * 0.15 + [D * 2.2, 0, 0], hj + (knee - hj) * 0.8 + [D * 1.6, 0, 0], 6.4, 5.0))
        S.append(F(solid_cap(cam, knee, ankle, 4.6, 3.0), **E))                                           # shin
        S.append(solid_cap(cam, knee + (ankle - knee) * 0.12 - [D * 1.8, 0, 0], knee + (ankle - knee) * 0.55 - [D * 1.2, 0, 0], 5.6, 3.9))
        S.append(F(solid_cap(cam, heel + [0, 1.5, 0], toe + [0, 1.0, 0], 3.9, 2.9), **E))                  # foot
        S.append(solid_ell(cam, heel + [0, 2.2, 0], (4.0, 3.2, 3.6)))                                      # heel
        # arms: loose, opposite the legs, soft elbow that follows through
        sh = rib + up * 11 + [0, -sd * 1.5 * math.sin(tilt) * 10 * 0, sd * 19.5]
        A = deg(16)
        b = -A * math.cos(2 * math.pi * (c0 + off)) * mv + deg(5 if sd < 0 else 2) * (1 - mv)
        flex = deg(8) + deg(16) * min(1.0, max(0.0, b / A + 0.35)) * mv + deg(10) * (1 - mv)
        fo = b + flex
        if sd < 0:
            b = b * (1 - hold) + deg(48) * hold; fo = fo * (1 - hold) + deg(HAND_UP) * hold
        el = seg(sh, b, 29.5) + [0, 0, sd * (2.5 + 2.5 * (1 - mv))]; wr = seg(el, fo, 25.5) + [0, 0, sd * (2.0 + 3.0 * (1 - mv))]
        S.append(F(solid_ell(cam, sh + [0, -2, 0], (6.5, 8.0, 6.5)), round=False))                         # deltoid
        S.append(F(solid_cap(cam, sh, el, 5.0, 3.8), edge=(sd < 0)))
        S.append(solid_cap(cam, sh + (el - sh) * 0.25 + [D * 1.2, 0, 0], sh + (el - sh) * 0.75 + [D * 1.0, 0, 0], 4.6, 3.6))
        S.append(F(solid_cap(cam, el, wr, 4.1, 2.6), edge=(sd < 0)))
        S.append(solid_cap(cam, el + (wr - el) * 0.08, el + (wr - el) * 0.5, 4.6, 3.3))
        hdir = (wr - el) / (np.linalg.norm(wr - el) + 1e-6)
        curl = 0.6 if (sd < 0 and hold > 0.5) else 0.3
        hp = wr + hdir * 5.0
        S.append(F(solid_cap(cam, wr, hp, 2.9, 3.2), edge=(sd < 0)))
        S.append(solid_cap(cam, hp, hp + hdir * 4.5 + np.array([D, 0, 0]) * 2.5 * curl, 2.6, 1.7))
        S.append(solid_cap(cam, wr + hdir * 1.5 + [0, 0, -sd * 2.2], wr + hdir * 4.5 + [D * 2.5, 0, -sd * 2.8], 1.4, 1.0))
        hands[sd] = hp + hdir * 1.0 + [D * 1, 2, 0]
    return S, hands[-1], hip

def knee_report(t):
    """debug: knee angles and pelvis height"""
    class _C:
        def proj(self, P): P = np.atleast_2d(P); return P[:, :2], np.ones(len(P))
    s = man_s(t); feet = {sd: _foot(t, s, sd) for sd in (-1, 1)}
    S, hand, hip = mannequin(type('C', (), {'proj': lambda self, P: (np.atleast_2d(P)[:, :2], np.ones(len(np.atleast_2d(P))))})(), t)
    out = []
    w = ease((t - T_LAND) / 0.5)
    for sd in (-1, 1):
        drop = 1.4 * w if sd > 0 else 0.0
        hj = hip + [0, -HIPJ - drop, sd * 9.0]
        knee, ankle = ik(hj, feet[sd][0], np.array([D, 0.12, 0]))
        u1, u2 = hj - knee, ankle - knee
        ang = math.degrees(math.acos(np.clip(u1 @ u2 / (np.linalg.norm(u1) * np.linalg.norm(u2)), -1, 1)))
        out.append((sd, round(ang, 1), feet[sd][3], round(float(np.linalg.norm(feet[sd][0] - ankle)), 2)))
    return round(float(hip[1]), 1), out
