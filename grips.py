"""grips.py (v12) - hands that really hold things (docs/realism.md section 4).

A held object is ATTACHED to the hand: every frame its position and rotation come from the hand's grip point (the
grip table gives the object's offset and rotation in the hand). The fingers then close joint by joint until each
phalanx touches the object's real surface - no gap, no finger inside it. The arm solver brings the hand to the object
when the object leads (picking something up, two hands on one thing).

Use it through actor2:

    ph = OB.phone(ui=...)
    r = A2.man('idle', t, x, z, g=dict(phone=1.0), hold=dict(R=dict(obj=ph, grip='phone')))
    items = [A2.item(r, layer, 'man')]            # the person and what they hold, as one drawing (real overlaps)
    r['held']['R']                                  # the placed object (its world position, its screen, ...)
    r['grips']                                      # what the movement inspector's GRIP check reads

A hold: dict(obj=Obj, grip=name, + options)
    present=0..1    how far the hand turns to show the object the grip's natural way (default 1)
    look=(x,y,z)    world direction the object's front should face instead (e.g. towards the camera)
    rest=(pos, R)   where the object rests in the world (on a table): with reach / closed it is picked up or put down
    reach=0..1      the arm goes to the resting object (the hand arrives exactly at the grip)
    closed=0..1     fingers: 0 open ... 1 closed on the object; the object is in the hand once closed reaches 1
    frm=(pos, R)    with a lead (at, or a phone going to the ear): the move starts from the hand's grip on the object at
                    this pose (where it was picked up) and goes to the new one - position and turn, the shortest way
    clear=deg or (out, fwd)   with frm: the upper arm swings this far outwards (and forwards) in the middle of the
                    move (when the inspector says the forearm passes through the body)
    offb=(out,up,fwd)  the same in the body's own directions (cm) - e.g. a phone rises BESIDE the face and then goes in
                    to the ear: offb=(14, -6, -2) fading to 0 over the last half of the move. Never a big forward
                    offset for a thing going to the head: it sweeps across the face (v12.1, Mussy's review)
    off=(x,y,z)     with rest: the hand's target is this far (world cm) from its grip - come down onto a thing from above
    back=cm         with rest: the hand is drawn this far straight back (out of a mug's handle) before it leaves
    at=(pos, R)     the object LEADS: it is at this world pose and the hand(s) come to it (two-hand grips, steering
                    wheels, trolley bars); for hold['both'] this is how both hands share one object
    tap=0..1 or dict(R=, L=)   typing: the thumb lifted off the glass (0) ... down on it (1)
Hand frame used by the grip table (per hand): f = wrist -> knuckles, a = towards the thumb side, n = out of the palm;
origin = the middle of the palm. GRIPS[name] = dict(R=object axes in (f, a, n), off=object origin in (f, a, n) cm, ...).
"""
import math
_STRICT_EAR = True     # v12.1: the hand-at-the-head grips solve their elbow exactly along the grip's own elbow direction (pole_b): left free, two ways scored alike and the elbow flipped 13-27 cm between frames
import numpy as np
from actors import _set_world_rot, _rot_of
from gltfmesh import _align

FINGERS = ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb')
RAD = dict(Thumb=(1.65, 1.45, 1.38), Index=(1.40, 1.22, 1.15), Middle=(1.42, 1.30, 1.22), Ring=(1.30, 1.25, 1.02), Pinky=(1.30, 1.15, 1.05))   # cm: the three phalanges, measured on our figure's hand (its widest)
JMAX = dict(Thumb=(38.0, 55.0, 70.0), Index=(88.0, 105.0, 72.0), Middle=(88.0, 105.0, 72.0), Ring=(88.0, 105.0, 72.0), Pinky=(88.0, 100.0, 72.0))
PALM_T = 1.45            # cm from the hand's bone plane to the palm's skin
SOFT = 0.14              # cm: skin gives this much where it presses on something

# ------------------------------------------------------------------ small maths
def _unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def _aa(axis, ang):
    a = _unit(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
def _axis_angle(R):
    ang = math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-6: return np.array([1.0, 0, 0]), 0.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-6:                        # 180 degrees
        w, v = np.linalg.eigh((R + R.T) / 2); ax = v[:, np.argmax(w)]
    return _unit(ax), ang
def frame(z=None, y=None, x=None):
    """a rotation matrix (columns x, y, z) from two wanted axes; the first one given is kept exactly"""
    if z is not None and y is not None:
        z = _unit(z); y = _unit(np.asarray(y, float) - z * (np.asarray(y, float) @ z)); return np.c_[np.cross(y, z), y, z]
    if x is not None and y is not None:
        y = _unit(y); x = _unit(np.asarray(x, float) - y * (np.asarray(x, float) @ y)); return np.c_[x, y, np.cross(x, y)]
    if x is not None and z is not None:
        z = _unit(z); x = _unit(np.asarray(x, float) - z * (np.asarray(x, float) @ z)); return np.c_[x, np.cross(z, x), z]
    raise ValueError('two axes needed')
def rot_blend(Ra, Rb, w):
    ax, ang = _axis_angle(Rb @ Ra.T); return _aa(ax, ang * w) @ Ra

def _rotate_about(model, Ml, bone, axis, ang):
    if abs(ang) < 1e-6: return
    i = model.names.index(bone); G = model.world(Ml)
    _set_world_rot(model, Ml, i, _aa(axis, ang) @ _rot_of(G[i]))

# ------------------------------------------------------------------ the hand
def hand_frame(model, G, side, pre=''):
    """(C, Hs, L): palm centre (model space, metres), Hs = [f a n] as columns, L = wrist-to-knuckle length"""
    nm = model.names; P = lambda b: G[nm.index(pre + side + b)][:3, 3]
    h = P('Hand'); m1 = P('HandMiddle1'); L = float(np.linalg.norm(m1 - h)); f = (m1 - h) / L
    a = P('HandIndex1') - P('HandPinky1'); a = _unit(a - f * (a @ f))
    n = np.cross(f, a) * (-1.0 if side == 'Right' else 1.0)          # out of the PALM (a right hand, palm up, fingers away: thumb to the right)
    return h + f * (0.55 * L), np.c_[f, a, n], L

def set_hand(model, Ml, side, Hs_t, w=1.0, pre='', max_wrist=78.0):
    """turn the hand so its frame becomes Hs_t (blended by w). Half of the roll about the forearm goes into the
    forearm itself, and the wrist never bends more than max_wrist degrees from the forearm's line."""
    if w <= 0: return
    nm = model.names; ih = nm.index(pre + side + 'Hand'); ifa = nm.index(pre + side + 'ForeArm')
    G = model.world(Ml); _, Hs, _ = hand_frame(model, G, side, pre)
    Rd = Hs_t @ np.linalg.inv(Hs)                           # proper rotation (same handedness on both sides)
    ax, ang = _axis_angle(Rd); Rw = _aa(ax, ang * w)
    fa = _unit(G[ih][:3, 3] - G[ifa][:3, 3])
    tw = 2.0 * math.atan2(math.sin(ang * w / 2) * float(ax @ fa), math.cos(ang * w / 2))      # the roll about the forearm
    if tw > math.pi: tw -= 2 * math.pi
    Hs_goal = Rw @ Hs
    f_goal = Hs_goal[:, 0]; bend = math.degrees(math.acos(float(np.clip(f_goal @ fa, -1, 1))))
    if bend > max_wrist:                                    # too much: swing the goal back towards the forearm's line
        axb = np.cross(f_goal, fa)
        if np.linalg.norm(axb) > 1e-6: Hs_goal = _aa(axb, math.radians(bend - max_wrist)) @ Hs_goal
    _rotate_about(model, Ml, pre + side + 'ForeArm', fa, tw * 0.5)
    G = model.world(Ml); _, Hs2, _ = hand_frame(model, G, side, pre)
    _set_world_rot(model, Ml, ih, (Hs_goal @ np.linalg.inv(Hs2)) @ _rot_of(G[ih]))

def best_hand(model, G, side, Ro_ideal, Rg, Hs_cur, max_wrist=34.0, pre='', wz=1.0, wy=0.6):
    """the most natural hand that shows the object as close as possible to Ro_ideal: the forearm may roll freely
    (pronation / supination) but the wrist bends at most max_wrist degrees from the forearm's line"""
    nm = model.names; fa = _unit(G[nm.index(pre + side + 'Hand')][:3, 3] - G[nm.index(pre + side + 'ForeArm')][:3, 3])
    u = _unit(np.cross(fa, [0.0, 1.0, 0.0]) if abs(fa[1]) < 0.95 else np.cross(fa, [1.0, 0.0, 0.0])); v = np.cross(fa, u)
    sg = -1.0 if side == 'Right' else 1.0                  # (Rg already carries the left hand's mirror)
    best = None; RgD = Rg
    for beta in np.radians(np.linspace(0.0, max_wrist, 4)):
        for phi in (np.linspace(0, 2 * math.pi, 10, endpoint=False) if beta > 1e-6 else [0.0]):
            f = _unit(fa * math.cos(beta) + (u * math.cos(phi) + v * math.sin(phi)) * math.sin(beta))
            p = _unit(np.cross(f, fa if beta > 0.2 else u) if np.linalg.norm(np.cross(f, fa if beta > 0.2 else u)) > 1e-6 else np.cross(f, v)); q = np.cross(f, p)
            psi = np.linspace(0, 2 * math.pi, 36, endpoint=False)
            A = np.cos(psi)[:, None] * p + np.sin(psi)[:, None] * q                 # candidate thumb-side directions
            Nn = np.cross(np.tile(f, (len(psi), 1)), A) * sg
            Hs = np.stack([np.tile(f, (len(psi), 1)), A, Nn], -1)                   # (k, 3, 3) columns f a n
            Ro = Hs @ RgD
            sc_ = wz * (Ro[:, :, 2] @ Ro_ideal[:, 2]) + wy * (Ro[:, :, 1] @ Ro_ideal[:, 1]) + 0.08 * (A @ Hs_cur[:, 1]) - 0.004 * math.degrees(beta) / 10.0
            k = int(np.argmax(sc_))
            if best is None or sc_[k] > best[0]: best = (float(sc_[k]), Hs[k])
    return best[1]

# ------------------------------------------------------------------ the object's solid shape (object-local cm)
def sdf(prims, P):
    """signed distance (cm) from points P (n, 3, object-local) to the object's solid: < 0 inside"""
    P = np.atleast_2d(np.asarray(P, float)); d = np.full(len(P), 1e9)
    for pr in prims:
        k = pr[0]
        if k == 'rbox':
            c, hf, r = np.asarray(pr[1], float), np.asarray(pr[2], float), float(pr[3])
            Q = P - c
            if len(pr) > 4: Q = Q @ np.asarray(pr[4], float)                 # its own rotation (columns = its axes)
            q = np.abs(Q) - (hf - r)
            dd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
        elif k in ('cap', 'cyl'):
            a, b, r = np.asarray(pr[1], float), np.asarray(pr[2], float), float(pr[3])
            ab = b - a; L2 = float(ab @ ab) + 1e-12; t = (P - a) @ ab / L2
            if k == 'cap':
                dd = np.linalg.norm(P - (a + np.clip(t, 0, 1)[:, None] * ab), axis=1) - r
            else:
                rad = np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r; L = math.sqrt(L2)
                ax = np.maximum(-t * L, (t - 1) * L)
                dd = np.where((rad > 0) & (ax > 0), np.hypot(np.maximum(rad, 0), np.maximum(ax, 0)), np.maximum(rad, ax))
        elif k == 'ell':
            c, rd = np.asarray(pr[1], float), np.asarray(pr[2], float); q = (P - c) / rd; ln = np.linalg.norm(q, axis=1)
            dd = (ln - 1.0) * float(rd.min())
        elif k == 'ball':
            dd = np.linalg.norm(P - np.asarray(pr[1], float), axis=1) - float(pr[2])
        elif k == 'ring':                                 # a torus: centre, axis (unit), big radius, tube radius
            c, ax, Rr, r = np.asarray(pr[1], float), _unit(pr[2]), float(pr[3]), float(pr[4])
            q = P - c; h = q @ ax; rad = np.linalg.norm(q - np.outer(h, ax), axis=1)
            dd = np.hypot(rad - Rr, h) - r
        else: continue
        d = np.minimum(d, dd)
    return d

# ------------------------------------------------------------------ fingers that wrap the surface
_CH = {}
def _chain(model, side, pre=''):
    key = (id(model), side, pre)
    if key not in _CH:
        nm = model.names; out = {}
        for fg in FINGERS:
            out[fg] = [nm.index(pre + side + 'Hand%s%d' % (fg, k)) for k in (1, 2, 3, 4)]
        _CH[key] = out
    return _CH[key]

_RL = {}
def _rest_local(model):
    if id(model) not in _RL: _RL[id(model)] = [np.asarray(m, float).copy() for m in model.local(None, 0.0)]
    return _RL[id(model)]

def _fk(model, G, Ml, idx):
    """world matrices of one finger's joints (its parent is the hand, already in G)"""
    out = []; Gp = G[model.parent[idx[0]]]
    for i in idx:
        Gp = Gp @ Ml[i]; out.append(Gp)
    return out

def _samples(Gs, rad, sc):
    """sample points along the three phalanges with their radii (model metres, cm)"""
    P, Rr, seg = [], [], []
    for k in range(3):
        a, b = Gs[k][:3, 3], Gs[k + 1][:3, 3]
        us = (0.3, 0.65, 1.0) if k < 2 else (0.3, 0.6, 0.88)
        for u in us: P.append(a + (b - a) * u); Rr.append(rad[k] * sc); seg.append(k)
    return np.array(P), np.array(Rr), np.array(seg)

_OVER = {}
def fit_fingers(model, Ml, side, to_obj, prims, sc=1.0, spec=None, closed=1.0, pre='', axes=None):
    """close each finger joint by joint until it touches the object. to_obj(P) maps model-space points to
    object-local cm. spec: {finger: dict(mode='wrap'|'rest'|'hover'|'fixed'|'open', open=(a1, a2, a3) start angles,
    max=(...), hover=cm, fixed=(a1, a2, a3))}. closed 0..1 blends from the open pose to the fitted one.
    Returns stats {finger: (clearance_cm, touching)}."""
    spec = spec or {}; ch = _chain(model, side, pre); nm = model.names
    rest = _rest_local(model)
    for fg in FINGERS:                                    # start every finger from the rest pose: a grip is the same in any animation
        for i in ch[fg][:3]:
            Mi = Ml[i].copy(); Mi[:3, :3] = rest[i][:3, :3]; Ml[i] = Mi
    G = model.world(Ml); stats = {}; fitted = {}
    for fg in FINGERS:
        sp = dict(mode='wrap', open=(4.0, 6.0, 4.0) if fg != 'Thumb' else (0.0, 2.0, 2.0), hover=0.0); sp.update(spec.get(fg, {}) or {})
        idx = ch[fg]; free = 0; base_pose = None
        if fg == 'Thumb':
            # the thumb's base has three more freedoms: abd = lifted out of the palm (towards n; negative = laid down
            # towards the palm's plane), swing = towards the fingertips, add = across towards the index finger
            _, Hs_, _ = hand_frame(model, G, side, pre); M0 = Ml[idx[0]].copy(); M0[:3, :3] = rest[idx[0]][:3, :3]
            add = float(sp.get('add', 0.0)); swing = float(sp.get('swing', 0.0)); abd = float(sp.get('abd', 0.0))
            def base_pose(abd_, add_=None):
                add_ = add if add_ is None else add_
                Ml[idx[0]] = M0.copy(); Gs = _fk(model, G, Ml, idx); dd = _unit(Gs[1][:3, 3] - Gs[0][:3, 3])
                Rw = _aa(np.cross(dd, Hs_[:, 0]), math.radians(swing)) if abs(swing) > 1e-6 else np.eye(3)
                if abs(add_) > 1e-6: Rw = _aa(np.cross(Rw @ dd, -Hs_[:, 1]), math.radians(add_)) @ Rw
                dd2 = Rw @ dd
                if abs(abd_) > 1e-6: Rw = _aa(np.cross(dd2, Hs_[:, 2]), math.radians(abd_)) @ Rw
                Gp = G[model.parent[idx[0]]]; Rl = np.linalg.inv(Gp[:3, :3]) @ Rw @ Gp[:3, :3]
                Mn = M0.copy(); Mn[:3, :3] = Rl @ M0[:3, :3]; Ml[idx[0]] = Mn
            base_pose(abd)
            if sp['mode'] in ('wrap', 'rest') and sp.get('auto_abd', True):
                for _k in range(20):
                    Gs = _fk(model, G, Ml, idx); P, Rr, seg = _samples(Gs, RAD[fg], sc)
                    d0 = (sdf(prims, to_obj(P)) - Rr)
                    if d0[seg == 0].min() >= 0.05: break
                    abd += 3.0; base_pose(abd)
        if fg != 'Thumb' and sp.get('spread'):               # the finger leans sideways at its knuckle (+ = towards the thumb side)
            _, Hs_, _ = hand_frame(model, G, side, pre); Gs = _fk(model, G, Ml, idx); dd = _unit(Gs[1][:3, 3] - Gs[0][:3, 3])
            Rw = _aa(np.cross(dd, Hs_[:, 1]), math.radians(float(sp['spread'])))
            Gp = G[model.parent[idx[0]]]; Mn = Ml[idx[0]].copy(); Mn[:3, :3] = np.linalg.inv(Gp[:3, :3]) @ Rw @ Gp[:3, :3] @ Mn[:3, :3]; Ml[idx[0]] = Mn
        base = [Ml[i].copy() for i in idx[:3]]
        ax = [axes[nm[i]] for i in idx[:3]]
        amax = sp.get('max', JMAX[fg]); a0 = list(sp['open'])
        def apply(angs):
            for j in range(3):
                Mj = base[j].copy(); Mj[:3, :3] = Mj[:3, :3] @ _aa(ax[j], math.radians(angs[j])); Ml[idx[j]] = Mj
        def clear(angs, from_seg=0):
            apply(angs); Gs = _fk(model, G, Ml, idx); P, Rr, seg = _samples(Gs, RAD[fg], sc)
            d = sdf(prims, to_obj(P)) - Rr
            return float(d[seg >= from_seg].min()), float(d.min())
        amin = float(sp.get('min', -14.0))
        def dvec(angs):
            apply(angs); Gs = _fk(model, G, Ml, idx); P, Rr, seg = _samples(Gs, RAD[fg], sc)
            return sdf(prims, to_obj(P)) - Rr, seg
        if sp['mode'] == 'fixed':
            angs = list(sp['fixed'])
        elif fg == 'Thumb' and sp['mode'] in ('press', 'hover'):
            # the thumb comes DOWN onto the object (a screen, buttons, a rim, the front of a page): lifted clear first,
            # then lowered until its pad touches (press) or floats just above (hover)
            hov = float(sp.get('hover', 0.35 if sp['mode'] == 'hover' else 0.0)); angs = list(sp.get('curl', a0))
            by_add = sp.get('by') == 'add'; st3 = -3.0 if by_add else 3.0           # away from the object: less add, or more abd
            def dv(v_):
                if by_add: base_pose(abd, v_)
                else: base_pose(v_)
                base[0] = Ml[idx[0]].copy(); return dvec(angs)[0].min()
            ab = add if by_add else abd; ab0 = ab; n_ = 0
            while dv(ab) < hov + 0.25 and n_ < 26: ab += st3; n_ += 1
            if dv(ab) < hov and not by_add:
                # v12.1: turning one way cannot lift it clear (a phone lying on a desk: the thumb's way down the edge runs into the
                # table) - search the thumb's two turns together for the clear pose nearest the grip's own, so it rests on the
                # edge above the table instead of going through it
                best_ = None
                for da_ in range(-40, 41, 4):
                    for db_ in range(-30, 61, 4):
                        base_pose(abd + db_, add + da_); base[0] = Ml[idx[0]].copy(); d_ = dvec(angs)[0].min()
                        if d_ >= hov + 0.1:
                            c_ = abs(da_) + abs(db_)
                            if best_ is None or c_ < best_[0]: best_ = (c_, abd + db_, add + da_)
                if best_ is not None:
                    abd, add = best_[1], best_[2]; ab = ab0 = abd
            a_ = ab; hit = None; lim = float(sp.get('add_max', 55.0)) if by_add else float(sp.get('abd_min', -60.0))
            while closed > 0.0 and ((a_ < lim) if by_add else (a_ > lim)):      # v12.1: an OPEN hand's thumb stays where it rests - it only comes down onto the thing as the hand closes
                                                                              # (it used to hang straight down out of the palm, reaching for a thing still 9 cm below)
                if dv(a_ - st3) < hov: hit = (a_, a_ - st3); break
                a_ -= st3
            if hit is None: ab = ab0; free = 3
            else:
                lo, hi = hit
                for _ in range(6):
                    mid = (lo + hi) / 2
                    if dv(mid) < hov: hi = mid
                    else: lo = mid
                ab = lo
            if closed < 1.0 and sp.get('open_thumb') is not None and not by_add:
                # v12.1: the grip says where the thumb of the still-open hand is (abd, add): beside the palm, relaxed - not
                # hanging down out of the palm towards the thing (which reads as a claw while the hand hovers over a desk)
                c_ = max(closed, 0.0); ot_ = sp['open_thumb']
                base_pose(ab * c_ + float(ot_[0]) * (1.0 - c_), add * c_ + float(ot_[1]) * (1.0 - c_)); base[0] = Ml[idx[0]].copy()
            else:
                if closed < 1.0: ab = ab + (1.0 - max(closed, 0.0)) * 16.0 * (1.0 if not by_add else -1.0)
                dv(ab)
        elif fg == 'Thumb' and sp['mode'] == 'over':
            # a fist: the thumb closes OVER the curled fingers (its pad on the index or middle finger), touching them
            # without going into them or into the object. Searched once per grip + object and remembered.
            key_ = (side, sp.get('on', 'Index'), tuple(int(round(a_ / 3.0)) for f_ in FINGERS[:4] for a_ in fitted[f_][2]))
            sol = _OVER.get(key_)
            if sol is None:
                oP = np.vstack([fitted[f_][0] for f_ in FINGERS[:4]]); oR = np.concatenate([fitted[f_][1] for f_ in FINGERS[:4]])
                tP, tR, tS = fitted[sp.get('on', 'Index')][0], fitted[sp.get('on', 'Index')][1], fitted[sp.get('on', 'Index')][3]
                tP, tR = tP[tS == 1], tR[tS == 1]; k100 = 100.0 * sc
                def cost(sw_, ad_, ab_, cu_):
                    nonlocal swing
                    swing = sw_; base_pose(ab_, ad_); base[0] = Ml[idx[0]].copy(); apply(cu_)
                    Gs_ = _fk(model, G, Ml, idx); P_, R_, sg_ = _samples(Gs_, RAD[fg], sc)
                    dob = float((sdf(prims, to_obj(P_)) - R_).min())
                    D_ = np.linalg.norm(P_[:, None, :] - oP[None, :, :], axis=2) * k100 - R_[:, None] - oR[None, :]
                    dfi = float(D_.min())
                    tip = sg_ == 2
                    dt = float((np.linalg.norm(P_[tip][:, None, :] - tP[None, :, :], axis=2) * k100 - R_[tip][:, None] - tR[None, :]).min())
                    mid = float(D_[sg_ == 1].min())
                    return 9.0 * max(0.0, -dob - SOFT) + 9.0 * max(0.0, -dfi - 0.25) + abs(dt) + 0.35 * max(0.0, mid) + 0.004 * (abs(ab_) + ad_)
                best_ = None
                for sw_ in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0):
                    for ad_ in (0.0, 15.0, 30.0, 45.0, 60.0):
                        for ab_ in (-20.0, -5.0, 10.0, 25.0, 40.0, 55.0):
                            for cu_ in ((5.0, 12.0, 12.0), (10.0, 28.0, 30.0), (16.0, 42.0, 48.0)):
                                c_ = cost(sw_, ad_, ab_, cu_)
                                if best_ is None or c_ < best_[0]: best_ = (c_, sw_, ad_, ab_, cu_)
                x_ = [best_[1], best_[2], best_[3]] + list(best_[4]); c0_ = best_[0]
                for st_ in (7.0, 3.5, 1.5):                     # refine every angle in turn
                    for _r in range(2):
                        for i_ in range(6):
                            for sg2_ in (1.0, -1.0):
                                y_ = list(x_); y_[i_] += sg2_ * st_
                                if i_ >= 3 and not (0.0 <= y_[i_] <= JMAX[fg][i_ - 3]): continue
                                c_ = cost(y_[0], y_[1], y_[2], y_[3:])
                                if c_ < c0_ - 1e-6: x_, c0_ = y_, c_
                sol = tuple(x_); _OVER[key_] = sol
            k_ = max(closed, 0.0); swing = float(sp.get('swing', 0.0)) * (1 - k_) + sol[0] * k_
            base_pose(float(sp.get('abd', 0.0)) * (1 - k_) + sol[2] * k_, float(sp.get('add', 0.0)) * (1 - k_) + sol[1] * k_); base[0] = Ml[idx[0]].copy()
            angs = list(sol[3:])
        elif sp['mode'] == 'open':
            angs = list(a0)
        else:
            # joint by joint, from the knuckle outwards. A phalanx that starts inside the object first goes to the
            # nearest clear angle (curling through a handle, or flattening under a plate); then the joint closes until
            # the finger touches the object's real surface.
            angs = list(a0); hov = float(sp.get('hover', 0.0)); free = 0
            for j in range(3):
                d, seg = dvec(angs); opened = False
                if d[seg == j].min() < hov - SOFT:
                    best = None
                    for sgn in ((-1.0, 1.0) if sp['mode'] == 'rest' else (0.0,)):      # 'rest' fingers open first (they lie against a thing, never tunnel through it)
                        for st_ in range(1, 44):
                            for sg2 in ((sgn,) if sgn else (1.0, -1.0)):
                                a = angs[j] + sg2 * 3.0 * st_
                                if a > amax[j] or a < amin: continue
                                if dvec(angs[:j] + [a] + angs[j + 1:])[0][seg == j].min() >= hov - SOFT: best = (a, sg2); break
                            if best: break
                        if best: break
                    if best is None: continue
                    lo, hi = (best[0] - 3.0, best[0]) if best[1] > 0 else (best[0], best[0] + 3.0)     # refine the edge of the clear range
                    for _ in range(5):
                        mid = (lo + hi) / 2; okm = dvec(angs[:j] + [mid] + angs[j + 1:])[0][seg == j].min() >= hov - SOFT
                        if best[1] > 0: lo, hi = (lo, mid) if okm else (mid, hi)
                        else: lo, hi = (mid, hi) if okm else (lo, mid)
                    angs[j] = hi if best[1] > 0 else lo
                    if best[1] < 0: continue                 # it opened until clear: it rests against the surface there
                    d, seg = dvec(angs)
                ok = (seg >= j) & (d >= hov - SOFT)          # what is clear now may stop the closing; what is still inside is its own joint's job
                step = 4.0; a = angs[j]; hit = None
                while a < amax[j]:
                    a2 = min(a + step, amax[j])
                    if (dvec(angs[:j] + [a2] + angs[j + 1:])[0][ok] < hov).any(): hit = (a, a2); break
                    a = a2
                if hit is None:                              # nothing to touch: a relaxed curl, never a fist round air
                    angs[j] = max(angs[j], min(amax[j], sp.get('nohit', (30.0, 36.0, 22.0) if fg != 'Thumb' else (10.0, 14.0, 10.0))[j])); free += 1
                    if (dvec(angs)[0][ok] < hov).any(): angs[j] = a
                    continue
                lo, hi = hit
                for _ in range(6):
                    mid = (lo + hi) / 2
                    if (dvec(angs[:j] + [mid] + angs[j + 1:])[0][ok] < hov).any(): hi = mid
                    else: lo = mid
                angs[j] = lo
            for k_ in (2, 1, 0):                             # anything still inside: ease that joint open
                n_ = 0
                while dvec(angs)[0].min() < -SOFT and angs[k_] > amin and n_ < 30:
                    d0_ = dvec(angs)[0].min(); angs[k_] -= 2.0; n_ += 1
                    if dvec(angs)[0].min() < d0_ - 1e-4: angs[k_] += 2.0; break
            if 'limit' in sp and isinstance(sp['limit'], (int, float)): angs = [min(a, sp['limit']) for a in angs]
        apply(angs); _Gf = _fk(model, G, Ml, idx); _Pf, _Rf, _Sf = _samples(_Gf, RAD[fg], sc); fitted[fg] = (_Pf, _Rf, list(angs), _Sf)
        if closed < 1.0 and not (fg == 'Thumb' and sp['mode'] in ('press', 'hover')):
            full_ = list(angs); mix_ = lambda c_: [a0[j] + (full_[j] - a0[j]) * c_ for j in range(3)]
            c_ = max(closed, 0.0); angs = mix_(c_)
            if sp['mode'] in ('wrap', 'rest') and dvec(angs)[0].min() < -SOFT - 0.07:
                # opening would push the finger through the thing (a finger still inside a handle): it opens only as far as
                # it can; as the hand draws back it opens the rest of the way
                lo_, hi_ = c_, 1.0
                for st_ in np.linspace(c_, 1.0, 9)[1:]:
                    if dvec(mix_(float(st_)))[0].min() >= -SOFT - 0.07: hi_ = float(st_); break
                    lo_ = float(st_)
                for _ in range(5):
                    md_ = (lo_ + hi_) / 2
                    if dvec(mix_(md_))[0].min() >= -SOFT - 0.07: hi_ = md_
                    else: lo_ = md_
                angs = mix_(hi_)
        apply(angs); Gs = _fk(model, G, Ml, idx); P, Rr, seg = _samples(Gs, RAD[fg], sc)
        d = sdf(prims, to_obj(P)) - Rr
        stats[fg] = (float(d.min()), sp['mode'], angs, sp['mode'] in ('wrap', 'rest', 'hover', 'press') and free >= 3)
    return stats

def palm_points(C, Hs, L, sc, side):
    """sample points on the palm's skin (model metres) for seating an object on the palm"""
    f, a, n = Hs[:, 0], Hs[:, 1], Hs[:, 2]; cm = 0.01 * sc
    pts = [C + n * PALM_T * cm, C + f * 0.30 * L + n * PALM_T * cm, C - f * 0.30 * L + n * (PALM_T + 0.2) * cm,
           C + a * 2.6 * cm + n * PALM_T * cm, C - a * 2.8 * cm + n * PALM_T * cm, C + f * 0.36 * L + a * 2.4 * cm + n * (PALM_T - 0.1) * cm, C + f * 0.36 * L - a * 2.6 * cm + n * (PALM_T - 0.1) * cm]
    return np.array(pts)

# ------------------------------------------------------------------ the grip table
# Everything is written for the RIGHT hand in its own coordinates (cm): f = wrist -> knuckles, a = towards the thumb
# side, n = out of the palm; origin = the middle of the palm. Landmarks of our figure's hand in these coordinates:
# wrist (-5.5, 0, 0); knuckles: index (4.5, 2.6), middle (4.5, 0), ring (3.8, -2.5), little (3.0, -4.9); the fingers are
# about 10 / 10.5 / 9.5 / 7 cm long; the thumb starts at (-2.6, 2.8, 1.3) and rests pointing forwards and out of the palm.
# The left hand uses the mirror image automatically (the object is mirrored in its own plane of symmetry, `sym`).
_AX = {'x': (1, 0, 0), '-x': (-1, 0, 0), 'y': (0, 1, 0), '-y': (0, -1, 0), 'z': (0, 0, 1), '-z': (0, 0, -1)}
def G(top, front, p=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0), obj_top='y', obj_front='-z', sym='x', **kw):
    """a grip. top / front: where the object's top and its front point, as directions in hand coordinates.
    obj_top / obj_front: which of the object's own axes are its top and its front (default +y and -z).
    p: the object-local point (cm; or a function of the object) that sits at the hand point q (cm).
    sym: the object's own axis whose flip gives its mirror image (for the left hand)."""
    y = _unit(top); z = -np.asarray(front, float); z = _unit(z - y * (z @ y))
    Rg0 = np.c_[-np.cross(y, z), y, z]                       # (f, a, n) is a left-handed set on the right hand
    yc = np.array(_AX[obj_top], float); zc = -np.array(_AX[obj_front], float); B = np.c_[np.cross(yc, zc), yc, zc]
    d = dict(R=Rg0 @ B.T, B=B, p=p, q=q, sym=sym); d.update(kw); return d
def _deg(d): return math.radians(d)
def _dir(f=0.0, a=0.0, n=0.0): return _unit((f, a, n))
W = lambda **k: dict(mode='wrap', **k)
REST = lambda **k: dict(dict(mode='rest', hover=0.1, open=(-8.0, -11.0, -10.0)), **k)    # lying against a surface: starts straight, then settles on it
FIX = lambda *a: dict(mode='fixed', fixed=a)
_PH_Y = (math.sin(_deg(20.0)), math.cos(_deg(20.0)), 0.0)              # a phone lies diagonally across the hand
_PH_E = (math.cos(_deg(20.0)), -math.sin(_deg(20.0)), 0.0)             # across it, towards the fingers
def _tilted(n_deg, across): return np.array([0, 0, 1.0]) * math.cos(_deg(n_deg)) - np.asarray(across, float) * math.sin(_deg(n_deg))
GRIPS = {}
# ---- phone, one hand: cradled diagonally - its near edge in the crease at the base of the thumb, its back on the
#      fingers, the fingertips round the far edge, the little finger under the bottom corner, the thumb free over the screen
GRIPS['phone'] = G(_PH_Y, _tilted(15.0, _PH_E), p=(-3.75, -2.7, 0.4), q=(-0.25, 0.0, 1.6), seat=True, weight='light', present='face',
                   fingers=dict(Thumb=dict(mode='hover', hover=0.3, curl=(0.0, 6.0, 8.0), add=8.0)))
# ---- phone to the ear (v12.1, rebuilt after Mussy's review): the phone lies ALONG the hand - its back on the fingers
#      and the top of the palm, its top third above the fingertips at the ear, its bottom in the middle of the palm; the
#      four fingers together up its back, the thumb pressed on its rear long edge. The wrist stays almost straight and
#      the elbow hangs DOWN IN FRONT of the chest (pole_b), the forearm rising to the ear - never the elbow up beside or
#      behind the head (the old grip held the phone across the fingers, which put the wrist on top of the shoulder,
#      folded the arm flat, threw the elbow up behind the head and bent the wrist 70-78 degrees: "snapped").
GRIPS['phone_ear'] = G((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), p=(0.0, -6.5, 0.4), q=(2.5, -1.5, 1.8), weight='light', present='ear', lead='ear',
                       pole_b=(0.25, -0.9, 0.4), max_wrist=45.0,
                       table_thumb=dict(abd=-15.0, add=24.0, open=(-55.0, 0.0)), lie_tilt=True,   # lie_tilt: on a table the wrist lifts so the cuff stays above it, fingertips staying on the phone   # v12.1: while it lies on a table the thumb is laid in towards the palm (lifted out, it went 5 cm into the desk)
                       fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0), abd=10.0, add=24.0, open_thumb=(-6.0, 0.0)), Index=REST(spread=-6.0), Middle=REST(), Ring=REST(spread=5.0), Pinky=REST(spread=10.0)))
# ---- phone, typing: both hands; the phone rests on the fingers, which cross behind it; both thumbs over the screen
_PT_Y = (math.sin(_deg(42.0)), math.cos(_deg(42.0)), 0.0); _PT_E = (math.cos(_deg(42.0)), -math.sin(_deg(42.0)), 0.0)
GRIPS['phone_type'] = G(_PT_Y, _tilted(8.0, _PT_E), p=(-3.75, -6.2, 0.4), q=(-0.9, 0.3, 1.6), seat=True, weight='light', present='type', both=True,
                        carry=(0.0, -0.20, 0.27),
                        fingers=dict(Thumb=dict(mode='hover', hover=0.3, curl=(0.0, 6.0, 8.0), add=8.0), Index=REST(max=(60.0, 40.0, 25.0)), Middle=REST(max=(60.0, 40.0, 25.0)),
                                     Ring=REST(max=(60.0, 40.0, 25.0)), Pinky=REST(max=(60.0, 45.0, 30.0))))

# ---- mug: index and middle fingers through the handle, the thumb on top of it, the other two fingers curled under it
GRIPS['mug'] = G(_dir(a=1), _dir(n=-1), sym='z', p=lambda o: o.anchors0['bar'], q=(6.7, 0.0, 3.0), weight='light', present='upright', out=(-0.35, 0.0, -1.0),
                 fingers=dict(Index=W(spread=-7.0), Middle=W(spread=6.0), Ring=W(open=(74.0, 50.0, 30.0), nohit=(84.0, 84.0, 46.0)), Pinky=W(open=(76.0, 55.0, 30.0), nohit=(86.0, 84.0, 46.0)), Thumb=dict(mode='press', curl=(0.0, 10.0, 12.0), swing=14.0)),
                 # v12.1: the two fingers sit in the upper part of the handle, and near a table the wrist lifts 10 deg (pivot at the fingertips) so the little finger and the knuckles stay above the table
                 # up (held low and upright, the curled little finger went 2.3 cm into the desk under a cup standing on it)
                 lie_tilt=dict(axis=2, pv=0.85, pa=0.0, palm=False, fixed=10.0, near=5.0, sign=1.0))
# ---- glass or bottle: the whole hand round the body, the thumb opposite the fingers
GRIPS['glass'] = G(_dir(f=0.12, a=1), _dir(n=1), p=lambda o: (0.0, o.size[1] * 0.48, 0.0), q=lambda o: (2.5, -0.4, 1.4 + o.size[0] / 2.0), seat=True, weight='light',
                   present='upright', fingers=dict(Thumb=W(open=(0.0, 2.0, 2.0), swing=18.0)))
# ---- a handle (umbrella, ladle, magnifying glass, fan, stamp, hammer): a full fist round it, the thumb over the fingers.
#      hold option r = the handle's radius (cm), p = the point of the object the fist closes on
_FIST = dict(Index=W(nohit=(76.0, 84.0, 30.0)), Middle=W(nohit=(80.0, 80.0, 36.0)), Ring=W(nohit=(78.0, 76.0, 36.0)), Pinky=W(nohit=(70.0, 70.0, 34.0)), Thumb=dict(mode='over', on='Index'))
GRIPS['fist'] = G(_dir(f=0.20, a=1), _dir(n=1), p=(0.0, 0.0, 0.0), q=(2.1, 0.0, 2.5), seat=True, weight='light', present='upright', fingers=_FIST)
GRIPS['stamp'] = dict(GRIPS['fist'], p=lambda o: o.anchors0['handle'], q=(2.1, 0.3, 2.45), weight='medium')
# ---- bag or suitcase handle: fingers hooked through, thumb over the top, the arm straight at the side
GRIPS['handle'] = G(_dir(f=-1), _dir(n=1), p=lambda o: o.anchors0['handle'], q=(7.4, -0.7, 2.75), weight='heavy', present='hang',
                    fingers=dict(Ring=W(hover=0.16), Thumb=dict(mode='press', curl=(0.0, 14.0, 18.0), swing=22.0, add=10.0)))
# ---- trolley bar (the object leads): both hands overhand on the bar, shoulder-width, thumbs under
GRIPS['trolley'] = G(_dir(n=-1), _dir(f=-1), p=lambda o: o.anchors0['barL'], q=(3.4, 0.0, 3.0), both=True, weight='medium',
                     fingers=dict(Thumb=W(open=(0.0, 2.0, 2.0), swing=25.0)))
# ---- steering wheel (the object leads): hands at 9 and 3, fingers round the rim, thumbs resting up along it
GRIPS['wheel'] = G(_dir(a=1), _dir(f=-1), p=lambda o: o.anchors0['nine'], q=(3.3, 0.0, 2.95), both=True, weight='light',
                   fingers=dict(Thumb=REST(open=(0.0, 2.0, 2.0))))
# ---- remote: lying across the fingers, the fingertips up its far side, the thumb on the buttons
_RM_Y = _dir(f=math.sin(_deg(32.0)), a=math.cos(_deg(32.0))); _RM_E = _dir(f=math.cos(_deg(32.0)), a=-math.sin(_deg(32.0)))
GRIPS['remote'] = G(_RM_Y, _tilted(12.0, _RM_E), obj_top='z', obj_front='y', p=(-2.3, 0.0, -2.6), q=(3.6, 1.0, 2.2), seat=True, weight='light', present='point',
                    fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0))))
# ---- a sheet of paper (statement, page, letter): the thumb on the front, the fingers behind. Two hands near the top
#      corners (hold['both']) or one hand at the side (hold['R'], grip 'paper1')
_PP_Y = _dir(f=math.sin(_deg(20.0)), a=math.cos(_deg(20.0))); _PP_E = _dir(f=math.cos(_deg(20.0)), a=-math.sin(_deg(20.0)))
GRIPS['paper'] = G(_PP_Y, _tilted(20.0, _PP_E), p=lambda o: (-o.size[0] / 2.0 + 0.5, o.size[1] / 2.0 - min(8.0, o.size[1] * 0.32), 0.15), q=(4.6, 1.2, 2.3),
                   both=True, weight='light', present='front', carry=lambda o: (0.0, -0.10 - o.size[1] * 0.0018, 0.33),
                   fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0), swing=10.0), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
# v12.2: a sheet picked up off a table by its near corners - fingers on top, thumbs under the edge (the 'paper' hold
# turned to the other face); tipped up to read, the same hold becomes fingers in front, thumbs behind
_RY180 = np.diag([-1.0, 1.0, -1.0])
GRIPS['paper_lift'] = dict(GRIPS['paper'], R=np.asarray(GRIPS['paper']['R'], float) @ _RY180,
                           p=lambda o: (-o.size[0] / 2.0 + 0.5, o.size[1] / 2.0 - min(8.0, o.size[1] * 0.32), -0.15))
GRIPS['paper1'] = dict(GRIPS['paper'], both=False, present='face', p=lambda o: (-o.size[0] / 2.0 + 0.5, -o.size[1] * 0.12, 0.15))
# ---- plate, saucer, tray: the fingers spread under it, the thumb on the rim
GRIPS['plate'] = G(_dir(n=1), _dir(f=-1), p=(0.0, 0.0, 0.0), q=lambda o: (o.size[0] / 2.0 - 2.2, 0.4, 3.25), weight='medium', present='flat',
                   fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0)), Index=REST(min=-26.0), Middle=REST(), Ring=REST(), Pinky=REST()))   # the index flattens right back under the plate's weight
# ---- an open book: its spine along the fingers, the fingers spread under it, the thumb over the bottom edge on the pages
GRIPS['book_open'] = G(_dir(n=1), _dir(f=-1), p=lambda o: (0.0, 0.0, -o.size[2] / 2.0), q=(1.9, 0.6, 2.7), weight='medium', present='read',
                       fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0)), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
# ---- box or carton (the object leads): both hands under its bottom side edges (palms up, fingers pointing forwards and
#      in), thumbs up its sides, close to the chest. weight='heavy' carries it lower and closer
# v12.2: carried 25 cm (not 9) in front of the chest point - it was sinking 13 cm into the belly - and the hands right
# at the bottom edges (inset 0.2) so the wrists stay outside the box
GRIPS['box'] = G(_dir(n=1), _dir(f=-0.85, a=-0.5), p=lambda o: (-o.size[0] / 2.0 + 0.2, 0.0, -1.0), q=(1.0, 0.0, PALM_T + 0.25), both=True, weight='medium', present='flat',
                 carry=lambda o: (0.0, -(o.size[1] * 0.42 + 14.0) / 100.0, (o.size[2] / 2.0 + 25.0) / 100.0),
                 fingers=dict(Thumb=REST(open=(0.0, 2.0, 2.0)), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
# ---- card, banknote, key, coin, sticker: pinched between the thumb's pad and the side of the curled index finger
GRIPS['pinch'] = G(_dir(f=-math.sin(_deg(38.0)), n=math.cos(_deg(38.0))), _dir(a=1), p=lambda o: (o.size[0] / 2.0 - 1.3, 0.0, 0.0), q=(7.05, 3.9, 4.85), weight='light',
                   present='side', snap=('Index', (0.0, -1.0, 0.0)),
                   fingers=dict(Index=FIX(35.0, 50.0, 30.0), Middle=FIX(58.0, 72.0, 44.0), Ring=FIX(64.0, 76.0, 46.0), Pinky=FIX(68.0, 78.0, 46.0),
                                Thumb=dict(mode='press', by='add', curl=(0.0, 10.0, 14.0), abd=-24.0, swing=8.0)))
_RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# v12.2: a pinch on a sheet's TOP edge (the side-edge pinch turned a quarter): tearing a printout off, picking a sheet up by its end
GRIPS['pinch_top'] = dict(GRIPS['pinch'], R=np.asarray(GRIPS['pinch']['R'], float) @ _RZ90.T, p=lambda o: (0.0, o.size[1] / 2.0 - 1.3, 0.0))
GRIPS['pinch_top2'] = dict(GRIPS['pinch'], R=np.asarray(GRIPS['pinch']['R'], float) @ _RZ90, p=lambda o: (0.0, o.size[1] / 2.0 - 1.3, 0.0))
GRIPS['key'] = dict(GRIPS['pinch'], p=(-0.2, 0.0, 0.0))
# ---- v12.2 ("500 Friends"): grips for the new props
# a full fist round any prop's 'handle' anchor (magnifying glass, hand fan, ladle, torch, umbrella, trophy stem, a
# giant pen's barrel via hold p=...). The handle runs along the hand's a axis (across the fist).
GRIPS['handle_fist'] = dict(GRIPS['fist'], p=lambda o: o.anchors0.get('handle', (0.0, 0.0, 0.0)), weight='light')
GRIPS['handle_fist_med'] = dict(GRIPS['handle_fist'], weight='medium')
# a bowl in the palm: the fingers spread under its foot, the thumb on the rim (like a plate, a deeper rim)
GRIPS['bowl'] = dict(GRIPS['plate'], q=lambda o: (o.size[0] / 2.0 - 3.6, 0.4, 3.25), weight='light')
# under a heavy round base (trophy, vase): palm up, the base's centre a little towards the fingers so the whole hand is
# under it, fingertips just past the far edge; usually the second hand (hold L=dict(on='R', grip='under'))
# The base's centre sits towards the little finger (q a = -5) so the thumb clears the base and presses on its rim.
GRIPS['under'] = dict(GRIPS['plate'], p=lambda o: o.anchors0.get('base_under', o.anchors0.get('under', (0.0, 0.0, 0.0))), q=(3.0, -5.0, PALM_T + 0.15),
                      fingers=dict(Thumb=dict(mode='press', curl=(0.0, 8.0, 10.0)), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
# a wide flat bottom (a pot) on one palm: its centre out over the fingers (so its edge clears the wrist), the thumb laid
# flat out to the side under it
GRIPS['under_wide'] = dict(GRIPS['under'], q=(8.5, 0.0, PALM_T + 0.95),
                           fingers=dict(Thumb=dict(mode='fixed', fixed=(-10.0, -5.0, 0.0), abd=-40.0), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
def _turned(gr, deg):
    """the same grip with the object turned about its own up axis (y) - for round things (a trophy) whose front should
    face the camera while the hand keeps a natural wrist"""
    c_, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return dict(gr, R=np.asarray(gr['R'], float) @ np.array([[c_, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c_]]))
# trophy (e4-08): the right fist round the stem, the left hand under the base (hold R=dict(obj=trophy, grip='trophy_stem',
# at=(pos, rot)), L=dict(on='R', grip='trophy_base')). Turned so the trophy's front (and its handles left and right)
# faces the way the holder faces, with both wrists natural (found by search: 21-35 deg, no penetration)
GRIPS['trophy_stem'] = _turned(GRIPS['handle_fist_med'], 240.0)
GRIPS['trophy_base'] = _turned(GRIPS['under'], 160.0)
# a saucer held by one fingertip on its rim (the bill slides on it): the index pad presses down, the others relaxed
GRIPS['fingertip'] = G(_dir(n=1), _dir(f=-1), p=lambda o: o.anchors0['rim'], q=(9.0, 0.6, 0.9), weight='light', present='flat',
                       fingers=dict(Index=FIX(8.0, 10.0, 6.0), Middle=FIX(40.0, 55.0, 35.0), Ring=FIX(55.0, 70.0, 40.0), Pinky=FIX(60.0, 72.0, 40.0),
                                    Thumb=FIX(10.0, 20.0, 20.0)))
# something round held in both hands (piggy bank, hourglass frame, football): the palms on its two ends, the fingers
# pointing forwards round it, the thumbs on top; its front (a label) shown away from the holder. The object leads;
# hold p = the point on its +x end under the right palm (cm, local; the left hand takes the mirror point)
GRIPS['sides_both'] = G(_dir(a=1), _dir(f=1), p=lambda o: o.anchors0.get('side_r', (o.size[0] / 2.0 - 0.2, o.size[1] * 0.5, 0.0)), q=(5.0, 0.0, PALM_T + 0.3), both=True, weight='light', present='show',
                        carry=lambda o: (0.0, -(o.size[1] * 0.5 + 18.0) / 100.0, (o.size[2] / 2.0 + 22.0) / 100.0),
                        fingers=dict(Thumb=REST(open=(0.0, 2.0, 2.0)), Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST()))
# an hourglass (or any frame of posts) in both hands: each palm against the front post on its side (the back post
# behind the wrist), the fingers wrapped round it, the thumb along the frame. Uses its post_rf anchor (right front post)
GRIPS['frame_both'] = dict(GRIPS['sides_both'], p=lambda o: o.anchors0['post_rf'], q=(9.0, 0.0, PALM_T + 0.85), weight='medium',
                           fingers=dict(Thumb=dict(mode='hover', hover=0.15, curl=(0.0, 4.0, 6.0)), Index=W(max=(75.0, 55.0, 25.0)), Middle=W(max=(75.0, 55.0, 25.0)), Ring=W(max=(75.0, 55.0, 25.0)), Pinky=W(max=(75.0, 55.0, 25.0))))
# a fridge carried by two people: each person's hands under its bottom corners (the box grip, very heavy)
GRIPS['fridge'] = dict(GRIPS['box'], weight='heavy', p=lambda o: (-o.size[0] / 2.0 + 0.8, 0.0, -o.size[2] / 2.0 + 6.0))
# ---- covered pot by its two side loops (e6-16/17/21): each hand under its own loop, palm up, the fingers curled up
#      round it through the gap by the pot, the thumb over the top; the pot at the waist. Uses anchor 'handle_l' (the
#      right hand's loop: the pot's -x side, which is on the holder's right when its front faces them)
_PH = G(_dir(n=1), _dir(a=-1, f=-0.9), p=lambda o: o.anchors0['handle_l'], q=(3.0, 0.0, 2.5))
GRIPS['pot_handles'] = dict(GRIPS['fist'], R=_PH['R'], B=_PH['B'], p=_PH['p'], q=_PH['q'], both=True, present='flat', weight='medium', sym='x',
                            carry=lambda o: (0.0, -0.25, 0.30))
# ---- covered pot carried on both palms (case-05): the box grip under its bottom edge (its round body, not the loops)
GRIPS['pot_under'] = dict(GRIPS['box'], p=lambda o: (-(o.size[2] / 2.0 - 1.6), 0.0, 0.0), weight='medium',
                          carry=lambda o: (0.0, -0.30, (o.size[2] / 2.0 + 9.0) / 100.0))
# ---- a fist round a handle that runs along the object's x axis (flowers' gathered stems, a walking stick's crook, a
#      giant pen's barrel). zsign -1: the object's -x end is on the thumb side (heads of the bunch up, the stick's shaft
#      on the index side, a pen's nib down below the little finger). q for a thick barrel: PALM_T + its radius.
def _fist_x(zsign=-1, roll=0.0, **kw):
    c, s = math.cos(math.radians(90.0 * zsign)), math.sin(math.radians(90.0 * zsign))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    M = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    d = dict(GRIPS['fist'], R=np.asarray(GRIPS['fist']['R'], float) @ np.linalg.inv(M)); d.update(kw); return d
GRIPS['bouquet'] = _fist_x(-1, 135.0, p=lambda o: o.anchors0['handle'])                                    # e3-09: stems in a loose fist, heads up
GRIPS['crook'] = _fist_x(-1, 0.0, p=lambda o: o.anchors0['handle'], weight='medium')                         # e4-05: a fist round the stick's crook
# e3-01 / p-10: the giant pen in both fists, the right one above at grip0, the left below at grip1 (hold R=dict(obj,
# grip='barrel_R', at=pose), L=dict(on='R', grip='barrel_L')); the pen nib-down, tilted (searched: both wrists ~57 deg)
GRIPS['barrel_R'] = _fist_x(-1, 0.0, p=lambda o: o.anchors0['grip0'], q=(2.8, 0.0, PALM_T + 3.05))
GRIPS['barrel_L'] = _fist_x(-1, 0.0, p=lambda o: o.anchors0['grip1'], q=(2.8, 0.0, PALM_T + 3.05), sym='y')
# ---- computer mouse (e6-20): the palm over its hump, the fingers lying on the buttons, the thumb by its side.
#      The mouse points +z (its buttons), lies on y = 0; the hand comes onto it where it rests on the desk.
_MS = G(_dir(n=-1), _dir(f=1), obj_front='z', p=lambda o: o.anchors0['top'], q=(3.0, 0.0, PALM_T + 0.75))
GRIPS['mouse'] = dict(_MS, weight='light', present='flat', seat=False,
                      fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=dict(mode='hover', hover=0.2, curl=(0.0, 6.0, 8.0))))
# ---- something small lying on the open palm (a coin, a stack of stickers, a saucer): palm up, the fingers straight
#      and together under it, the thumb relaxed at the side. cup=True curls the fingers a little round it (a cupped hand)
GRIPS['palm_up'] = G(_dir(n=1), _dir(f=-1), p=(0.0, 0.0, 0.0), q=(1.5, 0.0, PALM_T + 0.05), weight='light', present='flat', seat=True,
                     fingers=dict(Index=FIX(6.0, 8.0, 4.0), Middle=FIX(7.0, 9.0, 5.0), Ring=FIX(8.0, 10.0, 6.0), Pinky=FIX(9.0, 11.0, 7.0),
                                  Thumb=dict(mode='fixed', fixed=(0.0, 5.0, 5.0), abd=-15.0)))
GRIPS['palm_cup'] = dict(GRIPS['palm_up'], q=(0.5, 0.0, PALM_T + 0.25),
                         fingers=dict(Index=FIX(18.0, 22.0, 12.0), Middle=FIX(20.0, 24.0, 14.0), Ring=FIX(22.0, 26.0, 15.0), Pinky=FIX(24.0, 28.0, 16.0),
                                      Thumb=dict(mode='fixed', fixed=(10.0, 12.0, 10.0), abd=-5.0)))
# ---- a hand resting flat on top of something (a notepad on the knee, the statement on the counter, a tub's lid):
#      palm down on its 'top'/'page' anchor, the fingers lying on it
#      (a flat palm touches with its two pads - the ball of the thumb and the heel - the hollow in the middle 0.7 cm up)
_FLAT_TH = dict(mode='fixed', fixed=(-10.0, -5.0, 0.0), abd=-40.0)
GRIPS['palm_on'] = G(_dir(n=-1), _dir(f=1), p=lambda o: o.anchors0.get('page', o.anchors0.get('top', (0.0, o.size[1], 0.0))), q=(1.0, 0.0, PALM_T + 0.9),
                     weight='light', present='flat', seat=False,
                     fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=_FLAT_TH))
# ---- a phone held flat on the fingers (e2-11 over the plate, e5-17 in front of the mouth): screen up, the fingers
#      under it, the thumb on its side
# v12.2: the flat hand turned half round on the thing (fingers pointing the other way along it): pushing a sheet away
GRIPS['palm_on2'] = dict(GRIPS['palm_on'], R=np.asarray(GRIPS['palm_on']['R'], float) @ np.diag([-1.0, -1.0, 1.0]))
GRIPS['phone_flat'] = G(_dir(f=1), _dir(n=1), p=(0.0, -1.5, 0.4), q=(3.2, 0.0, PALM_T + 0.9), weight='light', present='point', seat=False,
                        fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=_FLAT_TH))
# ---- a big board held by its two side edges (e3-11 the giant cheque): each hand round its own edge, the fingers
#      behind, the thumb on the front face; arms well apart. p = the middle of its -x edge (the right hand's, the board's
#      face to the holder); searched for the arms not crossing and both wrists ~32 deg
_CQ = G(_dir(a=1, f=0.4), _dir(n=-1, f=-0.3), p=lambda o: (-(o.size[0] / 2.0 - 2.5), 0.0, o.prims[0][1][2] if o.prims else 0.0), q=(4.0, 0.0, PALM_T + 1.0))
GRIPS['board_sides'] = dict(GRIPS['paper'], R=_CQ['R'], B=_CQ['B'], p=_CQ['p'], q=_CQ['q'], present='front', carry=lambda o: (0.0, -0.10, 0.28),
                            fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=dict(mode='hover', hover=0.1, curl=(0.0, 6.0, 8.0))))
# ---- a small note held up at both ends (e5-19): the paper grip at the middles of its two short edges
#      (a pinch at each end, thumb in front, the other fingers curled out of the way, its face to the reader; the pinch
#      grip turned half round so each hand holds its own end - the hands stay outside the note)
_RZ180 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
GRIPS['note_ends'] = dict(GRIPS['pinch'], R=np.asarray(GRIPS['pinch']['R'], float) @ _RZ180, both=True, p=lambda o: (-(o.size[0] / 2.0 - 1.3), 0.0, 0.15),
                          present='front', carry=lambda o: (0.0, 0.15, 0.30))
# ---- a wide tub carried against the side (e2-13/14 popcorn): the palm flat on its wall near the top, the fingers
#      spread round it, the thumb up over the rim. Uses the object's 'rim' anchor height and its wall's radius there.
def _tub_q(o):
    y = o.anchors0.get('rim', (0.0, o.size[1] * 0.7, 0.0))[1]; pr = [p_ for p_ in o.prims if p_[0] == 'cyl' and p_[1][1] <= y <= p_[2][1]]
    rad = pr[0][3] if pr else o.size[0] / 2.0
    return (2.5, -0.4, PALM_T + rad + 0.6)
GRIPS['tub_side'] = dict(GRIPS['glass'], p=lambda o: (0.0, o.anchors0.get('rim', (0.0, o.size[1] * 0.7, 0.0))[1], 0.0), q=_tub_q, seat=False,
                         fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=dict(mode='hover', hover=0.2, curl=(0.0, 10.0, 12.0), abd=-20.0)))
# ---- an open wallet in both hands (e6-12): each hand at the outer edge of its leaf, the thumb pressing inside, the
#      fingers behind; its inside to the holder. Uses the wallet's in_l anchor pushed out to the leaf's edge.
_WY = _dir(f=math.sin(_deg(20.0)), a=math.cos(_deg(20.0))); _WE = _dir(f=math.cos(_deg(20.0)), a=-math.sin(_deg(20.0)))
_WL = G(_WY, _tilted(25.0, _WE), p=lambda o: tuple(np.asarray(o.anchors0['in_l']) * np.array([1.6, 1.0, 1.0])), q=(1.0, 1.2, 2.6))   # hands at the outer edges: the fingers stop short of the spine
GRIPS['wallet_open'] = dict(GRIPS['paper'], R=_WL['R'], B=_WL['B'], p=_WL['p'], q=_WL['q'], present='front', carry=lambda o: (0.0, -0.10, 0.32),
                            fingers=dict(Index=REST(), Middle=REST(), Ring=REST(), Pinky=REST(), Thumb=dict(mode='press', curl=(0.0, 6.0, 8.0))))
# ---- pen: the tripod - pinched between the pads of the thumb and index finger near the tip, resting on the side of
#      the middle finger, its top leaning back on the base of the index finger
_PEN_A = np.array([6.3, 3.2, 9.0]); _PEN_B = np.array([3.0, 4.2, 2.4])
GRIPS['pen'] = G(_PEN_B - _PEN_A, _dir(a=1), p=lambda o: o.anchors0['grip'], q=_PEN_A, weight='light',
                 fingers=dict(Index=W(open=(26.0, 20.0, -6.0), max=(42.0, 40.0, 14.0)), Middle=W(open=(30.0, 22.0, -4.0), max=(48.0, 44.0, 16.0)),
                              Ring=FIX(52.0, 66.0, 40.0), Pinky=FIX(56.0, 70.0, 42.0), Thumb=W(open=(0.0, 2.0, 2.0), auto_abd=False)))

# a spoon / brush: the tripod grip on its 'handle'. The spoon lies along its +x (bowl at x = 0) with the bowl opening +y,
# so its x takes the pen's length and its +y faces the thumb side (the bowl up, ready to scoop)
_SP = G(_PEN_B - _PEN_A, _dir(a=1), p=lambda o: o.anchors0['handle'], q=_PEN_A, obj_top='x', obj_front='y')
GRIPS['spoon'] = dict(GRIPS['pen'], R=_SP['R'], B=_SP['B'], p=_SP['p'], sym='z')

def grip_offset(gr, obj, sc, h=None):
    """the object's rotation Rg (object axes in f, a, n) and where its origin sits (in f, a, n; model cm)"""
    Rg = np.asarray(gr['R'], float)
    p = gr['p'](obj) if callable(gr['p']) else gr['p']
    if h is not None and h.get('p') is not None: p = h['p']
    q = np.asarray(gr['q'](obj) if callable(gr['q']) else gr['q'], float)
    return Rg, q - Rg @ (np.asarray(p, float) / sc)
def _D(gr, side):
    if side == 'Right': return np.eye(3)
    d = np.ones(3); d['xyz'.index(gr.get('sym', 'x'))] = -1.0; return np.diag(d)
def _support(obj, pose_w, ctx):
    """v12.1: the table under a thing lying at pose_w (world (pos, R)): its top's centre (model space) and the world axes"""
    Vr = np.asarray(obj.at(*pose_w).mesh[0], float); low = float(Vr[:, 1].min()); cxz = Vr[:, [0, 2]].mean(0)
    return ctx['toM'](np.array([cxz[0], low - 4.0, cxz[1]])), ctx['rotM'](np.eye(3))

def _slab(sup, Ro, po, sc, half=60.0):
    """that table top as a solid in the thing's own frame (Ro, po): 1.2 m wide (half = half its width in cm), 8 cm thick,
    its top where the thing lies"""
    cm_, Rw_ = sup
    return ('rbox', (cm_ - po) @ Ro * (100.0 * sc), np.array([half, 4.0, half]), 0.3, Ro.T @ Rw_)

def _tilt(C, Hs, L, th, up, pv=0.85, axis=1, pa=0.0, ret_sign=False):
    """the hand turned th degrees about its own across-the-palm axis, pivoting at pv hand-lengths ahead of the palm's middle
    (0.85: at the fingertips, which stay where they are), the way that lifts the wrist"""
    ax = Hs[:, axis]; P = C + Hs[:, 0] * pv * L + Hs[:, 1] * pa
    s = _tilt_sign(C, Hs, L, ax, P, up, axis)
    if abs(th) < 1e-6: return (C, Hs, s) if ret_sign else (C, Hs)
    R = _aa(ax, math.radians(th * s))
    return (P + R @ (C - P), R @ Hs, s) if ret_sign else (P + R @ (C - P), R @ Hs)

def _tilt_sign(C, Hs, L, ax, P, up, axis):
    """which way lifts: the wrist (a palm lying flat), or - rolling about the fingers' line (axis 0) - the lower edge of
    the palm (an upright palm: its little-finger side comes up)"""
    if axis == 0:
        e1, e2 = C + Hs[:, 1] * 0.25 * L, C - Hs[:, 1] * 0.25 * L; Q = e1 if float(e1 @ up) < float(e2 @ up) else e2
    else: Q = C - Hs[:, 0] * 0.55 * L
    return 1.0 if float((_aa(ax, math.radians(1.0)) @ (Q - P) - (Q - P)) @ up) > 0 else -1.0

def _tilt2(C, Hs, L, th, up, o, sc, k=1.0):
    """the grip's table pose: its turn (o['axis']) by th, then - if o['lift'] - a small wrist lift about the palm's normal,
    pivoting at the fingertips, by o['lift'] * k. Returns the hand and the two signs (for _untilt2)."""
    C1, H1, s1 = _tilt(C, Hs, L, th, up, o['pv'], o['axis'], o['pa'] * 0.01 / sc, ret_sign=True)
    lf = float(o.get('lift') or 0.0) * k
    C2, H2, s2 = _tilt(C1, H1, L, lf, up, 0.85, 2, 0.0, ret_sign=True)
    return C2, H2, (s1, s2, lf)

def _untilt2(C, Hs, L, th, up, o, sc, sg):
    s1, s2, lf = sg
    C1, H1 = _untilt(C, Hs, L, lf, up, 0.85, 2, 0.0, s=s2)
    return _untilt(C1, H1, L, th, up, o['pv'], o['axis'], o['pa'] * 0.01 / sc, s=s1)

def _lt(gr):
    """a grip's wrist-lift settings (lie_tilt=True or a dict): axis 1 = across the palm (a palm lying flat), 2 = out of the
    palm (a palm standing upright, as on a cup's handle); pv = the pivot, in hand lengths ahead of the palm's middle"""
    o = dict(pv=0.85, wrist=4.1, axis=1, palm=True, pa=0.0, edge=False, fixed=None, near=5.0, sign=1.0, lift=0.0)
    if isinstance(gr.get('lie_tilt'), dict): o.update(gr['lie_tilt'])
    return o

def _tilt_needed(C, Hs, L, sc, side, slab, to_obj, up, pv=0.85, wrist=4.1, axis=1, palm=True, pa=0.0, edge=False, fixed=None, near=5.0, sign=1.0, lift=0.0):
    """how far the hand must tilt up at the wrist so the heel of the palm and the wrist stay above the table it reaches onto
    (a phone flat on a desk: held along the hand, the heel would go 3 cm into the desk)"""
    cm = 0.01 * sc
    if fixed is not None:
        # a set turn (e.g. a cup's handle near the table: the hand rolls over a little, its little-finger side up), eased in
        # as the hand comes within `near` cm of the table - so it turns gradually while the thing is set down
        f, a = Hs[:, 0], Hs[:, 1]
        pts = np.array([C - f * 0.55 * L] + [C + f * df_ * L + a * sa_ * 4.9 * cm for sa_ in (1.0, -1.0) for df_ in (-0.3, 0.0, 0.2)])
        d = float(sdf([slab], to_obj(pts)).min())
        return float(fixed) * float(np.clip(1.0 - d / near, 0.0, 1.0)) * sign
    for th in range(0, 50, 1):
        Ct, Ht = _tilt(C, Hs, L, float(th), up, pv, axis, pa * 0.01 / sc); f, a, n = Ht[:, 0], Ht[:, 1], Ht[:, 2]
        pal = palm_points(Ct, Ht, L, sc, side)
        heel = np.array([Ct - f * 0.42 * L + n * PALM_T * cm, Ct - f * 0.30 * L + a * 2.8 * cm + n * PALM_T * cm, Ct - f * 0.30 * L - a * 2.8 * cm + n * PALM_T * cm, Ct - f * 0.15 * L + a * 3.2 * cm + n * PALM_T * cm]
                        + [Ct + f * df_ * cm + a * sa_ * da_ * cm + n * dn_ * cm for sa_ in (1.0, -1.0) for (df_, da_, dn_) in ((-2.6, 2.8, 2.7), (-0.8, 4.0, 3.2), (1.0, 5.0, 3.4))])   # the thumb's root and its first bone (either side: left hands are mirrored)
        wr = np.array([Ct - f * 0.55 * L])
        if edge:                                          # an upright palm: both long edges of the hand (index and little-finger side, knuckles to heel) stay above the table
            ed = np.array([Ct + f * df_ * L + a * sa_ * 4.9 * cm for sa_ in (1.0, -1.0) for df_ in (-0.3, 0.0, 0.2)])
            if float(sdf([slab], to_obj(ed)).min()) < 1.4: continue
        if (not palm or float(sdf([slab], to_obj(np.vstack([pal, heel]))).min()) >= 0.2) and float(sdf([slab], to_obj(wr)).min()) >= wrist: return float(th)   # wrist: the joint's height the cuff needs
    return 48.0

def _untilt(C, Hs, L, th, up, pv=0.85, axis=1, pa=0.0, s=None):
    """the exact inverse of _tilt (same pivot and axis; pass the sign _tilt used when it cannot be re-derived)"""
    if abs(th) < 1e-6: return C, Hs
    ax = Hs[:, axis]; P = C + Hs[:, 0] * pv * L + Hs[:, 1] * pa
    if s is None: s = _tilt_sign(C, Hs, L, ax, P, up, axis)
    R = _aa(ax, math.radians(-th * s))
    return P + R @ (C - P), R @ Hs

def obj_from_hand(C, Hs, Rg, og, D):
    """object pose (R, origin; model space) for a hand frame"""
    return Hs @ Rg @ D, C + Hs @ og * 0.01
def hand_from_obj(Ro, po, Rg, og, D):
    Hs = Ro @ D @ Rg.T
    return po - Hs @ og * 0.01, Hs

# ------------------------------------------------------------------ how a grip presents the object
def present(kind, ctx, side, C, opts, B=None):
    """the object's natural rotation (model space) for a grip, or None to leave the hand as it is. Written for the
    object's top (+y) and front (-z); B turns that into the object's own axes."""
    up, fw, lt, hd = ctx['up'], ctx['fw'], ctx['lt'], ctx['head']
    out = lt if side == 'Left' else -lt
    R = None
    if opts.get('look') is not None:                       # its front faces a given direction (e.g. the camera)
        d = _unit(ctx['dirM'](opts['look'])); R = frame(z=-d, y=up)
    elif kind == 'face':                                   # screen to the holder's eyes, top up and away
        d = _unit(hd + up * 0.03 + fw * 0.06 - C); R = frame(z=-d, y=up)
    elif kind == 'ear':                                    # along the cheek: top at the ear, bottom towards the mouth
        d = _unit(-out + fw * 0.10); y = _unit(up * 0.92 - fw * 0.34 + out * 0.10); R = frame(z=-d, y=y)
    elif kind == 'type':
        d = _unit(hd + up * 0.02 - C); R = frame(z=-d, y=up)
    elif kind == 'upright':                                # stands upright; its +x (a handle) towards the hand's own side
        R = frame(y=up, x=out + fw * opts.get('yaw', 0.35))
    elif kind == 'flat':                                   # lies flat (a plate, a tray, an open book): its top is up
        R = frame(y=up, z=fw)
    elif kind == 'front':                                  # a sheet held up in front: its front to the holder
        R = frame(z=_unit(fw - up * opts.get('lean', 0.25)), y=up)
    elif kind == 'show':                                   # held up for others to see: its front away from the holder
        R = frame(z=-fw, y=up)
    elif kind == 'point':                                  # its top end points forwards, its front (buttons) up
        R = frame(y=_unit(fw + up * 0.25), z=-up)
    elif kind == 'hang':                                   # hangs from the hand: top up, its length front to back
        R = frame(y=up, x=fw)
    elif kind == 'side':                                   # a flat thing pinched and held out: its face to the side, top up
        R = frame(y=up, z=out)
    if R is None: return None
    return R if B is None else R @ np.asarray(B, float).T

# ------------------------------------------------------------------ weight
WEIGHT = dict(light=dict(carry=(0.0, 0.0, 0.0), slow=1.0), medium=dict(carry=(0.0, -0.05, -0.04), slow=1.25),
              heavy=dict(carry=(0.0, -0.14, -0.10), slow=1.7), vheavy=dict(carry=(0.0, -0.20, -0.12), slow=2.2))
def weight_of(h):
    """how the weight of what is held changes the movement: slow = how many times longer an arm movement takes"""
    w = h.get('weight') or GRIPS[h['grip']].get('weight', 'light')
    return dict(WEIGHT[w], name=w)

# ------------------------------------------------------------------ putting a hold on a person (called by actor2.man)
def _seat(prims, to_obj, C, Hs, L, sc, side):
    """how far (cm) the object must move along the palm's normal so it rests ON the palm's skin (+ = away)"""
    d = sdf(prims, to_obj(palm_points(C, Hs, L, sc, side)))
    return max(0.0, -float(d.min()))

def apply_hold(model, Ml, key, h, ctx, held, stats, arm_ik, axes, pre=''):
    """key: 'R', 'L' or 'both'. Fills held[key] = (obj, Ro, po) in model space and appends GRIP statistics."""
    sides = ['Right', 'Left'] if key == 'both' else ['Right' if key == 'R' else 'Left']
    gr = GRIPS[h['grip']]; sc = ctx['sc']; cm = 0.01
    obj = h.get('obj')
    lead = None
    if h.get('on') is not None:                            # the other hand already holds it: this hand comes to it
        obj, Ro_l, po_l = held[h['on']]; lead = (Ro_l, po_l)
    Rg, og = grip_offset(gr, obj, sc, h)
    if h.get('grip_from') is not None and float(h.get('regrip', 1.0)) < 1.0:
        # v12.2: changing grip on the move (e.g. reading grip -> phone at the ear): the hand's hold on the thing eases from
        # the old grip to the new one by 'regrip' 0..1, so the hand never snaps round it
        Rg0, og0 = grip_offset(GRIPS[h['grip_from']], obj, sc, h); w_rg = float(np.clip(h['regrip'], 0.0, 1.0))
        Rg = rot_blend(Rg0, Rg, w_rg); og = og0 + (og - og0) * w_rg
    prims = obj.prims; B = gr.get('B')
    closed = float(h.get('closed', 1.0)); reach = float(h.get('reach', 0.0 if h.get('at') is None and h.get('on') is None else 1.0))
    pw = float(h.get('present', 1.0)); pk = h.get('show', gr.get('present'))
    if h.get('at') is not None: lead = (ctx['rotM'](h['at'][1]), ctx['toM'](h['at'][0]))
    rest = (ctx['rotM'](h['rest'][1]), ctx['toM'](h['rest'][0])) if h.get('rest') is not None else None
    attached = bool(h.get('attached', closed >= 0.999)) if rest is not None else True
    wt = weight_of(h); ear_lead = False
    if gr.get('lead') == 'ear' and lead is None and rest is None and pw > 0:
        # a phone at the ear: the phone's place comes from the head (its ear piece on the ear, its bottom towards the
        # corner of the mouth, angled a little off the cheek) and the hand comes to it
        sd = sides[0]; up, fw, lt, hd = ctx['up'], ctx['fw'], ctx['lt'], ctx['head']; out_ = lt if sd == 'Left' else -lt
        ear = hd - up * 0.015 + out_ * 0.095 - fw * 0.005
        yv = _unit(up * 0.80 - fw * 0.56 + out_ * 0.10); zv = _unit(out_ + fw * 0.30); Ro_e = frame(y=yv, z=zv)
        if B is not None: Ro_e = Ro_e @ np.asarray(B, float).T
        po_e = ear - Ro_e @ (np.asarray(obj.anchors0.get('ear', (0.0, 0.0, 0.0)), float) * cm / sc) + zv * 0.014
        lead = (Ro_e, po_e); reach = pw; ear_lead = True
        if h.get('follow') and h.get('frm') is not None:
            # v12.2: the phone moves on ONE path (from where it was to the ear, plus the swing 'offb' in body directions)
            # and the hand stays exactly on it all the way - no separate in-between for the hand, so nothing slips
            Rf_e, pf_e = ctx['rotM'](h['frm'][1]), ctx['toM'](h['frm'][0])
            po_f = pf_e + (po_e - pf_e) * pw
            if h.get('offb') is not None:
                ob_ = h['offb']; po_f = po_f + (out_ * ob_[0] + up * ob_[1] + fw * ob_[2]) * (cm / sc)
            lead = (rot_blend(Rf_e, Ro_e, pw), po_f); reach = 1.0
    if key == 'both' and lead is None and rest is None:    # two hands, no pose given: the grip's own carry pose in front of the body
        cp_ = h.get('carry', gr.get('carry', (0.0, -0.18, 0.30))); cp = np.asarray(cp_(obj) if callable(cp_) else cp_, float) + np.asarray(wt['carry'])   # right, up, forward of the chest (m)
        po = ctx['chest'] - ctx['lt'] * cp[0] + ctx['up'] * cp[1] + ctx['fw'] * cp[2]
        Ro = present(pk or 'front', ctx, 'Right', po, h, B)
        lead = (Ro, po); reach = 1.0
    out = None
    for side in sides:
        D = _D(gr, side)
        G = model.world(Ml); C, Hs, L = hand_frame(model, G, side, pre)
        to_obj_at = lambda Ro, po: (lambda P: (np.atleast_2d(P) - po) @ Ro * (100.0 * sc))
        if lead is not None or (rest is not None and not attached) or (rest is not None and reach > 0):
            # ---- the object leads (or rests): bring the hand to its grip on the object
            Ro_t, po_t = lead if lead is not None else rest
            C_t, Hs_t = hand_from_obj(Ro_t, po_t, Rg, og, D)
            if h.get('grip_from') is not None and GRIPS[h['grip_from']].get('seat') and float(h.get('regrip', 1.0)) < 1.0:
                # v12.2: the old grip sat the thing down into the palm; keep that (fading out) so the hand doesn't jump closer
                s_seat = _seat(prims, to_obj_at(Ro_t, po_t), C_t, Hs_t, L, sc, side)
                C_t = C_t - Hs_t[:, 2] * s_seat * (cm / sc) * (1.0 - float(np.clip(h['regrip'], 0.0, 1.0)))
            if h.get('off') is not None: C_t = C_t + ctx['dirM'](h['off']) * (cm / sc) * 1.0          # the hand's way in / out: above the thing first, ...
            if h.get('offb') is not None and not h.get('follow'):                                      # the same in the body's own directions: (out to that hand's side, up, forwards) cm
                ob_ = h['offb']; C_t = C_t + ((ctx['lt'] if side == 'Left' else -ctx['lt']) * ob_[0] + ctx['up'] * ob_[1] + ctx['fw'] * ob_[2]) * (cm / sc)
            if h.get('back'): C_t = C_t + Hs_t @ (np.asarray(_D(gr, side) @ np.asarray(gr.get('out', (-1.0, 0.0, 0.0)), float)) * (float(h['back']) * cm / sc))   # ... or drawn back the way the grip lets go (gr['out'], in f, a, n)
            tilt_ = 0.0; tilt_f = 0.0; tsg_ = 1.0
            if rest is not None and lead is None and gr.get('lie_tilt', False):
                # v12.1: reaching onto a thing that lies on a table, the hand tilts up at the wrist as much as it must so the
                # heel of the palm stays above the table (it stays tilted while the thing is still down; see the lift below)
                sup_ = _support(obj, h['rest'], ctx)
                to_ = _lt(gr)
                tilt_ = _tilt_needed(C_t, Hs_t, L, sc, side, _slab(sup_, rest[0], rest[1], sc), to_obj_at(rest[0], rest[1]), ctx['up'], **to_)
                kl_ = (tilt_ / (to_['fixed'] * to_['sign'])) if to_['fixed'] else 1.0         # the lift eases in with the turn
                C_t, Hs_t, tsg_ = _tilt2(C_t, Hs_t, L, tilt_, ctx['up'], to_, sc, kl_)
            if lead is None and attached and pw > 0 and pk:      # carried: on the way, show it the natural way
                Rw = present(pk, ctx, side, C, h, B)
                if Rw is not None: set_hand(model, Ml, side, best_hand(model, G, side, Rw, Rg @ D, Hs, float(h.get('wrist', gr.get('wrist', 34.0))), pre), pw * (1.0 - reach), pre, max_wrist=180.0)
            mw_ = float(h.get('max_wrist', gr.get('max_wrist', 78.0))); pole_ = h.get('pole', gr.get('pole'))
            if isinstance(pole_, dict): pole_ = pole_.get(side)                                       # measured per side (the figure is not perfectly mirror-symmetric)
            pb_ = h.get('pole_b', gr.get('pole_b'))                                                   # v12.1: the elbow's direction in the body's own directions (out to that hand's side, up, forwards)
            if pb_ is not None: pole_ = (ctx['lt'] if side == 'Left' else -ctx['lt']) * pb_[0] + ctx['up'] * pb_[1] + ctx['fw'] * pb_[2]
            head_ = pb_ is not None                                                                   # the grip set its elbow for a hand at the head: arm_ik keeps that elbow down in front
            def go(C_g, Hs_g, w_, joint=False):
                # the hand must arrive EXACTLY on its grip (within a fraction of a millimetre): solve the full reach, measure
                # where the palm really is (collar bone, spine help and wrist limits all move it a little), correct the
                # target and solve again; then do the real move with the corrected target
                wrist = C_g - Hs_g[:, 0] * (0.55 * L); nm_ = model.names; ih_ = nm_.index(pre + side + 'Hand'); if_ = nm_.index(pre + side + 'ForeArm')
                def ffr():                                     # a frame that follows the forearm's direction (no roll of its own)
                    G_ = model.world(Ml); fa_ = _unit(G_[ih_][:3, 3] - G_[if_][:3, 3]); ref_ = ctx['lt'] if abs(float(fa_ @ ctx['lt'])) < 0.93 else ctx['up']
                    return frame(z=fa_, x=ref_), hand_frame(model, G_, side, pre)[1]
                ia_ = nm_.index(pre + side + 'Arm')
                def arm_state():
                    G_ = model.world(Ml); S_, E_, H_ = G_[ia_][:3, 3].copy(), G_[if_][:3, 3].copy(), G_[ih_][:3, 3].copy()
                    dn_ = _unit(H_ - S_); pl_ = (E_ - S_) - dn_ * float((E_ - S_) @ dn_)
                    return S_, E_, H_, (_unit(pl_) if np.linalg.norm(pl_) > 1e-4 else None)
                F_a, Hs_a = ffr(); A_a = arm_state(); A_b = None
                Ml0_ = [np.array(m_, float).copy() for m_ in Ml]; corr = np.zeros(3); F_b = Hs_b = None
                lim_ = 3.0 / (100.0 * sc)
                for _it in range(5):
                    arm_ik(model, Ml, side, wrist + corr, 1.0, pole_, pre=pre, head=head_, short_bow=True, strict=head_ and _STRICT_EAR); F_b = ffr()[0]; A_b = arm_state(); set_hand(model, Ml, side, Hs_g, 1.0, pre, max_wrist=mw_)
                    C1_, Hs_b, _ = hand_frame(model, model.world(Ml), side, pre); err_ = C_g - C1_
                    Ml_b = [np.array(m_, float).copy() for m_ in Ml]
                    for i_, m_ in enumerate(Ml0_): Ml[i_] = m_.copy()
                    if float(np.linalg.norm(err_)) * 100.0 * sc < 0.02: break
                    if _it == 4: break
                    corr = corr + err_
                    # v12.1: the correction is capped at 3 cm. When the wrist limit or the arm's length stops the palm
                    # short, chasing the error moved the target further each round until the elbow flipped (the hand
                    # jumped 30 cm for one frame); capped, a hand that can't quite get there just stops short, smoothly
                    nc_ = float(np.linalg.norm(corr))
                    if nc_ > lim_: corr = corr * (lim_ / nc_)
                w_ = min(w_, 1.0)
                if joint and 0.0 < w_ < 0.999:
                    # from one grip pose to another (frm -> here): every joint of the arm turns steadily from its first angle
                    # to its last, the way a real arm swings - no elbow flips, no wrist snaps, both ends exact
                    for i_ in range(len(Ml)):
                        if np.abs(Ml_b[i_] - Ml0_[i_]).max() > 1e-9:
                            Mi_ = Ml0_[i_].copy(); Mi_[:3, :3] = rot_blend(Ml0_[i_][:3, :3], Ml_b[i_][:3, :3], w_); Mi_[:3, 3] = Ml0_[i_][:3, 3] + (Ml_b[i_][:3, 3] - Ml0_[i_][:3, 3]) * w_; Ml[i_] = Mi_
                    if h.get('clear'):                         # the elbow swings out a little in the middle of the move, clear of the body
                        cl_ = h['clear'] if isinstance(h['clear'], (tuple, list)) else (h['clear'], 0.0); pr_ = math.sin(math.pi * w_ ** 1.6)
                        if cl_[0]: _rotate_about(model, Ml, pre + side + 'Arm', ctx['fw'], math.radians(float(cl_[0])) * pr_ * (1.0 if side == 'Left' else -1.0))     # out to the side
                        if cl_[1]: _rotate_about(model, Ml, pre + side + 'Arm', ctx['lt'], -math.radians(float(cl_[1])) * pr_)                                       # forwards
                    return
                if 0.001 < w_ < 0.999 and A_a[3] is not None and A_b is not None and A_b[3] is not None:
                    # on the way the elbow swings steadily from where it was to where it will be (the solver alone would
                    # choose it afresh every frame and could flip it): each end's elbow direction is carried along to the
                    # present shoulder-hand line (the smallest turn), then the elbow goes from the one to the other round it.
                    # The solver still keeps the arm out of the body.
                    d_w = _unit((A_a[2] + (A_b[2] - A_a[2]) * w_) - (A_a[0] + (A_b[0] - A_a[0]) * w_)); da_ = _unit(A_a[2] - A_a[0]); db_ = _unit(A_b[2] - A_b[0])
                    pa_ = _align(da_, d_w) @ A_a[3]; pb_ = _align(db_, d_w) @ A_b[3]
                    pa_ = _unit(pa_ - d_w * float(pa_ @ d_w)); pb_ = _unit(pb_ - d_w * float(pb_ @ d_w))
                    th_ = math.atan2(float(np.cross(pa_, pb_) @ d_w), float(pa_ @ pb_))
                    pl_ = pa_ * math.cos(th_ * w_) + np.cross(d_w, pa_) * math.sin(th_ * w_)
                    arm_ik(model, Ml, side, wrist + corr, w_, pl_, pre=pre, strict=True, short_bow=True)
                else: arm_ik(model, Ml, side, wrist + corr, w_, pole_, pre=pre, head=head_, short_bow=True, strict=head_ and _STRICT_EAR)
                if w_ >= 0.999: set_hand(model, Ml, side, Hs_g, 1.0, pre, max_wrist=mw_)
                else:                                          # on the way the hand turns steadily from its first grip to its last, the shortest way
                    set_hand(model, Ml, side, rot_blend(Hs_a, Hs_b, w_), 1.0, pre, max_wrist=110.0)
            if h.get('frm') is not None and lead is not None and not h.get('follow'):      # (also at reach 1: the arm solve starts from the same pose either way, so the arm doesn't jump the moment the move ends)
                # the move starts from the hand's grip on the object at another pose (e.g. where it was picked up):
                # the hand travels and turns from that grip to this one, the shortest way
                C_f, Hs_f = hand_from_obj(ctx['rotM'](h['frm'][1]), ctx['toM'](h['frm'][0]), Rg, og, D)
                if gr.get('lie_tilt', False):                    # it was lying on a table: the hand starts tilted exactly as it was when it took it
                    Rf_, pf_ = ctx['rotM'](h['frm'][1]), ctx['toM'](h['frm'][0])
                    to_ = _lt(gr)
                    tilt_f = _tilt_needed(C_f, Hs_f, L, sc, side, _slab(_support(obj, h['frm'], ctx), Rf_, pf_, sc), to_obj_at(Rf_, pf_), ctx['up'], **to_)
                    kl_ = (tilt_f / (to_['fixed'] * to_['sign'])) if to_['fixed'] else 1.0
                    C_f, Hs_f, tsg_ = _tilt2(C_f, Hs_f, L, tilt_f, ctx['up'], to_, sc, kl_)
                go(C_f, Hs_f, 1.0)
            if reach > 0: go(C_t, Hs_t, reach, joint=h.get('frm') is not None and lead is not None)
            G = model.world(Ml); C, Hs, L = hand_frame(model, G, side, pre)
            if (lead is not None and not ear_lead) or not attached:
                Ro, po = Ro_t, po_t
                dpos = float(np.linalg.norm(C - C_t)) * 100.0 * sc; drot = float(np.linalg.norm(Hs - Hs_t)); drift = dpos + 4.0 * drot
                grasp = closed >= 0.999 and reach >= 0.999
            else:
                Cu_, Hu_ = C, Hs
                th_ = tilt_
                if h.get('frm') is not None and lead is not None and gr.get('lie_tilt', False):
                    # lifting it off the table: the tilt the hand needed to take it eases out over the first third of the move,
                    # the thing settling into the grip's own hold as it comes up (a real hand adjusts its grip like this)
                    u_ = min(max(reach / 0.35, 0.0), 1.0); th_ = tilt_f * (1.0 - u_ * u_ * (3.0 - 2.0 * u_))
                if abs(th_) > 1e-9 or (isinstance(tsg_, tuple) and abs(tsg_[2]) > 1e-9):
                    to_ = _lt(gr)
                    if isinstance(tsg_, tuple): fr_ = (th_ / tilt_f) if (h.get('frm') is not None and abs(tilt_f) > 1e-9) else 1.0; Cu_, Hu_ = _untilt2(C, Hs, L, th_, ctx['up'], to_, sc, (tsg_[0], tsg_[1], tsg_[2] * fr_))
                    else: Cu_, Hu_ = _untilt(C, Hs, L, th_, ctx['up'], to_['pv'], to_['axis'], to_['pa'] * 0.01 / sc, s=tsg_)
                Ro, po = obj_from_hand(Cu_, Hu_, Rg, og, D); drift = 0.0; grasp = True; dpos = drot = 0.0
            near = ((lead is None or ear_lead) and attached) or float(np.linalg.norm(C - C_t)) * 100.0 * sc < 2.5      # in the hand already, or the hand has arrived
        else:
            # ---- the hand leads: turn it to show the object the grip's natural way, the object rides in the hand
            if pw > 0 and pk:
                Rw = present(pk, ctx, side, C, h, B)
                if Rw is not None:
                    set_hand(model, Ml, side, best_hand(model, G, side, Rw, Rg @ D, Hs, float(h.get('wrist', gr.get('wrist', 34.0))), pre), pw, pre, max_wrist=180.0)
                    G = model.world(Ml); C, Hs, L = hand_frame(model, G, side, pre)
            Ro, po = obj_from_hand(C, Hs, Rg, og, D)
            if gr.get('seat'):
                po = po + Hs[:, 2] * _seat(prims, to_obj_at(Ro, po), C, Hs, L, sc, side) * cm / sc
            drift = 0.0; grasp = True; near = True; dpos = drot = 0.0
        if gr.get('snap') and lead is None and (rest is None or attached):
            fg_, dir_ = gr['snap']; sp0 = dict(gr.get('fingers') or {}); idx_ = _chain(model, side, pre)[fg_]
            fit_fingers(model, Ml, side, to_obj_at(Ro, po), prims, sc, {k_: v_ for k_, v_ in sp0.items() if k_ != 'Thumb'}, 1.0, pre, axes)
            Gq = model.world(Ml); Pq, Rq, _ = _samples(_fk(model, Gq, Ml, idx_), RAD[fg_], sc)
            for _ in range(4):
                gap_ = float((sdf(prims, to_obj_at(Ro, po)(Pq)) - Rq).min())
                if abs(gap_) < 0.01: break
                po = po + Hs @ np.asarray(dir_, float) * gap_ * cm / sc
        prims_h = prims
        sup_pose = h.get('rest') if h.get('rest') is not None else (None if (h.get('follow') or h.get('frm_air')) else h.get('frm'))   # v12.2: a 'follow' move starts in the hand, in the air - no table under it
        if sup_pose is not None:
            # v12.1: the table it rests on is solid too (Mussy's review: fingers and thumb curled 4 cm down into the desk
            # while the hand lay beside the phone and settled onto it). The table top is a slab under the thing's resting
            # place; fingers lie against it and never go through it, whether the thing is still down or just lifted.
            # The real table's size isn't known here: while the hand is at the thing the slab is wide (the fingers must
            # never go through it); once the hand has let go and left, only the part right around the thing counts, so a
            # hand coming back to the lap past the table's edge isn't reported as going through a table that isn't there.
            C_at_ = hand_from_obj(Ro, po, Rg, og, D)[0]; at_ = float(np.linalg.norm(C - C_at_)) * 100.0 * sc < 15.0
            prims_h = list(prims) + [_slab(_support(obj, sup_pose, ctx), Ro, po, sc, 60.0 if at_ else 15.0)]
        fspec = gr.get('fingers')
        if h.get('fingers'):                                   # v12.2: a hold can change single fingers for this frame (a thumb flicking a list)
            fspec = dict(fspec or {}); fspec.update({k_: dict(v_) for k_, v_ in h['fingers'].items()})
        tt_ = gr.get('table_thumb')
        if tt_ is not None and sup_pose is not None and fspec and fspec.get('Thumb'):
            # v12.1: on the table the thumb lies in towards the palm (a hand flat on a desk), and pressing the thing's edge it
            # stays above the table; as the thing is lifted it eases into the grip's own thumb
            if h.get('rest') is not None: wt_ = 1.0
            else:
                u_ = min(max(reach / 0.35, 0.0), 1.0); wt_ = 1.0 - u_ * u_ * (3.0 - 2.0 * u_)
            if wt_ > 0:
                th0_ = dict(fspec['Thumb']); ot0_ = th0_.get('open_thumb', (float(th0_.get('abd', 0.0)), float(th0_.get('add', 0.0))))
                th0_['abd'] = float(tt_['abd']) * wt_ + float(th0_.get('abd', 0.0)) * (1 - wt_)
                th0_['add'] = float(tt_['add']) * wt_ + float(th0_.get('add', 0.0)) * (1 - wt_)
                th0_['open_thumb'] = (float(tt_['open'][0]) * wt_ + float(ot0_[0]) * (1 - wt_), float(tt_['open'][1]) * wt_ + float(ot0_[1]) * (1 - wt_))
                fspec = dict(fspec); fspec['Thumb'] = th0_
        if not near and float(h.get('back') or 0.0) > 0.0 and not attached:
            # v12.1: a hand that has let go and is leaving relaxes: the fingers ease from the grip's curl (the mug's ring and
            # little fingers are curled 75 deg to go under the handle) to a loose, natural curl - not a fist floating away
            rl_ = min(1.0, float(h['back']) / 6.0); rl_ = rl_ * rl_ * (3.0 - 2.0 * rl_)
            fs2_ = {}
            for f_ in FINGERS:
                sp_ = dict(((fspec or {}).get(f_) or {})); o_ = sp_.get('open', (4.0, 6.0, 4.0) if f_ != 'Thumb' else (0.0, 2.0, 2.0))
                if f_ != 'Thumb' and len(o_) == 3:
                    rx_ = (16.0, 20.0, 12.0); sp_['open'] = tuple(float(o_[i]) * (1 - rl_) + rx_[i] * rl_ for i in range(3))
                fs2_[f_] = sp_
            fspec = fs2_
        if not near:                                           # the hand is still on its way: an open hand, fitted to nothing yet
            fspec = {f_: dict(mode='open', open=((fspec or {}).get(f_) or {}).get('open', (4.0, 6.0, 4.0) if f_ != 'Thumb' else (0.0, 2.0, 2.0)),
                              **{k_: v_ for k_, v_ in ((fspec or {}).get(f_) or {}).items() if k_ in ('abd', 'swing', 'add', 'spread')}) for f_ in FINGERS}
        if h.get('tap') is not None:                           # typing: each thumb lifts (0) and comes down on the glass (1)
            tp = h['tap']; tp = float(tp.get(side[0], 0.0)) if isinstance(tp, dict) else float(tp)
            fspec = dict(fspec or {}); th_ = dict(fspec.get('Thumb') or {}); th_.update(mode='hover', hover=0.02 + 0.85 * (1.0 - min(max(tp, 0.0), 1.0))); fspec['Thumb'] = th_
        st = fit_fingers(model, Ml, side, to_obj_at(Ro, po), prims_h, sc, fspec, closed if near else 0.0, pre, axes)
        G = model.world(Ml); C2, Hs2, L2 = hand_frame(model, G, side, pre)
        palm_gap = float(sdf(prims, to_obj_at(Ro, po)(palm_points(C2, Hs2, L2, sc, side))).min())
        pen = max([0.0] + [-v[0] for v in st.values()] + [-palm_gap - 0.35])
        touching = [f_ for f_, v in st.items() if v[1] in ('wrap', 'rest') and v[0] < 0.25]
        wrap_gap = max([0.0] + [v[0] for f_, v in st.items() if v[1] == 'wrap' and v[0] < 50 and not v[3]])
        bend = math.degrees(math.acos(float(np.clip(Hs2[:, 0] @ _unit(G[model.names.index(pre + side + 'Hand')][:3, 3] - G[model.names.index(pre + side + 'ForeArm')][:3, 3]), -1, 1))))
        stats.append(dict(key=key, side=side, grip=h['grip'], obj=obj.name, grasp=bool(grasp), drift=drift, dpos=dpos, drot=drot, pen=float(pen), gap=float(wrap_gap), palm=palm_gap, wrist=bend,
                          touching=len(touching), closed=closed, weight=wt['name'],
                          fingers={f_: (round(v[0], 3), v[1]) for f_, v in st.items()}, Hs=Hs2.copy(), C=C2.copy(),
                          og=Hs2.T @ (np.asarray(po, float) - C2) * 100.0 * sc, Rrel=Hs2.T @ np.asarray(Ro, float), attached=bool((lead is None or ear_lead) and (rest is None or attached))))
        out = (obj, Ro, po)
        if key == 'both' and lead is None: lead = (Ro, po)
    held[key] = out
    return out

# v13: a ladle / long serving spoon: a full fist round the handle near its end (the handle runs along the object's +x
# from the bowl, anchor 'grip'); the handle runs out past the knuckles (a little to the thumb side) to the bowl, so
# turning the forearm rolls the ladle about its own handle: that is how it pours
GRIPS['ladle'] = dict(G(_dir(f=1, a=0.35), _dir(n=1), obj_top='-x', obj_front='-z', p=lambda o: o.anchors0['grip'], q=(2.1, 0.0, 2.5), sym='z',
                        seat=True, weight='light', present='upright', fingers=_FIST))
