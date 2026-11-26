"""actor2.py - the man (and the general) with a full gesture/pose library over captured motion.

man(...) returns dict(V, N, T, I, hands={'R':world, 'L':world}, arm=(V,N,T,I) or None)
Model space: the man faces +z, his right side is -x, metres.
"""
import os
import math, numpy as np
from gltfmesh import retarget_dir, _align
from draw3d import to_world, roty, MeshV
import detail as DTL
import mocap as MC
from gltfmesh import _blend
import actors as AC
from actors import M, HIDE, GARMENT, _set_world_rot, _rot_of, head_tilt

def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def _rotate_about(model, Ml, bone, axis, ang):
    """turn a bone by ang (radians) about a world axis through its own joint"""
    if abs(ang) < 1e-5: return
    n = model.names; i = n.index(bone); G = model.world(Ml)
    ax = np.asarray(axis, float); ax = ax / (np.linalg.norm(ax) + 1e-12)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    _set_world_rot(model, Ml, i, R @ _rot_of(G[i]))

def body_frame(model, Ml, pre=''):
    """(hips, neck, side (to the person's left), forward, up) in model space"""
    n = model.names; G = model.world(Ml)
    P = lambda b: G[n.index(pre + b)][:3, 3]
    hp, nk = P('Hips'), P('Neck'); lt = P('LeftArm') - P('RightArm'); up = nk - hp; up /= np.linalg.norm(up) + 1e-9
    lt = lt - up * (lt @ up); lt /= np.linalg.norm(lt) + 1e-9
    fw = np.cross(lt, up); fw /= np.linalg.norm(fw) + 1e-9
    return hp, nk, lt, fw, up

TORSO_R = (0.175, 0.135)        # half width, half depth of the chest/belly (model metres) - hands and elbows stay outside
def torso_depth(fr, P):
    """> 0 = how far point P is inside the torso (0..1 scale), <= 0 outside"""
    hp, nk, lt, fw, up = fr
    d = P - hp; s = d @ up; L = np.linalg.norm(nk - hp)
    if s < -0.06 or s > L + 0.02: return -1.0
    taper = 1.0 if s > 0.12 else 0.92
    x = (d @ lt) / (TORSO_R[0] * taper); z = (d @ fw) / (TORSO_R[1] * taper)
    return 1.0 - math.hypot(x, z)

def arm_ik(model, Ml, side, target, w, pole=None, pre='', strict=False, head=False, short_bow=False):
    """v11 human arm: the hand goes to target (model space) with
       - the shoulder (collar bone) lifting when the hand goes above the shoulder,
       - the elbow pointing the natural way (down, out and back - never forwards, never inside the body),
       - the hand and forearm kept outside the torso,
       - the spine helping when the target is almost out of reach,
       - on the way (w < 1) the hand travelling on an arc round the body.
    pole: an optional preferred elbow direction; it is only used when it is a natural one - unless strict=True
    (v12: the caller is carrying the elbow steadily between two solved poses; it still never enters the body)."""
    if w <= 0: return
    n = model.names
    a, b, c = n.index(pre + side + 'Arm'), n.index(pre + side + 'ForeArm'), n.index(pre + side + 'Hand')
    fr = body_frame(model, Ml, pre); hp, nk, lt, fw, up = fr
    out = lt if side == 'Left' else -lt
    G = model.world(Ml)
    S, E, Hh = G[a][:3, 3], G[b][:3, 3], G[c][:3, 3]
    L1, L2 = np.linalg.norm(E - S), np.linalg.norm(Hh - E)
    Tf = np.asarray(target, float)
    # the target itself is never inside the body: pushed out to the surface (+ a hand's thickness)
    if head:
        pass    # v12.1 (head=True only): no push. The grip already places the hand from the head (a phone at the ear); the push
                # (any target within 15 cm of the body, in 3 cm steps) moved it 2-3 cm on and off between frames - the arm jumped
    else:
      for _ in range(6):
        dpt = torso_depth(fr, Tf)
        if dpt < -0.15: break
        d = Tf - hp; d = d - up * (d @ up)
        dn_ = d / (np.linalg.norm(d) + 1e-9) if np.linalg.norm(d) > 1e-4 else fw
        Tf = Tf + dn_ * 0.03
    # the collar bone lifts for high hands (up to ~16 deg), a touch forward for reaches in front
    sh = pre + side + 'Shoulder'
    if sh in n:
        hi = np.clip(((Tf - S) @ up) / 0.45, 0.0, 1.0) * w
        fwd_k = np.clip(((Tf - S) @ fw) / 0.55, 0.0, 1.0) * w
        _rotate_about(model, Ml, sh, fw, math.radians(16) * hi * (1 if side == 'Left' else -1))
        _rotate_about(model, Ml, sh, up, math.radians(9) * fwd_k * (-1 if side == 'Left' else 1))
        G = model.world(Ml); S = G[a][:3, 3]
    # reach help from the spine when the target is almost too far
    far = np.linalg.norm(Tf - S) / (L1 + L2)
    if far > 0.9 and pre + 'Spine2' in n:
        k = min(1.0, (far - 0.9) / 0.25) * w
        dt = Tf - G[n.index(pre + 'Spine2')][:3, 3]; ax = np.cross(up, dt)
        if np.linalg.norm(ax) > 1e-6:
            _rotate_about(model, Ml, pre + 'Spine1', ax, math.radians(7) * k); _rotate_about(model, Ml, pre + 'Spine2', ax, math.radians(5) * k)
            G = model.world(Ml); S = G[a][:3, 3]
    T = Hh + (Tf - Hh) * w
    if w < 0.999:
        # on the way the hand travels round the body, not through it: the path bows outwards and forwards
        o = T - hp; o = o - up * (o @ up)
        o = o / (np.linalg.norm(o) + 1e-9) + fw * 0.9
        o /= np.linalg.norm(o) + 1e-9
        bw_ = min(0.17, 0.30 * float(np.linalg.norm(Tf - Hh))) if short_bow else 0.17               # v12.1, grips only: the bow is in proportion to the way (a short reach no longer swings 17 cm out past its goal); gestures keep their approved arc
        T = T + o * (bw_ * math.sin(math.pi * w))
    dv = T - S; dist = min(np.linalg.norm(dv), (L1 + L2) * 0.995); dn = dv / (np.linalg.norm(dv) + 1e-9)
    x = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist); h = math.sqrt(max(L1 * L1 - x * x, 0))
    # elbow direction: the natural one (down, out, a little back), the caller's preference if it is natural too;
    # then turned round the shoulder-hand line until neither arm part goes through the torso
    nat = -up * 1.0 + out * 0.55 - fw * 0.25
    cand0 = nat
    if pole is not None:
        pr = np.asarray(pole, float)
        hk_ = float(np.clip((float((Tf - S) @ up) + 0.10) / 0.12, 0.0, 1.0)) if head else 0.0; high_ = hk_ > 0.0                      # v12.1 (only for a grip that asks, head=True): a hand raised above the shoulder (a phone at the ear, a drink) has its elbow down IN FRONT - a forward pole is natural there
        # v12.1: ...and it comes in gradually as the hand rises (hk_ 0 -> 1 over the last 12 cm below the shoulder): a switch at one height flipped the elbow 25 cm in one frame
        if (pr @ fw) / (np.linalg.norm(pr) + 1e-9) < 0.45 or high_: cand0 = pr / (np.linalg.norm(pr) + 1e-9) + nat / np.linalg.norm(nat) * (0.35 * (1.0 - hk_))
        if strict: cand0 = pr / (np.linalg.norm(pr) + 1e-9)
    def solve(pv):
        pl = pv - dn * (pv @ dn); pl /= (np.linalg.norm(pl) + 1e-9)
        return S + dn * x + pl * h, pl
    best = None
    K = np.array([[0, -dn[2], dn[1]], [dn[2], 0, -dn[0]], [-dn[1], dn[0], 0]])
    guided0 = head and pole is not None and not strict
    # v12.1: for a hand raised to the head the search is fine (every 2.5 deg): on the coarse 15-deg steps a 1 cm graze of the
    # chest flipped the elbow 25 cm from one frame to the next; fine steps let it ease round just far enough instead
    degs = sorted(np.arange(-125.0, 125.01, 2.5), key=abs) if guided0 else (0, 15, -15, 30, -30, 45, -45, 60, -60, 80, -80, 100, -100, 125, -125)
    for deg in degs:
        r = math.radians(deg) * (1.0 if side == 'Right' else -1.0)       # v12: the left arm searches the mirror way, so left and right poses are mirror images
        R = np.eye(3) + math.sin(r) * K + (1 - math.cos(r)) * (K @ K)
        E2, pl = solve(R @ cand0)
        pen = 0.0
        for u in np.linspace(0.15, 1.0, 7):
            pen = max(pen, torso_depth(fr, S + (E2 - S) * u) - 0.02 if u > 0.4 else -1.0, torso_depth(fr, E2 + (S + dn * dist - E2) * u) + 0.03)
        lowk = float(np.clip(0.5 - ((T - S) @ up) / 0.25, 0.0, 1.0))      # only an arm held low must not have its elbow forwards
        bad = max(0.0, pen) + (0.0 if strict else 0.6 * lowk * max(0.0, (pl @ fw) - 0.35))          # inside the body, or elbow pointing forwards
        score = bad * 10 + abs(deg) / 400.0
        guided = guided0
        if guided:                                                       # v12.1: a hand raised to the head with a preferred elbow (phone at the ear): of ALL the clear ways
            score += 3.0 * max(0.0, float((E2 - S) @ up) + 0.02) + 2.0 * max(0.0, -float((E2 - S) @ fw))    # never the elbow up above the shoulder or back behind it (the "chicken wing")
            score += 1.5 * float((E2 - S) @ up) + 1.0 * float((E2 - S) @ out)    # and, of the clear ways, the lower elbow, nearer the front: two ways scored nearly the same (elbow out to the side / elbow down in front) and the arm flipped between them mid-lift
        if best is None or score < best[0]: best = (score, E2)
        if bad <= 0 and not guided: break
    E2 = best[1]; H2 = S + dn * dist
    _set_world_rot(model, Ml, a, _align(E - S, E2 - S) @ _rot_of(G[a]))
    G = model.world(Ml)
    _set_world_rot(model, Ml, b, _align(G[c][:3, 3] - G[b][:3, 3], H2 - G[b][:3, 3]) @ _rot_of(G[b]))
    # the wrist carries on the forearm's line with a little natural bend (no broken wrists)
    G = model.world(Ml)
    kids = [i for i, p in enumerate(model.parent) if p == c and 'Middle1' in n[i]]
    if kids:
        m1 = kids[0]; fa = G[c][:3, 3] - G[b][:3, 3]; hd = G[m1][:3, 3] - G[c][:3, 3]
        ang = math.degrees(math.acos(np.clip((fa @ hd) / (np.linalg.norm(fa) * np.linalg.norm(hd) + 1e-12), -1, 1)))
        if ang > 35:
            want = fa / np.linalg.norm(fa) * np.linalg.norm(hd); k = 1 - 35 / ang
            _set_world_rot(model, Ml, c, _align(hd, hd + (want - hd) * k) @ _rot_of(G[c]))

def orient_hand(model, Ml, side, fdir, pdir, w=1.0, pre=''):
    """v12.2: turn one hand (at the wrist) so its fingers point along fdir and its palm faces pdir (model space), by w.
    Used for a wave (fingers up, palm to the front); the wrist bend this makes is kept natural by the caller's arm pose."""
    if w <= 0: return
    n = model.names; G = model.world(Ml); hand = pre + side + 'Hand'
    Pp = lambda b: G[n.index(pre + side + b)][:3, 3]
    c = Pp('Hand'); hd = Pp('HandMiddle1') - c; hd /= np.linalg.norm(hd) + 1e-12
    if fdir is not None:                                                  # v13: fdir None = keep where the fingers point, only turn the palm
        f = np.asarray(fdir, float); f /= np.linalg.norm(f)
        ax = np.cross(hd, f); s = np.linalg.norm(ax)
        if s > 1e-6: _rotate_about(model, Ml, hand, ax, w * math.atan2(s, float(hd @ f)))
    G = model.world(Ml); Pp = lambda b: G[n.index(pre + side + b)][:3, 3]
    c = Pp('Hand'); hd = Pp('HandMiddle1') - c; hd /= np.linalg.norm(hd) + 1e-12
    across = Pp('HandIndex1') - Pp('HandPinky1')
    nrm = np.cross(across, hd) * (-1.0 if side == 'Left' else 1.0)        # the way the palm faces (checked in pictures: thumb in, wrist crease showing)
    pd = np.asarray(pdir, float); pd = pd - (pd @ hd) * hd; nrm = nrm - (nrm @ hd) * hd
    if np.linalg.norm(pd) < 1e-6 or np.linalg.norm(nrm) < 1e-6: return
    pd /= np.linalg.norm(pd); nrm /= np.linalg.norm(nrm)
    ang = math.atan2(float(np.cross(nrm, pd) @ hd), float(nrm @ pd))
    _rotate_about(model, Ml, hand, hd, w * ang)

def clear_arms(model, Ml, pre='', max_deg=30.0):
    """turn each upper arm out (about the body's forward axis) until the elbow, forearm and hand are clear of the
    chest and belly - used for recorded movement made on a slimmer body"""
    n = model.names
    for side in ('Right', 'Left'):
        for it in range(10):
            fr = body_frame(model, Ml, pre); hp, nk, lt, fw, up = fr
            G = model.world(Ml)
            S, E, Hh = (G[n.index(pre + side + b)][:3, 3] for b in ('Arm', 'ForeArm', 'Hand'))
            d = max(torso_depth(fr, E + (Hh - E) * u) for u in np.linspace(0.0, 1.0, 7))
            if d <= -0.02: break
            sgn = 1.0 if side == 'Left' else -1.0
            _rotate_about(model, Ml, pre + side + 'Arm', fw, math.radians(3.0) * sgn)
            if it * 3.0 >= max_deg: break

def move_w(t, t0, t1, overshoot=0.08, antic=0.0):
    """weight 0..1 for a gesture that moves between t0 and t1 the way people move: slow start, fast middle, a small
    overshoot that settles (and an optional little wind-up the other way first). Use instead of ease(seg(...))."""
    if t <= t0: return 0.0
    d = max(t1 - t0, 1e-3); u = (t - t0) / d
    if antic > 0 and u < 0.25: return -antic * math.sin(u / 0.25 * math.pi)
    if antic > 0: u = (u - 0.25) / 0.75
    if u >= 1.0:
        v = (t - t1) / (0.35 * d + 0.08)
        return 1.0 + overshoot * math.exp(-4.0 * v) * math.sin(min(v, 3.0) * math.pi) if v < 3 else 1.0
    s = u * u * (3 - 2 * u)
    return s + overshoot * math.sin(math.pi * u) * u * u

def aim(model, Ml, bone, child, d, w=1.0):
    """turn `bone` so that its child sits in world direction d (blended by w)"""
    if w <= 0: return
    n = model.names; i, c = n.index(bone), n.index(child)
    G = model.world(Ml); have = G[c][:3, 3] - G[i][:3, 3]
    want = np.asarray(d, float); want = want / np.linalg.norm(want) * np.linalg.norm(have)
    want = have + (want - have) * w
    _set_world_rot(model, Ml, i, _align(have, want) @ _rot_of(G[i]))

def sit(model, Ml, seat_y, w=1.0, pre='', knee_out=0.0, slump=0.0, thigh=None, shin=None):
    """seated pose: hips down to the seat, thighs forward, shins down. v12.2: thigh / shin = the directions (model
    space, +z forward) for a different seat - a car seat has the thighs a little up and the shins reaching forward to
    the pedals (thigh=(0, 0.12, 1), shin=(0, -0.55, 1))"""
    if w <= 0: return
    n = model.names; hi = n.index(pre + 'Hips')
    G = model.world(Ml)
    Ml[hi] = Ml[hi].copy()
    Ml[hi][1, 3] = Ml[hi][1, 3] + (seat_y + 0.08 - G[hi][1, 3]) * w
    Ml[hi][2, 3] = Ml[hi][2, 3] - 0.05 * w
    for sd, sx in (('Right', -1), ('Left', 1)):
        th_ = (sx * knee_out, -0.08, 1.0) if thigh is None else (sx * knee_out + thigh[0], thigh[1], thigh[2])
        sh_ = (sx * 0.03, -1.0, 0.12) if shin is None else (sx * 0.03 + shin[0], shin[1], shin[2])
        aim(model, Ml, pre + sd + 'UpLeg', pre + sd + 'Leg', th_, w)
        aim(model, Ml, pre + sd + 'Leg', pre + sd + 'Foot', sh_, w)
        aim(model, Ml, pre + sd + 'Foot', pre + sd + 'ToeBase', (0, -0.25, 1.0), w)
    if slump > 0:
        aim(model, Ml, pre + 'Spine', pre + 'Spine1', (0, 1.0, -0.35 * slump), w)

LIE = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)      # model +y -> world -x (head left), +z -> world +y (face up)

# ---------------- the family: simple variants of THE main figure (same body, same outfit, same rig)
VARIANTS = {
    'man':      dict(scale=1.00, head=1.00, sh=0.000, hip=0.000, stoop=0.0, cad=1.00, hide=(), acc=()),
    'woman':    dict(scale=0.95, head=1.00, sh=0.030, hip=0.014, stoop=0.0, cad=1.05, hide=('Wolf3D_Headwear',), acc=('hair', 'ponytail', 'skirt')),
    'boy':      dict(scale=0.70, head=1.24, sh=0.012, hip=0.000, stoop=0.0, cad=1.20, hide=(), acc=('backpack',)),
    'girl':     dict(scale=0.68, head=1.26, sh=0.030, hip=0.004, stoop=0.0, cad=1.20, hide=('Wolf3D_Headwear',), acc=('hair', 'pigtails', 'skirt')),
    'oldman':   dict(scale=0.96, head=1.00, sh=0.008, hip=0.000, stoop=1.0, cad=0.78, hide=('Wolf3D_Headwear',), acc=('hair_thin', 'flatcap', 'cane')),
    'oldwoman': dict(scale=0.92, head=1.00, sh=0.030, hip=0.012, stoop=1.0, cad=0.75, hide=('Wolf3D_Headwear',), acc=('hair', 'bun', 'skirt_long', 'cane')),
}
GARMENT.update({'acc_hair': 4, 'acc_skirt': 5, 'acc_cane': 6, 'acc_pack': 1})
# v17 casual wear (default; TB_CASUAL=0 for the old look): no hats, no long coat - short hair, a plain shirt
# cut at the belt, jeans, light sneakers
CASUAL = os.environ.get('TB_CASUAL', '1') == '1'
if CASUAL:
    for _k, _v in VARIANTS.items():
        _v['hide'] = tuple(set(_v['hide']) | {'Wolf3D_Headwear'})
        _v['acc'] = tuple(a for a in _v['acc'] if a not in ('flatcap',))
    VARIANTS['man']['acc'] = ('hair_short',)
    VARIANTS['boy']['acc'] = ('hair_short', 'backpack')
    for _k in ('woman', 'girl', 'oldwoman', 'oldman'):      # v10: everyone's hair starts at a real hairline (no bare scalp in front of a bun or ponytail)
        VARIANTS[_k]['acc'] = ('hair_short',) + tuple(x for x in VARIANTS[_k]['acc'] if x != 'hair_thin')
    AC.MAN_STYLE.update({1: dict(tone=0.06, hatch=None, plain=True), # shirt: light, no seams
                         2: dict(tone=0.30, hatch=None),            # jeans: mid grey
                         3: dict(tone=0.10, hatch=None),            # sneakers: light
                         4: dict(tone=0.50, hatch=None)})           # hair: dark
    from tbink import PENCIL as _PEN
    if _PEN:                                     # pencil realism: real value contrast between hair, top, jeans and shoes
        AC.MAN_STYLE.update({1: dict(tone=0.04, hatch=None, plain=False),
                             2: dict(tone=0.36, hatch=None),          # v10: jeans mid grey, the form hatching does the rest
                             3: dict(tone=0.07, hatch=None),
                             4: dict(tone=1.05, hatch=None),
                             7: dict(tone=0.62, hatch=None),          # shoe soles
                             8: dict(tone=0.30, hatch=None)})         # grey hair (the old couple)
def cast(name, base='man', outfit=None, acc=None, **over):
    """v12.2: add a person to the cast - a copy of a base variant with their own fixed clothes (outfits.py) and
    hair; e.g. cast('friend', 'man', scale=1.03, outfit=dict(top='shirt_rolled', bottom='chinos', bottom_tone=0.12)).
    Every shot then uses who='friend'."""
    v = dict(VARIANTS[base]); v.update(over)
    if outfit is not None: v['outfit'] = dict(outfit)
    if acc is not None: v['acc'] = tuple(acc)
    VARIANTS[name] = v
    return v

_TOP_KEEP = {}
def _top_keep(model, tgt):
    """casual-wear prep from the rest pose, cached per model:
    - which outfit-top triangles sit above the belt (the coat tail goes)
    - a smoothing operator for the top (welded seams) that irons out lapels, buttons, bow tie and badge,
      so it reads as a plain shirt
    - which head triangles carry short hair, and the hair shell offset"""
    if model not in _TOP_KEEP:
        import scipy.sparse as sp
        info = {}
        for p in tgt.pose():
            v_ = p['verts']; T_ = p['tris']
            if p['node'] == 'Wolf3D_Outfit_Top':
                key = np.round(v_ / 2e-4).astype(np.int64)
                _, weld, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
                inv = inv.ravel(); n = len(weld)
                # drop the loose trims (bow tie, buttons, badge): small separate pieces
                from scipy.sparse.csgraph import connected_components
                ee = inv[np.vstack([T_[:, [0, 1]], T_[:, [1, 2]]])]
                _, lab = connected_components(sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(n, n)), directed=False)
                okc = set()
                for c_ in np.unique(lab):
                    idx = np.nonzero(lab == c_)[0]; P_ = v_[weld[idx]]
                    if len(idx) >= 200 or (len(idx) >= 70 and np.ptp(P_[:, 1]) > 0.09): okc.add(c_)
                tri_ok = np.array([lab[inv[t[0]]] in okc for t in T_])
                info['keep'] = (v_[T_].min(1)[:, 1] >= 0.95) & tri_ok
                e = np.vstack([T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]]); e = inv[e]
                e = np.vstack([e, e[:, ::-1]]); e = e[e[:, 0] != e[:, 1]]
                A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1.0
                deg = np.asarray(A.sum(1)).ravel(); L = sp.diags(1.0 / np.maximum(deg, 1)) @ A
                I_ = sp.identity(n, format='csr')
                lam, mu = 0.55, -0.58                                         # Taubin: smooth without shrinking
                S1 = (I_ + lam * (L - I_)) ; S2 = (I_ + mu * (L - I_))
                info['top'] = (inv, weld, S1.tocsr(), S2.tocsr())
            if p['node'] == 'Wolf3D_Outfit_Footwear':
                info['sole'] = v_[T_].max(1)[:, 1] < 0.032
            if p['node'] == 'Wolf3D_Head':
                c = v_[T_].mean(1)
                hl = np.interp(c[:, 2], [-0.12, -0.05, 0.02, 0.07, 0.16], [1.635, 1.655, 1.735, 1.785, 1.80])
                ear = (np.abs(c[:, 0]) > 0.064) & (c[:, 2] > -0.034) & (c[:, 2] < 0.06) & (c[:, 1] < 1.742)
                info['hair'] = (c[:, 1] > hl) & ~ear
        _TOP_KEEP[model] = info
    return _TOP_KEEP[model]

def _smooth_top(p, info, iters=14):
    inv, weld, S1, S2 = info['top']
    V = p['verts'][weld].copy()
    for _ in range(iters): V = S2 @ (S1 @ V)
    q = dict(p); q['verts'] = V[inv]
    if p.get('normals') is not None:                                     # recompute normals from the smoothed shape
        T_ = p['tris']; vv = q['verts']
        fn = np.cross(vv[T_[:, 1]] - vv[T_[:, 0]], vv[T_[:, 2]] - vv[T_[:, 0]])
        nn = np.zeros_like(vv); np.add.at(nn, T_[:, 0], fn); np.add.at(nn, T_[:, 1], fn); np.add.at(nn, T_[:, 2], fn)
        # share across welded seams so the shading has no seam lines
        acc = np.zeros((len(weld), 3)); np.add.at(acc, inv, nn); nn = acc[inv]
        q['normals'] = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9)
    return q
AC.MAN_STYLE.update({5: dict(tone=0.20, hatch=(1.45, 4.2, 0.42)), 6: dict(tone=0.45, hatch=None)})
def walk_speed(who): v = VARIANTS[who]; return 157.0 * v['scale'] * v['cad'] * (0.82 if v['stoop'] else 1.0)
def cadence(who): return VARIANTS[who]['cad']

def _ell(c, r, n=12):
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 2))
    U = np.stack([np.cos(ph) * np.cos(th), np.sin(ph), np.cos(ph) * np.sin(th)], -1)
    P = U * np.asarray(r, float) + np.asarray(c, float); Nn = U / np.asarray(r, float); Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True)
    a, b = U.shape[:2]; i, j = np.mgrid[0:a - 1, 0:b - 1]; q = (i * b + j).ravel()
    return P.reshape(-1, 3), Nn.reshape(-1, 3), np.vstack([np.c_[q, q + b, q + 1], np.c_[q + 1, q + b, q + b + 1]])

def _cone(y0, y1, r0, r1, zs=0.8, c=(0, 0, 0.01), n=20):
    th = np.linspace(0, 2 * math.pi, n + 1)
    P = np.vstack([np.c_[r0 * np.cos(th), np.full(n + 1, y0), zs * r0 * np.sin(th)], np.c_[r1 * np.cos(th), np.full(n + 1, y1), zs * r1 * np.sin(th)]]) + np.asarray(c, float)
    Nn = np.vstack([np.c_[np.cos(th), np.full(n + 1, 0.3), np.sin(th)]] * 2); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    q = np.arange(n); return P, Nn, np.vstack([np.c_[q, q + n + 1, q + 1], np.c_[q + 1, q + n + 1, q + n + 2]])

def _xf(A, P, Nn): return P @ A[:3, :3].T + A[:3, 3], Nn @ A[:3, :3].T

_REST = {}
def _rest(model):
    if model not in _REST:
        m = M(model); Gr = m.world(m.local(None, 0.0)); nm = m.names
        kids = lambda root: [i for i in range(len(nm)) if _anc(m, i, nm.index(root))]
        _REST[model] = dict(G=Gr, L=kids('LeftShoulder'), R=kids('RightShoulder'), LL=kids('LeftUpLeg'), RL=kids('RightUpLeg'), H=kids('Head'))
    return _REST[model]
def _anc(m, i, a):
    while i >= 0:
        if i == a: return True
        i = m.parent[i]
    return False

def _gmod(model, v):
    rs = _rest(model); nm = M(model).names; ih = nm.index('Hips')
    def f(G):
        G = [g.copy() for g in G]
        lat = G[ih][:3, 0] / np.linalg.norm(G[ih][:3, 0])               # the body's left
        for idx, d in ((rs['L'], -v['sh']), (rs['R'], v['sh']), (rs['LL'], v['hip']), (rs['RL'], -v['hip'])):
            for i in idx: G[i][:3, 3] += lat * d
        if v['head'] != 1.0:
            for i in rs['H']:
                S = np.eye(4); S[:3, :3] *= v['head']; G[i] = G[i] @ S
        return G
    return f

def _accessories(model, Gf, v, nm):
    rs = _rest(model); out = []
    A = lambda bone: Gf[nm.index(bone)] @ np.linalg.inv(rs['G'][nm.index(bone)])
    def put(bone, mesh, node):
        P, Nn = _xf(A(bone), mesh[0], mesh[1]); out.append(dict(verts=P, normals=Nn, tris=mesh[2], mat='', node=node, dom=None))
    acc = v['acc']
    if 'hair' in acc:
        put('Head', _ell((0, 1.735, -0.015), (0.110, 0.100, 0.120)), 'acc_hair')
        put('Head', _ell((0, 1.645, -0.075), (0.105, 0.105, 0.075)), 'acc_hair')          # volume down to the neck
    if 'hair_thin' in acc: put('Head', _ell((0, 1.69, -0.05), (0.104, 0.06, 0.098)), 'acc_hair')
    # 'hair_short' is grown from the head mesh itself in man() (a shell over the scalp)
    if 'ponytail' in acc:
        for c, r in (((0, 1.75, -0.14), (0.045, 0.045, 0.045)), ((0, 1.68, -0.19), (0.055, 0.07, 0.05)), ((0, 1.58, -0.205), (0.046, 0.065, 0.044)), ((0, 1.49, -0.20), (0.032, 0.05, 0.032))):
            put('Head', _ell(c, r, 10), 'acc_hair')
    if 'bun' in acc: put('Head', _ell((0, 1.80, -0.095), (0.058, 0.055, 0.058), 10), 'acc_hair')
    if 'bun_low' in acc: put('Head', _ell((0, 1.715, -0.125), (0.050, 0.046, 0.042), 12), 'acc_hair')          # v12.2: a neat bun at the back of the head
    if 'tied_back' in acc:                                # v12.2: hair tied back: a smooth short tail at the nape (not a string of beads)
        put('Head', _ell((0, 1.700, -0.118), (0.036, 0.040, 0.030), 12), 'acc_hair')
        put('Head', _ell((0, 1.640, -0.128), (0.030, 0.066, 0.026), 12), 'acc_hair')
    if 'pigtails' in acc:
        for sx in (-1, 1): put('Head', _ell((sx * 0.13, 1.63, -0.05), (0.045, 0.095, 0.045), 10), 'acc_hair')
    if 'flatcap' in acc:
        put('Head', _ell((0, 1.80, -0.005), (0.117, 0.045, 0.13), 14), 'acc_hair')
        put('Head', _ell((0, 1.785, 0.12), (0.09, 0.012, 0.06), 10), 'acc_hair')
    if 'skirt' in acc: put('Hips', _cone(1.0, 0.52, 0.185, 0.27), 'acc_skirt')
    if 'skirt_long' in acc: put('Hips', _cone(1.0, 0.36, 0.185, 0.30), 'acc_skirt')
    if 'dress_long' in acc: put('Hips', _cone(1.0, 0.025, 0.185, 0.33), 'acc_skirt')        # v12.2: a dress to the floor
    if 'backpack' in acc: put('Spine2', _ell((0, 1.24, -0.19), (0.15, 0.19, 0.08), 10), 'acc_pack')
    if 'cane' in acc:
        hnd = Gf[nm.index('RightHand')][:3, 3]; tip = np.array([hnd[0] - 0.04, 0.0, hnd[2] + 0.08])
        d = tip - hnd; L = np.linalg.norm(d); P, Nn, T = _cone(0.0, -L, 0.017, 0.017, zs=1.0, c=(0, 0, 0), n=8)
        up = -d / L; a = np.cross([0, 1.0, 0], up); s_ = np.linalg.norm(a); cth = up[1]
        if s_ > 1e-6:
            a /= s_; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); Rm = np.eye(3) + s_ * K + (1 - cth) * K @ K
        else: Rm = np.eye(3)
        out.append(dict(verts=P @ Rm.T + hnd, normals=Nn @ Rm.T, tris=T, mat='', node='acc_cane', dom=None))
        Ph, Nh, Th = _ell(hnd + np.array([0, 0.01, 0.03]), (0.02, 0.02, 0.05), 8); out.append(dict(verts=Ph, normals=Nh, tris=Th, mat='', node='acc_cane', dom=None))
    return out

# ---------------------------------------------------------------- fingers (v11): hands are posed, never stiff paddles
HAND_POSES = {          # degrees of curl for joints 1, 2, 3 of each finger (thumb: its own three joints)
    'relaxed': dict(Index=(14, 18, 10), Middle=(18, 22, 12), Ring=(22, 24, 14), Pinky=(26, 26, 16), Thumb=(6, 10, 6)),
    'open':    dict(Index=(2, 4, 2), Middle=(2, 4, 2), Ring=(3, 4, 2), Pinky=(4, 5, 3), Thumb=(0, 2, 2)),
    'wave':    dict(Index=(4, 6, 3), Middle=(4, 6, 3), Ring=(5, 7, 4), Pinky=(6, 8, 4), Thumb=(4, 6, 4)),   # v12.2: a flat open hand for a wave - absolute (from the straight rest fingers)
    'fist':    dict(Index=(78, 95, 55), Middle=(82, 95, 55), Ring=(84, 95, 55), Pinky=(86, 95, 55), Thumb=(22, 38, 32)),
    'grip':    dict(Index=(58, 66, 40), Middle=(62, 68, 40), Ring=(64, 68, 40), Pinky=(66, 68, 40), Thumb=(18, 28, 20)),   # round a rope, a pole, a handle
    'pinch':   dict(Index=(38, 44, 30), Middle=(55, 66, 40), Ring=(62, 70, 42), Pinky=(66, 72, 44), Thumb=(20, 30, 26)),  # a pin, a pen, a card
    'point':   dict(Index=(0, 3, 2), Middle=(80, 95, 55), Ring=(84, 95, 55), Pinky=(86, 95, 55), Thumb=(18, 30, 24)),
    'hold':    dict(Index=(30, 32, 18), Middle=(34, 34, 20), Ring=(38, 36, 22), Pinky=(42, 38, 24), Thumb=(12, 18, 12)),  # a phone, a box edge
}
_FAX = {}
def _finger_axes(model):
    key = id(model)
    if key not in _FAX:
        G0 = model.world(model.local(None, 0.0)); nm = model.names
        P = lambda n: G0[nm.index(n)][:3, 3]
        out = {}
        for side, sg in (('Right', 1.0), ('Left', -1.0)):
            h = P(side + 'Hand'); n = sg * np.cross(P(side + 'HandIndex1') - h, P(side + 'HandPinky1') - h); n /= np.linalg.norm(n)
            for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                for k in (1, 2, 3):
                    b = side + 'Hand%s%d' % (f, k); c = side + 'Hand%s%d' % (f, k + 1)
                    if b not in nm or c not in nm: continue
                    d = P(c) - P(b); d /= np.linalg.norm(d) + 1e-9
                    nn = n if f != 'Thumb' else (n + 0.8 * (h - P(side + 'HandThumb1'))/ (np.linalg.norm(h - P(side + 'HandThumb1')) + 1e-9))
                    ax = np.cross(d, nn); ax /= np.linalg.norm(ax) + 1e-9
                    R0 = _rot_of(G0[nm.index(b)])
                    out[b] = R0.T @ ax                 # the curl axis in the joint's own frame (same in every pose)
        _FAX[key] = out
    return _FAX[key]

HAND_ABS = {'wave'}
def pose_fingers(model, Ml, side, pose, k=1.0):
    """curl the fingers of one hand into a pose ('relaxed', 'fist', 'grip', 'pinch', 'point', 'hold', 'open'),
    or a blend of two: pose=('grip', 'open', 0.3)"""
    if isinstance(pose, tuple): A, B, w = pose
    else: A, B, w = pose, pose, 0.0
    PA, PB = HAND_POSES[A], HAND_POSES[B]; ax = _finger_axes(model); nm = model.names
    L0 = None
    if A in HAND_ABS and (B in HAND_ABS or w == 0.0):                  # v12.2: an absolute pose - start from the straight rest fingers, not the clip's curl
        key = ('L0', id(model)); L0 = _FAX.get(key)
        if L0 is None: L0 = _FAX[key] = model.local(None, 0.0)
    for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        for k_, (da, db) in enumerate(zip(PA[f], PB[f])):
            b = side + 'Hand%s%d' % (f, k_ + 1)
            if b not in ax: continue
            ang = math.radians((da + (db - da) * w) * k)
            a_ = ax[b]; c, s_ = math.cos(ang), math.sin(ang)
            K = np.array([[0, -a_[2], a_[1]], [a_[2], 0, -a_[0]], [-a_[1], a_[0], 0]])
            R = np.eye(3) + s_ * K + (1 - c) * (K @ K)
            i = nm.index(b); M_ = Ml[i].copy()
            if L0 is not None: M_[:3, :3] = np.asarray(L0[i])[:3, :3]
            M_[:3, :3] = M_[:3, :3] @ R; Ml[i] = M_

DT_ON = os.environ.get('TB_DETAIL', '1') == '1'
_TEXN = ('Wolf3D_Outfit_Top', 'Wolf3D_Outfit_Bottom', 'Wolf3D_Outfit_Footwear')
def _tex(model, parts, R, joints, sc, who, hair=True, headM=None):
    """what the drawing needs beyond the smooth shape: per-vertex uv + tangent, per-triangle detail-map number,
    the fold curves for this pose, and which label is hair"""
    UV, TG, TI = [], [], []
    for p in parts:
        n = len(p['verts']); ti = _TEXN.index(p['node']) if p['node'] in _TEXN else -1
        if ti >= 0 and p.get('uv') is not None and p.get('tangent') is not None and len(p['uv']) == n:
            UV.append(p['uv']); tg = p['tangent']; TG.append(np.c_[tg[:, :3] @ R.T, tg[:, 3]])
        else:
            ti = -1; UV.append(np.zeros((n, 2))); TG.append(np.zeros((n, 4)))
        TI.append(np.full(len(p['tris']), ti))
    J = dict(joints); J['fwd'] = R @ np.array([0.0, 0.0, 1.0])
    seed = sum(ord(c) for c in who)
    extra = []
    if headM is not None:                            # the ears, drawn on (the face itself stays blank)
        for sx in (-1.0, 1.0):
            for crv in (((0.013, 0.020), (0.004, 0.033), (-0.010, 0.030), (-0.018, 0.012), (-0.017, -0.008), (-0.010, -0.024), (0.000, -0.033), (0.008, -0.026)),
                        ((0.006, 0.010), (-0.005, 0.012), (-0.008, -0.002), (-0.002, -0.012))):
                q = np.array([[sx * 0.0955, 1.690 + dy, -0.008 + dz] for (dz, dy) in crv])
                t = np.linspace(0, 1, len(q)); tt = np.linspace(0, 1, 16); q = np.c_[np.interp(tt, t, q[:, 0]), np.interp(tt, t, q[:, 1]), np.interp(tt, t, q[:, 2])]
                q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
                extra.append((headM(q), 0, 0.9, 5.0, 0))
    return dict(UV=np.vstack(UV), TG=np.vstack(TG), TI=np.concatenate(TI), maps=[model.normal_map(n) for n in _TEXN],
                folds=DTL.fold_curves(J, sc=sc, seed=seed) + extra, hair=(8 if 'old' in who else 4) if hair else None, strength=2.2, line_thr=0.20, hatch=(1, 2, 5))

LSHIFT = 20            # v12: a held object's labels are shifted by this when it joins the person's drawing
def man(*a_, **k_):
    """a posed, dressed person (see _man_once). v12.2: when both hands carry something in front of the body (hold
    'both', the object placed by the grip's carry pose), the carry pose is moved forward until the object no longer
    goes into the body or the clothes (a box or a pot was sinking 7-13 cm into the belly)"""
    import inspect
    bd = inspect.signature(_man_once).bind(*a_, **k_); bd.apply_defaults(); A = dict(bd.arguments)
    r = _man_once(**A)
    hold = A.get('hold')
    if not hold or 'both' not in hold: return r
    h = hold['both']
    if any(h.get(k) is not None for k in ('at', 'rest', 'on')) or h.get('fit_body') is False: return r
    import grips as GR_
    sc = VARIANTS[A['who']]['scale']; moved = 0.0
    bod = lambda r_: max([s.get('body', 0.0) for s in r_['grips'] if s['key'] == 'both'] + [0.0])
    best, bb, bm = r, bod(r), 0.0
    for _ in range(4):
        if bb <= 0.55 * sc: break                          # (the inspector allows 0.6: only real sinking is moved)
        gr = GR_.GRIPS[h['grip']]; obj = h['obj']
        cp_ = h.get('carry', gr.get('carry', (0.0, -0.18, 0.30))); cp = np.asarray(cp_(obj) if callable(cp_) else cp_, float).copy()
        step = (bod(r) + 0.35 * sc) / (100.0 * sc); cp[2] += step; moved += step
        h = dict(h, carry=tuple(cp)); hold = dict(hold, both=h); A['hold'] = hold
        r = _man_once(**A)
        if bod(r) < bb: best, bb, bm = r, bod(r), moved          # keep only a move that helped
    for s in best['grips']:
        if s['key'] == 'both': s['carry_fit'] = bm * 100.0 * sc
    return best

def _man_once(anim, t, x, z, face=-1.0, turn=0.0, blend=None, g=None, y0=0.0, seat=None, lie=False, split_arm=False, model='readyplayer.me', split_side='Right', who='man', hold=None):
    src, tgt = M('Xbot'), M(model)
    v = VARIANTS[who]; sc = v['scale']
    def _ml(an, tt):
        if MC.is_mocap(an): return retarget_dir(MC.SRC, tgt, an, tt, name_map=MC.name_map, delta=('Head',))      # real recorded movement
        return retarget_dir(src, tgt, an, tt)
    if blend and (MC.is_mocap(anim) or MC.is_mocap(blend[0])):
        A_, B_ = _ml(anim, t), _ml(blend[0], blend[1])
        Ml = [_blend(a_, b_, blend[2]) for a_, b_ in zip(A_, B_)] if blend[2] > 0 else A_
    elif MC.is_mocap(anim):
        Ml = _ml(anim, t)
    if MC.is_mocap(anim) or (blend and MC.is_mocap(blend[0])):
        # recorded movement on our figure: the lowest foot stands on the floor (the recording's skeleton is a
        # different size), and arms that would pass through our figure's fuller body are turned out just enough
        G_ = tgt.world(Ml); nm_ = tgt.names
        low = min(G_[nm_.index(b_)][1, 3] for b_ in ('LeftToeBase', 'RightToeBase', 'LeftFoot', 'RightFoot'))
        G0_ = tgt.world(tgt.local(None, 0.0)); low0 = min(G0_[nm_.index(b_)][1, 3] for b_ in ('LeftToeBase', 'RightToeBase', 'LeftFoot', 'RightFoot'))
        hi_ = nm_.index('Hips'); Ml[hi_] = Ml[hi_].copy(); Ml[hi_][1, 3] -= (low - low0)
        clear_arms(tgt, Ml)
    else:
        Ml = retarget_dir(src, tgt, anim, t, src2=blend[:2] if blend else None, k2=blend[2] if blend else 0.0)
    g = dict(g or {})
    if v['stoop']:                                   # age: rounded upper back, head forward, eyes still level
        head_tilt(tgt, Ml, 12 * v['stoop'], bone='Spine1'); head_tilt(tgt, Ml, 15 * v['stoop'], bone='Spine2')
        head_tilt(tgt, Ml, 14 * v['stoop'], bone='Neck'); head_tilt(tgt, Ml, -26 * v['stoop'])
    R0 = LIE if lie else roty((-90 - turn) if face < 0 else (90 + turn)); off0 = np.array([x, y0, z], float)
    # v11: a standing person turns on the spot about the middle of the feet (not the hips, which sit behind the feet:
    # turning about them made the feet skate round in a circle)
    _loco = isinstance(anim, str) and any(k_ in anim for k_ in ('walk', 'run', 'travel'))
    if not lie and seat is None and not _loco:
        G_ = tgt.world(Ml); nm_ = tgt.names
        cft = (G_[nm_.index('LeftToeBase')][:3, 3] + G_[nm_.index('RightToeBase')][:3, 3] + G_[nm_.index('LeftFoot')][:3, 3] + G_[nm_.index('RightFoot')][:3, 3]) / 4
        cft = np.array([cft[0], 0.0, cft[2]])
        Rref = roty(-90.0 if face < 0 else 90.0)
        off0 = off0 + (Rref - R0) @ cft * 100 * sc
    toM = lambda Pw: R0.T @ ((np.asarray(Pw, float) - off0) / (100.0 * sc))
    if seat is not None: sit(tgt, Ml, (seat[0] - y0) / 100.0, seat[1], slump=g.get('slump', 0.0), knee_out=0.05, thigh=g.get('thigh'), shin=g.get('shin'))
    if g.get('lean', 0):                              # v10: lean the upper body forward (+deg) or back (-deg) from the hips
        for b_, k_ in (('Spine', 0.40), ('Spine1', 0.32), ('Spine2', 0.28)): head_tilt(tgt, Ml, g['lean'] * k_, bone=b_)
        head_tilt(tgt, Ml, -g['lean'] * 0.35, bone='Neck')     # the eyes stay roughly level
    G = tgt.world(Ml); nm = tgt.names
    hd = G[nm.index('Head')][:3, 3]; shR = G[nm.index('RightArm')][:3, 3]; shL = G[nm.index('LeftArm')][:3, 3]
    mid = (shR + shL) / 2
    P = lambda side, tg, w, pole=(0.0, -1.0, -0.6): arm_ik(tgt, Ml, side, tg, w, pole)
    if g.get('phone', 0) > 0:
        P('Right', [shR[0] + 0.10, hd[1] - 0.36, hd[2] + 0.36], g['phone'], (-0.45, -1.0, -0.2))
        head_tilt(tgt, Ml, 32 * g['phone']); head_tilt(tgt, Ml, 10 * g['phone'], bone='Neck')
    if g.get('phone_lie', 0) > 0:
        P('Right', [mid[0] - 0.05, hd[1] - 0.10, hd[2] + 0.38], g['phone_lie'], (-1.0, -0.3, 0.0))
    if g.get('slap', 0) > 0:
        P('Right', [shR[0] - 0.05, hd[1] + 0.50, shR[2] + 0.10], g['slap'], (-1.0, 0.0, 0.3))
    if g.get('point', 0) > 0:
        P('Right', [shR[0] - 0.05, shR[1] + 0.06 + g.get('point_up', 0.0), shR[2] + 0.70], g['point'], (0.0, -1.0, 0.0))
    if g.get('facepalm', 0) > 0:
        P('Right', [hd[0] - 0.02, hd[1] + 0.03, hd[2] + 0.19], g['facepalm'], (-0.6, -1.0, 0.3)); head_tilt(tgt, Ml, 22 * g['facepalm'])
    if g.get('fist', 0) > 0:
        s = g.get('shake', 0.0)
        P('Right', [shR[0] + 0.05, hd[1] + 0.22 + 0.06 * s, hd[2] + 0.22 + 0.05 * s], g['fist'], (-0.5, -0.4, -0.8))
        head_tilt(tgt, Ml, -18 * g['fist'])
    if g.get('shrug', 0) > 0:
        w = g['shrug']
        # a real shrug: elbows stay close to the ribs, forearms open out and forward, palms up
        P('Right', [shR[0] - 0.20, shR[1] - 0.40, shR[2] + 0.24], w, (0.15, -1.0, -0.45))
        P('Left', [shL[0] + 0.20, shL[1] - 0.40, shL[2] + 0.24], w, (-0.15, -1.0, -0.45))
        head_tilt(tgt, Ml, -10 * w, yaw_deg=0.0)
    if g.get('stretch', 0) > 0:
        w = g['stretch']
        P('Right', [shR[0] - 0.05, hd[1] + 0.48, hd[2] - 0.02], w, (-1.0, 0.0, 0.0))
        P('Left', [shL[0] + 0.05, hd[1] + 0.48, hd[2] - 0.02], w, (1.0, 0.0, 0.0))
        head_tilt(tgt, Ml, -25 * w)
    if g.get('clap', 0) > 0:
        sep = 0.02 + 0.16 * g.get('open', 0.5)
        P('Right', [mid[0] - sep, shR[1] - 0.22, mid[2] + 0.36], g['clap'], (-1.0, -1.0, 0.0))
        P('Left', [mid[0] + sep, shL[1] - 0.22, mid[2] + 0.36], g['clap'], (1.0, -1.0, 0.0))
    if g.get('eat', 0) > 0:
        P('Right', [hd[0] - 0.03, hd[1] - 0.10, hd[2] + 0.175], g['eat'], (-0.8, -1.0, 0.0))
    if g.get('carry', 0) > 0:
        P('Right', [mid[0] - 0.20, shR[1] - 0.20, mid[2] + 0.42], g['carry'], (-1.0, -1.0, 0.0))
        P('Left', [mid[0] + 0.20, shL[1] - 0.20, mid[2] + 0.42], g['carry'], (1.0, -1.0, 0.0))
    if g.get('wave', 0) > 0:
        s = g.get('wv', 0.0)
        P('Right', [shR[0] - 0.22 + 0.12 * s, shR[1] + 0.15, shR[2] + 0.30], g['wave'], (-1.0, -1.0, 0.0))
    if g.get('waveL', 0) > 0:                         # v12.2: the same wave with the left hand (wvL = its swing, -1..1)
        s = g.get('wvL', 0.0)
        P('Left', [shL[0] + 0.30 + 0.08 * s, shL[1] + 0.20, shL[2] + 0.18], g['waveL'], (1.0, -1.0, 0.3))
        orient_hand(tgt, Ml, 'Left', (0.15 + 0.25 * s, 1.0, 0.0), (0.0, 0.0, 1.0), g['waveL'])
    for side_ in ('Right', 'Left'):                                       # v13: orientR / orientL = (fdir or None, palm dir, weight), model space
        o_ = g.get('orient' + side_[0])
        if o_ and o_[2] > 0: orient_hand(tgt, Ml, side_, o_[0], o_[1], o_[2])
    if g.get('cross', 0) > 0:
        # arms folded: each hand tucks against the other upper arm, forearms stacked in front of the chest (the
        # right one on top), elbows forward and down. Targets sit clear of the chest surface (~0.19 m in front).
        P('Left', [mid[0] - 0.055, shL[1] - 0.245, mid[2] + 0.245], g['cross'], (0.5, -1.0, 0.6))
        P('Right', [mid[0] + 0.055, shR[1] - 0.215, mid[2] + 0.280], g['cross'], (-0.5, -1.0, 0.6))
    if g.get('pat', 0) > 0:
        P('Right', [shR[0] + 0.05, shR[1] - 0.48 + 0.05 * g.get('patv', 0.0), shR[2] + 0.48], g['pat'], (-1.0, 0.0, -0.4))
    if g.get('chin', 0) > 0:
        P('Right', [hd[0] - 0.03, hd[1] - 0.17, hd[2] + 0.17], g['chin'], (-0.5, -1.0, 0.2)); head_tilt(tgt, Ml, 12 * g['chin'])
    if g.get('push', 0) > 0:
        P('Right', [shR[0] + 0.02, shR[1] - 0.05, shR[2] + 0.62], g['push'], (-1.0, -1.0, 0.0))
        P('Left', [shL[0] - 0.02, shL[1] - 0.05, shL[2] + 0.62], g['push'], (1.0, -1.0, 0.0))
    for side, key in (('Right', 'reachR'), ('Left', 'reachL')):        # reach a world point
        if key in g and g[key][1] > 0:
            pw, w_ = g[key][:2]; pole = g[key][2] if len(g[key]) > 2 else (0.0, -1.0, -0.6)
            arm_ik(tgt, Ml, side, toM(pw), w_, pole)
    for side, key, sx in (('Right', 'ear', -1.0), ('Left', 'earL', 1.0)):   # v12: a phone to the ear - wrist beside the jaw, elbow down and in
        if g.get(key, 0) > 0:
            P(side, [hd[0] + sx * 0.125, hd[1] + 0.005, hd[2] + 0.035], g[key], (sx * 0.30, -1.0, 0.10))
    for side, key, sx in (('Right', 'chestR', -1.0), ('Left', 'chestL', 1.0)):  # v12: a hand held in front of the chest (holding something up to look at / to show)
        if g.get(key, 0) > 0:
            dx, dy, dz = g.get(key + '_at', (0.07, -0.33, 0.30))
            P(side, [mid[0] + sx * dx, hd[1] + dy, mid[2] + dz], g[key], (sx * 0.9, -1.0, -0.3))
    if g.get('look', 0): head_tilt(tgt, Ml, g['look'])
    if g.get('yaw', 0): head_tilt(tgt, Ml, 0.0, yaw_deg=g['yaw'])
    # v12 hands that hold: the object is attached to the hand's grip point, the fingers close on its real surface
    held_m, grip_stats = {}, []
    if hold:
        import grips as GR
        G_ = tgt.world(Ml); fr_ = body_frame(tgt, Ml); nm_ = tgt.names
        ctx = dict(up=fr_[4], fw=fr_[3], lt=fr_[2], head=G_[nm_.index('Head')][:3, 3] + fr_[4] * 0.10, sc=sc, toM=toM,
                   chest=(G_[nm_.index('RightArm')][:3, 3] + G_[nm_.index('LeftArm')][:3, 3]) / 2,
                   dirM=lambda d: R0.T @ np.asarray(d, float), rotM=lambda Rw: R0.T @ np.asarray(Rw, float))
        for key_ in ('both', 'R', 'L'):
            if hold.get(key_): GR.apply_hold(tgt, Ml, key_, hold[key_], ctx, held_m, grip_stats, arm_ik, _finger_axes(tgt))
    # fingers: relaxed by default; gestures that hold or point pick their own (g['handR'] / g['handL'] override)
    autoR = 'fist' if g.get('fist', 0) > 0.5 else 'point' if g.get('point', 0) > 0.5 else 'hold' if g.get('phone', 0) > 0.5 else 'relaxed'
    autoL = 'grip' if g.get('carry', 0) > 0.5 else 'relaxed'
    _hs = {st_['side'] for st_ in grip_stats}                # hands that hold something were posed by the grip
    if 'Right' not in _hs: pose_fingers(tgt, Ml, 'Right', g.get('handR', autoR))
    if 'Left' not in _hs: pose_fingers(tgt, Ml, 'Left', g.get('handL', autoL))
    gm = _gmod(model, v)
    parts = [p for p in tgt.pose(Ml=Ml, gmod=gm) if p['node'] not in HIDE and p['node'] not in v['hide']]
    if CASUAL:
        info = _top_keep(model, tgt)
        for i_, p_ in enumerate(list(parts)):
            if p_['node'] == 'Wolf3D_Outfit_Top' and 'top' in info and len(info['keep']) == len(p_['tris']):
                q_ = _smooth_top(p_, info); q_['tris'] = p_['tris'][info['keep']]; parts[i_] = q_
            if p_['node'] == 'Wolf3D_Head' and 'hair_short' in v['acc'] and 'hair' in info and len(info['hair']) == len(p_['tris']):
                nrm = p_['normals'] / (np.linalg.norm(p_['normals'], axis=1, keepdims=True) + 1e-9)
                parts.append(dict(verts=p_['verts'] + nrm * 0.011, normals=nrm, tris=p_['tris'][info['hair']], mat='', node='acc_hair', dom=None))
                q_ = dict(p_); q_['tris'] = p_['tris'][~info['hair']]; parts[i_] = q_      # v9: no scalp under the hair (it flickered through at a distance)
    Gf = tgt.world(Ml)
    if v['acc']: parts += _accessories(model, gm(Gf), v, nm)
    hands = {'R': Gf[nm.index('RightHand')][:3, 3], 'L': Gf[nm.index('LeftHand')][:3, 3], 'head': Gf[nm.index('Head')][:3, 3]}
    R = LIE if lie else roty((-90 - turn) if face < 0 else (90 + turn))
    off = off0.copy()
    labs = [np.full(len(p['tris']), GARMENT.get(p['node'], 0)) for p in parts]
    if CASUAL and DT_ON:
        if v['stoop']: labs = [np.where(l == 4, 8, l) for l in labs]
        for i_, p_ in enumerate(parts):
            if p_['node'] == 'Wolf3D_Outfit_Footwear' and 'sole' in info and len(info['sole']) == len(p_['tris']): labs[i_][info['sole']] = 7
    if v.get('outfit'):                                  # v12.2: the person's own clothes (storyboard cast)
        import outfits as OF
        ep_, el_ = OF.dress(model, tgt, parts, labs, gm(Gf), v)
        for q_, l_ in zip(ep_, el_): parts.append(q_); labs.append(l_ if isinstance(l_, np.ndarray) else np.full(len(q_['tris']), l_))
    # v12: every finger is its own part of the drawing (palm 50 / 60, fingers 51-55 / 61-65), so fingers that lie
    # side by side or wrap an object get their own pencil lines instead of merging into one pale shape
    for i_, p_ in enumerate(parts):
        if p_.get('dom') is None or GARMENT.get(p_['node'], 0) != 0: continue
        dm_ = np.array(p_['dom'])[p_['tris']]
        for side_, base_ in (('Right', 50), ('Left', 60)):
            hk_ = np.char.find(dm_.astype(str), side_ + 'Hand') >= 0
            if not hk_.any(): continue
            lab_ = labs[i_]; lab_[hk_.sum(1) >= 2] = base_
            for k_, fg_ in enumerate(('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')):
                fk_ = np.zeros(dm_.shape, bool)
                for j_ in ((2, 3, 4) if fg_ == 'Thumb' else (1, 2, 3, 4)): fk_ |= dm_ == side_ + 'Hand%s%d' % (fg_, j_)
                lab_[fk_.sum(1) >= 2] = base_ + 1 + k_
    arm = None
    if split_arm:
        arm_parts, body_parts, arm_l, body_l = [], [], [], []
        for p, l in zip(parts, labs):
            dom = np.array(p['dom'])[p['tris'][:, 0]] if p.get('dom') is not None else None
            if dom is None:
                body_parts.append(p); body_l.append(l); continue
            sel = np.array([(split_side + 'Arm' in d) or (split_side + 'ForeArm' in d) or (split_side + 'Hand' in d) for d in dom])
            for keep, P_, L_ in ((sel, arm_parts, arm_l), (~sel, body_parts, body_l)):
                if keep.any():
                    q = dict(p); q['tris'] = p['tris'][keep]; P_.append(q); L_.append(l[keep])
        V, N, T, _ = to_world(arm_parts, R=R, scale=100 * sc, offset=off); arm = (V, N, T, np.concatenate(arm_l))
        parts, labs = body_parts, body_l
    V, N, T, _ = to_world(parts, R=R, scale=100 * sc, offset=off)
    W = lambda p: (R @ np.asarray(p)) * 100 * sc + off
    Gj = gm(Gf)
    joints = {b: W(Gj[nm.index(b)][:3, 3]) for b in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'RightArm', 'RightForeArm',
                                                      'RightHand', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightUpLeg', 'RightLeg', 'RightFoot',
                                                      'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'RightToeBase', 'LeftToeBase', 'RightHandMiddle1', 'LeftHandMiddle1', 'RightShoulder', 'LeftShoulder') if b in nm}
    tex = None
    if DT_ON:                                        # v10: surface detail maps, cloth folds and drawn hair ride on the mesh
        ih_ = nm.index('Head'); Ah_ = Gj[ih_] @ np.linalg.inv(_rest(model)['G'][ih_])
        headM = (lambda q: ((q @ Ah_[:3, :3].T + Ah_[:3, 3]) @ R.T) * 100 * sc + off) if 'Wolf3D_Head' not in v['hide'] else None
        tex = _tex(tgt, parts, R, joints, sc, who, headM=headM)
        if arm is not None: arm = (MeshV(arm[0], tex=_tex(tgt, arm_parts, R, joints, sc, who, hair=False)),) + tuple(arm[1:])
    domv = None
    if not split_arm:
        try: domv = np.concatenate([np.array(p['dom']) if p.get('dom') is not None else np.full(len(p['verts']), '') for p in parts])
        except Exception: domv = None
    I_all = np.concatenate(labs)
    # v12: what the hands hold joins the person's own drawing (one mesh: fingers in front of and behind it overlap for real)
    held = {}; style = None
    base_style = AC.MAN_STYLE
    if v.get('outfit'):
        import outfits as OF
        base_style = OF.style(v, AC.MAN_STYLE); style = base_style
    nb_ = len(V)                                             # the person's own vertices end here (held objects follow)
    if held_m:
        import objects as OBJ
        style = dict(base_style)
        for key_, (ob_, Ro_, po_) in held_m.items():
            if any(o_.mesh0 is ob_.mesh0 and np.allclose(o_.c, R @ (po_ * 100 * sc) + off) for o_ in held.values()): held[key_] = [o_ for o_ in held.values() if o_.mesh0 is ob_.mesh0][0]; continue
            ow = ob_.at(R @ (po_ * 100 * sc) + off, R @ Ro_); held[key_] = ow
            Vo, No, To, Io = ow.mesh
            T = np.vstack([T, To + len(V)]); V = np.vstack([np.asarray(V), Vo]); N = np.vstack([N, No]); I_all = np.concatenate([I_all, Io + LSHIFT])
            if tex is not None:
                tex['UV'] = np.vstack([tex['UV'], np.zeros((len(Vo), 2))]); tex['TG'] = np.vstack([tex['TG'], np.zeros((len(Vo), 4))]); tex['TI'] = np.concatenate([tex['TI'], np.full(len(To), -1)])
            if domv is not None: domv = np.concatenate([domv, np.full(len(Vo), 'Prop')])
            for k_, st_ in ob_.style.items(): style[LSHIFT + k_] = st_
    for st_ in grip_stats:                                   # where each held object is in the world (the inspector's GRIP check follows it)
        if st_['key'] in held: st_['ow'] = np.asarray(held[st_['key']].c, float).copy()
        h_ = (hold or {}).get(st_['key']) or {}
        if st_['key'] in held and h_.get('rest') is not None and h_.get('obj') is not None:      # v12: a thing picked up from / put down on a surface never goes below where it rests (through the table)
            try:
                st_['rest_low'] = float(np.asarray(h_['obj'].at(*h_['rest']).mesh[0])[:, 1].min()); st_['low'] = float(np.asarray(held[st_['key']].mesh[0])[:, 1].min())
            except Exception: pass
    if held and grip_stats and domv is not None:
        # v12.2: how deep each held object goes into the person's body or clothes (not the hands, which hold it)
        try:
            import grips as GR_
            Vb = np.asarray(V)[:nb_]; dm = np.asarray(domv)[:nb_]
            keep = np.array(['Hand' not in str(s) and s != 'Prop' for s in dm]); Vb = Vb[keep]
            for st_ in grip_stats:
                o_ = held.get(st_['key'])
                if o_ is None or not o_.prims: continue
                Lc = (Vb - o_.c) @ o_.R
                ext = float(max(o_.size)) * 0.75 + 5.0
                near = np.abs(Lc).max(1) < ext
                st_['body'] = float(max(0.0, -GR_.sdf(o_.prims, Lc[near]).min())) if near.any() else 0.0
        except Exception: pass
    if tex is not None: V = MeshV(V, tex=tex)
    return dict(V=V, N=N, T=T, I=I_all, hands={k: W(v) for k, v in hands.items()}, arm=arm, R=R, off=off,
                joints=joints, domv=domv, held=held, grips=grip_stats, style=style or AC.MAN_STYLE)

def item(r, layer, tag, **kw):
    """v12: a person (and whatever they hold) as one drawable item. Use instead of building the dict by hand:
    the held objects' screens and printed details are drawn with it, hidden wherever a finger is in front."""
    d = dict(layer=layer, V=r['V'], N=r['N'], T=r['T'], I=r['I'], style=r.get('style') or AC.MAN_STYLE, tag=tag, quiet=(0,), crease=60, minlen=16, cache={})
    d.update(kw); user = d.get('post')
    def post(ink, cam, d=d):
        done = []
        for o in (r.get('held') or {}).values():
            if any(o is x for x in done): continue
            done.append(o); o.details(ink, cam, d['cache'].get(d['tag']), tag=d['tag'], shift=LSHIFT)
        if user: user(ink, cam)
    d['post'] = post
    return d

# ---------------- the general: the Soldier model (helmet, armour) with its own idle
GEN_STYLE = {0: dict(tone=0.22, hatch=(1.0, 4.4, 0.45)), 1: dict(tone=0.55, hatch=(0.4, 2.8, 0.7))}
def general(t, x, z, face=1.0, turn=25.0, g=None):
    m = M('Soldier'); Ml = m.local('Idle', t % m.anims['Idle']); g = g or {}
    G = m.world(Ml); nm = m.names; pre = 'mixamorig:'
    # Soldier model space is scaled: work in its world units
    hd = G[nm.index(pre + 'Head')][:3, 3]; shR = G[nm.index(pre + 'RightArm')][:3, 3]; shL = G[nm.index(pre + 'LeftArm')][:3, 3]
    mid = (shR + shL) / 2; u = np.linalg.norm(hd - mid) / 0.30          # metres -> model units
    if g.get('clap', 0) > 0:
        sep = (0.02 + 0.16 * g.get('open', 0.5)) * u
        fwd = np.array([0, 0, 1.0]) * 0.36 * u
        arm_ik(m, Ml, 'Right', mid + np.array([-sep, -0.22 * u, 0]) + fwd, g['clap'], (-1.0, -1.0, 0.0), pre=pre)
        arm_ik(m, Ml, 'Left', mid + np.array([sep, -0.22 * u, 0]) + fwd, g['clap'], (1.0, -1.0, 0.0), pre=pre)
    if g.get('nod', 0): head_tilt(m, Ml, g['nod'], bone=pre + 'Head')
    parts = m.pose(Ml=Ml)
    labs = [np.full(len(p['tris']), 1 if 'visor' in p['node'].lower() else 0) for p in parts]
    V, N, T, _ = to_world(parts, R=roty((90 if face > 0 else -90) - turn * face), scale=100, offset=(x, 0, z))
    G2 = m.world(Ml)
    return dict(V=V, N=N, T=T, I=np.concatenate(labs))


def walk_track(t, t_go, t_stop, x0, direction=1.0, who='man', ramp_in=0.4, ramp_out=0.3, speed=1.0):
    """v11: a walk that starts and stops like a person (speeds up over ramp_in, slows over ramp_out) with the feet
    matching the ground the whole time. Returns (x, walk_phase, walk_weight): use
        x, ph, w = A2.walk_track(t, 2.0, 4.5, -100)
        r = A2.man('idle', t, x, z, face=1, blend=('walk', ph, w))
    (walk_weight blends the walk in and out, walk_phase keeps the steps in step with the distance travelled)"""
    v_full = walk_speed(who) * speed
    def v_at(s):
        a = min(max((s - t_go) / ramp_in, 0.0), 1.0); b = min(max((t_stop - s) / ramp_out, 0.0), 1.0)
        a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b)
        return v_full * min(a, b) if t_go <= s <= t_stop else 0.0
    n = max(2, int((min(t, t_stop) - t_go) * 96))
    if t <= t_go: return x0, 0.0, 0.0
    ss = np.linspace(t_go, min(t, t_stop), n); vs = np.array([v_at(s) for s in ss])
    dist = float(np.trapezoid(vs, ss)) if hasattr(np, 'trapezoid') else float(np.trapz(vs, ss))
    phase = dist / walk_speed(who)                        # the walk clip covers walk_speed cm per second of clip
    return x0 + direction * dist, phase, (v_at(t) / v_full if v_full > 0 else 0.0)
