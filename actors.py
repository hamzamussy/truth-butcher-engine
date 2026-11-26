"""actors.py - the free GitHub models, posed and labelled for draw3d (world cm)."""
import os
import math, numpy as np
from gltfmesh import Model, retarget_dir
from draw3d import to_world, roty

_C = {}
def M(name):
    if name not in _C: _C[name] = Model(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', '%s.glb' % name))
    return _C[name]

# ---------------- the man (Ready Player Me avatar driven by the Xbot's Mixamo motions)
HIDE = ('EyeLeft', 'EyeRight', 'Wolf3D_Teeth', 'Wolf3D_Beard')
GARMENT = {'Wolf3D_Outfit_Top': 1, 'Wolf3D_Outfit_Bottom': 2, 'Wolf3D_Outfit_Footwear': 3, 'Wolf3D_Headwear': 4, 'Wolf3D_Head': 0, 'Wolf3D_Body': 0}
MAN_STYLE = {0: dict(tone=0.0, hatch=None), 1: dict(tone=0.24, hatch=(0.95, 5.0, 0.42)), 2: dict(tone=0.15, hatch=(1.5, 4.6, 0.38)),
             3: dict(tone=0.50, hatch=(0.3, 2.8, 0.8)), 4: dict(tone=0.46, hatch=(2.3, 3.0, 0.7))}

def man(anim, t, x, z, face=-1.0, turn=0.0, blend=None):
    """face -1 walks toward -x; turn rotates toward the camera (deg)"""
    Ml = retarget_dir(M('Xbot'), M('readyplayer.me'), anim, t, src2=blend[:2] if blend else None, k2=blend[2] if blend else 0.0)
    parts = [p for p in M('readyplayer.me').pose(Ml=Ml) if p['node'] not in HIDE]
    labs = [np.full(len(p['tris']), GARMENT.get(p['node'], 0)) for p in parts]
    ry = (-90 if face < 0 else 90) + (turn if face < 0 else -turn)
    V, N, T, _ = to_world(parts, R=roty(ry), scale=100, offset=(x, 0, z))
    return V, N, T, np.concatenate(labs)

# ---------------- the dog (Khronos fox, walking / surveying)
DOG_STYLE = {0: dict(tone=0.14, hatch=(1.0, 4.5, 0.4))}
def dog(anim, t, x, z, face=-1.0, height=55.0):
    m = M('Fox'); parts = m.pose(anim, t)
    lo = np.vstack([p['verts'] for p in parts]).min(0); hi = np.vstack([p['verts'] for p in parts]).max(0)
    s = height / max(hi[1] - lo[1], 1e-6)
    V, N, T, I = to_world(parts, R=roty(-90 if face < 0 else 90), scale=s, offset=(x, -lo[1] * s, z))
    return V, N, T, np.zeros(len(T), int)

# ---------------- ground shadows: every vertex projected onto y=0 along the light
SUN = np.array([-0.45, 1.0, -0.35]); SUN /= np.linalg.norm(SUN)
def shadow_polys(cam, V, T, step=3):
    k = V[:, 1:2] / SUN[1]
    G = V - k * SUN[None, :]; G[:, 1] = 0.0
    xy = cam.proj(G)[0]
    return xy[T[::step]].astype(np.int32)

# ---------------- coded gestures layered on the captured motion (model space: metres, faces +z)
from gltfmesh import _align
def _world(model, Ml): return model.world(Ml)

def _set_world_rot(model, Ml, i, Rw):
    G = model.world(Ml); p = model.parent[i]
    W = G[i].copy(); sc = np.linalg.norm(W[:3, :3], axis=0); W[:3, :3] = Rw * sc[None, :]
    Ml[i] = np.linalg.inv(G[p]) @ W if p >= 0 else W

def _rot_of(M):
    R = M[:3, :3]; return R / np.linalg.norm(R, axis=0)[None, :]

def arm_ik(model, Ml, side, target, w, pole=(0.0, -1.0, -0.6)):
    """move one hand toward `target` (model space) with weight w, elbow bending toward `pole`"""
    if w <= 0: return
    n = model.names
    a, b, c = n.index(side + 'Arm'), n.index(side + 'ForeArm'), n.index(side + 'Hand')
    G = model.world(Ml)
    S, E, H = G[a][:3, 3], G[b][:3, 3], G[c][:3, 3]
    L1, L2 = np.linalg.norm(E - S), np.linalg.norm(H - E)
    T = H + (np.asarray(target, float) - H) * w
    dvec = T - S; dist = min(np.linalg.norm(dvec), (L1 + L2) * 0.999); dirn = dvec / (np.linalg.norm(dvec) + 1e-9)
    pole = np.asarray(pole, float); pole = pole - dirn * (pole @ dirn); pole /= (np.linalg.norm(pole) + 1e-9)
    x = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist); h = np.sqrt(max(L1 * L1 - x * x, 0))
    E2 = S + dirn * x + pole * h; H2 = S + dirn * dist
    _set_world_rot(model, Ml, a, _align(E - S, E2 - S) @ _rot_of(G[a]))
    G = model.world(Ml)
    _set_world_rot(model, Ml, b, _align(G[c][:3, 3] - G[b][:3, 3], H2 - G[b][:3, 3]) @ _rot_of(G[b]))

def head_tilt(model, Ml, pitch_deg, yaw_deg=0.0, bone='Head'):
    if abs(pitch_deg) < 1e-3 and abs(yaw_deg) < 1e-3: return
    i = model.names.index(bone); G = model.world(Ml)
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])     # +pitch = chin down (faces +z)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    _set_world_rot(model, Ml, i, Ry @ Rx @ _rot_of(G[i]))

def man_gest(anim, t, x, z, face=-1.0, turn=0.0, blend=None, g=None, y0=0.0):
    """like man(), plus coded gestures g = dict(phone=w, point=w, facepalm=w, look=deg)"""
    src, tgt = M('Xbot'), M('readyplayer.me')
    Ml = retarget_dir(src, tgt, anim, t, src2=blend[:2] if blend else None, k2=blend[2] if blend else 0.0)
    g = g or {}
    G = tgt.world(Ml); hd = G[tgt.names.index('Head')][:3, 3]; sh = G[tgt.names.index('RightArm')][:3, 3]
    phone_pos = None
    if g.get('phone', 0) > 0:
        tgtp = np.array([sh[0] + 0.10, hd[1] - 0.38, hd[2] + 0.30])
        arm_ik(tgt, Ml, 'Right', tgtp, g['phone'], pole=(-0.3, -1.0, -0.4))
        head_tilt(tgt, Ml, 32 * g['phone'], bone='Head'); head_tilt(tgt, Ml, 10 * g['phone'], bone='Neck')
    if g.get('point', 0) > 0:
        arm_ik(tgt, Ml, 'Right', np.array([sh[0] - 0.05, sh[1] + 0.06, sh[2] + 0.70]), g['point'], pole=(0.0, -1.0, 0.0))
    if g.get('facepalm', 0) > 0:
        arm_ik(tgt, Ml, 'Right', np.array([hd[0] - 0.02, hd[1] + 0.04, hd[2] + 0.13]), g['facepalm'], pole=(-0.6, -1.0, 0.3))
        head_tilt(tgt, Ml, 22 * g['facepalm'], bone='Head')
    if g.get('look', 0): head_tilt(tgt, Ml, g['look'], bone='Head')
    parts = [p for p in tgt.pose(Ml=Ml) if p['node'] not in HIDE]
    labs = [np.full(len(p['tris']), GARMENT.get(p['node'], 0)) for p in parts]
    ry = (-90 if face < 0 else 90) + (turn if face < 0 else -turn)
    R = roty(ry)
    V, N, T, _ = to_world(parts, R=R, scale=100, offset=(x, y0, z))
    I = np.concatenate(labs)
    if g.get('phone', 0) > 0.3:          # a phone in the right hand
        Gp = tgt.world(Ml); hp = Gp[tgt.names.index('RightHand')][:3, 3]
        c = hp + np.array([0.02, 0.06, 0.03])
        sz = np.array([0.035, 0.075, 0.005])
        cube = np.array([[sx, sy, sz_] for sx in (-1, 1) for sy in (-1, 1) for sz_ in (-1, 1)], float) * sz
        tilt = np.radians(-35); Rt = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        Pc = (cube @ Rt.T + c) @ R.T * 100 + np.array([x, y0, z])
        F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        fn = np.cross(Pc[F[:, 1]] - Pc[F[:, 0]], Pc[F[:, 2]] - Pc[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True)
        Vp = Pc[F].reshape(-1, 3); Np_ = np.repeat(fn, 3, 0); Tp = np.arange(len(Vp)).reshape(-1, 3) + len(V)
        V = np.vstack([V, Vp]); N = np.vstack([N, Np_]); T = np.vstack([T, Tp]); I = np.concatenate([I, np.full(len(Tp), 3)])
    return V, N, T, I
