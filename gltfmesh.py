"""gltfmesh.py - minimal glTF/GLB loader with node animation and skinning (numpy only).

  M = Model('Xbot.glb')
  M.anims -> {name: duration}
  parts = M.pose(anim='walk', t=0.5, extra={node_name: 4x4 local override})
      -> list of dict(verts=(n,3), normals=(n,3), tris=(m,3), mat=str, node=str)  in model units
"""
import numpy as np, pygltflib, math

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def trs(t, r, s):
    M = np.eye(4); M[:3, :3] = q2m(r) * np.asarray(s)[None, :]; M[:3, 3] = t
    return M

def slerp(a, b, k):
    d = float(np.dot(a, b))
    if d < 0: b = -b; d = -d
    if d > 0.9995:
        q = a + (b - a) * k; return q / np.linalg.norm(q)
    th = math.acos(d); s = math.sin(th)
    return (math.sin((1 - k) * th) * a + math.sin(k * th) * b) / s

class Model:
    def __init__(self, path):
        g = pygltflib.GLTF2().load(path)
        self.g = g; self.blob = g.binary_blob()
        n = len(g.nodes)
        self.parent = [-1] * n
        for i, nd in enumerate(g.nodes):
            for c in (nd.children or []): self.parent[c] = i
        self.names = [nd.name or 'node%d' % i for i, nd in enumerate(g.nodes)]
        self.base = []
        for nd in g.nodes:
            if nd.matrix:
                M = np.array(nd.matrix, float).reshape(4, 4).T
                t = M[:3, 3].copy(); s = np.linalg.norm(M[:3, :3], axis=0); R = M[:3, :3] / s
                # matrix -> quaternion
                tr = np.trace(R)
                if tr > 0:
                    S = math.sqrt(tr + 1) * 2; w = 0.25 * S; x = (R[2, 1] - R[1, 2]) / S; y = (R[0, 2] - R[2, 0]) / S; z = (R[1, 0] - R[0, 1]) / S
                else:
                    i = int(np.argmax(np.diag(R)))
                    if i == 0:
                        S = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / S; x = 0.25 * S; y = (R[0, 1] + R[1, 0]) / S; z = (R[0, 2] + R[2, 0]) / S
                    elif i == 1:
                        S = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / S; x = (R[0, 1] + R[1, 0]) / S; y = 0.25 * S; z = (R[1, 2] + R[2, 1]) / S
                    else:
                        S = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / S; x = (R[0, 2] + R[2, 0]) / S; y = (R[1, 2] + R[2, 1]) / S; z = 0.25 * S
                self.base.append([t, np.array([x, y, z, w]), s])
            else:
                self.base.append([np.array(nd.translation or [0, 0, 0], float), np.array(nd.rotation or [0, 0, 0, 1], float), np.array(nd.scale or [1, 1, 1], float)])
        self.anims = {}
        self._anim = {}
        for a in g.animations:
            chans = []; dur = 0.0
            for ch in a.channels:
                smp = a.samplers[ch.sampler]
                ti = self.acc(smp.input).reshape(-1); vo = self.acc(smp.output)
                vo = vo.reshape(len(ti), -1) if vo.size else vo
                chans.append((ch.target.node, ch.target.path, ti, vo)); dur = max(dur, float(ti[-1]))
            self.anims[a.name] = dur; self._anim[a.name] = chans
        self.mats = [m.name for m in g.materials]
        self._prims = {}

    def acc(self, i):
        a = self.g.accessors[i]
        if a.bufferView is None: return np.zeros((a.count, NC[a.type]), CT[a.componentType])
        bv = self.g.bufferViews[a.bufferView]
        dt = np.dtype(CT[a.componentType]); nc = NC[a.type]
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        stride = bv.byteStride or dt.itemsize * nc
        if stride == dt.itemsize * nc:
            arr = np.frombuffer(self.blob, dt, a.count * nc, off).reshape(a.count, nc)
        else:
            raw = np.frombuffer(self.blob, np.uint8, stride * (a.count - 1) + dt.itemsize * nc, off)
            arr = np.lib.stride_tricks.as_strided(raw, (a.count, dt.itemsize * nc), (stride, 1)).copy().view(dt).reshape(a.count, nc)
        arr = arr.astype(np.float64) if a.componentType == 5126 else arr
        if a.normalized and a.componentType != 5126:
            arr = arr.astype(np.float64) / np.iinfo(CT[a.componentType]).max
        return arr

    def image(self, tex_index):
        im = self.g.images[self.g.textures[tex_index].source]; bv = self.g.bufferViews[im.bufferView]
        import cv2
        return cv2.imdecode(np.frombuffer(self.blob, np.uint8, bv.byteLength, bv.byteOffset or 0), cv2.IMREAD_UNCHANGED)

    def normal_map(self, mat):
        """tangent-space normal map of a material as float (h, w, 3) in -1..1 (x right, y up, z out), or None"""
        key = ('nm', mat)
        if key not in self._prims:
            out = None
            for m in self.g.materials:
                if m.name == mat and m.normalTexture is not None:
                    im = self.image(m.normalTexture.index)[..., :3][..., ::-1].astype(np.float32) / 127.5 - 1.0     # BGR -> RGB = xyz
                    out = im
            self._prims[key] = out
        return self._prims[key]

    def prims(self, mi):
        if mi not in self._prims:
            out = []
            for p in self.g.meshes[mi].primitives:
                at = p.attributes
                dr = (p.extensions or {}).get('KHR_draco_mesh_compression')
                if dr:
                    import DracoPy
                    bv = self.g.bufferViews[dr['bufferView']]
                    raw = bytes(self.blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength])
                    dm = DracoPy.decode(raw)
                    P = np.asarray(dm.points, np.float64).reshape(-1, 3)
                    I = np.asarray(dm.faces, np.int64).reshape(-1, 3)
                    N = np.asarray(dm.normals, np.float64).reshape(-1, 3) if getattr(dm, 'normals', None) is not None and len(dm.normals) else None
                    out.append(dict(P=P, N=N, I=I, J=None, W=None, mat=self.mats[p.material] if p.material is not None else ''))
                    continue
                P = self.acc(at.POSITION).astype(np.float64)
                N = self.acc(at.NORMAL).astype(np.float64) if at.NORMAL is not None else None
                I = self.acc(p.indices).reshape(-1, 3).astype(np.int64) if p.indices is not None else np.arange(len(P)).reshape(-1, 3)
                J = self.acc(at.JOINTS_0).astype(np.int64) if at.JOINTS_0 is not None else None
                Wt = self.acc(at.WEIGHTS_0).astype(np.float64) if at.WEIGHTS_0 is not None else None
                UV = self.acc(at.TEXCOORD_0).astype(np.float64) if getattr(at, 'TEXCOORD_0', None) is not None else None
                TG = self.acc(at.TANGENT).astype(np.float64) if getattr(at, 'TANGENT', None) is not None else None
                out.append(dict(P=P, N=N, I=I, J=J, W=Wt, UV=UV, TG=TG, mat=self.mats[p.material] if p.material is not None else ''))
            self._prims[mi] = out
        return self._prims[mi]

    def local(self, anim, t, extra=None):
        L = [list(b) for b in self.base]
        if anim:
            for node, path, ti, vo in self._anim[anim]:
                if path not in ('translation', 'rotation', 'scale'): continue
                tt = t % max(float(ti[-1]), 1e-6) if len(ti) > 1 else 0.0
                if float(ti[-1]) < 0.2: tt = 0.0          # v11: a 'pose' clip (two keys a few frames apart) is a still pose - never cycle it (it jittered)
                k = int(np.searchsorted(ti, tt, side='right')) - 1
                k = min(max(k, 0), len(ti) - 1); k2 = min(k + 1, len(ti) - 1)
                u = 0.0 if k2 == k else (tt - ti[k]) / (ti[k2] - ti[k])
                if path == 'rotation': v = slerp(vo[k], vo[k2], u)
                else: v = vo[k] + (vo[k2] - vo[k]) * u
                L[node][{'translation': 0, 'rotation': 1, 'scale': 2}[path]] = np.asarray(v, float)
        M = [trs(*l) for l in L]
        if extra:
            for nm, X in extra.items():
                if nm in self.names: i = self.names.index(nm); M[i] = M[i] @ X
        return M

    def world(self, Ml):
        n = len(Ml); G = [None] * n
        def gw(i):
            if G[i] is None: G[i] = Ml[i] if self.parent[i] < 0 else gw(self.parent[i]) @ Ml[i]
            return G[i]
        for i in range(n): gw(i)
        return G

    def pose(self, anim=None, t=0.0, extra=None, blend=None, Ml=None, gmod=None):
        """blend=(anim2, t2, k): mix two animations per node (k=0 -> first)"""
        if Ml is not None:
            pass
        elif blend:
            A = self.local(anim, t); B = self.local(blend[0], blend[1]); k = blend[2]
            Ml = []
            for a, b in zip(A, B):
                ta, tb = a[:3, 3], b[:3, 3]
                Ml.append(a * (1 - k) + b * k)          # cheap matrix blend (fine for small differences)
                Ml[-1][:3, 3] = ta * (1 - k) + tb * k
            if extra:
                for nm, X in extra.items():
                    if nm in self.names: i = self.names.index(nm); Ml[i] = Ml[i] @ X
        else:
            Ml = self.local(anim, t, extra)
        G = self.world(Ml)
        if gmod is not None: G = gmod(G)              # body-shape changes applied to the posed skeleton
        parts = []
        for ni, nd in enumerate(self.g.nodes):
            if nd.mesh is None: continue
            for pr in self.prims(nd.mesh):
                P, N = pr['P'], pr['N']
                if nd.skin is not None and pr['J'] is not None:
                    sk = self.g.skins[nd.skin]
                    ibm = self.acc(sk.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
                    JM = np.stack([G[j] @ ibm[k] for k, j in enumerate(sk.joints)])       # (nj,4,4)
                    Wt = pr['W'] / np.maximum(pr['W'].sum(1, keepdims=True), 1e-9)
                    Mv = np.einsum('vk,vkij->vij', Wt, JM[pr['J']])                     # (n,4,4)
                    dom = np.array(sk.joints)[pr['J'][np.arange(len(Wt)), Wt.argmax(1)]]
                    V = np.einsum('vij,vj->vi', Mv[:, :3, :3], P) + Mv[:, :3, 3]
                    Nn = np.einsum('vij,vj->vi', Mv[:, :3, :3], N) if N is not None else None
                    Tg = np.einsum('vij,vj->vi', Mv[:, :3, :3], pr['TG'][:, :3]) if pr.get('TG') is not None else None
                else:
                    M = G[ni]; V = P @ M[:3, :3].T + M[:3, 3]; dom = None
                    Nn = N @ M[:3, :3].T if N is not None else None
                    Tg = pr['TG'][:, :3] @ M[:3, :3].T if pr.get('TG') is not None else None
                if Nn is not None: Nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
                if Tg is not None: Tg = np.c_[Tg / np.maximum(np.linalg.norm(Tg, axis=1, keepdims=True), 1e-9), pr['TG'][:, 3]]
                parts.append(dict(verts=V, normals=Nn, tris=pr['I'], mat=pr['mat'], node=self.names[ni], uv=pr.get('UV'), tangent=Tg,
                                  dom=[self.names[j] for j in dom] if dom is not None else None, G=G))
        return parts

def bounds(parts):
    V = np.vstack([p['verts'] for p in parts]); return V.min(0), V.max(0)

def _rot_of(M):
    R = M[:3, :3]; s = np.linalg.norm(R, axis=0); return R / s

def retarget(src, tgt, anim, t, name_map=lambda n: n.replace('mixamorig:', ''), src2=None, k2=0.0, extra=None):
    """local matrices for `tgt` that reproduce `src`'s animation: world-space rotation deltas from the
    T-pose, hips translation scaled by leg length. src2=(anim2, t2) blends a second animation by k2."""
    Gs0 = src.world(src.local(None, 0.0))
    Ls = src.local(anim, t)
    if src2 is not None and k2 > 0:
        L2 = src.local(src2[0], src2[1])
        Ls = [_blend(a, b, k2) for a, b in zip(Ls, L2)]
    Gs = src.world(Ls)
    Lt0 = tgt.local(None, 0.0); Gt0 = tgt.world(Lt0)
    sidx = {name_map(n): i for i, n in enumerate(src.names)}
    n = len(tgt.names)
    Gt = [None] * n
    hips_s = sidx.get('Hips'); hips_t = tgt.names.index('Hips') if 'Hips' in tgt.names else None
    hs0 = Gs0[hips_s][:3, 3]; ht0 = Gt0[hips_t][:3, 3]
    scale = ht0[1] / max(hs0[1], 1e-6)
    def gw(i):
        if Gt[i] is not None: return Gt[i]
        p = tgt.parent[i]
        PG = gw(p) if p >= 0 else np.eye(4)
        nm = tgt.names[i]
        if nm in sidx:
            j = sidx[nm]
            D = _rot_of(Gs[j]) @ _rot_of(Gs0[j]).T
            Rw = D @ _rot_of(Gt0[i])
            # keep the target's own bone offset (from its rest), rotated by the parent's current pose
            M = np.eye(4); M[:3, :3] = Rw * np.linalg.norm(Gt0[i][:3, :3], axis=0)[None, :]
            if i == hips_t:
                M[:3, 3] = ht0 + (Gs[j][:3, 3] - hs0) * scale
            else:
                M[:3, 3] = (PG @ Lt0[i])[:3, 3]
            Gt[i] = M
        else:
            Gt[i] = PG @ Lt0[i]
        return Gt[i]
    for i in range(n): gw(i)
    # back to local matrices
    Ml = []
    for i in range(n):
        p = tgt.parent[i]
        Ml.append(np.linalg.inv(Gt[p]) @ Gt[i] if p >= 0 else Gt[i])
    if extra:
        for nm, X in extra.items():
            if nm in tgt.names: i = tgt.names.index(nm); Ml[i] = Ml[i] @ X
    return Ml

def _blend(a, b, k):
    """blend two local TRS matrices (rotation by slerp of their quaternions)"""
    def m2q(R):
        tr = np.trace(R)
        if tr > 0:
            S = math.sqrt(tr + 1) * 2; return np.array([(R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S, 0.25 * S])
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            S = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S, (R[2, 1] - R[1, 2]) / S])
        if i == 1:
            S = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S, (R[0, 2] - R[2, 0]) / S])
        S = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S, (R[1, 0] - R[0, 1]) / S])
    sa = np.linalg.norm(a[:3, :3], axis=0); sb = np.linalg.norm(b[:3, :3], axis=0)
    q = slerp(m2q(a[:3, :3] / sa), m2q(b[:3, :3] / sb), k)
    M = trs(a[:3, 3] * (1 - k) + b[:3, 3] * k, q, sa * (1 - k) + sb * k)
    return M

def _align(a, b):
    """rotation matrix turning unit vector a onto unit vector b"""
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -0.9999:
        ax = np.cross(a, [1, 0, 0]); ax = ax if np.linalg.norm(ax) > 1e-6 else np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax); return 2 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

def retarget_dir(src, tgt, anim, t, name_map=lambda n: n.replace('mixamorig:', ''), src2=None, k2=0.0, extra=None, delta=()):
    """retarget by matching bone directions (works when the two rest poses differ, e.g. T vs A pose)"""
    Ls = src.local(anim, t)
    if src2 is not None and k2 > 0:
        L2 = src.local(src2[0], src2[1]); Ls = [_blend(a, b, k2) for a, b in zip(Ls, L2)]
    Gs = src.world(Ls); Gs0 = src.world(src.local(None, 0.0))
    Lt0 = tgt.local(None, 0.0); Gt0 = tgt.world(Lt0)
    sidx = {name_map(n): i for i, n in enumerate(src.names)}
    n = len(tgt.names)
    kids = [[] for _ in range(n)]
    for i, p in enumerate(tgt.parent):
        if p >= 0: kids[p].append(i)
    def main_child(i):
        cand = [c for c in kids[i] if tgt.names[c] in sidx]
        if not cand: return None
        pri = ['Spine', 'Neck', 'Head', 'Arm', 'ForeArm', 'Hand', 'Leg', 'Foot', 'ToeBase', 'Middle1']
        for key in pri:
            for c in cand:
                if tgt.names[c].endswith(key) and not tgt.names[c].endswith('UpLeg' if key == 'Leg' and 'Up' in tgt.names[i] else 'zz'): return c
        return cand[0]
    hips_t = tgt.names.index('Hips'); hs0 = Gs0[sidx['Hips']][:3, 3]; ht0 = Gt0[hips_t][:3, 3]
    scale = ht0[1] / max(hs0[1], 1e-6)
    Gt = [None] * n
    order = []
    def visit(i):
        order.append(i)
        for c in kids[i]: visit(c)
    for i in range(n):
        if tgt.parent[i] < 0: visit(i)
    for i in order:
        p = tgt.parent[i]
        PG = Gt[p] if p >= 0 else np.eye(4)
        cur = PG @ Lt0[i]
        nm = tgt.names[i]
        if nm in sidx:
            j = sidx[nm]
            if i == hips_t:
                D = _rot_of(Gs[j]) @ _rot_of(Gs0[j]).T
                R = D @ _rot_of(Gt0[i])
                cur = cur.copy(); sc_ = np.linalg.norm(cur[:3, :3], axis=0)
                cur[:3, :3] = R * sc_[None, :]; cur[:3, 3] = ht0 + (Gs[j][:3, 3] - hs0) * scale
            elif nm in delta:                   # copy the joint's whole turn (head: nods and turns, not just its direction)
                D = _rot_of(Gs[j]) @ _rot_of(Gs0[j]).T
                cur = cur.copy(); sc_ = np.linalg.norm(cur[:3, :3], axis=0)
                cur[:3, :3] = (D @ _rot_of(Gt0[i])) * sc_[None, :]
            else:
                c = main_child(i)
                if c is not None and tgt.names[c] in sidx:
                    jc = sidx[tgt.names[c]]
                    want = Gs[jc][:3, 3] - Gs[j][:3, 3]
                    have = (cur @ Lt0[c])[:3, 3] - cur[:3, 3]
                    if np.linalg.norm(want) > 1e-6 and np.linalg.norm(have) > 1e-6:
                        Q = _align(have, want)
                        cur = cur.copy(); cur[:3, :3] = Q @ cur[:3, :3]
        Gt[i] = cur
    Ml = []
    for i in range(n):
        p = tgt.parent[i]
        Ml.append(np.linalg.inv(Gt[p]) @ Gt[i] if p >= 0 else Gt[i])
    if extra:
        for nm, X in extra.items():
            if nm in tgt.names: i = tgt.names.index(nm); Ml[i] = Ml[i] @ X
    return Ml
