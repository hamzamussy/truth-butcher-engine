"""mocap.py - real recorded human movement (CMU Graphics Lab motion capture library, free for commercial use) on our
people. A clip is a stretch of one recording:

    A2.man('mc:18_08:2.0:6.5', t, x, z, ...)          # recording 18_08 from 2.0 s to 6.5 s, t = seconds into the clip
    A2.man('mc:talk', t, ...)                          # a named clip from CLIPS below

Options after the times: ':loop' repeats the stretch, ':travel' keeps the walking travel (default: in place, the
figure stays where man() puts it), ':mirror' swaps left and right. Every clip is turned so the person faces the same
way as our stock movements at its start, so face/turn in man() work exactly as before.
Recordings live in scene/mocap/*.bvh (fetched once from the CMU library's BVH release; see fetch()).
"""
import os, re, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, 'mocap')

# CMU joint -> our figure's joint (the figure has one more spine joint; the hands follow the forearm, fingers are
# posed by the engine: the recorded hands/fingers are too noisy to use)
NAME = {'Hips': 'Hips', 'LowerBack': 'Spine', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Neck': 'Neck', 'Head': 'Head',
        'LeftShoulder': 'LeftShoulder', 'LeftArm': 'LeftArm', 'LeftForeArm': 'LeftForeArm', 'LeftHand': 'LeftHand',
        'RightShoulder': 'RightShoulder', 'RightArm': 'RightArm', 'RightForeArm': 'RightForeArm', 'RightHand': 'RightHand',
        'LeftUpLeg': 'LeftUpLeg', 'LeftLeg': 'LeftLeg', 'LeftFoot': 'LeftFoot', 'LeftToeBase': 'LeftToeBase',
        'RightUpLeg': 'RightUpLeg', 'RightLeg': 'RightLeg', 'RightFoot': 'RightFoot', 'RightToeBase': 'RightToeBase'}

# named clips: (recording, start s, end s, options). Checked frame by frame in the movement inspector before listing.
CLIPS = {
    'argue': ('18_10', 3.0, 12.0, ()),        # angry argument, big arm movement (the mirror reflection, v11 test)
}

def _rx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def _ry(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def _rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
_ROT = {'X': _rx, 'Y': _ry, 'Z': _rz}

class BVH:
    def __init__(self, path):
        txt = open(path).read().split('MOTION')
        hier, mot = txt[0], txt[1]
        self.names, self.parent, self.offset, self.chans = [], [], [], []
        stack = []; cur = -1; end_site = False
        for line in hier.splitlines():
            w = line.split()
            if not w: continue
            if w[0] in ('ROOT', 'JOINT'):
                self.names.append(w[1]); self.parent.append(stack[-1] if stack else -1); self.offset.append(np.zeros(3)); self.chans.append([])
                cur = len(self.names) - 1
            elif w[0] == 'End':
                end_site = True
            elif w[0] == '{':
                stack.append(cur if not end_site else -2)
            elif w[0] == '}':
                s = stack.pop()
                if s == -2: end_site = False
            elif w[0] == 'OFFSET' and not end_site:
                self.offset[cur] = np.array([float(v) for v in w[1:4]])
            elif w[0] == 'CHANNELS':
                self.chans[cur] = w[2:]
        stack = None
        ls = mot.strip().splitlines()
        self.n = int(ls[0].split(':')[1]); self.dt = float(ls[1].split(':')[1])
        self.data = np.array([[float(v) for v in l.split()] for l in ls[2:2 + self.n]], np.float64)
        self.col = []; c = 0
        for ch in self.chans: self.col.append(c); c += len(ch)

    def local_frame(self, i):
        """local 4x4 matrices of every joint at recorded frame i (rest pose = zero rotations)"""
        row = self.data[i]; out = []
        for j, ch in enumerate(self.chans):
            M = np.eye(4); M[:3, 3] = self.offset[j]
            R = np.eye(3); c0 = self.col[j]
            for k, cn in enumerate(ch):
                v = row[c0 + k]
                if cn.endswith('rotation'): R = R @ _ROT[cn[0]](math.radians(v))
                elif cn.endswith('position'): M[:3, 3][{'X': 0, 'Y': 1, 'Z': 2}[cn[0]]] = v
            M[:3, :3] = R; out.append(M)
        return out

def _q(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1) * 2; return np.array([(R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S, 0.25 * S])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        S = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S, (R[2, 1] - R[1, 2]) / S])
    if i == 1:
        S = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S, (R[0, 2] - R[2, 0]) / S])
    S = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S, (R[1, 0] - R[0, 1]) / S])

def _m(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def _slerp(a, b, k):
    d = float(np.dot(a, b))
    if d < 0: b = -b; d = -d
    if d > 0.9995: q = a + (b - a) * k; return q / np.linalg.norm(q)
    th = math.acos(d); s = math.sin(th)
    return (math.sin((1 - k) * th) * a + math.sin(k * th) * b) / s

_REC = {}
def recording(rid):
    if rid not in _REC:
        p = os.path.join(DIR, rid + '.bvh')
        if not os.path.exists(p): fetch([rid])
        _REC[rid] = BVH(p)
    return _REC[rid]

def parse(anim):
    """'mc:18_08:2.0:6.5:loop' or 'mc:name' -> (recording, t0, t1, set(options))"""
    s = anim[3:] if anim.startswith('mc:') else anim
    parts = s.split(':')
    if parts[0] in CLIPS:
        rid, t0, t1, opts = CLIPS[parts[0]]; opts = set(opts) | set(parts[1:])
        return rid, t0, t1, opts
    rid = parts[0]; t0 = float(parts[1]) if len(parts) > 1 else 0.0; t1 = float(parts[2]) if len(parts) > 2 else None
    return rid, t0, t1, set(parts[3:])

def is_mocap(anim):
    return isinstance(anim, str) and anim.startswith('mc:')

class Source:
    """looks like a glTF Model to the retargeter: names, parent, local(anim, t), world(Ml)"""
    def __init__(self):
        self._sk = None
        self._cache = {}
    def _skeleton(self, rec):
        if self._sk is None:
            self.raw_names = rec.names
            self.names = [NAME.get(n, '_' + n) for n in rec.names]
            self.parent = rec.parent
            self._sk = True

    def _norm(self, rid, t0, opts):
        """turn + shift so that at the clip start the hips are over the origin, facing +Z"""
        key = (rid, round(t0, 3), 'mirror' in opts)
        if key in self._cache: return self._cache[key]
        rec = recording(rid)
        i0 = min(rec.n - 1, int(round(t0 / rec.dt)))
        G = self.world(self._mirror(rec.local_frame(i0), opts) if 'mirror' in opts else rec.local_frame(i0))
        idx = {n: i for i, n in enumerate(rec.names)}
        r = G[idx['LeftUpLeg']][:3, 3] - G[idx['RightUpLeg']][:3, 3]            # points to the person's left
        fwd = np.cross(r, [0, 1.0, 0])                                          # up x left would be backward; left x up = forward
        fwd = np.array([fwd[0], 0, fwd[2]]); fwd /= np.linalg.norm(fwd) + 1e-9
        yaw = math.atan2(fwd[0], fwd[2])                                        # angle from +Z
        R = _ry(-yaw)
        hp = G[idx['Hips']][:3, 3]
        out = (R, np.array([hp[0], 0.0, hp[2]]))
        self._cache[key] = out
        return out

    def _mirror(self, L, opts):
        rec = self._rec
        Mx = np.diag([-1.0, 1, 1])
        idx = {n: i for i, n in enumerate(rec.names)}
        out = [None] * len(L)
        for i, n in enumerate(rec.names):
            o = n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')
            o = o.replace('LHip', '#').replace('RHip', 'LHip').replace('#', 'RHip')
            j = idx.get(o, i)
            M = L[j].copy(); M[:3, :3] = Mx @ M[:3, :3] @ Mx; M[:3, 3] = Mx @ L[i][:3, 3] if i != 0 else Mx @ L[j][:3, 3]
            M[:3, 3] = Mx @ L[i][:3, 3] if i else Mx @ L[0][:3, 3]
            out[i] = M
        return out

    def local(self, anim, t):
        if anim is None:
            rec = self._rec
            out = []
            for j in range(len(rec.names)):
                M = np.eye(4); M[:3, 3] = rec.offset[j]; out.append(M)
            G = self.world(out)
            feet = min(G[i][1, 3] for i, n in enumerate(rec.names) if 'Foot' in n or 'Toe' in n)
            out[0][1, 3] = -feet + 0.6                      # rest hips at standing height (the ankle sits above the floor)
            return out
        rid, t0, t1, opts = parse(anim)
        rec = recording(rid); self._rec = rec; self._skeleton(rec)
        T = rec.n * rec.dt
        t1 = T - rec.dt if t1 is None else min(t1, T - rec.dt)
        dur = max(t1 - t0, rec.dt)
        tt = (t % dur) if 'loop' in opts else min(max(t, 0.0), dur)
        ft = (t0 + tt) / rec.dt; i = int(math.floor(ft)); u = ft - i
        i = min(max(i, 0), rec.n - 1); i2 = min(i + 1, rec.n - 1)
        A, B = rec.local_frame(i), rec.local_frame(i2)
        if 'mirror' in opts: A, B = self._mirror(A, opts), self._mirror(B, opts)
        L = []
        for a, b in zip(A, B):
            M = np.eye(4); M[:3, :3] = _m(_slerp(_q(a[:3, :3]), _q(b[:3, :3]), u)); M[:3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * u
            L.append(M)
        R, h0 = self._norm(rid, t0, opts)
        root = L[0].copy()
        p = root[:3, 3] - h0
        if 'travel' not in opts:
            # in place: keep the hips' height and their sway around the clip's start, drop the drift
            i0 = min(rec.n - 1, int(round(t0 / rec.dt)))
            p = p.copy()
        root[:3, :3] = R @ root[:3, :3]; root[:3, 3] = R @ p
        if 'travel' not in opts:
            drift = self._drift(rid, t0, t1, opts, tt)
            root[:3, 3][0] -= drift[0]; root[:3, 3][2] -= drift[1]
        L[0] = root
        return L

    def _drift(self, rid, t0, t1, opts, tt):
        """the slow travel of the hips (averaged over ~1 s) - taken out for in-place clips, the quick sway is kept"""
        key = ('drift', rid, round(t0, 3), round(t1, 3), 'mirror' in opts)
        if key not in self._cache:
            rec = recording(rid); R, h0 = self._norm(rid, t0, opts)
            ts = np.arange(t0, t1 + 1e-6, 1 / 30.0)
            P = []
            for s in ts:
                i = min(rec.n - 1, int(round(s / rec.dt)))
                hp = rec.data[i][:3] if rec.chans[0][0].endswith('position') else np.zeros(3)
                P.append(R @ (hp - h0))
            P = np.array(P)
            k = 31; pad = np.pad(P, ((k // 2, k // 2), (0, 0)), mode='edge')
            S = np.array([pad[i:i + k].mean(0) for i in range(len(P))])
            self._cache[key] = (ts - t0, S[:, [0, 2]])
        ts, S = self._cache[key]
        return np.array([np.interp(tt, ts, S[:, 0]), np.interp(tt, ts, S[:, 1])])

    def world(self, Ml):
        n = len(Ml); G = [None] * n
        for i in range(n):
            p = self.parent[i] if self._sk else self._rec.parent[i]
            G[i] = Ml[i] if p < 0 else G[p] @ Ml[i]
        return G

SRC = Source()

def name_map(n):
    return n                       # Source.names are already our figure's names

def fetch(rids):
    """fetch recordings from the CMU library's BVH release on GitHub (only the ones asked for)"""
    import subprocess, shutil
    os.makedirs(DIR, exist_ok=True)
    tmp = os.path.join(DIR, '_repo')
    if not os.path.exists(tmp):
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--no-checkout', 'https://github.com/una-dinosauria/cmu-mocap.git', tmp],
                       check=True, capture_output=True)
    paths = ['data/%03d/%s.bvh' % (int(r.split('_')[0]), r) for r in rids]
    subprocess.run(['git', '-C', tmp, 'checkout', 'HEAD', '--'] + paths, check=True, capture_output=True)
    for r, p in zip(rids, paths): shutil.copy(os.path.join(tmp, p), os.path.join(DIR, r + '.bvh'))
