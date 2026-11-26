"""crowd.py (v13) - big static crowds: a few real posed people (actor2) built once, then stamped many times - moved,
turned and scaled - into ONE drawable item with their clothes' surface detail (textures, folds) carried along.

    import crowd as CR
    base = CR.pose('sit_a', lambda: A2.man('idle', 1.0, 0, 0, face=1.0, turn=90.0, who='friend', seat=(46.0, 1.0)))
    items.append(CR.item([(base, (x, y, z), yaw_deg, 1.0), ...], 50, "crowd"))

Every figure in one item is drawn together (one depth sort), so a whole stand of people costs one item, not hundreds.
People are posed at x = z = 0 (their feet / seat at the origin); yaw turns them about the vertical, 0 = as posed."""
import numpy as np, math
import actor2 as A2
from draw3d import MeshV

_POSE = {}
def pose(key, fn):
    """build a posed person once (fn() -> an actor2 result) and keep it"""
    if key not in _POSE: _POSE[key] = fn()
    return _POSE[key]

def _Ry(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])

def stamp(copies):
    """copies: [(r, pos, yaw_deg or a 3x3 rotation, scale)] - any mix of looks; returns one actor2-style result (V as MeshV with the
    merged surface detail, N, T, I, style)"""
    Vs, Ns, Ts, Is, UV, TG, TI, folds, maps, style = [], [], [], [], [], [], [], [], [], {}
    n0 = 0; mapoff = {}; tex0 = None
    for (r, p, yaw, s) in copies:
        V = np.asarray(r['V'], float); N = np.asarray(r['N'], float); p = np.asarray(p, float)
        R = np.asarray(yaw, float) if np.ndim(yaw) == 2 else _Ry(yaw)          # yaw in degrees, or a full 3x3 turn (tumbling people)
        Vs.append(V @ R.T * s + p); Ns.append(N @ R.T); Ts.append(np.asarray(r['T']) + n0); Is.append(np.asarray(r['I']))
        for k, v in (r.get('style') or {}).items(): style.setdefault(k, v)
        tx = getattr(r['V'], 'tex', None)
        if tx is None:
            UV.append(np.zeros((len(V), 2))); TG.append(np.zeros((len(V), 4))); TI.append(-np.ones(len(r['T']), np.int64))
        else:
            tex0 = tex0 or tx
            if id(tx['maps']) not in mapoff: mapoff[id(tx['maps'])] = len(maps); maps.extend(tx['maps'])
            o = mapoff[id(tx['maps'])]
            UV.append(np.asarray(tx['UV'])); tg = np.asarray(tx['TG'], float).copy(); tg[:, :3] = tg[:, :3] @ R.T; TG.append(tg)
            ti = np.asarray(tx['TI']).copy(); ti[ti >= 0] += o; TI.append(ti)
            for fd in tx.get('folds') or []:
                fd = list(fd); fd[0] = np.asarray(fd[0], float) @ R.T * s + p; folds.append(tuple(fd))
        n0 += len(V)
    V = np.vstack(Vs)
    if tex0 is not None:
        tex = dict(tex0); tex.update(UV=np.vstack(UV), TG=np.vstack(TG), TI=np.concatenate(TI), folds=folds, maps=maps)
        V = MeshV(V, tex=tex)
    return dict(V=V, N=np.vstack(Ns), T=np.vstack(Ts), I=np.concatenate(Is), style=style, held={}, joints={})

def item(copies, layer, tag, **kw):
    """the whole crowd as one drawable item (one depth sort for everybody)"""
    return A2.item(stamp(copies), layer, tag, **kw)

def light_style(style, k=0.5):
    """the crowd lighter but solid (no see-through): every tone k of the way to white, the hatching fainter"""
    out = {}
    for lab, s in (style or {}).items():
        s = dict(s); s['tone'] = float(s.get('tone', 0.0)) * (1.0 - k)
        if s.get('hatch'): h = s['hatch']; s['hatch'] = (h[0], h[1], h[2] * (1.0 - k))
        out[lab] = s
    return out
