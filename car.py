"""car.py - a real 3D car (Ferrari model) drawn in pencil; wheels spin with the distance driven."""
import os
import math, numpy as np
from gltfmesh import Model
from draw3d import roty

BODY, GLASS, TYRE, RIM, LIGHT, DARK = 0, 1, 2, 3, 4, 5
STYLE = {
    BODY:  dict(tone=0.02, hatch=None),
    GLASS: dict(tone=0.42, hatch=(0.75, 3.4, 0.55)),
    TYRE:  dict(tone=0.62, hatch=(1.1, 2.6, 0.85)),
    RIM:   dict(tone=0.10, hatch=None),
    LIGHT: dict(tone=0.05, hatch=None),
    DARK:  dict(tone=0.40, hatch=(0.6, 3.0, 0.7)),
}
_M = None
def model():
    global _M
    if _M is None: _M = Model(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'ferrari.glb'))
    return _M

def matclass(mat, node):
    m = (mat or '').lower(); n = (node or '').lower()
    if 'glass' in m and 'light' not in m and 'projector' not in m: return GLASS
    if 'tire' in m or 'tyre' in m or n == 'tire': return TYRE
    if 'chrome' in m or 'rim' in n or 'metal' in m: return RIM
    if 'light' in m or 'led' in m or 'signal' in m: return LIGHT
    if 'interior' in m or 'leather' in m or 'carpet' in m or 'plastic' in m or 'carbon' in m or 'black' in m: return DARK
    return BODY

WHEEL_R = 0.36   # model units (m)

def pose(dist_m):
    """car parts with the wheels rolled by the distance driven (model units)"""
    M = model()
    ang = -dist_m / WHEEL_R          # top of the wheel moves forward
    c, s = math.cos(ang), math.sin(ang)
    Rx = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])
    extra = {nm: Rx for nm in ('wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr')}
    parts = M.pose(None, 0.0, extra=extra)
    labels = [np.full(len(p['tris']), matclass(p['mat'], p['node'])) for p in parts]
    return parts, labels
