"""shadow.py - one sun for the whole scene: a depth map seen from the sun, and a test that says which
screen pixels (of any object, ground included) are in shadow."""
import numpy as np
from zraster import zbuffer

class Sun:
    def __init__(self, direction=(-0.45, 1.0, -0.35), extent=((-1600, 1600), (-600, 2400)), res=1600):
        s = np.asarray(direction, float); self.s = s / np.linalg.norm(s)          # points toward the sun
        d = -self.s                                                               # light travel direction
        up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        self.u = np.cross(d, up); self.u /= np.linalg.norm(self.u); self.v = np.cross(self.u, d)
        self.d = d; self.res = res
        # fit the map to the scene box (x range, z range, heights 0..900)
        (x0, x1), (z0, z1) = extent
        C = np.array([[x, y, z] for x in (x0, x1) for y in (0, 900) for z in (z0, z1)], float)
        U, V = C @ self.u, C @ self.v
        self.u0, self.u1, self.v0, self.v1 = U.min(), U.max(), V.min(), V.max()
        self.K = 10000.0
        self.map = None

    def _uv(self, P):
        U = (P @ self.u - self.u0) / (self.u1 - self.u0) * (self.res - 1)
        V = (P @ self.v - self.v0) / (self.v1 - self.v0) * (self.res - 1)
        return np.c_[U, V], P @ self.d + self.K

    def build_static(self, meshes):
        self.build(meshes); self.static = self.map.copy()

    def add_moving(self, meshes):
        """static map (cached) + moving casters, combined by nearest depth"""
        if not meshes: self.map = self.static.copy(); return
        self.build(meshes); self.map = np.minimum(self.map, self.static)

    def build(self, meshes):
        """meshes: list of (V, T) in world cm"""
        if not meshes:                                  # nothing casts a shadow
            self.map = np.full((self.res, self.res), np.inf); return
        Vs, Ts, base = [], [], 0
        for V, T in meshes:
            Vs.append(V); Ts.append(T + base); base += len(V)
        V = np.vstack(Vs); T = np.vstack(Ts)
        uv, dep = self._uv(V)
        self.map, _, _ = zbuffer(uv, dep, np.zeros_like(V), T, np.zeros(len(T), int), self.res, self.res)

    def test_soft(self, P, bias=4.0):
        """v12.2: P (n,3) -> how much in shadow, 0..1 - the map sampled at 9 points over one texel (percentage-closer
        filtering): the shadow's edge is a soft ramp instead of a staircase of map texels (it showed as a sawtooth
        on a shirt in a close shot)."""
        uv, dep = self._uv(P); acc = np.zeros(len(P))
        for du in (-0.67, 0.0, 0.67):
            for dv in (-0.67, 0.0, 0.67):
                iu = np.clip(np.round(uv[:, 0] + du).astype(int), 0, self.res - 1); iv = np.clip(np.round(uv[:, 1] + dv).astype(int), 0, self.res - 1)
                acc += dep > self.map[iv, iu] + bias
        return acc / 9.0
    def texel(self): return (self.u1 - self.u0) / (self.res - 1)

    def test(self, P, bias=4.0):
        """P (n,3) world points -> bool in shadow"""
        uv, dep = self._uv(P)
        iu = np.clip(np.round(uv[:, 0]).astype(int), 0, self.res - 1); iv = np.clip(np.round(uv[:, 1]).astype(int), 0, self.res - 1)
        m = self.map[iv, iu]
        # 3x3 min filter makes edges stable
        return dep > m + bias

def unproject(cam, xs, ys, z):
    """screen pixel coords + camera depth -> world points. v15: the page hand-wobble is undone first
    (at an angle, ignoring it put points behind slanted surfaces -> false self-shadows)"""
    k = cam.W / 1920.0
    import scene3d as _s3
    def wob(x, y):
        if _s3._CLEAN: return x, y
        x2 = x + k * (7 * np.sin(y * 0.011 / k + 1.3) + 4 * np.sin(x * 0.0063 / k + y * 0.004 / k + 2.1))
        y2 = y + k * (6 * np.sin(x2 * 0.009 / k + 0.4) + 3 * np.sin(x2 * 0.004 / k - y * 0.007 / k + 1.7))
        return x2, y2
    x0, y0 = np.asarray(xs, float).copy(), np.asarray(ys, float).copy()
    for _ in range(5):
        fx, fy = wob(x0, y0); x0 += xs - fx; y0 += ys - fy
    xc = (x0 - cam.cx) * z / cam.f; yc = -(y0 - cam.cy) * z / cam.f
    C = np.stack([xc, yc, z], -1)
    return cam.pos[None, :] + C @ cam.R
