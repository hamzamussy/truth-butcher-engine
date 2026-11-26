"""detail.py - v10 realism: the small things a careful pencil drawing has and a smooth 3D model lacks.

  normal_detail   real surface detail from the model's own detail maps (jacket panels, pockets, trouser creases,
                  hems, shoe stitching): bends the shading normals per pixel and says where the fine lines go
  fold_strokes    cloth folds the way they are drawn by hand: a fan of short curved strokes out of the inside of
                  every bent elbow and knee, stacking wrinkles above the shoes, pull lines at the hips and shoulders.
                  They are built in 3D on the limb, so they ride with it (no swimming) and fade in as the joint bends
  hair_strokes    short combed strokes on the hair, with a soft highlight left open
Everything here only adds marks to the current ink group; draw3d.draw_mesh calls it for meshes that carry .tex.
"""
import math
import numpy as np, cv2

_MIP = {}
def _mip(maps, ti, sigma):
    lv = 0 if sigma < 0.6 else (1 if sigma < 1.4 else (2 if sigma < 2.8 else 3))
    key = (id(maps[ti]), lv)
    if key not in _MIP:
        m = maps[ti]
        _MIP[key] = m if lv == 0 else cv2.GaussianBlur(m, (0, 0), [0, 1.0, 2.0, 4.0][lv])
    return _MIP[key]


def normal_detail(nn, X, tx, maps, strength=1.6):
    """nn (h,w,3) smooth normals, X (h,w,6) = uv(2) tangent(3) handedness(1), tx (h,w) texture number per pixel.
    Returns (detailed normals, bump = how hard the detail map bends the surface there, 0..1)"""
    nn2 = nn.copy(); bump = np.zeros(nn.shape[:2], np.float32)
    for ti, mp in enumerate(maps):
        if mp is None: continue
        sel = tx == ti
        if sel.sum() < 20: continue
        th, tw = mp.shape[:2]
        u = X[..., 0]; v = X[..., 1]
        both = sel[:, 1:] & sel[:, :-1]
        du = np.abs(np.diff(u, axis=1))[both]; dv = np.abs(np.diff(v, axis=1))[both]
        tpp = float(np.median(np.hypot(du * tw, dv * th))) if both.any() else 1.0       # texels per screen pixel
        m = _mip(maps, ti, 0.5 * tpp)
        ys, xs = np.nonzero(sel)
        n_ = len(ys); cw = 4096; pad = (-n_) % cw                                       # remap wants maps under 32k wide
        mx = np.pad((u[ys, xs] * tw - 0.5).astype(np.float32), (0, pad)).reshape(-1, cw)
        my = np.pad((v[ys, xs] * th - 0.5).astype(np.float32), (0, pad)).reshape(-1, cw)
        nt = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).reshape(-1, 3)[:n_]   # (n, 3)
        N = nn[ys, xs].astype(np.float32); T = X[ys, xs, 2:5]; w = np.sign(X[ys, xs, 5:6]); w[w == 0] = 1.0
        T = T - N * (T * N).sum(1, keepdims=True); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
        B = np.cross(N, T) * w
        d = T * (nt[:, 0:1] * strength) + B * (nt[:, 1:2] * strength) + N * np.maximum(nt[:, 2:3], 0.2)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        nn2[ys, xs] = d
        bump[ys, xs] = np.hypot(nt[:, 0], nt[:, 1])
    return nn2, bump


def detail_lines(bump, mk, thr=0.30, minlen=10):
    """thin line mask along the strongest ridges of the detail map (seams, pocket edges, hems, creases)"""
    b = cv2.GaussianBlur(bump, (0, 0), 0.8)
    m = ((b > thr) & mk).astype(np.uint8)
    if m.sum() < minlen: return m
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    try:
        m = cv2.ximgproc.thinning(m * 255) // 255
    except Exception:
        pass
    return m


# ------------------------------------------------------------------ cloth folds
def _unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)

def _ss(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def _arc(c, axis, ref, r, a0, a1, s0, pitch, n=14, bulge=0.0):
    """points on a tube of radius r around `axis` through c: angle a0..a1 from `ref`, sliding along the axis by
    `pitch` cm per radian (a fold that wraps round the limb and drifts away from the joint)"""
    axis = _unit(axis); ref = _unit(ref - axis * (ref @ axis)); side = np.cross(axis, ref)
    a = np.linspace(a0, a1, n)
    s = s0 + pitch * np.abs(a - a0) + bulge * np.sin(np.linspace(0, math.pi, n))
    return c[None] + axis[None] * s[:, None] + r * (np.cos(a)[:, None] * ref[None] + np.sin(a)[:, None] * side[None])

def _bend(P, J, C):
    a = _unit(J - P); b = _unit(C - J)
    th = math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))
    inn = b - a * (a @ b)
    return a, b, th, inn

def fold_curves(J, sc=1.0, seed=0):
    """J: world joint positions (cm). Returns a list of (points (n,3), garment label, strength 0..1, tube radius, kind)
    kind 0 = fold (thin graphite), 1 = garment edge (cuff, turn-up: drawn firmer)"""
    out = []
    fwd = np.asarray(J.get('fwd', (0, 0, 1.0)), float)
    def joint(P, Jt, C, r, lab, key, n_max=5, rest=0.4, hint=None):
        """compression folds fanning out of the inside of a bent joint (never crossing: one family round the bisector)"""
        if P is None or Jt is None or C is None: return
        a, b, th, inn = _bend(P, Jt, C)
        rg = np.random.default_rng(seed * 131 + key)
        if np.linalg.norm(inn) < 0.06:
            inn = np.asarray(hint if hint is not None else -fwd, float)
        ax = _unit(a + b); inn = _unit(inn - ax * (inn @ ax))
        slots = [0.9, -1.3, 3.0, -3.6, 5.2][:n_max]                     # cm along the limb from the joint (child +, parent -)
        for k, s0 in enumerate(slots):
            jit = rg.uniform(-1, 1, 6)
            on = (rest if k < 2 else 0.0) + _ss((th - (6 + 16 * k)) / 24.0)
            on = min(on, 1.0)
            if on < 0.05: continue
            ext = math.radians(48 + 55 * _ss(th / 80.0) + 14 * jit[0]) * (1.0 - 0.10 * k)
            s0 = (s0 + 0.5 * jit[1]) * sc; pitch = (0.55 * s0 + 0.35 * jit[2] * sc)
            a0 = math.radians(14 * jit[3])
            for dr in (1, -1):
                st = a0 + dr * math.radians(6 + 8 * abs(jit[4]))            # leave the very inside open: strokes do not meet
                pts = _arc(Jt, ax, inn, r * sc, st, st + dr * ext, s0, pitch, n=12, bulge=0.35 * jit[5] * sc)
                out.append((pts, lab, on * (0.95 - 0.10 * k), r * sc, 0))
    def drape(A, B, r, lab, key, specs):
        """long soft pull lines running down a limb: (start along 0..1, end along, start angle, end angle, strength)"""
        if A is None or B is None: return
        ax = B - A; L = np.linalg.norm(ax); ax = ax / (L + 1e-9)
        ref = _unit(fwd - ax * (fwd @ ax)); side = np.cross(ax, ref)
        rg = np.random.default_rng(seed * 137 + key)
        for (u0, u1, a0, a1, on) in specs:
            a0 += rg.uniform(-0.25, 0.25); a1 += rg.uniform(-0.25, 0.25)
            t = np.linspace(0, 1, 14); ang = a0 + (a1 - a0) * t; s = (u0 + (u1 - u0) * t) * L
            pts = A[None] + ax[None] * s[:, None] + r * sc * (np.cos(ang)[:, None] * ref[None] + np.sin(ang)[:, None] * side[None])
            out.append((pts, lab, on, r * sc, 0))
    def ring(c, ax, r, lab, on, kind=1, tilt=0.0, n=40):
        ax = _unit(ax); ref = _unit(fwd - ax * (fwd @ ax)); side = np.cross(ax, ref)
        a = np.linspace(0, 2 * math.pi, n)
        pts = c[None] + r * (np.cos(a)[:, None] * ref[None] + np.sin(a)[:, None] * side[None]) + ax[None] * (tilt * np.cos(a))[:, None]
        out.append((pts, lab, on, r, kind))
    g = J.get
    for si, sd in enumerate(('Right', 'Left')):
        S, E, Hd = g(sd + 'Arm'), g(sd + 'ForeArm'), g(sd + 'Hand')
        U, K, A = g(sd + 'UpLeg'), g(sd + 'Leg'), g(sd + 'Foot')
        joint(S, E, Hd, 5.1, 1, 11 + si, n_max=4, rest=0.45, hint=fwd)                       # elbow
        joint(U, K, A, 6.9, 2, 21 + si, n_max=5, rest=0.5, hint=-fwd)                        # knee
        # sleeve: wrinkles under the shoulder, one long pull line, the cuff
        if S is not None and E is not None:
            ax = _unit(E - S); down = np.array([0, -1.0, 0]); ref = down - ax * (down @ ax)
            if np.linalg.norm(ref) < 0.25: ref = -fwd
            rg = np.random.default_rng(seed * 23 + 80 + si)
            for k in range(2):
                a0 = rg.uniform(-0.3, 0.3); ext = rg.uniform(1.0, 1.6)
                for dr in (1, -1):
                    pts = _arc(S + ax * (6.0 + 3.6 * k) * sc, ax, ref, 5.9 * sc, a0 + dr * 0.25, a0 + dr * ext, 0.0, (0.9 + 0.4 * k) * sc)
                    out.append((pts, 1, 0.7 - 0.15 * k, 5.9 * sc, 0))
            drape(S, E, 5.3, 1, 90 + si, [(0.25, 0.85, 1.9, 1.5, 0.55), (0.3, 0.8, -1.9, -1.5, 0.55)])
        if E is not None and Hd is not None:
            ax = _unit(Hd - E); Lf = np.linalg.norm(Hd - E)
            ring(E + ax * (Lf - 7.5 * sc), ax, 4.5 * sc, 1, 0.9)                              # cuff band
            drape(E, Hd, 4.6, 1, 95 + si, [(0.15, 0.7, 2.0, 1.6, 0.5), (0.15, 0.7, -2.0, -1.6, 0.5)])
        # trousers: pull lines from the hip, long lines down the shin, stacking and the turn-up above the shoe
        if U is not None and K is not None:
            drape(U, K, 8.4, 2, 60 + si, [(0.10, 0.62, 0.9, 0.2, 0.7), (0.16, 0.7, -0.9, -0.2, 0.7), (0.06, 0.45, 2.3, 1.5, 0.6), (0.06, 0.45, -2.3, -1.5, 0.6)])
        if K is not None and A is not None:
            ax = _unit(A - K); Ls = np.linalg.norm(A - K)
            drape(K, A, 6.0, 2, 70 + si, [(0.18, 0.82, 0.5, 0.15, 0.6), (0.2, 0.85, -0.6, -0.2, 0.6), (0.25, 0.8, 2.6, 2.2, 0.5), (0.25, 0.8, -2.6, -2.2, 0.5)])
            rg = np.random.default_rng(seed * 17 + 40 + si)
            for k, hgt in enumerate((10.5, 14.0, 18.5)):                                       # stacking wrinkles
                a0 = rg.uniform(0, 2 * math.pi); ext = rg.uniform(1.3, 2.2)
                for q in range(2):
                    pts = _arc(A - ax * (hgt + 1.5 * q) * sc, -ax, fwd, 5.9 * sc, a0, a0 + ext, 0.0, rg.uniform(-0.6, 0.6) * sc, n=12, bulge=rg.uniform(-0.8, 0.8) * sc)
                    out.append((pts, 2, 0.8 - 0.15 * k, 5.9 * sc, 0)); a0 += math.pi * rg.uniform(0.8, 1.2)
            ring(A - ax * 7.0 * sc, ax, 6.1 * sc, 2, 0.95, tilt=0.5 * sc)                     # the turn-up
    return out


def fold_strokes(ink, cam, curves, rect, depth, pid, tag, w=1.5, alpha=0.8, shade=None):
    """draw the visible stretches of the fold curves: on the right garment, at the surface (depth test)"""
    (y0, y1, x0, x1) = rect; h, wd = depth.shape; k = 0
    tone = None
    for ci, (pts, lab, on, r, kind) in enumerate(curves):
        xy, z = cam.proj(pts)
        ix = np.round(xy[:, 0] - x0 - 0.5).astype(int); iy = np.round(xy[:, 1] - y0 - 0.5).astype(int)
        ok = (ix >= 0) & (ix < wd) & (iy >= 0) & (iy < h)
        vis = np.zeros(len(pts), bool)
        d = depth[iy[ok], ix[ok]]; p = pid[iy[ok], ix[ok]]
        vis[ok] = (p == lab) & (np.abs(d - z[ok]) < max(3.0, 0.6 * r))
        # runs of visible points
        i = 0; n = len(pts)
        while i < n:
            if not vis[i]: i += 1; continue
            j = i
            while j + 1 < n and vis[j + 1]: j += 1
            if j - i >= 3:
                seg = xy[i:j + 1].astype(np.float32)
                L = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
                if L > 7 * ink.u:
                    if kind == 1: ink.ribbon(ink.Lp, seg, w * 1.5, min(1.0, alpha * 1.15), wob=0.4, tag='%sf%d_%d' % (tag, ci, i), fibers=1, press=False)
                    else: ink.ribbon(ink.Lp, seg, w * (0.75 + 0.5 * on), alpha * min(1.0, 0.45 + 0.6 * on), wob=0.5, tag='%sf%d_%d' % (tag, ci, i), fibers=1)
                    if shade is not None:                      # a soft shadow tucked under the fold
                        if tone is None: tone = np.zeros((ink.H, ink.W), np.uint8)
                        cv2.polylines(tone, [np.round(seg + np.array([0.0, 1.5 * ink.u])).astype(np.int32)], False, int(255 * min(1.0, on)), max(1, int(round(3.0 * ink.u))))
                    k += 1
            i = j + 1
    if tone is not None:
        ink.cur_tone += cv2.GaussianBlur(tone.astype(np.float32) / 255.0, (0, 0), 2.2 * ink.u) * 0.30 * ink.Lm.a()
    return k


# ------------------------------------------------------------------ hair
def surface_strokes(ink, cam, V, N, T, I, labels, rect, depth, pid, tag, flow=(0.0, -1.0, 0.0), length=3.2, per_cm2=0.55, w=1.3, alpha=0.75,
                    lit=None, mode='hair', nmax=900):
    """short pencil strokes that sit ON the mesh (the same ones every frame, so they ride with the body):
    mode 'hair'  - combed strokes all over, thinned out where the light hits (an open highlight)
    mode 'shade' - form hatching on cloth: only in the shadow side, heavier the darker it is"""
    I = np.asarray(I); sel = np.nonzero(np.isin(I, labels))[0]
    if len(sel) < 4: return 0
    V = np.asarray(V); Tt = np.asarray(T)[sel]; A, B, C = V[Tt[:, 0]], V[Tt[:, 1]], V[Tt[:, 2]]
    fn = np.cross(B - A, C - A); area = 0.5 * np.linalg.norm(fn, axis=1); fn = fn / np.maximum(2 * area[:, None], 1e-9)
    n = int(max(30, min(nmax, area.sum() * per_cm2)))
    rg = np.random.default_rng(len(sel) * 7 + 3 + (0 if mode == 'hair' else 11))
    pick = rg.choice(len(sel), size=n, p=area / area.sum()); bc = rg.dirichlet((1, 1, 1), size=n); jit = rg.uniform(0.6, 1.3, n); bend = rg.normal(0, 0.25, n)
    lab = I[sel][pick]
    P0 = A[pick] * bc[:, 0:1] + B[pick] * bc[:, 1:2] + C[pick] * bc[:, 2:3]; nrm = fn[pick]
    fw = np.asarray(flow, float)
    f = fw[None] - nrm * (nrm @ fw)[:, None]
    fl = np.linalg.norm(f, axis=1); ok = fl > 0.15; f = f / np.maximum(fl[:, None], 1e-9)
    side = np.cross(nrm, f)
    # only points that face the camera can be seen
    xy0, z0 = cam.proj(P0)
    (y0, y1, x0, x1) = rect; h, wd = depth.shape; k = 0
    jx = np.round(xy0[:, 0] - x0 - 0.5).astype(int); jy = np.round(xy0[:, 1] - y0 - 0.5).astype(int)
    inb = (jx >= 0) & (jx < wd) & (jy >= 0) & (jy < h); ok &= inb
    vis = np.zeros(n, bool); vis[inb] = (pid[jy[inb], jx[inb]] == lab[inb]) & (np.abs(depth[jy[inb], jx[inb]] - z0[inb]) < 2.5)
    ok &= vis
    ts = np.linspace(-0.5, 0.5, 5)
    for i in np.nonzero(ok)[0]:
        a = alpha
        if lit is not None:
            lv = float(lit[jy[i], jx[i]])
            if mode == 'hair':
                if lv > 0.80 and (i % 3): continue               # highlight: most strokes left out
                a = alpha * (1.0 - 0.45 * lv)
            else:
                dk = (0.62 - lv) / 0.62
                if dk <= 0.05 or (dk < 0.5 and (i % 2)): continue
                a = alpha * min(1.0, 0.35 + 0.9 * dk)
        L = length * jit[i]
        pts = P0[i][None] + f[i][None] * (ts[:, None] * L) + side[i][None] * (bend[i] * L * (0.25 - ts[:, None] ** 2)) + nrm[i][None] * 0.4
        xy, z = cam.proj(pts)
        ix = np.round(xy[:, 0] - x0 - 0.5).astype(int); iy = np.round(xy[:, 1] - y0 - 0.5).astype(int)
        if (ix < 0).any() or (ix >= wd).any() or (iy < 0).any() or (iy >= h).any(): continue
        if (pid[iy, ix] != lab[i]).any() or (np.abs(depth[iy, ix] - z) > 3.5).any(): continue
        ink.ribbon(ink.Lp, xy.astype(np.float32), w, a, wob=0.3, tag='%s%s%d' % (tag, mode[0], i), fibers=1)
        k += 1
    return k
