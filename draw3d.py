"""draw3d.py - draws real 3D meshes in the Truth Butcher pencil + crayon look.

Pipeline per object: z-buffer (depth, normals, part ids) -> silhouette mask -> soft graphite tone from
lighting -> directional hatching in the mid and dark tones (cross-hatch in the darkest) -> contour lines
where depth jumps (occluding edges) and where the surface folds (creases) -> wobbly pencil strokes ->
thin burgundy crayon outline from the engine.
"""
import os
import sys, math, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ink'))
from tbink import resample, CLEAN
from zraster import zbuffer, zbuffer_attr
from shadow import unproject
import detail as DT
DETAIL = os.environ.get('TB_DETAIL', '1') == '1'      # v10 realism: surface detail, cloth folds, drawn hair

LIGHT = np.array([-0.55, 0.65, -0.52]); LIGHT /= np.linalg.norm(LIGHT)

def to_world(parts, R=np.eye(3), scale=100.0, offset=(0, 0, 0)):
    """model units (m, y up) -> world cm; returns verts, normals, tris, tri part-ids"""
    V, N, T, I = [], [], [], []
    base = 0
    for pi, p in enumerate(parts):
        v = p['verts'] @ R.T * scale + np.asarray(offset, float)
        n = (p['normals'] if p['normals'] is not None else np.zeros_like(p['verts'])) @ R.T
        V.append(v); N.append(n); T.append(p['tris'] + base); I.append(np.full(len(p['tris']), pi)); base += len(v)
    return np.vstack(V), np.vstack(N), np.vstack(T), np.concatenate(I)

def roty(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

class MeshV(np.ndarray):
    """vertex array that can carry surface detail (v10): .tex = dict(UV (n,2), TG (n,4), TI (per-triangle texture
    number, -1 = none), maps [normal maps], folds [...]). Plain arrays work everywhere as before."""
    def __new__(cls, a, tex=None):
        o = np.asarray(a).view(cls); o.tex = tex; return o
    def __array_finalize__(self, o):
        self.tex = getattr(o, 'tex', None)

def buffers(cam, V, N, T, I, W, H, maxpx=26.0, A=None):
    """v15: big triangles are split in WORLD space before projecting, so slanted surfaces carry the page
    wobble and the right perspective depth at every pixel (screen-space splitting put walls seen at an
    angle several cm behind themselves -> false self-shadows)"""
    V = np.asarray(V, np.float64); N = np.asarray(N, np.float64); T = np.asarray(T, np.int64); I = np.asarray(I)
    if A is not None: N = np.hstack([N, np.asarray(A, np.float64)])      # extra per-vertex attributes ride along with the normals
    xy, z = cam.proj(V)
    for _ in range(9):
        a, b, c = xy[T[:, 0]], xy[T[:, 1]], xy[T[:, 2]]
        lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
        vis = (hi[:, 0] >= -50) & (lo[:, 0] < W + 50) & (hi[:, 1] >= -50) & (lo[:, 1] < H + 50)
        big = vis & ((hi - lo).max(1) > maxpx)
        if not big.any(): break
        Tb = T[big]; m = len(Tb); n0 = len(V)
        mids = [(Tb[:, 0], Tb[:, 1]), (Tb[:, 1], Tb[:, 2]), (Tb[:, 2], Tb[:, 0])]
        Vn = np.vstack([(V[i] + V[j]) * 0.5 for i, j in mids]); Nn = np.vstack([(N[i] + N[j]) * 0.5 for i, j in mids])
        xyn, zn = cam.proj(Vn)
        V = np.vstack([V, Vn]); N = np.vstack([N, Nn]); xy = np.vstack([xy, xyn]); z = np.concatenate([z, zn])
        e01 = np.arange(m) + n0; e12 = e01 + m; e20 = e12 + m
        new = np.vstack([np.c_[Tb[:, 0], e01, e20], np.c_[e01, Tb[:, 1], e12], np.c_[e20, e12, Tb[:, 2]], np.c_[e01, e12, e20]])
        T = np.vstack([T[~big & vis], new]); I = np.concatenate([I[~big & vis], np.tile(I[big], 4)])
    if A is not None:
        D, AB, O = zbuffer_attr(xy, z, N, T, I, W, H)
        return D, AB[..., :3], O, AB[..., 3:]
    return zbuffer(xy, z, N, T, I, W, H)

def mesh_buffers(cam, V, N, T, I, W, H, cache, tag):
    """the cropped buffers of one mesh, cached under `tag`; meshes that carry surface detail (MeshV.tex) also get
    their per-pixel uv / tangent / texture number, cached under tag + '#x'"""
    tex = getattr(V, 'tex', None)
    if tex is None or tex.get('UV') is None or len(tex['UV']) != len(V):
        ent = crop_buffers(*buffers(cam, V, N, T, I, W, H))
        if cache is not None: cache[tag] = ent
        return ent
    TI = np.asarray(tex['TI']); I2 = np.asarray(I) + 64 * (TI + 1)
    D, Nn, O, X = buffers(cam, V, N, T, I2, W, H, A=np.hstack([tex['UV'], tex['TG']]))
    lab = np.where(O >= 0, O % 64, -1); tx = np.where(O >= 0, O // 64 - 1, -1)
    ent = crop_buffers(D, Nn, lab)
    if cache is not None:
        cache[tag] = ent
        if ent is not None:
            (y0, y1, x0, x1) = ent[0]
            cache[tag + '#x'] = (X[y0:y1, x0:x1].astype(np.float32), tx[y0:y1, x0:x1].astype(np.int16))
    return ent

def ssao(depth, fpx, radii=(5, 12, 26), bias=0.6):
    """screen-space ambient occlusion from a depth image (cm, inf = empty): dark where nearby surfaces
    come close in front (contacts, creases, corners); no halos behind objects that are far in front"""
    H, W = depth.shape
    D = cv2.resize(np.where(np.isfinite(depth), depth, 1e7).astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    valid = D < 1e6; occ = np.zeros_like(D); cnt = 0
    dirs = [(1, 0), (0, 1), (1, 1), (-1, 1)]
    for r in radii:
        rw = (r * 2.0) * D / fpx                     # this pixel radius in cm at each depth
        for dx, dy in dirs:
            k = 1.41 if dx and dy else 1
            sh = (int(round(dy * r / k)), int(round(dx * r / k)))
            q1 = np.roll(D, sh, (0, 1)); q2 = np.roll(D, (-sh[0], -sh[1]), (0, 1))
            # v15: compare with the plane through both neighbours - flat (even slanted) surfaces get no AO,
            # only creases, corners and contacts do (fixes the grey haze in the three-quarter view)
            qa = np.where(np.abs(q1 - q2) < 8.0 * rw, 0.5 * (q1 + q2), np.minimum(q1, q2))
            dd = D - qa - bias
            occ += 2 * np.clip(dd / (rw + 1e-3), 0, 1) * (dd < 4.0 * rw); cnt += 2
    ao = np.where(valid, occ / cnt, 0)
    ao = cv2.GaussianBlur(ao, (0, 0), 2.0)
    return cv2.resize(np.clip(ao * 1.8, 0, 1), (W, H))

def crop_buffers(depth, nrm, pid):
    """keep only the object's bounding box (small, compact types) - full frames per part ran out of memory"""
    m = pid >= 0
    if not m.any(): return None
    H, W = pid.shape; ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(ys.min() - 6, 0), min(ys.max() + 7, H), max(xs.min() - 6, 0), min(xs.max() + 7, W)
    sl = (slice(y0, y1), slice(x0, x1))
    return (y0, y1, x0, x1), depth[sl].astype(np.float32), nrm[sl].astype(np.float16), pid[sl].astype(np.int16)

def contours_to_strokes(ink, edge, tag, w=1.6, alpha=0.85, wob=1.1, minlen=28, shade=None, layer=None):
    cs, _ = cv2.findContours(edge.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    k = 0
    for c in cs:
        if len(c) < minlen: continue
        pts = c[:, 0, :].astype(np.float32)
        # a thin edge gives a loop around both of its sides: keep one side (the first half of the loop)
        h = len(pts) // 2 + 1 if cv2.contourArea(c) < 0.25 * len(c) else len(pts)
        pts = pts[:h]
        if len(pts) < 4: continue
        pts = cv2.GaussianBlur(pts.reshape(-1, 1, 2), (1, 5), 0).reshape(-1, 2) if len(pts) > 8 else pts
        ww, aa = w, alpha
        if shade is not None:                         # heavier on the shadow side, lighter on lit edges
            ix = np.clip(pts[:, 0].astype(int), 0, shade.shape[1] - 1); iy = np.clip(pts[:, 1].astype(int), 0, shade.shape[0] - 1)
            sm = float(np.mean(shade[iy, ix])); ww = w * (0.85 + 0.25 * (1 - sm)); aa = alpha * (0.85 + 0.15 * (1 - sm))   # v15: lighter, close to the pre-research weight
        ink.ribbon(ink.Lp if layer is None else layer, pts, ww, aa, wob=wob, tag=tag + '%d' % k, fibers=1)
        k += 1

def draw_mesh(ink, cam, V, N, T, I, tag, ignore_ids=(), crease_deg=38.0, depth_jump=6.0, hatch=1.0, tone=1.0,
              lines=1.0, rect=None, wash=0.06, style=None, sil_w=2.2, minlen=28, creases=True, quiet_ids=(),
              sun=None, sil=True, shadow_tone=0.34, shadow_hatch=0.45, cache=None, ao=None, ao_k=0.45, fade=True, strong=False):
    """draws one object into the CURRENT ink group (call ink.begin before and ink.end after)"""
    W, H = ink.W, ink.H
    if cache is None: cache = {}
    ent = cache.get(tag)
    if ent is None: ent = mesh_buffers(cam, V, N, T, I, W, H, cache, tag)
    if ent is None: return None
    (y0, y1, x0, x1), dc, nc, pc = ent
    sl = (slice(y0, y1), slice(x0, x1))
    mk = pc >= 0; d = np.where(mk, dc, np.nan); nn = nc.astype(np.float32); pp = pc.astype(np.int32)
    # v10: real surface detail (seams, pockets, creases, stitching) from the model's detail maps
    tex = getattr(V, 'tex', None); bump = None; nn_s = nn
    if tex is not None and DETAIL: depth_jump = min(depth_jump, tex.get('dj', 2.4)); minlen = min(minlen, 10)   # people: a limb in front of the body gets its contour
    if tex is not None and DETAIL and cache.get(tag + '#x') is not None and tex.get('maps'):
        X_, tx_ = cache[tag + '#x']
        nn, bump = DT.normal_detail(nn_s, X_, tx_, tex['maps'], strength=tex.get('strength', 1.6))
    # distance fade: far things get lighter, thinner, less hatched (atmospheric perspective)
    fz = 1.0
    if fade:
        zm = float(np.nanmedian(d)); cd = float(np.linalg.norm(cam.pos - cam.t)); fz = float(np.clip(((cd + 120.0) / max(zm, 1.0)) ** 0.75, 0.42, 1.12))
    lines = lines * (0.72 + 0.28 * fz); hatch = hatch * (0.35 + 0.65 * fz); sil_w = sil_w * (0.55 + 0.45 * fz)   # v9: far lines stay crisp
    ink.cur_fz = fz
    for g in ignore_ids: pp[pp == g] = -2 if False else pp[pp == g]
    # silhouette into the group mask
    lm = ink.Lm.buf[..., 3]
    lm[sl] = np.maximum(lm[sl], (cv2.GaussianBlur(mk.astype(np.float32), (0, 0), 0.8) * 255).astype(np.uint8))
    # cast shadows from the one sun (other objects and itself)
    if sun is not None:
        yy, xx = np.nonzero(mk)
        Pw = unproject(cam, xx + x0 + 0.5, yy + y0 + 0.5, d[yy, xx])
        Pw = Pw + nn[yy, xx] * 2.5                    # nudge off the surface: no shadow acne
        if hasattr(sun, 'test_soft'):
            # v12.2: soft-edged (filtered) shadow, blurred by about one shadow-map texel as it lands on screen, so a close
            # shot doesn't show the map's staircase; wide shots stay as before (the blur never goes below 1.2 px)
            Sf = np.zeros(mk.shape, np.float32); Sf[yy, xx] = sun.test_soft(Pw)
            tx_px = sun.texel() * float(cam.f) / max(1.0, float(np.median(d[yy, xx]))) if len(yy) else 1.0
            sg_ = max(1.2, 0.55 * tx_px)
            Sf = cv2.GaussianBlur(Sf, (0, 0), sg_) * mk
            S = Sf > 0.5
            S = cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            ink.cur_tone[sl] += (cv2.GaussianBlur(Sf, (0, 0), 1.0) if sg_ <= 1.2 else Sf) * shadow_tone
        else:
            S = np.zeros_like(mk); S[yy, xx] = sun.test(Pw)
            S = cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            ink.cur_tone[sl] += cv2.GaussianBlur(S.astype(np.float32), (0, 0), 1.2) * shadow_tone
        cs_, _ = cv2.findContours(S.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for ci, c in enumerate(cs_):
            if cv2.contourArea(c) < 25 or CLEAN: continue
            poly = c[:, 0, :].astype(np.float32) + np.array([x0, y0], np.float32)
            ink.hatch_poly(poly, 0.85, 4.6, w=1.2, alpha=shadow_hatch * fz, tag=tag + 'cs%d' % ci, jitter=0.7, gap=0.08)
            if False:                                 # v15: no cross-hatch (too dark)
                ink.hatch_poly(poly, -0.55, 6.5, w=1.1, alpha=shadow_hatch * 0.55 * fz, tag=tag + 'cx%d' % ci, jitter=0.7, gap=0.15)
    # lighting (soft, wraps a little), facing ratio for a rim
    lit = np.clip((nn @ LIGHT) * 0.5 + 0.5, 0, 1)
    face = np.abs(nn[..., 2])
    shade = np.where(mk, np.clip(0.08 + 1.33 * lit ** 1.8, 0, 1), 1.0)       # v9: lit faces stay paper-white, like the reference
    if ao is not None:                                # contact shadows / creases / corners
        aos = ao[sl] * mk
        if CLEAN: aos = aos * 0.45                     # clean: contact shadows stay gentle (thin limbs went grey)
        shade = np.where(mk, shade * (1 - ao_k * aos), 1.0)
        ink.cur_tone[sl] += cv2.GaussianBlur((aos ** 1.3).astype(np.float32), (0, 0), 1.0) * 0.25
    # soft graphite tone (smudged) + ink wash
    tone_map = (np.clip(0.62 - shade, 0, 1) * 0.6 + (1 - shade) * 0.22) * mk * tone
    if style:
        for g, st in style.items():
            tone_map += (pp == g) * st['tone'] * (0.75 if CLEAN else 1.0)
            if st.get('hatch'):
                ang, sp, al = st['hatch']
                bm = ((pp == g) & mk).astype(np.uint8)
                cs_, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for ci, c in enumerate(cs_):
                    if cv2.contourArea(c) < 30: continue
                    poly = c[:, 0, :].astype(np.float32) + np.array([x0, y0], np.float32)
                    ink.hatch_poly(poly, ang, sp, w=1.2, alpha=al, tag=tag + 'g%d_%d' % (g, ci), jitter=0.8, gap=0.06)
    if CLEAN: tone_map = tone_map * 1.25
    if CLEAN and style:                              # glass: a faint navy tint and two light diagonal reflection streaks
        for g, st in style.items():
            if st.get('navy'):                      # v12: liquids (coffee, water in a glass) are navy
                ink.cur_wa[sl] = np.maximum(ink.cur_wa[sl], ((pp == g) & mk) * float(st['navy']))
            if not st.get('refl'): continue
            gm_ = (pp == g) & mk
            if gm_.sum() < 30: continue
            ys_, xs_ = np.nonzero(gm_); bx0, bx1, by0 = xs_.min(), xs_.max(), ys_.min()
            yy_, xx_ = np.mgrid[0:gm_.shape[0], 0:gm_.shape[1]].astype(np.float32)
            span = max(8.0, float(bx1 - bx0))
            q_ = ((xx_ - bx0) + 0.75 * (yy_ - by0)) / span          # runs along a 53-degree slant
            streak = np.exp(-((q_ - 0.30) / 0.075) ** 2) + 0.7 * np.exp(-((q_ - 0.47) / 0.025) ** 2)
            streak = cv2.GaussianBlur((streak * gm_).astype(np.float32), (0, 0), 1.2)
            tone_map = tone_map - streak * 0.35
            ink.cur_wa[sl] = np.maximum(ink.cur_wa[sl], gm_ * (0.20 - 0.17 * np.clip(streak, 0, 1)))
    ink.cur_tone[sl] += cv2.GaussianBlur(tone_map.astype(np.float32), (0, 0), 2.5 if CLEAN else 1.5) * (0.7 + 0.3 * fz)
    # hatching: mid tones one direction, darks cross-hatched; strokes run along the form
    bands = [] if CLEAN else [(0.42, 1.05, 6.0, 0.42), (0.26, -0.45, 5.0, 0.48)]   # v15: two lighter value bands
    for bi, (thr, ang, sp, al) in enumerate(bands):
        bm = (shade < thr) & mk
        bm = cv2.morphologyEx(bm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for ci, c in enumerate(cs):
            if cv2.contourArea(c) < 40: continue
            poly = c[:, 0, :].astype(np.float32) + np.array([x0, y0], np.float32)
            ink.hatch_poly(poly, ang, sp, w=1.3, alpha=al * hatch, tag=tag + 'h%d_%d' % (bi, ci), jitter=0.9, gap=0.08)
    # lines: occluding contours (depth jumps), creases (normal turns), part borders
    dpad = np.nan_to_num(d, nan=1e9)
    gx = np.abs(np.diff(dpad, axis=1, append=dpad[:, -1:])); gy = np.abs(np.diff(dpad, axis=0, append=dpad[-1:, :]))
    occ = ((gx > depth_jump) | (gy > depth_jump)) & mk
    ndx = (nn_s[:, 1:, :] * nn_s[:, :-1, :]).sum(-1); ndy = (nn_s[1:, :, :] * nn_s[:-1, :, :]).sum(-1)
    cr = np.zeros_like(mk)
    ct = math.cos(math.radians(crease_deg))
    cr[:, :-1] |= (ndx < ct) & mk[:, :-1] & mk[:, 1:]
    cr[:-1, :] |= (ndy < ct) & mk[:-1, :] & mk[1:, :]
    pb = np.zeros_like(mk)
    if lines > 0:
        pq = pp.copy()
        for g in ignore_ids: pq[pq == g] = -5
        # v12 hands: a finger (51-55 / 61-65) and its own palm (50 / 60), and a palm and the bare arm (0), are one skin:
        # a line between them only where one really is in front of the other
        kin = lambda A, B: (((A // 10 == B // 10) & (A >= 50) & (A < 70) & ((A % 10 == 0) | (B % 10 == 0))) |
                            (((A == 0) & ((B == 50) | (B == 60))) | ((B == 0) & ((A == 50) | (A == 60)))))
        kx = kin(pq[:, 1:], pq[:, :-1]) & ~(gx[:, :-1] > 0.9); ky = kin(pq[1:, :], pq[:-1, :]) & ~(gy[:-1, :] > 0.9)
        pb[:, :-1] |= (pq[:, 1:] != pq[:, :-1]) & mk[:, :-1] & mk[:, 1:] & (pq[:, 1:] != -5) & (pq[:, :-1] != -5) & ~kx
        pb[:-1, :] |= (pq[1:, :] != pq[:-1, :]) & mk[:-1, :] & mk[1:, :] & (pq[1:, :] != -5) & (pq[:-1, :] != -5) & ~ky
    edge = (occ | (cr if creases else False) | pb).astype(np.uint8)
    for g in quiet_ids: edge[pp == g] = 0        # no inner lines on these parts (e.g. the face)
    if style:                                     # 'plain' parts (casual shirt): no seams or folds, only real overlaps
        for g, st in style.items():
            if st.get('plain'): sel_ = pp == g; edge[sel_] = occ[sel_]
    if style:                                     # v9 'soft' parts (leaf crowns): only big overlaps draw a line
        for g, st in style.items():
            if st.get('soft'):
                sel_ = pp == g; big = ((gx > 60.0) | (gy > 60.0)) & mk; edge[sel_] = big[sel_]
            if st.get('scribble'):                # little leaf curls, more of them on the shadow side
                gm_ = ((pp == g) & mk); 
                if gm_.sum() > 200:
                    rs_ = np.random.default_rng(abs(hash(tag)) % (2 ** 31)); u_ = ink.u
                    ys_, xs_ = np.nonzero(gm_); n_ = int(gm_.sum() / (520 * u_ * u_))
                    for q_ in rs_.choice(len(xs_), size=min(n_, len(xs_)), replace=False):
                        cx_, cy_ = xs_[q_], ys_[q_]
                        if rs_.random() > 0.35 + 0.65 * (1 - shade[cy_, cx_]): continue
                        r_ = rs_.uniform(5, 10) * u_; a0 = rs_.uniform(0, 6.28); sp_ = rs_.uniform(2.2, 3.6)
                        th = np.linspace(a0, a0 + sp_, 9)
                        pts_ = np.c_[cx_ + x0 + r_ * np.cos(th), cy_ + y0 + r_ * 0.8 * np.sin(th)].astype(np.float32)
                        ink.ribbon(ink.Lp, pts_, 1.5, 0.7, wob=0.6, tag=tag + 'lf%d' % q_, fibers=1)
    es = None
    if strong and lines > 0 and CLEAN:               # v10: overlaps and part borders in the outline's own dark burgundy
        es = edge & (occ | pb | (cr if (creases and crease_deg >= 50) else False)).astype(np.uint8)
        if style:                                     # 'fine' parts (wheel spokes, lamps): their borders stay thin graphite
            for g, st in style.items():
                if st.get('fine'): es[cv2.dilate((pp == g).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
        edge = edge & (1 - es)
        es = cv2.morphologyEx(es, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    if es is not None:
        fs_ = np.zeros((H, W), np.uint8); fs_[sl] = es
        from tbink import BURG_W as _BW
        sw = float(strong) if not isinstance(strong, bool) else 0.95
        contours_to_strokes(ink, fs_, tag + 'sl', w=3.6 * _BW * sw * (0.6 + 0.4 * fz), alpha=min(1.0, 0.70 + 0.30 * fz), wob=0.5, minlen=minlen, layer=ink.Lb)
    if lines > 0:
        full = np.zeros((H, W), np.uint8); full[sl] = edge
        shf = np.ones((H, W), np.float32); shf[sl] = shade
        contours_to_strokes(ink, full, tag + 'ln', w=2.0 * lines, alpha=0.92 * min(1.0, 0.78 + 0.22 * fz), minlen=minlen, shade=shf)
    if tex is not None and DETAIL:
        rect_ = (y0, y1, x0, x1)
        if bump is not None and lines > 0:                 # fine lines along seams, pocket edges, hems, creases, stitching
            dl = DT.detail_lines(bump, mk, thr=tex.get('line_thr', 0.30))
            for g in quiet_ids: dl[pp == g] = 0
            fl_ = np.zeros((H, W), np.uint8); fl_[sl] = dl
            contours_to_strokes(ink, fl_, tag + 'dl', w=1.35 * lines, alpha=0.78, wob=0.5, minlen=max(8, int(10 * ink.u)))
        if tex.get('folds'):
            DT.fold_strokes(ink, cam, tex['folds'], rect_, dc, pp, tag, w=1.5 * lines, alpha=0.8 * min(1.0, 0.6 + 0.4 * fz), shade=shade)
        if tex.get('hair') is not None:
            DT.surface_strokes(ink, cam, V, N, T, I, [tex['hair']], rect_, dc, pp, tag, lit=lit, w=1.3 * lines, per_cm2=0.9, length=3.4, alpha=0.85)
        if tex.get('hatch'):                               # form hatching on the cloth's shadow side
            DT.surface_strokes(ink, cam, V, N, T, I, list(tex['hatch']), rect_, dc, pp, tag, lit=lit, w=1.1 * lines, per_cm2=tex.get('hatch_n', 0.16),
                               length=7.5, alpha=0.5 * min(1.0, 0.5 + 0.5 * fz), mode='shade', nmax=2600)
    # pencil around the silhouette (darker than the burgundy, like a drawn contour)
    sil_ = np.zeros((H, W), np.uint8); sil_[sl] = mk
    cs, _ = cv2.findContours(sil_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for ci, c in enumerate(cs):
        if len(c) < 12 or not sil or CLEAN: continue     # clean mode: ink.end draws the one outline
        pts = c[:, 0, :].astype(np.float32)
        pts = cv2.GaussianBlur(np.vstack([pts[-6:], pts, pts[:6]]).reshape(-1, 1, 2), (1, 5), 0).reshape(-1, 2)[6:-6]
        ink.ribbon(ink.Lp, resample(np.vstack([pts, pts[:3]]), 4 * ink.u), sil_w, 0.95, wob=1.0, tag=tag + 'sil%d' % ci, fibers=1)
    if wash and not CLEAN:
        for ci, c in enumerate(cs):
            if len(c) >= 12: ink.inkwash(c[:, 0, :].astype(np.float32), wash, tag=tag + 'w%d' % ci, bloom=False, edge=0.6, wob=2)
    return (x0, y0, x1, y1)
