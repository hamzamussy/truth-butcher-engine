"""zraster.py - vectorized numpy z-buffer rasterizer for small-triangle meshes.

zbuffer(xy, z, nrm, tris, tid, W, H) -> depth(H,W) [inf = empty], normal(H,W,3), tri_id(H,W) [-1 = empty]
Triangles bigger than 32 px are subdivided first. Nearest surface wins per pixel.
"""
import numpy as np, os
try:
    from numba import njit
    _HAVE_NUMBA = os.environ.get('TB_NUMBA', '1') == '1'
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    @njit(cache=True)
    def _raster_nb(xy, z, nrm, tris, tid, W, H, depth, N, O):
        for k in range(tris.shape[0]):
            i0, i1, i2 = tris[k, 0], tris[k, 1], tris[k, 2]
            ax, ay = xy[i0, 0], xy[i0, 1]; bx, by = xy[i1, 0], xy[i1, 1]; cx_, cy_ = xy[i2, 0], xy[i2, 1]
            den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            if abs(den) < 1e-12: continue
            x0 = int(np.floor(min(ax, bx, cx_))); x1 = int(np.ceil(max(ax, bx, cx_))) + 1
            y0 = int(np.floor(min(ay, by, cy_))); y1 = int(np.ceil(max(ay, by, cy_))) + 1
            if x0 < 0: x0 = 0
            if y0 < 0: y0 = 0
            if x1 > W: x1 = W
            if y1 > H: y1 = H
            for py in range(y0, y1):
                fy = py + 0.5
                for px in range(x0, x1):
                    fx = px + 0.5
                    w0 = ((by - cy_) * (fx - cx_) + (cx_ - bx) * (fy - cy_)) / den
                    w1 = ((cy_ - ay) * (fx - cx_) + (ax - cx_) * (fy - cy_)) / den
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6: continue
                    zz = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
                    if zz < depth[py, px]:
                        depth[py, px] = zz; O[py, px] = tid[k]
                        for c in range(3):
                            N[py, px, c] = w0 * nrm[i0, c] + w1 * nrm[i1, c] + w2 * nrm[i2, c]


if _HAVE_NUMBA:
    @njit(cache=True)
    def _raster_nb_attr(xy, z, A, tris, tid, W, H, depth, AB, O):
        K = A.shape[1]
        for k in range(tris.shape[0]):
            i0, i1, i2 = tris[k, 0], tris[k, 1], tris[k, 2]
            ax, ay = xy[i0, 0], xy[i0, 1]; bx, by = xy[i1, 0], xy[i1, 1]; cx_, cy_ = xy[i2, 0], xy[i2, 1]
            den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            if abs(den) < 1e-12: continue
            x0 = int(np.floor(min(ax, bx, cx_))); x1 = int(np.ceil(max(ax, bx, cx_))) + 1
            y0 = int(np.floor(min(ay, by, cy_))); y1 = int(np.ceil(max(ay, by, cy_))) + 1
            if x0 < 0: x0 = 0
            if y0 < 0: y0 = 0
            if x1 > W: x1 = W
            if y1 > H: y1 = H
            for py in range(y0, y1):
                fy = py + 0.5
                for px in range(x0, x1):
                    fx = px + 0.5
                    w0 = ((by - cy_) * (fx - cx_) + (cx_ - bx) * (fy - cy_)) / den
                    w1 = ((cy_ - ay) * (fx - cx_) + (ax - cx_) * (fy - cy_)) / den
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6: continue
                    zz = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
                    if zz < depth[py, px]:
                        depth[py, px] = zz; O[py, px] = tid[k]
                        for c in range(K):
                            AB[py, px, c] = w0 * A[i0, c] + w1 * A[i1, c] + w2 * A[i2, c]


def zbuffer_attr(xy, z, A, tris, tid, W, H):
    """like zbuffer, but carries any per-vertex attributes A (n, k): columns 0..2 are the normal (re-normalised),
    the rest (uv, tangent, ...) are interpolated as they are. Returns depth, attributes (H, W, k), tri id"""
    xy = np.asarray(xy, np.float64); z = np.asarray(z, np.float64)
    A = np.ascontiguousarray(A, np.float64); tris = np.asarray(tris, np.int64); tid = np.asarray(tid, np.int64)
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
    keep = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (z[tris].min(1) > 1)
    D = np.full((H, W), np.inf); AB = np.zeros((H, W, A.shape[1])); O = np.full((H, W), -1, np.int64)
    _raster_nb_attr(xy, z, A, np.ascontiguousarray(tris[keep]), np.ascontiguousarray(tid[keep]), int(W), int(H), D, AB, O)
    AB[..., :3] /= np.maximum(np.linalg.norm(AB[..., :3], axis=2, keepdims=True), 1e-9)
    return D, AB, O


def _subdivide(xy, z, nrm, tris, tid, maxpx=30.0):
    for _ in range(3):
        a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
        ext = np.maximum(np.max([a, b, c], 0) - np.min([a, b, c], 0), 0).max(1)
        big = ext > maxpx
        if not big.any(): break
        T = tris[big]; n0 = len(xy)
        m = len(T)
        # midpoints of the three edges
        e01 = np.arange(m) + n0; e12 = e01 + m; e20 = e12 + m
        def mid(A, B): return (A + B) * 0.5
        xy = np.vstack([xy, mid(xy[T[:, 0]], xy[T[:, 1]]), mid(xy[T[:, 1]], xy[T[:, 2]]), mid(xy[T[:, 2]], xy[T[:, 0]])])
        z = np.concatenate([z, mid(z[T[:, 0]], z[T[:, 1]]), mid(z[T[:, 1]], z[T[:, 2]]), mid(z[T[:, 2]], z[T[:, 0]])])
        nrm = np.vstack([nrm, mid(nrm[T[:, 0]], nrm[T[:, 1]]), mid(nrm[T[:, 1]], nrm[T[:, 2]]), mid(nrm[T[:, 2]], nrm[T[:, 0]])])
        new = np.vstack([np.c_[T[:, 0], e01, e20], np.c_[e01, T[:, 1], e12], np.c_[e20, e12, T[:, 2]], np.c_[e01, e12, e20]])
        tris = np.vstack([tris[~big], new]); tid = np.concatenate([tid[~big], np.tile(tid[big], 4)])
    return xy, z, nrm, tris, tid

def zbuffer(xy, z, nrm, tris, tid, W, H):
    xy = np.asarray(xy, np.float64); z = np.asarray(z, np.float64)
    nrm = np.asarray(nrm, np.float64); tris = np.asarray(tris, np.int64); tid = np.asarray(tid, np.int64)
    if _HAVE_NUMBA:                                   # v16: compiled rasteriser, same rules, ~100x faster
        a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
        lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
        keep = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (z[tris].min(1) > 1)
        D = np.full((H, W), np.inf); Nn = np.zeros((H, W, 3)); O = np.full((H, W), -1, np.int64)
        _raster_nb(xy, z, nrm, np.ascontiguousarray(tris[keep]), np.ascontiguousarray(tid[keep]), int(W), int(H), D, Nn, O)
        Nn /= np.maximum(np.linalg.norm(Nn, axis=2, keepdims=True), 1e-9)
        return D, Nn, O
    # cull triangles fully off-screen or behind
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
    keep = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (z[tris].min(1) > 1)
    tris, tid = tris[keep], tid[keep]
    xy, z, nrm, tris, tid = _subdivide(xy, z, nrm, tris, tid)
    depth = np.full(H * W, np.inf); owner = np.full(H * W, -1, np.int64)
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(np.int64)
    ext = (np.ceil(np.maximum(np.maximum(a, b), c)).astype(np.int64) - lo).max(1) + 1
    # big triangles: rasterised one by one over their (clipped) bounding box
    bigD = np.full((H, W), np.inf); bigN = np.zeros((H, W, 3)); bigO = np.full((H, W), -1, np.int64)
    for k in np.nonzero(ext > 32)[0]:
        A, B, C = a[k], b[k], c[k]
        x0 = max(int(np.floor(min(A[0], B[0], C[0]))), 0); x1 = min(int(np.ceil(max(A[0], B[0], C[0]))) + 1, W)
        y0 = max(int(np.floor(min(A[1], B[1], C[1]))), 0); y1 = min(int(np.ceil(max(A[1], B[1], C[1]))) + 1, H)
        if x1 <= x0 or y1 <= y0: continue
        den = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
        if abs(den) < 1e-12: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; cx = xx + 0.5; cy = yy + 0.5
        w0 = ((B[1] - C[1]) * (cx - C[0]) + (C[0] - B[0]) * (cy - C[1])) / den
        w1 = ((C[1] - A[1]) * (cx - C[0]) + (A[0] - C[0]) * (cy - C[1])) / den
        w2 = 1 - w0 - w1
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any(): continue
        T_ = tris[k]
        zz = w0 * z[T_[0]] + w1 * z[T_[1]] + w2 * z[T_[2]]
        sub = bigD[y0:y1, x0:x1]
        upd = ins & (zz < sub)
        if not upd.any(): continue
        sub[upd] = zz[upd]
        nn = w0[..., None] * nrm[T_[0]] + w1[..., None] * nrm[T_[1]] + w2[..., None] * nrm[T_[2]]
        bigN[y0:y1, x0:x1][upd] = nn[upd]; bigO[y0:y1, x0:x1][upd] = tid[k]
    cand_idx, cand_z, cand_t, cand_w = [], [], [], []
    for S in (2, 4, 8, 16, 32):
        sel = np.nonzero((ext <= S) & (ext > S // 2 if S > 2 else ext <= 2))[0]
        if len(sel) == 0: continue
        for ch in np.array_split(sel, max(1, len(sel) * S * S // 4_000_000 + 1)):
            oy, ox = np.mgrid[0:S, 0:S]; ox = ox.ravel(); oy = oy.ravel()
            px = lo[ch, 0][:, None] + ox[None]; py = lo[ch, 1][:, None] + oy[None]
            cx, cy = px + 0.5, py + 0.5
            A, B, C = a[ch], b[ch], c[ch]
            den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
            ok = np.abs(den) > 1e-12
            den = np.where(ok, den, 1.0)
            w0 = ((B[:, 1] - C[:, 1])[:, None] * (cx - C[:, 0][:, None]) + (C[:, 0] - B[:, 0])[:, None] * (cy - C[:, 1][:, None])) / den[:, None]
            w1 = ((C[:, 1] - A[:, 1])[:, None] * (cx - C[:, 0][:, None]) + (A[:, 0] - C[:, 0])[:, None] * (cy - C[:, 1][:, None])) / den[:, None]
            w2 = 1 - w0 - w1
            ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & ok[:, None] & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            if not ins.any(): continue
            T = tris[ch]
            zz = w0 * z[T[:, 0]][:, None] + w1 * z[T[:, 1]][:, None] + w2 * z[T[:, 2]][:, None]
            r, k = np.nonzero(ins)
            cand_idx.append(py[r, k] * W + px[r, k]); cand_z.append(zz[r, k]); cand_t.append(ch[r])
            cand_w.append(np.c_[w0[r, k], w1[r, k], w2[r, k]])
    if not cand_idx:
        bigN /= np.maximum(np.linalg.norm(bigN, axis=2, keepdims=True), 1e-9)
        return bigD, bigN, bigO
    idx = np.concatenate(cand_idx); zz = np.concatenate(cand_z); tt = np.concatenate(cand_t); ww = np.vstack(cand_w)
    order = np.lexsort((zz, idx))                       # per pixel, nearest first
    idx, zz, tt, ww = idx[order], zz[order], tt[order], ww[order]
    first = np.ones(len(idx), bool); first[1:] = idx[1:] != idx[:-1]
    idx, zz, tt, ww = idx[first], zz[first], tt[first], ww[first]
    depth[idx] = zz; owner[idx] = tid[tt]
    T = tris[tt]
    nn = ww[:, 0:1] * nrm[T[:, 0]] + ww[:, 1:2] * nrm[T[:, 1]] + ww[:, 2:3] * nrm[T[:, 2]]
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    N = np.zeros((H * W, 3)); N[idx] = nn
    D = depth.reshape(H, W); N = N.reshape(H, W, 3); O = owner.reshape(H, W)
    bm = bigD < D
    D[bm] = bigD[bm]; O[bm] = bigO[bm]; nb = bigN[bm]; N[bm] = nb / np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-9)
    return D, N, O
