"""hero.py - render ONE pencil object (or a small group of objects / a figure) big on plain paper, for thumbnails.

    from hero import hero
    img = hero(items, target=(0, 40, 0), dist=420, yaw=30, pitch=12, out='hero.png')
items: list of (mesh, style, tag) where mesh = (V, N, T, I) from vframe.pbox / pell / merge, actor2.man(...), a set group,
style = a pencil style dict {label: dict(tone=0..1, hatch=(angle, spacing, alpha) or None)}.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ('ink', 'scene'): sys.path.insert(0, os.path.join(ROOT, p))
import numpy as np, cv2
from vframe import Shot, Cam, W, H, pbox
from tbink import to_u8

def hero(items, target=(0, 40, 0), dist=420, yaw=30.0, pitch=12.0, f=2500, sun_dir=(0.45, 1.0, -0.55), shadow=True, out=None):
    use_floor = False
    cam = Cam(W, H, target=target, yaw=yaw, pitch=pitch, dist=dist, f=f)
    env = {}
    if use_floor:
        lo = min(float(m[0][:, 1].min()) for m, _, _ in items)
        env['floor'] = pbox((target[0], lo - 1, target[2]), (3000, 2, 3000))
    sh = Shot('hero', cam, env, [(-900, 'floor', dict(tone=0.0, hatch=0.0, outline=False, out_w=0.0))] if use_floor else [],
              sun_dir=sun_dir, static_casters=['floor'] if use_floor else [])
    its = []
    for k, (m, style, tag) in enumerate(items):
        V, N, T, I = m
        its.append(dict(layer=100 + k, V=V, N=N, T=T, I=I, style=style, tag=tag, crease=50, minlen=10))
    img = sh.frame(0, 0.0, its, plate=False)
    if shadow:                       # soft graphite contact shadow under the object (no floor lines on the paper)
        from vframe import P3
        pts = np.vstack([np.asarray(P3(cam, m[0][::max(1, len(m[0]) // 4000)])) for m, _, _ in items])
        if len(pts):
            xs, ys = pts[:, 0], pts[:, 1]
            m = np.zeros((H, W), np.float32)
            cx, w_ = (xs.min() + xs.max()) / 2, (xs.max() - xs.min()) / 2
            cv2.ellipse(m, (int(cx + w_ * 0.06), int(ys.max() - 2)), (int(w_ * 0.95), int(max(8, w_ * 0.10))), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), max(4, w_ * 0.06)) * 0.30
            obj = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(obj, cv2.convexHull(pts.astype(np.int32)), 1)
            m = m * (1 - cv2.GaussianBlur(obj.astype(np.float32), (0, 0), 2))
            img = img * (1 - m[..., None])
    if out: cv2.imwrite(out, to_u8(img)[:, :, ::-1])
    return img

if __name__ == '__main__':
    from vframe import merge, rot
    # test: a stack of three books
    S = {0: dict(tone=0.25, hatch=(0.9, 5.0, 0.4)), 1: dict(tone=0.08, hatch=None), 2: dict(tone=0.45, hatch=(1.4, 4.0, 0.5))}
    books = merge(pbox((0, 4, 0), (60, 8, 42), label=0), pbox((2, 12.5, -1), (56, 9, 40), R=rot(0, 8, 0), label=2),
                  pbox((-1, 21, 1), (58, 8, 41), R=rot(0, -6, 0), label=0))
    hero([(books, S, 'books')], target=(0, 14, 0), dist=230, out=sys.argv[1] if len(sys.argv) > 1 else '/tmp/hero.png')
    print('ok')
