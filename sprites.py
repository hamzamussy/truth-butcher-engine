"""sprites.py - pencil-drawn props for the edit (cleaver, chopping block) made with the same ink engine as
the scenes, cached as PNG + mask. Every sprite is drawn once per boil phase (3 hand-redraws)."""
import os, sys, math, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ink'))
from tbink import Ink, to_u8
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)

def _ellipse(cx, cy, rx, ry, a0=0, a1=2 * math.pi, n=60):
    th = np.linspace(a0, a1, n); return np.c_[cx + rx * np.cos(th), cy + ry * np.sin(th)].astype(np.float32)

def _mk_ink(W, H, frame):
    ink = Ink(W, H, accent='navy', seed=3, frame=frame); ink.u = 1.0
    return ink

def cleaver(phase=0):
    """butcher's cleaver, blade pointing down. returns (rgb float 0-1, alpha 0-1), size 1000x520"""
    fn = os.path.join(CACHE, 'cleaver_%d.npz' % phase)
    if os.path.exists(fn):
        d = np.load(fn); return d['rgb'], d['a']
    W, H = 1000, 520
    ink = _mk_ink(W, H, phase * 4)
    ink.set_rate(4)
    blade = np.vstack([[300, 70], [905, 62], [945, 100], [952, 360],
                       _ellipse(620, 300, 330, 120, 0.05, math.pi - 0.05, 30)[::1] * [1, 1] + [0, 0]][:-0] if False else
                      [[300, 70], [900, 60], [940, 92], [948, 330], [930, 380], [860, 408], [700, 425], [520, 425], [380, 412], [300, 395]]).astype(np.float32)
    handle = np.array([[30, 112], [70, 92], [300, 98], [300, 172], [70, 178], [30, 160]], np.float32)
    bolster = np.array([[290, 88], [322, 82], [322, 186], [290, 182]], np.float32)
    # handle (dark wood)
    ink.begin(10); ink.sil(handle)
    ink.cur_tone += 0  # keep API
    ink.hatch_poly(handle, 0.08, 4.0, w=1.6, alpha=0.75, tag='hh', jitter=0.8)
    ink.hatch_poly(handle, -0.9, 6.0, w=1.3, alpha=0.45, tag='hx', jitter=0.8)
    ink.inkwash(handle, 0.55, tag='hw', bloom=False, edge=0.6, wob=2)
    for k, x in enumerate((95, 165, 235)):
        c = _ellipse(x, 135, 11, 11, n=20); ink.pencil_line(np.vstack([c, c[:2]]), w=2.2, alpha=0.9, wob=0.6, tag='rv%d' % k)
    ink.end(out_w=4.0, tag='handle', shadow=False)
    # blade (steel): light, streaky highlights, a bevel along the edge, a hole near the spine
    ink.begin(20); ink.sil(blade)
    ink.hatch_poly(blade, 1.2, 9.0, w=1.2, alpha=0.30, tag='bh', jitter=1.0, gap=0.35)
    ink.inkwash(blade, 0.16, tag='bw', bloom=True, edge=0.7, wob=4)
    bev = np.array([[305, 352], [520, 372], [700, 372], [860, 356], [935, 322]], np.float32)
    ink.pencil_line(bev, w=1.8, alpha=0.7, wob=1.0, tag='bev')
    edge = np.array([[300, 395], [380, 412], [520, 425], [700, 425], [860, 408], [930, 380]], np.float32)
    ink.pencil_line(edge, w=2.4, alpha=0.85, wob=0.8, tag='edge')
    hole = _ellipse(860, 130, 30, 30, n=30)
    ink.pencil_line(np.vstack([hole, hole[:3]]), w=2.4, alpha=0.95, wob=0.6, tag='hole')
    ink.inkwash(hole, 0.6, tag='hlw', bloom=False, edge=0.5, wob=1)
    for k in range(5):
        y = 120 + k * 45; ink.pencil_line(np.array([[340, y], [760, y - 8]], np.float32), w=1.0, alpha=0.25, wob=2.0, tag='st%d' % k)
    ink.end(out_w=4.0, tag='blade', shadow=False)
    ink.begin(30); ink.sil(bolster); ink.hatch_poly(bolster, 1.5, 3.5, w=1.4, alpha=0.6, tag='bo'); ink.end(out_w=3.0, tag='bol', shadow=False)
    rgb = ink.render(final_noise=False)
    m = np.zeros((H, W), np.uint8)
    for poly in (blade, handle, bolster): cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8)); a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.5)
    np.savez_compressed(fn, rgb=rgb.astype(np.float32), a=a.astype(np.float32))
    return rgb, a

def block(n, phase=0):
    """chopping block with n tally cuts on its face. size 640x460"""
    fn = os.path.join(CACHE, 'block_%d_%d.npz' % (n, phase))
    if os.path.exists(fn):
        d = np.load(fn); return d['rgb'], d['a']
    W, H = 640, 460
    ink = _mk_ink(W, H, phase * 4); ink.set_rate(4)
    top = _ellipse(320, 150, 270, 72)
    body = np.vstack([_ellipse(320, 150, 270, 72, math.pi, 2 * math.pi, 40)[::-1][::-1],
                      _ellipse(320, 390, 270, 60, 0, math.pi, 40)]).astype(np.float32)
    body = np.vstack([[50, 150], [50, 390], _ellipse(320, 390, 270, 60, math.pi, 0, 40)[::-1][::-1], [590, 390], [590, 150]]).astype(np.float32)
    body = np.vstack([_ellipse(320, 150, 270, 72, 0, math.pi, 40), [[50, 150], [50, 390]], _ellipse(320, 390, 270, 60, math.pi, 0, 40)[::-1], [[590, 390], [590, 150]]]).astype(np.float32)
    body = np.vstack([[[50, 150]], [[50, 390]], _ellipse(320, 390, 270, 60, math.pi, 2 * math.pi + 0, 40)[::-1] * 0 + _ellipse(320, 390, 270, 60, math.pi, 0, 40), [[590, 150]]]).astype(np.float32)
    ink.begin(10); ink.sil(body)
    ink.hatch_poly(body, 1.57, 7.0, w=1.3, alpha=0.40, tag='grain', jitter=1.6, gap=0.2)
    ink.inkwash(body, 0.30, tag='bw', bloom=True, edge=0.7, wob=4)
    ink.end(out_w=4.0, tag='body', shadow=False)
    ink.begin(20); ink.sil(top)
    for k, r in enumerate((0.85, 0.65, 0.45, 0.25)):
        e = _ellipse(320 + 6 * k, 150 + 2 * k, 270 * r, 72 * r, n=50)
        ink.pencil_line(np.vstack([e, e[:2]]), w=1.1, alpha=0.35, wob=2.0, tag='ring%d' % k)
    ink.inkwash(top, 0.10, tag='tw', bloom=False, edge=0.6, wob=3)
    ink.end(out_w=4.0, tag='top', shadow=False)
    # tally cuts on the front face, the fifth one across (like a real tally)
    ink.begin(30)
    for k in range(n):
        g, i = divmod(k, 5)
        x0 = 110 + g * 200 + i * 34
        if i < 4:
            q = np.array([[x0, 250], [x0 + 6, 345]], np.float32)
        else:
            q = np.array([[x0 - 150, 268], [x0 - 5, 328]], np.float32)
        ink.ribbon(ink.Lp, q, 7.0, 1.0, wob=0.8, tag='cut%d' % k)
        ink.ribbon(ink.Lp, q + [3, 2], 3.0, 0.6, wob=0.8, tag='cuts%d' % k)
    ink.P = np.maximum(ink.P, ink.Lp.a()); ink.Lp.clear()
    rgb = ink.render(final_noise=False)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [body.astype(np.int32)], 255); cv2.fillPoly(m, [top.astype(np.int32)], 255)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8)); a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.5)
    np.savez_compressed(fn, rgb=rgb.astype(np.float32), a=a.astype(np.float32))
    return rgb, a

if __name__ == '__main__':
    c, a = cleaver(0); b, ba = block(7, 0)
    def onwhite(rgb, a): return to_u8(rgb * a[..., None] + (1 - a[..., None]))[:, :, ::-1]
    cv2.imwrite('/tmp/claude-0/-home-claude/b356e967-0f1a-5b2c-adb5-d0a9ec63991a/scratchpad/sprites.png', np.hstack([cv2.resize(onwhite(c, a), (640, 333)), cv2.resize(onwhite(b, ba), (463, 333))]))
