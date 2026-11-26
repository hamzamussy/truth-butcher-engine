"""bgstrokes.py - animated scribbled pencil smoke for empty backgrounds (v3).

Used when there is no environment: the narrator alone on paper, or a scene with only a person or an object.
field(W, H, t) returns a darkness layer (0..1) to multiply onto the paper as graphite.

What it looks like: loose pencil SCRIBBLE - fast back-and-forth shading strokes, many overlapping layers, slightly
blurred so it reads as soft rubbed graphite, not crisp lines. It gathers in long wispy diagonal bands with gaps of
clean paper between them, like drifting smoke.

How it moves: like a wave of smoke swaying side to side. The bands roll gently left and right (a travelling wave:
higher parts lag behind lower parts), keep slowly changing shape (the smoke curls and thins and thickens), and
drift a little. Updated on twos (12 per second) like the rest of the hand-drawn work.
"""
import math
import numpy as np, cv2, skia

FPS_DRAW = 12.0
ANG = math.radians(32.0)            # general slant of the scribble bands (up to the right)
_TEX = {}
_NOISE = {}


def _scribble_tex(W, H, seed, density):
    """a large tile of pencil scribble (wraps around), graphite darkness 0..1"""
    key = (W, H, seed, round(density, 2))
    if key in _TEX: return _TEX[key]
    rg = np.random.default_rng(seed)
    u = W / 1920.0
    TW, TH = int(W * 1.5), int(H * 1.5)
    buf = np.zeros((TH, TW, 4), np.uint8)
    srf = skia.Surface(buf); cv = srf.getCanvas()
    p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE, Style=skia.Paint.kStroke_Style,
                   StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    n = int(900 * density * (TW * TH) / (1920 * 1080 * 2.25))
    for k in range(n):
        # one scribble: the hand travels along `d` while the pencil zig-zags across it (shading quickly)
        a = ANG + rg.normal(0, 0.25)
        d = np.array([math.cos(a), -math.sin(a)]); nrm = np.array([-d[1], d[0]])
        c = np.array([rg.uniform(0, TW), rg.uniform(0, TH)])
        travel = rg.uniform(140, 460) * u
        amp = rg.uniform(22, 70) * u
        zig = int(travel / (rg.uniform(6.5, 12) * u))
        pts = []
        ph = rg.uniform(0, 6.28)
        for i in range(zig * 2 + 1):
            f = i / (zig * 2)
            env = math.sin(math.pi * f) ** 0.5                                     # thinner at both ends
            side = (1 if i % 2 == 0 else -1) * amp * env * (0.6 + 0.4 * math.sin(f * 7 + ph)) * rg.uniform(0.75, 1.15)
            q = c + d * (travel * (f - 0.5)) + nrm * side + rg.normal(0, 1.4 * u, 2)
            pts.append(q)
        w = rg.uniform(1.8, 3.0) * u; al = rg.uniform(0.12, 0.30)
        for ox in (-TW, 0, TW):
            for oy in (-TH, 0, TH):
                path = skia.Path(); path.moveTo(float(pts[0][0] + ox), float(pts[0][1] + oy))
                for i in range(1, len(pts) - 1, 1):                                  # rounded turns, like a real scribble
                    mid = (pts[i] + pts[i + 1]) / 2
                    path.quadTo(float(pts[i][0] + ox), float(pts[i][1] + oy), float(mid[0] + ox), float(mid[1] + oy))
                p.setStrokeWidth(float(w)); p.setAlphaf(float(al)); cv.drawPath(path, p)
    a = buf[..., 3].astype(np.float32) / 255.0
    # graphite on paper tooth, then a soft blur: rubbed, not crisp
    g = rg.standard_normal((TH, TW)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.9 * u); g /= g.std() + 1e-6
    a = a * np.clip(0.8 + 0.3 * g, 0.3, 1.2)
    a = cv2.GaussianBlur(a, (0, 0), 2.1 * u)
    a = np.clip(a / (np.percentile(a, 99.5) + 1e-6), 0, 1)
    _TEX[key] = a
    return a


def _noise_stack(W, H, seed):
    """a few smooth noise layers (low resolution), used to shape and move the smoke"""
    key = (W, H, seed)
    if key in _NOISE: return _NOISE[key]
    rg = np.random.default_rng(seed + 50)
    sw, sh = 96, 54
    L = [cv2.GaussianBlur(rg.standard_normal((sh * 3, sw * 3)).astype(np.float32), (0, 0), s) for s in (7.0, 4.0, 2.5)]
    L = [l / (l.std() + 1e-6) for l in L]
    _NOISE[key] = L
    return L


def _sample(L, x, y):
    """bilinear sample of a wrapping noise layer at float coords (arrays)"""
    h, w = L.shape
    return cv2.remap(L, (x % w).astype(np.float32), (y % h).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def field(W, H, t, speed=1.0, density=1.0, clear=0.0, seed=3, darkness=1.0, sway=1.0):
    """darkness layer at time t (seconds).
    speed: how fast the smoke rolls and changes;  sway: how far it swings side to side
    density: how much scribble;  clear: how much lighter the middle stays (0 = even);  darkness: overall strength"""
    tq = math.floor(t * FPS_DRAW) / FPS_DRAW * speed
    u = W / 1920.0
    tex = _scribble_tex(W, H, seed, density)
    TH, TW = tex.shape
    N = _noise_stack(W, H, seed)
    # low-res control grid
    sw, sh = 160, 90
    gx, gy = np.meshgrid(np.linspace(0, 1, sw, dtype=np.float32), np.linspace(0, 1, sh, dtype=np.float32))
    # the wave: everything sways left/right; higher up lags behind (a travelling wave), plus slow curling
    wave = (np.sin(2 * math.pi * (0.16 * tq) - gy * 3.2 + gx * 0.8) * 0.055
            + np.sin(2 * math.pi * (0.09 * tq) - gy * 1.7 + 1.3) * 0.035) * sway
    curl_x = _sample(N[1], gx * 60 + tq * 1.1, gy * 34 + 20) * 0.018
    curl_y = _sample(N[1], gx * 60 + 40, gy * 34 - tq * 0.9) * 0.012
    dx = (wave + curl_x + 0.006 * tq) * W                                           # in output pixels
    dy = (curl_y - 0.004 * tq) * H
    # smoke density: long wispy bands along the slant, with clean paper between, slowly reshaping
    s = gx * math.cos(ANG) * (W / H) - gy * math.sin(ANG) * 1.0                       # distance along the slant
    q = gx * math.sin(ANG) * (W / H) + gy * math.cos(ANG)                             # across the slant
    warp = _sample(N[0], gx * 40 + tq * 0.6, gy * 22 - tq * 0.4) * 0.22
    band = 0.5 + 0.5 * np.sin((q + warp + 0.015 * math.sin(tq * 0.7)) * 2 * math.pi * 2.3)
    wisp = _sample(N[2], gx * 80 + dx[..., None][..., 0] / W * 80 - tq * 1.6, gy * 45 + tq * 0.5)
    cloud = _sample(N[0], s * 50 - tq * 0.8, q * 30)
    dens = np.clip(band ** 1.2 * 0.95 + 0.38 * wisp + 0.35 * cloud + 0.05, 0, 1)
    dens = cv2.GaussianBlur(dens, (0, 0), 1.2)
    # full-res maps
    DX = cv2.resize(dx, (W, H), interpolation=cv2.INTER_CUBIC)
    DY = cv2.resize(dy, (W, H), interpolation=cv2.INTER_CUBIC)
    D = cv2.resize(dens.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx = (xx - DX) % TW; my = (yy - DY) % TH
    S = cv2.remap(tex, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    out = S * np.clip(D, 0, 1)
    if clear > 0:
        e = np.exp(-(((xx - W / 2) / (0.34 * W)) ** 2 + ((yy - H * 0.52) / (0.42 * H)) ** 2))
        out = out * (1 - clear * e)
    return np.clip(out * 0.66 * darkness, 0, 1)


GRAPHITE = np.array([0.30, 0.30, 0.33], np.float32)


def apply_rgb(img01, t, **kw):
    """multiply the smoke onto an RGB image in 0..1 (paper shots)"""
    H, W = img01.shape[:2]
    F = field(W, H, t, **kw)[..., None]
    return img01 * (1 - F * (1 - GRAPHITE[None, None, :]))
