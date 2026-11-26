"""gfx.py - shared drawing for the on-top graphics (points counter, outro title): the narrator's flat full-colour look,
made a little rough - wobbly hand-cut edges that shift slightly on twos, a faint second pencil pass along the outline,
light graphite grain inside the fills - plus the slash effects (blade streak, splitting a layer in two, flying bits).
All drawing is in screen pixels on numpy-backed skia surfaces (RGBA)."""
import math, os
import numpy as np, skia, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(os.path.dirname(HERE), 'ink', 'fonts')
_TF = {}
def font(size, name='PatrickHand-Regular.ttf'):
    if name not in _TF: _TF[name] = skia.Typeface.MakeFromFile(os.path.join(FONTS, name))
    return skia.Font(_TF[name], size)

LINE = skia.Color(86, 2, 42); NAVY = skia.Color(29, 22, 63); RED = skia.Color(200, 38, 46)
CREAM = skia.Color(236, 224, 196); STEEL = skia.Color(196, 200, 206); STEEL_D = skia.Color(140, 146, 156)
WOOD = skia.Color(120, 72, 44); DARK = skia.Color(40, 22, 30)

def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def eback(x, k=1.6): x = min(max(x, 0.0), 1.0) - 1; return 1 + x * x * ((k + 1) * x + k)
def ein(x): x = min(max(x, 0.0), 1.0); return x ** 3
def eout(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3

ROUGH = 1.0          # 0 = clean, 1 = the v8 "a bit rough" look

def layer(W, H):
    buf = np.zeros((H, W, 4), np.uint8); return buf, skia.Surface(buf)

def rrect(x, y, w, h, r):
    p = skia.Path(); p.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), r, r)); return p

def _fx(u, seed, dev=1.0):
    """hand-cut wobble: changes a little on twos (seed = frame // 2)"""
    if ROUGH <= 0: return None
    return skia.DiscretePathEffect.Make(9.0 * u, 1.6 * u * ROUGH * dev, int(seed) & 0xffff)

def paint(col, alpha=1.0, stroke=0.0, fx=None):
    p = skia.Paint(AntiAlias=True, Color=col)
    if stroke: p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke); p.setStrokeJoin(skia.Paint.kRound_Join); p.setStrokeCap(skia.Paint.kRound_Cap)
    p.setAlphaf(max(0.0, min(1.0, alpha)))
    if fx is not None: p.setPathEffect(fx)
    return p

def grain(c, path, u, alpha, seed, dark=False):
    """light graphite hatching inside a filled shape (fixed to the shape, so it does not crawl)"""
    if ROUGH <= 0 or alpha <= 0: return
    b = path.getBounds(); rg = np.random.default_rng(seed)
    c.save(); c.clipPath(path, doAntiAlias=True)
    p = paint(DARK if dark else skia.Color(90, 70, 60), alpha * (0.16 if dark else 0.11) * ROUGH, 1.1 * u)
    sp = 7.0 * u; diag = b.width() + b.height()
    for k in range(int(diag / sp) + 2):
        x0 = b.left() - b.height() + k * sp + rg.normal(0, 1.2 * u)
        if rg.random() < 0.25: continue
        c.drawLine(x0, b.bottom(), x0 + b.height() * 0.9, b.top(), p)
    c.restore()

def rough_shape(c, path, fill, ow, u, seed, alpha=1.0, shadow=0.0, grain_dark=False):
    """filled shape with a wobbly burgundy outline, a faint second pencil pass and inner grain"""
    fx1, fx2 = _fx(u, seed), _fx(u, seed + 97, 1.4)
    if shadow > 0:
        sp = paint(skia.Color(20, 10, 20), 0.32 * shadow * alpha, fx=fx1); sp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 7 * u))
        c.save(); c.translate(5 * u, 8 * u); c.drawPath(path, sp); c.restore()
    c.drawPath(path, paint(fill, alpha, fx=fx1))
    grain(c, path, u, alpha, seed // 50 + 3, grain_dark)
    c.drawPath(path, paint(LINE, alpha, ow, fx1))
    if ROUGH > 0:
        c.save(); c.translate(1.3 * u, -1.0 * u); c.drawPath(path, paint(LINE, alpha * 0.35, max(1.0, ow * 0.3), fx2)); c.restore()

def rough_text(c, txt, x, y, f, col, u, seed, alpha=1.0, outline=None, ow=0.0, center=True):
    w = f.measureText(txt); x0 = x - w / 2 if center else x
    tb = skia.TextBlob(txt, f)
    fx = _fx(u, seed, 0.7)
    if outline is not None and ow > 0:
        c.drawTextBlob(tb, x0, y, paint(outline, alpha, ow, fx))
    c.drawTextBlob(tb, x0, y, paint(col, alpha, fx=fx))

def cleaver(c, x, y, s, ang, alpha=1.0, u=1.0, seed=0):
    """the cleaver, drawn in the same rough style; (x, y) = middle of the blade's cutting edge"""
    c.save(); c.translate(x, y); c.rotate(ang); c.scale(s, s); c.translate(-29, -70)
    rough_shape(c, rrect(-14, -130, 28, 95, 10), WOOD, 6, 1.0, seed, alpha, 0.6, True)
    for yy in (-110, -80, -55): c.drawCircle(0, yy, 4, paint(CREAM, alpha))
    b = skia.Path(); b.moveTo(-26, -40); b.lineTo(70, -40); b.quadTo(84, -40, 84, -26); b.lineTo(84, 70); b.lineTo(-26, 70); b.close()
    rough_shape(c, b, STEEL, 6, 1.0, seed + 5, alpha, 0.6)
    c.save(); c.clipPath(b, doAntiAlias=True); c.drawRect(skia.Rect.MakeLTRB(-26, 56, 84, 70), paint(STEEL_D, alpha))
    c.drawLine(-10, -25, 20, 50, paint(skia.ColorWHITE, alpha * 0.55, 5)); c.restore()
    c.drawPath(b, paint(LINE, alpha, 6, _fx(1.0, seed + 5)))
    c.drawCircle(60, -18, 9, paint(CREAM, alpha)); c.drawCircle(60, -18, 9, paint(LINE, alpha, 4))
    c.restore()

def slash_streak(c, p0, p1, k, u, alpha=1.0):
    """the blade's streak: a long tapered bright cut with a burgundy edge and speed lines; k = 0..1 through the cut"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = float(np.linalg.norm(d)); dn = d / L; nn = np.array([-dn[1], dn[0]])
    head = min(1.0, k * 1.4); tail = max(0.0, k * 1.4 - 0.55)
    fade = 1.0 - ease((k - 0.7) / 0.3)
    if head <= tail: return
    a = p0 + d * tail; b = p0 + d * head
    w = 16 * u
    path = skia.Path(); path.moveTo(*a); path.lineTo(*(b + nn * w * 0.5)); path.lineTo(*(b + dn * 30 * u)); path.lineTo(*(b - nn * w * 0.5)); path.close()
    c.drawPath(path, paint(LINE, alpha * fade, 5 * u))
    c.drawPath(path, paint(skia.Color(255, 250, 240), alpha * fade))
    rg = np.random.default_rng(int(k * 1000) // 80)
    for j in range(5):
        o = rg.normal(0, 22 * u); s_ = rg.uniform(0.2, 0.8)
        q0 = a + d * (head - tail) * s_ * 0.3 + nn * o; q1 = q0 + dn * rg.uniform(60, 160) * u
        c.drawLine(*q0, *q1, paint(LINE, alpha * fade * 0.55, 2.2 * u))

def to_bgr(buf):
    """skia RGBA (premultiplied) numpy layer -> (BGR premultiplied float, alpha float)"""
    ov = buf.astype(np.float32); return ov[..., 2::-1], ov[..., 3:4] / 255.0

def over(img, buf):
    rgb, a = to_bgr(buf)
    if a.max() <= 0: return img
    return img * (1 - a) + rgb

def split(buf, p, d, gap, shift=(0.0, 0.0), rot=(0.0, 0.0), drop=(0.0, 0.0)):
    """cut a layer in two along the line through p with direction d. Each half is moved apart by gap along the
    normal, plus shift (along the cut) / drop (down) and rotated (deg) about the cut point. Returns a new layer."""
    H, W = buf.shape[:2]
    p = np.asarray(p, float); d = np.asarray(d, float) / np.linalg.norm(d); n = np.array([-d[1], d[0]])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    side = ((xx - p[0]) * n[0] + (yy - p[1]) * n[1]) > 0
    out = np.zeros_like(buf, dtype=np.float32)
    for sgn, mask in ((1, side), (-1, ~side)):
        half = buf.astype(np.float32) * mask[..., None]
        k = 0 if sgn > 0 else 1
        M = cv2.getRotationMatrix2D((float(p[0]), float(p[1])), rot[k], 1.0)
        M[:, 2] += n * sgn * gap + d * shift[k] + np.array([0.0, drop[k]])
        out += cv2.warpAffine(half, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 255).astype(np.uint8)

def bits(c, p, n_, k, u, seed, spread=1.0, alpha=1.0):
    """little torn paper / wood bits flying out of an impact (k seconds after it)"""
    rg = np.random.default_rng(seed)
    for j in range(n_):
        ang = rg.uniform(-math.pi, 0) if rg.random() < 0.8 else rg.uniform(0, math.pi)
        v = rg.uniform(250, 700) * u * spread; g = 1400 * u
        x = p[0] + math.cos(ang) * v * k; y = p[1] + math.sin(ang) * v * k + 0.5 * g * k * k
        s = rg.uniform(4, 10) * u; a = alpha * (1 - ease(k / 0.6))
        if a <= 0.01: continue
        c.save(); c.translate(x, y); c.rotate(rg.uniform(0, 360) + 500 * k)
        col = CREAM if j % 3 else RED
        c.drawRect(skia.Rect.MakeXYWH(-s / 2, -s / 3, s, s * 0.66), paint(col, a)); c.drawRect(skia.Rect.MakeXYWH(-s / 2, -s / 3, s, s * 0.66), paint(LINE, a, 1.5 * u))
        c.restore()
