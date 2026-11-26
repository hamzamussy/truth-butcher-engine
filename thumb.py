"""thumb.py - YouTube thumbnails in the Truth Butcher look: a pencil scene (or paper), the full-colour narrator as a
cut-out sticker, bold lettering and red/navy marker marks. One JSON spec -> one 1280x720 PNG.

    python3 thumb.py spec.json out.png          (spec can also hold a list: {"thumbs": [spec, spec, spec]} -> out_1.png ...)

Spec (all positions are fractions of the width/height):
{
 "bg":    {"type": "image", "path": "frames/war/f_0640.png", "zoom": 1.3, "x": 0.5, "y": 0.45, "contrast": 1.25}
          | {"type": "paper", "scene": "path/optional.png", "scene_alpha": 0.25},
 "split": {"left": {bg}, "right": {bg}, "tilt": 6},                 (optional: two scenes side by side, torn divider)
 "narrator": {"shot": "close|bust|half|full", "x": 0.74, "y_off": 0.0, "scale": 1.0, "R": "point_viewer", "L": null,
              "R_target": [x, y], "brows": "angry", "mouth": "Neutral", "eyes": "open", "turn": 0.0, "tilt": 0,
              "outline": 10, "flip": false},
 "marks": [{"type": "circle", "x": 0.3, "y": 0.4, "r": 0.09, "color": "red"},
           {"type": "arrow", "from": [0.45, 0.2], "to": [0.33, 0.33], "color": "red"},
           {"type": "cross", "x": 0.2, "y": 0.5, "r": 0.06, "color": "red"}],
 "text": [{"t": "YOU DON'T", "x": 0.04, "y": 0.08, "size": 150, "color": "white", "stroke": "black", "rot": -3,
           "box": null | "red" | "navy" | "black" | "white", "font": "anton"}]
}
"""
import os, sys, json, math
import numpy as np, cv2, skia
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in ('ink', 'narr'): sys.path.insert(0, os.path.join(ROOT, p))
import puppet
from puppet import default_pose, render, BROWS, FEET, SHOULDER, ARM, arm_pose, wrap
from tbink import load_paper

W, H = 1280, 720
COL = {'red': (196, 22, 46), 'navy': (40, 61, 107), 'black': (22, 20, 24), 'white': (250, 248, 244),
       'yellow': (246, 200, 40), 'grey': (90, 90, 96)}
FONTS = {'anton': os.path.join(ROOT, 'fonts', 'Anton-Regular.ttf'), 'bebas': os.path.join(ROOT, 'fonts', 'BebasNeue-Regular.ttf')}
SHOT = {'full': (0.70, None), 'half': (1.30, 560), 'bust': (1.85, 440), 'close': (2.55, 380)}   # px per rig unit at 720p

def rgba_to_np(surf): return surf.makeImageSnapshot().toarray().astype(np.float32) / 255.0   # BGRA premultiplied

def paper():
    p, _ = load_paper(W, H); return (p[:, :, ::-1] * 255).astype(np.float32)

def background(b):
    if b is None or b.get('type', 'paper') == 'paper':
        img = paper()
        if b and b.get('scene'):
            sc = cv2.resize(cv2.imread(b['scene']), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
            a = b.get('scene_alpha', 0.25); img = img * (1 - a) + np.minimum(img, sc) * a
        return img
    im = cv2.imread(b['path']).astype(np.float32)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    z = b.get('zoom', 1.0); cx, cy = b.get('x', 0.5) * W, b.get('y', 0.5) * H
    cx = np.clip(cx, W / (2 * z), W - W / (2 * z)); cy = np.clip(cy, H / (2 * z), H - H / (2 * z))
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), b.get('rot', 0.0), z); M[0, 2] += W / 2 - cx; M[1, 2] += H / 2 - cy
    im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    c = b.get('contrast', 1.25)                       # thumbnails need punch: deeper pencil, crisper lines
    im = np.clip((im - 235) * c + 235, 0, 255)
    bl = cv2.GaussianBlur(im, (0, 0), 2.0); im = np.clip(im + (im - bl) * 0.6, 0, 255)
    if b.get('shift'):                               # move the picture (e.g. object to the left third), paper fills the gap
        dx, dy = b['shift'][0] * W, b['shift'][1] * H
        msk = cv2.warpAffine(np.ones((H, W), np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
        im = cv2.warpAffine(im, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
        msk = cv2.GaussianBlur(msk, (0, 0), 6)[..., None]; im = im * msk + paper() * (1 - msk)
    if b.get('lighten'): im = im * (1 - b['lighten']) + paper() * b['lighten']
    if b.get('darken'): im = im * (1 - b['darken'] * 0.45)
    return im

def vignette(img, amt=0.22):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    return img * (1 - amt * np.clip(d - 0.55, 0, 1)[..., None] * 1.6)

def split(s):
    L = background(s['left']); R = background(s['right'])
    tilt = math.radians(s.get('tilt', 6))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rg = np.random.default_rng(4); jag = cv2.GaussianBlur(rg.normal(0, 1, (H, 1)).astype(np.float32), (0, 0), 6)[:, 0] * 30
    edge = W / 2 + (yy - H / 2) * math.tan(tilt) + jag[:, None]
    out = np.where((xx < edge - 7)[..., None], L, R)
    band = (np.abs(xx - edge) <= 7)
    out[band] = paper()[band]
    for off, a in ((-8, 0.6), (8, 0.6)):
        line = np.abs(xx - (edge + off)) < 1.6
        out[line] *= (1 - a)
    return out

def narrator(img, n):
    shot = n.get('shot', 'bust'); sc0, bottom = SHOT[shot]
    sc = sc0 * n.get('scale', 1.0)
    p = default_pose()
    p['scale'] = sc; p['x'] = n.get('x', 0.75) * W
    p['y'] = (H * 0.985 if bottom is None else H + (738 - bottom) * sc) + n.get('y_off', 0.0) * H
    p['brows'] = BROWS[n.get('brows', 'angry')]; p['mouth'] = n.get('mouth', 'Neutral'); p['eyes'] = n.get('eyes', 'open')
    p['turn'] = n.get('turn', 0.0); p['head_rot'] = n.get('tilt', 0.0); p['lean'] = n.get('lean', 0.0)
    if n.get('hat'): p['hat'] = tuple(n['hat'])
    if n.get('glasses_dy'): p['glasses_dy'] = n['glasses_dy']
    for side in 'RL':
        g = n.get(side)
        if not g: continue
        a = arm_pose(g, side)
        if g == 'point_at' and n.get(side + '_target'):
            tx, ty = n[side + '_target'][0] * W, n[side + '_target'][1] * H
            S0 = SHOULDER[side]; sx = p['x'] + (S0[0] - FEET[0]) * sc; sy = p['y'] + (S0[1] - FEET[1]) * sc
            ang = math.degrees(math.atan2(ty - sy, tx - sx)); aR = ang if side == 'R' else 180 - ang
            a = dict(a); a['up'] = aR + 6; a['fore'] = aR
        if g == 'please' and side == 'L': a = dict(a); a['hand'] = 'none'
        p['arm'][side] = a
    surf = skia.Surface(W, H); c = surf.getCanvas(); c.clear(skia.ColorTRANSPARENT)
    if n.get('flip'): c.translate(W, 0); c.scale(-1, 1)
    render(c, p)
    rgba = rgba_to_np(surf); a = rgba[..., 3]
    # sticker look: thick white cut-out edge + soft shadow so he jumps off the pencil scene
    ow = int(n.get('outline', 10))
    if ow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ow + 1, 2 * ow + 1))
        st = cv2.GaussianBlur(cv2.dilate(a, k), (0, 0), 1.0)
        sh = cv2.GaussianBlur(np.roll(np.roll(st, 10, 1), 12, 0), (0, 0), 12) * 0.45
        img = img * (1 - sh[..., None])
        img = img * (1 - st[..., None]) + np.array(COL['white'][::-1], np.float32) * st[..., None]
    return img * (1 - a[..., None]) + rgba[..., :3] * 255.0

def marks(img, ms):
    surf = skia.Surface(W, H); c = surf.getCanvas(); c.clear(skia.ColorTRANSPARENT)
    for i, m in enumerate(ms):
        r_, g_, b_ = COL.get(m.get('color', 'red'), COL['red'])
        p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=m.get('w', 13), StrokeCap=skia.Paint.kRound_Cap,
                       StrokeJoin=skia.Paint.kRound_Join, Color=skia.Color(r_, g_, b_))
        rg = np.random.default_rng(10 + i)
        if m['type'] == 'circle':
            x, y, r = m['x'] * W, m['y'] * H, m.get('r', 0.08) * W
            th = np.linspace(-0.5, -0.5 + 2 * math.pi * 1.12, 90); rr = r * (1 + 0.04 * np.sin(th * 3)) + rg.normal(0, 1.0, 90)
            pts = np.c_[x + rr * np.cos(th) * m.get('wide', 1.2), y + rr * np.sin(th)]
            path = skia.Path(); path.moveTo(*pts[0])
            for q in pts[1:]: path.lineTo(*q)
            c.drawPath(path, p)
        elif m['type'] == 'arrow':
            (x0, y0), (x1, y1) = m['from'], m['to']; x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H
            mx, my = (x0 + x1) / 2 + (y1 - y0) * 0.15, (y0 + y1) / 2 - (x1 - x0) * 0.15
            path = skia.Path(); path.moveTo(x0, y0); path.quadTo(mx, my, x1, y1); c.drawPath(path, p)
            a = math.atan2(y1 - my, x1 - mx); L = 42
            for da in (2.6, -2.6):
                c.drawLine(x1, y1, x1 + L * math.cos(a + da), y1 + L * math.sin(a + da), p)
        elif m['type'] == 'cross':
            x, y, r = m['x'] * W, m['y'] * H, m.get('r', 0.06) * W
            c.drawLine(x - r, y - r, x + r, y + r, p); c.drawLine(x + r, y - r, x - r, y + r, p)
        elif m['type'] == 'underline':
            x0, x1, y = m['x0'] * W, m['x1'] * W, m['y'] * H
            c.drawLine(x0, y, x1, y - 6, p)
    lay = rgba_to_np(surf); a = lay[..., 3:]
    return img * (1 - a) + lay[..., :3] * 255.0

def text(img, ts):
    surf = skia.Surface(W, H); c = surf.getCanvas(); c.clear(skia.ColorTRANSPARENT)
    for t in ts:
        tf = skia.Typeface.MakeFromFile(FONTS.get(t.get('font', 'anton'), FONTS['anton']))
        font = skia.Font(tf, t.get('size', 120)); font.setEdging(skia.Font.Edging.kAntiAlias)
        s = t['t']; w_ = font.measureText(s); asc = -font.getMetrics().fAscent; desc = font.getMetrics().fDescent
        x, y = t['x'] * W, t['y'] * H + asc
        if t.get('align') == 'center': x -= w_ / 2
        if t.get('align') == 'right': x -= w_
        c.save(); c.rotate(t.get('rot', 0.0), x, y - asc / 2)
        if t.get('box'):
            pad = t.get('size', 120) * 0.12
            r = skia.Rect(x - pad, y - asc - pad * 0.6, x + w_ + pad, y + desc * 0.2 + pad * 0.6)
            c.drawRect(r.makeOffset(8, 9), skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 110)))
            c.drawRect(r, skia.Paint(AntiAlias=True, Color=skia.Color(*COL[t['box']])))
        blob = skia.TextBlob(s, font)
        # drop shadow, thick stroke, fill (words listed in "hl" get the highlight colour, red by default)
        c.drawTextBlob(blob, x + 7, y + 8, skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 120)))
        if t.get('stroke'):
            c.drawTextBlob(blob, x, y, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=t.get('stroke_w', t.get('size', 120) * 0.1),
                                                  StrokeJoin=skia.Paint.kRound_Join, Color=skia.Color(*COL[t['stroke']])))
        hl = set(t.get('hl', []))
        if not hl:
            c.drawTextBlob(blob, x, y, skia.Paint(AntiAlias=True, Color=skia.Color(*COL[t.get('color', 'white')])))
        else:
            xx = x; words = s.split(' ')
            for wi, wd in enumerate(words):
                col = COL[t.get('hl_color', 'red')] if wi in hl else COL[t.get('color', 'white')]
                c.drawTextBlob(skia.TextBlob(wd, font), xx, y, skia.Paint(AntiAlias=True, Color=skia.Color(*col)))
                xx += font.measureText(wd + ' ')
        c.restore()
    lay = rgba_to_np(surf); a = lay[..., 3:]
    return img * (1 - a) + lay[..., :3] * 255.0

def make(spec):
    img = split(spec['split']) if spec.get('split') else background(spec.get('bg'))
    img = vignette(img, spec.get('vignette', 0.22))
    if spec.get('marks_under'): img = marks(img, spec['marks_under'])
    if spec.get('narrator'): img = narrator(img, spec['narrator'])
    if spec.get('marks'): img = marks(img, spec['marks'])
    if spec.get('text'): img = text(img, spec['text'])
    return np.clip(img, 0, 255).astype(np.uint8)

def small_check(img):
    """how it looks in the feed: phone size (168 px wide) next to full size"""
    s = cv2.resize(img, (168, 94), interpolation=cv2.INTER_AREA)
    s2 = cv2.resize(img, (360, 202), interpolation=cv2.INTER_AREA)
    return s, s2

def preview(imgs, names, path):
    rows = []
    for im, nm in zip(imgs, names):
        big = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA).copy()
        cv2.rectangle(big, (640 - 62, 360 - 30), (640 - 8, 360 - 10), (20, 20, 20), -1)      # where YouTube shows the length
        cv2.putText(big, '12:34', (640 - 58, 360 - 14), 0, 0.45, (255, 255, 255), 1)
        sm = cv2.resize(im, (168, 94), interpolation=cv2.INTER_AREA)
        col = np.full((360, 230, 3), 255, np.uint8); col[133:227, 31:199] = sm
        cv2.putText(col, 'phone size', (70, 250), 0, 0.5, (90, 90, 90), 1)
        cv2.putText(big, nm, (10, 28), 0, 0.8, (0, 0, 255), 2)
        rows.append(np.hstack([big, col]))
    cv2.imwrite(path, np.vstack(rows))

if __name__ == '__main__':
    spec = json.load(open(sys.argv[1])); out = sys.argv[2]
    specs = spec['thumbs'] if 'thumbs' in spec else [spec]
    base, ext = os.path.splitext(out)
    imgs, names = [], []
    for i, s in enumerate(specs):
        p = out if len(specs) == 1 else '%s_%d%s' % (base, i + 1, ext or '.png')
        img = make(s); cv2.imwrite(p, img); print('wrote', p); imgs.append(img); names.append('%d %s' % (i + 1, s.get('style', '')))
    preview(imgs, names, base + '_preview.jpg'); print('wrote', base + '_preview.jpg')
