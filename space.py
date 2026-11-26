"""space.py - the narrator's screen space (v11).

He is an overlay, never the spotlight: in every segment he is placed (left/right position and size) where he covers
the least of what matters in the picture underneath, and the QA flags any segment where he still covers too much.

What matters ("importance map", worked out from the edited picture WITHOUT him, sampled every 0.25 s):
  - anything that moves (people, falling things, effects)          strongest
  - drawn detail (lines, dark shapes, labels, the board's notes)     medium
  - "keep" boxes in the plan (plan.narrator.keep or a segment's keep: [[x0, y0, x1, y1], ...] as 0-1 fractions)
  - everything he points at (point_at targets)                      always kept clear
Plain paper, plain walls and floors count for nothing.

Usage:
  python3 space.py plan.json            report: how much of the important picture he covers in every segment
  python3 space.py plan.json --apply    move/resize segments marked  "x": "auto"  (or every segment with --all)
                                        and write plan.json back (a copy of the old plan is kept as plan.json.bak)
"""
import os, sys, json, math
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'post')); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'ink'))
from puppet import FEET

SW, SH = 480, 270                      # working size of the maps
LIMIT = 0.12                           # QA: covering more than 12 % of what matters in a segment is flagged
# the figure's outline box in page units for each shot size (hat brim to feet)
BOX = (112.0, 100.0, 490.0, 742.0)

def seg_box(seg, W, H, x=None, size=1.0):
    import direct
    sc, fy = direct.shot_place(seg['shot'], H)
    sc *= size * seg.get('size', 1.0) if x is not None else seg.get('size', 1.0)
    if x is None: x = seg['x'] * (H / 1080.0) if seg['x'] > 1.5 else seg['x'] * W
    if direct.SHOTS[seg['shot']][1] is not None:                     # cropped shots: the bottom edge stays put
        b = direct.SHOTS[seg['shot']][1]; fy = H + (738 - b) * sc
    x0 = x + (BOX[0] - FEET[0]) * sc; x1 = x + (BOX[2] - FEET[0]) * sc
    y0 = fy + (BOX[1] - FEET[1]) * sc; y1 = fy + (BOX[3] - FEET[1]) * sc
    return max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)

def importance(frames, keep=(), targets=(), items=()):
    """frames: BGR uint8 pictures (full size) across the segment -> map (SH, SW) float, sums to 1"""
    sm = [cv2.cvtColor(cv2.resize(f, (SW, SH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 for f in frames]
    mo = np.zeros((SH, SW), np.float32)
    for a, b in zip(sm[:-1], sm[1:]): mo = np.maximum(mo, np.abs(a - b))
    mo = cv2.GaussianBlur(cv2.dilate((mo > 0.05).astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 3)
    det = np.zeros((SH, SW), np.float32)
    for g in sm[::max(1, len(sm) // 4)]:
        mu = cv2.GaussianBlur(g, (0, 0), 3); sd = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 3) - mu * mu, 0))
        det = np.maximum(det, np.clip((sd - 0.035) / 0.10, 0, 1) * 0.6 + np.clip((0.55 - mu) / 0.35, 0, 1) * 0.4)
    det = cv2.GaussianBlur(det, (0, 0), 4)
    imp = 1.0 * mo + 0.45 * det
    for (x0, y0, x1, y1) in keep:
        imp[int(y0 * SH):int(math.ceil(y1 * SH)), int(x0 * SW):int(math.ceil(x1 * SW))] += 1.2
    if items:
        it = np.zeros((SH, SW), np.float32)
        for (x0, y0, x1, y1) in items: it[int(y0 * SH):int(math.ceil(y1 * SH)), int(x0 * SW):int(math.ceil(x1 * SW))] += 1.0
        imp += 1.6 * it / (it.max() + 1e-9)
    for (tx, ty) in targets:
        cv2.circle(imp, (int(tx * SW), int(ty * SH)), int(0.06 * SW), 1.5, -1)
    imp = cv2.GaussianBlur(imp, (0, 0), 2)
    return imp / (imp.sum() + 1e-9)

def cover(imp, box, W, H):
    x0, y0, x1, y1 = box; k = SW / W
    # the figure is not a full rectangle: a rounded body - count the middle 85 % of the box width
    w = (x1 - x0); x0 += 0.075 * w; x1 -= 0.075 * w
    return float(imp[int(y0 * k):int(math.ceil(y1 * k)), int(x0 * k):int(math.ceil(x1 * k))].sum())

def segment_frames(ed, seg, step=0.25):
    narr = ed.narr; ed.narr = None
    t = seg['t0'] + 0.05; out = []
    def ready(s, f):
        if s.get('type') == 'split': return ready(ed.by_id[s['left']], f) and ready(ed.by_id[s['right']], f)
        if s.get('type', 'render') != 'render' or s.get('effects') or s.get('src_offset'): return s.get('type') != 'render' or len(s['_keys']) > 0
        return len(s['_keys']) > 0 and s['_keys'][-1] >= f - 2
    while t < seg['t1'] - 0.02:
        f = int(round(t * 24)); s = ed.shot_at(t)
        if s is None or not ready(s, f): ed.narr = narr; return []      # pictures not rendered yet: place him later
        out.append(ed.frame(f)); t += step
    ed.narr = narr
    return out

def segment_items(ed, seg, W, H, step=0.25):
    """screen boxes (0-1) of the moving things (people, props) the renderer saved next to each frame - people count
    double. The editor's camera moves/zooms are small; boxes are padded a little to cover them."""
    import glob
    out = []; t = seg['t0'] + 0.05
    while t < seg['t1'] - 0.02:
        s = ed.shot_at(t)
        if s and s.get('type') == 'render' and len(s.get('_keys', [])):
            f = int(round(t * 24)); keys = s['_keys']; i = int(np.clip(np.searchsorted(keys, f, side='right') - 1, 0, len(keys) - 1))
            jp = s['_files'][int(keys[i])][:-4] + '.json'
            if os.path.exists(jp):
                for b in json.load(open(jp)):
                    x0, y0, x1, y1 = b['box']; px = 0.03 * W
                    box = (max(0, x0 - px) / W, max(0, y0 - px) / H, min(W, x1 + px) / W, min(H, y1 + px) / H)
                    out.append(box)
                    if b.get('person'):
                        out.append(box)
                        if y1 < H - 3: PEOPLE_H.append(y1 - y0)          # whole figures only (not cut by the frame edge)
        t += step
    return out
PEOPLE_H = []

DOWN = {'bust': ['bust', 'half', 'full'], 'half': ['half', 'full'], 'full': ['full']}
SIZES = [1.0, 0.88, 0.76, 0.66, 0.58]
PEOPLE_CAP = 0.92
EDGE = 0.035          # keep this much (of the frame width) between him and the frame edge      # full shot: never taller than 92 % of the tallest whole person in the picture (he must not overpower it)
def best_place(seg, imp, W, H, x_req, hmax=None):
    """try every left/right position, sizes and (if still in the way) a wider framing of him"""
    if seg['shot'].startswith('alone'): return None
    best = None
    for di, shot in enumerate(DOWN.get(seg['shot'], [seg['shot']])):
        sg = dict(seg, shot=shot)
        sizes = SIZES[:3]
        if shot == 'full' and hmax:
            ok = [z for z in SIZES if (seg_box(sg, W, H, x=W / 2, size=z)[3] - seg_box(sg, W, H, x=W / 2, size=z)[1]) <= PEOPLE_CAP * hmax]
            sizes = ok[:3] if ok else SIZES[-1:]
        for si, sz in enumerate(sizes):
            full = seg_box(sg, W, H, x=W / 2, size=sz)
            for x in np.linspace(0.06 * W, 0.94 * W, 45):
                b = seg_box(sg, W, H, x=x, size=sz)
                if b[2] - b[0] < (full[2] - full[0]) - 2: continue             # never cut off by the frame edge
                if b[0] < EDGE * W or b[2] > (1 - EDGE) * W: continue           # room to lean, bend and duck without leaving it
                c = cover(imp, b, W, H)
                cost = c + 0.025 * si + 0.035 * di + (0.02 * abs(x - x_req) / W if x_req is not None else 0.0)
                if best is None or cost < best[0]: best = (cost, x, sz, c, shot)
    return best

def run(plan_path, apply=False, all_=False):
    import edit
    plan = json.load(open(plan_path)); W, H = plan.get('size', [1920, 1080])
    ed = edit.Editor({k: v for k, v in plan.items() if k != 'narrator'})
    nd = plan.get('narrator') or {}
    keep_all = nd.get('keep', [])
    report = []; changed = False
    for si, seg in enumerate(nd.get('segments', [])):
        if seg['shot'].startswith('alone'): report.append((si, seg, 0.0, 'alone on paper')); continue
        frames = segment_frames(ed, seg)
        if not frames: continue
        targets = [tuple(g['target']) for g in nd.get('gestures', []) if g.get('pose') == 'point_at' and 'target' in g and seg['t0'] <= g['t'] < seg['t1']]
        PEOPLE_H.clear(); items = segment_items(ed, seg, W, H)
        hmax = max(PEOPLE_H) if PEOPLE_H else None
        imp = importance(frames, keep_all + seg.get('keep', []), targets, items)
        auto = seg.get('x') == 'auto' or all_
        if auto and apply:
            xr = None if seg.get('x') == 'auto' else (seg['x'] * (H / 1080.0) if seg['x'] > 1.5 else seg['x'] * W)
            seg_ = dict(seg); seg_['x'] = W / 2 * 1080.0 / H if True else 0
            seg_.pop('size', None)
            b = best_place(seg_, imp, W, H, xr, hmax)
            seg['x'] = round(float(b[1]) * 1080.0 / H, 1); seg['size'] = round(float(b[2]), 3); seg['shot'] = b[4]; changed = True
        c = cover(imp, seg_box(seg, W, H), W, H) if seg.get('x') != 'auto' else -1
        report.append((si, seg, c, ''))
    lines = []
    for si, seg, c, note in report:
        flag = '  <-- COVERS TOO MUCH: drop him here, or use a paper shot' if c > LIMIT else ''
        lines.append('segment %2d  %6.2f-%6.2f  %-10s x=%-7s size=%-5s covers %4.1f %% of what matters %s%s' %
                     (si, seg['t0'], seg['t1'], seg['shot'], seg.get('x'), seg.get('size', 1.0), 100 * max(c, 0), note, flag))
    if changed:
        fresh = json.load(open(plan_path)); fresh['narrator'] = nd
        os.replace(plan_path, plan_path + '.bak'); json.dump(fresh, open(plan_path, 'w'), indent=1)
    return lines

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    for l in run(a[0], '--apply' in sys.argv, '--all' in sys.argv): print(l)
