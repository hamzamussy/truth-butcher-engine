"""moves.py - the movement inspector (v11). Every movement of every person is measured on EVERY frame before anything
is delivered. This is the hardest gate in the pipeline: a video with one failing frame does not go out.

    python3 moves.py shots.py [SHOT_ID ...] [--out DIR] [--frames FRAMES_DIR] [--small]

--small makes the sheets 960 px wide (a quarter of the reading). The report prints one verdict line per shot FIRST:
read the text before opening any picture.

For each shot it runs the shot's own code frame by frame WITHOUT drawing (fast), records every person's joints and
hands, and checks:
  INSIDE    a hand, wrist, forearm or elbow inside the chest/belly (arm through the body)
  ELBOW     an elbow pointing forwards / bent the wrong way, or an arm locked dead straight while reaching across
            (v12.1) an arm folded flat on itself, or a hand at the head with the elbow up behind the shoulder
  WRIST     (v12.1) a wrist bent more than 55 degrees from the forearm's line (looks snapped)
  POP       a joint jumping between two frames (a hand teleporting, a snap, a missing in-between)
  JERK      a hand or head changing speed too suddenly (robotic stop/start with no ease)
  SLIDE     a planted foot sliding along the floor
  FLOAT     feet off the floor while standing (not walking, jumping or sitting)
  TOUCH     a hand that should touch something (registered in the shot with moves.touch(...)) is not there
  GRIP      (v12) something held is not really held: the object's grip point more than 0.5 cm from the hand, the object
            sliding or turning in the hand between two frames, a finger inside the object, a visible gap between the
            fingers and the object, the object jumping when it is picked up or put down, or (v12.2) the object pushed
            more than 0.6 cm into the body or the clothes
And it draws, per shot:
  <shot>_paths.png   every hand's and the head's path through the whole shot, seen from the front AND from the
                     side, coloured by time - a wrong curve, a jump or a hand cutting through the body shows at once
  <shot>_frames.jpg  (with --frames) every drawn frame of the shot, cropped to the people, in order - look at each one
Report: <out>/moves_report.txt. Nothing is delivered until it says NO PROBLEMS for every shot and every frame sheet has
been looked at.

In shot code, register contacts so the inspector can check them:
    import moves; moves.touch('cuffs on wrist', r['hands']['R'], cuff_point, tol=6)
"""
import os, sys, json, math, importlib.util
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in ('ink', 'scene', 'narr', 'post'): sys.path.insert(0, os.path.join(ROOT, p))
FPS = 24
SMALL = False

# ---------------------------------------------------------------- recording hooks
_REC = None            # list of person dicts for the current frame while inspecting
_TOUCH = None
def touch(label, a, b, tol=6.0):
    """the shot says: point a (a hand) must be within tol cm of point b this frame"""
    if _TOUCH is not None: _TOUCH.append((label, np.asarray(a, float).copy(), np.asarray(b, float).copy(), float(tol)))

def _install():
    import actor2 as A2, vframe
    orig = A2.man
    def man(anim, t, x, z, *a, **k):
        r = orig(anim, t, x, z, *a, **k)
        if _REC is not None:
            g = k.get('g') or {}
            _REC.append(dict(anim=anim, seat=k.get('seat') is not None or k.get('lie', False), who=k.get('who', 'man'),
                             J={n: np.asarray(v, float).copy() for n, v in r['joints'].items()},
                             hands={n: np.asarray(v, float).copy() for n, v in r['hands'].items()},
                             R=np.asarray(r['R'], float), sc=A2.VARIANTS[k.get('who', 'man')]['scale'],
                             walking=isinstance(anim, str) and ('walk' in anim or 'run' in anim or ':travel' in anim),
                             base=k.get('_base', False), feet_y=k.get('y0', a[4] if len(a) > 4 else 0.0),
                             vid=id(r['V']), V=np.asarray(r['V']), dom=r.get('domv'), drawn=False,
                             grips=[{k_: (np.asarray(v_, float).copy() if isinstance(v_, np.ndarray) else v_) for k_, v_ in st_.items() if k_ not in ('Hs', 'C')} for st_ in (r.get('grips') or [])]))
        return r
    A2.man = man
    def frame(self, f, t, items, *a, **k):              # no drawing while inspecting; note which people are really drawn
        ids = {id(it['V']) for it in items} | {getattr(it['V'], 'src_vid', None) for it in items}     # v12.2: a modified copy (no prop, hands only) counts as its person drawn
        if _REC is not None:
            for P in _REC:
                if P['vid'] in ids: P['drawn'] = True
        return np.zeros((8, 8, 3), np.float32)
    vframe.Shot.frame = frame

def _load(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location('video_shots', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

# ---------------------------------------------------------------- geometry
TR = (17.5, 13.5)       # chest/belly half width and depth (cm, for scale 1)
def body_frame(J):
    hp, nk = J['Hips'], J['Neck']; up = nk - hp; up /= np.linalg.norm(up) + 1e-9
    lt = J['LeftArm'] - J['RightArm']; lt = lt - up * (lt @ up); lt /= np.linalg.norm(lt) + 1e-9
    fw = np.cross(lt, up); fw /= np.linalg.norm(fw) + 1e-9
    return hp, nk, lt, fw, up

def depth_in(fr, P, sc):
    hp, nk, lt, fw, up = fr; d = P - hp; s = d @ up; L = np.linalg.norm(nk - hp)
    if s < -6 * sc or s > L + 2 * sc: return -1.0
    return 1.0 - math.hypot((d @ lt) / (TR[0] * sc), (d @ fw) / (TR[1] * sc))

def mesh_inside(P):
    """how deep each forearm+hand goes into the rest of the body, slice by slice of the real mesh (cm, height)"""
    V, dv, J = P['V'], P['dom'], P['J']
    arm = np.array([any(k in d for k in ('Arm', 'Hand', 'Shoulder')) for d in dv])
    out = {}
    for side in ('Right', 'Left'):
        sel = np.array([(('ForeArm' in d) or ('Hand' in d)) and d.startswith(side) for d in dv])
        other = ~arm & ~np.array([('Leg' in d) or ('Foot' in d) or ('Toe' in d) for d in dv])   # chest, belly, head (not the other arm, not the legs)
        A = V[sel]; B = V[other]
        if len(A) == 0: continue
        pen, where = 0.0, None
        for ys in np.arange(A[:, 1].min(), A[:, 1].max() + 0.1, 2.5):
            as_ = A[np.abs(A[:, 1] - ys) < 1.25][:, [0, 2]]; bs = B[np.abs(B[:, 1] - ys) < 1.25][:, [0, 2]]
            if len(bs) < 8 or len(as_) == 0: continue
            hull = cv2.convexHull(bs.astype(np.float32))
            d = max(cv2.pointPolygonTest(hull, (float(x), float(z)), True) for x, z in as_)
            if d > pen: pen, where = float(d), float(ys)
        out[side] = (pen, where)
    return out

def inspect_people(people_by_frame, frames):
    """people_by_frame: {f: [person, ...]} -> list of (f, kind, text)"""
    issues = []
    n_people = max((len(v) for v in people_by_frame.values()), default=0)
    for k in range(n_people):
        prev = None; prev2 = None
        for f in frames:
            ps = people_by_frame.get(f, [])
            if k >= len(ps): prev = prev2 = None; continue
            P = ps[k]; J = P['J']; sc = P['sc']; fr = body_frame(J)
            who = '%s#%d' % (P['who'], k + 1)
            pen = mesh_inside(P) if P.get('dom') is not None else {}
            for side in ('Right', 'Left'):
                S, E, Hh = J.get(side + 'Arm'), J.get(side + 'ForeArm'), J.get(side + 'Hand')
                if S is None or E is None or Hh is None: continue
                worst = max(depth_in(fr, E + (Hh - E) * u, sc * 0.85) for u in np.linspace(0, 1, 8))      # through the slim core of the body
                if pen:
                    d_, y_ = pen.get(side, (0.0, None))
                    if d_ > 3.0 * sc and worst > 0.0: issues.append((f, 'INSIDE', '%s %s forearm/hand %.1f cm inside the body (at %.0f cm high)' % (who, side, d_, y_)))
                else:
                    worst = max(depth_in(fr, E + (Hh - E) * u, sc) for u in np.linspace(0, 1, 6))
                    if worst > 0.06: issues.append((f, 'INSIDE', '%s %s forearm/hand %.0f%% inside the body' % (who, side, 100 * worst)))
                up_, fo = E - S, Hh - E
                ang = math.degrees(math.acos(np.clip((up_ @ fo) / (np.linalg.norm(up_) * np.linalg.norm(fo) + 1e-9), -1, 1)))
                el = E - (S + (Hh - S) * ((E - S) @ (Hh - S)) / ((Hh - S) @ (Hh - S) + 1e-9))
                low = (Hh - S) @ fr[4] < 10 * sc                     # an arm raised up in front naturally has its elbow forward-down
                hd_ = J.get('Head')
                if hd_ is not None and np.linalg.norm(Hh - hd_) < 20 * sc: low = False      # v12.1: so does a hand up at the head (a phone at the ear: elbow down in front of the chest)
                if low and np.linalg.norm(el) > 3 * sc and (el / np.linalg.norm(el)) @ fr[3] > 0.55 and ang > 25:
                    issues.append((f, 'ELBOW', '%s %s elbow points forwards' % (who, side)))
                # v12.1 (after the "snapped hand" at the ear): a wrist is never bent like a broken one, an arm never folds flat on
                # itself, and a hand at the head never has its elbow up above the shoulder behind it
                M1 = J.get(side + 'HandMiddle1')
                if M1 is not None:
                    hf = M1 - Hh; wb = math.degrees(math.acos(np.clip((fo @ hf) / (np.linalg.norm(fo) * np.linalg.norm(hf) + 1e-9), -1, 1)))
                    if wb > 55.0: issues.append((f, 'WRIST', '%s %s wrist bent %.0f deg from the forearm (looks snapped; 55 is the most a real wrist shows)' % (who, side, wb)))
                fold = 180.0 - ang
                if fold < 24.0: issues.append((f, 'ELBOW', '%s %s arm folded flat on itself (%.0f deg at the elbow; a real elbow closes to about 30)' % (who, side, fold)))
                Hd = J.get('Head')
                if Hd is not None and np.linalg.norm(Hh - (Hd + fr[4] * 7.0 * sc)) < 22.0 * sc and (E - S) @ fr[4] > 6.0 * sc and (E - S) @ fr[3] < 0.0:
                    issues.append((f, 'ELBOW', '%s %s hand at the head with the elbow up behind the shoulder (it should hang down in front)' % (who, side)))
            if prev is not None:
                for nm in ('RightHand', 'LeftHand', 'Head', 'Hips'):
                    if nm not in J or nm not in prev['J']: continue
                    v = np.linalg.norm(J[nm] - prev['J'][nm])
                    lim = (55.0 if 'Hand' in nm else 35.0) * sc
                    if v > lim and not (P['walking'] and nm == 'Hips' and v < 3 * lim):
                        issues.append((f, 'POP', '%s %s jumps %.0f cm in one frame' % (who, nm, v)))
                    if prev2 is not None and nm in prev2['J']:
                        a = np.linalg.norm(J[nm] - 2 * prev['J'][nm] + prev2['J'][nm])
                        if a > (28.0 if 'Hand' in nm else 18.0) * sc and v > 4 * sc:
                            issues.append((f, 'JERK', '%s %s changes speed too suddenly (%.0f cm/frame^2)' % (who, nm, a)))
                if not P['seat']:
                    for ft in ('RightFoot', 'LeftFoot', 'RightToeBase', 'LeftToeBase'):
                        if ft not in J or ft not in prev['J']: continue
                        y0 = P['feet_y']
                        low = J[ft][1] - y0 < 9 * sc and prev['J'][ft][1] - y0 < 9 * sc
                        still_y = abs(J[ft][1] - prev['J'][ft][1]) < 0.6 * sc
                        hs = np.linalg.norm((J[ft] - prev['J'][ft])[[0, 2]])
                        was_planted = prev2 is not None and ft in prev2['J'] and np.linalg.norm((prev['J'][ft] - prev2['J'][ft])[[0, 2]]) < 1.2 * sc \
                            and abs(prev['J'][ft][1] - prev2['J'][ft][1]) < 0.6 * sc
                        if low and still_y and was_planted and hs > 2.8 * sc:
                            issues.append((f, 'SLIDE', '%s %s slides %.1f cm while planted' % (who, ft, hs)))
            if not P['seat'] and not P['walking']:
                fl = min(J[ft][1] for ft in ('RightToeBase', 'LeftToeBase') if ft in J) - P['feet_y']
                if fl > 9 * sc: issues.append((f, 'FLOAT', '%s both feet %.0f cm off the floor' % (who, fl)))
            prev2, prev = prev, P
    return issues

GRIP_DRIFT, GRIP_PEN, GRIP_GAP, GRIP_SLIDE, GRIP_TURN = 0.5, 0.20, 0.25, 0.5, 4.0      # cm, cm, cm, cm per frame, degrees per frame
GRIP_BODY = 0.6        # v12.2: cm a held object may press into the body/clothes (a box against the chest) before it counts as inside
def inspect_grips(people_by_frame, frames):
    """v12 GRIP: every held object, every frame (see the module doc)"""
    issues = []
    n_people = max((len(v) for v in people_by_frame.values()), default=0)
    for k in range(n_people):
        prev = {}; prevJ = None
        for f in frames:
            ps = people_by_frame.get(f, [])
            if k >= len(ps): prev = {}; prevJ = None; continue
            P = ps[k]; who = '%s#%d' % (P['who'], k + 1); cur = {}
            for st in P.get('grips') or []:
                what = '%s %s hand, %s (%s grip)' % (who, st['side'], st['obj'], st['grip']); key = (st['key'], st['side'], st['obj'])
                cur[key] = st
                if st['grasp']:
                    if st['drift'] > GRIP_DRIFT: issues.append((f, 'GRIP', '%s: grip point %.1f cm from the hand' % (what, st['drift'])))
                    if st['pen'] > GRIP_PEN: issues.append((f, 'GRIP', '%s: a finger or the palm is %.1f cm inside it' % (what, st['pen'])))
                    if st['gap'] > GRIP_GAP: issues.append((f, 'GRIP', '%s: a %.1f cm gap between the fingers and it' % (what, st['gap'])))
                    if st['closed'] >= 0.999 and st['touching'] == 0 and st['grip'] not in ('pinch', 'key', 'palm_up', 'palm_cup', 'note_ends'):
                        issues.append((f, 'GRIP', '%s: no finger touches it' % what))
                elif st['pen'] > GRIP_PEN + 0.15:
                    issues.append((f, 'GRIP', '%s: a finger passes %.1f cm through it on the way' % (what, st['pen'])))
                if st.get('body', 0.0) > GRIP_BODY * P['sc']:
                    issues.append((f, 'GRIP', '%s: the object goes %.1f cm into the body or clothes' % (what, st['body'])))
                if 'low' in st and st['low'] < st['rest_low'] - 0.4 * P['sc']:
                    issues.append((f, 'GRIP', '%s: goes %.1f cm below the surface it rests on (through the table)' % (what, st['rest_low'] - st['low'])))
                p0 = prev.get(key)
                if p0 is not None:
                    if st['grasp'] and p0['grasp'] and st.get('attached') and p0.get('attached') and 'og' in st and 'og' in p0:
                        sl = float(np.linalg.norm(st['og'] - p0['og']))
                        tr = math.degrees(math.acos(float(np.clip((np.trace(st['Rrel'].T @ p0['Rrel']) - 1) / 2, -1, 1))))
                        if sl > GRIP_SLIDE: issues.append((f, 'GRIP', '%s: slides %.1f cm in the hand' % (what, sl)))
                        if tr > GRIP_TURN: issues.append((f, 'GRIP', '%s: turns %.0f degrees in the hand in one frame' % (what, tr)))
                    if 'ow' in st and 'ow' in p0 and prevJ is not None:
                        mv = float(np.linalg.norm(st['ow'] - p0['ow']))
                        hm = max(float(np.linalg.norm(P['J'][h_] - prevJ[h_])) for h_ in ('RightHand', 'LeftHand') if h_ in P['J'] and h_ in prevJ)
                        if mv > hm + 6.0 * P['sc'] and mv > 8.0 * P['sc']: issues.append((f, 'GRIP', '%s: jumps %.0f cm in one frame (the hand moved %.0f)' % (what, mv, hm)))
            prev = cur; prevJ = P['J']
    return issues

def path_sheet(people_by_frame, frames, out_png, title):
    """front and side views of every hand / head path over the shot, coloured by time"""
    W, H = 1400, 700
    img = np.full((H, W, 3), 255, np.uint8)
    pts = []
    for f in frames:
        for P in people_by_frame.get(f, []):
            for nm in ('RightHand', 'LeftHand', 'Head', 'Hips', 'RightFoot', 'LeftFoot'):
                if nm in P['J']: pts.append(P['J'][nm])
    if not pts: return
    A = np.array(pts); lo = A.min(0) - 20; hi = A.max(0) + 20; span = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 50)
    def to(view, p):
        a = (p[0] - lo[0]) if view == 0 else (p[2] - lo[2])
        return int(30 + a / span * 620) + (0 if view == 0 else 700), int(H - 30 - (p[1] - lo[1]) / span * 620)
    cols = {'RightHand': (0, 0, 220), 'LeftHand': (220, 0, 0), 'Head': (0, 140, 0), 'Hips': (120, 120, 120), 'RightFoot': (0, 120, 200), 'LeftFoot': (200, 120, 0)}
    n_people = max((len(v) for v in people_by_frame.values()), default=0)
    for view in (0, 1):
        for k in range(n_people):
            for nm, col in cols.items():
                last = None
                for i, f in enumerate(frames):
                    ps = people_by_frame.get(f, [])
                    if k >= len(ps) or nm not in ps[k]['J']: last = None; continue
                    q = to(view, ps[k]['J'][nm]); u = i / max(1, len(frames) - 1)
                    c = tuple(int(cc * (0.35 + 0.65 * u) + 255 * (1 - (0.35 + 0.65 * u))) for cc in col)
                    if last is not None: cv2.line(img, last, q, c, 2, cv2.LINE_AA)
                    last = q
        # stick figures every half second
        for i, f in enumerate(frames[::12]):
            for P in people_by_frame.get(f, []):
                J = P['J']
                for a, b in (('Hips', 'Spine2'), ('Spine2', 'Neck'), ('Neck', 'Head'), ('RightArm', 'RightForeArm'), ('RightForeArm', 'RightHand'),
                             ('LeftArm', 'LeftForeArm'), ('LeftForeArm', 'LeftHand'), ('RightArm', 'LeftArm'), ('Hips', 'RightUpLeg'), ('Hips', 'LeftUpLeg'),
                             ('RightUpLeg', 'RightLeg'), ('RightLeg', 'RightFoot'), ('LeftUpLeg', 'LeftLeg'), ('LeftLeg', 'LeftFoot')):
                    if a in J and b in J: cv2.line(img, to(view, J[a]), to(view, J[b]), (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(img, (700, 0), (700, H), (0, 0, 0), 1)
    cv2.putText(img, title + '  FRONT', (10, 24), 0, 0.7, (0, 0, 0), 2); cv2.putText(img, 'SIDE', (710, 24), 0, 0.7, (0, 0, 0), 2)
    cv2.putText(img, 'red=right hand  blue=left hand  green=head  (pale=start, strong=end)', (10, H - 8), 0, 0.5, (60, 60, 60), 1)
    if SMALL: img = cv2.resize(img, (960, 480), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_png, img)

def frame_sheet(frames_dir, sid, t0, t1, out_jpg, cols=6):
    """every drawn frame of the shot, cropped to where the people are"""
    import glob
    fs = sorted(p for p in glob.glob(os.path.join(frames_dir, sid, 'f_*.png')) + glob.glob(os.path.join(frames_dir, sid, 'f_*.jpg')) if not p.endswith('.mask.png'))
    fs = [p for p in fs if t0 * FPS - 1 <= int(os.path.basename(p)[2:].split('.')[0]) <= t1 * FPS + 1]
    if not fs: return 0
    boxes = []
    for p in fs:
        jp = p[:-4] + '.json'
        if os.path.exists(jp):
            for b in json.load(open(jp)):
                if b.get('person'): boxes.append(b['box'])
    im0 = cv2.imread(fs[0]); H, W = im0.shape[:2]
    if boxes:
        B = np.array(boxes); x0, y0 = B[:, 0].min(), B[:, 1].min(); x1, y1 = B[:, 2].max(), B[:, 3].max()
        pad = 30; x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    else: x0, y0, x1, y1 = 0, 0, W, H
    tw = 160 if SMALL else 320; th = int(tw * (y1 - y0) / max(1, (x1 - x0)))
    tiles = []
    for p in fs:
        im = cv2.imread(p)[y0:y1, x0:x1]; im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(im, '%.2f' % (int(os.path.basename(p)[2:].split('.')[0]) / FPS), (4, 16), 0, 0.5, (0, 0, 200), 1); tiles.append(im)
    while len(tiles) % cols: tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(out_jpg, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(fs)

def main():
    global _REC, _TOUCH, SMALL
    SMALL = '--small' in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(os.path.dirname(os.path.abspath(args[0])), 'moves')
    fdir = sys.argv[sys.argv.index('--frames') + 1] if '--frames' in sys.argv else None
    if fdir in args: args.remove(fdir)
    if out in args: args.remove(out)
    os.makedirs(out, exist_ok=True)
    _install()
    mod = _load(args[0]); want = set(args[1:])
    lines = []; total = 0
    for sid, t0, t1, fn in mod.SHOTS:
        if want and sid not in want: continue
        frames = list(range(int(round(t0 * FPS)), int(round(t1 * FPS)) + 1))
        by = {}; touches = []
        for f in frames:
            _REC = []; _TOUCH = []
            fn(f, f / FPS)
            by[f] = [P for P in _REC if P['drawn']]; touches += [(f,) + t for t in _TOUCH]
        _REC = _TOUCH = None
        iss = inspect_people(by, frames) + inspect_grips(by, frames)
        for (f, label, a, b, tol) in touches:
            d = float(np.linalg.norm(a - b))
            if d > tol: iss.append((f, 'TOUCH', '%s: %.0f cm away (allowed %.0f)' % (label, d, tol)))
        path_sheet(by, frames, os.path.join(out, sid + '_paths.png'), sid)
        if fdir: frame_sheet(fdir, sid, t0, t1, os.path.join(out, sid + '_frames.jpg'))
        iss.sort()
        lines.append('%s  (%.2f-%.2f s, %d frames, %d people): %s' % (sid, t0, t1, len(frames), max((len(v) for v in by.values()), default=0),
                                                              'NO PROBLEMS' if not iss else '%d PROBLEMS' % len(iss)))
        # group consecutive frames with the same problem
        last = None
        for f, kind, txt in iss:
            key = (kind, txt.split(' ')[0] + txt.split(' ')[1] if len(txt.split(' ')) > 1 else txt)
            if last and last[0] == key and f - last[2] <= 2: last[2] = f; last[4] = txt; continue
            if last: lines.append('    %-6s %6.2f-%6.2f s  %s' % (last[1], last[3] / FPS, last[2] / FPS, last[4]))
            last = [key, kind, f, f, txt]
        if last: lines.append('    %-6s %6.2f-%6.2f s  %s' % (last[1], last[3] / FPS, last[2] / FPS, last[4]))
        total += len(iss)
    verdicts = [l for l in lines if not l.startswith('    ')]
    rep = 'MOVEMENT REPORT\n' + ('ALL SHOTS: NO PROBLEMS' if total == 0 else 'TOTAL: %d problem frames' % total) + '\n--- one line per shot ---\n' + '\n'.join(verdicts) + '\n--- details ---\n' + '\n'.join(lines) + '\n\n' + ('ALL SHOTS: NO PROBLEMS' if total == 0 else 'TOTAL: %d problem frames - fix every one, then run again' % total) + \
          '\nThen look at every *_paths.png and every *_frames.jpg: arms move on smooth arcs, hands reach what they touch, weight shifts\n' \
          'before big moves, nothing snaps, nothing goes through the body, feet stay planted.\n'
    open(os.path.join(out, 'moves_report.txt'), 'w').write(rep); print(rep)

if __name__ == '__main__':
    main()
