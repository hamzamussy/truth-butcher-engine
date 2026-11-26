"""qa.py - check a finished (or part-finished) video before anyone sees it.

Usage:  python3 qa.py plan.json FRAMES_DIR [mix.wav] [--out QA_DIR] [--small]
--small (v12) makes the sheets 960 px wide (a quarter of the reading). The report starts with ONE verdict line
(read the text first; open pictures only for what the text cannot settle or for the required eye checks).
FRAMES_DIR holds the editor's output frames (e_00000.png ...). Writes into QA_DIR (default FRAMES_DIR/../qa):
  sheet_minute_01.jpg ...   contact sheets: one frame every 0.5 s, labelled with the time, 6 across
  cuts.jpg                  the frame before and after every cut, side by side (pops, jumps, wrong shot)
  report.txt                every automatic finding, then a checklist that must be gone through by eye
Automatic checks:
  picture  - blank / near-empty frames, missing frames, sudden jumps that are not planned cuts (pops),
             frozen stretches longer than 2.5 s that are not planned holds
  sound    - loudness (target -14 LUFS), true peak (<= -1 dBTP), clipping, silences longer than 1.2 s,
             every sound cue in the plan exists in the library
It cannot judge taste. The sheets and the checklist are for the eyes; nothing is delivered until both are clean.
"""
import os, sys, json, glob, math, subprocess
import numpy as np, cv2

FPS = 24
HERE = os.path.dirname(os.path.abspath(__file__))


def load_frames(d):
    fs = sorted(glob.glob(os.path.join(d, 'e_*.png')) + glob.glob(os.path.join(d, 'e_*.jpg')))
    idx = [int(os.path.basename(f)[2:7]) for f in fs]
    return dict(zip(idx, fs))


def small(path, w=320):
    im = cv2.imread(path)
    if im is None: return None
    h = int(im.shape[0] * w / im.shape[1])
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def planned_cuts(plan):
    """frames where a big change is planned: cuts, transitions (and their length), effects, narrator in/out"""
    fr = set()
    def win(t, a, b):
        c = int(round(float(t) * FPS))
        for f in range(c - a, c + b + 1): fr.add(f)
    for s in plan.get('shots', []) or []:
        if not isinstance(s, dict): continue
        for kk in ('t0', 't1'):
            if kk in s: win(s[kk], 2, 2)
        if (s.get('trans') or s.get('transition')) and 't0' in s: win(s['t0'], 12, 12)   # whip / cleaver / tear / ink
        if s.get('drawon') and 't0' in s: win(s['t0'], 0, int(float(s['drawon']) * FPS) + 2)   # live draw-on
        for e in s.get('effects', []) or []:
            if 't0' in e: win(e['t0'], 3, 6)
            if 't1' in e: win(e['t1'], 2, 2)
            if 't' in e: win(e['t'], 3, 6)
    for tp in (plan.get('progress') or {}).get('points', []): win(tp, 0, 30)      # counter drop + slash
    ot = plan.get('outro_title')
    if ot:
        import title as _TI
        win(_TI.times(ot)[2], 4, 26)                                                  # outro slice + fall
    for s in (plan.get('narrator') or {}).get('segments', []):
        for kk in ('t0', 't1'):
            if kk in s: win(s[kk], 8, 8)                                        # narrator pops in / out
    return fr

def picture(plan, frames, out, rep):
    if not frames: rep.append('PICTURE: no frames found'); return []
    n_exp = int(round(plan.get('duration', 0) * FPS)) or (max(frames) + 1)
    miss = [f for f in range(n_exp) if f not in frames]
    if miss: rep.append('PICTURE: %d missing frames, first at %.2fs' % (len(miss), miss[0] / FPS))
    cuts = planned_cuts(plan)
    diffs, prev, blank, cut_list = {}, None, [], []
    for f in sorted(frames):
        im = small(frames[f], 160)
        if im is None: rep.append('PICTURE: unreadable frame %d' % f); continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if g.std() < 3.0: blank.append(f)
        if prev is not None: diffs[f] = float(np.abs(g - prev).mean())
        prev = g
    if blank: rep.append('PICTURE: %d near-empty frames (e.g. %.2fs) - check they are meant to be paper only' % (len(blank), blank[0] / FPS))
    if diffs:
        v = np.array(list(diffs.values())); med = float(np.median(v)) + 0.5
        for f, d in diffs.items():
            if d > max(14.0, 8 * med):
                near = f in cuts
                cut_list.append(f)
                if not near: rep.append('PICTURE: sudden jump at %.2fs (diff %.1f) with no planned cut - check for a pop' % (f / FPS, d))
        run = 0
        for f in sorted(diffs):
            run = run + 1 if diffs[f] < 0.05 else 0
            if run == int(2.5 * FPS): rep.append('PICTURE: picture frozen for 2.5 s around %.2fs - intended?' % (f / FPS))
    # contact sheets per minute
    last = max(frames)
    for m in range(int(last / (60 * FPS)) + 1):
        tiles = []
        for f in range(m * 60 * FPS, min(last + 1, (m + 1) * 60 * FPS), FPS // 2):
            if f not in frames: continue
            t = small(frames[f], 160 if SMALL else 320)
            cv2.rectangle(t, (0, 0), (74, 18), (255, 255, 255), -1)
            cv2.putText(t, '%d:%05.2f' % (f // (60 * FPS), (f % (60 * FPS)) / FPS), (3, 14), 0, 0.42, (0, 0, 200), 1)
            tiles.append(t)
        if not tiles: continue
        while len(tiles) % 6: tiles.append(np.full_like(tiles[0], 255))
        cv2.imwrite(os.path.join(out, 'sheet_minute_%02d.jpg' % (m + 1)),
                    np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if cut_list:
        rows = []
        for f in cut_list[:40]:
            a, b = small(frames.get(f - 1, frames[f]), 240 if SMALL else 320), small(frames[f], 240 if SMALL else 320)
            cv2.putText(b, '%.2fs' % (f / FPS), (3, 14), 0, 0.42, (0, 0, 200), 1)
            rows.append(np.hstack([a, b]))
        cv2.imwrite(os.path.join(out, 'cuts.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cut_list


def sound(plan, wav, rep):
    if not wav or not os.path.exists(wav): rep.append('SOUND: no mix given - not checked'); return
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', wav, '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    try:
        I = float(r.split('Integrated loudness:')[1].split('I:')[1].split('LUFS')[0])
        TP = float(r.split('True peak:')[1].split('Peak:')[1].split('dBFS')[0])
        rep.append('SOUND: loudness %.1f LUFS (target -14 +/- 1), true peak %.1f dBTP (max -1.0)' % (I, TP))
        if abs(I + 14) > 1.0: rep.append('SOUND: LOUDNESS OFF TARGET')
        if TP > -0.9: rep.append('SOUND: TRUE PEAK TOO HIGH')
    except Exception:
        rep.append('SOUND: could not read loudness')
    try:
        import soundfile as sf
        x, sr = sf.read(wav, always_2d=True); m = np.abs(x).max(1)
        clip = int((m > 0.999).sum())
        if clip: rep.append('SOUND: %d clipped samples' % clip)
        hop = sr // 20; e = np.array([m[i:i + hop].max() for i in range(0, len(m) - hop, hop)])
        quiet = e < 10 ** (-50 / 20); run = 0
        for i, q in enumerate(quiet):
            run = run + 1 if q else 0
            if run == 24: rep.append('SOUND: %.1f s of silence ending near %.2fs - intended?' % (run / 20, i / 20))
    except Exception as ex:
        rep.append('SOUND: sample checks skipped (%s)' % ex)
    try:
        idx = json.load(open(os.path.join(HERE, 'sounds', 'index.json')))
        kinds = set(idx.keys()) if isinstance(idx, dict) else set()
        for c in (plan.get('sfx') or []) + (plan.get('tension') or []):
            k = (c.get('kind') or c.get('name') or '') if isinstance(c, dict) else ''
            k = k.split('#')[0]
            if c.get('type') == 'note': k = {'piano': 'piano_dark', 'cello': 'cello_note', 'stab': 'string_stab'}.get(k, k)
            if k and not glob.glob(os.path.join(HERE, 'sounds', k + '_*.ogg')) and not os.path.exists(os.path.join(HERE, 'sounds', k + '.ogg')) and k not in kinds:
                rep.append('SOUND: cue "%s" at %.2fs has no recording in the library' % (k, float(c.get('t', 0))))
    except Exception:
        pass


CHECKLIST = """
EYE CHECKLIST (go through every contact sheet, every cut, and watch every minute at full speed):
  narrator   hat always on; rope and tie swing only when he moves and settle; arms never behind the body when
             crossing it; elbows round; hands in the cuffs; lip-sync on every word; never cut off by the frame edge
  people     arms and hands never through the body or the head; feet on the ground (no sliding, no floating);
             walking direction = facing direction; casual clothes, no hats or coats
  objects    every object complete and correct (chairs have legs, lamps connected, nothing floating or cut in half);
             vehicles face the way they move; nothing pops in or out between frames
  scenes     the right place for the line; empty backgrounds have the moving pencil smoke; navy only on water,
             sweat, rain, reflections; no on-screen text
  effects    every transition and effect lands on its word; no flashes of the wrong shot at a cut
  sound      every sound effect matches what is on screen and lands on its frame; nothing harsh, nothing missing;
             tension sounds under the right moments; no music; voice always clear over everything
"""


SMALL = False
def main():
    global SMALL
    SMALL = '--small' in sys.argv
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    plan = json.load(open(a[0])); frames = load_frames(a[1]); wav = a[2] if len(a) > 2 else None
    out = out or os.path.join(os.path.dirname(os.path.abspath(a[1])), 'qa'); os.makedirs(out, exist_ok=True)
    rep = []
    picture(plan, frames, out, rep)
    sound(plan, wav, rep)
    verdict = 'VERDICT: no automatic findings' if not rep else 'VERDICT: %d automatic findings (%d picture, %d sound)' % (len(rep), sum(r.startswith('PICTURE') for r in rep), sum(r.startswith('SOUND') for r in rep))
    txt = 'QA REPORT\n' + verdict + '\n' + ('\n'.join(' - ' + r for r in rep) if rep else ' - no automatic findings') + '\n' + CHECKLIST
    open(os.path.join(out, 'report.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
