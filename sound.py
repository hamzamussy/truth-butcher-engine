"""sound.py - the soundtrack (v7.1): real recorded effects + a tension layer, NO music by default.

Every on-screen event in the plan gets a natural sound picked from post/sounds/ (several recordings per sound,
a different one each time, with a slight random pitch and level so repeats never sound copy-pasted). On top of
that a tension layer: low drones, heartbeat, single dark piano / cello notes, risers into each new reason,
ticking clocks, ear ring, place ambience (street, office, bus...) and true silences. Mixed to -14 LUFS / -1 dBTP.

Plan keys it reads (all optional except vo_final/duration/shots):
  "music": null (default: no music) or a path to Mussy's own track (ducked under the voice)
  "tension": [ {"type": "drone", "t0": 4.0, "t1": 12.0, "level": 1.0, "kind": "drone_low"},
               {"type": "heartbeat", "t0": 8.9, "t1": 10.2, "speed": "slow"|"fast"},
               {"type": "note", "t": 9.0, "kind": "piano"|"cello"|"stab"},
               {"type": "riser", "t": 20.0, "len": "short"|"long"},          # t = the moment it peaks
               {"type": "tick", "t0": 30, "t1": 34, "fast": false},
               {"type": "ring", "t": 41.0},
               {"type": "silence", "t0": 9.0, "t1": 10.1} ]                   # everything but the voice drops out
  "ambience": [ {"kind": "city_street", "t0": 0, "t1": 8, "level": 1.0} ]    # place sound under a scene
  "sfx": [ {"kind": "cash_register", "t": 12.3, "gain": 1.0, "pan": 0.5}, ... ]  # any sound name in sounds/index.json;
         "door#2" picks that exact recording (door_2.ogg) instead of a random one
         meme sounds "vine_boom" and "bruh": at most 2 each per video (extras are skipped with a warning)
  "auto_tension": true (default) - adds a riser into every cleaver, a dark note + slow heartbeat under every stare
  "sfx_under_voice_lu": 10, "tension_under_voice_lu": 14, "ambience_under_voice_lu": 22, "music_under_voice_lu": 17

Usage: python3 sound.py plan.json out_mix.wav [out_sfx_stem.wav]
"""
import os, sys, json, math, glob, subprocess
import numpy as np
from scipy.io import wavfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sfxlib as X
SR = X.SR
LIB = os.path.join(HERE, 'sounds')
MEME_MAX = {'vine_boom': 2, 'bruh': 2}

# ------------------------------------------------------------------ the sound library
_BANK = {}
def _decode(p):
    a = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(a, np.float32).copy()

def bank(kind):
    if kind not in _BANK:
        fs = sorted(glob.glob(os.path.join(LIB, kind + '_[0-9]*.ogg')), key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]))
        _BANK[kind] = [_decode(p) for p in fs]
    return _BANK[kind]

class Picker:
    """chooses a recording per use: never the same one twice in a row, slight pitch / level variation"""
    def __init__(self, seed=11):
        self.rg = np.random.default_rng(seed); self.last = {}
    def __call__(self, kind, pitch=0.035, gain_db=1.5, rate=1.0):
        want = None
        if '#' in kind: kind, want = kind.split('#'); want = int(want) - 1     # 'door#2' = that exact recording
        b = bank(kind)
        if not b: return None
        i = int(self.rg.integers(len(b))) if want is None else min(want, len(b) - 1)
        if len(b) > 1 and i == self.last.get(kind): i = (i + 1) % len(b)
        self.last[kind] = i
        x = b[i]
        r = rate * (1 + self.rg.uniform(-pitch, pitch))
        if abs(r - 1) > 1e-3:
            n = int(len(x) / r); x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        return (x * 10 ** (self.rg.uniform(-gain_db, gain_db) / 20)).astype(np.float32)

def looped(x, dur, fade_in=0.6, fade_out=0.8):
    """repeat a recording to fill dur seconds with soft crossfades; fades at both ends"""
    N = int(dur * SR)
    if N <= 0 or x is None or not len(x): return np.zeros(max(N, 0))
    xf = int(min(0.5 * SR, len(x) // 4)); out = np.zeros(N + len(x)); pos = 0
    while pos < N:
        seg = x.copy()
        if pos > 0 and xf: seg[:xf] *= np.linspace(0, 1, xf)
        if xf: seg[-xf:] *= np.linspace(1, 0, xf)
        out[pos:pos + len(seg)] += seg; pos += len(seg) - xf
    out = out[:N]
    a = min(N // 2, int(fade_in * SR)); b = min(N // 2, int(fade_out * SR))
    if a: out[:a] *= np.linspace(0, 1, a)
    if b: out[-b:] *= np.linspace(1, 0, b)
    return out

# ------------------------------------------------------------------ cue lists
def sfx_cues(plan, pick):
    """(time, sound, pan 0..1, gain) for the effects stem"""
    out = []; W = plan.get('size', [1920, 1080])[0]
    def add(t, kind, pan=0.5, g=1.0, align_peak=False, **kw):
        _k = kw.pop('_k', kind if isinstance(kind, str) else 'code'); _free = kw.pop('_free', False)
        x = pick(kind, **kw) if isinstance(kind, str) else kind
        if x is None: return
        if align_peak: t = t - np.argmax(np.abs(x)) / SR           # the loudest moment lands exactly on t
        out.append((t, x, pan, g, _k, _free))
    for s in plan['shots']:
        tr = (s.get('transition') or {}).get('type', 'cut'); t0 = s['t0']
        if tr == 'cleaver':
            dur = s['transition'].get('dur', 0.6); hit = t0 + 0.30 * dur
            add(hit - 0.16, 'whoosh_fast', 0.45, 0.45)
            add(hit, 'chop', 0.5, 1.0, align_peak=True); add(hit, 'meat_slap', 0.5, 0.35, align_peak=True)
        elif tr == 'whip': add(t0 - 0.05, 'whoosh_fast', 0.5, 0.75)
        elif tr == 'tear': add(t0, 'paper_rip', 0.6, 0.85)
        elif tr == 'ink': add(t0, 'ink_drop', 0.5, 0.7); add(t0 + 0.05, 'whoosh_soft', 0.5, 0.35)
        if s.get('drawon', 0) > 0:
            d = s['drawon']; n = max(1, int(round(d / 0.9)))
            for k in range(n):
                x = pick('pencil_scribble')
                if x is None: continue
                m = int(min(len(x), (d / n + 0.15) * SR)); x = x[:m].copy(); f = min(2400, m); x[-f:] *= np.linspace(1, 0, f)
                out.append((t0 + k * d / n, x, 0.35 + 0.3 * (k % 2), 0.4, 'pencil_scribble', False))
        for e in s.get('effects', []):
            if e.get('sfx') is False: continue
            if e['type'] == 'shake': add(e['t'], 'boom_low', 0.5, 0.75 * min(1.3, e.get('amp', 12) / 12), align_peak=True)
            if e['type'] == 'snapzoom': add(e['t'] - 0.02, 'whoosh_fast', 0.5, 0.45, rate=1.25)
            if e['type'] == 'freeze': add(e['t0'], 'camera_shutter', 0.5, 0.6); add(e['t0'] + 0.02, 'tape_stop', 0.5, 0.35)
            if e['type'] == 'replay': add(e['t0'], 'tape_rewind', 0.5, 0.75)
    if (plan.get('progress') or {}).get('points'):             # v8.1 counter: whoosh, slam, blade shing, fill thud
        import progress as _PG
        for tp in plan['progress']['points']:
            for (dt, kind, g, rate) in _PG.SOUND: add(tp + dt, kind, 0.2, g, rate=rate, _free=True)
    if plan.get('outro_title'):                                   # v8.1 outro title: slam per word, the blade, the fall
        import title as _TI
        for (tt, kind, g, rate) in _TI.sound_cues(plan['outro_title']):
            if kind == 'FIRE': add(tt, X.fire(_TI.BURN + 0.7), 0.5, g, _free=True)        # made in code: ignition, roar, crackle
            else: add(tt, kind, 0.5, g, rate=rate, _free=True)
    for c in ([] if plan.get('progress') else plan.get('counter', [])):
        add(c[0], 'whoosh_soft', 0.25, 0.4)
        add(c[0] + 0.55, 'chop', 0.25, 0.8, align_peak=True); add(c[0] + 0.62, 'knife_scrape', 0.25, 0.3)
    nd = plan.get('narrator') or {}
    for sg in nd.get('segments', []):
        x = 0.5 if not isinstance(sg['x'], (int, float)) else (sg['x'] / W if sg['x'] > 1.5 else sg['x']); pan = float(np.clip(x, 0.15, 0.85))
        en, ex = sg.get('enter', 'cut'), sg.get('exit', 'cut')
        if en == 'pop': add(sg['t0'], 'pop', pan, 0.55)
        if en == 'slide' or en.startswith('peek'): add(sg['t0'], 'whoosh_soft', pan, 0.45)
        if en.startswith('walk_from'):
            wd = sg.get('walk_in', 1.0); tt = sg['t0'] + 0.1
            while tt < sg['t0'] + wd: add(tt, 'step_concrete_step', pan, 0.5); tt += 1 / 3.2
        if ex == 'pop': add(sg['t1'] - 0.2, 'pop', pan, 0.4, rate=1.15)
        if ex == 'slide': add(sg['t1'] - 0.3, 'whoosh_soft', pan, 0.35)
        if ex.startswith('walk_to'):
            wd = sg.get('walk_out', 1.0); tt = sg['t1'] - wd
            while tt < sg['t1']: add(tt, 'step_concrete_step', pan, 0.5); tt += 1 / 3.2
    for g in nd.get('gestures', []):
        if g.get('pose') in ('rest',): continue
        add(g['t'], 'cloth_rustle', 0.5, 0.22)                     # a soft clothing move, felt more than heard
    used = {}
    import fxlayer as _FXL
    import subscribe as _SUB
    for e in list(plan.get('sfx', [])) + _FXL.sound_cues(plan) + _SUB.sound_cues(plan):
        k = e['kind']
        if k in MEME_MAX:
            used[k] = used.get(k, 0) + 1
            if used[k] > MEME_MAX[k]: print('note: skipped extra %s at %.2f s (max %d per video)' % (k, e['t'], MEME_MAX[k])); continue
        if bank(k.split('#')[0]): add(e['t'], k, e.get('pan', 0.5), e.get('gain', 1.0), align_peak=e.get('on_peak', k in ('vine_boom', 'boom_low', 'chop', 'punch', 'thud')), _free=e.get('free', False))
        elif hasattr(X, k):                                         # old built-in code sounds still work
            snd = getattr(X, k)(); snd = snd[0] if isinstance(snd, tuple) else snd; add(e['t'], snd, e.get('pan', 0.5), e.get('gain', 1.0))
        else: print('note: unknown sound', k)
    return sound_check(plan, out)

# ---------------------------------------------------------------- v11.1 sound check (Mussy: effects ran into unrelated
# scenes, some were too loud). Every effect now: stops at the cut of the shot it belongs to (short fade), is never
# longer than its moment needs, and is levelled against the others. A report lists every effect (sound_check.txt).
LONG_OK = {'tape_rewind': 1.6, 'riser_long': 6.0, 'riser_short': 2.5, 'drum_roll': 2.0, 'braam': 2.5, 'heartbeat_slow': 3.0,
           'heartbeat_fast': 3.0, 'clock_tick': 2.0, 'clock_tick_fast': 2.0, 'water_pour': 1.6, 'money_count': 1.4, 'typing': 1.4}
MAX_LEN = 1.2                       # any other effect: at most this long (then faded)
FADE = 0.10
LOUD_CAP = 4.5                      # no effect more than 4.5 dB above the typical effect
SC_REPORT = []

def _peak_rms(x):
    n = int(0.05 * SR)
    if len(x) < n: return float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    c = np.cumsum(np.r_[0.0, x.astype(np.float64) ** 2]); w = (c[n:] - c[:-n]) / n
    return float(np.sqrt(w.max()) + 1e-9)

RUSTLE = ('cloth_rustle', 'paper_rustle'); RUSTLE_GAP = 2.0
def sound_check(plan, cues):
    vis = sorted([s for s in plan['shots'] if s.get('t0', 0) < 1e5], key=lambda s: s['t0'])
    T0 = np.array([s['t0'] for s in vis]); T1 = np.array([s['t1'] for s in vis])
    def shot_at(t):
        i = int(np.searchsorted(T0, t + 1e-6, side='right') - 1)
        return vis[i] if 0 <= i < len(vis) else None
    SC_REPORT.clear()
    # v11.2 clutter pass: no doubles, gesture rustles thinned out, whooshes never stacked
    cues = sorted(cues, key=lambda c: c[0]); keep = []; last = {}
    for c in cues:
        t, x, pan, g, k, free = c; base = k.split('#')[0]
        if not free:
            fam = 'whoosh' if base.startswith('whoosh') else 'rustle' if base in RUSTLE else base
            gap = {'whoosh': 0.45, 'rustle': RUSTLE_GAP}.get(fam, 0.08)      # other kinds: only true doubles (rhythms stay)
            if fam in last and t - last[fam] < gap:
                SC_REPORT.append((t, k, 0.0, 0.0, '-', 'dropped (%s too close to the last one)' % fam)); continue
            last[fam] = t
            if fam == 'rustle':
                m = int(0.7 * SR)
                if len(x) > m: x = x[:m].copy(); f = int(FADE * SR); x[-f:] *= np.linspace(1, 0, f) ** 2
                g = g * 0.7
        keep.append((t, x, pan, g, k, free))
    cues = keep
    lv = [20 * math.log10(_peak_rms(x * g)) for (t, x, p, g, k, fr) in cues]
    med = float(np.median(lv)) if lv else 0.0
    # footsteps all at one even level (within 2 dB of the footstep median)
    st = [L for (c, L) in zip(cues, lv) if c[4].split('#')[0].startswith('step_')]
    smed = float(np.median(st)) if st else 0.0
    for i, (c, L) in enumerate(zip(cues, lv)):
        if c[4].split('#')[0].startswith('step_') and abs(L - smed) > 2.0:
            d = (L - smed) - math.copysign(2.0, L - smed); t, x, pan, g, k, free = c
            cues[i] = (t, x, pan, g * 10 ** (-d / 20), k, free); lv[i] = L - d
    out = []
    for (t, x, pan, g, k, free), L in zip(cues, lv):
        notes = []; x = x.astype(np.float32)
        base = k.split('#')[0]
        lim = LONG_OK.get(base, MAX_LEN)
        s = shot_at(max(t, 0.0) + 0.04)
        if s is not None and not free:
            end = s['t1']
            if end - t < 0.3 and s is not vis[-1]:          # a sound on the cut itself (transition): it belongs to the next shot
                nx = shot_at(end + 0.01); end = nx['t1'] if nx is not None else end
            lim = min(lim, end - t + 0.06)
        if len(x) > lim * SR:
            m = max(int(lim * SR), int(0.06 * SR)); x = x[:m].copy(); f = min(int(FADE * SR), m // 2); x[-f:] *= np.linspace(1, 0, f) ** 2
            notes.append('cut to %.2fs' % (m / SR))
        if L - med > LOUD_CAP:                               # much louder than the others: brought down
            g = g * 10 ** (-(L - med - LOUD_CAP) / 20); notes.append('down %.1f dB' % (L - med - LOUD_CAP))
        out.append((t, x, pan, g))
        SC_REPORT.append((t, k, len(x) / SR, L - med, s['id'] if s else '-', ', '.join(notes)))
    # crowding: more than 4 effects sounding at once -> the extra ones a little quieter
    ts = sorted(range(len(out)), key=lambda i: out[i][0])
    for a, i in enumerate(ts):
        t, x, p, g = out[i]; live = sum(1 for j in ts[max(0, a - 12):a] if out[j][0] + len(out[j][1]) / SR > t)
        if live >= 4: out[i] = (t, x, p, g * 0.7)
    return out

def write_sound_check(path):
    with open(path, 'w') as f:
        f.write('SOUND CHECK - every effect: time, sound, length, level vs the median effect, shot, what was fixed\n')
        for (t, k, L, d, sid, n) in sorted(SC_REPORT):
            f.write('%8.2f  %-18s %5.2fs  %+5.1f dB  %-10s %s\n' % (t, k[:18], L, d, sid, n))
        R = SC_REPORT
        f.write('\nSUMMARY: %d effects kept, %d dropped (doubles / crowding), %d cut at their scene end or max length, %d turned down\n'
                % (sum(1 for r in R if not r[5].startswith('dropped')), sum(1 for r in R if r[5].startswith('dropped')),
                   sum(1 for r in R if 'cut to' in r[5]), sum(1 for r in R if 'down' in r[5])))
        f.write('Then by ear: every effect matches what is on screen, nothing rings into the next scene, nothing jumps out.\n')

def tension_cues(plan, pick):
    """returns (hits, beds): hits = (t, sound, pan, gain); beds = list of (start, array, gain) long layers"""
    hits, beds = [], []
    T = list(plan.get('tension', []))
    if plan.get('auto_tension', True):
        for s in plan['shots']:
            if (s.get('transition') or {}).get('type') == 'cleaver':
                T.append({'type': 'riser', 't': s['t0'] + 0.30 * s['transition'].get('dur', 0.6), 'len': 'short', 'auto': True})
        for a, b in (plan.get('narrator') or {}).get('stare', []):
            T.append({'type': 'note', 't': a, 'kind': 'piano', 'auto': True})
            T.append({'type': 'heartbeat', 't0': a, 't1': b + 0.4, 'speed': 'slow', 'auto': True})
    for c in T:
        ty = c['type']; lv = c.get('level', 1.0)
        if ty == 'drone':
            k = c.get('kind', 'drone_low'); x = pick(k, pitch=0.0, gain_db=0)
            beds.append((c['t0'], looped(x, c['t1'] - c['t0'], 1.5, 1.2), 0.8 * lv))
        elif ty == 'heartbeat':
            k = 'heartbeat_fast' if c.get('speed') == 'fast' else 'heartbeat_slow'; x = pick(k, pitch=0.0, gain_db=0)
            beds.append((c['t0'], looped(x, c['t1'] - c['t0'], 0.25, 0.5), 1.0 * lv))
        elif ty == 'tick':
            k = 'clock_tick_fast' if c.get('fast') else 'clock_tick'; x = pick(k, pitch=0.0, gain_db=0)
            beds.append((c['t0'], looped(x, c['t1'] - c['t0'], 0.2, 0.4), 0.9 * lv))
        elif ty == 'note':
            k = {'piano': 'piano_dark', 'cello': 'cello_note', 'stab': 'string_stab'}.get(c.get('kind', 'piano'), c.get('kind'))
            x = pick(k, pitch=0.0)
            if x is not None:
                m = int(c.get('dur', 3.0) * SR)                  # v11.1: a note rings 3 s at most, then fades
                if len(x) > m: x = x[:m].copy(); x[-int(0.9 * SR):] *= np.linspace(1, 0, int(0.9 * SR)) ** 2
                hits.append((c['t'], x, 0.5, 0.75 * lv))
        elif ty == 'riser':
            k = 'riser_long' if c.get('len') == 'long' else 'riser_short'; x = pick(k, pitch=0.0)
            if x is not None:
                pk = int(np.argmax(np.abs(x) * np.linspace(0.6, 1.0, len(x))))   # risers peak late
                x = x[:pk + int(0.06 * SR)]; x[-int(0.06 * SR):] *= np.linspace(1, 0, int(0.06 * SR))
                hits.append((c['t'] - len(x) / SR + 0.06, x, 0.5, 0.55 * lv))
        elif ty == 'ring':
            x = pick('ear_ring', pitch=0.0)
            if x is not None:
                d = c.get('dur', 2.5); x = x[:int(d * SR)].copy(); x[-int(0.8 * SR):] *= np.linspace(1, 0, min(len(x), int(0.8 * SR)))
                hits.append((c['t'], x, 0.5, 0.35 * lv))
    return hits, beds

# ------------------------------------------------------------------ rendering
def render(cl, dur, beds=None):
    N = int(dur * SR) + SR; L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
    for (t0, snd, pan, g) in cl:
        i = int(round(t0 * SR))
        if i < 0: snd = snd[-i:]; i = 0
        n = min(len(snd), N - i)
        if n <= 0: continue
        L[i:i + n] += snd[:n] * g * math.cos(pan * math.pi / 2) * 1.414
        R[i:i + n] += snd[:n] * g * math.sin(pan * math.pi / 2) * 1.414
    for (t0, snd, g) in beds or []:
        i = int(round(t0 * SR)); n = min(len(snd), N - i)
        if n > 0: L[i:i + n] += snd[:n] * g; R[i:i + n] += snd[:n] * g
    return np.stack([L, R], 1)[:int(dur * SR)]

def _movavg(x, n):
    """centred moving average (same as np.convolve(x, ones(n)/n, 'same'), but fast and light on long videos)"""
    h = (n - 1) // 2 if n % 2 else n // 2
    c = np.cumsum(np.pad(x.astype(np.float64), (h + 1, n - 1 - h)))
    c[0] = 0.0
    return ((c[n:] - c[:-n]) / n).astype(np.float32)

def voice_env(vo):
    hop = SR // 50; e = np.sqrt(np.maximum(_movavg(vo.astype(np.float32) ** 2, hop), 0))
    e = _movavg(e, SR // 5); return np.clip(e / (np.percentile(e, 95) + 1e-9), 0, 1).astype(np.float32)

def silence_gain(plan, N):
    g = np.ones(N, np.float32); r = int(0.08 * SR)
    for c in plan.get('tension', []):
        if c.get('type') != 'silence': continue
        a, b = int(c['t0'] * SR), int(c['t1'] * SR)
        a0 = max(0, a - r); g[a0:a] = np.minimum(g[a0:a], np.linspace(1, 0, a - a0)); g[a:b] = 0
        b1 = min(N, b + r); g[b:b1] = np.minimum(g[b:b1], np.linspace(0, 1, b1 - b))
    for a, b in plan.get('music_drops', []):                       # older plans: same meaning
        g[int(a * SR):int(b * SR)] = 0
    return g

def lufs(p):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', p, '-af', 'loudnorm=print_format=summary', '-f', 'null', '-'], capture_output=True, text=True).stderr
    try: return float([l for l in r.splitlines() if 'Input Integrated' in l][0].split()[2])
    except Exception: return -70.0

def build(plan, out_mix, out_stem=None):
    dur = plan['duration']; tmp = os.path.splitext(out_mix)[0]; N = int(dur * SR)
    vo = X_load(plan['vo_final'])[:N].astype(np.float32); vo = np.pad(vo, (0, max(0, N - len(vo))))
    pick = Picker(plan.get('sound_seed', 11))
    sil = silence_gain(plan, N)[:, None]
    stems = []
    sx = render(sfx_cues(plan, pick), dur) * sil
    sp = out_stem or tmp + '_sfx.wav'; wavfile.write(sp, SR, (sx / (np.abs(sx).max() + 1e-9) * 0.9).astype(np.float32))
    stems.append((sp, plan.get('sfx_under_voice_lu', 10.0)))
    hits, beds = tension_cues(plan, pick)
    if hits or beds:
        duck = (1 - 0.45 * voice_env(vo))[:, None]                  # beds dip under the voice
        tn = (render(hits, dur) + render([], dur, beds) * duck) * sil
        tp = tmp + '_tension.wav'; wavfile.write(tp, SR, (tn / (np.abs(tn).max() + 1e-9) * 0.9).astype(np.float32))
        stems.append((tp, plan.get('tension_under_voice_lu', 14.0)))
    amb = plan.get('ambience', [])
    if amb:
        ab = [(a['t0'], looped(pick(a['kind'], pitch=0.0, gain_db=0), a['t1'] - a['t0'], 0.5, 0.5), a.get('level', 1.0)) for a in amb if bank(a['kind'])]
        am = render([], dur, ab) * (1 - 0.35 * voice_env(vo))[:, None] * sil
        ap = tmp + '_ambience.wav'; wavfile.write(ap, SR, (am / (np.abs(am).max() + 1e-9) * 0.9).astype(np.float32))
        stems.append((ap, plan.get('ambience_under_voice_lu', 22.0)))
    mus = plan.get('music')                                          # v7.1: no music unless a file is given
    if mus and mus != 'auto' and os.path.exists(mus):
        m = X_load(mus); m = np.tile(m, int(math.ceil(N / len(m))))[:N] * (1 - 0.55 * voice_env(vo)) * sil[:, 0]
        mp = tmp + '_music.wav'; wavfile.write(mp, SR, np.stack([m, m], 1).astype(np.float32))
        stems.append((mp, plan.get('music_under_voice_lu', 17.0)))
    vp = tmp + '_vo.wav'; wavfile.write(vp, SR, vo.astype(np.float32))
    lv = lufs(vp)
    ins = ['-i', vp]; fc = '[0:a]pan=stereo|c0=c0|c1=c0[v];'; mixin = '[v]'
    for k, (p, under) in enumerate(stems):
        db = (lv - under) - lufs(p)
        ins += ['-i', p]; fc += '[%d:a]volume=%.2fdB[s%d];' % (k + 1, db, k); mixin += '[s%d]' % k
        print('%-10s %+6.1f dB' % (os.path.basename(p).split('_')[-1].split('.')[0], db))
    fc += mixin + 'amix=inputs=%d:normalize=0:duration=first,loudnorm=I=-14:TP=-1.0:LRA=11[o]' % (len(stems) + 1)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error'] + ins + ['-filter_complex', fc, '-map', '[o]', '-ar', '48000', out_mix], check=True)
    print('voice %.1f LUFS | final %.1f LUFS' % (lv, lufs(out_mix)))
    write_sound_check(os.path.join(os.path.dirname(os.path.abspath(out_mix)), 'sound_check.txt'))

def X_load(path):
    sr, a = wavfile.read(path) if path.lower().endswith('.wav') else (SR, None)
    if a is None: return _decode(path)
    a = a.astype(np.float64)
    if np.abs(a).max() > 2: a = a / 32768.0
    if a.ndim == 2: a = a.mean(1)
    if sr != SR:
        import scipy.signal as ss
        a = ss.resample_poly(a, SR, sr)
    return a

if __name__ == '__main__':
    plan = json.load(open(sys.argv[1]))
    build(plan, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
