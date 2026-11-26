"""clean the downloaded sounds into tb/post/sounds/<kind>_<n>.ogg (mono 48 kHz):
trim silence, cut one-shots to their main hit, fade edges, level-match, loops capped at 60 s"""
import subprocess, numpy as np, glob, os, re, json, collections
SR = 48000; OUT = '/home/claude/tb/post/sounds'
def load(p):
    a = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(a, np.float32).copy()
def save(x, name):
    p = os.path.join(OUT, name + '.ogg')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', '-c:a', 'libvorbis', '-q:a', '5', p], input=x.astype(np.float32).tobytes(), check=True)
def env_db(x, hop=240):
    e = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, 'same')[::hop] + 1e-12); return 20 * np.log10(e)
def trim(x, rel=-42, pad=0.012, tail_rel=-50):
    db = env_db(x); hop = 240
    on = np.nonzero(db > db.max() + rel)[0]; tl = np.nonzero(db > db.max() + tail_rel)[0]
    if not len(on): return x
    a = max(0, on[0] * hop - int(pad * SR)); b = min(len(x), tl[-1] * hop + int(0.05 * SR))
    return x[a:b]
def fade(x, fi=0.004, fo=0.03):
    x = x.copy(); n1 = min(len(x) // 4, int(fi * SR)); n2 = min(len(x) // 3, int(fo * SR))
    if n1: x[:n1] *= np.linspace(0, 1, n1)
    if n2: x[-n2:] *= np.linspace(1, 0, n2) ** 2
    return x
def hits(x, hop=240):
    db = env_db(x, hop); d = np.diff(db, prepend=db[0]); thr = db.max() - 18
    idx = [i for i in range(1, len(db)) if d[i] > 6 and db[i] > thr]
    out = []
    for i in idx:
        if not out or i - out[-1] > int(0.08 * SR / hop): out.append(i)
    return [i * hop for i in out]
def main_hit(x, maxlen=1.6):
    """the loudest single hit: from just before it to just before the next hit"""
    hs = hits(x)
    if len(hs) <= 1: return x
    db = env_db(x); hop = 240
    peaks = [db[h // hop: h // hop + 20].max() for h in hs]
    k = int(np.argmax(peaks)); a = max(0, hs[k] - int(0.015 * SR))
    b = hs[k + 1] - int(0.01 * SR) if k + 1 < len(hs) else len(x)
    return x[a:min(b, a + int(maxlen * SR))]
def level(x, loop=False):
    if loop: r = np.sqrt((x ** 2).mean() + 1e-12); g = 10 ** (-24 / 20) / r
    else:
        w = int(0.4 * SR); e = np.convolve(x ** 2, np.ones(w) / w, 'same'); r = np.sqrt(e.max() + 1e-12); g = 10 ** (-17 / 20) / r
    x = x * g; pk = np.abs(x).max()
    if pk > 0.89: x = x * 0.89 / pk
    return x
LOOPS = {'crickets', 'heartbeat_slow', 'heartbeat_fast', 'drone_low', 'drone_tense', 'clock_tick', 'clock_tick_fast', 'wind_hollow', 'typing',
         'rain', 'city_street', 'car_inside', 'bus_inside', 'train_inside', 'office', 'restaurant', 'park_birds', 'night_room', 'ear_ring'}
ONESHOT_CUT = {'chop', 'punch', 'pop', 'finger_snap', 'clap_single', 'coins', 'door_knock', 'thud', 'meat_slap', 'mug_down', 'mouse_click', 'pencil_tap', 'card_beep', 'ding_correct', 'microwave'}
SKIP = {'clock_tick_fast_1', 'pencil_tap_2', 'water_spill_1', 'thud_3', 'deep_drum_2'}     # duplicates / truly clipped
STEPS = {'step_concrete', 'step_wood', 'run'}
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(OUT + '/*.ogg'): os.remove(f)
counts = collections.Counter(); report = []
for p in sorted(glob.glob('*.mp3')):
    base = os.path.splitext(os.path.basename(p))[0]
    if base in SKIP: continue
    m = re.match(r'(.+?)_(\d+)$', base); kind = m.group(1) if m else base
    x = load(p)
    if kind in STEPS:                                          # cut walking recordings into single steps
        y = trim(x); hs = hits(y)
        for i, h in enumerate(hs[:10]):
            seg = y[max(0, h - int(0.01 * SR)): (hs[i + 1] - int(0.01 * SR)) if i + 1 < len(hs) else min(len(y), h + int(0.45 * SR))][:int(0.45 * SR)]
            if len(seg) < int(0.08 * SR): continue
            counts[kind + '_step'] += 1; save(level(fade(seg, 0.002, 0.04)), '%s_step_%d' % (kind, counts[kind + '_step']))
        continue
    if kind in LOOPS:
        y = trim(x, -50)[:int(60 * SR)]; y = fade(y, 0.4, 1.0); y = level(y, True)
    else:
        y = trim(x)
        if kind in ONESHOT_CUT: y = main_hit(y)
        y = fade(y, 0.003, min(0.25, 0.15 * len(y) / SR + 0.02)); y = level(y)
    counts[kind] += 1
    save(y, '%s_%d' % (kind, counts[kind])); report.append('%s_%d %.2fs' % (kind, counts[kind], len(y) / SR))
# extra variants made from the pack: faster ticking, a soft phone tap, darker piano and cello notes
def rs(x, rate):           # play faster (rate>1) / slower (rate<1)
    n = int(len(x) / rate); return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
ct = level(trim(load('clock_tick_1.mp3'), -50), True); save(fade(rs(ct, 1.6), 0.2, 0.5), 'clock_tick_fast_1')
import scipy.signal as ss
mc = main_hit(trim(load('mouse_click_1.mp3')))
for i, (lp, r) in enumerate(((3500, 1.0), (2800, 0.92))):
    b, a = ss.butter(4, lp, fs=SR); y = ss.lfilter(b, a, rs(mc, r)).astype(np.float32); save(level(fade(y, 0.001, 0.02)) * 0.7, 'phone_tap_%d' % (i + 1))
for i, p in enumerate(sorted(glob.glob('piano_low_note_*.mp3'))):
    y = rs(trim(load(p)), 0.75); save(level(fade(y, 0.003, 0.3)), 'piano_dark_%d' % (i + 1))
counts.update({'clock_tick_fast': 1, 'phone_tap': 2, 'piano_dark': 3})
json.dump(dict(counts), open(os.path.join(OUT, 'index.json'), 'w'), indent=1, sort_keys=True)
print(len(report), 'files'); print(dict(sorted(counts.items())))
