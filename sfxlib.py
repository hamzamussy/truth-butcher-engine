"""sfx.py - sound effects made in code, placed on the exact moments of on-screen events.
Writes an SFX stem (stereo 48 kHz) and a final mix: voiceover + SFX, loudness -14 LUFS, peaks <= -1 dBTP."""
import sys, math, subprocess, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
RNG = np.random.default_rng(7)

def bp(x, lo, hi, order=4):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)
def lp(x, f, order=4): return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, order=4): return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)
def noise(d): return RNG.standard_normal(int(d * SR))
def env(n, a, r, curve=4.0):
    t = np.arange(n) / SR; e = np.minimum(t / max(a, 1e-4), 1.0) * np.exp(-np.maximum(t - a, 0) * curve / max(r, 1e-4)); return e
def norm(x, peak=1.0): return x / (np.abs(x).max() + 1e-9) * peak

def room(x, size=0.25, mix=0.18):
    ir = noise(size) * np.exp(-np.linspace(0, 6, int(size * SR))); ir = lp(ir, 5000)
    return x + mix * norm(fftconvolve(x, ir)[:len(x)], np.abs(x).max())

# ---------------- the sounds
def footstep(k=0, soft=1.0):
    n = noise(0.12); x = lp(n, 900 + 300 * (k % 3)) * env(len(n), 0.004, 0.05, 5)
    th = np.arange(int(0.08 * SR)) / SR; low = np.sin(2 * math.pi * (70 - 200 * th) * th) * env(len(th), 0.002, 0.04, 5)
    x[:len(low)] += 0.8 * low
    return norm(room(x, 0.15, 0.12), 0.35 * soft)

def whoosh(d=0.5, f0=300, f1=3000, peak=0.5):
    n = noise(d); N = len(n); out = np.zeros(N); seg = 2048
    for i in range(0, N, seg // 2):
        c = f0 * (f1 / f0) ** (i / N); w = np.hanning(min(seg, N - i))
        chunk = bp(n[i:i + len(w)] if len(w) > 64 else np.zeros(65), max(40, c * 0.6), min(SR / 2 - 100, c * 1.6), 2)[:len(w)]
        out[i:i + len(w)] += chunk * w
    e = np.sin(np.linspace(0, math.pi, N)) ** 1.5
    return norm(out * e, peak)

def paper_swish(peak=0.25): return whoosh(0.28, 1200, 6000, peak)

def thud(f=60, d=0.35, peak=0.8, click=0.3):
    th = np.arange(int(d * SR)) / SR
    x = np.sin(2 * math.pi * (f * th + 25 * (1 - np.exp(-th * 30)) / 30)) * env(len(th), 0.003, d, 5)
    n = lp(noise(0.05), 2500) * env(int(0.05 * SR), 0.001, 0.03, 4) * click
    x[:len(n)] += n
    return norm(room(x, 0.3, 0.15), peak)

def tick(f=3000, peak=0.35):
    x = np.zeros(int(0.06 * SR)); x[0] = 1.0; x[1] = -0.6
    th = np.arange(len(x)) / SR; res = np.sin(2 * math.pi * f * th) * np.exp(-th * 120)
    return norm(np.convolve(x, res)[:len(x)] + 0.3 * hp(noise(0.06), 3000) * np.exp(-th * 300), peak)

def bell(d=0.9, peak=0.5, strike=22.0):
    th = np.arange(int(d * SR)) / SR; x = np.zeros_like(th)
    for fr, a in ((2350, 1.0), (3110, 0.6), (4700, 0.35), (6020, 0.2)): x += a * np.sin(2 * math.pi * fr * th)
    clap = (np.sin(2 * math.pi * strike * th) > 0.6).astype(float); clap = lp(clap, 60)
    return norm(x * (0.35 + 0.65 * clap) * np.clip(th / 0.01, 0, 1), peak)

def ding(peak=0.35):
    th = np.arange(int(1.2 * SR)) / SR
    x = sum(a * np.sin(2 * math.pi * f * th) * np.exp(-th * dk) for f, a, dk in ((1760, 1, 3), (2640, .5, 4), (3520, .3, 6), (5280, .15, 9)))
    return norm(x, peak)

def scribble(d=0.38, peak=0.3, strokes=6):
    n = bp(noise(d), 1800, 7000); th = np.arange(len(n)) / SR
    am = 0.5 + 0.5 * np.sin(2 * math.pi * (strokes / d) * th) ** 2
    return norm(n * am * env(len(n), 0.02, d, 2.5), peak)

def rip(d=0.28, peak=0.55):
    N = int(d * SR); x = np.zeros(N); p = np.linspace(0.002, 0.03, N)
    x[RNG.random(N) < p] = RNG.standard_normal(int((RNG.random(N) < p).sum())) if False else 0
    idx = np.nonzero(RNG.random(N) < p)[0]; x[idx] = RNG.standard_normal(len(idx))
    x = bp(x, 1500, 9000) + 0.3 * bp(noise(d), 2000, 6000) * np.linspace(0.3, 1, N)
    return norm(x * env(N, 0.01, d, 1.5), peak)

def flutter(d=0.8, peak=0.18):
    n = hp(noise(d), 2500); th = np.arange(len(n)) / SR
    am = (np.sin(2 * math.pi * 11 * th + 2 * np.sin(2 * math.pi * 3 * th)) > 0.3).astype(float)
    return norm(lp(am, 200) * n * np.sin(np.linspace(0, math.pi, len(n))), peak)

def creak(d=0.7, peak=0.4, f0=45, f1=70):
    N = int(d * SR); th = np.arange(N) / SR
    rate = f0 + (f1 - f0) * th / d + 8 * np.sin(2 * math.pi * 1.7 * th)
    ph = np.cumsum(rate) / SR; x = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)
    x = bp(x, 500, 1600) + 0.5 * bp(x, 2200, 3200)
    return norm(room(x * np.sin(np.linspace(0, math.pi, N)) ** 0.5, 0.2, 0.2), peak)

def slam(peak=0.95):
    x = thud(48, 0.6, 1.0, click=1.0)
    rat = np.zeros(int(0.5 * SR)); idx = np.cumsum(RNG.integers(400, 2500, 40)); idx = idx[idx < len(rat)]
    rat[idx] = RNG.standard_normal(len(idx)) * np.exp(-idx / SR * 7); rat = bp(rat, 700, 5000)
    y = np.zeros(max(len(x), len(rat) + 1200)); y[:len(x)] += x; y[1200:1200 + len(rat)] += 0.5 * norm(rat)
    return norm(room(y, 0.5, 0.3), peak)

def clap(peak=0.45):
    n = bp(noise(0.05), 900, 3500) * env(int(0.05 * SR), 0.001, 0.02, 4)
    return norm(room(n, 0.35, 0.3), peak)

def crunch(d=0.25, peak=0.3):
    N = int(d * SR); x = np.zeros(N); idx = np.nonzero(RNG.random(N) < 0.012)[0]; x[idx] = RNG.standard_normal(len(idx))
    return norm(bp(x, 1200, 8000) * env(N, 0.005, d, 3), peak)

def scrape(d=0.35, peak=0.35):
    n = lp(noise(d), 1400) * (1 + 0.6 * np.sin(2 * math.pi * 23 * np.arange(int(d * SR)) / SR))
    return norm(n * env(len(n), 0.03, d, 2.0), peak)

def rumble(d=1.5, peak=0.3):
    n = lp(noise(d), 160); return norm(n * np.sin(np.linspace(0, math.pi, len(n))), peak)

def chirp(peak=0.12):
    d = RNG.uniform(0.06, 0.12); th = np.arange(int(d * SR)) / SR; f = RNG.uniform(3000, 4500)
    return norm(np.sin(2 * math.pi * (f * th + RNG.uniform(4000, 9000) * th * th)) * np.sin(np.pi * th / d), peak)

def cricket(d=1.0, peak=0.06):
    th = np.arange(int(d * SR)) / SR; am = (np.sin(2 * math.pi * 30 * th) > 0.2) * (np.sin(2 * math.pi * 2.2 * th) > 0)
    return norm(np.sin(2 * math.pi * 4600 * th) * lp(am.astype(float), 400), peak)

def car_pass(d=3.0, peak=0.4):
    th = np.arange(int(d * SR)) / SR; c = d / 2
    dop = 1 + 0.06 * np.tanh(-(th - c) * 3)
    hum = sum(a * np.sin(2 * math.pi * 55 * k * np.cumsum(dop) / SR) for k, a in ((1, 1), (2, .5), (3, .3)))
    tyre = lp(noise(d), 900) * 0.8
    e = 1 / (1 + ((th - c) / 0.45) ** 2)
    return norm((hum * 0.4 + tyre) * e, peak), np.clip(0.5 - (th - c) / d * 1.6, 0, 1)    # signal, pan (right -> left)

def tone_bed(d, kind):
    n = noise(d)
    if kind == 'street': x = lp(n, 400) * 0.6 + bp(n, 800, 2500) * 0.05
    elif kind == 'night': x = lp(n, 250) * 0.4
    else: x = lp(n, 220) * 0.5 + 0.02 * np.sin(2 * math.pi * 50 * np.arange(len(n)) / SR)
    return norm(x, 0.05)

def tv_whistle(peak=0.12):
    th = np.arange(int(0.18 * SR)) / SR
    return norm(lp(np.sin(2 * math.pi * 2900 * th) * np.sin(np.pi * th / 0.18), 1800), peak)


# ---------------- v16: sounds for the edit
def pop(peak=0.45):
    th = np.arange(int(0.12 * SR)) / SR
    x = np.sin(2 * math.pi * (420 * th + 2600 * th * th)) * np.exp(-th * 38)
    return norm(room(x, 0.12, 0.1), peak)

def metal_ring(d=0.9, peak=0.3):
    th = np.arange(int(d * SR)) / SR
    x = sum(a * np.sin(2 * math.pi * f * th) * np.exp(-th * dk) for f, a, dk in ((1180, 1, 5), (2730, .6, 7), (4410, .4, 9), (6120, .2, 12)))
    return norm(x, peak)

def chop(peak=0.95):
    """cleaver into wood: swish, heavy thunk, a little steel ring"""
    w = whoosh(0.22, 800, 5000, 0.5); t_ = thud(55, 0.45, 1.0, click=1.0); r = metal_ring(0.7, 0.25)
    i = len(w) - int(0.02 * SR); y = np.zeros(i + max(len(t_), len(r)) + 10)
    y[:len(w)] += w; y[i:i + len(t_)] += t_; y[i:i + len(r)] += r * 0.5
    return norm(y, peak), i / SR            # sound, time of the impact inside it

def bass_hit(peak=0.9):
    th = np.arange(int(1.1 * SR)) / SR
    x = np.sin(2 * math.pi * (42 * th + 30 * (1 - np.exp(-th * 18)) / 18)) * np.exp(-th * 3.2)
    n = lp(noise(0.08), 1200); x[:len(n)] += 0.3 * n * np.exp(-np.arange(len(n)) / SR * 40)
    return norm(x, peak)

def rewind(d=0.5, peak=0.4):
    th = np.arange(int(d * SR)) / SR
    f = 900 + 2600 * (th / d) ** 1.4 + 300 * np.sin(2 * math.pi * 23 * th)
    x = np.sin(2 * math.pi * np.cumsum(f) / SR) * 0.5 + bp(noise(d), 1500, 6000) * 0.4
    am = 0.6 + 0.4 * np.sin(2 * math.pi * 31 * th)
    return norm(x * am * np.sin(np.linspace(0, math.pi, len(th))) ** 0.6, peak)

def freeze(peak=0.5):
    """record-scratch stop"""
    d = 0.32; th = np.arange(int(d * SR)) / SR
    f = 1400 * np.exp(-th * 6) + 200
    x = np.sign(np.sin(2 * math.pi * np.cumsum(f) / SR)) * 0.4 + bp(noise(d), 800, 5000) * 0.6
    return norm(lp(x, 4000) * np.exp(-th * 5), peak)

def zoom_whoosh(peak=0.4): return whoosh(0.16, 500, 7000, peak)

def ink_splash(peak=0.4):
    x = whoosh(0.5, 120, 900, 0.6)
    th = np.arange(int(0.25 * SR)) / SR; b = np.sin(2 * math.pi * (160 * th - 200 * th * th)) * np.exp(-th * 18)
    y = np.zeros(len(x)); y[:len(b)] += b * 0.6; y += x
    return norm(y, peak)

def music_bed(dur, bpm=88, seed=4, peak=0.5):
    """a low, tense loop in A minor: soft kick, bass, muted pad, light hats. Placeholder when no music is supplied."""
    rg = np.random.default_rng(seed); N = int(dur * SR); y = np.zeros(N)
    beat = 60.0 / bpm; bar = beat * 4
    roots = [55.0, 43.65, 65.41, 49.0]          # A1, F1, C2, G1
    chords = [(220, 261.6, 329.6), (174.6, 220, 261.6), (261.6, 329.6, 392), (196, 246.9, 293.7)]
    t = 0.0; b = 0
    while t < dur:
        ci = b % 4
        for q in range(4):                                   # kick on 1 and 3, bass every beat
            i = int((t + q * beat) * SR)
            if i >= N: break
            th = np.arange(int(min(beat, 0.6) * SR)) / SR
            bass = np.sin(2 * math.pi * roots[ci] * th) * np.exp(-th * 4) * 0.5
            y[i:i + len(th)] += bass[:N - i]
            if q in (0, 2):
                k = np.sin(2 * math.pi * (50 * th + 60 * (1 - np.exp(-th * 30)) / 30)) * np.exp(-th * 9)
                y[i:i + len(th)] += k[:N - i] * 0.8
            for h in range(2):                               # hats on 8ths
                j = int((t + q * beat + h * beat / 2) * SR)
                if j >= N: continue
                hn = hp(noise(0.04), 7000) * np.exp(-np.arange(int(0.04 * SR)) / SR * 90) * (0.10 if h else 0.06)
                y[j:j + len(hn)] += hn[:N - j]
        i = int(t * SR); th = np.arange(int(bar * SR)) / SR
        pad = sum(np.sin(2 * math.pi * f * th * (1 + 0.002 * d_)) for f in chords[ci] for d_ in (-1, 1))
        pad = lp(pad, 900) * np.sin(np.linspace(0, math.pi, len(th))) ** 0.5 * 0.08
        y[i:i + len(th)] += pad[:N - i]
        t += bar; b += 1
    return norm(y, peak)

def fire(d=1.2, peak=0.6, seed=3):
    """fire bursting into flame: a low 'whoomph' of ignition, a rough roar that flickers, and wood-like crackles"""
    rg = np.random.default_rng(seed); n = int(d * SR)
    ign = lp(noise(0.5), 600) * env(int(0.5 * SR), 0.03, 0.47, 3.0)
    roar = bp(noise(d), 120, 1800)
    flick = np.interp(np.arange(n), np.linspace(0, n, 40), 0.55 + 0.45 * rg.random(40))
    roar = roar * flick * np.clip(np.linspace(0, 1, n) * 8, 0, 1) * np.linspace(1, 0.25, n)
    cr = np.zeros(n)
    for _ in range(int(55 * d)):
        p = rg.integers(0, n - 400); L = rg.integers(30, 260)
        cr[p:p + L] += rg.standard_normal(L) * np.exp(-np.arange(L) / (L / 4)) * rg.uniform(0.3, 1.0)
    cr = hp(cr, 1500)
    x = np.zeros(n); x[:len(ign)] += norm(ign, 0.9); x += norm(roar, 0.5) + norm(cr, 0.45) * np.linspace(1, 0.5, n)
    return norm(x, peak)
