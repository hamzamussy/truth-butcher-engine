"""vo_timing.py - exact timestamps for a written script read in a voiceover (any length).

    python3 vo_timing.py VOICE_FILE script.txt OUTDIR

script.txt: the written script, one spoken line/sentence per line (headings/notes in [brackets] or starting with #
are ignored). Writes OUTDIR/lines.json ([{"t": start, "end": end, "text": ...}]), OUTDIR/words.txt (every word with
its time) and OUTDIR/timing.md (a readable table). Pass 1: rough speech recognition in short pieces matched to the
script; pass 2: exact forced alignment line by line.
"""
import os, re, sys, json, wave, subprocess, difflib
import numpy as np
from pocketsphinx import Decoder, get_model_path

MP = get_model_path()
HMM = os.path.join(MP, 'en-us', 'en-us'); DIC = os.path.join(MP, 'en-us', 'cmudict-en-us.dict')
LM = os.path.join(MP, 'en-us', 'en-us.lm.bin')
VOCAB = set(l.split()[0].split('(')[0] for l in open(DIC))
ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()

def num_words(n):
    n = int(n)
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10 - 2] + ('' if n % 10 == 0 else ' ' + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' and ' + num_words(n % 100))
    if n < 1000000: return num_words(n // 1000) + ' thousand' + ('' if n % 1000 == 0 else ' ' + num_words(n % 1000))
    return ' '.join(ONES[int(c)] for c in str(n))

def norm_words(text):
    text = text.lower().replace('%', ' percent').replace('&', ' and ').replace('$', ' dollars ')
    text = re.sub(r'(\d+)', lambda m: ' ' + num_words(m.group(1)) + ' ', text)
    out = []
    for w in re.findall(r"[a-z']+", text):
        w2 = w if w in VOCAB else w.strip("'") if w.strip("'") in VOCAB else w[:-2] if w.endswith("'s") and w[:-2] in VOCAB else None
        if w2: out.append(w2)
    return out

def lcs_pairs(A, B):
    """word-by-word alignment (longest common subsequence): pairs (i in A, j in B) in order"""
    n, m = len(A), len(B)
    L = np.zeros((n + 1, m + 1), np.int32)
    Bv = np.array(B, dtype=object)
    for i in range(n - 1, -1, -1):
        eq = (Bv == A[i])
        row, nxt = L[i], L[i + 1]
        # row[j] = nxt[j+1]+1 if A[i]==B[j] else max(nxt[j], row[j+1])  (right-to-left)
        for j in range(m - 1, -1, -1):
            row[j] = nxt[j + 1] + 1 if eq[j] else (nxt[j] if nxt[j] >= row[j + 1] else row[j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if A[i] == B[j]: out.append((i, j)); i += 1; j += 1
        elif L[i + 1][j] >= L[i][j + 1]: i += 1
        else: j += 1
    return out

def read_script(path):
    lines = []
    for raw in open(path, encoding='utf-8'):
        s = raw.strip()
        if not s or s.startswith('#') or (s.startswith('[') and s.endswith(']')): continue
        s = re.sub(r'^\s*(VO|NARRATOR|V\.O\.)\s*:\s*', '', s, flags=re.I)
        # split long paragraphs into sentences so every line gets its own timestamp
        for sent in re.split(r'(?<=[.!?])\s+', s):
            if norm_words(sent): lines.append(sent.strip())
    return lines

def pieces(a, sr, target=18.0, maxlen=28.0):
    """cut the audio at quiet moments into pieces of ~18 s"""
    hop = sr // 100; e = np.array([np.sqrt((a[i:i + hop].astype(float) ** 2).mean() + 1) for i in range(0, len(a) - hop, hop)])
    thr = np.percentile(e, 20) * 1.8
    quiet = e < thr
    cuts, start = [], 0
    i = 0
    while i < len(e):
        if (i - start) / 100 >= target:
            j = i
            while j < len(e) and (j - start) / 100 < maxlen and not quiet[j]: j += 1
            cuts.append((start, j)); start = j; i = j
        i += 1
    cuts.append((start, len(e)))
    return [(s * hop, min(len(a), e_ * hop)) for s, e_ in cuts if e_ > s]

def main(voice, script, outdir):
    os.makedirs(outdir, exist_ok=True)
    w16 = os.path.join(outdir, 'vo16.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', voice, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', w16], check=True)
    w = wave.open(w16); sr = 16000; a = np.frombuffer(w.readframes(w.getnframes()), np.int16); dur = len(a) / sr
    lines = read_script(script)
    sw, sline = [], []
    for li, l in enumerate(lines):
        for x in norm_words(l): sw.append(x); sline.append(li)
    # ---- pass 1: recognise speech piece by piece
    rec = []
    for (s0, s1) in pieces(a, sr):
        d = Decoder(hmm=HMM, lm=LM, dict=DIC, logfn='/dev/null')
        d.start_utt(); d.process_raw(a[s0:s1].tobytes(), full_utt=True); d.end_utt()
        for sg in d.seg():
            nm = re.sub(r'\(\d+\)', '', sg.word)
            if nm.startswith('<') or nm.startswith('[') or nm in ('<sil>',): continue
            rec.append((nm, s0 / sr + sg.start_frame / 100, s0 / sr + sg.end_frame / 100))
    # ---- match recognised words to the script words
    anchor = {}
    for i, j in lcs_pairs(sw, [r[0] for r in rec]): anchor[i] = rec[j][1]
    idx = sorted(anchor)
    def t_of(i):
        if i in anchor: return anchor[i]
        lo = max([j for j in idx if j < i], default=None); hi = min([j for j in idx if j > i], default=None)
        if lo is None and hi is None: return dur * i / max(1, len(sw))
        if lo is None: return max(0.0, anchor[hi] - (hi - i) * 0.33)
        if hi is None: return min(dur, anchor[lo] + (i - lo) * 0.33)
        return anchor[lo] + (anchor[hi] - anchor[lo]) * (i - lo) / (hi - lo)
    first = {}
    for i, li in enumerate(sline): first.setdefault(li, i)
    starts = [max(0.0, t_of(first[li]) - 0.06) for li in range(len(lines))]
    for k in range(1, len(starts)): starts[k] = max(starts[k], starts[k - 1] + 0.2)
    # ---- pass 2: exact alignment line by line
    words = []; out_lines = []
    raw = a.tobytes()
    last_end = 0.0
    for li, l in enumerate(lines):
        t0 = max(0.0, starts[li] - 0.25, last_end - 0.02); t1 = min(dur, (starts[li + 1] + 0.25) if li + 1 < len(lines) else dur)
        txt = ' '.join(norm_words(l)); got = []
        try:
            d = Decoder(hmm=HMM, dict=DIC, logfn='/dev/null')
            data = raw[int(t0 * sr) * 2:int(t1 * sr) * 2]
            d.set_align_text(txt); d.start_utt(); d.process_raw(data, full_utt=True); d.end_utt()
            d.set_alignment(); d.start_utt(); d.process_raw(data, full_utt=True); d.end_utt()
            for wd in d.get_alignment():
                if wd.name in ('<sil>', 'sil'): continue
                got.append((re.sub(r'\(\d+\)', '', wd.name), round(t0 + wd.start / 100, 2), round(t0 + (wd.start + wd.duration) / 100, 2)))
        except Exception:
            got = []
        if got:
            words += [dict(w=g[0], t0=g[1], t1=g[2], line=li) for g in got]
            out_lines.append(dict(t=got[0][1], end=got[-1][2], text=l)); last_end = got[-1][2]
        else:
            out_lines.append(dict(t=round(starts[li], 2), end=round(t1, 2), text=l, rough=True))
    json.dump(out_lines, open(os.path.join(outdir, 'lines.json'), 'w'), indent=1)
    with open(os.path.join(outdir, 'words.txt'), 'w') as fh:
        for x in words: fh.write('%7.2f %7.2f  L%-3d %s\n' % (x['t0'], x['t1'], x['line'], x['w']))
    def ts(t): return '%02d:%04.1f' % (int(t // 60), t % 60)
    with open(os.path.join(outdir, 'timing.md'), 'w') as fh:
        fh.write('| # | start | end | line |\n|---|---|---|---|\n')
        for i, l in enumerate(out_lines): fh.write('| %d | %s | %s | %s%s |\n' % (i, ts(l['t']), ts(l['end']), l['text'], ' (rough)' if l.get('rough') else ''))
    rough = sum(1 for l in out_lines if l.get('rough'))
    print('voice %.1f s, %d lines (%d rough), %d words timed, %d of %d script words heard in pass 1' % (dur, len(out_lines), rough, len(words), len(anchor), len(sw)))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
