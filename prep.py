"""prep.py - get the voiceover ready.
1. converts the voiceover to 48 kHz mono, inserts the planned silent pauses (stares, punchline beats)
2. finds the exact time of every word and every speech sound (for lip sync and for placing actions on words)

Usage: python3 prep.py VOICE_FILE lines.json OUTDIR [pauses.json]
  lines.json : [{"t": 0.0, "text": "You keep saying you want to change your life."}, ...]  (t = line start in the ORIGINAL voiceover)
  pauses.json: [[t_orig, seconds], ...]   silence inserted at those original times (optional)
Writes OUTDIR/vo_final.wav, phones.json, words.json (all times on the FINAL timeline), timemap.json
"""
import os, re, sys, json, subprocess, wave
import numpy as np

def remap(t, pauses):
    return t + sum(d for (tp, d) in pauses if tp <= t + 1e-6)

ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
def num_words(n):
    n = int(n)
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10 - 2] + ('' if n % 10 == 0 else ' ' + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' and ' + num_words(n % 100))
    if n < 1000000: return num_words(n // 1000) + ' thousand' + ('' if n % 1000 == 0 else ' ' + num_words(n % 1000))
    return ' '.join(ONES[int(c)] for c in str(n))

def clean(text, vocab):
    text = text.lower().replace('%', ' percent').replace('&', ' and ').replace('$', ' dollars ')
    text = re.sub(r'(\d+)', lambda m: ' ' + num_words(m.group(1)) + ' ', text)
    words = re.findall(r"[a-z']+", text)
    out = []
    for w in words:
        if w in vocab: out.append(w)
        elif w.strip("'") in vocab: out.append(w.strip("'"))
        elif w.endswith("'s") and w[:-2] in vocab: out.append(w[:-2])
        # words the dictionary does not know are skipped (their mouth shapes come from loudness instead)
    return ' '.join(out)

def main(voice, lines_path, outdir, pauses_path=None):
    os.makedirs(outdir, exist_ok=True)
    pauses = json.load(open(pauses_path)) if pauses_path else []
    pauses = sorted([list(p) for p in pauses])
    lines = json.load(open(lines_path))
    src48 = os.path.join(outdir, 'vo_src48.wav'); src16 = os.path.join(outdir, 'vo_src16.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', voice, '-ac', '1', '-ar', '48000', '-sample_fmt', 's16', src48], check=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', voice, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', src16], check=True)
    w48 = wave.open(src48); a48 = np.frombuffer(w48.readframes(w48.getnframes()), np.int16); dur0 = len(a48) / 48000
    # ---- final voiceover with pauses
    parts, last = [], 0
    for tp, d in pauses:
        i = int(tp * 48000); parts += [a48[last:i], np.zeros(int(d * 48000), np.int16)]; last = i
    parts.append(a48[last:])
    fin = np.concatenate(parts)
    ww = wave.open(os.path.join(outdir, 'vo_final.wav'), 'wb'); ww.setnchannels(1); ww.setsampwidth(2); ww.setframerate(48000); ww.writeframes(fin.tobytes()); ww.close()
    # ---- alignment, line by line
    from pocketsphinx import Decoder, get_model_path
    mp = get_model_path(); dic = os.path.join(mp, 'en-us', 'cmudict-en-us.dict')
    vocab = set(l.split()[0].split('(')[0] for l in open(dic))
    w16 = wave.open(src16); sr = 16000; a16 = w16.readframes(w16.getnframes())
    phones, words = [], []
    starts = [l['t'] for l in lines] + [dur0]
    for i, l in enumerate(lines):
        a, b = max(0.0, l['t'] - 0.08), min(dur0, starts[i + 1] + 0.05)
        text = clean(l['text'], vocab)
        data = a16[int(a * sr) * 2:int(b * sr) * 2]
        ok = False
        if text:
            try:
                d = Decoder(hmm=os.path.join(mp, 'en-us', 'en-us'), dict=dic, logfn='/dev/null')
                d.set_align_text(text); d.start_utt(); d.process_raw(data, full_utt=True); d.end_utt()
                d.set_alignment(); d.start_utt(); d.process_raw(data, full_utt=True); d.end_utt()
                for word in d.get_alignment():
                    if word.name not in ('<sil>', 'sil'):
                        words.append(dict(w=re.sub(r'\(\d+\)', '', word.name), t0=round(a + word.start / 100, 3), t1=round(a + (word.start + word.duration) / 100, 3), line=i))
                    for ph in word:
                        phones.append((round(a + ph.start / 100, 3), round(a + (ph.start + ph.duration) / 100, 3), ph.name, word.name))
                ok = True
            except Exception as e:
                print('line %d: alignment failed (%s) - using loudness' % (i, e))
        if not ok:   # fallback: open/close the mouth with the loudness of the voice
            seg = np.frombuffer(data, np.int16).astype(float); hop = sr // 24
            for j in range(0, len(seg) - hop, hop):
                r = np.sqrt((seg[j:j + hop] ** 2).mean())
                v = 'AA' if r > 2500 else 'EH' if r > 1200 else 'M' if r > 400 else 'SIL'
                phones.append((round(a + j / sr, 3), round(a + (j + hop) / sr, 3), v, '?'))
    phones = [(remap(p[0], pauses), remap(p[1], pauses), p[2], p[3]) for p in phones]
    for w in words: w['t0'] = round(remap(w['t0'], pauses), 3); w['t1'] = round(remap(w['t1'], pauses), 3)
    json.dump(phones, open(os.path.join(outdir, 'phones.json'), 'w'))
    with open(os.path.join(outdir, 'words.json'), 'w') as fh:
        fh.write('[\n' + ',\n'.join(json.dumps(w) for w in words) + '\n]\n')
    with open(os.path.join(outdir, 'words.txt'), 'w') as fh:          # easy to read: one word per line, final time
        for w in words: fh.write('%7.2f %7.2f  L%-3d %s\n' % (w['t0'], w['t1'], w['line'], w['w']))
    json.dump(dict(pauses=pauses, duration_orig=dur0, duration_final=len(fin) / 48000,
                   lines=[dict(i=i, t_orig=l['t'], t=round(remap(l['t'], pauses), 3), text=l['text']) for i, l in enumerate(lines)]),
              open(os.path.join(outdir, 'timemap.json'), 'w'), indent=1)
    print('voice %.2f s -> %.2f s with %d pauses; %d words, %d sounds' % (dur0, len(fin) / 48000, len(pauses), len(words), len(phones)))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
