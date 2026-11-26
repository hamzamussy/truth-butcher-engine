"""handoff.py (v12) - hand a video over to a fresh chat without losing anything.

    python3 post/handoff.py WORKDIR [--note "what is next"] [--approved "1,2,3"]

Writes WORKDIR/handoff/ with HANDOFF.md (what is done, what is next, approved parts, decisions, the file list) and
copies of the small files a new chat needs to continue: the code (shots*.py, make_plan.py, any *.py), plan.json,
lines.json, pauses.json, the prep outputs (words.txt, timemap.json, phones.json), reports (moves, qa, sound check)
and notes - never frames, audio or video. Then zips it to WORKDIR/handoff_<slug>.zip. Write that folder into
Mussy's engine folder under work/<slug>/ ; the next chat (same folder connected) starts by reading HANDOFF.md.
"""
import os, sys, json, glob, shutil, time, zipfile

KEEP = ('*.py', 'plan.json', 'lines.json', 'pauses.json', 'NOTES.md', 'DECISIONS.md', 'build_list.md', 'sound_check.txt',
        'prep/words.txt', 'prep/timemap.json', 'prep/phones.json', 'moves/moves_report.txt', 'qa/report.txt', 'in/*.md')

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    wd = os.path.abspath(a[0]); slug = os.path.basename(wd.rstrip('/'))
    note = sys.argv[sys.argv.index('--note') + 1] if '--note' in sys.argv else ''
    approved = sys.argv[sys.argv.index('--approved') + 1] if '--approved' in sys.argv else ''
    out = os.path.join(wd, 'handoff'); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    files = []
    for pat in KEEP:
        for p in sorted(glob.glob(os.path.join(wd, pat))):
            if os.path.getsize(p) > 6e6: continue
            rel = os.path.relpath(p, wd); dst = os.path.join(out, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst); files.append((rel, os.path.getsize(p)))
    def count(d, pat): return len(glob.glob(os.path.join(wd, d, pat)))
    plan = {}
    try: plan = json.load(open(os.path.join(wd, 'plan.json')))
    except Exception: pass
    shots = sorted(d for d in os.listdir(os.path.join(wd, 'frames'))) if os.path.isdir(os.path.join(wd, 'frames')) else []
    state = [('voice prep (prep/words.txt)', os.path.exists(os.path.join(wd, 'prep', 'words.txt'))),
             ('shots written (shots*.py)', bool(glob.glob(os.path.join(wd, 'shots*.py')))),
             ('plan.json', bool(plan)),
             ('movement gate report', os.path.exists(os.path.join(wd, 'moves', 'moves_report.txt'))),
             ('illustration frames: %d shots drawn' % len(shots), bool(shots)),
             ('edited frames: %d' % count('eframes', 'e_*'), count('eframes', 'e_*') > 0),
             ('sound mix (mix.wav)', os.path.exists(os.path.join(wd, 'mix.wav'))),
             ('QA report', os.path.exists(os.path.join(wd, 'qa', 'report.txt')))]
    def first_line(rel):
        try: return open(os.path.join(wd, rel)).read().split('\n')[1 if rel.startswith('moves') or rel.startswith('qa') else 0][:160]
        except Exception: return 'not there yet'
    eng = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ver = open(os.path.join(eng, 'VERSION')).read().strip() if os.path.exists(os.path.join(eng, 'VERSION')) else 'below 12'
    md = ['# HANDOFF - %s' % slug, '', 'Written %s by post/handoff.py. Engine version: %s.' % (time.strftime('%Y-%m-%d %H:%M'), ver), '',
          '## Where things stand', ''] + ['- [%s] %s' % ('x' if ok else ' ', what) for what, ok in state] + ['',
          '- movement gate: %s' % first_line('moves/moves_report.txt'), '- QA: %s' % first_line('qa/report.txt'),
          '- video: %s s, size %s' % (plan.get('duration', '?'), plan.get('size', '?')), '',
          '## Approved parts (never touch these again)', '', approved or 'none yet', '',
          '## What is next', '', note or '(not given - read NOTES.md / DECISIONS.md if present)', '',
          '## How to continue in a new chat', '',
          '1. Connect the same engine folder; copy this folder to /home/claude/work/%s/ .' % slug,
          '2. The frames are not here: they are re-drawn from the code (render.py skips nothing in a new chat). For the 4K final that is what is wanted.',
          '3. Voiceover: the same file as before (ask Mussy to attach it, or take it from the folder\'s voice/).', '',
          '## Files in this handoff', ''] + ['- %s (%d KB)' % (r, max(1, s // 1024)) for r, s in files]
    open(os.path.join(out, 'HANDOFF.md'), 'w').write('\n'.join(md) + '\n')
    zp = os.path.join(wd, 'handoff_%s.zip' % slug)
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(out):
            for f in fs: z.write(os.path.join(root, f), os.path.join('work', slug, os.path.relpath(os.path.join(root, f), out)))
    print('handoff: %d files -> %s  (+ %s)' % (len(files) + 1, out, zp))

if __name__ == '__main__':
    main()
