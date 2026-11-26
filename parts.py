"""parts.py - deliver a video as one-minute review parts (1080p), and the final full video once approved.

Usage:
  python3 parts.py review FRAMES_DIR mix.wav OUT_PREFIX       -> OUT_PREFIX_part01_0m00-1m00.mp4, part02 ... (1080p)
  python3 parts.py full   FRAMES_DIR mix.wav OUT.mp4           -> the whole video in one file at the frames' size

The review parts are cut on exact minute boundaries from the same frames and the same mix, so an approved part
never changes: when a part needs a fix, only the shots inside it are re-rendered and only that part is re-cut.
Parts are exact (no overlap), so they play back to back with nothing doubled; the file name says which minute.
For the final: re-render the shots at 4K (TB_W=3840 TB_H=2160, plan "size": [3840, 2160]), run the editor, then
`parts.py full` on the 4K frames with the same mix.
"""
import os, sys, glob, subprocess, tempfile

FPS = 24


def frames_of(d):
    fs = sorted(glob.glob(os.path.join(d, 'e_*.png')) + glob.glob(os.path.join(d, 'e_*.jpg')), key=lambda p: os.path.basename(p)[:-4])
    return fs


def encode(frames, wav, t0, out, scale=None, crf=17):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as lf:
        for f in frames: lf.write("file '%s'\nduration %.6f\n" % (os.path.abspath(f), 1.0 / FPS))
        lf.write("file '%s'\n" % os.path.abspath(frames[-1]))
        lst = lf.name
    dur = len(frames) / FPS
    vf = ['-vf', 'scale=%s:flags=lanczos' % scale] if scale else []
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst,
           '-ss', '%.4f' % t0, '-t', '%.4f' % dur, '-i', wav] + vf + \
          ['-r', str(FPS), '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-t', '%.4f' % dur, '-movflags', '+faststart', out]
    subprocess.run(cmd, check=True); os.unlink(lst)


def main():
    mode, d, wav, out = sys.argv[1:5]
    start = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0      # v11.1: drop the first seconds (e.g. a removed cold open)
    fs = frames_of(d)
    if not fs: sys.exit('no frames in ' + d)
    fs = [p for p in fs if int(os.path.basename(p)[2:].split('.')[0]) >= int(round(start * FPS))]
    if mode == 'full':
        encode(fs, wav, start, out, crf=16); print(out); return
    per = 60 * FPS
    n = (len(fs) + per - 1) // per
    for k in range(n):
        part = fs[k * per:(k + 1) * per]
        a, b = k * 60, k * 60 + len(part) / FPS
        name = '%s_part%02d_%dm%02d-%dm%02d.mp4' % (out, k + 1, a // 60, a % 60, int(b) // 60, int(round(b)) % 60)
        encode(part, wav, start + a, name, scale='1920:1080'); print(name)


if __name__ == '__main__':
    main()
