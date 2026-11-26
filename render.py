"""render.py - draws the illustration shots of a video, one drawing every 2 frames (animation on twos).

    python3 render.py VIDEO_DIR/shots.py OUTDIR [shot_id ...]

shots.py must define SHOTS = [(id, t0, t1, fn), ...] where fn(f, t) returns the drawing (float RGB 0-1) for
frame f / time t on the FINAL timeline. Frames go to OUTDIR/<id>/f_NNNN.png (NNNN = final-timeline frame).
Already-drawn frames are skipped, so a stopped render can simply be started again.
Preview: set TB_W=960 TB_H=540 (about 4x faster).  4K: TB_W=3840 TB_H=2160.
Run two of these at once on different shot ids to use both processor cores.
"""
import os, sys, time, importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))
for p in ('ink', 'scene', 'narr', 'post'): sys.path.insert(0, os.path.join(ROOT, p))
import cv2
import numpy as np
from tbink import to_u8
FPS = 24

def load(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location('video_shots', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

if __name__ == '__main__':
    FMT = os.environ.get('TB_FRAME_FMT', 'jpg')
    JPGQ = [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    mod = load(sys.argv[1]); out = sys.argv[2]; want = set(sys.argv[3:])
    for sid, t0, t1, fn in mod.SHOTS:
        if want and sid not in want: continue
        d = os.path.join(out, sid); os.makedirs(d, exist_ok=True)
        f0 = int(round(t0 * FPS)); f0 -= f0 % 2; f1 = int(round(t1 * FPS))
        st = time.time(); n = 0
        for f in range(f0, f1 + 2, 2):
            p = os.path.join(d, 'f_%04d.' % f + FMT)           # v11.1: drawings saved as high-quality JPEG (6x smaller on disk)
            if os.path.exists(p[:-len(FMT)] + 'png') or os.path.exists(p[:-len(FMT)] + 'jpg'): continue
            try:
                import vframe as _VF; _VF.LAST_BOXES = []
            except Exception: _VF = None
            img = fn(f, f / FPS)
            cv2.imwrite(p, to_u8(img)[:, :, ::-1], JPGQ if FMT == 'jpg' else []); n += 1
            if _VF is not None and _VF.LAST_BOXES:          # v11: where the moving things are (for the narrator's space)
                import json as _js
                hh, ww = img.shape[:2]; mk = np.zeros((hh, ww), np.uint8); out_ = []
                for i_, b_ in enumerate(_VF.LAST_BOXES[:250]):       # silhouettes: pixel value = mask id (effects go behind them)
                    b_ = dict(b_); m_ = b_.pop('_mask', None)
                    if m_ is not None:
                        y0m, x0m, mm = m_; hm, wm = mm.shape
                        sub = mk[max(0, y0m):y0m + hm, max(0, x0m):x0m + wm]
                        mm = mm[max(0, -y0m):max(0, -y0m) + sub.shape[0], max(0, -x0m):max(0, -x0m) + sub.shape[1]]
                        sub[mm] = i_ + 1; b_['mask_id'] = i_ + 1
                    out_.append(b_)
                _js.dump(out_, open(p[:-4] + '.json', 'w')); cv2.imwrite(p[:-4] + '.mask.png', mk)
        print('%s: %d drawings in %.0f s' % (sid, n, time.time() - st), flush=True)
