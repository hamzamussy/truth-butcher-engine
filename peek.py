"""peek.py (v12) - look closely at part of any frame or sheet without opening the whole picture.

    python3 post/peek.py IMAGE [x0 y0 x1 y1] [--w 800] [--grid] [--out FILE]

Saves a crop of IMAGE (x0 y0 x1 y1 in pixels; or as fractions 0-1 of the picture; no box = the whole picture) at
full detail, at most --w pixels wide (default 800). --grid draws a 10 x 10 grid with pixel coordinates so the next
crop can be aimed exactly. Prints the output path. Use it for every close look instead of opening full frames.
"""
import os, sys
import cv2, numpy as np

def peek(path, box=None, w=800, grid=False, out=None):
    im = cv2.imread(path)
    if im is None: raise SystemExit('cannot read ' + path)
    H, W = im.shape[:2]
    if box is None: x0, y0, x1, y1 = 0, 0, W, H
    else:
        x0, y0, x1, y1 = box
        if max(box) <= 1.0: x0, y0, x1, y1 = x0 * W, y0 * H, x1 * W, y1 * H
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    cr = im[y0:y1, x0:x1]
    sc = min(1.0, w / max(1, cr.shape[1])) if cr.shape[1] > w else min(w / max(1, cr.shape[1]), 3.0)   # small crops are enlarged (up to 3x) so details show
    if abs(sc - 1.0) > 1e-3:
        cr = cv2.resize(cr, (max(1, int(cr.shape[1] * sc)), max(1, int(cr.shape[0] * sc))), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    if grid:
        h, ww = cr.shape[:2]
        for k in range(1, 10):
            x = int(ww * k / 10); y = int(h * k / 10)
            cv2.line(cr, (x, 0), (x, h), (0, 160, 255), 1); cv2.line(cr, (0, y), (ww, y), (0, 160, 255), 1)
            cv2.putText(cr, '%d' % (x0 + (x1 - x0) * k / 10), (x + 2, 12), 0, 0.38, (0, 0, 220), 1, cv2.LINE_AA)
            cv2.putText(cr, '%d' % (y0 + (y1 - y0) * k / 10), (2, y - 3), 0, 0.38, (0, 0, 220), 1, cv2.LINE_AA)
    if out is None:
        b = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join('/tmp', 'peek_%s_%d_%d.jpg' % (b, x0, y0))
    cv2.imwrite(out, cr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out

if __name__ == '__main__':
    a = sys.argv[1:]
    w = 800; out = None; grid = '--grid' in a
    if '--w' in a: w = int(a[a.index('--w') + 1])
    if '--out' in a: out = a[a.index('--out') + 1]
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or a[i - 1] not in ('--w', '--out'))]
    box = [float(x) for x in pos[1:5]] if len(pos) >= 5 else None
    print(peek(pos[0], box, w, grid, out))
