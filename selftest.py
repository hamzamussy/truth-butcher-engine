"""selftest.py - checks a TB Engine install: one pencil scene drawing (preview size), one narrator frame, the cleaver
sprite and one sound; v12: the rebuilt living room and office (both camera setups), a screen with UI, the phone grip
and the GRIP check on the four moving grip tests. Prints ALL GOOD and writes selftest.jpg. Takes a few minutes."""
import os, sys, time, json
ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('TB_W', '960'); os.environ.setdefault('TB_H', '540')
for p in ('ink', 'scene', 'narr', 'post', os.path.join('examples', 'change_your_life')): sys.path.insert(0, os.path.join(ROOT, p))
import numpy as np, cv2, skia
ok = True
t0 = time.time()
try:
    import vshots_b as B
    from tbink import to_u8
    img = to_u8(B.s7(560, 560 / 24))[:, :, ::-1]
    print('scene drawing ok (%.0f s)' % (time.time() - t0))
except Exception as e:
    import traceback; traceback.print_exc(); ok = False; img = np.full((540, 960, 3), 255, np.uint8)
try:
    import puppet
    p = puppet.default_pose(); p['arm']['R'] = puppet.arm_pose('point_viewer', 'R'); p['arm']['L'] = puppet.arm_pose('three', 'L')
    p['x'], p['y'], p['scale'] = 760, 540 + (738 - 560) * 1.0, 1.0; p['eyes'] = 'closed'; p['mouth'] = 'Aa'
    s = skia.Surface(960, 540); c = s.getCanvas(); c.clear(skia.ColorTRANSPARENT); puppet.render(c, p)
    a = s.makeImageSnapshot().toarray().astype(np.float32) / 255
    img = (img * (1 - a[..., 3:]) + a[..., :3] * 255).astype(np.uint8)
    print('narrator ok')
except Exception as e:
    import traceback; traceback.print_exc(); ok = False
try:
    import sprites, sfxlib
    rgb, al = sprites.cleaver(0); snd, hit = sfxlib.chop()
    import sound
    assert len(sound.bank('chop')) and len(sound.bank('heartbeat_slow')), 'post/sounds is missing'
    print('cleaver + sound library ok (%d recordings)' % len([f for f in os.listdir(os.path.join(ROOT, 'post', 'sounds')) if f.endswith('.ogg')]))
except Exception as e:
    import traceback; traceback.print_exc(); ok = False
try:
    from pocketsphinx import Decoder; import numba
    print('voice alignment + compiler ok')
except Exception as e:
    print('missing:', e); ok = False
try:                                             # v12: the rebuilt rooms (both setups), a screen with UI, a real grip
    import subprocess
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    import rooms, objects as OB, ui as UI, actor2 as A2
    from vframe import Shot, Cam, W, H
    t1 = time.time(); tiles = []
    for nm, su in (('living', 'A'), ('living', 'B'), ('office', 'A'), ('office', 'B')):
        sh = rooms.shot(nm, su, key='st_%s_%s' % (nm, su))
        if nm == 'living':
            sh.set_screen('tv', lambda s_: UI.tv_picture(s_, t=1.0)); r = A2.man('idle', 1.0, **sh.seat('sofa', 1))
            lay = sh.seat_layer('sofa', 1)
        else:
            sh.set_screen('monitor', lambda s_: UI.video_grid(s_, 6, t=1.0)); r = A2.man('idle', 1.0, **sh.seat('chair'))
            lay = sh.seat_layer('chair')
        tiles.append(cv2.resize(to_u8(sh.frame(24, 1.0, [A2.item(r, lay, 'man')]))[:, :, ::-1], (480, 270), interpolation=cv2.INTER_AREA))
    shb = rooms.shot('bedroom', 'A', key='st_bedroom_A'); rb_ = A2.man('idle', 1.0, **shb.seat('bed_edge'))
    bed_img = to_u8(shb.frame(24, 1.0, [A2.item(rb_, shb.seat_layer('bed_edge'), 'man')]))[:, :, ::-1]; assert bed_img.std() > 8
    print('v12 rooms ok: living A/B, office A/B, bedroom A (%.0f s)' % (time.time() - t1))
    scr = lambda s_: (UI.status_bar(s_), UI.contact_list(s_, scroll=0.3), UI.home_bar(s_))
    r = A2.man('idle', 1.0, 0, 0, face=1.0, turn=90.0, g=dict(chestR=1.0), hold=dict(R=dict(obj=OB.phone(ui=scr), grip='phone', look=(0, 0.15, -1))))
    st = r['grips'][0]; assert st['pen'] <= 0.20 and st['gap'] <= 0.25 and st['drift'] <= 0.5 and st['touching'] >= 3, 'phone grip: %s' % {k: st[k] for k in ('pen', 'gap', 'drift', 'touching')}
    c = (np.asarray(r['hands']['R']) + r['held']['R'].c) / 2
    shg = Shot('st_grip', Cam(W, H, target=tuple(c), yaw=0.0, pitch=4.0, dist=80.0, f=2600), {}, [], static_casters=[])
    grip = to_u8(shg.frame(24, 1.0, [A2.item(r, 100, 'man')]))[:, :, ::-1]
    print('v12 grip + screen UI ok (phone: fingers inside %.2f cm, gap %.2f cm, %d fingers touching)' % (st['pen'], st['gap'], st['touching']))
    img = np.vstack([img, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), grip])
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'post', 'moves.py'), os.path.join(ROOT, 'tests', 'grip_moves.py'), '--out', '/tmp/tb_selftest_moves', '--small'], capture_output=True, text=True).stdout
    assert 'ALL SHOTS: NO PROBLEMS' in out, 'moving grip tests:\n' + '\n'.join(l for l in out.split('\n') if 'PROBLEMS' in l or l.startswith('    '))
    print('v12 moving grip tests ok (pick up + ear, mug down, typing, carrying a box: GRIP check clean)')
    assert os.path.exists(os.path.join(ROOT, 'post', 'peek.py')) and os.path.exists(os.path.join(ROOT, 'post', 'handoff.py'))
except Exception:
    import traceback; traceback.print_exc(); ok = False
cv2.imwrite(os.path.join(ROOT, 'selftest.jpg'), img)
try:                                             # v8.1 on-top graphics: counter, outro title + fire, labels, fonts
    sys.path.insert(0, os.path.join(ROOT, 'post'))
    import progress, title, gfx, sfxlib
    P = {'duration': 10, 'progress': {'total': 3, 'points': [1.0, 4.5]}, 'outro_title': {'truth': 7.0, 'butcher': 7.3}}
    base = np.full((540, 960, 3), 230.0, np.float32)
    pg = progress.Progress(P, 960, 540); ti = title.Title(P, 960, 540)
    for t in (1.1, 1.75, 3.0, 5.0): pg.draw(base.copy(), t, int(t * 24))
    for t in (7.1, 7.9, 8.1, 8.6): ti.draw(base.copy(), t, int(t * 24))
    assert len(sfxlib.fire(1.0)) > 0
    for fnt in ('PatrickHand-Regular.ttf', 'PermanentMarker-Regular.ttf'): assert os.path.exists(os.path.join(ROOT, 'ink', 'fonts', fnt))
    from props import label
    print('counter + outro title + fire + labels ok')
except Exception:
    import traceback; traceback.print_exc(); ok = False
print('ALL GOOD' if ok else 'PROBLEMS ABOVE')
