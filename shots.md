# Writing shots.py and building rooms

v12 note: the rebuilt `office` and `living` sets replace the old `desk` and `living` sets (see `docs/realism.md`).

## 4. Writing `shots.py` (the illustration scenes)

`shots.py` defines `SHOTS = [(id, t0, t1, fn), ...]`; `fn(f, t)` returns the drawing for frame f / time t (final
timeline). `render.py` puts `ink/ scene/ narr/ post/` and the folder of `shots.py` on the import path; to reuse the
example's shots add `sys.path.insert(0, '/home/claude/tb/examples/change_your_life')`. Study
`examples/change_your_life/vshots_a.py`, `vshots_b.py`, `shots.py` – copy their patterns.

```python
from vframe import *                 # W, H, U, Cam, Shot, load_set, YAW3Q, P3, crayon, pencil, burst, commit, ease, eout, seg, win, merge, pbox, pell, rot
import actor2 as A2, actors as AC
from props import icon

_S = {}
def bedroom():
    if 'shot' not in _S:                                    # build once per shot (camera + set + sun)
        env = load_set('bedroom')
        cam = Cam(W, H, target=(130, 120, 0), yaw=YAW3Q, pitch=3.0, dist=760, f=2500)
        _S['shot'] = Shot('bedroom', cam, env, [(-900, 'wall', dict(crease_deg=40, minlen=12, nosun=True))],
                          sun_dir=(0.3, 1.0, -0.5))
    return _S['shot']

def mitem(r, layer, tag, **kw):                           # a character as a drawable item
    d = dict(layer=layer, V=r['V'], N=r['N'], T=r['T'], I=r['I'], style=AC.MAN_STYLE, tag=tag, quiet=(0,), crease=60, minlen=16)
    d.update(kw); return d

def wake(f, t):
    sh = bedroom()
    r = A2.man('idle', t, 30, 40, face=1.0, g=dict(phone=ease(seg(t, 11.7, 12.0)), look=-8))
    def over(ink, cam):                                   # 2D marks on top (navy accent: crayon / ink.Lb)
        if t > 12.1: burst(ink, P3(cam, [r['hands']['R']])[0], 20 * U, 40 * U, n=5, tag='buzz')
        commit(ink)
    return sh.frame(f, t, [mitem(r, 100, 'man')], over=over)

SHOTS = [('wake', 10.2, 13.85, wake)]
```
- **World units:** cm. X right, Y up (floor = 0), Z away from camera into the room (back wall ≈ Z 190–200).
  `YAW3Q` on every scene camera (0 = straight-on, the default; `TB_YAW=30` turns every camera to three-quarter). Hand-placed pixel sizes × `U` so they scale with resolution.
- **Sets** (`load_set(name)`; groups in brackets): `bedroom` [bed, bookcase, curtain, dresser, window, radiator, rug,
  pictures, slippers, stand, basket, decor, lights, outside, wall, floor, ceiling] · `office` (v12, replaces `desk`: front-facing desk, office chair, monitor, shelves, window with blinds – two camera
  setups, see `docs/realism.md`) · `living` (v12 rebuild: TV facing camera, sofa back to camera turned 18°, setups A/B)
  · `evidence` [board, desk, chair, boxes, coats, bin…] · `warroom` [map, table, chairs, cabinet, flags, cooler…] ·
  `hallway` [doors, console, coats, pictures, rug…] · `closet` [closet_frame, closet_in, coats, mirror, shoes, plant,
  cal…] · `street3d` [apt0–14, house, tree, lamp, bollard, bin, ground] · `asset_door` [door].
  Shot(...) draws every group automatically (far → near); list a group in `layers` only to give it settings.
- **Characters:** `A2.man(anim, t, x, z, face=±1, turn=deg, who=..., g=dict(...), seat=(y, w), y0=floor)` →
  dict with V,N,T,I and `hands`. `anim`: `walk`, `run`, `idle`, `agree` (nod), `headShake`, `sad_pose`,
  `sneak_pose`. `who`: `man`, `woman`, `boy`, `girl`, `oldman`, `oldwoman` (`A2.walk_speed(who)` cm/s).
  Gestures in `g` (each 0–1 weight, ease them in/out with `ease(seg(t, a, b))`): `phone`, `phone_lie`, `slap`,
  `point` (+`point_up`), `facepalm`, `fist` (+`shake`), `shrug`, `stretch`, `clap` (+`open`), `eat`, `carry`, `wave`
  (+`wv`), `cross` (arms crossed), `pat`, `chin`, `push`, `reachR=((x,y,z), w, pole)`, `look` (head pitch deg),
  `yaw` (head turn deg), `slump` (when seated). `A2.general(...)` = the military general variant.
  One main figure per video plus variants for other people; keep figures ~70% realistic, upright, natural walk.
- **Props:** `pbox`/`pell`/`merge` make simple meshes (boxes, ellipsoids) as items; `SD.sedan(...)` a car;
  `icon(ink, kind, cx, cy, size)` 2D icons: alarm, apple, broom, check, coins, couch, dumbbell, handset, kettlebell,
  mountain, phone, pizza, star. Moving things always face their direction of travel.
- **Overlays:** `over(ink, cam)` for marks on top; `under` for things behind the set (window sky). A set group with
  an animated `post`/`after` callback is redrawn every frame automatically (slower); mark it `static=True` if it
  does not change.
- **Speed:** the room is drawn once per shot (3 hand-redraw variants) and reused; only moving things are drawn per
  frame. Animated `under`/`far` backdrops turn this off for that shot (pass `plate=True` to `sh.frame` if they are
  still).
## 4a. v12: rooms, objects, screens and hands (the real API after the rebuild)

**Rooms built in code – `scene/rooms.py`** (rounded furniture, real layouts; add new rooms here the same way, not in Blender):
```python
import rooms, objects as OB, ui as UI
sh = rooms.shot('living', 'A')                 # room + one of its camera setups: 'A', 'B', 'cut' (see room.setups)
sh = rooms.shot('office', 'B', key='of_b2', target=(..), yaw=.., dist=.., skip=['bin'], phone=False, mug=False)
sh.set_screen('tv', lambda s: UI.tv_picture(s, t=t))            # what a room's screen shows THIS frame ('tv', 'monitor')
r = A2.man('idle', t, **sh.seat('sofa', 1))                     # seats: living 'sofa' 0-2, office 'chair'
items = [A2.item(r, sh.seat_layer('sofa', 1), 'man')]           # ALWAYS seat_layer for a seated person (see below); other layers by name: sh.L[group], sh.between(a, b)
return sh.frame(f, t, items)
```
- `bedroom` (v12, replaces the old flat `load_set('bedroom')` for every new storyboard): straight-on with the **bed in
  profile** – head against the left wall, the low bedside table with the phone and a glass on the camera side of the
  head, a second one with the lamp on the far side, the round clock over the bed (`hour=`, `minute=`), the curtained
  window, the door (people leave through it) and a wardrobe. Setups `A` (whole room), `B` (the head of the bed and the
  bedside table), `cut` (the phone on the table). Options: `phone=False` (the shot brings its own lit phone,
  `room.anchors['phone']` / `['phone_R']` say where it lies), `duvet_on=False` (the shot brings its own duvet with someone
  under it: `rooms.duvet(body=1.0, zc=-37.0, turn=.., cover=..)` placed at `room.anchors['bed']`, layers: `bed` <
  `bed_pillows` < the sleeper < the duvet). Seat `bed_edge` (sitting on the near side, facing the camera); lying:
  `A2.man(anim, t, lie[0], lie[2], lie=True, y0=lie[1])` with `lie = room.anchors['lie']` (head on the near pillow).
- **Old prebuilt sets** (`load_set('evidence' | 'warroom' | 'hallway' | 'closet' | 'desk' | old 'living' | old 'bedroom')`) still load
  for old plans but are NOT v12: they are flat straight-on rooms with only the v11.1 soft edges. When a new storyboard
  needs one of those places, build it as a real room in `scene/rooms.py` first (Build List), like `bedroom`.
  `street3d` (road, kerb, buildings, tree, lamp – architecture and round things) stays in use.
- **A seated person's layer is `sh.seat_layer(seat, k)` – always (v12.1).** It draws them after what they sit ON (the seat
  cushions) and after the backrest when the camera sees their front, before the backrest when the camera is behind them.
  Never pick the layer by hand: in the first v12 test the man was layered just after the loose cushions, the sofa's base
  (with its seat cushions) was drawn over his lap, and he looked sunk INSIDE the sofa (Mussy's review, Nov 2026). A new
  seat in a new room lists `on=[...]` (what the sitter is on top of) and `back=[...]` (what is behind their back) in
  `R.seats[...]`. Check every seated person by eye: thighs on top of the cushion, knees over its front edge.
- `living`: Setup A = behind the sofa looking at the TV, B = from the TV side, `cut` = the TV screen (the two loose
  cushions lie on seats 0 and 2 - the middle seat 1 is the free one). `office`: A = front over the desk, B = over the
  shoulder, `cut` = the monitor.
  `office(phone=False, mug=False)` leaves those two off the desk so the shot brings its own. Named points: `sh.room.anchors`.
- A new room: a function in `rooms.py` that fills a `Room(name, w, d, h)` with `shell`, `wall`, `window`, `door`, furniture
  builders (`sofa`, `desk`, `office_chair`, `bookcase`, ...) and `R.put(group, OB.thing().at(pos, R))`, sets `R.seats`,
  `R.anchors` and `R.setups`, and is added to `ROOMS`. Things that animate get their own group.
- **Mirror note:** the figure's `R` hand is on the RIGHT of the picture when he faces the camera. Use whichever hand is on
  the clear side of the shot; left and right grips are mirror images.

**Objects – `scene/objects.py`** (every one rounded, with thickness and its real parts; cm, standing on y = 0):
`phone tablet laptop monitor tv remote keyboard mouse mousepad paper envelope cheque card banknote book books_row book_open
picture mug glass bottle box coin pen plate suitcase trolley steering_wheel umbrella stamp keys`.
`o = OB.phone(ui=draw).at(pos, R)`; draw it alone with `o.item(layer, tag)`; `o.pt('name')` = a named point in the world.
New props: build from `scene/shapes.py` (`prbox` rounded box, `pslab` thin rounded slab, `pcyl`, `ptube`, `pball`,
`plathe2` turned profile, `pframe` moulded frame, `pcurl` paper with a curl) and give them `prims` (their collision
shape: `('rbox', centre, half, r)`, `('cap', a, b, r)`, `('ball', c, r)`) so fingers can close on them.

**Screens – `scene/ui.py`** (drawn on the screen's own surface, clipped to its rounded glass; the surface is 100 wide):
`status_bar home_bar contact_list profile_card thread notification call_screen feed_post keyboard video_grid
battery_screen lock_screen tv_picture`, plus the `Surf` tools for anything new: `rrect pill circle text avatar bubble
label icon line fill`. Everything on a screen is rounded; words are scribbles except a `label`.

**Hands that hold – `hold=` on `A2.man`** (grip table: `scene/grips.py` `GRIPS`; rules: `docs/realism.md` section 4):
```python
r = A2.man('idle', t, x, z, hold=dict(R=dict(obj=OB.phone(ui=scr), grip='phone')))       # one hand ('R' or 'L')
r = A2.man('idle', t, x, z, hold=dict(both=dict(obj=OB.box(), grip='box')))              # two hands share one object
items = [A2.item(r, layer, 'man')]            # ALWAYS A2.item for a person who holds something (fingers overlap it for real)
```
Grips: `phone phone_ear phone_type mug glass (bottles too) fist (umbrella, ladle, any handle) stamp handle (bag,
suitcase) trolley wheel remote paper paper1 plate book_open box pinch (card, banknote) key pen`.
Hold options: `present=0..1` · `look=(x,y,z)` (turn its front to the camera) · `rest=(pos, R)` + `reach` + `closed`
(+ `attached`) to pick up from / put down on a surface · `off=(x,y,z)` or `offb=(out,up,fwd)` (the hand's way in: above the
thing first) · `back=cm` (the hand draws back the way the grip lets go, e.g. out of a mug's handle) · `frm=(pos, R)` (the
move starts from the grip at that pose and swings to this one, e.g. desk → ear) · `clear=deg` · `at=(pos, R)` (the object
leads: trolley bar, steering wheel) · `tap=dict(R=, L=)` (typing thumbs) · `weight='light|medium|heavy|vheavy'`.
**Copy the four worked patterns in `tests/grip_moves.py`:** pick up a phone and raise it to the ear, put a mug down and let
go, type with two thumbs, carry a box while walking. Find a reachable resting pose first (the inspector's GRIP line
"grip point N cm from the hand" means out of reach: move the thing closer or turn it).

## 6. New rooms (only if no existing set fits)

**v12: build new rooms in `scene/rooms.py` (section 4a) - rounded furniture, real layouts, named setups.** The older way,
for reference only: add a block to `scene/build_sets2.py` (copy a room: `reset()`, `room(...)`, furniture with `box/cyl/sphere`,
helpers `window, door_mesh, picture, plant, bookcase, shelf, radiator, rug, books, ceiling_light, floor_lamp,
desk_lamp, mug, coat_hooks, basket, wall_clock_face`, then `export('name')`; Blender units are metres, x right,
y depth, z up). Build: `/tmp/bvenv/bin/python scene/build_sets2.py scene/sets` (rebuilds all sets, ~1 min).
Material names choose the pencil style (see `STY` in `scene/vframe.py`). Give every room a side wall (`side=`) so
the 30° view shows a corner.
